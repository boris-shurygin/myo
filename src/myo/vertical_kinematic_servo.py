"""Small 5ms excitation controller tasked in generalized position/velocity."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from gymnasium import spaces

from . import vertical_length_fast as timing
from . import vertical_length_ppo as native
from .vertical_acceleration_window import PreciseBuffer, precise_mlp
from .vertical_direct_acceleration import DirectPPO
from .vertical_motion_ppo import parameter_hash

ROOT, sha256 = native.ROOT, native.sha256
DT, RATIO, EPISODE_STEPS = timing.DT, timing.RATIO, timing.EPISODE_STEPS
ACTOR_SIZE, OBS_SIZE = 28, 29
SCHEMA = 'myo.vertical_kinematic_servo.v1'
DATA_SHA = 'a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395'
PROTOCOL = copy.deepcopy(timing.PROTOCOL)
PROTOCOL.update(study='MUSCLE-KINEMATIC-PPO-01', version='1.0',
    reward_kind='generalized_position_velocity', goal='current q*/v*',
    selection='physical failures, then mean train24+dev8 q/v cost',
    success='all train24+dev8 q5mm/v10mm_s and moving gain/correlation; twice',
    actor_inputs=ACTOR_SIZE, critic_inputs=OBS_SIZE, discriminator=None, predictor=None)
configure_phase = timing.configure_phase
verify_training_configuration = timing.verify_training_configuration
Monitor = timing.Monitor


def tracking_cost(q, v, target_q, target_v):
    return .5*((np.asarray(q)-target_q)/.005)**2+.5*((np.asarray(v)-target_v)/.01)**2


class KinematicEnv(timing.FastEnv):
    def __init__(self, dataset, split='train'):
        super().__init__(dataset, split)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32)

    def observation(self, target_q=None, target_v=None):
        if target_q is None:
            target_q, target_v = self.clip['samples'][self.frame, 5:7]
        # Explicit dummy goals avoid even consulting reference fiber labels.
        old = native.LengthEnv.observation(self, np.zeros(2), np.zeros(2))
        return np.r_[target_q/.05, target_v/.1, old[4:-1],
            (EPISODE_STEPS-self.micro_step)/EPISODE_STEPS].astype(np.float32)

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        q, v = self.clip['samples'][self.frame, 5:7]
        cost = float(tracking_cost(self.physical.position, self.physical.velocity, q, v))
        reward = 1-min(cost, native.MAX_COST) if info['reward_boundary'] else 0.
        if info['physical_failure']:
            reward -= native.MAX_COST*(self.end_frame-self.frame)
        info.update(cost=cost, target_q_m=float(q), target_v_m_s=float(v))
        return obs, float(reward), terminated, truncated, info


class Extractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Identity()
        self.policy_net = precise_mlp(ACTOR_SIZE, (32, 32))
        self.value_net = precise_mlp(OBS_SIZE, (128,)*4)
        self.latent_dim_pi, self.latent_dim_vf = 32, 128

    def forward_actor(self, x): return self.policy_net(x[:, :ACTOR_SIZE])
    def forward_critic(self, x): return self.value_net(x)
    def forward(self, x): return self.forward_actor(x), self.forward_critic(x)


class Policy(native.LengthPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != OBS_SIZE:
            raise ValueError('Kinematic servo requires q/v + sensory/history + critic clock')
        self.mlp_extractor = Extractor().to(self.device)


def make_model(dataset, *, n_steps=4096, n_epochs=10):
    env = KinematicEnv(dataset)
    model = DirectPPO(Policy, env, device='cpu', seed=0, learning_rate=3e-4,
        n_steps=n_steps, batch_size=min(512,n_steps), n_epochs=n_epochs,
        gamma=PROTOCOL['gamma'], gae_lambda=PROTOCOL['gae_lambda'],
        clip_range=.2, ent_coef=.001, vf_coef=.5, max_grad_norm=.5, target_kl=.03,
        rollout_buffer_class=PreciseBuffer, policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    plant = native.VerticalMuscles(native.VerticalConfig(variant=4));plant.reset()
    mean = plant.activation.copy()
    with torch.no_grad():
        model.policy.action_net.bias.copy_(torch.tensor(np.log(np.expm1(
            np.r_[10*mean,10*(1-mean)]-.05)),dtype=torch.float32))
    model.initialization = dict(seed=0,fresh=True,mean=mean.tolist(),base_concentration=10.,
        actor_parameters_with_head=sum(p.numel() for m in (model.policy.mlp_extractor.policy_net,model.policy.action_net) for p in m.parameters()),
        critic_parameters_with_head=sum(p.numel() for m in (model.policy.mlp_extractor.value_net,model.policy.value_net) for p in m.parameters()))
    obs,_ = env.reset(seed=0)
    model._last_obs = obs[None];model._last_episode_starts = np.ones(1,dtype=bool)
    model.get_env().envs[0].needs_reset = False
    return model,env


def evaluate(model,dataset,split='validation',*,deterministic=True,seeds=(0,),samples=True,starts=(0,120)):
    outer = random.getstate(),np.random.get_state(),torch.get_rng_state()
    env = KinematicEnv(dataset,split);rows=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for i,clip in enumerate(env.bundle['records'][split]):
                for start in starts:
                    obs,_ = env.reset(seed=seed,options=dict(clip_index=i,start_frame=start))
                    trace=[];costs=[]
                    while not env.done:
                        action,_ = model.predict(obs,deterministic=deterministic)
                        obs,_,_,_,info = env.step(action)
                        if not info['reward_boundary'] and not env.done:continue
                        costs.append(info['cost'] if info['reward_boundary'] else native.MAX_COST)
                        trace.append([info['time_s'],info['q_m'],info['v_m_s'],
                            info['target_q_m'],info['target_v_m_s'],*action,*info['activation'],*info['tendon_force_N']])
                    a=np.asarray(trace);qr,vr=np.sqrt(np.mean((a[:,1:3]-a[:,3:5])**2,axis=0))
                    span=float(np.ptp(a[:,3]));moving=span>=.005
                    gain=float(np.ptp(a[:,1])/span) if moving else None
                    corr=float(np.corrcoef(a[:,1],a[:,3])[0,1]) if moving and a[:,1].std()>1e-12 else 0.
                    passed=not info['physical_failure'] and qr<=.005 and vr<=.01 and (
                        not moving or (.5<=gain<=1.5 and corr>=.5))
                    rows.append(dict(name=clip['name'],family=clip['family'],start_frame=start,seed=seed,
                        failed=info['physical_failure'],passed=bool(passed),physical_steps=env.micro_step,
                        control_decisions=env.micro_step,mse=float((sum(costs)+native.MAX_COST*(120-len(costs)))/120),
                        q_rmse_mm=float(qr*1000),v_rmse_mm_s=float(vr*1000),moving=moving,gain=gain,
                        correlation=corr,samples=trace if samples else []))
    finally:
        env.close();random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    return dict(split=split,deterministic=deterministic,seeds=list(seeds),starts=list(starts),
        successes=sum(r['passed'] for r in rows),total=len(rows),failures=sum(r['failed'] for r in rows),
        mean_profile_mse=float(np.mean([r['mse'] for r in rows])),
        q_rmse_mm=float(np.mean([r['q_rmse_mm'] for r in rows])),
        v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows])),cases=rows)


def combined(train,dev):
    rows=train['cases']+dev['cases']
    return dict(mean_profile_mse=float(np.mean([r['mse'] for r in rows])),
        successes=sum(r['passed'] for r in rows),total=len(rows),failures=sum(r['failed'] for r in rows))


def contract(dataset):
    result=copy.deepcopy(timing.contract(dataset))
    # Replace, rather than append, the obsolete fiber task and observation description.
    result.update(schema=SCHEMA,protocol=PROTOCOL,architecture='actor28->2x32 SiLU->Beta2; critic29->4x128 SiLU->normalized V')
    result['observation_names']=['target_q_m/.05','target_v_m_s/.1']+list(result['observation_names'][4:])
    result['actor_observation_indices']=list(range(ACTOR_SIZE))
    result['critic_observation_indices']=list(range(OBS_SIZE))
    result['tracking']=dict(q_scale_m=.005,v_scale_m_s=.01,cost='0.5*q_error^2+0.5*v_error^2, normalized',
        reward='1-min(cost,25) at20ms boundaries, zero elsewhere; remaining boundaries failure penalty')
    for path in (Path(__file__),ROOT/'scripts/train_vertical_kinematic_servo.py',ROOT/'docs/muscle-kinematic-ppo-protocol.md'):
        result['sources'][str(path.relative_to(ROOT))]=sha256(path)
    return json.loads(json.dumps(result))


def save(model,env,path):
    path=Path(path);vec=model.get_env()
    model.servo_contract=contract(env.dataset);model.dataset_path=env.dataset
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards),seeds=vec._seeds,options=vec._options)
    temporary=path.with_name('.'+path.stem+'.writing.zip');model.save(temporary)
    sidecar=Path(str(temporary)+'.metadata.json')
    sidecar.write_text(json.dumps(dict(contract=model.servo_contract,dataset_path=env.dataset,
        trained_steps=model.num_timesteps,checkpoint_sha256=sha256(temporary),policy_sha256=parameter_hash(model.policy)),indent=2)+'\n')
    os.replace(temporary,path);os.replace(sidecar,Path(str(path)+'.metadata.json'))


def load(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    expected=json.loads(json.dumps(contract(meta['dataset_path'])))
    if meta['contract']!=expected or sha256(path)!=meta['checkpoint_sha256']:
        raise ValueError('Kinematic servo checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=KinematicEnv(meta['dataset_path'])
    model=DirectPPO.load(path,env=env,device='cpu',force_reset=False)
    if model.servo_contract!=expected or model.num_timesteps!=meta['trained_steps'] or parameter_hash(model.policy)!=meta['policy_sha256']:
        raise ValueError('Kinematic servo checkpoint identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);vec=model.get_env()
    vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.install_exploration()
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
