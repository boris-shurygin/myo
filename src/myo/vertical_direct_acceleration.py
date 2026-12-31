"""ADS01: direct acceleration PPO, independent of a motion discriminator."""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.utils import explained_variance

from . import vertical_acceleration_native_single as native
from . import vertical_acceleration_short as short
from . import vertical_acceleration_protocol as baseline
from .vertical_acceleration_window import (PreciseBeta, PreciseBuffer, ComputeLinear,
                                           precise_mlp, precise_linear)
from .policy_beta import BetaExcitationPolicy
from .vertical_calm_value import ValueHead, ValueSettings
from .vertical_motion import VerticalMotionEnv
from .vertical_motion_ppo import MotionPPO, beta64, parameter_hash
from .vertical_muscles import VerticalConfig, VerticalMuscles
from .train_vertical_ppo import write_json

SCHEMA = 'myo.direct_acceleration_style.lower.v1'
DT, PREP, SCALE, OBS_SIZE = .02, .1, .1, 15
OFFSETS = np.array([0., .04, .08])
PROTOCOL = copy.deepcopy(baseline.PROTOCOL)
PROTOCOL.update(study='ACC-DIRECT-STYLE-01', version='1.0', run_id='ADS01',
    reward_kind='direct', discriminator_budget=0,
    reward='-((actual_acceleration-reference_interval_acceleration)/.1)^2; prep0; failure-10',
    discriminator='absent from lower', interface='state12; a_goals_0_40_80ms/.1',
    goal='L0 native witness, then L1 nine short profiles with physical-context transfer',
    success='all mean cases NRMSE<=.3; nonzero gain .75..1.25; zero RMSE<=.03; no failures',
    selection='physical failures then macro normalized acceleration MSE; no terminal q/v')


def contexts(stage, split):
    if stage == 'native':
        return ((0., 0., 1.),)
    return {
        'train': ((-.02,-.015,.75),(0.,0.,1.),(.02,.015,1.25),(-.02,.015,1.25),(.02,-.015,.75)),
        'validation': ((-.01,-.01,.85),(.01,.01,1.15),(0.,0.,1.)),
        'test': ((-.015,.012,.9),(.015,-.012,1.1),(0.,0.,1.)),
    }[split]


def skills(stage):
    return native.skills() if stage == 'native' else short.skills()


def target(stage, skill_id, time, tempo=1., dt=DT):
    skill = skills(stage)[skill_id]
    phase = (np.asarray(time, dtype=float)-PREP)*tempo/skill.duration_s
    rate = tempo/skill.duration_s
    if stage == 'native':
        value = native.interval(skill, phase, rate, dt)
    else:
        value = short.interval(skill, phase, rate, dt)
    return np.asarray(value, dtype=float)


class DirectEnv(gym.Env):
    state_observation = VerticalMotionEnv.state_observation

    def __init__(self, stage='native', split='train'):
        self.stage, self.split = stage, split
        self.physical = VerticalMuscles(VerticalConfig(variant=4))
        self.action_space = spaces.Box(0., 1., (2,), dtype=np.float64)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32)
        self.previous = self.physical.excitation.copy()
        self.remaining, self.episode = [], -1
        self.skill_id,self.tempo = 0,1.
        gym.Env.reset(self,seed=0)
        self.done = True

    def observation(self):
        goals = target(self.stage,self.skill_id,self.physical.time+OFFSETS,self.tempo)
        return np.r_[self.state_observation(),goals/SCALE].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.remaining = []
        bank = contexts(self.stage,self.split)
        if options:
            self.skill_id = options['skill_id']
            q,v,self.tempo = options['context']
        else:
            if not self.remaining:
                self.remaining = self.np_random.permutation(len(skills(self.stage))*len(bank)).tolist()
            case = self.remaining.pop()
            self.skill_id = case % len(skills(self.stage))
            q,v,self.tempo = bank[case//len(skills(self.stage))]
        self.physical.reset(q)
        self.physical.data.qvel[0] = v
        mujoco.mj_forward(self.physical.model,self.physical.data)
        self.previous = self.physical.excitation.copy()
        self.done = False
        self.episode += 1
        return self.observation(), {}

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the finite acceleration task')
        start,velocity = self.physical.time,self.physical.velocity
        failed = False
        try:
            self.physical.step(action)
        except RuntimeError as error:
            if 'left the benchmark workspace' not in str(error):
                raise
            failed = True
        elapsed = self.physical.time-start
        actual = (self.physical.velocity-velocity)/elapsed
        desired = float(target(self.stage,self.skill_id,start,self.tempo,elapsed))
        scored = start >= PREP-1e-9
        reward = -((actual-desired)/SCALE)**2 if scored else 0.
        end = PREP+skills(self.stage)[self.skill_id].duration_s/self.tempo
        self.done = bool(failed or self.physical.time >= end-1e-9)
        self.previous = np.asarray(action).copy()
        info = dict(physical_failure=failed, scored=scored, acceleration_m_s2=actual,
            target_acceleration_m_s2=desired, interval_start_s=start, interval_dt_s=elapsed,
            q_m=self.physical.position,v_m_s=self.physical.velocity,physical_episode_id=self.episode)
        return self.observation(),float(reward-10*failed),self.done,False,info

    def snapshot(self):
        return dict(physical=self.physical.snapshot(),previous=self.previous.copy(),stage=self.stage,
            split=self.split,skill_id=self.skill_id,tempo=self.tempo,remaining=self.remaining.copy(),
            episode=self.episode,done=self.done,rng=copy.deepcopy(self.np_random.bit_generator.state))

    def restore(self, saved):
        self.physical.restore(saved['physical'])
        for key in ('previous','stage','split','skill_id','tempo','remaining','episode','done'):
            setattr(self,key,copy.deepcopy(saved[key]))
        self.np_random.bit_generator.state = saved['rng']


class DirectExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Identity()  # No motion encoder, including in the KL/gradient instrumentation.
        self.predictor = precise_mlp(8,(128,)*4).requires_grad_(False)
        self.actor_private = precise_mlp(OBS_SIZE,(128,128))
        self.critic_private = precise_mlp(OBS_SIZE,(128,128))
        self.policy_net = precise_mlp(256,(128,128))
        self.value_net = precise_mlp(256,(128,128))
        self.latent_dim_pi = self.latent_dim_vf = 128

    def forward_actor(self,x):
        with torch.no_grad():
            body = self.predictor(x[:,:8])
        return self.policy_net(torch.cat((self.actor_private(x),body),-1))

    def forward_critic(self,x):
        with torch.no_grad():
            body = self.predictor(x[:,:8])
        return self.value_net(torch.cat((self.critic_private(x),body),-1))

    def forward(self,x):
        return self.forward_actor(x),self.forward_critic(x)


class DirectPolicy(BetaExcitationPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != OBS_SIZE:
            raise ValueError('Direct acceleration observation contract mismatch')
        self.mlp_extractor = DirectExtractor().to(self.device)

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        self.action_net = precise_linear(self.action_net)
        self.value_net = ValueHead(precise_linear(self.value_net),ValueSettings(normalized=True))
        self.optimizer = self.optimizer_class([p for p in self.parameters() if p.requires_grad],
            lr=lr_schedule(1),**self.optimizer_kwargs)
        self.action_dist = PreciseBeta()


class DirectPPO(MotionPPO):
    def _setup_model(self):
        super()._setup_model()
        self.concentration = getattr(self,'concentration',1.)
        self.install_exploration()

    def install_exploration(self):
        self.policy.action_dist = PreciseBeta(self.concentration)

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        buffer = self.rollout_buffer
        obs = torch.as_tensor(buffer.observations.reshape(-1,self.policy.features_dim))
        action_dim = self.action_space.shape[0]
        with torch.no_grad():
            old = beta64(self.policy.get_distribution(obs).distribution)
            logp = self.policy.evaluate_actions(obs,torch.tensor(buffer.actions.reshape(-1,action_dim)))[1]
            ratio_error = float(((logp-torch.tensor(buffer.log_probs.reshape(-1))).exp()-1).abs().max())
        if ratio_error > 1e-8:
            raise FloatingPointError(f'Unchanged policy likelihood mismatch: {ratio_error}')
        head = self.policy.value_net
        head.update(buffer.returns,self.policy)
        scale = float(head.scale)
        clip = self.clip_range(self._current_progress_remaining)
        before = self.accepted_steps
        divergences,rejected,losses = [],[],[]
        proceed = True
        for _ in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                values,log_prob,entropy = self.policy.evaluate_actions(batch.observations,batch.actions)
                advantage = batch.advantages
                advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio = (log_prob-batch.old_log_prob).exp()
                actor_loss = -torch.minimum(advantage*ratio,advantage*ratio.clamp(1-clip,1+clip)).mean()
                value_loss = (values.flatten()-batch.returns).square().mean()/scale**2
                loss = actor_loss+self.vf_coef*value_loss-self.ent_coef*entropy.mean()
                accepted,kl,_,_ = self.guarded_step(loss,obs,old)
                if not accepted:
                    rejected.append(kl if np.isfinite(kl) else None)
                    proceed = False
                    break
                divergences.append(kl)
                losses.append([float(actor_loss.detach()),float(value_loss.detach()),float(entropy.mean().detach())])
            self._n_updates += 1
            if not proceed:
                break
        with torch.no_grad():
            distribution = self.policy.get_distribution(obs).distribution
            values = self.policy.predict_values(obs).flatten().numpy()
        ev = float(explained_variance(values,buffer.returns.flatten()))
        self.last_audit = dict(accepted_steps=self.accepted_steps-before,rejected_kl=rejected,
            max_accepted_kl=max(divergences,default=0.),ratio_recompute_max_error=ratio_error,
            action_mean=distribution.mean.mean(0).numpy().tolist(),action_std=distribution.stddev.mean(0).numpy().tolist(),
            reward_mean=float(buffer.rewards.mean()),critic_explained_variance=ev if np.isfinite(ev) else None,
            value_mean=float(head.mean),value_scale=scale,value_count=float(head.count),
            losses=np.mean(losses,axis=0).tolist() if losses else None)
        self.logger.record('train/exact_kl',self.last_audit['max_accepted_kl'])


def make_model(predictor, identity, *, n_steps=1024, n_epochs=10):
    env = DirectEnv()
    model = DirectPPO(DirectPolicy,env,device='cpu',seed=0,learning_rate=3e-4,
        n_steps=n_steps,batch_size=128,n_epochs=n_epochs,gamma=.99,gae_lambda=.95,
        clip_range=.2,ent_coef=.001,vf_coef=.5,max_grad_norm=.5,target_kl=.03,
        rollout_buffer_class=PreciseBuffer,policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    model.policy.mlp_extractor.predictor.load_state_dict(predictor.encoder.state_dict())
    env.physical.reset()
    with torch.no_grad():
        mean = env.physical.activation.copy()
        bias = np.log(np.expm1(np.r_[10*mean,10*(1-mean)]-.05))
        model.policy.action_net.bias.copy_(torch.tensor(bias,dtype=torch.float32))
    model.predictor_identity = identity
    model.initialization = dict(mean=mean.tolist(),base_concentration=10.,seed=0,
        actor_fresh=True,critic_fresh=True,motion_encoder=False,body_identity=identity)
    return model,env


def evaluate(model, stage, split='validation', *, deterministic=True, seeds=(0,)):
    outer = random.getstate(),np.random.get_state(),torch.get_rng_state()
    rows = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for skill_id,skill in enumerate(skills(stage)):
                for context in contexts(stage,split):
                    env = DirectEnv(stage,split)
                    obs,_ = env.reset(seed=seed,options=dict(skill_id=skill_id,context=context))
                    samples = []
                    while not env.done:
                        action,_ = model.predict(obs,deterministic=deterministic)
                        obs,_,_,_,info = env.step(action)
                        samples.append([info['interval_start_s'],info['acceleration_m_s2'],
                            info['target_acceleration_m_s2'],info['q_m'],info['v_m_s'],*action])
                    a = np.asarray(samples)
                    selected = a[:,0]>=PREP-1e-9
                    actual,desired = a[selected,1],a[selected,2]
                    if stage == 'native':
                        norm = float(np.sqrt(np.mean((np.diff(native.witness()['velocities'])[5:]/DT)**2)))
                    else:
                        norm = max(1e-12,float(np.sqrt(np.mean((skill.features()*SCALE)**2))))
                    zero = skill.family == 'coast'
                    if zero:
                        norm = SCALE
                    mse = float(np.mean((actual-desired)**2)) if len(actual) else 1e12
                    gain = float(actual@desired/max(float(desired@desired),1e-15)) if len(actual) else 0.
                    active = abs(desired)>=.02
                    active_nrmse = float(np.sqrt(np.mean((actual[active]-desired[active])**2)/np.mean(desired[active]**2))) if active.any() else None
                    passed = not info['physical_failure'] and np.sqrt(mse)/norm<=.3 and (zero or .75<=gain<=1.25)
                    if stage == 'native':
                        passed = passed and active_nrmse is not None and active_nrmse<=.3
                    rows.append(dict(skill=skill.name,context=list(context),seed=seed,failed=info['physical_failure'],
                        mse=mse/norm**2,rmse_m_s2=float(np.sqrt(mse)),nrmse=float(np.sqrt(mse)/norm),
                        active_nrmse=active_nrmse,gain=gain,passed=bool(passed),samples=samples))
                    env.close()
    finally:
        random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    m = float(np.mean([r['mse'] for r in rows]))
    return dict(stage=stage,split=split,mean_profile_mse=m,successes=sum(r['passed'] for r in rows),
        total=len(rows),failures=sum(r['failed'] for r in rows),cases=rows)


def contract(identity):
    paths = [Path(__file__),Path(__file__).parents[2]/'scripts/train_direct_acceleration_style.py']
    paths += [Path(__file__).with_name(name+'.py') for name in (
        'vertical_muscles','muscle','delay','vertical_motion','vertical_acceleration_native_single',
        'vertical_acceleration_short','vertical_acceleration_fraction','vertical_acceleration_window',
        'vertical_calm_value','vertical_motion_ppo','policy_beta')]
    return dict(schema=SCHEMA,protocol=PROTOCOL,physics=asdict(VerticalConfig(variant=4)),
        observation_order='state12; reference_interval_accelerations_at_0_40_80ms/.1',
        action_order=['upper_excitation','lower_excitation'],body_identity=identity,
        native_reference_sha256=hashlib.sha256(native.witness()['velocities'].tobytes()).hexdigest(),
        bank=[asdict(s) for s in short.skills()],
        sources={str(p.relative_to(Path(__file__).parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def save(model, env, path):
    path = Path(path)
    vec = model.get_env()
    model.direct_contract = contract(model.predictor_identity)
    model.runtime_checkpoint = dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards),seeds=vec._seeds,options=vec._options)
    temp = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temp)
    metadata = dict(contract=model.direct_contract,trained_steps=model.num_timesteps,
        checkpoint_sha256=hashlib.sha256(temp.read_bytes()).hexdigest(),policy_sha256=parameter_hash(model.policy))
    sidecar,temp_sidecar = Path(str(path)+'.metadata.json'),Path(str(temp)+'.metadata.json')
    write_json(temp_sidecar,metadata)
    os.replace(temp,path);os.replace(temp_sidecar,sidecar)


def load(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.metadata.json').read_text())
    outer = random.getstate(),np.random.get_state(),torch.get_rng_state()
    expected = json.loads(json.dumps(contract(meta['contract']['body_identity'])))
    if meta['contract']!=expected or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']:
        raise ValueError('Direct acceleration checkpoint contract mismatch')
    env = DirectEnv()
    model = DirectPPO.load(path,env=env,device='cpu',force_reset=False)
    if model.direct_contract!=expected or model.num_timesteps!=meta['trained_steps'] or parameter_hash(model.policy)!=meta['policy_sha256']:
        raise ValueError('Direct acceleration policy identity mismatch')
    saved = model.runtime_checkpoint
    env.restore(saved['environment'])
    vec = model.get_env()
    vec._seeds,vec._options = saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards = env.done,saved['monitor_rewards']
    model.install_exploration()
    rng = (saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
