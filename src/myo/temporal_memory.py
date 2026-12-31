"""Causal multi-timescale sensory/issued-command memory over the frozen S study."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

from gymnasium import spaces
import numpy as np
import torch

from . import motion_similarity_hold_ppo as baseline
from . import motion_similarity as s
from .vertical_acceleration_window import ComputeLinear

ROOT, native = baseline.ROOT, baseline.native
previous, control = baseline, baseline.control
PROTOCOL = ROOT/'docs/temporal-memory-protocol.md'
SCHEMA = 'myo.temporal_memory.v1'
OUT = ROOT/'runs/temporal_memory/TM01'
INTERVAL, CAP, ARRAYS = baseline.INTERVAL, baseline.CAP, baseline.ARRAYS
ScoreWindow, Monitor = baseline.ScoreWindow, baseline.Monitor
configure, rank = baseline.configure, baseline.rank
family_errors, reward_hashes = baseline.family_errors, baseline.reward_hashes
TAUS = np.array([.05, .15, .5], dtype=np.float64)
SCALES = np.array([.05, .1, .05, .1], dtype=np.float64)
OBSERVATION_SIZE = 73
SOURCES = tuple(dict.fromkeys((PROTOCOL, Path(__file__), ROOT/'scripts/train_temporal_memory.py',
                              ROOT/'scripts/evaluate_temporal_memory.py', *baseline.SOURCES)))


def smooth(memory, features, dt=native.DT):
    decay = np.exp(-dt/TAUS)[:, None]
    return decay*memory+(1-decay)*features[None]


class WindowEnv(baseline.WindowEnv):
    def __init__(self, *args, **kwargs):
        self.memory = np.zeros((3, 4), dtype=np.float64)
        self.memory_ready, self.memory_updates = False, 0
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,), dtype=np.float32)

    def sensed_features(self):
        target = native.TARGET_CENTER+self.world.targets[0, -1]*native.TARGET_SCALE
        return np.r_[self.physical.position, self.physical.velocity, target].astype(np.float64)

    def initialize_memory(self):
        if self.reference_start:
            # Only the actual prefix preceding the restored RSI state is used.
            present = self.world.snapshot()
            try:
                self.world.restore(copy.deepcopy(self.original_starts['train'][self.context_id]))
                initial = self.sensed_features()
            finally:
                self.world.restore(present)
            self.memory = np.repeat(initial[None], 3, axis=0)
            demo = next(d for d in self.data['demonstrations']['train']
                        if d['skill'] == self.skill_id and d['context'] == self.context_id)
            for row in np.asarray(demo['trace'])[:20]:
                self.memory = smooth(self.memory, np.asarray(row[1:5], dtype=np.float64))
            self.memory_updates = 20
        else:
            self.memory = np.repeat(self.sensed_features()[None], 3, axis=0)
            self.memory_updates = 0
        self.memory_ready = True

    def observation(self):
        if not self.memory_ready:
            self.initialize_memory()
        original = super().observation()
        return np.r_[original[:60], (self.memory/SCALES).ravel(), original[-1]].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        self.memory_ready = False
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if not self.memory_ready:
            self.initialize_memory()
        _, reward, terminated, truncated, info = super().step(action)
        self.memory = smooth(self.memory, self.sensed_features())
        self.memory_updates += 1
        info['temporal_memory_si'] = self.memory.copy()
        return self.observation(), reward, terminated, truncated, info

    def snapshot(self):
        return {**super().snapshot(), 'memory': self.memory.copy(),
                'memory_ready': self.memory_ready, 'memory_updates': self.memory_updates}

    def restore(self, saved):
        if np.asarray(saved['memory']).shape != (3, 4):
            raise ValueError('Different temporal memory layout')
        super().restore(saved)
        self.memory = np.asarray(saved['memory'], dtype=np.float64).copy()
        self.memory_ready, self.memory_updates = saved['memory_ready'], saved['memory_updates']


class Extractor(baseline.control.Extractor):
    def __init__(self):
        super().__init__()
        self.actor_memory = ComputeLinear(12, 128, bias=False)
        self.value_memory = ComputeLinear(12, 128, bias=False)

    def forward_actor(self, x):
        original = torch.cat((x[:, :18], self.encode(x)), -1)
        h = self.policy_net[0](original)+self.actor_memory(x[:, 60:72])
        for i in range(1, len(self.policy_net)):
            h = self.policy_net[i](h)
        return h

    def forward_critic(self, x):
        original = torch.cat((x[:, :18], self.encode(x).detach(), x[:, -1:]), -1)
        h = self.value_net[0](original)+self.value_memory(x[:, 60:72])
        for i in range(1, len(self.value_net)):
            h = self.value_net[i](h)
        return h


class Policy(baseline.control.Policy):
    def _build_mlp_extractor(self):
        if self.features_dim != OBSERVATION_SIZE:
            raise ValueError('Temporal memory requires state18+reference42+memory12+horizon1')
        self.mlp_extractor = Extractor().to(self.device)


class WindowPPO(baseline.WindowPPO):
    pass


def verify(model):
    baseline.verify(model)
    if model.observation_space.shape != (OBSERVATION_SIZE,):
        raise ValueError('Wrong temporal observation size')
    for layer in (model.policy.mlp_extractor.actor_memory, model.policy.mlp_extractor.value_memory):
        if layer.weight.shape != (128, 12) or layer.bias is not None:
            raise ValueError('Wrong temporal memory projection')


def fresh(dataset, lower, lower_id, data):
    control, old = baseline.fresh(dataset, lower, lower_id, data)
    registered = json.loads((baseline.OUT/'initial.zip.metadata.json').read_text())
    assert native.parameter_hash(control.policy) == registered['policy_sha']
    env = WindowEnv(dataset, lower, lower_id, data)
    model = WindowPPO(Policy, env, device='cpu', seed=0, learning_rate=3e-4, n_steps=1024,
        batch_size=128, n_epochs=10, gamma=1., gae_lambda=.95, clip_range=.2, ent_coef=.001,
        vf_coef=.5, max_grad_norm=.5, target_kl=.03, rollout_buffer_class=native.base.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
                          optimizer_kwargs=dict(alpha=.99, eps=1e-5, momentum=0., weight_decay=0.)))
    result = model.policy.load_state_dict(control.policy.state_dict(), strict=False)
    assert set(result.missing_keys) == {'mlp_extractor.actor_memory.weight', 'mlp_extractor.value_memory.weight'}
    assert not result.unexpected_keys
    with torch.no_grad():
        model.policy.mlp_extractor.actor_memory.weight.zero_()
        model.policy.mlp_extractor.value_memory.weight.zero_()
    for name in ('discriminator', 'reward_encoder', 'similarity'):
        getattr(model, name).load_state_dict(getattr(control, name).state_dict(), strict=True)
        getattr(model, name).eval().requires_grad_(False)
    model.reward_kind = 'family'
    model.origin = dict(parent_steps=0, parent_PPO=0, parent_D=0, parent_sha=None,
        initialization='fresh seed0; all common initial weights matched MHP01; zero memory projections',
        common_initial_policy_sha=registered['policy_sha'], extra_trainable_parameters=3072,
        reward_path=str(baseline.REWARD.relative_to(ROOT)), reward_sha=s.sha(baseline.REWARD))
    model.study = dict(status='running', stop_reason=None, events=[], elapsed_s=0.)
    model.bind(env); old.close()
    verify(model)
    assert not model.policy.optimizer.state and float(model.policy.value_net.count) == 0
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    return model, env


def contract(dataset, lower_id):
    return dict(schema=SCHEMA, study='TEMPORAL-MEMORY-01', version='1.0', base='PPO-MUSCLE-1.0',
        control_contract=baseline.contract(dataset, lower_id), native_contract=native.contract(dataset, lower_id),
        changed_factor='causal EMA q/v/issued q/v, tau50/150/500ms; zero initialized input projections',
        observation='state18+canonical42+memory12+critic_only_remaining1',
        memory=dict(taus_s=TAUS.tolist(), feature_names=['q_m','v_m_s','issued_q_m','issued_v_m_s'],
            observation_scales=SCALES.tolist(), update='post interval observed features once per20ms',
            initialization='rest actual x; RSI original state plus past20 recorded transitions only',
            checkpoint='SI memory3x4; initialized flag; updates counter'),
        architecture=dict(hidden=[128,128], extra_first_layer_weights=3072, BPTT=False),
        motor_cap=CAP, evaluation_interval=INTERVAL,
        sources={str(p.relative_to(ROOT)): s.sha(p) for p in SOURCES})


def save(model,env,path):
    path=Path(path);vec=model.get_env();model.study_contract=contract(env.dataset,env.lower_identity)
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards),seeds=copy.deepcopy(vec._seeds),options=copy.deepcopy(vec._options))
    temporary=path.with_name('.'+path.stem+'.writing.zip');model.save(temporary)
    s.write(Path(str(temporary)+'.metadata.json'),dict(contract=model.study_contract,steps=model.num_timesteps,
        sha=s.sha(temporary),policy_sha=native.parameter_hash(model.policy),reward_sha=reward_hashes(model)))
    os.replace(temporary,path);os.replace(Path(str(temporary)+'.metadata.json'),Path(str(path)+'.metadata.json'))


def load(path,lower,lower_id,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset,data=native.ServoDataset(),native.read_data();expected=contract(dataset,lower_id)
    if meta['contract']!=expected or meta['sha']!=s.sha(path):raise ValueError('Temporal memory checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=WindowEnv(dataset,lower,lower_id,data)
    model=WindowPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.study_contract!=expected or model.num_timesteps!=meta['steps'] or
        native.parameter_hash(model.policy)!=meta['policy_sha'] or reward_hashes(model)!=meta['reward_sha']):
        raise ValueError('Temporal memory runtime checkpoint mismatch')
    verify(model);Monitor(**model.study['monitor'])
    if native.parameter_hash(model.similarity) != native.parameter_hash(baseline.read_reward()):
        raise ValueError('Saved reward differs from registered hold S')
    saved=model.runtime_checkpoint;env.restore(saved['environment'])
    model.bind(env);model.install_exploration()
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta


@torch.no_grad()
def evaluate(model,dataset,lower,lower_id,data,split='dev',*,oracle=False,deterministic=True,seeds=(0,),samples=True):
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=WindowEnv(dataset,lower,lower_id,data,split);env.reward_evaluator=None if oracle else model.style_reward
    reports=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for skill in range(5):
                for context in range(len(native.CONTEXTS[split])):
                    def choose(obs):
                        if oracle:
                            target=native.profile(env.start_q,skill,(env.steps+1)*native.DT)
                            return native.control.oracle_action(env.physical.position,target)
                        return model.predict(obs,deterministic=deterministic)[0]
                    env.burnin_predictor=choose
                    obs,_=env.reset(seed=seed,options=dict(skill=skill,context=context,reference_start=False))
                    trace=[];clipped=0
                    while not env.done:
                        obs,reward,terminated,_,info=env.step(choose(obs));clipped+=info['q_target_clipped']
                        trace.append(native.row(env,info['target'],reward,info['physical_failure']))
                    a=np.asarray(trace);selected=a[:,13]>env.window.start_step
                    failed=bool(a[:,10].any())
                    part=a[selected] if selected.any() else a[-1:];v=part[:,2];speed=native.SPEEDS[skill]
                    rmse=float(np.sqrt(np.mean((v-speed)**2)));gain=float(v.mean()/speed) if speed else None
                    boundary=a[a[:,13]==env.window.start_step,1]
                    if len(boundary)!=1:
                        if not failed:raise RuntimeError('Missing score-window boundary state')
                        boundary=np.array([env.start_q])
                    drift=float(part[-1,1]-boundary[0]);span=float(np.ptp(np.r_[boundary,part[:,1]]))
                    M=float(np.mean(((v-speed)/.005)**2))+100*failed
                    if not speed:M+=(drift/.003)**2
                    passed=not failed and rmse<=(.004 if skill>=3 else .003)
                    passed=bool(passed and (.5<=gain<=1.5 if speed else abs(drift)<=.003 and span<=.003))
                    ret=float(a[:,9].sum());quality=ret+10*failed
                    reports.append(dict(name=native.NAMES[skill],skill=skill,split=split,context=context,seed=seed,
                        failed=failed,passed=passed,M=M,v_rmse_mm_s=rmse*1000,v_mean_mm_s=float(v.mean()*1000),
                        gain=gain,drift_mm=drift*1000,span_mm=span*1000,q0_mm=env.start_q*1000,
                        scoring_q0_mm=float(boundary[0]*1000),window_score=None if oracle else quality,
                        reward_sum=ret,clipped_commands=clipped,samples=trace if samples else [],
                        burnin=copy.deepcopy(env.burnin_trace) if samples else []))
    finally:
        env.close();random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    return dict(split=split,steps=model.num_timesteps,deterministic=deterministic,oracle=oracle,
        mean_profile_mse=float(np.mean([r['M'] for r in reports])),successes=sum(r['passed'] for r in reports),
        total=len(reports),failures=sum(r['failed'] for r in reports),
        mean_window_score=None if oracle else float(np.mean([r['window_score'] for r in reports])),
        families={name:dict(successes=sum(r['passed'] for r in reports if r['name']==name),
                           total=sum(r['name']==name for r in reports)) for name in native.NAMES},cases=reports)


def monitor_panel(model,dataset,lower,lower_id,data):
    panels=[evaluate(model,dataset,lower,lower_id,data,split) for split in ('train','dev')]
    cases=[r for p in panels for r in p['cases']]
    return dict(steps=model.num_timesteps,mean_profile_mse=float(np.mean([r['M'] for r in cases])),
        successes=sum(r['passed'] for r in cases),total=len(cases),failures=sum(r['failed'] for r in cases),
        mean_window_score=float(np.mean([r['window_score'] for r in cases])),
        families={name:dict(successes=sum(r['passed'] for r in cases if r['name']==name),
                           total=sum(r['name']==name for r in cases)) for name in native.NAMES},cases=cases)
