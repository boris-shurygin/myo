"""Finite skill windows with averaged stationary S and a critic-only horizon."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random

from gymnasium import spaces
import numpy as np
import torch

from . import motion_similarity_fresh as previous
from . import motion_similarity as s
from .vertical_acceleration_protocol import PROTOCOL as DEFAULT
from .vertical_acceleration_window import precise_mlp

native, ROOT = previous.native, previous.ROOT
PROTOCOL=ROOT/'docs/motion-similarity-window-protocol.md'
SCHEMA='myo.motion_similarity_window.v1'
OUT=ROOT/'runs/motion_similarity_window/MW01'
INTERVAL,CAP,ARRAYS=previous.INTERVAL,previous.CAP,previous.ARRAYS
Monitor,configure,rank=previous.Monitor,previous.configure,previous.rank
family_errors,reward_hashes=previous.family_errors,previous.reward_hashes
SOURCES=tuple(dict.fromkeys((PROTOCOL,Path(__file__),ROOT/'scripts/train_motion_similarity_window.py',
                            *previous.SOURCES)))


@dataclass(frozen=True)
class ScoreWindow:
    start_s: float=.4
    end_s: float=.9

    def __post_init__(self):
        if not (0 <= self.start_s < self.end_s and self.end_step > 20):
            raise ValueError('Window must extend past the registered RSI frame')
        for value in (self.start_s,self.end_s):
            if not np.isclose(value/native.DT,round(value/native.DT)):
                raise ValueError('Score boundaries must align with middle decisions')

    @property
    def start_step(self):return round(self.start_s/native.DT)
    @property
    def end_step(self):return round(self.end_s/native.DT)
    @property
    def count(self):return self.end_step-self.start_step


WINDOWS={name:ScoreWindow() for name in native.NAMES}


class WindowEnv(native.SkillEnv):
    def __init__(self,*args,windows=None,**kwargs):
        self.windows=dict(WINDOWS if windows is None else windows)
        if set(self.windows)!=set(native.NAMES):raise ValueError('One window per canonical skill required')
        # RSI starts at400ms; never normalize by samples that cannot be observed.
        if any(w.start_step < 20 for w in self.windows.values()):
            raise ValueError('Scoring must start at or after the registered RSI frame')
        super().__init__(*args,**kwargs)
        self.observation_space=spaces.Box(-np.inf,np.inf,(61,),dtype=np.float32)

    @property
    def window(self):return self.windows[native.NAMES[self.skill_id]]

    @property
    def reference_step(self):return self.steps+(20 if self.reference_start else 0)

    def observation(self):
        remaining=max(0,self.window.end_step-self.reference_step)*native.DT
        return np.r_[super().observation(),remaining].astype(np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed,options=options)
        self.scored_steps=self.window.end_step-(20 if self.reference_start else self.warmup_steps)
        self.done=False
        return self.observation(),{}

    def step(self,action):
        obs,_,failed,_,info=super().step(action)
        active=self.window.start_step < self.reference_step <= self.window.end_step
        reward=(info['style_reward']/self.window.count if active else 0.)-10*failed
        ended=self.reference_step>=self.window.end_step
        self.done=bool(failed or ended)
        info.update(score_active=active,score_count=self.window.count,
            reference_step=self.reference_step,remaining_seconds=float(obs[-1]),
            learning_reward=float(reward),skill_terminal=bool(ended and not failed))
        return obs,float(reward),self.done,False,info


class Extractor(native.base.Extractor):
    def __init__(self):
        super().__init__()
        self.value_net=precise_mlp(27,(128,128))

    def encode(self,x):return self.encoder(x[:,18:60])

    def forward_critic(self,x):
        return self.value_net(torch.cat((x[:,:18],self.encode(x).detach(),x[:,60:61]),-1))


class Policy(native.base.Policy):
    def _build_mlp_extractor(self):
        if self.features_dim!=61:raise ValueError('Finite windows require state18+reference42+critic horizon1')
        self.mlp_extractor=Extractor().to(self.device)


class WindowPPO(previous.FreshPPO):
    pass


def verify(model):
    actual=dict(rollout=model.n_steps,batch_size=model.batch_size,epochs=model.n_epochs,
        gamma=model.gamma,gae_lambda=model.gae_lambda,entropy=model.ent_coef,
        value_coefficient=model.vf_coef,max_grad_norm=model.max_grad_norm,
        kl_limit=model.target_kl,normalized_advantage=model.normalize_advantage)
    for key,value in actual.items():
        if value!=(1. if key=='gamma' else DEFAULT[key]):raise ValueError(f'Window protocol mismatch: {key}')
    if type(model.policy.optimizer) is not torch.optim.RMSprop:raise ValueError('Expected RMSprop')
    for group in model.policy.optimizer.param_groups:
        for key in ('alpha','eps','momentum','weight_decay'):
            if group[key]!=DEFAULT['optimizer'][key]:raise ValueError(f'RMSprop mismatch: {key}')
    assert model.policy.value_net.settings.normalized
    assert float(model.clip_range(1.))==DEFAULT['clip']


def fresh(dataset,lower,lower_id,data):
    env=WindowEnv(dataset,lower,lower_id,data)
    model=WindowPPO(Policy,env,device='cpu',seed=0,learning_rate=3e-4,n_steps=1024,
        batch_size=128,n_epochs=10,gamma=1.,gae_lambda=.95,clip_range=.2,ent_coef=.001,
        vf_coef=.5,max_grad_norm=.5,target_kl=.03,rollout_buffer_class=native.base.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
                          optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    model.discriminator.eval().requires_grad_(False);model.reward_kind='family'
    model.similarity.load_state_dict(previous.previous.read_similarity('family').state_dict(),strict=True)
    model.origin=dict(parent_steps=0,parent_PPO=0,parent_D=0,parent_sha=None,
                      initialization='fresh seed0; finite mean-S windows; critic-only horizon')
    model.bind(env);model.study=dict(status='running',stop_reason=None,events=[],elapsed_s=0.)
    verify(model)
    assert not model.policy.optimizer.state and float(model.policy.value_net.count)==0
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    return model,env


def contract(dataset,lower_id):
    return dict(schema=SCHEMA,study='MOTION-SIMILARITY-WINDOW-01',version='1.0',
        parent_contract=previous.contract(dataset,lower_id),native_contract=native.contract(dataset,lower_id),
        windows={name:asdict(w) for name,w in WINDOWS.items()},
        observation='state18+canonical42+critic_only_remaining_seconds1',
        actor_input='state18+unit_code8; unchanged; no clock',critic_input='state18+detached_code8+remaining_seconds1',
        reward='S/count on (start,end], zero before; -10 physical_failure; gamma1',
        terminal='skill end or physical failure; no timeout augmentation; rollout cut still bootstraps',
        gamma=1.,gae_lambda=.95,sources={str(p.relative_to(ROOT)):s.sha(p) for p in SOURCES})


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
    if meta['contract']!=expected or meta['sha']!=s.sha(path):raise ValueError('Finite-window checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=WindowEnv(dataset,lower,lower_id,data)
    model=WindowPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.study_contract!=expected or model.num_timesteps!=meta['steps'] or
        native.parameter_hash(model.policy)!=meta['policy_sha'] or reward_hashes(model)!=meta['reward_sha']):
        raise ValueError('Finite-window runtime checkpoint mismatch')
    verify(model);saved=model.runtime_checkpoint;env.restore(saved['environment'])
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
