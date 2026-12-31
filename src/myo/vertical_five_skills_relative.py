"""One-factor action geometry comparison over the unchanged five-skill corpus."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_five_skills as absolute
from .vertical_five_skills import (ROOT, DATA, DT, NAMES, SPEEDS, CONTEXTS, BURNIN, SCORED, CAP,
    TARGET_CENTER, TARGET_SCALE, ServoDataset, load_lower, read_data, canonical_references,
    profile, metrics, row, write, Monitor, configure_phase, base, sha256, parameter_hash,
    SkillPPO, TRACE_COLUMNS)

SCHEMA='myo.five_skills_relative_goal.v1.0'
PROTOCOL=ROOT/'docs/five-relative-goal-protocol.md'
DELTA_Q=.010


def physical_target(q,action):
    action=np.asarray(action)
    goal=TARGET_CENTER+(2*action-1)*TARGET_SCALE
    goal[0]=np.clip(q+(2*action[0]-1)*DELTA_Q,
                    TARGET_CENTER[0]-TARGET_SCALE[0],TARGET_CENTER[0]+TARGET_SCALE[0])
    return goal


def oracle_action(q,target):
    action=.5*(1+(np.asarray(target)-TARGET_CENTER)/TARGET_SCALE)
    action[0]=.5*(1+(target[0]-q)/DELTA_Q)
    if np.any(action<0) or np.any(action>1):raise ValueError('Oracle outside relative action range')
    return action


class RelativeWorld(base.World):
    def step(self,action):
        target=physical_target(self.plants[0].position,np.asarray(action)[0])
        return self.step_targets(target[None])


class SkillEnv(absolute.SkillEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Same world fields/state; only the declared unit-action mapping changes.
        self.world.__class__=RelativeWorld

    def step(self,action):
        requested_q=self.physical.position+(2*np.asarray(action)[0]-1)*DELTA_Q
        target=physical_target(self.physical.position,action)
        observation,reward,failed,truncated,info=super().step(action)
        info['target']=target.tolist()
        # Count clipping from the true pre-step coordinate, not float32 history.
        info['q_target_clipped']=bool(requested_q<TARGET_CENTER[0]-TARGET_SCALE[0] or
                                      requested_q>TARGET_CENTER[0]+TARGET_SCALE[0])
        return observation,reward,failed,truncated,info


def make_model(dataset,lower,identity,data,*,n_steps=1024,n_epochs=10):
    model,old=absolute.make_model(dataset,lower,identity,data,n_steps=n_steps,n_epochs=n_epochs)
    env=SkillEnv(dataset,lower,identity,data)
    model.set_env(env,force_reset=True);model.bind(env);old.close()
    return model,env


@torch.no_grad()
def evaluate(model,dataset,lower,identity,data,split='dev',*,oracle=False,deterministic=True,seeds=(0,),samples=True):
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=SkillEnv(dataset,lower,identity,data,split);env.reward_evaluator=None if oracle else model.style_reward
    rows=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for skill in range(5):
                for context in range(len(CONTEXTS[split])):
                    def choose(obs):
                        if oracle:
                            target=profile(env.start_q,skill,(env.steps+1)*DT)
                            return oracle_action(env.physical.position,target)
                        return model.predict(obs,deterministic=deterministic)[0]
                    env.burnin_predictor=choose
                    obs,_=env.reset(seed=seed,options=dict(skill=skill,context=context));trace=[];clipped=0
                    while not env.done:
                        action=choose(obs);obs,reward,failed,_,info=env.step(action)
                        clipped+=info['q_target_clipped'];trace.append(row(env,info['target'],reward,failed))
                    report=metrics(trace,env.start_q,skill)
                    report.update(split=split,context=context,seed=seed,q0_mm=env.start_q*1000,
                        clipped_commands=clipped,samples=trace if samples else [],
                        burnin=copy.deepcopy(env.burnin_trace) if samples else [])
                    rows.append(report)
    finally:
        env.close();random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    return dict(split=split,steps=model.num_timesteps,deterministic=deterministic,oracle=oracle,
                mean_profile_mse=float(np.mean([r['M'] for r in rows])),successes=sum(r['passed'] for r in rows),
                total=len(rows),failures=sum(r['failed'] for r in rows),
                families={name:dict(successes=sum(r['passed'] for r in rows if r['name']==name),
                    total=sum(r['name']==name for r in rows)) for name in NAMES},cases=rows)


def monitor_panel(model,dataset,lower,identity,data):
    panels=[evaluate(model,dataset,lower,identity,data,s) for s in ('train','dev')]
    rows=[r for p in panels for r in p['cases']]
    return dict(steps=model.num_timesteps,mean_profile_mse=float(np.mean([r['M'] for r in rows])),
        successes=sum(r['passed'] for r in rows),total=len(rows),failures=sum(r['failed'] for r in rows),
        families={name:dict(successes=sum(r['passed'] for r in rows if r['name']==name),
            total=sum(r['name']==name for r in rows)) for name in NAMES},cases=rows)


def contract(dataset,identity,data_path=DATA):
    result=absolute.contract(dataset,identity,data_path)
    result.update(schema=SCHEMA,study='KS-FIVE-RELATIVE-01',version='1.0',
        action=dict(q='clip(current_q+(2*a_q-1)*.010, -.0181, .0451)',
                    delta_q_scale_m=DELTA_Q,q_bounds_m=[-.0181,.0451],
                    v_center_m_s=.0035,v_scale_m_s=.0185,history='actual absolute q*/v*'))
    for path in (Path(__file__),ROOT/'scripts/train_five_skills_relative.py',PROTOCOL):
        result['sources'][str(path.relative_to(ROOT))]=sha256(path)
    return json.loads(json.dumps(result))


def save(model,env,path):
    path=Path(path);vec=model.get_env();model.skill_contract=contract(env.dataset,env.lower_identity)
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),monitor_rewards=copy.deepcopy(vec.envs[0].rewards),
        seeds=copy.deepcopy(vec._seeds),options=copy.deepcopy(vec._options))
    tmp=path.with_name('.'+path.stem+'.writing.zip');model.save(tmp)
    write(Path(str(tmp)+'.metadata.json'),dict(contract=model.skill_contract,steps=model.num_timesteps,
        checkpoint_sha=sha256(tmp),policy_sha=parameter_hash(model.policy),D_sha=parameter_hash(model.discriminator)))
    os.replace(tmp,path);os.replace(Path(str(tmp)+'.metadata.json'),Path(str(path)+'.metadata.json'))


def load(path,lower,identity,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset=ServoDataset();data=read_data();expected=contract(dataset,identity)
    if expected!=meta['contract'] or sha256(path)!=meta['checkpoint_sha']:raise ValueError('Relative-goal contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=SkillEnv(dataset,lower,identity,data);model=SkillPPO.load(path,env=env,device='cpu',force_reset=False)
    if model.skill_contract!=expected or model.num_timesteps!=meta['steps'] or parameter_hash(model.policy)!=meta['policy_sha'] or parameter_hash(model.discriminator)!=meta['D_sha']:
        raise ValueError('Relative-goal runtime mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env);model.install_exploration()
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset=env.done;vec.envs[0].rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta


@torch.no_grad()
def task_from_code(model,state,code,*,deterministic=True):
    """Return absolute SI targets for a future goal policy, using this mapping."""
    state=np.asarray(state)
    # Reuse the common policy/distribution path, then undo its legacy affine
    # conversion before applying the explicitly declared relative environment map.
    legacy=base.task_from_code(model,state,code,deterministic=deterministic)
    actions=.5*(1+(legacy-TARGET_CENTER)/TARGET_SCALE)
    if state.ndim==1:return physical_target(float(state[0])*.05,actions)
    return np.array([physical_target(float(s[0])*.05,a) for s,a in zip(state,actions,strict=True)])
