"""Reference-fragment initialization; acceptance and motor interface stay unchanged."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch

from . import vertical_five_skills_relative as control
from .vertical_five_skills_relative import (ROOT, DATA, DT, NAMES, SPEEDS, CONTEXTS, BURNIN, SCORED, CAP,
    TARGET_CENTER, TARGET_SCALE, ServoDataset, load_lower, read_data, canonical_references,
    profile, metrics, row, write, Monitor, configure_phase, base, sha256, parameter_hash,
    SkillPPO, TRACE_COLUMNS, physical_target, task_from_code)

absolute=control  # Fresh initialization / incompatible-control checks in the runner.
SCHEMA='myo.five_skills_reference_start.v1.1'
PREPARATION_SCHEMA='myo.five_skills_reference_start.v1.0'
PROTOCOL=ROOT/'docs/five-reference-start-protocol.md'
PREPARATION_PROTOCOL=ROOT/'docs/five-reference-start-protocol-v1.0.md'
MOTION_DATA=ROOT/'runs/five_skills/K5S01/motion_starts.pt'
REFERENCE_FRAME=20


def prepare_motion_starts():
    if MOTION_DATA.exists():raise FileExistsError('Preserve the prepared physical states')
    original=read_data();dataset=ServoDataset();lower,identity=load_lower()
    world=base.World(dataset,lower,identity);states={};checks=0
    for skill in range(5):
        states[skill]=[]
        for context in range(3):
            world.restore(copy.deepcopy(original['starts']['train'][context]))
            q0=float(world.plants[0].position)
            for i in range(1,REFERENCE_FRAME+1):
                _,failed,_=world.step_targets(profile(q0,skill,i*DT)[None]);assert not failed[0]
            demo=next(d for d in original['demonstrations']['train'] if d['skill']==skill and d['context']==context)
            np.testing.assert_array_equal((world.history[0]/[.05,.1]).astype(np.float32).ravel(),demo['histories'][REFERENCE_FRAME-1])
            np.testing.assert_array_equal([world.plants[0].position,world.plants[0].velocity],demo['trace'][REFERENCE_FRAME-1,1:3])
            states[skill].append(copy.deepcopy(world.snapshot()));checks+=1
    result=dict(schema=PREPARATION_SCHEMA,states=states,frame=REFERENCE_FRAME,history_checks=checks,
                old_data_sha=sha256(DATA),lower_policy_sha=identity['policy_sha256'],
                protocol_sha=sha256(PREPARATION_PROTOCOL),source_sha=sha256(Path(__file__)),offline_commands=300)
    MOTION_DATA.parent.mkdir(parents=True,exist_ok=True);torch.save(result,MOTION_DATA)
    (MOTION_DATA.parent/'preparation_source.py').write_bytes(Path(__file__).read_bytes())
    write(MOTION_DATA.with_suffix('.json'),{k:v for k,v in result.items() if k!='states'})
    world.close();return result


def read_motion_starts():
    result=torch.load(MOTION_DATA,map_location='cpu',weights_only=False)
    if (result['schema']!=PREPARATION_SCHEMA or result['old_data_sha']!=sha256(DATA) or
        result['protocol_sha']!=sha256(PREPARATION_PROTOCOL) or result['frame']!=REFERENCE_FRAME):
        raise ValueError('Reference-start physical bank mismatch')
    return result


class SkillEnv(control.SkillEnv):
    def __init__(self,dataset,lower,identity,data,split='train'):
        super().__init__(dataset,lower,identity,data,split)
        self.original_starts=data['starts']
        self.data=dict(data)
        self.data['starts']={key:list(value) for key,value in data['starts'].items()}
        bank=read_motion_starts()
        if bank['lower_policy_sha']!=identity['policy_sha256']:raise ValueError('Different reference preparation lower')
        self.motion_starts=bank['states']
        self.reference_start=False;self.scored_steps=SCORED;self.warmup_steps=BURNIN;self.reference_episodes=0

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        if seed is not None:self.remaining=[]
        if options is None:
            if not self.remaining:self.remaining=self.np_random.permutation(15).tolist()
            skill,context=divmod(self.remaining.pop(),3)
            reference_start=bool(self.np_random.random()<.5)
        else:
            skill,context=options['skill'],options['context']
            reference_start=bool(options.get('reference_start',False))
        if self.split!='train' and reference_start:raise ValueError('Primary evaluation stays at rest')
        self.reference_start=reference_start
        self.scored_steps=SCORED+BURNIN-REFERENCE_FRAME if reference_start else SCORED
        self.warmup_steps=0 if reference_start else BURNIN
        self.reference_episodes+=reference_start
        state=self.motion_starts[skill][context] if reference_start else self.original_starts[self.split][context]
        self.data['starts'][self.split][context]=state
        if not reference_start:return super().reset(seed=None,options=dict(skill=skill,context=context))
        # The complete physical prefix is already present; do not corrupt it
        # with untrained policy actions excluded from the PPO buffer.
        self.skill_id,self.context_id=skill,context
        self.world.restore(copy.deepcopy(state))
        self.start_q=float(self.physical.position);self.steps=0;self.done=False;self.episode+=1
        self.burnin_trace=[]
        return self.observation(),{}

    def step(self,action):
        obs,reward,failed,_,info=super().step(action)
        self.done=failed or self.steps>=self.warmup_steps+self.scored_steps
        info.update(reference_start=self.reference_start,start_q=self.start_q)
        return obs,reward,failed,self.done and not failed,info

    def snapshot(self):
        return {**super().snapshot(), 'reference_start':self.reference_start,
                'scored_steps':self.scored_steps,'warmup_steps':self.warmup_steps,'reference_episodes':self.reference_episodes}

    def restore(self,saved):
        super().restore(saved)
        for key in ('reference_start','scored_steps','warmup_steps','reference_episodes'):setattr(self,key,saved[key])


def make_model(dataset,lower,identity,data,*,n_steps=1024,n_epochs=10):
    model,old=control.make_model(dataset,lower,identity,data,n_steps=n_steps,n_epochs=n_epochs)
    env=SkillEnv(dataset,lower,identity,data)
    model.set_env(env,force_reset=True);model.bind(env);old.close()
    return model,env


# Deliberately use the CONTROL's rest-only evaluation environment and criteria.
evaluate=control.evaluate
monitor_panel=control.monitor_panel


def contract(dataset,identity,data_path=DATA):
    result=control.contract(dataset,identity,data_path)
    result.update(schema=SCHEMA,study='KS-FIVE-REFERENCE-START-01',version='1.1',
        scored_steps=dict(rest=SCORED,reference=SCORED+BURNIN-REFERENCE_FRAME),
        initialization=dict(reference_probability_per_episode=.5,reference_frame=REFERENCE_FRAME,
                            warmup_steps_rest=BURNIN,warmup_steps_reference=0,
                            scored_steps_rest=SCORED,scored_steps_reference=SCORED+BURNIN-REFERENCE_FRAME,
                            primary_acceptance='unchanged rest train15/dev10'),
        motion_data_path=str(MOTION_DATA),motion_data_sha=sha256(MOTION_DATA))
    for path in (Path(__file__),ROOT/'scripts/train_five_skills_reference_start.py',PROTOCOL,PREPARATION_PROTOCOL):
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
    if expected!=meta['contract'] or sha256(path)!=meta['checkpoint_sha']:raise ValueError('Reference-start contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=SkillEnv(dataset,lower,identity,data);model=SkillPPO.load(path,env=env,device='cpu',force_reset=False)
    if model.skill_contract!=expected or model.num_timesteps!=meta['steps'] or parameter_hash(model.policy)!=meta['policy_sha'] or parameter_hash(model.discriminator)!=meta['D_sha']:
        raise ValueError('Reference-start runtime mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env);model.install_exploration()
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset=env.done;vec.envs[0].rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
