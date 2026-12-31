"""Fresh MD01-schedule PPO using the gated tempo+hold similarity reward."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import motion_similarity_window as control
from . import motion_similarity as s
from . import motion_similarity_discovery as baseline

ROOT,native=control.ROOT,control.native
previous=control.previous
PROTOCOL=ROOT/'docs/motion-similarity-hold-ppo-protocol.md'
SCHEMA='myo.motion_similarity_hold_ppo.v1'
OUT=ROOT/'runs/motion_similarity_hold_ppo/MHP01'
INTERVAL,CAP,ARRAYS=control.INTERVAL,control.CAP,control.ARRAYS
ScoreWindow,WindowEnv,WindowPPO=control.ScoreWindow,control.WindowEnv,control.WindowPPO
configure,rank,verify=control.configure,control.rank,control.verify
family_errors,reward_hashes=control.family_errors,control.reward_hashes
monitor_panel,evaluate=control.monitor_panel,control.evaluate
SOURCES=tuple(dict.fromkeys((PROTOCOL,Path(__file__),ROOT/'scripts/train_motion_similarity_hold_ppo.py',
                            *control.SOURCES)))


class Monitor(control.Monitor):
    """Keep inherited progress accounting and gate only the discovery exit."""
    def observe(self,steps,panel):
        if self.phase!='discovery':return super().observe(steps,panel)
        start,stale=self.phase_start,self.stale
        stop=super().observe(steps,panel)
        if self.phase=='consolidation':
            # The inherited monitor resets these three fields at its timed exit.
            # Retain discovery until its accumulated progress counter is stale.
            next_stale=0 if self.last_progress else stale+1
            if next_stale<4:
                self.phase,self.phase_start,self.stale='discovery',start,next_stale
        return stop


REWARD = ROOT/'runs/motion_similarity_hold/MH01/seed0_hold/best.pt'
GATE = ROOT/'runs/motion_similarity_hold/MH01/gate.json'
SOURCES = tuple(dict.fromkeys((*SOURCES, *baseline.SOURCES,
    ROOT/'scripts/report_motion_similarity_hold.py')))


def read_reward():
    gate = json.loads(GATE.read_text())
    if not gate['passed'] or gate['selected_sha'] != s.sha(REWARD):
        raise ValueError('Hold similarity gate is missing or incompatible')
    meta = json.loads(REWARD.with_suffix('.pt.metadata.json').read_text())
    identity = meta['identity']
    if identity['study'] != 'MOTION-SIMILARITY-HOLD-01' or identity['arm'] != 'hold' or identity['seed'] != 0:
        raise ValueError('Wrong registered hold similarity')
    for path, digest in identity['sources'].items():
        if s.sha(ROOT/path) != digest: raise ValueError('Hold reward source changed: '+path)
    # Contract checks and checkpoint writes must not advance policy sampling RNG.
    with torch.random.fork_rng(devices=[]):
        model, _, _, _ = s.load(REWARD, identity)
    return model.eval().requires_grad_(False)


def fresh(dataset,lower,lower_id,data):
    model,env=control.fresh(dataset,lower,lower_id,data)
    model.similarity.load_state_dict(read_reward().state_dict(),strict=True)
    model.origin['initialization']='fresh seed0 actor/E/critic/RMSprop; new frozen tempo+hold S; MD01 schedule'
    model.origin['reward_path']=str(REWARD.relative_to(ROOT))
    model.origin['reward_sha']=s.sha(REWARD)
    model.bind(env)
    assert not model.policy.optimizer.state and float(model.policy.value_net.count)==0
    return model,env


def contract(dataset,lower_id):
    read_reward()
    return dict(schema=SCHEMA,study='MOTION-SIMILARITY-HOLD-PPO-01',version='1.0',
        base='PPO-MUSCLE-1.0',control_contract=baseline.contract(dataset,lower_id),
        native_contract=native.contract(dataset,lower_id),
        changed_factor='frozen S: family -> family+tempo+ordered hold; fresh middle',
        reward_path=str(REWARD.relative_to(ROOT)), reward_sha=s.sha(REWARD), gate_sha=s.sha(GATE),
        discovery=dict(minimum_steps=32768,patience=4,lr_ceiling=3e-4,beta_k=1.),
        later_schedule='unchanged MD01',motor_cap=CAP,evaluation_interval=INTERVAL,
        sources={str(p.relative_to(ROOT)):s.sha(p) for p in SOURCES})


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
    if meta['contract']!=expected or meta['sha']!=s.sha(path):raise ValueError('Hold PPO checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=WindowEnv(dataset,lower,lower_id,data)
    model=WindowPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.study_contract!=expected or model.num_timesteps!=meta['steps'] or
        native.parameter_hash(model.policy)!=meta['policy_sha'] or reward_hashes(model)!=meta['reward_sha']):
        raise ValueError('Hold PPO runtime checkpoint mismatch')
    verify(model);Monitor(**model.study['monitor'])
    if native.parameter_hash(model.similarity) != native.parameter_hash(read_reward()):
        raise ValueError('Saved reward differs from registered hold S')
    saved=model.runtime_checkpoint;env.restore(saved['environment'])
    model.bind(env);model.install_exploration()
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
