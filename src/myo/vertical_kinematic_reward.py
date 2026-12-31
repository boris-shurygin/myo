"""Fresh goal-error servo: only learning-reward velocity scale changes."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from . import vertical_kinematic_error as baseline
from .vertical_direct_acceleration import DirectPPO
from .vertical_motion_ppo import parameter_hash

ROOT,sha256,DATA_SHA=baseline.ROOT,baseline.sha256,baseline.DATA_SHA
DT,RATIO,EPISODE_STEPS=baseline.DT,baseline.RATIO,baseline.EPISODE_STEPS
ACTOR_SIZE,OBS_SIZE=baseline.ACTOR_SIZE,baseline.OBS_SIZE
native=baseline.native
SCHEMA='myo.vertical_kinematic_reward.v1'
PROTOCOL=copy.deepcopy(baseline.PROTOCOL)
PROTOCOL.update(study='MUSCLE-KINEMATIC-REWARD-01',version='1.0',
    reward_velocity_scale_m_s=.05,metric_velocity_scale_m_s=.01)
Monitor,configure_phase=baseline.Monitor,baseline.configure_phase
verify_training_configuration=baseline.verify_training_configuration
tracking_cost,combined=baseline.tracking_cost,baseline.combined


class KinematicEnv(baseline.KinematicEnv):
    def step(self,action):
        obs,_,terminated,truncated,info=super().step(action)
        q_error=info['q_m']-info['target_q_m']
        v_error=info['v_m_s']-info['target_v_m_s']
        reward_cost=float(.5*(q_error/.005)**2+.5*(v_error/.05)**2)
        reward=1-min(reward_cost,native.MAX_COST) if info['reward_boundary'] else 0.
        if info['physical_failure']:
            reward-=native.MAX_COST*(self.end_frame-self.frame)
        info['reward_cost']=reward_cost
        # info['cost'] remains the fixed 5mm/10mm_s evaluation metric.
        return obs,float(reward),terminated,truncated,info


def make_model(dataset,*,n_steps=4096,n_epochs=10):
    model,original=baseline.make_model(dataset,n_steps=n_steps,n_epochs=n_epochs)
    env=KinematicEnv(dataset)
    model.set_env(env)
    obs,_=env.reset(seed=0)
    model._last_obs=obs[None];model._last_episode_starts=np.ones(1,dtype=bool)
    model.get_env().envs[0].needs_reset=False
    model.initialization['reward_velocity_scale_m_s']=.05
    original.close()
    return model,env


# Evaluation deliberately uses the unchanged 5mm/10mm_s physical metric.
# Its environment has identical observations/dynamics; its rewards are unused.
evaluate=baseline.evaluate


def contract(dataset):
    result=baseline.contract(dataset)
    result.update(schema=SCHEMA,protocol=PROTOCOL,goal_view='target_minus_actual')
    result['tracking'].update(reward='1-min(reward_cost,25) at20ms boundaries; zero elsewhere; remaining boundaries failure penalty',
        reward_q_scale_m=.005,reward_velocity_scale_m_s=.05,
        metric_q_scale_m=.005,metric_velocity_scale_m_s=.01)
    for path in (Path(__file__),ROOT/'scripts/train_vertical_kinematic_reward.py',ROOT/'docs/muscle-kinematic-reward-protocol.md'):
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
