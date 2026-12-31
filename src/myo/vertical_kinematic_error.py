"""One-factor fresh servo study: desired-minus-current generalized input."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from . import vertical_kinematic_servo as baseline
from .vertical_direct_acceleration import DirectPPO
from .vertical_motion_ppo import parameter_hash

ROOT,sha256,DATA_SHA=baseline.ROOT,baseline.sha256,baseline.DATA_SHA
DT,RATIO,EPISODE_STEPS=baseline.DT,baseline.RATIO,baseline.EPISODE_STEPS
ACTOR_SIZE,OBS_SIZE=baseline.ACTOR_SIZE,baseline.OBS_SIZE
native=baseline.native
SCHEMA='myo.vertical_kinematic_error.v1'
PROTOCOL=copy.deepcopy(baseline.PROTOCOL)
PROTOCOL.update(study='MUSCLE-KINEMATIC-ERROR-01',version='1.0',goal_view='target_minus_actual')
Monitor,configure_phase=baseline.Monitor,baseline.configure_phase
verify_training_configuration=baseline.verify_training_configuration
tracking_cost,combined=baseline.tracking_cost,baseline.combined


class KinematicEnv(baseline.KinematicEnv):
    def observation(self,target_q=None,target_v=None):
        if target_q is None:target_q,target_v=self.clip['samples'][self.frame,5:7]
        obs=super().observation(target_q,target_v)
        obs[:2]=[(target_q-self.physical.position)/.05,(target_v-self.physical.velocity)/.1]
        return obs


def make_model(dataset,*,n_steps=4096,n_epochs=10):
    model,original=baseline.make_model(dataset,n_steps=n_steps,n_epochs=n_epochs)
    env=KinematicEnv(dataset)
    model.set_env(env)
    obs,_=env.reset(seed=0)
    model._last_obs=obs[None];model._last_episode_starts=np.ones(1,dtype=bool)
    model.get_env().envs[0].needs_reset=False
    model.initialization['goal_view']='target_minus_actual'
    original.close()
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


def contract(dataset):
    result=baseline.contract(dataset)
    result.update(schema=SCHEMA,protocol=PROTOCOL,goal_view='target_minus_actual')
    result['observation_names'][:2]=['target_minus_actual_q_m/.05','target_minus_actual_v_m_s/.1']
    for path in (Path(__file__),ROOT/'scripts/train_vertical_kinematic_error.py',ROOT/'docs/muscle-kinematic-error-protocol.md'):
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
