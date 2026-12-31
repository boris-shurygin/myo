"""Expanded endpoint coverage for the existing coded muscle policy.

This is a new data contract, not a new physical plant or action mapping.
Original source-pinned motion checkpoints remain readable with their loader.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch

from .vertical_motion import Motion, VerticalMotionEnv, motions
from .vertical_motion_ppo import MotionPPO, contract, load_motion, save_motion, parameter_hash


def repertoire(split='train', stage=0):
    result=list(motions(split, 2))
    positions={'train':(.02,.03,.045),'validation':(.017,.026,.035),'test':(.019,.028,.04)}[split]
    for q in positions:
        for sign in (-1,1):
            result.append(Motion(f'{split}_endpoint_hold_{sign*q:g}',sign*q,sign*q,'hold'))
    if stage>=1:
        for q in positions:
            for sign in (-1,1):
                result.append(Motion(f'{split}_return_{sign*q:g}',sign*q,0.,duration_s=2.4))
        width={'train':.03,'validation':.025,'test':.028}[split]
        for family in ('oscillate','fast_up','slow_up'):
            for sign in (-1,1):
                result.append(Motion(f'{split}_wide_cycle_{family}_{sign}',0.,sign*width,
                                     family,duration_s=2.8))
    if stage>=2:
        width={'train':.03,'validation':.025,'test':.028}[split]
        for family in ('oscillate','fast_up','slow_up'):
            for sign in (-1,1):
                result.append(Motion(f'{split}_cross_cycle_{family}_{sign}',-sign*width,sign*width,
                                     family,duration_s=3.4))
    return tuple(result)


class RepertoireEnv(VerticalMotionEnv):
    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:self.case_index=0
        available=repertoire(self.split,self.stage)
        self.motion=Motion(**options['motion']) if options and 'motion' in options else available[self.case_index%len(available)]
        self.case_index+=1
        self.physical.reset(self.motion.start_m)
        self.previous=self.physical.excitation.copy()
        self.done=False
        return self.observation(),{}

    def contract(self):
        legacy=super().contract()
        return {**legacy,'schema':'myo.vertical_repertoire.v1',
            'legacy_environment':legacy,
            'dataset':{s:[asdict(m) for m in repertoire(s,2)] for s in ('train','validation','test')},
            'change':'endpoint holds and wider cyclic coverage; unchanged physics, normalization, policy and reward',
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def transfer(parent, output):
    """Explicit contract transition, retaining every policy/RMSprop tensor."""
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    model,old,metadata=load_motion(parent,resume=True)
    env=RepertoireEnv()
    env.restore(old.snapshot());env.stage=0
    if env.physical.contract()!=old.physical.contract():raise ValueError('Physical transfer mismatch')
    model.set_env(env,force_reset=False)
    model.get_env().envs[0].needs_reset=env.done
    model.get_env().envs[0].rewards=model.runtime_checkpoint['monitor_rewards']
    model.progress={'history':[],'updates':[],'stale':0,'confirmations':0}
    model.repertoire_parent={'checkpoint_sha256':metadata['checkpoint_sha256'],
                             'contract':metadata['contract'],'transition':'same weights, RMSprop and full native state; new dataset'}
    output.parent.mkdir(parents=True,exist_ok=True)
    save_motion(model,env,output)
    model.get_env().close();old.close()


def load_repertoire(path, *, resume=False):
    path=Path(path)
    metadata=json.loads(Path(str(path)+'.metadata.json').read_text())
    env=RepertoireEnv(metadata['stage'])
    expected=contract(env,metadata['contract']['predictor_identity'])
    if metadata['contract']!=expected:raise ValueError('Repertoire contract mismatch')
    if metadata['checkpoint_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Repertoire hash mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=MotionPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.motion_contract!=expected or model.num_timesteps!=metadata['trained_steps']
            or parameter_hash(model.policy.mlp_extractor.predictor)!=metadata['predictor_weights_sha256']):
        raise ValueError('Repertoire runtime identity mismatch')
    saved=model.runtime_checkpoint
    env.restore(saved['environment'])
    model.get_env().envs[0].needs_reset=env.done
    model.get_env().envs[0].rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,metadata


def evaluate_repertoire(model, stage=0, split='validation', keep_samples=False):
    rng=random.getstate(),np.random.get_state(),torch.get_rng_state()
    mode=model.policy.training
    cases=[]
    try:
        env=RepertoireEnv(stage,split)
        for motion in repertoire(split,stage):
            obs,_=env.reset(options={'motion':asdict(motion)})
            rows=[]
            for _ in range(200):
                action,_=model.predict(obs,deterministic=True)
                obs,_,failed,done,info=env.step(action)
                rows.append([env.physical.time,env.physical.position,env.physical.velocity,
                             info['q_ref'],info['v_ref'],*action,*env.physical.activation,*env.physical.forces()])
                if failed or done:break
            a=np.array(rows);e=a[:,1]-a[:,3];ve=a[:,2]-a[:,4]
            good=(abs(e)<=.005)&(abs(ve)<=.03)
            case={'motion':asdict(motion),'failed':bool(failed),'passed':bool(not failed and good.mean()>=.9),
                  'position_rmse_m':float(np.sqrt(np.mean(e**2))),
                  'velocity_rmse_m_s':float(np.sqrt(np.mean(ve**2))),
                  'in_tolerance':float(good.mean()),'last_position_m':float(a[-1,1]),
                  'mean_activation_squared':float(np.mean(a[:,7:9]**2))}
            if keep_samples:case['samples']=a.tolist()
            cases.append(case)
        env.close()
    finally:
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
        model.policy.set_training_mode(mode)
    return {'passed':sum(c['passed'] for c in cases),'total':len(cases),'failures':sum(c['failed'] for c in cases),
            'position_rmse_m':float(np.mean([c['position_rmse_m'] for c in cases])),
            'velocity_rmse_m_s':float(np.mean([c['velocity_rmse_m_s'] for c in cases])),'cases':cases}


def repertoire_bundle(path):
    rng=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model,env,metadata=load_repertoire(path)
    windows=[]
    for motion in repertoire('train',2):
        for time in np.arange(201)*.02:
            qv=np.stack(motion.reference(time+np.arange(21)*.02),axis=-1)
            windows.append(((qv-env.reference_mean)/env.reference_std).ravel())
    with torch.no_grad():
        z=model.policy.mlp_extractor.encoder(torch.tensor(np.array(windows),dtype=torch.float32)).numpy()
    center=z.mean(0);_,singular,bt=np.linalg.svd(z-center,full_matrices=False)
    if np.sum(singular**2)<=1e-12:raise ValueError('Collapsed repertoire codes')
    variance=np.cumsum(singular**2)/np.sum(singular**2)
    size=max(2,min(8,int(np.searchsorted(variance,.995)+1)))
    basis=bt[:size].T;scales=np.maximum(np.max(abs((z-center)@basis),axis=0),.05)
    result={'parent_contract':metadata['contract'],'parent_sha256':metadata['checkpoint_sha256'],
        'weights':copy.deepcopy(model.policy.state_dict()),
        'chart':{'center':center.tolist(),'basis':basis.tolist(),'scales':scales.tolist(),'components':size,
                 'explained_variance':float(variance[size-1]),'fit':'expanded repertoire train reference windows only; PCA .995',
                 'mapping':'z=clip(center+basis@(scales*(2*action-1)),-1,1)'}}
    model.get_env().close()
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return result


def load_executor_bundle(path):
    description=json.loads(Path(str(path)+'.metadata.json').read_text())
    if description['contract']['environment']['schema']=='myo.vertical_repertoire.v1':
        return repertoire_bundle(path)
    from .vertical_hierarchy import executor_bundle
    return executor_bundle(path)
