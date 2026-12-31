"""Task PPO over a frozen, adversarially acquired muscle repertoire."""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from gymnasium import spaces

from .vertical_calm import CalmPolicy, reference_bank, SCALES
from .vertical_calm_timing import load_calm_runtime as load_calm
from .vertical_motion import VerticalMotionEnv
from .vertical_motion_ppo import parameter_hash
from .vertical_hierarchy import (Executor, HierarchyEnv, HighPPO, Task, tasks, make_high)


def calm_bundle(path,components=8,lower_mode='sample'):
    if lower_mode not in ('sample','mean'):raise ValueError('CALM lower execution must be sample or mean')
    rng=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model,env,metadata=load_calm(path)
    _,clips,_=reference_bank(env.stage)
    with torch.no_grad():z=model.policy.mlp_extractor.encoder(torch.as_tensor(clips)).numpy()
    center=z.mean(0);_,singular,bt=np.linalg.svd(z-center,full_matrices=False)
    if (singular**2).sum()<1e-10:raise ValueError('Collapsed CALM code repertoire')
    basis=bt[:components].T;scales=np.maximum(np.max(abs((z-center)@basis),axis=0),.01)
    result={'parent_contract':metadata['contract'],'parent_sha256':metadata['checkpoint_sha256'],
        'weights':copy.deepcopy(model.policy.state_dict()),'execution_mode':lower_mode,
        'chart':{'center':center.tolist(),'basis':basis.tolist(),'scales':scales.tolist(),
                 'components':components,'explained_variance':float((singular[:components]**2).sum()/(singular**2).sum()),
                 'fit':'CALM train reference clips only',
                 'mapping':'L2 normalize(center+basis@(scales*(2*action-1)))'}}
    model.get_env().close()
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return result


class CalmExecutor(Executor):
    def __init__(self,bundle):
        rng=torch.get_rng_state()
        self.policy=CalmPolicy(spaces.Box(-np.inf,np.inf,(54,),dtype=np.float32),
                               spaces.Box(0.,1.,(2,),dtype=np.float32),lambda _:0.)
        self.policy.load_state_dict(bundle['weights']);self.policy.requires_grad_(False).eval()
        torch.set_rng_state(rng)
        self.bundle=bundle;self.center=np.array(bundle['chart']['center'])
        self.basis=np.array(bundle['chart']['basis']);self.scales=np.array(bundle['chart']['scales'])
        self.execution_mode=bundle['execution_mode']

    @torch.no_grad()
    def excitation(self,state,code):
        x=torch.as_tensor(np.asarray(state,dtype=np.float32)[None])
        z=torch.as_tensor(np.asarray(code,dtype=np.float32)[None])
        ex=self.policy.mlp_extractor
        latent=ex.policy_net(torch.cat((ex.actor_private(torch.cat((x,z),-1)),ex.predictor(x[:,:8])),-1))
        return self.policy._get_action_dist_from_latent(latent).get_actions(
            deterministic=self.execution_mode=='mean').numpy()[0]

    def code(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=self.scales.shape or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
            raise ValueError('Bounded CALM chart coordinates required')
        z=self.center+self.basis@(self.scales*(2*a-1))
        if np.linalg.norm(z)<1e-8:
            if np.linalg.norm(self.center)>1e-8:return self.center/np.linalg.norm(self.center)
            canonical=np.zeros(8);canonical[0]=1.;return canonical
        return z/np.linalg.norm(z)


class CalmHierarchyEnv(HierarchyEnv):
    def __init__(self,bundle,stage=0,split='train',episode_seconds=6.,upper_repeat=5):
        VerticalMotionEnv.__init__(self,0,split)
        if bundle['parent_contract']['environment']['physical']!=self.physical.contract():
            raise ValueError('CALM executor physical mismatch')
        self.executor=CalmExecutor(bundle);self.stage=stage;self.episode_seconds=episode_seconds
        self.upper_repeat=upper_repeat
        if upper_repeat not in (1,2,3,4,5):raise ValueError('Native multiples20..100ms required')
        self.motion=tasks(split,stage)[0];self.last_code=self.executor.center.copy()
        self.action_space=spaces.Box(0.,1.,(len(self.executor.scales),),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(14,),dtype=np.float32)

    def observation(self):
        q,v=self.motion.reference(self.physical.time)
        return np.r_[self.state_observation(),q/SCALES[0],v/SCALES[1]].astype(np.float32)

    def contract(self):
        inherited=super().contract()
        return {**inherited,'schema':'myo.vertical_calm_hierarchy.v1',
                'inputs':'physical state12,current desired q/.05,current desired v/.1; no preview or phase',
                'lower_execution':self.executor.execution_mode,
                'calm_source_sha256':hashlib.sha256(Path(__file__).with_name('vertical_calm.py').read_bytes()).hexdigest(),
                'calm_hierarchy_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def save_high(model,env,path):
    path=Path(path);wrapper=model.get_env().envs[0]
    model.runtime_checkpoint={'environment':env.snapshot(),'python_rng':random.getstate(),
        'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'monitor_rewards':copy.deepcopy(wrapper.rewards)}
    model.hierarchy_contract=env.contract();model.save(path)
    metadata={'contract':env.contract(),'stage':env.stage,'trained_steps':model.num_timesteps,
        'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'lower_weights_sha256':parameter_hash(env.executor.policy)}
    Path(str(path)+'.metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')


def load_high(path,*,resume=False):
    path=Path(path);metadata=json.loads(Path(str(path)+'.metadata.json').read_text())
    if (metadata['contract']['schema']!='myo.vertical_calm_hierarchy.v1' or
        metadata['checkpoint_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError('CALM upper checkpoint identity mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=HighPPO.load(path,device='cpu',force_reset=False)
    env=CalmHierarchyEnv(model.executor_bundle,metadata['stage'],
        episode_seconds=metadata['contract']['episode_seconds'],upper_repeat=metadata['contract']['upper_repeat'])
    if (env.contract()!=metadata['contract'] or model.hierarchy_contract!=env.contract() or
        parameter_hash(env.executor.policy)!=metadata['lower_weights_sha256'] or
        model.num_timesteps!=metadata['trained_steps']):raise ValueError('CALM upper contract mismatch')
    model.set_env(env,force_reset=False);saved=model.runtime_checkpoint;env.restore(saved['environment'])
    wrapper=model.get_env().envs[0];wrapper.needs_reset=env.done;wrapper.rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,metadata


def evaluate_high(model,stage=0,split='validation',samples=False,seconds=6.,task_list=None,pulse_N=0.,noise_seed=10000):
    rng=random.getstate(),np.random.get_state(),torch.get_rng_state()
    mode=model.policy.training;cases=[]
    try:
        repeat=model.get_env().envs[0].unwrapped.upper_repeat
        env=CalmHierarchyEnv(model.executor_bundle,stage,split,seconds,repeat)
        for index,task in enumerate(task_list or tasks(split,stage)):
            # Fixed validation noise, independent of the training RNG. Other
            # seeds are held out until the candidate is selected.
            torch.manual_seed(noise_seed+index)
            obs,_=env.reset(options={'task':asdict(task)});rows=[]
            while not env.done:
                action,_=model.predict(obs,deterministic=True)
                obs,_,failed,_,info=env.step(action,pulse_N=pulse_N);rows.extend(info['lower_samples'])
            a=np.array(rows);e=a[:,1]-a[:,3];ve=a[:,2]-a[:,4]
            valid=a[:,0]>=(task.onset_s+1. if task.family=='step' else .4)
            good=(abs(e)<=.005)&(abs(ve)<=.03)
            c={'task':asdict(task),'failed':bool(failed),'passed':bool(not failed and valid.any() and good[valid].mean()>=.9),
               'position_rmse_m':float(np.sqrt(np.mean(e**2))),'scored_rmse_m':float(np.sqrt(np.mean(e[valid]**2))) if valid.any() else .3,
               'velocity_rmse_m_s':float(np.sqrt(np.mean(ve**2))),'in_tolerance':float(good[valid].mean()) if valid.any() else 0.,
               'max_error_m':float(abs(e).max())}
            if samples:c['samples']=a.tolist()
            cases.append(c)
        env.close()
    finally:
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);model.policy.set_training_mode(mode)
    return {'passed':sum(c['passed'] for c in cases),'total':len(cases),'failures':sum(c['failed'] for c in cases),
            'position_rmse_m':float(np.mean([c['position_rmse_m'] for c in cases])),
            'scored_rmse_m':float(np.mean([c['scored_rmse_m'] for c in cases])),'cases':cases}
