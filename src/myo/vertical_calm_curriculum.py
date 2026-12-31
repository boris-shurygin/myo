"""Canonical motion curriculum: learn individual skills before random transitions."""
from dataclasses import asdict,replace
from functools import lru_cache
import copy
import hashlib
import json
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch

from .vertical_calm import CLIP_TIMES,HISTORY_TIMES,SCALES,features,contract
from .vertical_calm_coverage import CoverageSettings
from .vertical_calm_exploration import ExplorationSettings,exploration_contract
from .vertical_calm_direction import DirectionEnv,DirectionPPO,direction_contract
from .vertical_calm_gate import gate_contract,save_gate
from .vertical_calm_quality import incompatible_pairs
from .vertical_hierarchy import Task
from .vertical_motion_ppo import parameter_hash


def curriculum_tasks(stage,split='train'):
    if stage not in (0,1,2) or split not in ('train','validation'):
        raise ValueError('Unknown curriculum stage/split')
    width=(.008 if stage==0 else .016) if split=='train' else (.006 if stage==0 else .012)
    duration=(1. if stage==0 else 2.) if split=='train' else (1.2 if stage==0 else 2.2)
    tasks=[Task(f'{split}_hold_{q}','hold',q,q,2.,onset_s=0.) for q in (-width,0.,width)]
    pairs=[(0.,width),(width,0.),(0.,-width),(-width,0.)]
    if stage>=1:pairs.extend([(-width,width),(width,-width)])
    tasks.extend(Task(f'{split}_reach_{a}_{b}','reach',a,b,duration,onset_s=0.) for a,b in pairs)
    if stage>=2:
        for family in ('sine','oscillate','fast_up','slow_up'):
            tasks.append(Task(f'{split}_{family}',family,-width,width,
                              2. if split=='train' else 1.8,onset_s=0.,repeat=True))
    return tuple(tasks)


@lru_cache(maxsize=6)
def curriculum_bank(stage,split='train'):
    tasks=curriculum_tasks(stage,split)
    clips=np.stack([features(t,CLIP_TIMES) for t in tasks])
    overlap=np.stack([features(t,.02+CLIP_TIMES) for t in tasks])
    histories=np.stack([[features(t,offset+HISTORY_TIMES) for offset in np.arange(91)*.02] for t in tasks])
    weights=np.full(len(tasks),1./len(tasks))
    digest=hashlib.sha256(clips.tobytes()+histories.tobytes()+weights.tobytes()).hexdigest()
    return dict(tasks=tasks,clips=clips,overlap=overlap,histories=histories,weights=weights,sha256=digest)


def curriculum_panels(stage,split,quality):
    bank=curriculum_bank(stage,split)
    histories=[];refs=[];families=[];names=[]
    dh=[];dr=[];dw=[];groups=[]
    task_index={(t.start_m,t.end_m):i for i,t in enumerate(bank['tasks']) if t.family=='reach'}
    pair_groups={key:i for i,key in enumerate(sorted({tuple(sorted(p)) for p in task_index}))}
    for i,t in enumerate(bank['tasks']):
        for offset in range(0,91,5):
            h=bank['histories'][i,offset]
            histories.append(h);refs.append(bank['clips'][i]);families.append(t.family);names.append(t.name)
            if t.family=='reach':
                other=task_index[(t.end_m,t.start_m)]
                dh.append(h);dr.append(bank['clips'][i]);dw.append(bank['clips'][other])
                groups.append(pair_groups[tuple(sorted((t.start_m,t.end_m)))])
    h,r=map(lambda x:torch.tensor(np.array(x)),(histories,refs))
    left=[];right=[]
    for i in range(len(h)):
        valid=incompatible_pairs(h[i:i+1].expand(len(r),-1),r,quality).nonzero().flatten()
        left.extend([i]*len(valid));right.extend(valid.tolist())
    qbank=(h,r,torch.tensor(left),torch.tensor(right),families,names)
    h,r,w=map(lambda x:torch.tensor(np.array(x)),(dh,dr,dw))
    mask=incompatible_pairs(h,w,quality)
    return qbank,(h[mask],r[mask],w[mask],torch.tensor(groups)[mask])


def curriculum_contract(stage):
    return dict(stage=stage,canonical_code='one2s reference per task; no initial pause or mid-episode code switch',
        dataset={s:[asdict(t) for t in curriculum_tasks(stage,s)] for s in ('train','validation')},
        bank_sha256=curriculum_bank(stage)['sha256'],
        episode='2s for holds/reaches; two periods for cycles',
        negatives='position2mm,velocity5mm/s; canonical task quality panels, including reverse reaches',
        normalization='unchanged parent frozen train normalization and R1 coordinates',
        transfer='fresh episode and cleared replay; policy/E/D/optimizers preserved',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class CurriculumEnv(DirectionEnv):
    def __init__(self,coverage,exploration,stage=0):
        super().__init__(coverage,exploration)
        self.curriculum_stage=stage
        self.bank=curriculum_bank(stage)

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        self.motion=self.bank['tasks'][int(self.np_random.integers(len(self.bank['tasks'])))]
        self.condition=features(self.motion,CLIP_TIMES)
        self.physical.reset(self.motion.start_m)
        self.previous=self.physical.excitation.copy()
        self.history[:]=np.array([self.physical.position,self.physical.velocity])/SCALES
        self.next_switch=100000;self.tracking=False;self.done=False
        return self.observation(),{}

    def step(self,action):
        obs,reward,failed,_,info=super().step(action)
        duration=2*self.motion.duration_s if self.motion.repeat else 2.
        truncated=not failed and self.physical.time+1e-9>=duration
        self.done=failed or truncated
        return obs,reward,failed,truncated,info

    def contract(self):
        base=super().contract();current=curriculum_contract(self.curriculum_stage)
        return {**base,'schema':'myo.vertical_calm_curriculum.v1',
                'curriculum':current,'dataset':current['dataset'],
                'design':{**base['design'],'code_switch_steps':None,'episode_seconds':'2 or two cycle periods'},
                'actual_code_switch_steps':None,'change':'one canonical skill per episode; unchanged native physics',
                'direction_training':{**direction_contract(),'panels':'current curriculum canonical inverse reaches'},
                'training_bank_sha256':self.bank['sha256'],
                'reset':'native equilibrium at canonical reference initial q,v=0; all commands/activation/fibers initialized',
                'initial_reference':'one canonical reference for the entire episode'}


def configure_curriculum(model,stage):
    model.curriculum_stage=stage
    model.reward_quality=replace(model.reward_quality,position_tolerance_m=.002,velocity_tolerance_m_s=.005)
    bank=curriculum_bank(stage)
    model._reference_cache=bank;model.train_clips=bank['clips'];model.overlap_clips=bank['overlap']
    train,td=curriculum_panels(stage,'train',model.reward_quality)
    validation,vd=curriculum_panels(stage,'validation',model.reward_quality)
    model._gate_train_panel=train;model._development_panel=validation
    model._direction_panels={'train':td,'validation':vd}


class CurriculumPPO(DirectionPPO):
    def _setup_model(self):
        super()._setup_model()
        configure_curriculum(self,self.curriculum_stage)

    def guarded_step(self,loss,observations,old):
        # Observe the actual backward pass without rescaling or changing it.
        buckets={'actor':0.,'critic':0.}
        hooks=[]
        def observer(group):
            def observe(gradient):
                buckets[group]+=float(gradient.detach().square().sum())
            return observe
        for name,p in self.policy.named_parameters():
            if p.requires_grad:
                group=('critic' if 'critic_private' in name or 'mlp_extractor.value_net' in name
                       or name.startswith('value_net.') else 'actor')
                hooks.append(p.register_hook(observer(group)))
        try:result=super().guarded_step(loss,observations,old)
        finally:
            for hook in hooks:hook.remove()
        self.gradient_telemetry.append(dict(actor_norm=float(np.sqrt(buckets['actor'])),
            critic_norm=float(np.sqrt(buckets['critic'])),global_norm=result[2],accepted=result[0]))
        return result

    def train(self):
        self.gradient_telemetry=[]
        try:super().train()
        finally:
            if self.gradient_telemetry:
                self.last_audit['gradient_actor_norm_mean']=float(np.mean([r['actor_norm'] for r in self.gradient_telemetry]))
                self.last_audit['gradient_critic_norm_mean']=float(np.mean([r['critic_norm'] for r in self.gradient_telemetry]))


def transfer_curriculum(model,old,stage):
    before=parameter_hash(model.policy),parameter_hash(model.discriminator)
    saved=old.snapshot()
    env=CurriculumEnv(model.coverage_settings,model.exploration_settings,stage)
    env.restore(saved);env.done=True
    model.__class__=CurriculumPPO
    configure_curriculum(model,stage)
    model.replay_history=np.empty((0,20),dtype=np.float32)
    model.replay_reference=np.empty((0,42),dtype=np.float32)
    model.pending_history=[];model.pending_reference=[]
    model.set_env(env,force_reset=True);model.bind(env)
    assert before==(parameter_hash(model.policy),parameter_hash(model.discriminator))
    old.close()
    return env


def save_curriculum(model,env,path):
    save_gate(model,env,path)
    p=Path(str(path)+'.metadata.json');meta=json.loads(p.read_text())
    meta['curriculum_training']=curriculum_contract(model.curriculum_stage)
    meta['direction_training']={**direction_contract(),'panels':'current curriculum canonical inverse reaches'}
    p.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


def load_curriculum(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    cfg=meta['exploration_training'];stage=meta['curriculum_training']['stage']
    env=CurriculumEnv(CoverageSettings(**cfg['coverage']['settings']),ExplorationSettings(**cfg['settings']),stage)
    expected=contract(env,meta['contract']['predictor_identity'])
    if (meta['contract']!=expected or meta['curriculum_training']!=curriculum_contract(stage)
            or meta['gate_training']!=gate_contract()
            or meta['direction_training']!={**direction_contract(),'panels':'current curriculum canonical inverse reaches'}
            or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']):
        raise ValueError('Curriculum checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=CurriculumPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.calm_contract!=expected or exploration_contract(model)!=cfg or model.curriculum_stage!=stage
            or model.num_timesteps!=meta['trained_steps']
            or parameter_hash(model.policy)!=meta['policy_weights_sha256']
            or parameter_hash(model.discriminator)!=meta['discriminator_weights_sha256']):
        raise ValueError('Curriculum runtime identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    vector=model.get_env();vector._seeds=copy.deepcopy(model.vector_reset_queue['seeds'])
    vector._options=copy.deepcopy(model.vector_reset_queue['options'])
    vector.envs[0].needs_reset=env.done;vector.envs[0].rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
