"""Conditional adversarial skill acquisition on the unchanged vertical plant.

CALM-style training: a unit-sphere motion encoder, a muscle policy, and a
conditional discriminator. Reference tracking is diagnostic, never a reward.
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
from torch import nn
from torch.nn import functional as F
from stable_baselines3.common.callbacks import BaseCallback

from .policy_beta import BetaExcitationPolicy
from .shared_vertical import mlp
from .vertical_motion import VerticalMotionEnv, Motion
from .vertical_motion_ppo import MotionPPO, MotionExtractor, parameter_hash
from .vertical_hierarchy import Task


CLIP_TIMES = np.arange(21)*.1
HISTORY_TIMES = np.arange(10)*.02
SCALES = np.array([.05, .1])
DESIGN = {
    'schema': 'myo.vertical_calm.v1', 'code_dim': 8,
    'encoder': 'interleaved q/v,21 frames over2s ->2x128 SiLU ->linear8 ->L2 normalize',
    'actor': 'private(state12,code8)2x128 + frozen physical128 ->2x128 ->Beta2',
    'critic': 'independent private(state12,detached code8)2x128 + frozen physical128 ->2x128 ->V',
    'discriminator': 'history20 + code head8->128->32; concat ->2x128 SiLU ->logit',
    'reward': '2*softplus(D(history,z)),clamp(max=20); physical failure -10; no tracking/effort reward',
    'encoder_regularization': '.1*(overlap alignment + .5*log mean exp(-2*pairwise distance squared))',
    'discriminator_loss': 'balanced BCE(real, generated/replay/wrong-reference); R1=5; logit L2=.01; weight decay1e-4',
    'discriminator_optimizer': 'Adam3e-4,8 batches of128 per1024-step PPO rollout',
    'replay_capacity': 8192,
    'code_switch_steps': [10, 50], 'episode_seconds': 6.,
    'gradient_routing': 'E:actor PPO and encoder regularization only; D labels/codes detached',
}


def catalog(split='train', stage=0):
    width = {'train': .016, 'validation': .012, 'test': .014}[split]
    duration = {'train': 4.8, 'validation': 5.2, 'test': 5.6}[split]
    result = [Task(f'{split}_hold_{q:g}', 'hold', q, q) for q in (-width, 0., width)]
    for a, b in ((0.,width),(0.,-width),(-width,0.),(width,0.),(-width,width),(width,-width)):
        result.append(Task(f'{split}_reach_{a:g}_{b:g}', 'reach', a,b,2.))
    for family in ('sine','oscillate','fast_up','slow_up'):
        result.append(Task(f'{split}_{family}',family,-width,width,duration,repeat=True))
    if stage:
        outer = {'train': .03, 'validation': .025, 'test': .028}[split]
        result += [Task(f'{split}_outer_hold_{q:g}','hold',q,q) for q in (-outer,-width/2,width/2,outer)]
        for a,b in ((0.,outer),(0.,-outer),(-outer,outer),(outer,-outer)):
            result.append(Task(f'{split}_wide_reach_{a:g}_{b:g}','reach',a,b,2.4))
        for family in ('sine','oscillate','fast_up','slow_up'):
            result.append(Task(f'{split}_wide_{family}',family,-outer,outer,duration,repeat=True))
    return tuple(result)


def features(task, times):
    pairs = np.array([task.reference(float(t)) for t in np.asarray(times).ravel()])
    return (pairs/SCALES).astype(np.float32).ravel()


def reference_bank(stage=0, split='train'):
    """Whole-trajectory split; real discriminator windows stay inside their clip."""
    entries = [(t, float(start)) for t in catalog(split,stage) for start in np.arange(21)*.2]
    clips = np.stack([features(t,start+CLIP_TIMES) for t,start in entries])
    overlap = np.stack([features(t,start+.02+CLIP_TIMES) for t,start in entries])
    return entries, clips, overlap


def incompatible_history(history,reference):
    """Never label a shared stationary/motion fragment as a wrong-code negative."""
    native=F.interpolate(reference.reshape(-1,21,2).transpose(1,2),size=101,
                         mode='linear',align_corners=True)
    windows=native.unfold(-1,10,1).permute(0,2,3,1)
    distance=(windows-history.detach().reshape(-1,1,10,2)).square().mean((-1,-2))
    return distance.min(-1).values>.04


class CalmEnv(VerticalMotionEnv):
    def __init__(self, stage=0, split='train'):
        super().__init__(stage,split)
        self.condition = np.zeros(42,dtype=np.float32)
        self.history = np.zeros((10,2),dtype=np.float32)
        self.next_switch = 0
        self.tracking = False
        self.reward_evaluator = None

    def reference_window(self):
        return self.condition.copy()

    def _condition(self):
        if self.tracking:
            self.condition = features(self.motion,self.physical.time+CLIP_TIMES)
            self.next_switch = round(self.physical.time/.02)+10
        else:
            available = catalog(self.split,self.stage)
            task = available[int(self.np_random.integers(len(available)))]
            start = float(self.np_random.integers(21))*.2
            self.condition = features(task,start+CLIP_TIMES)
            self.next_switch = round(self.physical.time/.02)+int(self.np_random.integers(10,51))

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self,seed=seed)
        if seed is not None:self.case_index=0
        self.tracking = bool(options and options.get('tracking'))
        available=catalog(self.split,self.stage)
        self.motion=Task(**options['task']) if options and 'task' in options else available[self.case_index%len(available)]
        self.case_index+=1
        self.physical.reset(self.motion.start_m)
        self.previous=self.physical.excitation.copy()
        self.history[:]=np.array([self.physical.position,self.physical.velocity])/SCALES
        self.done=False
        self._condition()
        return self.observation(),{}

    def step(self,action):
        condition=self.condition.copy()
        _,_,failed,_,info=super().step(action)
        self.history[:-1]=self.history[1:]
        self.history[-1]=np.array([self.physical.position,self.physical.velocity])/SCALES
        if self.reward_evaluator is None:
            raise RuntimeError('Attach the frozen-per-rollout discriminator reward before stepping')
        style=float(self.reward_evaluator(self.history.ravel(),condition))
        reward=style-10.*failed
        truncated=not failed and self.physical.time+1e-9>=6.
        self.done=failed or truncated
        info.update(amp_history=self.history.ravel().copy(),amp_reference=condition,
                    tracking_reward_diagnostic=info['raw_reward'],style_reward=style)
        if not self.done and round(self.physical.time/.02)>=self.next_switch:self._condition()
        return self.observation(),reward,failed,truncated,info

    def snapshot(self):
        saved=super().snapshot()
        saved.update(condition=self.condition.copy(),history=self.history.copy(),next_switch=self.next_switch,
                     tracking=self.tracking,np_random=copy.deepcopy(self.np_random.bit_generator.state))
        return saved

    def restore(self,saved):
        super().restore({**saved,'motion':asdict(Motion('temporary',0.,0.))})
        self.motion=Task(**saved['motion'])
        self.condition=saved['condition'].copy();self.history=saved['history'].copy()
        self.next_switch=saved['next_switch'];self.tracking=saved['tracking']
        self.np_random.bit_generator.state=copy.deepcopy(saved['np_random'])

    def contract(self):
        return {'schema':DESIGN['schema'],'physical':self.physical.contract(),
                'observation_order':'state12; normalized interleaved desired q/v21x2, held clip',
                'state_adapter_sha256':hashlib.sha256(Path(__file__).with_name('vertical_motion.py').read_bytes()).hexdigest(),
                'scales_q_v':SCALES.tolist(),'clip_times':CLIP_TIMES.tolist(),
                'discriminator_history':'10 causal q/v frames, oldest first,20ms; reset padding=current q/v',
                'dataset':{s:[asdict(t) for t in catalog(s,1)] for s in ('train','validation','test')},
                'design':DESIGN,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


class SphereEncoder(nn.Sequential):
    def forward(self,x):
        raw=super().forward(x)
        unit=F.normalize(raw,dim=-1,eps=1e-8)
        canonical=torch.zeros_like(unit);canonical[...,0]=1.
        return torch.where(raw.norm(dim=-1,keepdim=True)>1e-8,unit,canonical)


class CalmExtractor(MotionExtractor):
    def __init__(self):
        super().__init__()
        self.encoder=SphereEncoder(mlp(42,(128,128)),nn.Linear(128,8))
        self.critic_private=mlp(20,(128,128))

    def forward_critic(self,x):
        with torch.no_grad():
            physical=self.predictor(x[:,:8]);z=self.encode(x)
        return self.value_net(torch.cat((self.critic_private(torch.cat((x[:,:12],z),-1)),physical),-1))


class CalmPolicy(BetaExcitationPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim!=54:raise ValueError('CALM state12+reference42 required')
        self.mlp_extractor=CalmExtractor().to(self.device)

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        # Orthogonal SB3 initialization otherwise maps the zero hold clip to
        # exactly zero, which is not a point on the skill sphere.
        with torch.no_grad():self.mlp_extractor.encoder[-1].bias[0]=.1
        self.optimizer=self.optimizer_class([p for p in self.parameters() if p.requires_grad],
                                            lr=lr_schedule(1),**self.optimizer_kwargs)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.code=nn.Sequential(mlp(8,(128,)),nn.Linear(128,32),nn.SiLU())
        self.motion=mlp(52,(128,128))
        self.logit=nn.Linear(128,1)

    def forward(self,history,z):
        return self.logit(self.motion(torch.cat((history,self.code(z)),-1))).flatten()


class CalmPPO(MotionPPO):
    def _setup_model(self):
        super()._setup_model()
        self.discriminator=Discriminator().to(self.device)
        self.disc_optimizer=torch.optim.Adam(self.discriminator.parameters(),lr=3e-4)
        if not hasattr(self,'replay_history'):
            self.replay_history=np.empty((0,20),dtype=np.float32)
            self.replay_reference=np.empty((0,42),dtype=np.float32)
            self.pending_history=[];self.pending_reference=[]

    def _get_torch_save_params(self):
        return ['policy','policy.optimizer','discriminator','disc_optimizer'],[]

    def bind(self,env):
        env.reward_evaluator=self.style_reward

    @torch.no_grad()
    def style_reward(self,history,reference):
        h=torch.as_tensor(np.asarray(history)[None],dtype=torch.float32,device=self.device)
        r=torch.as_tensor(np.asarray(reference)[None],dtype=torch.float32,device=self.device)
        z=self.policy.mlp_extractor.encoder(r)
        return float((2*F.softplus(self.discriminator(h,z))).clamp(max=20).item())

    def encoder_regularization(self):
        index=torch.randint(len(self.train_clips),(64,))
        x=torch.as_tensor(self.train_clips[index.numpy()],device=self.device)
        overlap=torch.as_tensor(self.overlap_clips[index.numpy()],device=self.device)
        z=self.policy.mlp_extractor.encoder(x)
        near=self.policy.mlp_extractor.encoder(overlap)
        align=(z-near).square().sum(-1).mean()
        uniform=torch.logsumexp(-2*torch.pdist(z).square(),dim=0)-np.log(64*63/2)
        return align+.5*uniform

    def guarded_step(self,loss,observations,old):
        return super().guarded_step(loss+.1*self.encoder_regularization(),observations,old)

    def train_discriminator(self):
        current_h=np.asarray(self.pending_history,dtype=np.float32)
        current_r=np.asarray(self.pending_reference,dtype=np.float32)
        if not len(current_h):raise RuntimeError('Missing causal discriminator rollout history')
        combined_h=np.concatenate((self.replay_history,current_h))
        combined_r=np.concatenate((self.replay_reference,current_r))
        entries,_,_=reference_bank(self.calm_stage)
        stats=[]
        for _ in range(8):
            indices=torch.randint(len(entries),(128,)).numpy()
            clips=torch.as_tensor(self.train_clips[indices],device=self.device)
            starts=torch.randint(91,(128,)).numpy()*.02
            real=torch.as_tensor(np.stack([features(entries[i][0],entries[i][1]+offset+HISTORY_TIMES)
                                          for i,offset in zip(indices,starts)]),device=self.device).requires_grad_(True)
            # Exactly half current-policy and half replay samples when replay exists.
            ci=torch.randint(len(current_h),(64,)).numpy()
            ri=torch.randint(len(combined_h),(64,)).numpy()
            fake=torch.as_tensor(np.concatenate((current_h[ci],combined_h[ri])),device=self.device)
            fake_r=torch.as_tensor(np.concatenate((current_r[ci],combined_r[ri])),device=self.device)
            with torch.no_grad():
                z=self.policy.mlp_extractor.encoder(clips)
                fake_z=self.policy.mlp_extractor.encoder(fake_r)
                # Exclude semantically indistinguishable clips from wrong-code negatives.
                wrong=clips.roll(1,0)
                mismatch=((clips-wrong).square().mean(-1)>.1)&incompatible_history(real,wrong)
                wrong_z=self.policy.mlp_extractor.encoder(wrong)
            positive=self.discriminator(real,z)
            negative=self.discriminator(fake,fake_z)
            negatives=F.softplus(negative).mean()
            if mismatch.any():
                wrong_logits=self.discriminator(real.detach()[mismatch],wrong_z[mismatch])
                negatives=(2*negatives+F.softplus(wrong_logits).mean())/3
            else:wrong_logits=torch.empty(0,device=self.device)
            classification=.5*(F.softplus(-positive).mean()+negatives)
            grad=torch.autograd.grad(positive.sum(),real,create_graph=True)[0]
            penalty=grad.square().sum(-1).mean()
            l2=sum(p.square().sum() for p in self.discriminator.parameters() if p.ndim>1)
            loss=classification+5*penalty+.01*self.discriminator.logit.weight.square().sum()+1e-4*l2
            self.disc_optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(),5.)
            self.disc_optimizer.step()
            stats.append([float(loss.detach()),float(penalty.detach()),float((positive>0).float().mean()),
                          float((negative<0).float().mean()),float((wrong_logits<0).float().mean()) if len(wrong_logits) else 0.])
        self.replay_history=combined_h[-DESIGN['replay_capacity']:].copy()
        self.replay_reference=combined_r[-DESIGN['replay_capacity']:].copy()
        keys=('loss','r1','real_accuracy','generated_accuracy','wrong_reference_accuracy')
        return dict(zip(keys,np.mean(stats,axis=0).tolist()))

    def train(self):
        # PPO uses the discriminator frozen during collection. D changes only for
        # the NEXT rollout; rewards/GAE already collected are never recomputed.
        super().train()
        self.last_audit['discriminator']=self.train_discriminator()


class CalmCallback(BaseCallback):
    def _on_rollout_start(self):
        from .train_vertical_hierarchy import backoff_rejected_rollout
        backoff_rejected_rollout(self.model,self.model.progress)
        self.model.pending_history=[];self.model.pending_reference=[]

    def _on_step(self):
        info=self.locals['infos'][0]
        self.model.pending_history.append(info['amp_history'].copy())
        self.model.pending_reference.append(info['amp_reference'].copy())
        return True


def make_calm(env,predictor,identity,*,seed=0,learning_rate=3e-4,n_steps=1024,batch_size=128,n_epochs=10):
    model=CalmPPO(CalmPolicy,env,seed=seed,device='cpu',learning_rate=learning_rate,
        n_steps=n_steps,batch_size=batch_size,n_epochs=n_epochs,gamma=.99,gae_lambda=.95,
        clip_range=.2,ent_coef=.001,vf_coef=.5,max_grad_norm=.5,target_kl=.03,
        policy_kwargs={'optimizer_class':torch.optim.RMSprop,'optimizer_kwargs':{'alpha':.99,'eps':1e-5}})
    model.policy.mlp_extractor.predictor.load_state_dict(predictor.encoder.state_dict())
    model.predictor_identity=identity;model.calm_stage=env.stage
    _,model.train_clips,model.overlap_clips=reference_bank(env.stage)
    model.progress={'history':[]};model.bind(env)
    return model


def contract(env,identity):
    return {'environment':env.contract(),'predictor_identity':identity,
            'base_policy_sha256':hashlib.sha256(Path(__file__).with_name('vertical_motion_ppo.py').read_bytes()).hexdigest()}


def save_calm(model,env,path):
    path=Path(path)
    wrapper=model.get_env().envs[0]
    model.calm_contract=contract(env,model.predictor_identity)
    model.runtime_checkpoint={'environment':env.snapshot(),'python_rng':random.getstate(),
        'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
        'monitor_rewards':copy.deepcopy(wrapper.rewards)}
    model.save(path)
    metadata={'contract':model.calm_contract,'stage':env.stage,'trained_steps':model.num_timesteps,
        'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'policy_weights_sha256':parameter_hash(model.policy),'discriminator_weights_sha256':parameter_hash(model.discriminator)}
    Path(str(path)+'.metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')


def load_calm(path,*,resume=False):
    path=Path(path);metadata=json.loads(Path(str(path)+'.metadata.json').read_text())
    env=CalmEnv(metadata['stage']);expected=contract(env,metadata['contract']['predictor_identity'])
    if expected!=metadata['contract'] or hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['checkpoint_sha256']:
        raise ValueError('CALM checkpoint contract/identity mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    model=CalmPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.calm_contract!=expected or model.num_timesteps!=metadata['trained_steps'] or
        parameter_hash(model.policy)!=metadata['policy_weights_sha256'] or
        parameter_hash(model.discriminator)!=metadata['discriminator_weights_sha256']):
        raise ValueError('CALM runtime identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    wrapper=model.get_env().envs[0];wrapper.needs_reset=env.done;wrapper.rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,metadata


def evaluate_calm(model,stage=0,split='validation',samples=False):
    rng=random.getstate(),np.random.get_state(),torch.get_rng_state()
    mode=model.policy.training;cases=[]
    try:
        env=CalmEnv(stage,split);model.bind(env)
        for task in catalog(split,stage):
            obs,_=env.reset(options={'task':asdict(task),'tracking':True})
            rows=[];styles=[]
            while not env.done:
                action,_=model.predict(obs,deterministic=True)
                obs,_,failed,_,info=env.step(action)
                rows.append([env.physical.time,env.physical.position,env.physical.velocity,info['q_ref'],info['v_ref'],
                             *action,*env.physical.activation,*env.physical.forces()])
                styles.append(info['style_reward'])
            a=np.asarray(rows);e=a[:,1]-a[:,3];ve=a[:,2]-a[:,4];valid=a[:,0]>=.4
            good=(abs(e)<=.005)&(abs(ve)<=.03)
            c={'task':asdict(task),'failed':bool(failed),'passed':bool(not failed and valid.any() and good[valid].mean()>=.9),
               'position_rmse_m':float(np.sqrt(np.mean(e**2))),'velocity_rmse_m_s':float(np.sqrt(np.mean(ve**2))),
               'in_tolerance':float(good[valid].mean()) if valid.any() else 0.,'style_reward_mean':float(np.mean(styles))}
            if samples:c['samples']=rows
            cases.append(c)
        env.close()
    finally:
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);model.policy.set_training_mode(mode)
    return {'passed':sum(c['passed'] for c in cases),'total':len(cases),'failures':sum(c['failed'] for c in cases),
            'position_rmse_m':float(np.mean([c['position_rmse_m'] for c in cases])),
            'cases':cases,'meaning':'phase-aligned tracking diagnostic only; adversarial training has no tracking reward'}
