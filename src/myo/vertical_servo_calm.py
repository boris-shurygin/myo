"""Conditional reference-coded skill PPO over the frozen learned muscle servo."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vertical_servo_skills import (ROOT, CONFIG, ServoDataset, ServoWorld, load_servo,
    TARGET_CENTER, TARGET_SCALE, STATE_NAMES, LOWER_SHA, sha256)
from .vertical_calm import SphereEncoder
from .vertical_direct_acceleration import DirectPPO
from .vertical_acceleration_window import (ComputeLinear, precise_mlp, precise_linear,
    PreciseBeta, PreciseBuffer)
from .vertical_calm_value import ValueHead, ValueSettings
from .policy_beta import BetaExcitationPolicy
from .vertical_acceleration_protocol import configure_phase, Monitor
from .vertical_motion_ppo import parameter_hash
from . import vertical_length_fast_continue as muscle

SCHEMA = 'myo.servo_calm.v1'
SCALES = np.array([.05,.1])
EPISODE_STEPS = 120


def reference(clip, frame):
    indices = np.maximum(0, frame-15+5*np.arange(21))
    if indices[-1] >= len(clip['pairs']):
        raise ValueError('Reference preview outside the recorded clip')
    return (clip['pairs'][indices]/SCALES).astype(np.float32).ravel()


def real_history(clip, frame):
    return (clip['pairs'][np.maximum(0,frame-np.arange(16))]/SCALES).astype(np.float32).ravel()


class SkillEnv(gym.Env):
    def __init__(self, dataset, lower_model, split='train'):
        super().__init__()
        from dataclasses import replace
        self.dataset, self.split = dataset, split
        self.world = ServoWorld(dataset,replace(CONFIG,num_envs=1,episode_steps=120),lower_model)
        self.action_space = spaces.Box(0.,1.,(4,),dtype=np.float64)
        self.observation_space = spaces.Box(-np.inf,np.inf,(66,),dtype=np.float32)
        self.remaining, self.episode = [], -1
        self.reward_evaluator = None
        self.recorder = None
        self.done = True

    @property
    def physical(self): return self.world.plants[0]

    def observation(self):
        return np.r_[self.world.state()[0].numpy(),reference(self.clip,self.frame)].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        clips = self.dataset.records[self.split]
        if seed is not None: self.remaining = []
        if options is None:
            if not self.remaining: self.remaining = self.np_random.permutation(len(clips)).tolist()
            self.clip_index = self.remaining.pop()
            self.start_frame = int(self.np_random.integers(0,91))
        else:
            self.clip_index, self.start_frame = options['clip_index'],options.get('start_frame',0)
        self.clip, self.frame, self.steps = clips[self.clip_index], self.start_frame, 0
        servo = self.world.servos[0]
        servo.env.split = self.split
        servo.env.reset(seed=0,options=dict(clip_index=self.clip_index,start_frame=self.frame))
        self.world.history[0] = self.clip['pairs'][np.maximum(0,self.frame-np.arange(16))]
        current = np.r_[self.physical.fiber_lengths(),servo.env.fiber_velocity]
        self.world.targets[0] = (current-TARGET_CENTER)/TARGET_SCALE
        self.world.age[0] = 0
        self.done = False; self.episode += 1
        return self.observation(),{}

    def step(self, action):
        if self.done: raise RuntimeError('Reset the finished skill episode')
        r = reference(self.clip,self.frame)
        _,terminal,_ = self.world.step(np.asarray(action)[None])
        self.steps += 1; self.frame += 1
        h = (self.world.history[0]/SCALES).astype(np.float32).ravel()
        desired = self.clip['pairs'][self.frame].copy()
        failed = bool(terminal[0])
        style = 0. if self.reward_evaluator is None else self.reward_evaluator(h,r)
        if self.recorder is not None: self.recorder(h,r)
        self.done = failed or self.steps>=EPISODE_STEPS
        info = dict(physical_failure=failed,history=h,reference=r,
            q_m=self.physical.position,v_m_s=self.physical.velocity,
            q_ref_m=float(desired[0]),v_ref_m_s=float(desired[1]),style_reward=style,
            target=(TARGET_CENTER+(2*np.asarray(action)-1)*TARGET_SCALE).tolist(),
            excitation=self.physical.excitation.copy(),activation=self.physical.activation.copy())
        return self.observation(),float(style-10*failed),failed,self.done and not failed,info

    def snapshot(self):
        return dict(world=self.world.snapshot(),split=self.split,remaining=self.remaining.copy(),
            episode=self.episode,clip_index=self.clip_index,start_frame=self.start_frame,
            frame=self.frame,steps=self.steps,done=self.done,rng=copy.deepcopy(self.np_random.bit_generator.state))

    def restore(self, saved):
        self.world.restore(saved['world'])
        for key in ('split','remaining','episode','clip_index','start_frame','frame','steps','done'):
            setattr(self,key,copy.deepcopy(saved[key]))
        self.clip = self.dataset.records[self.split][self.clip_index]
        self.np_random.bit_generator.state = saved['rng']

    def close(self): self.world.close()


class Extractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SphereEncoder(precise_mlp(42,(128,128)),ComputeLinear(128,8))
        self.policy_net = precise_mlp(32,(128,128))
        self.value_net = precise_mlp(32,(128,128))
        self.latent_dim_pi = self.latent_dim_vf = 128

    def encode(self,x): return self.encoder(x[:,24:])
    def forward_actor(self,x): return self.policy_net(torch.cat((x[:,:24],self.encode(x)),-1))
    def forward_critic(self,x): return self.value_net(torch.cat((x[:,:24],self.encode(x).detach()),-1))
    def forward(self,x): return self.forward_actor(x),self.forward_critic(x)


class SkillPolicy(BetaExcitationPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != 66: raise ValueError('CALM servo state24+reference42 required')
        self.mlp_extractor = Extractor().to(self.device)

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        self.action_net = precise_linear(self.action_net)
        self.value_net = ValueHead(precise_linear(self.value_net),ValueSettings(normalized=True))
        with torch.no_grad():
            self.action_net.bias.fill_(float(np.log(np.expm1(5-.05))))
            self.mlp_extractor.encoder[-1].bias[0] = .1
        self.optimizer = self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = precise_mlp(40,(128,128))
        self.head = ComputeLinear(128,1)

    def forward(self,h,z): return self.head(self.body(torch.cat((h,z),-1))).flatten()


class DiscriminatorFailure(RuntimeError): pass


class SkillPPO(DirectPPO):
    def _excluded_save_params(self): return super()._excluded_save_params()+['runtime_env']

    def _setup_model(self):
        super()._setup_model()
        self.discriminator = Discriminator()
        self.disc_optimizer = torch.optim.Adam(self.discriminator.parameters(),lr=3e-4)
        if not hasattr(self,'pending_h'):
            self.pending_h,self.pending_r = [],[]
            self.replay_h,self.replay_r = np.empty((0,32),np.float32),np.empty((0,42),np.float32)
            self.disc_updates,self.bootstrap_done = 0,False

    def _get_torch_save_params(self):
        names,other = super()._get_torch_save_params()
        return names+['discriminator','disc_optimizer'],other

    def install_exploration(self):
        self.policy.action_dist = PreciseBeta(self.concentration)
        self.policy.action_dist.action_dim = 4

    def bind(self,env):
        self.runtime_env = env
        env.reward_evaluator,env.recorder = self.style_reward,self.record

    def record(self,h,r): self.pending_h.append(h.copy()); self.pending_r.append(r.copy())

    @torch.no_grad()
    def style_reward(self,h,r):
        z = self.policy.mlp_extractor.encoder(torch.as_tensor(r[None]))
        d = self.discriminator(torch.as_tensor(h[None]),z)
        return float((1-.25*(d-1).square()).clamp_min(0)[0])

    def guarded_step(self,loss,observations,old):
        ids = torch.randint(len(self.bank_r),(32,))
        r,near = torch.as_tensor(self.bank_r[ids]),torch.as_tensor(self.bank_near[ids])
        e = self.policy.mlp_extractor.encoder
        z,adjacent = e(r),e(near)
        align = (z-adjacent).square().sum(-1).mean()
        uniform = torch.logsumexp(-2*torch.pdist(z).square(),0)-np.log(32*31/2)
        return super().guarded_step(loss+.1*(align+.5*uniform),observations,old)

    @torch.no_grad()
    def discriminator_quality(self):
        ids = torch.arange(4,len(self.bank_r),5)
        h,r = torch.as_tensor(self.bank_h[ids]),torch.as_tensor(self.bank_r[ids])
        wrong = r.roll(53,0)
        wrong_h = h.roll(53,0)
        keep = (h-wrong_h).square().mean(-1)>.05
        e = self.policy.mlp_extractor.encoder
        positive = self.discriminator(h,e(r))
        negative = self.discriminator(h[keep],e(wrong[keep]))
        pr = (1-.25*(positive-1).square()).clamp_min(0).mean()
        nr = (1-.25*(negative-1).square()).clamp_min(0).mean()
        real_acc,wrong_acc = float((positive>0).double().mean()),float((negative<0).double().mean())
        return dict(real_accuracy=real_acc,wrong_accuracy=wrong_acc,real_reward=float(pr),
            margin=float(pr-nr),ready=bool(real_acc>=.7 and wrong_acc>=.7 and pr>=.65 and pr-nr>=.1),
            score=min(real_acc,wrong_acc,float(pr),float((pr-nr+.1).clamp(0,1))))

    def fit_discriminator(self):
        current_h,current_r = np.asarray(self.pending_h),np.asarray(self.pending_r)
        if not len(current_h): raise RuntimeError('No fresh physical CALM examples')
        fake_h = np.concatenate((self.replay_h,current_h)); fake_r = np.concatenate((self.replay_r,current_r))
        train_ids = np.flatnonzero(np.arange(len(self.bank_r))%5!=4)
        anchor,stale,start = -1.,0,self.disc_updates
        minimum = 64 if not self.bootstrap_done else 8
        loss_value = 0.
        while self.disc_updates-start < 131072:
            chunk = minimum if self.disc_updates==start else 64
            chunk = min(chunk,131072-(self.disc_updates-start))
            for _ in range(chunk):
                if self.disc_updates>=1048576: raise DiscriminatorFailure('D total budget')
                ids = train_ids[torch.randint(len(train_ids),(128,)).numpy()]
                real = torch.tensor(self.bank_h[ids],requires_grad=True)
                r = torch.as_tensor(self.bank_r[ids])
                ci = torch.randint(len(current_h),(64,)).numpy()
                ri = torch.randint(len(fake_h),(64,)).numpy()
                h = torch.as_tensor(np.concatenate((current_h[ci],fake_h[ri])))
                fr = torch.as_tensor(np.concatenate((current_r[ci],fake_r[ri])))
                with torch.no_grad():
                    e = self.policy.mlp_extractor.encoder
                    z,fz,wz = e(r),e(fr),e(r.roll(1,0))
                    keep = (real.detach()-real.detach().roll(1,0)).square().mean(-1)>.05
                p,n = self.discriminator(real,z),self.discriminator(h,fz)
                negative = (n+1).square().mean()
                if keep.any():
                    wrong = self.discriminator(real.detach()[keep],wz[keep])
                    negative = .5*(negative+(wrong+1).square().mean())
                ls = .5*((p-1).square().mean()+negative)
                gradient = torch.autograd.grad(p.sum(),real,create_graph=True)[0]
                decay = sum(x.square().sum() for x in self.discriminator.parameters() if x.ndim>1)
                loss = ls+5*gradient.square().sum(-1).mean()+.01*self.discriminator.head.weight.square().sum()+1e-4*decay
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite conditional D loss')
                self.disc_optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.discriminator.parameters(),5.)
                self.disc_optimizer.step();self.disc_updates += 1
                loss_value = float(loss.detach())
            quality = self.discriminator_quality()
            if (self.disc_updates-start)%512 < 64:
                print('D_FIT '+json.dumps(dict(updates=self.disc_updates-start,**quality)),flush=True)
            if quality['ready']: break
            improved = quality['score']>=anchor+.005
            if improved: anchor=quality['score']
            stale = 0 if improved else stale+1
            if self.disc_updates-start>=32768 and stale>=6:
                raise DiscriminatorFailure(f'D plateau: {quality}')
            if self.disc_updates>=1048576: raise DiscriminatorFailure('D total budget')
        else: raise DiscriminatorFailure(f'D recovery budget: {quality}')
        self.replay_h,self.replay_r = fake_h[-8192:].copy(),fake_r[-8192:].copy()
        self.pending_h,self.pending_r = [],[]
        return dict(updates=self.disc_updates-start,total_updates=self.disc_updates,loss=loss_value,**quality)

    def train(self):
        if not self.bootstrap_done:
            self.last_audit = dict(bootstrap_only=True,accepted_steps=0,rejected_kl=[],
                discriminator=self.fit_discriminator())
            self.bootstrap_done = True
            return
        super().train()
        self.last_audit['discriminator'] = self.fit_discriminator()


def make_model(dataset,lower_model,*,n_steps=1024,n_epochs=10):
    env = SkillEnv(dataset,lower_model)
    model = SkillPPO(SkillPolicy,env,device='cpu',seed=0,learning_rate=3e-4,
        n_steps=n_steps,batch_size=min(128,n_steps),n_epochs=n_epochs,gamma=.99,gae_lambda=.95,
        clip_range=.2,ent_coef=.001,vf_coef=.5,max_grad_norm=.5,target_kl=.03,
        rollout_buffer_class=PreciseBuffer,policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    h,r,near = [],[],[]
    for clip in dataset.records['train']:
        for frame in range(1,211):
            h.append(real_history(clip,frame));r.append(reference(clip,frame-1));near.append(reference(clip,frame))
    model.bank_h,model.bank_r,model.bank_near = np.asarray(h),np.asarray(r),np.asarray(near)
    model.bind(env)
    return model,env


@torch.no_grad()
def evaluate(model,dataset,lower_model,split='validation',*,deterministic=True,seeds=(0,),samples=True):
    outer = random.getstate(),np.random.get_state(),torch.get_rng_state()
    env = SkillEnv(dataset,lower_model,split)
    env.reward_evaluator = model.style_reward
    rows = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for i,clip in enumerate(dataset.records[split]):
                for start in (0,90):
                    obs,_ = env.reset(seed=seed,options=dict(clip_index=i,start_frame=start))
                    trace = []
                    while not env.done:
                        action,_ = model.predict(obs,deterministic=deterministic)
                        obs,_,_,_,info = env.step(action)
                        trace.append([env.physical.time,info['q_m'],info['v_m_s'],info['q_ref_m'],info['v_ref_m_s'],
                            *info['target'],*info['excitation'],*info['activation'],info['style_reward']])
                    a = np.asarray(trace);qe,ve = a[:,1]-a[:,3],a[:,2]-a[:,4]
                    qr,vr = float(np.sqrt(np.mean(qe**2))),float(np.sqrt(np.mean(ve**2)))
                    span = float(np.ptp(a[:,3])); moving = span>=.005
                    gain = float(np.ptp(a[:,1])/span) if moving else None
                    correlation = float(np.corrcoef(a[:,1],a[:,3])[0,1]) if moving and np.std(a[:,1])>1e-12 else 0.
                    cost = .5*np.mean((qe/.005)**2)+.5*np.mean((ve/.01)**2)
                    if info['physical_failure']: cost += 100*(120-len(a))/120
                    passed = not info['physical_failure'] and qr<=.005 and vr<=.01 and (
                        not moving or (.5<=gain<=1.5 and correlation>=.5))
                    rows.append(dict(name=clip['name'],family=clip['family'],start_frame=start,seed=seed,
                        failed=info['physical_failure'],passed=bool(passed),moving=moving,gain=gain,
                        correlation=correlation,q_rmse_mm=qr*1000,v_rmse_mm_s=vr*1000,M=float(cost),
                        samples=trace if samples else []))
    finally:
        env.close();random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    return dict(split=split,steps=model.num_timesteps,deterministic=deterministic,seeds=list(seeds),
        mean_profile_mse=float(np.mean([r['M'] for r in rows])),successes=sum(r['passed'] for r in rows),
        total=len(rows),failures=sum(r['failed'] for r in rows),
        q_rmse_mm=float(np.mean([r['q_rmse_mm'] for r in rows])),
        v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows])),cases=rows)


def contract(dataset):
    paths = [Path(__file__),ROOT/'scripts/train_vertical_servo_calm.py',ROOT/'docs/servo-skills-calm-protocol.md']
    paths += [ROOT/'src/myo'/n for n in ('vertical_servo_skills.py','vertical_direct_acceleration.py',
        'vertical_motion_ppo.py','vertical_calm.py','vertical_calm_value.py','vertical_acceleration_window.py',
        'vertical_acceleration_protocol.py')]
    result = dict(schema=SCHEMA,lower_sha256=LOWER_SHA,dataset_sha256=dataset.sha,
        muscle_contract=muscle.contract(dataset.path),
        sources={str(p.relative_to(ROOT)):sha256(p) for p in paths},skill_dt_s=.02,lower_dt_s=.005,
        state_order=STATE_NAMES,reference='q/v21x100ms[-300,+1700]; /[.05,.1]',
        code_dim=8,discriminator_input='newest first q/v16x20ms + code8',
        action=dict(center=TARGET_CENTER.tolist(),scale=TARGET_SCALE.tolist()),predictor=None)
    return json.loads(json.dumps(result))


def save(model,env,path):
    path = Path(path);vec = model.get_env()
    model.skill_contract = contract(env.dataset)
    model.dataset_path = env.dataset.path
    model.runtime_checkpoint = dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards),seeds=vec._seeds,options=vec._options)
    temporary = path.with_name('.'+path.stem+'.writing.zip')
    model.save(temporary)
    metadata = dict(contract=model.skill_contract,dataset_path=env.dataset.path,steps=model.num_timesteps,
        checkpoint_sha256=sha256(temporary),policy_sha256=parameter_hash(model.policy),
        discriminator_sha256=parameter_hash(model.discriminator))
    sidecar = Path(str(temporary)+'.metadata.json');sidecar.write_text(json.dumps(metadata,indent=2)+'\n')
    os.replace(temporary,path);os.replace(sidecar,Path(str(path)+'.metadata.json'))


def load(path,lower_model,*,resume=False):
    path = Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    dataset = ServoDataset(meta['dataset_path'])
    if meta['contract']!=contract(dataset) or sha256(path)!=meta['checkpoint_sha256']:
        raise ValueError('CALM servo checkpoint contract mismatch')
    outer = random.getstate(),np.random.get_state(),torch.get_rng_state()
    env = SkillEnv(dataset,lower_model)
    model = SkillPPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.skill_contract!=contract(dataset) or parameter_hash(model.policy)!=meta['policy_sha256']
            or parameter_hash(model.discriminator)!=meta['discriminator_sha256']):
        raise ValueError('CALM servo checkpoint identity mismatch')
    saved = model.runtime_checkpoint;env.restore(saved['environment'])
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.bind(env);model.install_exploration()
    state = (saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
    return model,env,meta
