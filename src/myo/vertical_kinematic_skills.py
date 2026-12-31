"""Conditional reference-coded skills over the frozen generalized q/v servo."""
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

from . import vertical_kinematic_servo as lower
from . import vertical_kinematic_error as error_lower
from . import vertical_kinematic_reward as reward_lower
from . import vertical_servo_calm as base
from .vertical_servo_skills import Servo, ServoWorld, ServoDataset
from .vertical_acceleration_window import PreciseBeta, PreciseBuffer, ComputeLinear, precise_mlp
from .vertical_calm import SphereEncoder

ROOT,sha256,parameter_hash=base.ROOT,base.sha256,base.parameter_hash
SCHEMA='myo.kinematic_skills_calm.v1'
TARGET_CENTER=np.array([.0135,.0035])
TARGET_SCALE=np.array([.0316,.0185])
STATE_NAMES=base.STATE_NAMES[:12]+[f'issued_qv/oldest_first/{i}/{x}' for i in range(3) for x in ('q','v')]
reference,real_history=base.reference,base.real_history
Monitor,configure_phase,DiscriminatorFailure=base.Monitor,base.configure_phase,base.DiscriminatorFailure


def lower_runtime(schema):
    for runtime in (lower,error_lower,reward_lower):
        if schema==runtime.SCHEMA:return runtime
    raise ValueError('Unknown lower checkpoint schema')


def load_lower(path=ROOT/'runs/muscle_kinematic/speed50/best.zip'):
    path=Path(path);run=path.parent
    summary=json.loads((run/'summary.json').read_text())
    gate=json.loads((run/'transfer_gate.json').read_text())
    final=json.loads((run/'best_evaluation.json').read_text())
    if path.name!='best.zip' or any(final[s]['successes']!=final[s]['total'] or final[s]['failures'] for s in ('train','validation','test')):
        raise ValueError('Registered best lower must pass every native train/dev/test case')
    if not summary.get('final_evaluation_complete') or summary['stop_reason']!='success' or not gate['passed']:
        raise ValueError('Skill training requires completed successful q/v lower and transfer gate')
    raw_meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    view=raw_meta['contract'].get('goal_view','absolute')
    if view not in ('absolute','target_minus_actual'):raise ValueError('Unknown lower goal representation')
    runtime=lower_runtime(raw_meta['contract']['schema'])
    model,env,meta=runtime.load(path)
    env.close();model.policy.set_training_mode(False);model.policy.requires_grad_(False)
    identity=dict(path=str(path.resolve()),checkpoint_sha256=meta['checkpoint_sha256'],
        policy_sha256=meta['policy_sha256'],contract=meta['contract'],goal_view=view)
    return model,identity


class MuscleServo(Servo):
    def __init__(self,dataset,env_type=lower.KinematicEnv):self.env=env_type(dataset.path)

    def observation(self,target):
        result=self.env.observation(*target)
        result[-1]=0. # Critic-only clock is irrelevant for frozen mean actor.
        return result


class World(ServoWorld):
    def __init__(self,dataset,model,identity):
        self.dataset,self.model=dataset,model
        schema=identity.get('contract',{}).get('schema')
        runtime=lower_runtime(schema) if schema else error_lower if identity.get('goal_view')=='target_minus_actual' else lower
        env_type=runtime.KinematicEnv
        self.servos=[MuscleServo(dataset,env_type)];self.plants=[self.servos[0].physical]
        self.history=np.zeros((1,16,2),dtype=np.float32)
        self.targets=np.zeros((1,3,2));self.age=np.zeros(1,dtype=np.int64)

    def state(self):
        s=self.servos[0];p=s.physical;e=s.env
        row=np.r_[p.position/.05,p.velocity/.1,(p.fiber_lengths()-.48)/.1,e.fiber_velocity/.1,
            (p.path_lengths()-p.fiber_lengths()-.12)/.02,p.forces()/80,p.activation,self.targets[0].ravel()]
        return torch.as_tensor(row[None],dtype=torch.float32)

    @torch.no_grad()
    def step_targets(self,targets):
        target=np.asarray(targets)[0];s=self.servos[0];failed=False
        for _ in range(4):
            action,_=self.model.predict(s.observation(target),deterministic=True)
            failed=s.advance(action)
            if failed:break
        self.targets[:,:-1]=self.targets[:,1:].copy()
        self.targets[:,-1]=(target-TARGET_CENTER)/TARGET_SCALE
        self.history[:,1:]=self.history[:,:-1].copy()
        self.history[:,0]=[s.physical.position,s.physical.velocity];self.age+=1
        return self.state(),torch.tensor([failed]),torch.tensor([failed or self.age[0]>=120])

    def step(self,action):return self.step_targets(TARGET_CENTER+(2*np.asarray(action)-1)*TARGET_SCALE)


class SkillEnv(base.SkillEnv):
    def __init__(self,dataset,lower_model,identity,split='train'):
        gym.Env.__init__(self)
        self.dataset,self.split,self.lower_identity=dataset,split,copy.deepcopy(identity)
        if parameter_hash(lower_model.policy)!=identity['policy_sha256']:
            raise ValueError('Different frozen lower weights')
        self.world=World(dataset,lower_model,identity)
        self.action_space=spaces.Box(0.,1.,(2,),dtype=np.float64)
        self.observation_space=spaces.Box(-np.inf,np.inf,(60,),dtype=np.float32)
        self.remaining,self.episode,self.done=[],-1,True
        self.reward_evaluator=self.recorder=None

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed);clips=self.dataset.records[self.split]
        if seed is not None:self.remaining=[]
        if options is None:
            if not self.remaining:self.remaining=self.np_random.permutation(len(clips)).tolist()
            self.clip_index=self.remaining.pop();self.start_frame=int(self.np_random.integers(0,91))
        else:self.clip_index,self.start_frame=options['clip_index'],options.get('start_frame',0)
        self.clip,self.frame,self.steps=clips[self.clip_index],self.start_frame,0
        s=self.world.servos[0];s.env.split=self.split
        s.reset_native(self.clip_index,self.frame)
        self.world.history[0]=self.clip['pairs'][np.maximum(0,self.frame-np.arange(16))]
        self.world.targets[0]=(np.array([self.physical.position,self.physical.velocity])-TARGET_CENTER)/TARGET_SCALE
        self.world.age[0]=0;self.done=False;self.episode+=1
        return self.observation(),{}

    def step(self,action):
        if self.done:raise RuntimeError('Reset the finished skill episode')
        raw=reference(self.clip,self.frame)
        _,terminal,_=self.world.step(np.asarray(action)[None])
        self.steps+=1;self.frame+=1
        history=(self.world.history[0]/base.SCALES).astype(np.float32).ravel()
        goal=self.clip['pairs'][self.frame];failed=bool(terminal[0])
        style=0. if self.reward_evaluator is None else self.reward_evaluator(history,raw)
        if self.recorder is not None:self.recorder(history,raw)
        self.done=failed or self.steps>=120
        info=dict(physical_failure=failed,history=history,reference=raw,
            q_m=self.physical.position,v_m_s=self.physical.velocity,q_ref_m=float(goal[0]),v_ref_m_s=float(goal[1]),
            style_reward=style,target=(TARGET_CENTER+(2*np.asarray(action)-1)*TARGET_SCALE).tolist(),
            excitation=self.physical.excitation.copy(),activation=self.physical.activation.copy())
        return self.observation(),float(style-10*failed),failed,self.done and not failed,info


class Extractor(base.Extractor):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.encoder=SphereEncoder(precise_mlp(42,(128,128)),ComputeLinear(128,8))
        self.policy_net=precise_mlp(26,(128,128));self.value_net=precise_mlp(26,(128,128))
        self.latent_dim_pi=self.latent_dim_vf=128

    def encode(self,x):return self.encoder(x[:,18:])
    def forward_actor(self,x):return self.policy_net(torch.cat((x[:,:18],self.encode(x)),-1))
    def forward_critic(self,x):return self.value_net(torch.cat((x[:,:18],self.encode(x).detach()),-1))


class Policy(base.SkillPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim!=60:raise ValueError('Skills require state18+reference42')
        self.mlp_extractor=Extractor().to(self.device)


@torch.no_grad()
def task_from_code(model,state,code,*,deterministic=True):
    """Produce SI q*/v* from a unit code, independently of E, D and the critic."""
    state=torch.as_tensor(np.asarray(state),dtype=torch.float32)
    code=torch.as_tensor(np.asarray(code),dtype=torch.float64)
    single=state.ndim==1
    if single:state,code=state[None],code[None]
    if state.shape[-1]!=18 or code.shape[-1]!=8:
        raise ValueError('Kinematic skill interface requires state18/code8')
    if not torch.allclose(code.norm(dim=-1),torch.ones(code.shape[0],dtype=code.dtype),atol=1e-5,rtol=0):
        raise ValueError('Skill code must lie on the unit sphere')
    features=model.policy.mlp_extractor.policy_net(torch.cat((state,code),-1))
    distribution=PreciseBeta(model.concentration)
    distribution.proba_distribution(model.policy.action_net(features))
    action=distribution.get_actions(deterministic).numpy()
    result=TARGET_CENTER+(2*action-1)*TARGET_SCALE
    return result[0] if single else result


class RewardGateFailure(RuntimeError):pass


class SkillPPO(base.SkillPPO):
    def install_exploration(self):
        self.policy.action_dist=PreciseBeta(self.concentration)

    @torch.no_grad()
    def physical_bootstrap_audit(self,h,r):
        lookup={raw.tobytes():history for raw,history in zip(self.bank_r,self.bank_h)}
        oracle=np.stack([lookup[raw.tobytes()] for raw in r])
        mse=100*np.mean((h-oracle)**2,axis=1);keep=mse>=1.
        e=self.policy.mlp_extractor.encoder
        z=e(torch.as_tensor(r[keep]))
        real=self.discriminator(torch.as_tensor(oracle[keep]),z)
        fake=self.discriminator(torch.as_tensor(h[keep]),z)
        rr=(1-.25*(real-1).square()).clamp_min(0)
        fr=(1-.25*(fake-1).square()).clamp_min(0)
        fraction=float((rr>fr).double().mean()) if len(rr) else 0.
        margin=float((rr-fr).mean()) if len(rr) else 0.
        return dict(pairs=int(keep.sum()),native_ranked_better_fraction=fraction,reward_margin=margin,
            passed=bool(keep.sum()>=32 and fraction>=.6 and margin>=.02))

    @torch.no_grad()
    def discriminator_quality(self):
        quality=super().discriminator_quality()
        if not self.bootstrap_done and self.pending_h:
            audit=self.physical_bootstrap_audit(np.asarray(self.pending_h),np.asarray(self.pending_r))
            quality['physical_reward_audit']=audit
            quality['ready']=bool(quality['ready'] and audit['passed'])
            ratios=[quality['real_accuracy']/.7,quality['wrong_accuracy']/.7,
                quality['real_reward']/.65,quality['margin']/.1,
                audit['native_ranked_better_fraction']/.6,audit['reward_margin']/.02,audit['pairs']/32]
            quality['score']=float(np.clip(min(ratios),0,1))
        return quality

    def train(self):
        bootstrap=not self.bootstrap_done
        if bootstrap:
            h,r=np.asarray(self.pending_h),np.asarray(self.pending_r)
            audit=self.physical_bootstrap_audit(h,r)
            if audit['pairs']<32:
                self.bootstrap_reward_audit=audit
                raise RewardGateFailure('Insufficient distinct physical bootstrap pairs')
        super().train()
        if bootstrap:
            self.bootstrap_reward_audit=self.physical_bootstrap_audit(h,r)
            self.last_audit['physical_reward_audit']=self.bootstrap_reward_audit
            if not self.bootstrap_reward_audit['passed']:raise RewardGateFailure(str(self.bootstrap_reward_audit))


def make_model(dataset,lower_model,identity,*,n_steps=1024,n_epochs=10):
    env=SkillEnv(dataset,lower_model,identity)
    model=SkillPPO(Policy,env,device='cpu',seed=0,learning_rate=3e-4,n_steps=n_steps,
        batch_size=min(128,n_steps),n_epochs=n_epochs,gamma=.99,gae_lambda=.95,clip_range=.2,
        ent_coef=.001,vf_coef=.5,max_grad_norm=.5,target_kl=.03,rollout_buffer_class=PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    h,r,near=[],[],[]
    for clip in dataset.records['train']:
        for frame in range(1,211):
            h.append(real_history(clip,frame));r.append(reference(clip,frame-1));near.append(reference(clip,frame))
    model.bank_h,model.bank_r,model.bank_near=np.asarray(h),np.asarray(r),np.asarray(near)
    model.bind(env);return model,env


@torch.no_grad()
def evaluate(model,dataset,lower_model,identity,split='validation',*,deterministic=True,seeds=(0,),samples=True):
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=SkillEnv(dataset,lower_model,identity,split);env.reward_evaluator=model.style_reward;rows=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for i,clip in enumerate(dataset.records[split]):
                for start in (0,90):
                    obs,_=env.reset(seed=seed,options=dict(clip_index=i,start_frame=start));trace=[]
                    while not env.done:
                        action,_=model.predict(obs,deterministic=deterministic)
                        obs,_,_,_,info=env.step(action)
                        trace.append([env.physical.time,info['q_m'],info['v_m_s'],info['q_ref_m'],info['v_ref_m_s'],
                            *info['target'],*info['excitation'],*info['activation'],info['style_reward']])
                    a=np.asarray(trace);qr,vr=np.sqrt(np.mean((a[:,1:3]-a[:,3:5])**2,axis=0))
                    span=float(np.ptp(a[:,3]));moving=span>=.005
                    gain=float(np.ptp(a[:,1])/span) if moving else None
                    corr=float(np.corrcoef(a[:,1],a[:,3])[0,1]) if moving and a[:,1].std()>1e-12 else 0.
                    cost=.5*(qr/.005)**2+.5*(vr/.01)**2
                    if info['physical_failure']:cost+=100*(120-len(a))/120
                    passed=not info['physical_failure'] and qr<=.005 and vr<=.01 and (
                        not moving or (.5<=gain<=1.5 and corr>=.5))
                    rows.append(dict(name=clip['name'],family=clip['family'],start_frame=start,seed=seed,
                        failed=info['physical_failure'],passed=bool(passed),moving=moving,gain=gain,correlation=corr,
                        q_rmse_mm=float(qr*1000),v_rmse_mm_s=float(vr*1000),M=float(cost),samples=trace if samples else []))
    finally:
        env.close();random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    return dict(split=split,steps=model.num_timesteps,deterministic=deterministic,seeds=list(seeds),
        mean_profile_mse=float(np.mean([r['M'] for r in rows])),successes=sum(r['passed'] for r in rows),
        total=len(rows),failures=sum(r['failed'] for r in rows),q_rmse_mm=float(np.mean([r['q_rmse_mm'] for r in rows])),
        v_rmse_mm_s=float(np.mean([r['v_rmse_mm_s'] for r in rows])),cases=rows)


def contract(dataset,identity):
    paths=[Path(__file__),ROOT/'scripts/train_vertical_kinematic_skills.py',ROOT/'docs/kinematic-skills-calm-protocol.md',
        ROOT/'src/myo/vertical_servo_calm.py',ROOT/'src/myo/vertical_servo_skills.py',
        ROOT/'src/myo/vertical_kinematic_error.py',ROOT/'src/myo/vertical_kinematic_servo.py',
        ROOT/'src/myo/vertical_kinematic_reward.py']
    result=dict(schema=SCHEMA,lower=identity,dataset_sha256=dataset.sha,skill_dt_s=.02,lower_dt_s=.005,
        state_order=STATE_NAMES,reference='q/v21x100ms[-300,+1700]; /[.05,.1]',code_dim=8,
        discriminator_input='newest first q/v16x20ms + code8',
        action=dict(center=TARGET_CENTER.tolist(),scale=TARGET_SCALE.tolist()),predictor=None,
        sources={str(p.relative_to(ROOT)):sha256(p) for p in paths})
    return json.loads(json.dumps(result))


def save(model,env,path):
    path=Path(path);vec=model.get_env()
    model.skill_contract=contract(env.dataset,env.lower_identity);model.dataset_path=env.dataset.path
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),monitor_rewards=copy.deepcopy(vec.envs[0].rewards),seeds=vec._seeds,options=vec._options)
    temporary=path.with_name('.'+path.stem+'.writing.zip');model.save(temporary)
    sidecar=Path(str(temporary)+'.metadata.json')
    sidecar.write_text(json.dumps(dict(contract=model.skill_contract,dataset_path=env.dataset.path,steps=model.num_timesteps,
        checkpoint_sha256=sha256(temporary),policy_sha256=parameter_hash(model.policy),
        discriminator_sha256=parameter_hash(model.discriminator)),indent=2)+'\n')
    os.replace(temporary,path);os.replace(sidecar,Path(str(path)+'.metadata.json'))


def load(path,lower_model,identity,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text());dataset=ServoDataset(meta['dataset_path'])
    expected=contract(dataset,identity)
    if meta['contract']!=expected or sha256(path)!=meta['checkpoint_sha256']:
        raise ValueError('Kinematic skills checkpoint contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=SkillEnv(dataset,lower_model,identity)
    model=SkillPPO.load(path,env=env,device='cpu',force_reset=False)
    if model.skill_contract!=expected or parameter_hash(model.policy)!=meta['policy_sha256'] or parameter_hash(model.discriminator)!=meta['discriminator_sha256']:
        raise ValueError('Kinematic skills checkpoint identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);vec=model.get_env()
    vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.bind(env);model.install_exploration()
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
