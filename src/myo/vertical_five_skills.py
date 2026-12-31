"""Five position-independent skill identities over the frozen q/v muscle servo."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from . import vertical_kinematic_skills as base
from .vertical_direct_acceleration import DirectPPO
from .vertical_acceleration_protocol import Monitor, configure_phase

ROOT, sha256, parameter_hash = base.ROOT, base.sha256, base.parameter_hash
ServoDataset, load_lower = base.ServoDataset, base.load_lower
TARGET_CENTER, TARGET_SCALE = base.TARGET_CENTER, base.TARGET_SCALE
SCHEMA = 'myo.five_transferable_skills.v1.1'
NAMES = ('hold', 'up', 'down', 'fast_up', 'fast_down')
SPEEDS = np.array([0., .005, -.005, .012, -.012])
CONTEXTS = {'train': (-.005, 0., .005), 'dev': (-.0025, .0025), 'test': (-.0075, .0075)}
DT, BURNIN, SCORED, CAP = .02, 5, 40, 1048576
DATA = ROOT/'runs/five_skills/K5T01/data.pt'
PROTOCOL = ROOT/'docs/five-transferable-skills-protocol.md'
TRACE_COLUMNS = ['time', 'q', 'v', 'q_target', 'v_target', 'excitation0', 'excitation1',
                 'activation0', 'activation1', 'reward', 'failed', 'skill', 'context', 'step']


def canonical_references():
    t = np.linspace(0, .4, 21)
    return np.array([np.c_[v*t, np.full(21,v)]/[.05,.1] for v in SPEEDS],
                    dtype=np.float32).reshape(5,42)


def profile(q0, skill, t):
    s = np.clip(t/.2, 0, 1)
    v = SPEEDS[skill]*(3*s*s-2*s*s*s)
    integrated = .2*(s**3-.5*s**4)+max(0., t-.2)
    return np.array([q0+SPEEDS[skill]*integrated, v])


def write(path, data):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n'); tmp.replace(path)


def metrics(trace, q0, skill):
    a = np.asarray(trace); selected = a[:,13] > BURNIN+10
    if not selected.any(): selected = np.ones(len(a),dtype=bool)
    v = a[selected,2]; speed = SPEEDS[skill]
    rmse = float(np.sqrt(np.mean((v-speed)**2)))
    drift = float(a[-1,1]-q0); span = float(np.ptp(a[:,1]))
    gain = float(v.mean()/speed) if speed else None
    failed = bool(a[:,10].any())
    cost = float(np.mean(((v-speed)/.005)**2)) + 100*failed
    if not speed: cost += (drift/.003)**2
    passed = not failed and rmse <= (.004 if skill>=3 else .003)
    passed = passed and (.5<=gain<=1.5 if speed else abs(drift)<=.003 and span<=.003)
    return dict(name=NAMES[skill],skill=skill,failed=failed,passed=bool(passed),M=float(cost),
                v_rmse_mm_s=rmse*1000,v_mean_mm_s=float(v.mean()*1000),
                gain=gain,drift_mm=drift*1000,span_mm=span*1000)


def row(env, target, reward=0., failed=False):
    p=env.physical
    return [p.time,p.position,p.velocity,*target,*p.excitation,*p.activation,
            reward,failed,env.skill_id,env.context_id,env.steps]


def make_data(path=DATA):
    """Physical references, without training or editing an evolved physical state."""
    path=Path(path)
    if path.exists(): raise FileExistsError('Preserve the registered physical bank')
    dataset=ServoDataset();lower,identity=load_lower();world=base.World(dataset,lower,identity)
    result=dict(schema=SCHEMA,lower=identity,dataset_sha=dataset.sha,contexts=CONTEXTS,
                source_SHA=sha256(Path(__file__)),protocol_SHA=sha256(PROTOCOL),
                references=canonical_references(),starts={},demonstrations={},oracle={})
    for split,positions in CONTEXTS.items():
        starts=[]; demos=[]; oracle=[]
        for context,q in enumerate(positions):
            world.servos[0].reset_position(q)
            world.history[0]=[world.plants[0].position,world.plants[0].velocity]
            world.targets[0]=(np.array([q,0])-TARGET_CENTER)/TARGET_SCALE
            world.age[0]=0
            for _ in range(50):
                _,failed,_=world.step_targets(np.array([[q,0.]]));assert not failed[0]
            world.age[0]=0;starts.append(copy.deepcopy(world.snapshot()))
            q0=float(world.plants[0].position)
            if split=='test':continue
            for skill in range(5):
                world.restore(copy.deepcopy(starts[-1]));samples=[];histories=[]
                for step in range(1,46):
                    target=profile(q0,skill,step*DT)
                    assert np.all(abs((target-TARGET_CENTER)/TARGET_SCALE)<=1+1e-12)
                    _,failed,_=world.step_targets(target[None]);assert not failed[0]
                    p=world.plants[0]
                    samples.append([p.time,p.position,p.velocity,*target,*p.excitation,*p.activation,
                                    0.,False,skill,context,step])
                    histories.append((world.history[0]/[.05,.1]).astype(np.float32).ravel().copy())
                demos.append(dict(skill=skill,context=context,q0=q0,trace=np.array(samples),
                                  histories=np.array(histories)))
                # Same 5+40 interval and post-start scoring convention as motor evaluation.
                scored=np.array(samples[BURNIN:BURNIN+SCORED])
                report=metrics(scored,q0,skill);report.update(context=context,q_requested=q)
                oracle.append(report)
        result['starts'][split]=starts;result['demonstrations'][split]=demos;result['oracle'][split]=oracle
    path.parent.mkdir(parents=True,exist_ok=True);torch.save(result,path)
    write(path.with_suffix('.json'),dict(schema=SCHEMA,SHA=sha256(path),oracle=result['oracle'],
                                        source_SHA=result['source_SHA'],protocol_SHA=result['protocol_SHA']))
    world.close();return result


def read_data(path=DATA):
    result=torch.load(path,map_location='cpu',weights_only=False)
    if result['schema']!=SCHEMA or result['protocol_SHA']!=sha256(PROTOCOL):
        raise ValueError('Different five-skill physical corpus/protocol')
    np.testing.assert_array_equal(result['references'],canonical_references())
    return result


class SkillEnv(base.SkillEnv):
    def __init__(self,dataset,lower,identity,data,split='train'):
        super().__init__(dataset,lower,identity)
        self.data,self.split=data,split
        self.remaining=[];self.skill_id=self.context_id=0;self.start_q=0.
        self.burnin_predictor=None;self.burnin_transitions=self.burnin_episodes=0
        self.burnin_trace=[]

    def observation(self):
        return np.r_[self.world.state()[0].numpy(),self.data['references'][self.skill_id]].astype(np.float32)

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        n=len(CONTEXTS[self.split])
        if seed is not None:self.remaining=[]
        if options is None:
            if not self.remaining:self.remaining=self.np_random.permutation(5*n).tolist()
            self.skill_id,self.context_id=divmod(self.remaining.pop(),n)
        else:self.skill_id,self.context_id=options['skill'],options['context']
        self.world.restore(copy.deepcopy(self.data['starts'][self.split][self.context_id]))
        self.start_q=float(self.physical.position);self.steps=0;self.done=False;self.episode+=1
        if self.burnin_predictor is None:raise RuntimeError('Bind preparation policy')
        recorder,evaluator=self.recorder,self.reward_evaluator
        self.recorder=self.reward_evaluator=None;self.burnin_trace=[]
        try:
            for _ in range(BURNIN):
                action=self.burnin_predictor(self.observation())
                _,_,failed,_,info=self.step(action)
                self.burnin_transitions+=1
                self.burnin_trace.append(row(self,info['target'],0.,failed))
                if failed:raise RuntimeError('Physical failure during pure warmup')
        finally:self.recorder,self.reward_evaluator=recorder,evaluator
        self.burnin_episodes+=1
        return self.observation(),{}

    def step(self,action):
        if self.done:raise RuntimeError('Reset the finished skill episode')
        _,failed,_=self.world.step(np.asarray(action)[None]);failed=bool(failed[0]);self.steps+=1
        h=(self.world.history[0]/[.05,.1]).astype(np.float32).ravel()
        raw=self.data['references'][self.skill_id].copy()
        style=0. if self.reward_evaluator is None else self.reward_evaluator(h,raw)
        if self.recorder is not None:self.recorder(h,raw)
        self.done=failed or self.steps>=BURNIN+SCORED
        target=TARGET_CENTER+(2*np.asarray(action)-1)*TARGET_SCALE
        info=dict(physical_failure=failed,history=h,reference=raw,style_reward=style,
                  q_m=self.physical.position,v_m_s=self.physical.velocity,target=target.tolist(),
                  excitation=self.physical.excitation.copy(),activation=self.physical.activation.copy(),
                  skill=self.skill_id,context=self.context_id,episode_step=self.steps)
        return self.observation(),float(style-10*failed),failed,self.done and not failed,info

    def snapshot(self):
        return dict(world=self.world.snapshot(),split=self.split,remaining=self.remaining.copy(),
                    episode=self.episode,skill_id=self.skill_id,context_id=self.context_id,
                    start_q=self.start_q,steps=self.steps,done=self.done,
                    rng=copy.deepcopy(self.np_random.bit_generator.state),
                    burnin_transitions=self.burnin_transitions,burnin_episodes=self.burnin_episodes,
                    burnin_trace=copy.deepcopy(self.burnin_trace))

    def restore(self,saved):
        self.world.restore(saved['world'])
        for key in ('split','remaining','episode','skill_id','context_id','start_q','steps','done',
                    'burnin_transitions','burnin_episodes','burnin_trace'):
            setattr(self,key,copy.deepcopy(saved[key]))
        self.np_random.bit_generator.state=copy.deepcopy(saved['rng'])


class SkillPPO(base.SkillPPO):
    def bind(self,env):
        super().bind(env)
        env.burnin_predictor=lambda obs:self.predict(obs,deterministic=False)[0]

    def guarded_step(self,loss,observations,old):
        z=self.policy.mlp_extractor.encoder(torch.as_tensor(canonical_references()))
        uniform=torch.logsumexp(-2*torch.pdist(z).square(),0)-np.log(10)
        return DirectPPO.guarded_step(self,loss+.05*uniform,observations,old)

    def _wrong(self,h,ids):
        other=(ids+torch.randint(1,5,ids.shape))%5
        return h,other

    @torch.no_grad()
    def quality(self,current_h,current_r,fake_h,fake_r):
        encoder=self.policy.mlp_extractor.encoder
        refs=torch.as_tensor(canonical_references());z=encoder(refs)
        h=torch.as_tensor(self.dev_h);ids=torch.as_tensor(self.dev_ids)
        d=self.discriminator(h,z[ids]);rr=(1-.25*(d-1).square()).clamp_min(0)
        wrong_ids=(ids+1)%5;wrong=self.discriminator(h,z[wrong_ids]);wr=(1-.25*(wrong-1).square()).clamp_min(0)
        ratios=[];families={}
        for k,name in enumerate(NAMES):
            mask=ids==k
            pos=float((d[mask]>0).double().mean());real=float(rr[mask].mean())
            neg=float((wrong[mask]<0).double().mean());margin=float((rr[mask]-wr[mask]).mean())
            families[name]=dict(real_positive=pos,real_reward=real,wrong_negative=neg,margin=margin)
            ratios.extend([pos/.9,real/.65,neg/.9,margin/.1])
        far={}
        for key,hh,raw in (('current',current_h,current_r),('replay',fake_h,fake_r)):
            if not len(hh):far[key]=dict(count=0);continue
            hh=np.asarray(hh);raw=np.asarray(raw)
            ii=np.argmin(((raw[:,None]-canonical_references()[None])**2).sum(-1),axis=1)
            mean=hh.reshape(-1,16,2)[:,:,1].mean(1)*.1
            keep=np.abs(mean-SPEEDS[ii])>=np.where(ii==0,.004,.006)
            far[key]=dict(count=int(keep.sum()))
            if keep.sum()>=32:
                scores=self.discriminator(torch.as_tensor(hh[keep]),z[torch.as_tensor(ii[keep])])
                rewards=(1-.25*(scores-1).square()).clamp_min(0)
                negative=float((scores<0).double().mean());margin=float(rr.mean()-rewards.mean())
                far[key].update(negative=negative,margin=margin);ratios.extend([negative/.9,margin/.1])
        dev_ls=float(.5*((d-1).square().mean()+(wrong+1).square().mean()))
        return dict(ready=bool(min(ratios)>=1),score=float(np.clip(min(ratios),0,1)),
                    dev_ls=dev_ls,families=families,far=far)

    def fit_discriminator(self):
        current_h=np.array(self.pending_h,dtype=np.float32).reshape(-1,32)
        current_r=np.array(self.pending_r,dtype=np.float32).reshape(-1,42)
        fake_h=np.concatenate((self.replay_h,current_h));fake_r=np.concatenate((self.replay_r,current_r))
        refs=torch.as_tensor(canonical_references());encoder=self.policy.mlp_extractor.encoder
        start=self.disc_updates;minimum=64 if not self.bootstrap_done else 8
        tail=[];anchor=float('inf');stale=0;last=0.
        while self.disc_updates-start<131072:
            chunk=minimum if self.disc_updates==start else (512 if self.disc_updates-start>=32768 else 64)
            for _ in range(min(chunk,131072-(self.disc_updates-start))):
                if self.disc_updates>=1048576:raise base.DiscriminatorFailure('D total budget')
                # Equal-size real pools provide balanced identity/context sampling.
                ix=torch.randint(len(self.bank_h),(128,)).numpy()
                real=torch.tensor(self.bank_h[ix],requires_grad=True);ids=torch.as_tensor(self.bank_ids[ix])
                with torch.no_grad():z=encoder(refs);_,wrong_ids=self._wrong(real,ids)
                wrong=self.discriminator(real.detach(),z[wrong_ids])
                if len(fake_h):
                    ri=torch.randint(len(fake_h),(64,)).numpy()
                    fh=torch.as_tensor(fake_h[ri]);fr=torch.as_tensor(fake_r[ri])
                    with torch.no_grad():fz=encoder(fr)
                    generated=self.discriminator(fh,fz)
                    negative=.5*((wrong+1).square().mean()+(generated+1).square().mean())
                else:negative=(wrong+1).square().mean()
                positive=self.discriminator(real,z[ids])
                ls=.5*((positive-1).square().mean()+negative)
                gradient=torch.autograd.grad(positive.sum(),real,create_graph=True)[0]
                decay=sum(p.square().sum() for p in self.discriminator.parameters() if p.ndim>1)
                loss=ls+.005*gradient.square().sum(-1).mean()+.01*self.discriminator.head.weight.square().sum()+1e-4*decay
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite five-skill D loss')
                self.disc_optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.discriminator.parameters(),5.)
                self.disc_optimizer.step();self.disc_updates+=1;last=float(loss.detach())
            q=self.quality(current_h,current_r,fake_h,fake_r);tail.append(q['ready']);tail=tail[-8:]
            if (self.disc_updates-start)%512<64:
                print('D_FIT '+json.dumps(dict(updates=self.disc_updates-start,**q)),flush=True)
            if len(tail)==8 and all(tail[-3:]) and sum(tail)>=6:break
            improved=q['dev_ls']<=anchor*.995
            if improved:anchor=q['dev_ls']
            stale=0 if improved else stale+1
            if self.disc_updates-start>=32768 and stale>=6:
                raise base.DiscriminatorFailure('D plateau: '+json.dumps(q))
        else:raise base.DiscriminatorFailure('D recovery budget')
        self.replay_h,self.replay_r=fake_h[-8192:].copy(),fake_r[-8192:].copy()
        self.pending_h,self.pending_r=[],[]
        self.bootstrap_done=True
        return dict(updates=self.disc_updates-start,total_updates=self.disc_updates,loss=last,tail=tail,**q)

    def train(self):
        if not self.bootstrap_done:raise RuntimeError('Prefit D before the first PPO rollout')
        DirectPPO.train(self)
        self.last_audit['discriminator']=self.fit_discriminator()


def make_model(dataset,lower,identity,data,*,n_steps=1024,n_epochs=10):
    env=SkillEnv(dataset,lower,identity,data)
    model=SkillPPO(base.Policy,env,device='cpu',seed=0,learning_rate=3e-4,n_steps=n_steps,
        batch_size=min(128,n_steps),n_epochs=n_epochs,gamma=.99,gae_lambda=.95,clip_range=.2,
        ent_coef=.001,vf_coef=.5,max_grad_norm=.5,target_kl=.03,
        rollout_buffer_class=base.PreciseBuffer,policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
        optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    for split,prefix in (('train','bank'),('dev','dev')):
        h=[];ids=[]
        for demo in data['demonstrations'][split]:
            for i in range(19,45):h.append(demo['histories'][i]);ids.append(demo['skill'])
        setattr(model,prefix+'_h',np.array(h));setattr(model,prefix+'_ids',np.array(ids))
    model.bank_r=canonical_references()[model.bank_ids];model.bank_near=model.bank_r.copy()
    model.bind(env);return model,env


@torch.no_grad()
def evaluate(model,dataset,lower,identity,data,split='dev',*,oracle=False,deterministic=True,seeds=(0,),samples=True):
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=SkillEnv(dataset,lower,identity,data,split);env.reward_evaluator=None if oracle else model.style_reward
    rows=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for skill in range(5):
                for context in range(len(CONTEXTS[split])):
                    def choose(obs):
                        if oracle:
                            target=profile(env.start_q,skill,(env.steps+1)*DT)
                            return .5*(1+(target-TARGET_CENTER)/TARGET_SCALE)
                        return model.predict(obs,deterministic=deterministic)[0]
                    env.burnin_predictor=choose
                    obs,_=env.reset(seed=seed,options=dict(skill=skill,context=context));trace=[]
                    while not env.done:
                        action=choose(obs);obs,reward,failed,_,info=env.step(action)
                        trace.append(row(env,info['target'],reward,failed))
                    report=metrics(trace,env.start_q,skill)
                    report.update(split=split,context=context,seed=seed,q0_mm=env.start_q*1000,
                                  samples=trace if samples else [],burnin=copy.deepcopy(env.burnin_trace) if samples else [])
                    rows.append(report)
    finally:
        env.close();random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    families={name:dict(successes=sum(r['passed'] for r in rows if r['name']==name),
                        total=sum(r['name']==name for r in rows)) for name in NAMES}
    return dict(split=split,steps=model.num_timesteps,deterministic=deterministic,oracle=oracle,
                mean_profile_mse=float(np.mean([r['M'] for r in rows])),successes=sum(r['passed'] for r in rows),
                total=len(rows),failures=sum(r['failed'] for r in rows),families=families,cases=rows)


def monitor_panel(model,dataset,lower,identity,data):
    panels=[evaluate(model,dataset,lower,identity,data,s) for s in ('train','dev')]
    rows=[r for p in panels for r in p['cases']]
    return dict(steps=model.num_timesteps,mean_profile_mse=float(np.mean([r['M'] for r in rows])),
                successes=sum(r['passed'] for r in rows),total=len(rows),failures=sum(r['failed'] for r in rows),
                families={name:dict(successes=sum(r['passed'] for r in rows if r['name']==name),
                                     total=sum(r['name']==name for r in rows)) for name in NAMES},cases=rows)


def contract(dataset,identity,data_path=DATA):
    result=base.contract(dataset,identity)
    result.update(schema=SCHEMA,study='KS-FIVE-TRANSFER-01',version='1.1',
                  reference='five immutable canonical q/v arrays; one per identity, independent of start/context/time',
                  data_path=str(Path(data_path).resolve()),data_sha=sha256(data_path),
                  speed_m_s=SPEEDS.tolist(),contexts=CONTEXTS,burnin_steps=BURNIN,scored_steps=SCORED,
                  normalization=[.05,.1],reward='conditional LS D only; max(0,1-.25*(D-1)^2)-10*failure',
                  R1=.005,canonical_sha=__import__('hashlib').sha256(canonical_references().tobytes()).hexdigest())
    for path in (Path(__file__),ROOT/'scripts/train_five_skills.py',PROTOCOL):
        result['sources'][str(path.relative_to(ROOT))]=sha256(path)
    return json.loads(json.dumps(result))


def save(model,env,path):
    path=Path(path);vec=model.get_env()
    model.skill_contract=contract(env.dataset,env.lower_identity)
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
    if expected!=meta['contract'] or sha256(path)!=meta['checkpoint_sha']:raise ValueError('Five-skill contract mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=SkillEnv(dataset,lower,identity,data);model=SkillPPO.load(path,env=env,device='cpu',force_reset=False)
    if model.skill_contract!=expected or model.num_timesteps!=meta['steps'] or parameter_hash(model.policy)!=meta['policy_sha'] or parameter_hash(model.discriminator)!=meta['D_sha']:
        raise ValueError('Five-skill runtime mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env);model.install_exploration()
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset=env.done;vec.envs[0].rewards=saved['monitor_rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta
