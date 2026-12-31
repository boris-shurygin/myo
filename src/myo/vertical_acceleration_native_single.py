"""One acceleration reference recorded from an actual delayed elastic rollout."""
import copy
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import vertical_acceleration_calm as core
from . import vertical_acceleration_fraction as fraction
from . import vertical_acceleration_short as short
from . import vertical_acceleration_tempered as tempered
from .train_vertical_ppo import write_json
from .vertical_motion_ppo import MotionPPO, parameter_hash
from .vertical_muscles import VerticalMuscles, VerticalConfig

DT, HISTORY, ACC_SCALE = core.DT, core.HISTORY, core.ACC_SCALE
REFERENCE_SIZE, OBS_SIZE = core.REFERENCE_SIZE, core.OBS_SIZE
PRE_ROLL_S, DURATION_S, TAIL_S = .1, .5, 0.
SCHEMA = 'myo.acceleration_native_single.v1'


@lru_cache(maxsize=1)
def witness():
    """Generated labels, never a look-ahead into the learner's physical state."""
    physical = VerticalMuscles(VerticalConfig(variant=4)); physical.reset()
    base = physical.excitation.copy(); commands, states, velocities = [], [], [physical.velocity]
    for index in range(round((PRE_ROLL_S+DURATION_S)/DT)):
        t=index*DT; x=(t-.06)/.4; command=base.copy()
        if 0 < x < 1:
            command[0] += .02*np.sin(2*np.pi*x)*np.sin(np.pi*x)**2
        physical.step(command)
        commands.append(command.copy()); states.append(physical.state().copy()); velocities.append(physical.velocity)
    return dict(times=np.arange(len(velocities))*DT, velocities=np.array(velocities),
        commands=np.array(commands), states=np.array(states), baseline=base)


def interval(skill, phase, rate, dt=DT):
    phase,rate,dt=np.broadcast_arrays(np.asarray(phase,dtype=np.float64),
        np.asarray(rate,dtype=np.float64),np.asarray(dt,dtype=np.float64))
    if np.any(rate <= 0):
        raise ValueError('This sanity check has a positive fixed phase rate')
    start=PRE_ROLL_S+phase*DURATION_S; duration=rate*DURATION_S*dt
    ref=witness()
    return (np.interp(start+duration,ref['times'],ref['velocities'])-
            np.interp(start,ref['times'],ref['velocities']))/duration


@dataclass(frozen=True)
class NativeSkill(core.AccelerationSkill):
    """Serialization tag: magnitude is command amplitude, not a kinematic target."""
    def features(self):
        return (interval(self,np.linspace(0.,1.,REFERENCE_SIZE),1/DURATION_S)/ACC_SCALE).astype(np.float32)


def skills(split='train'):
    if split not in ('train','validation','test'):
        raise ValueError('Unknown split')
    return (NativeSkill('native_bipolar','native',.02,DURATION_S),)


def histories(ids, phase, rate, valid=None):
    ids,phase,rate=np.broadcast_arrays(ids,phase,rate)
    if np.any(ids != 0): raise ValueError('Exactly one reference')
    phase,rate=phase.ravel(),rate.ravel()
    phases=phase[:,None]+np.arange(-HISTORY+1,1)*rate[:,None]*DT
    valid=np.broadcast_to(HISTORY if valid is None else valid,phase.shape)
    mask=np.arange(HISTORY)[None] >= HISTORY-valid[:,None]
    target=interval(skills()[0],phases,rate[:,None])/ACC_SCALE
    return np.concatenate((target*mask,phases*mask,
        np.broadcast_to(rate[:,None],phases.shape)*mask,mask),axis=-1).astype(np.float32)


def expected_history(history,references):
    canonical=torch.tensor(skills()[0].features()).expand_as(references)
    if not torch.allclose(references,canonical,atol=1e-6,rtol=0):
        raise ValueError('Replay outside the single native reference')
    result=history.clone(); phase=history[:,HISTORY:2*HISTORY].double().numpy()
    rate=history[:,2*HISTORY:3*HISTORY].double().numpy()
    duration=history[:,3*HISTORY:].double().numpy()
    target=interval(skills()[0],phase,np.where(duration>0,rate,1/DURATION_S),
                    np.where(duration>0,duration*DT,DT))/ACC_SCALE
    result[:,:HISTORY]=torch.tensor(target*(duration>0),dtype=torch.float32)
    return result


class AccelerationEnv(core.AccelerationEnv):
    observation=fraction.AccelerationEnv.observation

    def __init__(self,reward_kind='discriminator'):
        if reward_kind not in ('discriminator','direct'):
            raise ValueError('Unknown reward')
        self.reward_kind=reward_kind
        super().__init__('train',False)

    def reset(self,*,seed=None,options=None):
        if options: raise ValueError('Exactly one fixed initial condition')
        gym.Env.reset(self,seed=seed)
        self.skill=skills()[0]; self.rate=1/DURATION_S; self.phase=-PRE_ROLL_S*self.rate
        self.physical.reset(0.); self.previous=self.physical.excitation.copy()
        self.acc_history=np.zeros(HISTORY,np.float32); self.phase_history=np.zeros(HISTORY,np.float32)
        self.rate_history=np.zeros(HISTORY,np.float32); self.mask=np.zeros(HISTORY,np.float32)
        self.done=False
        return self.observation(),{}

    def step(self,action):
        if self.done: raise RuntimeError('Reset the finite skill')
        velocity,time,phase=self.physical.velocity,self.physical.time,self.phase
        failed=False
        try: self.physical.step(action)
        except RuntimeError as exc:
            if 'left the benchmark workspace' not in str(exc): raise
            failed=True
        elapsed=self.physical.time-time; actual=(self.physical.velocity-velocity)/elapsed
        desired=float(interval(self.skill,phase,self.rate,elapsed))
        for buffer,value in ((self.acc_history,actual/ACC_SCALE),(self.phase_history,phase),
                             (self.rate_history,self.rate),(self.mask,min(elapsed/DT,1.))):
            buffer[:-1]=buffer[1:]; buffer[-1]=value
        self.phase+=self.rate*elapsed; self.previous=np.asarray(action).copy()
        h=np.r_[self.acc_history,self.phase_history,self.rate_history,self.mask].astype(np.float32)
        scored=time>=PRE_ROLL_S-1e-9
        if self.reward_kind=='direct': reward=-((actual-desired)/ACC_SCALE)**2 if scored else 0.
        else:
            if self.reward_evaluator is None: raise RuntimeError('Attach discriminator')
            reward=self.reward_evaluator(h,self.skill.features()) if scored else 0.
        complete=not failed and self.physical.time+1e-9>=PRE_ROLL_S+DURATION_S
        self.done=failed or complete
        info=dict(acceleration_m_s2=actual,target_acceleration_m_s2=desired,
            acceleration_error_m_s2=actual-desired,amp_history=h,amp_reference=self.skill.features(),
            reward_scored=scored,physical_failure=failed,skill_completed=complete,
            physical_time_s=self.physical.time,physical_q_m=self.physical.position,
            physical_v_m_s=self.physical.velocity,interval_dt_s=elapsed)
        return self.observation(),reward-10.*failed,self.done,False,info

    def snapshot(self):
        return dict(super().snapshot(),reward_kind=self.reward_kind,clock=SCHEMA)

    def restore(self,saved):
        if saved.get('clock') != SCHEMA or saved['reward_kind']!=self.reward_kind:
            raise ValueError('Native single snapshot mismatch')
        super().restore(saved); self.skill=NativeSkill(**saved['skill'])


@lru_cache(maxsize=2)
def _panels(split):
    result=[]
    phase=np.linspace(0.,1.,97)+(0.0017 if split=='validation' else 0.)
    h=histories(np.zeros(len(phase)),phase,np.full(len(phase),1/DURATION_S))
    for active in (True,False):
        sample=h[np.sqrt(np.mean(h[:,:HISTORY]**2,axis=-1)) >= .2] if active else h
        result.append((skills()[0].name,active,torch.tensor(sample),
            torch.tensor(np.repeat(skills()[0].features()[None],len(sample),0))))
    return result


class NativePPO(tempered.TemperedPPO):
    def guarded_step(self,loss,observations,old):
        # One code: there are no pairs on which to apply diversity/uniformity.
        return MotionPPO.guarded_step(self,loss,observations,old)

    @torch.no_grad()
    def quality(self):
        components, diagnostics, losses = [], {}, []
        reward = lambda x: (2*F.softplus(x/tempered.TEMPERATURE)).clamp(max=20)
        for split in ('train', 'validation'):
            diagnostics[split] = {}
            for name, active, h, refs in _panels(split):
                z = self.policy.mlp_extractor.encoder(refs)
                logit = self.discriminator(h, z); real = reward(logit)
                fine = []
                for sign in (-1., 1.):
                    near, far = h.clone(), h.clone()
                    near[:, :HISTORY] += sign*.5; far[:, :HISTORY] += sign*2.
                    n = reward(self.discriminator(near, z)); f = reward(self.discriminator(far, z))
                    fine.append(((real > n) & (n > f)).float())
                q = dict(fine_rank=float(torch.cat(fine).mean()))
                components.append(q['fine_rank']/.85)
                if active:
                    zero, reverse = h.clone(), h.clone()
                    if name.endswith('_zero'):
                        zero[:, :HISTORY] += .5; reverse[:, :HISTORY] -= .5
                    else:
                        zero[:, :HISTORY] = 0.; reverse[:, :HISTORY] *= -1.
                    a_logit, b_logit = self.discriminator(zero, z), self.discriminator(reverse, z)
                    a, b = reward(a_logit), reward(b_logit)
                    q.update(rank_zero=float((real > a).float().mean()),
                        rank_reverse=float((real > b).float().mean()),
                        margin=float(torch.minimum(real-a, real-b).median()))
                    components.extend([q['rank_zero']/.9, q['rank_reverse']/.9, q['margin']/.02])
                    losses.append(float((2*F.softplus(-logit).mean()+
                        F.softplus(a_logit).mean()+F.softplus(b_logit).mean())/4))
                diagnostics[split][name+('/active' if active else '/whole')] = q
        score = min(components)
        return dict(passed=score >= 1., score=score,
            mean_score=float(np.minimum(components, 1.1).mean()),
            balanced_bce=float(np.mean(losses)), profiles=diagnostics)

    def fit_discriminator(self, maximum_updates=8192):
        before = parameter_hash(self.policy)
        self.replay_h = np.concatenate((self.replay_h,
            np.asarray(self.pending_h, np.float32).reshape(-1, 4*HISTORY)))[-8192:]
        self.replay_r = np.concatenate((self.replay_r,
            np.asarray(self.pending_r, np.float32).reshape(-1, REFERENCE_SIZE)))[-8192:]
        self.pending_h, self.pending_r = [], []
        best, best_key, best_bce, progress_score, stale, trace = None, None, np.inf, -np.inf, 0, []
        durations = np.array([s.duration_s for s in skills()])
        tails = np.array([0. if s.family == 'coast' else TAIL_S for s in skills()])
        for update in range(1, maximum_updates+1):
            ids = np.random.randint(len(skills()), size=128)
            rates = np.random.choice([.75, 1., 1.25], 128)/durations[ids]
            phases = np.random.uniform(size=128)*(1+tails[ids]*rates)
            phases[:64] = np.random.uniform(size=64)
            lengths = np.random.choice([1, 2, 3], 128, p=[.01, .01, .98])
            real = torch.tensor(histories(ids, phases, rates, lengths), requires_grad=True)
            refs = torch.tensor(np.stack([skills()[i].features() for i in ids]))
            with torch.no_grad():
                z = self.policy.mlp_extractor.encoder(refs)
            wrong = real.detach().clone()
            bias = np.random.choice([-1., 1.], (128, 1))*np.random.uniform(.25, 4., (128, 1))
            perturb = bias+np.random.normal(0., .1, (128, HISTORY))
            wrong[:, :HISTORY] += torch.tensor(perturb, dtype=torch.float32)*(wrong[:, 3*HISTORY:] > 0)
            active = real[:, :HISTORY].detach().square().mean(-1).sqrt() >= .2
            zero = active & (torch.arange(128) % 3 == 0)
            reverse = active & (torch.arange(128) % 3 == 1)
            wrong[zero, :HISTORY] = 0.; wrong[reverse, :HISTORY] = -real.detach()[reverse, :HISTORY]
            positive, negative = self.discriminator(real, z), self.discriminator(wrong, z)
            classification = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
            if len(self.replay_h):
                index = np.random.randint(len(self.replay_h), size=128)
                fake = torch.tensor(self.replay_h[index]); fr = torch.tensor(self.replay_r[index])
                with torch.no_grad():
                    fz = self.policy.mlp_extractor.encoder(fr)
                    target = expected_history(fake, fr)
                classification = (2*classification+.5*(F.softplus(-self.discriminator(target, fz)).mean()
                                                       +F.softplus(self.discriminator(fake, fz)).mean()))/3
            grad = torch.autograd.grad(positive.sum(), real, create_graph=True)[0][:, :HISTORY]
            loss = classification+5*grad.square().sum(-1).mean()+.01*self.discriminator.logit.weight.square().sum()
            self.disc_optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.); self.disc_optimizer.step()
            if update % 128 == 0 or update == maximum_updates:
                q = self.quality(); trace.append(dict(update=update, **q))
                key = (q['score'], q['mean_score'], -q['balanced_bce'])
                if best_key is None or key > best_key:
                    best_key = key
                    best = copy.deepcopy(self.discriminator.state_dict()), copy.deepcopy(self.disc_optimizer.state_dict())
                bce_progress = q['balanced_bce'] < best_bce*.98
                score_progress = q['score'] > progress_score+.002
                stale = 0 if bce_progress or score_progress else stale+1
                if bce_progress:
                    best_bce = q['balanced_bce']
                if score_progress:
                    progress_score = q['score']
                if update % 1024 == 0:
                    print('D progress', self.num_timesteps, update, round(q['score'], 4), flush=True)
                if q['passed']:
                    reason = 'quality_reached'; break
                if stale >= 32:
                    reason = 'development_plateau'; break
        else:
            reason = 'maximum_updates'
        if reason != 'quality_reached' and best is not None:
            self.discriminator.load_state_dict(best[0]); self.disc_optimizer.load_state_dict(best[1])
        assert before == parameter_hash(self.policy), 'D fitting changed motor weights'
        return dict(updates=update, stop_reason=reason, quality=self.quality(), trace=trace)


def make_model(env,predictor,identity,seed=0,n_steps=1024,n_epochs=10):
    model=fraction.make_model(env,predictor,identity,seed,n_steps,n_epochs)
    model.__class__=NativePPO; model.bind(env)
    model.discriminator_rng=np.random.RandomState(seed+10000).get_state()
    return model


def contract(env,identity):
    result=core.contract(env,identity)
    reference=witness()
    result.update(schema=SCHEMA,physical=env.physical.contract(),reward_kind=env.reward_kind,
        observation_order='state12; phase_fraction; phase_rate_s_inv; native_acceleration_reference101/.1',
        phase_semantics='fraction of the single .5s profile; fixed rate2/s; starts -.2 for .1s unscored pre-roll',
        termination='physical failure OR completed .6s task => terminated=True; never timeout bootstrap',
        reward='unscored pre-roll0; '+('min(20,2*softplus(D/20))' if env.reward_kind=='discriminator' else '-((actual_a-reference_interval_a)/.1)^2')+'; physical failure -10; no q/v targets or effort',
        reference_times_s=(PRE_ROLL_S+np.linspace(0.,DURATION_S,REFERENCE_SIZE)).tolist(),
        reference_features='101 next-20ms interval means indexed by phase0..1; generated from witness velocity integral',
        reference=dict(skill=asdict(skills()[0]),commands_sha256=hashlib.sha256(reference['commands'].tobytes()).hexdigest(),
            generator='balanced preload plus upper excitation .02*sin(2*pi*x)*sin(pi*x)^2, x=(t-.06)/.4 in (0,1); lower unchanged',
            velocities_sha256=hashlib.sha256(reference['velocities'].tobytes()).hexdigest(),
            commands=reference['commands'].tolist(),times=reference['times'].tolist(),velocities=reference['velocities'].tolist()),
        dataset='exactly one recorded physical trajectory, one initial state q=v=0 and fixed tempo; no generalization test',
        contexts=dict(position_m=0.,velocity_m_s=0.,phase_rate_s_inv=2.),episode_seconds=.6,
        gradient_routing='reference E actor PPO only; no multi-code uniformity; critic/D detach E; body predictor frozen',
        evaluation='interval acceleration MSE/NRMSE and waveform gain; q/v never reward, selection or stop')
    for path in (Path(__file__),Path(fraction.__file__),Path(short.__file__),Path(tempered.__file__),
                 Path(__file__).with_name('shared_vertical.py'),Path(__file__).with_name('train_vertical_hierarchy.py'),
                 Path(__file__).parents[2]/'scripts/train_acceleration_native_single.py'):
        result['source_hashes'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    result['source_hashes'].update(env.physical.contract()['source_hashes'])
    return result


def save(model,env,path):
    path=Path(path);vec=model.get_env();wrapper=vec.envs[0]
    model.acceleration_contract=contract(env,model.predictor_identity)
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),monitor_rewards=copy.deepcopy(wrapper.rewards),
        seeds=copy.deepcopy(vec._seeds),options=copy.deepcopy(vec._options),
        pending_h=copy.deepcopy(model.pending_h),pending_r=copy.deepcopy(model.pending_r))
    model.save(path)
    write_json(Path(str(path)+'.metadata.json'),dict(contract=model.acceleration_contract,initialization=model.initialization,
        trained_steps=model.num_timesteps,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_sha256=parameter_hash(model.policy),discriminator_sha256=parameter_hash(model.discriminator)))


def load(path,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text())
    if meta['contract'].get('schema')!=SCHEMA: raise ValueError('Native single checkpoint schema mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=AccelerationEnv(meta['contract']['reward_kind'])
    expected=json.loads(json.dumps(contract(env,meta['contract']['predictor_identity'])))
    if expected!=meta['contract'] or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['checkpoint_sha256']:
        raise ValueError('Native single checkpoint contract mismatch')
    model=NativePPO.load(path,env=env,device='cpu',force_reset=False)
    if (model.num_timesteps!=meta['trained_steps'] or parameter_hash(model.policy)!=meta['policy_sha256']
        or parameter_hash(model.discriminator)!=meta['discriminator_sha256']
        or json.loads(json.dumps(model.acceleration_contract))!=expected or model.initialization!=meta['initialization']):
        raise ValueError('Native single checkpoint identity mismatch')
    saved=model.runtime_checkpoint;env.restore(saved['environment']);model.bind(env)
    model.pending_h,model.pending_r=saved['pending_h'],saved['pending_r']
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['monitor_rewards']
    model.install_exploration()
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta


def metrics(rows,failed=False):
    result=short.metrics(rows,skills()[0],(0.,0.,1/DURATION_S),failed)
    result['profile_nrmse']=float(np.sqrt(result['normalized_profile_mse']))
    result['success']=bool(not failed and result['profile_nrmse']<=.3 and result['active_nrmse']<=.3
                           and .75<=result['waveform_gain']<=1.25)
    return result


def evaluate(model=None,*,deterministic=True,seeds=(0,),teacher=False,teacher_noise=False):
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    mode,bound=(model.policy.training,model.get_env().envs[0].unwrapped) if model is not None else (None,None)
    env=AccelerationEnv(bound.reward_kind if model is not None else 'direct')
    if model is not None: model.bind(env)
    cases=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed);obs,_=env.reset();rows=[];observations=[];step=0;failed=False
            while not env.done:
                observations.append(obs.copy().tolist())
                if teacher:
                    action=witness()['commands'][step]
                    if teacher_noise:
                        action=torch.distributions.Beta(torch.tensor(action*7290.),torch.tensor((1-action)*7290.)).sample().numpy()
                else: action,_=model.predict(obs,deterministic=deterministic)
                obs,reward,_,_,info=env.step(action);failed|=info['physical_failure']
                rows.append([env.physical.time,env.physical.position,env.physical.velocity,
                    info['acceleration_m_s2'],info['target_acceleration_m_s2'],*action,reward]);step+=1
            cases.append(dict(seed=seed,**metrics(rows,failed),samples=rows,observations=observations,
                discounted_return=float(np.asarray(rows)[:,-1]@(.99**np.arange(len(rows))))))
    finally:
        random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
        if model is not None: model.policy.set_training_mode(mode);model.bind(bound)
    return dict(mean_profile_mse=float(np.mean([c['normalized_profile_mse'] for c in cases])),
        mean_active_nrmse=float(np.mean([c['active_nrmse'] for c in cases])),
        mean_gain=float(np.mean([c['waveform_gain'] for c in cases])),
        successes=sum(c['success'] for c in cases),failures=sum(c['failed'] for c in cases),total=len(cases),cases=cases)
