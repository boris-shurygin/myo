"""Task PPO choosing five immutable MHP01 skills above the fast muscle servo."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import explained_variance

from . import motion_similarity_hold_ppo as middle
from . import motion_similarity as similarity
from .vertical_calm_compact import compact_tasks
from .vertical_calm_value import ValueHead, ValueSettings
from .vertical_hierarchy import Task

ROOT, native = middle.ROOT, middle.native
PROTOCOL = ROOT/'docs/goal-skill-upper-protocol-v1.1.md'
OUT = ROOT/'runs/goal_skill_upper/GSU01'
SCHEMA = 'myo.goal_skill_upper.v1'
MIDDLE = middle.OUT/'best.zip'
MIDDLE_SHA = '06681faac0e9f4847e546e5998b346ed0faaba57060df92b183b9fbaf4c66ec4'
INTERVAL, CAP = 8192, 1048576
DT, REPEAT, END = .02, 5, 300
SCHEDULE = dict(discovery=(3e-4,.20),consolidation=(3e-5,.05),
                acquisition=(1.5e-5,.01),refinement=(7.5e-6,0.),probe=(7.5e-6,.20),narrow=(7.5e-6,0.))
SOURCES = tuple(dict.fromkeys((PROTOCOL,ROOT/'docs/goal-skill-upper-protocol.md',Path(__file__),ROOT/'scripts/train_goal_skill_upper.py',
    ROOT/'docs/training-protocol.md',ROOT/'src/myo/vertical_calm_compact.py',
    ROOT/'src/myo/vertical_calm_value.py',ROOT/'src/myo/vertical_hierarchy.py',*middle.SOURCES)))
TRACE_COLUMNS = ['time_s','q_m','v_m_s','goal_q_m','goal_v_m_s','skill','lower_q_m','lower_v_m_s',
    'style_max','style_selected','task_cost','reward','failed','excitation0','excitation1',
    'delivered0','delivered1','activation0','activation1','force0_N','force1_N','strain0','strain1']


def load_stack():
    if similarity.sha(MIDDLE)!=MIDDLE_SHA:raise ValueError('Use registered MHP01 best without memory')
    lower,identity=native.load_lower()
    model,env,meta=middle.load(MIDDLE,lower,identity)
    env.close();model.policy.eval().requires_grad_(False)
    with torch.no_grad():
        codes=model.policy.mlp_extractor.encoder(torch.as_tensor(native.canonical_references())).detach()
        style_codes=model.similarity.encode(torch.as_tensor(similarity.canonical())).detach()
    return dict(lower=lower,lower_id=identity,middle=model,meta=meta,codes=codes,style_codes=style_codes)


def identities(stack):
    return dict(middle_sha=MIDDLE_SHA,middle_policy=native.parameter_hash(stack['middle'].policy),
        lower_policy=native.parameter_hash(stack['lower'].policy),reward=middle.reward_hashes(stack['middle']))


def contract(stack):
    return dict(schema=SCHEMA,study='GOAL-SKILL-UPPER-01',version='1.1',base='PPO-MUSCLE-1.0',
        frozen=identities(stack),middle_contract=stack['meta']['contract'],
        observation='qv history0/100/200ms6,goals now/100ms4,error2,last code5,critic remaining1',
        actions=list(native.NAMES),execution='upper100ms/middle20ms/lower5ms/physics1ms; all frozen mean below upper',
        tasks={s:[asdict(t) for t in compact_tasks(s)] for s in ('train','validation','test')},
        reward='mean5(-min((eq/.005)^2+.25*(ev/.01)^2,25)+.15*maxS); failure penalty covers missing capped future cost',
        acceptance=dict(position_m=.002,velocity_m_s=.010,fraction=.9,style=.8),
        workspace_m=[-.018,.018],gamma=.99**5,gae_lambda=.95,
        schedule={k:list(v) for k,v in SCHEDULE.items()},cap=CAP,interval=INTERVAL,trace_columns=TRACE_COLUMNS,
        sources={str(p.relative_to(ROOT)):similarity.sha(p) for p in SOURCES})


class GoalEnv(gym.Env):
    def __init__(self,stack,split='train'):
        super().__init__();self.stack,self.split=stack,split
        self.world=native.control.RelativeWorld(native.ServoDataset(),stack['lower'],stack['lower_id'])
        self.physical=self.world.plants[0]
        self.action_space=spaces.Discrete(5)
        self.observation_space=spaces.Box(-np.inf,np.inf,(18,),dtype=np.float32)
        self.starts={};self.remaining=[];self.steps=0;self.last_code=0;self.done=True
        self.motion=compact_tasks(split)[0];self.episodes=0;self.preparation_steps=0;self.start_q=0.

    @torch.no_grad()
    def target(self,skill):
        policy=self.stack['middle'].policy
        latent=policy.mlp_extractor.policy_net(torch.cat((self.world.state(),self.stack['codes'][skill:skill+1]),-1))
        action=policy._get_action_dist_from_latent(latent).mode().numpy()[0]
        return native.physical_target(self.physical.position,action)

    @torch.no_grad()
    def scores(self):
        h=torch.as_tensor((self.world.history[0]/[.05,.1]).astype(np.float32).reshape(1,32))
        z=self.stack['middle'].similarity.encode(h)
        return (1-(z-self.stack['style_codes']).square().sum(-1)/4).clamp(0,1).numpy()

    def observation(self):
        history=(self.world.history[0,[0,5,10]]/[.05,.1]).ravel()
        now=np.array(self.motion.reference(self.steps*DT));future=np.array(self.motion.reference(self.steps*DT+.1))
        actual=np.array([self.physical.position,self.physical.velocity])
        return np.r_[history,now/[.05,.1],future/[.05,.1],(now-actual)/[.05,.1],
                     np.eye(5)[self.last_code],max(0,END-self.steps)*DT].astype(np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if seed is not None:self.remaining=[]
        bank=compact_tasks(self.split)
        if options and 'task' in options:self.motion=Task(**options['task'])
        else:
            if not self.remaining:self.remaining=self.np_random.permutation(len(bank)).tolist()
            self.motion=bank[self.remaining.pop()]
        key=str(self.motion.start_m)
        if key not in self.starts:
            q=self.motion.start_m;self.world.servos[0].reset_position(q)
            self.world.history[0]=[self.physical.position,self.physical.velocity]
            self.world.targets[0]=(np.array([q,0])-native.TARGET_CENTER)/native.TARGET_SCALE
            self.world.age[0]=0
            for _ in range(50):
                _,failed,_=self.world.step_targets(np.array([[q,0.]]))
                if failed[0]:raise RuntimeError('Lower preparation failed')
            self.preparation_steps+=50
            self.starts[key]=copy.deepcopy(self.world.snapshot())
        self.world.restore(copy.deepcopy(self.starts[key]))
        for _ in range(5):
            _,failed,_=self.world.step_targets(self.target(0)[None])
            if failed[0]:raise RuntimeError('Middle hold warmup failed')
        self.preparation_steps+=5;self.steps,self.last_code,self.done=0,0,False
        self.episodes+=1;self.start_q=self.physical.position
        return self.observation(),{}

    def step(self,action):
        if self.done:raise RuntimeError('Reset the terminated upper episode')
        skill=int(np.asarray(action).item())
        if not self.action_space.contains(skill):raise ValueError('Unknown skill')
        rows=[];failed=False;micro_before=self.world.servos[0].env.micro_step;time_before=self.physical.time
        for _ in range(REPEAT):
            target=self.target(skill)
            _,bad,_=self.world.step_targets(target[None]);self.steps+=1
            q,v=self.physical.position,self.physical.velocity
            guard=not -.018<=q<=.018;failed=bool(bad[0] or guard)
            goal=np.array(self.motion.reference(self.steps*DT));style=self.scores()
            cost=float(((q-goal[0])/.005)**2+.25*((v-goal[1])/.010)**2)
            reward=-min(cost,25)+.15*float(style.max())
            p=self.physical
            strain=(p.path_lengths()-p.fiber_lengths()-.12)/.12
            rows.append([self.steps*DT,q,v,*goal,skill,*target,float(style.max()),float(style[skill]),
                cost,reward,failed,*p.excitation,*p.delivered,*p.activation,*p.forces(),*strain])
            if failed or self.steps>=END:break
        self.last_code=skill;self.done=failed or self.steps>=END
        penalty=failure_penalty(self.steps,len(rows)) if failed else 0.
        reward=float(np.array(rows)[:,11].sum()/REPEAT)-penalty
        return self.observation(),reward,self.done,False,dict(rows=rows,physical_failure=failed,
            coverage_guard=guard,task=self.motion.name,style=float(np.array(rows)[:,8].mean()),
            lower_intervals=self.world.servos[0].env.micro_step-micro_before,
            physics_steps=round((self.physical.time-time_before)/.001),terminal_penalty=penalty)

    def snapshot(self):
        return dict(world=self.world.snapshot(),starts=copy.deepcopy(self.starts),remaining=self.remaining.copy(),
            steps=self.steps,last_code=self.last_code,done=self.done,motion=asdict(self.motion),split=self.split,
            episodes=self.episodes,preparation_steps=self.preparation_steps,start_q=self.start_q,
            rng=copy.deepcopy(self.np_random.bit_generator.state))

    def restore(self,state):
        self.world.restore(state['world']);self.motion=Task(**state['motion'])
        for key in ('starts','remaining','steps','last_code','done','split','episodes','preparation_steps','start_q'):
            setattr(self,key,copy.deepcopy(state[key]))
        self.np_random.bit_generator.state=copy.deepcopy(state['rng'])

    def close(self):self.world.close()


def failure_penalty(steps,count):
    gamma=.99**REPEAT;remaining=int(np.ceil(max(0,END-steps)/REPEAT))
    return 10.+25*(REPEAT-count)/REPEAT+25*gamma*(1-gamma**remaining)/(1-gamma)


class UpperExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        def network(n):return nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.policy_net,self.value_net=network(17),network(18)
        self.latent_dim_pi=self.latent_dim_vf=128
    def forward_actor(self,x):return self.policy_net(x[:,:17])
    def forward_critic(self,x):return self.value_net(x)
    def forward(self,x):return self.forward_actor(x),self.forward_critic(x)


class UpperPolicy(ActorCriticPolicy):
    epsilon=.2
    def _build_mlp_extractor(self):self.mlp_extractor=UpperExtractor().to(self.device)
    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        self.value_net=ValueHead(self.value_net,ValueSettings(True))
    def _get_action_dist_from_latent(self,latent_pi):
        logits=self.action_net(latent_pi)
        probs=(1-self.epsilon)*logits.softmax(-1)+self.epsilon/5
        self.action_dist.distribution=torch.distributions.Categorical(probs=probs)
        return self.action_dist


def categorical64(d):return torch.distributions.Categorical(logits=d.logits.detach().double())


class UpperPPO(PPO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.accepted_steps=self.rejected_steps=0;self.last_audit={}

    def train(self):
        self.policy.set_training_mode(True);self._update_learning_rate(self.policy.optimizer)
        b=self.rollout_buffer;obs=torch.as_tensor(b.observations.reshape(-1,18),device=self.device)
        with torch.no_grad():old=categorical64(self.policy.get_distribution(obs).distribution)
        self.policy.value_net.update(b.returns,self.policy);scale=float(self.policy.value_net.scale)
        before=self.accepted_steps;rejected=[];accepted=[];losses=[];proceed=True
        for _ in range(self.n_epochs):
            for batch in b.get(self.batch_size):
                value,lp,entropy=self.policy.evaluate_actions(batch.observations,batch.actions.long().flatten())
                advantage=batch.advantages
                if len(advantage)>1:advantage=(advantage-advantage.mean())/(advantage.std()+1e-8)
                ratio=(lp-batch.old_log_prob).exp();clip=self.clip_range(self._current_progress_remaining)
                actor=-torch.minimum(advantage*ratio,advantage*ratio.clamp(1-clip,1+clip)).mean()
                loss=actor+self.vf_coef*((value.flatten()-batch.returns)/scale).square().mean()-self.ent_coef*entropy.mean()
                weights=copy.deepcopy(self.policy.state_dict());optim=copy.deepcopy(self.policy.optimizer.state_dict())
                self.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
                norm=float(nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm));kl=float('inf')
                if np.isfinite(norm):
                    self.policy.optimizer.step()
                    with torch.no_grad():
                        current=categorical64(self.policy.get_distribution(obs).distribution)
                        kl=float(torch.distributions.kl_divergence(old,current).mean().clamp_min(0))
                if not np.isfinite(kl) or kl>self.target_kl:
                    self.policy.load_state_dict(weights);self.policy.optimizer.load_state_dict(optim)
                    self.rejected_steps+=1;rejected.append(kl if np.isfinite(kl) else None);proceed=False;break
                self.accepted_steps+=1;accepted.append(kl);losses.append(float(loss.detach()))
            self._n_updates+=1
            if not proceed:break
        ev=float(explained_variance(b.values.flatten(),b.returns.flatten()))
        self.last_audit=dict(accepted_steps=self.accepted_steps-before,rejected_kl=rejected,
            max_accepted_kl=max(accepted,default=0.),value_scale=scale,
            critic_explained_variance=ev if np.isfinite(ev) else None,
            loss=float(np.mean(losses)) if losses else None)


def make_model(env):
    model=UpperPPO(UpperPolicy,env,seed=0,device='cpu',learning_rate=3e-4,n_steps=1024,batch_size=128,
        n_epochs=10,gamma=.99**5,gae_lambda=.95,clip_range=.2,ent_coef=.001,vf_coef=.5,
        max_grad_norm=.5,target_kl=.03,rollout_buffer_class=native.base.PreciseBuffer,
        policy_kwargs=dict(optimizer_class=torch.optim.RMSprop,
            optimizer_kwargs=dict(alpha=.99,eps=1e-5,momentum=0.,weight_decay=0.)))
    model.exploration_epsilon=.2;model.policy.epsilon=.2
    return model


def save(model,env,path):
    path=Path(path);vec=model.get_env();model.study_contract=contract(env.stack)
    model.runtime_checkpoint=dict(environment=env.snapshot(),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        seeds=copy.deepcopy(vec._seeds),options=copy.deepcopy(vec._options),
        rewards=copy.deepcopy(vec.envs[0].rewards))
    tmp=path.with_name('.'+path.stem+'.writing.zip');model.save(tmp)
    similarity.write(Path(str(tmp)+'.metadata.json'),dict(contract=model.study_contract,sha=similarity.sha(tmp),
        steps=model.num_timesteps,policy_sha=native.parameter_hash(model.policy)))
    os.replace(tmp,path);os.replace(Path(str(tmp)+'.metadata.json'),Path(str(path)+'.metadata.json'))


def load(path,stack,*,resume=False):
    path=Path(path);meta=json.loads(Path(str(path)+'.metadata.json').read_text());expected=contract(stack)
    if meta['contract']!=expected or similarity.sha(path)!=meta['sha']:raise ValueError('Upper checkpoint identity mismatch')
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state();env=GoalEnv(stack)
    model=UpperPPO.load(path,env=env,device='cpu',force_reset=False)
    if model.study_contract!=expected or model.num_timesteps!=meta['steps'] or native.parameter_hash(model.policy)!=meta['policy_sha']:
        raise ValueError('Upper runtime checkpoint mismatch')
    model.policy.epsilon=model.exploration_epsilon;saved=model.runtime_checkpoint;env.restore(saved['environment'])
    vec=model.get_env();vec._seeds,vec._options=saved['seeds'],saved['options']
    vec.envs[0].needs_reset,vec.envs[0].rewards=env.done,saved['rewards']
    rng=(saved['python_rng'],saved['numpy_rng'],saved['torch_rng']) if resume else outer
    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
    return model,env,meta


def report_case(task,rows):
    a=np.asarray(rows);valid=a[:,0]>=(task.onset_s+1. if task.family=='step' else .4)
    failed=bool(a[:,12].any());error=a[:,1:3]-a[:,3:5]
    fraction=float(((abs(error[:,0])<=.002)&(abs(error[:,1])<=.010))[valid].mean()) if valid.any() else 0.
    style=float(a[valid,8].mean()) if valid.any() else 0.
    M=float((a[valid,10]+.15*(1-a[valid,8])).mean()) if valid.any() else 100.
    return dict(task=asdict(task),failed=failed,passed=bool(not failed and fraction>=.9 and style>=.8),
        fraction=fraction,style=style,M=M+100*failed,
        q_rmse_mm=float(np.sqrt(np.mean(error[valid,0]**2))*1000) if valid.any() else None,
        v_rmse_mm_s=float(np.sqrt(np.mean(error[valid,1]**2))*1000) if valid.any() else None,
        skill_counts=np.bincount(a[:,5].astype(int),minlength=5).tolist(),
        switches=int((a[1:,5]!=a[:-1,5]).sum()))


@torch.no_grad()
def evaluate(model,stack,split='validation',*,sampled=False,seeds=(0,),samples=True,heuristic=False):
    outer=random.getstate(),np.random.get_state(),torch.get_rng_state()
    env=GoalEnv(stack,split);cases=[]
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            for task in compact_tasks(split):
                obs,_=env.reset(seed=seed,options=dict(task=asdict(task)));rows=[]
                while not env.done:
                    if heuristic:
                        q,v=task.reference(env.steps*DT+.1)
                        desired=np.clip(v+3*(q-env.physical.position),-.012,.012)
                        action=int(np.argmin(abs(native.SPEEDS-desired)))
                    else:action=model.predict(obs,deterministic=not sampled)[0]
                    obs,_,_,_,info=env.step(action);rows.extend(info['rows'])
                case=report_case(task,rows);case.update(seed=seed,split=split)
                if samples:case['samples']=rows
                cases.append(case)
    finally:
        env.close();random.setstate(outer[0]);np.random.set_state(outer[1]);torch.set_rng_state(outer[2])
    return panel(cases,model.num_timesteps if model else 0)


def panel(cases,steps):
    return dict(steps=steps,cases=cases,total=len(cases),successes=sum(c['passed'] for c in cases),
        failures=sum(c['failed'] for c in cases),mean_profile_mse=float(np.mean([c['M'] for c in cases])))


def rank(p):return [p['failures'],-p['successes'],p['mean_profile_mse']]


def monitor_panel(model,stack):
    a=evaluate(model,stack,'train');b=evaluate(model,stack,'validation')
    return panel(a['cases']+b['cases'],model.num_timesteps)


def monitor_form(p):
    # Reuse the pinned MHP01 progress/stage state machine with task families.
    cases=[dict(c,name=c['task']['family'],split=c['split'],skill=c['task']['name'],context=0) for c in p['cases']]
    return dict(p,cases=cases)


def configure(model,monitor):
    lr,epsilon=SCHEDULE[monitor.phase];model.learning_rate=min(float(model.learning_rate),lr)
    model._setup_lr_schedule();model.exploration_epsilon=epsilon;model.policy.epsilon=epsilon
    for group in model.policy.optimizer.param_groups:group['lr']=model.learning_rate
