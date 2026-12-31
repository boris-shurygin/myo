"""Registered fresh upper PPO over the frozen memory-free MHP01 middle."""
from __future__ import annotations

import argparse
import copy
from collections import deque
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import goal_skill_upper as u


def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple,deque)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if hasattr(a,'__dict__'):return type(a) is type(b) and same(vars(a),vars(b))
    return a==b


class Audit(BaseCallback):
    def __init__(self):
        super().__init__();self.rows=[];self.actions=[];self.terminal=[]
        self.lower_intervals=self.physics_steps=0;self.penalties=[]
    def _on_step(self):
        info=self.locals['infos'][0]
        self.rows.append(copy.deepcopy(info['rows']));self.actions.append(int(self.locals['actions'][0]))
        self.terminal.append(bool(self.locals['dones'][0]))
        self.penalties.append(info['terminal_penalty'])
        self.lower_intervals+=info['lower_intervals'];self.physics_steps+=info['physics_steps']
        return True
    def _on_rollout_end(self):
        with torch.no_grad():
            self.cut_value=float(self.model.policy.predict_values(torch.tensor(self.model._last_obs))[0,0])


def buffer(model):
    b=model.rollout_buffer
    return {k:copy.deepcopy(getattr(b,k)) for k in ('observations','actions','rewards','values',
        'returns','advantages','log_probs','episode_starts')}


def preflight(out):
    out.mkdir(parents=True,exist_ok=False);stack=u.load_stack();frozen=u.identities(stack)
    env=u.GoalEnv(stack);obs,_=env.reset(seed=0,options=dict(task=asdict(u.compact_tasks('train')[0])))
    # Frozen native actor and precomputed-code path must agree, using actual SI q.
    maximum=0.
    for skill in range(5):
        native_obs=np.r_[env.world.state()[0].numpy(),u.native.canonical_references()[skill],0.].astype(np.float32)
        action=stack['middle'].predict(native_obs,deterministic=True)[0]
        expected=u.native.physical_target(env.physical.position,action)
        got=env.target(skill);maximum=max(maximum,float(abs(expected-got).max()))
        np.testing.assert_allclose(got,expected,atol=2e-12,rtol=0)
    history=(env.world.history[0]/[.05,.1]).astype(np.float32).reshape(1,32)
    direct=stack['middle'].similarity(torch.tensor(np.repeat(history,5,axis=0)),torch.tensor(u.similarity.canonical()))
    np.testing.assert_allclose(env.scores(),direct.detach().numpy(),atol=2e-7,rtol=0)
    saved=env.snapshot();observed=env.observation().copy()
    for _ in range(4):np.testing.assert_array_equal(env.observation(),observed)
    assert same(saved,env.snapshot())
    # Five-code switching retains queues, histories and the 5:1 clock ratio.
    count=0
    for skill in (1,0,2,0,3,0,4,0):
        step=env.steps;obs,reward,done,truncated,info=env.step(skill)
        assert not truncated and not done and env.steps-step==5
        a=np.array(info['rows']);assert len(a)==5
        np.testing.assert_allclose(reward,a[:,11].mean(),atol=1e-12)
        np.testing.assert_allclose(np.diff(a[:,0]),.02,atol=1e-14)
        assert (a[:,5]==skill).all();assert (a[:,8]>=a[:,9]).all()
        count+=len(a)
    model=u.make_model(env)
    with torch.no_grad():
        x=torch.tensor(np.repeat(obs[None],2,axis=0));x[1,-1]=.123
        torch.testing.assert_close(model.policy.get_distribution(x).distribution.probs[0],
                                   model.policy.get_distribution(x).distribution.probs[1],rtol=0,atol=0)
        for epsilon in (0.,.01,.05,.2):
            model.policy.epsilon=epsilon;distribution=model.policy.get_distribution(x)
            action=distribution.get_actions(False)
            _,lp,entropy=model.policy.evaluate_actions(x,action)
            torch.testing.assert_close(lp,distribution.log_prob(action),rtol=0,atol=0)
            assert torch.isfinite(entropy).all()
            assert action.shape==torch.Size([2])
        model.policy.epsilon=.2
    assert not model.policy.optimizer.state and float(model.policy.value_net.count)==0
    initial=native_hash(model);a=Audit();model.learn(1024,callback=a)
    assert model.last_audit['accepted_steps']>0 and native_hash(model)!=initial
    assert float(model.policy.value_net.count)==1024
    # Buffer has upper transitions; reward/terminal targets use genuine episode ends.
    b=buffer(model)
    for i,rows in enumerate(a.rows):
        aa=np.asarray(rows);failed=bool(aa[:,12].any())
        penalty=u.failure_penalty(round(aa[-1,0]/.02),len(aa)) if failed else 0.
        np.testing.assert_allclose(a.penalties[i],penalty,atol=1e-12)
        np.testing.assert_allclose(b['rewards'][i,0],aa[:,11].sum()/5-penalty,atol=2e-7)
        if a.terminal[i]:np.testing.assert_allclose(b['returns'][i,0],b['rewards'][i,0],atol=2e-6)
    cut_done=a.terminal[-1]
    np.testing.assert_allclose(b['returns'][-1,0],b['rewards'][-1,0]+model.gamma*(0. if cut_done else a.cut_value),atol=2e-6)
    with torch.no_grad():cut_value=float(model.policy.predict_values(torch.tensor(model._last_obs))[0,0])
    # Compare exact continuation after a real trained checkpoint.
    model.study=dict(status='preflight');u.save(model,env,out/'checkpoint.zip')
    saved_env=env.snapshot();saved_rng=torch.get_rng_state().clone()
    resumed,resumed_env,_=u.load(out/'checkpoint.zip',stack,resume=True)
    assert same(saved_env,resumed_env.snapshot()) and torch.equal(saved_rng,torch.get_rng_state())
    a1=Audit();model.learn(1024,reset_num_timesteps=False,callback=a1)
    expected=buffer(model);weights=copy.deepcopy(model.policy.state_dict());optim=copy.deepcopy(model.policy.optimizer.state_dict())
    state=env.snapshot();rng=random.getstate(),np.random.get_state(),torch.get_rng_state().clone()
    resumed.get_env().close()
    resumed,resumed_env,_=u.load(out/'checkpoint.zip',stack,resume=True)
    a2=Audit();resumed.learn(1024,reset_num_timesteps=False,callback=a2)
    assert same(expected,buffer(resumed)) and same(a1.rows,a2.rows)
    assert same(weights,resumed.policy.state_dict()) and same(optim,resumed.policy.optimizer.state_dict())
    assert same(state,resumed_env.snapshot())
    assert same(rng,(random.getstate(),np.random.get_state(),torch.get_rng_state()))
    assert u.identities(stack)==frozen
    # Read-only practical reachability; this is not PPO training or a gate requiring perfection.
    heuristic={s:u.evaluate(None,stack,s,heuristic=True) for s in ('train','validation')}
    u.similarity.write(out/'heuristic.json',heuristic)
    result=dict(status='passed',native_middle_target_max_error=maximum,switched_middle_intervals=count,
        temporary_PPO_decisions=3072,exact_resume=True,frozen_unchanged=True,
        categorical_likelihood=True,actor_ignores_clock=True,
        heuristic={s:{k:v for k,v in p.items() if k!='cases'} for s,p in heuristic.items()},
        sampled_cut_done=cut_done,post_update_cut_value=cut_value)
    u.similarity.write(out/'verification.json',result)
    model.get_env().close();resumed.get_env().close();print(json.dumps(result),flush=True)


def native_hash(model):return u.native.parameter_hash(model.policy)


def main(out,resume=False):
    stack=u.load_stack();frozen=u.identities(stack);started=time.monotonic()
    if resume:
        model,env,_=u.load(out/'last.zip',stack,resume=True)
        monitor=u.middle.Monitor(**model.study['monitor']);elapsed=model.study['elapsed_s']
        if model.study['status']=='complete':raise RuntimeError('Completed upper study cannot resume')
    else:
        out.mkdir(parents=True,exist_ok=False);env=u.GoalEnv(stack);env.reset(seed=0);model=u.make_model(env)
        initial=u.monitor_panel(model,stack);monitor=u.middle.Monitor.start(u.monitor_form(initial));elapsed=0.
        model.study=dict(status='running',stop_reason=None,monitor=monitor.state(),events=[],
            elapsed_s=0.,best_steps=0,best_rank=u.rank(initial),upper_decisions=0,
            middle_intervals=0,lower_intervals=0,physics_steps=0,episodes=0,code_counts=[0]*5)
        u.similarity.write(out/'protocol.json',u.contract(stack))
        u.similarity.write(out/'initial_evaluation.json',initial)
        u.save(model,env,out/'initial.zip');u.save(model,env,out/'best.zip')
        print('INITIAL',json.dumps({k:v for k,v in initial.items() if k!='cases'}),flush=True)
    stop=None
    while stop is None:
        before=model.num_timesteps;u.configure(model,monitor);a=Audit()
        model.learn(1024,reset_num_timesteps=False,callback=a)
        model.study['upper_decisions']+=model.num_timesteps-before
        model.study['middle_intervals']+=sum(len(rows) for rows in a.rows)
        model.study['lower_intervals']+=a.lower_intervals;model.study['physics_steps']+=a.physics_steps
        model.study['preparation_middle_intervals']=env.preparation_steps
        model.study['episodes']+=sum(a.terminal)
        for code in a.actions:model.study['code_counts'][code]+=1
        if not model.last_audit['accepted_steps']:
            model.learning_rate=max(1e-7,float(model.learning_rate)/2);model._setup_lr_schedule()
            model.study['events'].append(dict(kind='KL_backoff',steps=model.num_timesteps,lr=model.learning_rate))
        update=dict(steps=model.num_timesteps,phase=monitor.phase,lr=float(model.learning_rate),
            epsilon=model.exploration_epsilon,**model.last_audit)
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(update)+'\n')
        if model.num_timesteps%u.INTERVAL==0:
            p=u.monitor_panel(model,stack);old=monitor.phase
            stop=monitor.observe(model.num_timesteps,u.monitor_form(p))
            if monitor.phase!=old:
                model.study['events'].append(dict(kind='phase',steps=model.num_timesteps,phase=monitor.phase))
            key=u.rank(p);is_best=key<model.study['best_rank']
            if is_best:model.study.update(best_rank=key,best_steps=model.num_timesteps)
            model.study['monitor']=monitor.state()
            with (out/'evaluations.jsonl').open('a') as f:f.write(json.dumps(p)+'\n')
            if is_best:u.save(model,env,out/'best.zip')
            print('EVAL',json.dumps(dict(steps=model.num_timesteps,successes=p['successes'],
                M=p['mean_profile_mse'],failures=p['failures'],phase=monitor.phase,
                progress=monitor.last_progress,stale=monitor.stale)),flush=True)
        if model.num_timesteps>=u.CAP and stop is None:stop='motor_budget'
        if u.identities(stack)!=frozen:raise RuntimeError('Upper training changed the frozen hierarchy')
        model.study.update(status='complete' if stop else 'running',stop_reason=stop,
            monitor=monitor.state(),elapsed_s=elapsed+time.monotonic()-started)
        u.save(model,env,out/'last.zip');u.similarity.write(out/'progress.json',model.study)
    model.get_env().close();final={}
    for tag in ('best','last'):
        selected,selected_env,_=u.load(out/f'{tag}.zip',stack)
        final[tag]=dict(steps=selected.num_timesteps,epsilon=selected.exploration_epsilon)
        for split in ('train','validation','test'):final[tag][split]=u.evaluate(selected,stack,split)
        final[tag]['sampled_test']=u.evaluate(selected,stack,'test',sampled=True,seeds=range(801,817),samples=False)
        selected.get_env().close();u.similarity.write(out/'final_progress.json',final)
    u.similarity.write(out/'final.json',final)
    u.similarity.write(out/'final_summary.json',{tag:{k:({kk:vv for kk,vv in v.items() if kk!='cases'} if isinstance(v,dict) else v)
        for k,v in report.items()} for tag,report in final.items()})
    print('UPPER COMPLETE',json.dumps(model.study),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('preflight','main'),required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    output=args.output or (u.OUT.parent/'preflight' if args.mode=='preflight' else u.OUT)
    if args.mode=='preflight':preflight(output)
    else:main(output,args.resume)
