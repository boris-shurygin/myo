"""AWD01: isolate timeout targets without changing source-pinned runtimes."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from myo import vertical_acceleration_window as e
from myo.vertical_calm_value import critic_parameter
from myo.vertical_motion_ppo import parameter_hash

PARENT = Path('runs/acceleration_window/ACC-WIN01')
PROTOCOL = Path('docs/acceleration-window-debug.md')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def gae64(rewards, values, next_values, dones, gamma=.99, lam=.95):
    """Independent scalar recurrence; dones include physical and reset boundaries."""
    rewards, values, next_values = [np.asarray(x, np.float64) for x in (rewards,values,next_values)]
    alive = 1.-np.asarray(dones, float)
    delta = rewards+gamma*next_values*alive-values
    result = np.empty_like(delta)
    carry = 0.
    for i in reversed(range(len(delta))):
        carry = delta[i]+gamma*lam*alive[i]*carry
        result[i] = carry
    return result


def actor_hash(model):
    h = hashlib.sha256()
    for name,value in model.policy.state_dict().items():
        if not critic_parameter(name):
            h.update(name.encode()); h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def values(model, obs):
    return model.policy.predict_values(torch.tensor(obs)).flatten().numpy()


class Recorder(BaseCallback):
    def __init__(self):
        super().__init__(); self.rows=[]

    def _on_step(self):
        info = self.locals['infos'][0]
        timeout = info.get('TimeLimit.truncated', False)
        next_obs = info['terminal_observation'] if self.locals['dones'][0] else self.locals['new_obs'][0]
        self.rows.append(dict(raw_reward=float(self.locals['rewards'][0]),
            value=float(self.locals['values'].flatten()[0]), done=bool(self.locals['dones'][0]),
            timeout=bool(timeout), next_obs=next_obs.copy(),
            terminal_value=float(values(self.model,next_obs[None])[0]) if timeout else 0.))
        return True


def comparison(a,b):
    aa,bb = a-a.mean(),b-b.mean()
    return dict(centered_sign_disagreement=float(np.mean(np.sign(aa)!=np.sign(bb))),
        centered_correlation=float(np.corrcoef(a,b)[0,1]),
        rms_difference=float(np.sqrt(np.mean((a-b)**2))),
        relative_rms_difference=float(np.sqrt(np.mean((a-b)**2))/(a.std()+1e-30)))


def collect(path, out):
    model,_,meta = e.load(path,resume=True)
    before = parameter_hash(model.policy), parameter_hash(model.discriminator)
    recorder = Recorder()
    _,callback = model._setup_learn(1024,callback=recorder,reset_num_timesteps=False)
    callback.on_training_start({}, {})
    assert model.collect_rollouts(model.get_env(),callback,model.rollout_buffer,1024)
    callback.on_training_end()
    b = model.rollout_buffer
    rows = recorder.rows
    raw = np.array([r['raw_reward'] for r in rows])
    v64 = np.array([r['value'] for r in rows])
    dones = np.array([r['done'] for r in rows])
    timeouts = np.array([r['timeout'] for r in rows])
    terminal_v = np.array([r['terminal_value'] for r in rows])
    next_obs = np.stack([r['next_obs'] for r in rows])
    last_v = float(values(model,next_obs[-1:])[0])
    replica = copy.deepcopy(b)
    replica.compute_returns_and_advantage(torch.tensor([last_v],dtype=torch.float64),dones[-1:])
    np.testing.assert_array_equal(replica.advantages,b.advantages)
    expected = (raw+model.gamma*terminal_v).astype(np.float32)
    np.testing.assert_array_equal(expected,b.rewards[:,0])
    finite = copy.deepcopy(b); finite.rewards=raw.astype(np.float32)[:,None]
    finite.compute_returns_and_advantage(torch.tensor([last_v],dtype=torch.float64),dones[-1:])
    next_v = np.r_[v64[1:],last_v]
    native64 = gae64(raw+model.gamma*terminal_v,v64,next_v,dones)
    reward_part = gae64(raw,np.zeros(1024),np.zeros(1024),dones)
    terminal_part = gae64(model.gamma*terminal_v,np.zeros(1024),np.zeros(1024),dones)
    value_part = gae64(np.zeros(1024),v64,next_v,dones)
    np.testing.assert_allclose(native64,reward_part+terminal_part+value_part,rtol=1e-12,atol=1e-3)
    data = dict(observations=b.observations.copy(),actions=b.actions.copy(),
        raw_rewards=raw,augmented_rewards=b.rewards.copy(),values=b.values.copy(),raw_values=v64,
        episode_starts=b.episode_starts.copy(),log_probs=b.log_probs.copy(),
        dones=dones,timeouts=timeouts,next_obs=next_obs,terminal_values=terminal_v,last_value=last_v,
        native_advantages=b.advantages.copy(),finite_advantages=finite.advantages.copy(),
        ideal64_advantages=native64,reward_part=reward_part,terminal_part=terminal_part,value_part=value_part)
    np.savez_compressed(out/'rollout.npz',**data)
    assert before==(parameter_hash(model.policy),parameter_hash(model.discriminator))
    probe=np.concatenate((data['observations'][:,0],next_obs[timeouts]))
    v_before=values(model,probe); ah=actor_hash(model)
    model.policy.value_net.update(b.returns,model.policy)
    v_after=values(model,probe)
    assert ah==actor_hash(model)
    result=dict(parent_steps=meta['trained_steps'],commands=1024,new_policy_updates=0,new_d_updates=0,
        timeouts=int(timeouts.sum()),physical_failures=int(np.sum(dones & ~timeouts)),
        sb3_gae_exact=True,bootstrap_once_exact=True,
        native_vs_terminal=comparison(b.advantages[:,0],finite.advantages[:,0]),
        native32_vs_64=comparison(native64,b.advantages[:,0]),
        advantage_std=dict(raw_rewards=float(reward_part.std()),timeout_bootstrap=float(terminal_part.std()),
            other_values=float(value_part.std()),native=float(native64.std())),
        raw_reward_range=[float(raw.min()),float(raw.max())],
        raw_value_range=[float(v64.min()),float(v64.max())],
        normalization_preservation=dict(max_abs_error=float(np.max(abs(v_after-v_before))),
            relative_max_error=float(np.max(abs(v_after-v_before))/(np.max(abs(v_before))+1e-30))))
    write(out/'dataflow.json',result)
    model.get_env().close()
    return result,data


class ContinuingEnv(e.WindowEnv):
    def step(self, action):
        obs,reward,terminated,truncated,info=super().step(action)
        if truncated:
            self.done=False
        return obs,reward,terminated,False,info


def continuation(path,out):
    model,_,_=e.load(path)
    env=ContinuingEnv();model.bind(env);obs,_=env.reset()
    for _ in range(60):
        action,_=model.predict(obs,deterministic=True)
        obs,_,terminated,_,_=env.step(action)
        assert not terminated
    saved=env.snapshot();terminal_obs=obs.copy();predicted=float(values(model,obs[None])[0])
    cases=[]
    for seed in range(6001,6005):
        torch.manual_seed(seed);env.restore(saved);obs=terminal_obs.copy()
        total=0.;rows=[];terminated=False
        for i in range(512):
            action,_=model.predict(obs,deterministic=False)
            obs,reward,terminated,_,info=env.step(action)
            total+=model.gamma**i*reward
            rows.append([env.physical.time,reward,env.physical.position,env.physical.velocity])
            if terminated:break
        residual=0. if terminated else model.gamma**len(rows)
        cases.append(dict(seed=seed,steps=len(rows),failed=terminated,discounted_reward=total,
            tail_lower=-1000*residual,tail_upper=2000*residual,samples=rows))
    result=dict(raw_terminal_value=predicted,horizon=512,seeds=list(range(6001,6005)),
        sample_return_mean=float(np.mean([c['discounted_reward'] for c in cases])),cases=cases)
    write(out/'physical_continuation.json',result)
    model.get_env().close()
    return {k:v for k,v in result.items() if k!='cases'}


def target_buffer(model,data,boundary):
    b=copy.deepcopy(model.rollout_buffer);b.reset()
    for name in ('observations','actions','episode_starts','log_probs'):
        setattr(b,name,data[name].copy())
    b.values=values(model,data['observations'][:,0]).astype(np.float32)[:,None]
    next_v=values(model,data['next_obs'])
    b.rewards=data['raw_rewards'].astype(np.float32)[:,None]
    if boundary=='bootstrap':
        for i in np.flatnonzero(data['timeouts']):
            b.rewards[i,0]+=model.gamma*next_v[i]
    b.compute_returns_and_advantage(torch.tensor(next_v[-1:]),data['dones'][-1:])
    b.full=True;b.pos=b.buffer_size
    return b,next_v


def fit_critic(path,data,out,boundary):
    model,_,_=e.load(path,resume=True)
    ah,dh=actor_hash(model),parameter_hash(model.discriminator)
    rows=[]
    for iteration in range(33):
        b,next_v=target_buffer(model,data,boundary)
        obs=torch.tensor(data['observations'][:,0]);targets=torch.tensor(b.returns[:,0])
        with torch.no_grad():predicted=model.policy.predict_values(obs).flatten()
        row=dict(round=iteration,raw_value_mean=float(predicted.mean()),raw_value_max=float(predicted.max()),
            terminal_value_mean=float(next_v[data['timeouts']].mean()),
            terminal_value_max=float(next_v[data['timeouts']].max()),
            target_mean=float(targets.mean()),target_max=float(targets.max()),
            above_global_upper_bound=int(np.sum(predicted.numpy()>2000)),
            value_scale=float(model.policy.value_net.scale))
        rows.append(row)
        with (out/'critic.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('CRITIC',boundary,iteration,'Vterminal',row['terminal_value_mean'],flush=True)
        if iteration==32:break
        model.policy.value_net.update(b.returns,model.policy)
        scale=float(model.policy.value_net.scale)
        np.random.seed(12000+iteration)
        losses=[]
        for _ in range(10):
            for batch in b.get(128):
                v=model.policy.predict_values(batch.observations).flatten()
                loss=model.vf_coef*(v-batch.returns).square().mean()/scale**2
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite critic-only loss')
                model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(),.5)
                model.policy.optimizer.step();losses.append(float(loss.detach()))
        assert ah==actor_hash(model) and dh==parameter_hash(model.discriminator)
    torch.save(dict(schema='myo.critic_bootstrap_audit.v1',policy=model.policy.state_dict(),
        optimizer=model.policy.optimizer.state_dict(),boundary=boundary,parent_sha256=e.sha256(path)),out/'critic_only.pt')
    model.get_env().close()
    return dict(boundary=boundary,rounds=32,minibatch_updates=2560,actor_unchanged=True,d_unchanged=True,history=rows)


def run(output):
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);started=time.monotonic()
    snapshots=output/'sources';snapshots.mkdir()
    manifest=dict(study='ACC-WIN-DEBUG-01',version='1.0',base='PPO-MUSCLE-1.0',
        parent_study='ACC-WINDOW-01 v1.0',parents={},source_sha256={},
        plan=dict(collection_steps_per_parent=1024,continuation_steps=512,continuation_seeds=list(range(6001,6005)),
            critic_rounds=32,epochs=10,batch=128,learning_rate=3e-5,gamma=.99,gae_lambda=.95),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for name,filename in [('best','best.zip'),('last','last.zip')]:
        meta=json.loads(Path(str(PARENT/filename)+'.metadata.json').read_text())
        manifest['parents'][name]=meta
    for path in [Path(__file__),PROTOCOL,Path('docs/training-protocol.md')]:
        shutil.copy2(path,snapshots/path.name);manifest['source_sha256'][path.name]=e.sha256(path)
    write(output/'protocol.json',manifest)
    result=dict(status='running',dataflow={},continuation={},critic={})
    write(output/'summary.json',result)
    datasets={}
    for label,filename in [('best','best.zip'),('last','last.zip')]:
        directory=output/label;directory.mkdir()
        result['dataflow'][label],datasets[label]=collect(PARENT/filename,directory)
        print('DATAFLOW',label,json.dumps(result['dataflow'][label]),flush=True)
        result['continuation'][label]=continuation(PARENT/filename,directory)
        print('CONTINUATION',label,json.dumps(result['continuation'][label]),flush=True)
        write(output/'summary.json',result)
    for boundary in ('bootstrap','terminal'):
        directory=output/('critic_'+boundary);directory.mkdir()
        result['critic'][boundary]=fit_critic(PARENT/'best.zip',datasets['best'],directory,boundary)
        write(output/'summary.json',result)
    result.update(status='complete',elapsed_s=time.monotonic()-started)
    write(output/'summary.json',result)
    print('COMPLETE',result['elapsed_s'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
