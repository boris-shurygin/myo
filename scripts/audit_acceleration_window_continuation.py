"""AWD02: replace unsupported timeout V by measured physical continuation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window as e
from myo.vertical_motion_ppo import parameter_hash
from scripts import audit_acceleration_window_bootstrap as base

DATA = Path('runs/acceleration_window_debug/AWD01-retry1')


def measured_boundaries(model,env,data,output):
    np.testing.assert_array_equal(env.observation(),data['observations'][0,0])
    samples=[];labels=np.zeros(1024)
    for i,action in enumerate(data['actions'][:,0]):
        obs,reward,terminated,truncated,_=env.step(action)
        np.testing.assert_array_equal(obs,data['next_obs'][i])
        assert reward==data['raw_rewards'][i]
        assert not terminated
        if truncated:
            cont=base.ContinuingEnv();cont.restore(env.snapshot());cont.done=False;model.bind(cont)
            seed=7001+len(samples);torch.manual_seed(seed);total=0.;rows=[];failed=False
            for step in range(512):
                command,_=model.predict(obs,deterministic=False)
                obs,r,failed,_,_=cont.step(command)
                total+=model.gamma**step*r
                rows.append([cont.physical.time,r,cont.physical.position,cont.physical.velocity])
                if failed:break
            labels[i]=total
            residual=0. if failed else model.gamma**len(rows)
            samples.append(dict(index=i,seed=seed,discounted_return=total,failed=failed,
                steps=len(rows),tail_lower=-1000*residual,tail_upper=2000*residual,samples=rows))
            env.reset()
            print('MC',len(samples),'of17','return',total,flush=True)
    assert len(samples)==17
    base.write(output/'boundary_samples.json',samples)
    np.save(output/'boundary_labels.npy',labels)
    return labels,samples


def fit_mc(model,data,labels,output):
    ah,dh=base.actor_hash(model),parameter_hash(model.discriminator)
    rows=[]
    for iteration in range(33):
        b,next_v=base.target_buffer(model,data,'terminal')
        for i in np.flatnonzero(data['timeouts']):
            b.rewards[i,0]+=model.gamma*labels[i]
        b.compute_returns_and_advantage(torch.tensor(next_v[-1:]),data['dones'][-1:])
        predicted=base.values(model,data['observations'][:,0])
        row=dict(round=iteration,raw_value_mean=float(predicted.mean()),raw_value_max=float(predicted.max()),
            terminal_value_mean=float(next_v[data['timeouts']].mean()),
            terminal_value_max=float(next_v[data['timeouts']].max()),
            target_mean=float(b.returns.mean()),target_max=float(b.returns.max()),
            above_global_upper_bound=int(np.sum(predicted>2000)),value_scale=float(model.policy.value_net.scale))
        rows.append(row)
        with (output/'critic.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('CRITIC monte_carlo',iteration,row['terminal_value_mean'],flush=True)
        if iteration==32:break
        model.policy.value_net.update(b.returns,model.policy)
        scale=float(model.policy.value_net.scale)
        np.random.seed(12000+iteration)
        for _ in range(10):
            for batch in b.get(128):
                v=model.policy.predict_values(batch.observations).flatten()
                loss=model.vf_coef*(v-batch.returns).square().mean()/scale**2
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite MC critic loss')
                model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(),.5)
                model.policy.optimizer.step()
        assert ah==base.actor_hash(model) and dh==parameter_hash(model.discriminator)
    torch.save(dict(schema='myo.critic_bootstrap_audit.v1',policy=model.policy.state_dict(),
        optimizer=model.policy.optimizer.state_dict(),boundary='measured_512step_continuation',
        parent_sha256=e.sha256(base.PARENT/'best.zip')),output/'critic_only.pt')
    return rows


def held_state(path):
    model,_,_=e.load(base.PARENT/'best.zip')
    if path:
        model.policy.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['policy'])
    env=base.ContinuingEnv();model.bind(env);obs,_=env.reset()
    for _ in range(60):
        action,_=model.predict(obs,deterministic=True)
        obs,_,failed,_,_=env.step(action);assert not failed
    result=float(base.values(model,obs[None])[0])
    model.get_env().close()
    return result


def run(output):
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);started=time.monotonic()
    model,env,meta=e.load(base.PARENT/'best.zip',resume=True)
    sources=output/'sources';sources.mkdir()
    manifest=dict(study='ACC-WIN-DEBUG-01',version='1.1',base='PPO-MUSCLE-1.0',parent=meta,
        source_hashes={},data_sha256=e.sha256(DATA/'best/rollout.npz'),
        plan=dict(replay_commands=1024,continuations=17,horizon=512,seeds=list(range(7001,7018)),
            critic_rounds=32,minibatch_updates=2560,batch=128,epochs=10,lr=3e-5),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for path in [Path(__file__),Path(base.__file__),base.PROTOCOL,Path('docs/training-protocol.md')]:
        shutil.copy2(path,sources/path.name);manifest['source_hashes'][path.name]=e.sha256(path)
    base.write(output/'protocol.json',manifest)
    data=dict(np.load(DATA/'best/rollout.npz'))
    ah=base.actor_hash(model)
    labels,samples=measured_boundaries(model,env,data,output)
    assert ah==base.actor_hash(model)
    rows=fit_mc(model,data,labels,output)
    held=dict(parent=held_state(None),
        bootstrap=held_state(DATA/'critic_bootstrap/critic_only.pt'),
        terminal=held_state(DATA/'critic_terminal/critic_only.pt'),
        monte_carlo=held_state(output/'critic_only.pt'))
    baseline=json.loads((DATA/'best/physical_continuation.json').read_text())
    result=dict(status='complete',elapsed_s=time.monotonic()-started,replay_exact=True,
        actor_unchanged=True,d_unchanged=True,new_actor_updates=0,new_d_updates=0,
        continuation_commands=sum(s['steps'] for s in samples),critic_updates=2560,
        label_mean=float(labels[data['timeouts']].mean()),history=rows,held_terminal_values=held,
        held_mc_sample_mean=baseline['sample_return_mean'])
    base.write(output/'summary.json',result)
    print('COMPLETE',json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
