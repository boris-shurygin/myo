"""AWC01: frozen calibration and critic-only target controls, without motor training."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_continuous as e
from myo.vertical_calm_value import critic_parameter
from scripts.audit_acceleration_window_bootstrap import Recorder, actor_hash, comparison, gae64, values

PARENT=Path('runs/acceleration_window/ACC-WIN02')
PROTOCOL=Path('docs/acceleration-window-continuous-debug.md')


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False))


def actor_gradient(model,data,advantages):
    obs=torch.tensor(data['observations'][:128,0]);actions=torch.tensor(data['actions'][:128,0])
    a=torch.tensor(advantages[:128],dtype=torch.float32);a=(a-a.mean())/(a.std()+1e-8)
    logp=model.policy.evaluate_actions(obs,actions)[1]
    loss=-(a*(logp-torch.tensor(data['log_probs'][:128,0])).exp()).mean()
    params=[p for name,p in model.policy.named_parameters() if p.requires_grad and not critic_parameter(name)]
    gradients=torch.autograd.grad(loss,params,allow_unused=True)
    return torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten() for p,g in zip(params,gradients)]).double().numpy()


def collect(path,out):
    model,env,meta=e.load(path,resume=True)
    hashes=[e.parameter_hash(net) for net in (model.policy,model.discriminator,model.reward_discriminator,model.reward_encoder)]
    recorder=Recorder();_,callback=model._setup_learn(1024,callback=recorder,reset_num_timesteps=False)
    callback.on_training_start({},{});assert model.collect_rollouts(model.get_env(),callback,model.rollout_buffer,1024)
    callback.on_training_end();b=model.rollout_buffer
    raw=np.array([r['raw_reward'] for r in recorder.rows]);done=np.array([r['done'] for r in recorder.rows])
    assert not any(r['timeout'] for r in recorder.rows)
    assert not done.any(),'Physical failure requires separate analysis of terminal baselines'
    next_obs=np.stack([r['next_obs'] for r in recorder.rows]);v=np.array([r['value'] for r in recorder.rows])
    next_v=np.r_[v[1:],float(values(model,next_obs[-1:])[0])]
    replica=copy.deepcopy(b);replica.compute_returns_and_advantage(torch.tensor(next_v[-1:]),done[-1:])
    np.testing.assert_array_equal(replica.advantages,b.advantages)
    np.testing.assert_array_equal(raw.astype(np.float32),b.rewards[:,0])
    native=gae64(raw,v,next_v,done);residual=gae64(raw-raw.mean(),np.zeros(1024),np.zeros(1024),done)
    value_part=native-residual
    data=dict(observations=b.observations.copy(),actions=b.actions.copy(),episode_starts=b.episode_starts.copy(),
        log_probs=b.log_probs.copy(),raw_rewards=raw,dones=done,next_obs=next_obs,raw_values=v,next_values=next_v,
        native_advantages=b.advantages[:,0].copy(),native_returns=b.returns[:,0].copy(),reward_residual_gae=residual)
    # True future observations are labels only. No network is updated or given them as inputs.
    all_rewards=list(raw);all_dones=list(done);obs=env.observation()
    for _ in range(512):
        action,_=model.predict(obs,deterministic=False)
        obs,r,terminated,truncated,info=env.step(action)
        assert not truncated
        all_rewards.append(r);all_dones.append(terminated)
        if terminated:obs,_=env.reset()
    observed=np.empty(len(all_rewards));carry=0.
    for i in reversed(range(len(all_rewards))):
        carry=all_rewards[i]+model.gamma*(not all_dones[i])*carry;observed[i]=carry
    data['mc_targets']=observed[:1024]
    np.savez_compressed(out/'rollout.npz',**data)
    assert hashes==[e.parameter_hash(net) for net in (model.policy,model.discriminator,model.reward_discriminator,model.reward_encoder)]
    g1=actor_gradient(model,data,data['native_advantages']);g2=actor_gradient(model,data,residual)
    cosine=float(np.dot(g1,g2)/(np.linalg.norm(g1)*np.linalg.norm(g2)+1e-30))
    result=dict(parent_steps=meta['trained_steps'],commands=1536,motor_updates=0,d_updates=0,timeouts=0,failures=int(sum(all_dones)),
        sb3_gae_exact=True,gae32_vs64=comparison(native,b.advantages[:,0]),
        reward=dict(mean=float(raw.mean()),std=float(raw.std()),minimum=float(raw.min()),maximum=float(raw.max()),stationary_scale=float(raw.mean()/(1-model.gamma))),
        value=dict(mean=float(v.mean()),minimum=float(v.min()),maximum=float(v.max()),
            mc_mean=float(data['mc_targets'].mean()),mc_rmse=float(np.sqrt(np.mean((v-data['mc_targets'])**2))),
            mc_max_missing_tail_lower=-1000*model.gamma**513,mc_max_missing_tail_upper=2000*model.gamma**513),
        gae=dict(native_std=float(native.std()),reward_residual_std=float(residual.std()),value_component_std=float(value_part.std()),
            native_vs_reward_residual=comparison(native,residual)),
        first_minibatch_actor_gradient=dict(native_norm=float(np.linalg.norm(g1)),reward_residual_norm=float(np.linalg.norm(g2)),cosine=cosine))
    write(out/'dataflow.json',result);model.get_env().close()
    return result,data


def calibration(path,out):
    model,env,_=e.load(path,resume=True);saved=env.snapshot();obs0=env.observation();prediction=float(values(model,obs0[None])[0])
    rows=[]
    for seed in range(9101,9105):
        torch.manual_seed(seed);env.restore(saved);obs=obs0.copy();total=0.;failed=False;count=0
        for i in range(512):
            action,_=model.predict(obs,deterministic=False);obs,reward,terminated,truncated,_=env.step(action)
            assert not truncated;total+=model.gamma**i*reward;count+=1
            if terminated:failed=True;break
        rows.append(dict(seed=seed,discounted_return=total,commands=count,failed=failed,
            missing_tail_lower=0. if failed else -1000*model.gamma**count,
            missing_tail_upper=0. if failed else 2000*model.gamma**count))
    result=dict(raw_value=prediction,observed_mean=float(np.mean([r['discounted_return'] for r in rows])),cases=rows)
    write(out/'calibration.json',result);model.get_env().close();return result


def make_buffer(model,data,arm):
    b=copy.deepcopy(model.rollout_buffer);b.reset()
    for key in ('observations','actions','episode_starts','log_probs'):setattr(b,key,data[key].copy())
    if arm=='moving_gae':
        b.values=values(model,data['observations'][:,0]).astype(np.float32)[:,None]
        b.rewards=data['raw_rewards'].astype(np.float32)[:,None]
        b.compute_returns_and_advantage(torch.tensor(values(model,data['next_obs'][-1:])),data['dones'][-1:])
    else:
        targets=data['native_returns'] if arm=='fixed_gae' else data['mc_targets']
        b.returns=targets.astype(np.float32)[:,None]
    b.full=True;b.pos=b.buffer_size
    return b


def fit(path,data,out,arm):
    model,_,_=e.load(path,resume=True);ah=actor_hash(model)
    dh=[e.parameter_hash(net) for net in (model.discriminator,model.reward_discriminator,model.reward_encoder)]
    rows=[]
    for iteration in range(33):
        b=make_buffer(model,data,arm);v=values(model,data['observations'][:,0])
        row=dict(round=iteration,value_mean=float(v.mean()),value_max=float(v.max()),
            target_mean=float(b.returns.mean()),target_max=float(b.returns.max()),
            target_rmse=float(np.sqrt(np.mean((v-b.returns[:,0])**2))),
            mc_rmse=float(np.sqrt(np.mean((v-data['mc_targets'])**2))),scale=float(model.policy.value_net.scale))
        rows.append(row)
        with (out/'critic.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if iteration%8==0:print('CRITIC',arm,iteration,row,flush=True)
        if iteration==32:break
        model.policy.value_net.update(b.returns,model.policy);scale=float(model.policy.value_net.scale)
        np.random.seed(15000+iteration)
        for _ in range(10):
            for batch in b.get(128):
                v=model.policy.predict_values(batch.observations).flatten()
                loss=model.vf_coef*(v-batch.returns).square().mean()/scale**2
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite critic-only objective')
                model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.policy.parameters(),.5);model.policy.optimizer.step()
        assert ah==actor_hash(model)
        assert dh==[e.parameter_hash(net) for net in (model.discriminator,model.reward_discriminator,model.reward_encoder)]
    torch.save(dict(schema='myo.continuous_critic_debug.v1',arm=arm,policy=model.policy.state_dict(),optimizer=model.policy.optimizer.state_dict()),out/'critic_only.pt')
    model.get_env().close();return dict(arm=arm,minibatch_updates=2560,actor_d_unchanged=True,history=rows)


def run(output):
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);started=time.monotonic()
    source=output/'sources';source.mkdir()
    manifest=dict(study='ACC-WIN02-DEBUG-01',version='1.0',base='PPO-MUSCLE-1.0',
        parent_study='ACC-WINDOW-02 v1.0',parents={},source_sha256={},
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for label,filename in (('best','best.zip'),('last','last.zip')):
        manifest['parents'][label]=json.loads(Path(str(PARENT/filename)+'.metadata.json').read_text())
    for path in (Path(__file__),Path('scripts/audit_acceleration_window_bootstrap.py'),PROTOCOL,Path('docs/training-protocol.md')):
        shutil.copy2(path,source/path.name);manifest['source_sha256'][path.name]=e.sha256(path)
    write(output/'protocol.json',manifest);result=dict(status='running',dataflow={},critic={});write(output/'summary.json',result)
    datasets={}
    for label,filename in (('best','best.zip'),('last','last.zip')):
        directory=output/label;directory.mkdir();result['dataflow'][label],datasets[label]=collect(PARENT/filename,directory)
        print('DATAFLOW',label,result['dataflow'][label],flush=True);write(output/'summary.json',result)
    result['calibration']=calibration(PARENT/'last.zip',output)
    print('CALIBRATION',result['calibration'],flush=True);write(output/'summary.json',result)
    for arm in ('moving_gae','fixed_gae','fixed_mc'):
        directory=output/arm;directory.mkdir();result['critic'][arm]=fit(PARENT/'last.zip',datasets['last'],directory,arm)
        write(output/'summary.json',result)
    result.update(status='complete',elapsed_s=time.monotonic()-started);write(output/'summary.json',result)
    print('COMPLETE',result['elapsed_s'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
