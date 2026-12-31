"""ARV01: fit V on independent observed continuations and compare GAE updates."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_discriminator_geometry import DATA,PARENT,write
from scripts.audit_acceleration_window_amp import FORK_INDICES,discounted,make_buffer,network_hashes,describe
from scripts.audit_acceleration_window_amp_advantage import improvement
from scripts.audit_acceleration_window_bootstrap import actor_hash,gae64,values
from scripts.study_acceleration_reward_updates import ROOT,load_reward,panel

PROTOCOL=Path('docs/acceleration-reward-value-protocol.md')


def selection():
    update=json.loads((ROOT/'ARU02/summary.json').read_text());assert update['status']=='complete'
    arm=update['chosen']
    if arm=='vdb':reward=update['vdb']
    else:reward=json.loads((ROOT/'ARU01/summary.json').read_text())['candidates'][arm]
    return arm,reward


def collect_value_data(model,env,discriminator,code):
    saved=env.snapshot();observations=[];targets=[];cases=[]
    env.reward_evaluator=lambda h:0.
    for seed in range(10001,10005):
        torch.manual_seed(seed);env.restore(saved);obs=env.observation()
        states=[];histories=[];done=[]
        for _ in range(3072):
            states.append(obs.copy())
            action,_=model.predict(obs,deterministic=False)
            obs,_,terminated,truncated,info=env.step(action);assert not truncated
            histories.append(info['amp_history'].copy());done.append(terminated)
            if terminated:break
        with torch.no_grad():s,_=discriminator(torch.tensor(np.asarray(histories)),code)
        rewards=e.amp_reward(s).numpy().astype(np.float64)-10*np.asarray(done)
        mc=discounted(rewards,np.asarray(done),model.gamma)
        length=min(1024,len(states))
        observations.extend(states[:length]);targets.extend(mc[:length])
        cases.append(dict(seed=seed,commands=len(states),train_labels=length,failure=bool(done[-1]),
            reward_mean=float(rewards.mean()),target_mean=float(mc[:length].mean())))
    return np.asarray(observations),np.asarray(targets),cases


def fresh_snapshots(model):
    env=e.WindowEnv();env.reward_evaluator=lambda h:0.;obs,_=env.reset()
    torch.manual_seed(9801);snapshots={};failures=0
    for index in range(1024):
        if index in FORK_INDICES:snapshots[index]=env.snapshot()
        action,_=model.predict(obs,deterministic=False)
        obs,_,terminated,truncated,_=env.step(action);assert not truncated
        if terminated:failures+=1;obs,_=env.reset()
    return snapshots,failures


def run(output):
    output.mkdir(parents=True,exist_ok=False);(output/'sources').mkdir()
    started=time.monotonic();torch.set_num_threads(1)
    reward_name,reward=selection();d,code,_=load_reward(reward['path'])
    paths=[ROOT/'ARU02/summary.json',ROOT/'ARU01/summary.json',Path(reward['path'])]
    for label in ('best','last'):
        paths.extend((PARENT/(label+'.zip'),Path(str(PARENT/(label+'.zip'))+'.metadata.json'),
            ROOT/f'ARU01/{label}_histories.npz',DATA/label/'rollout.npz',DATA/label/'physical_snapshots.pt'))
    manifest=dict(study='ACC-REWARD-VALUE-01',version='1.0',run='ARV01',reward_name=reward_name,reward=reward,
        inputs={str(p):e.sha256(p) for p in paths},sources={},
        plan=dict(critic_seeds=list(range(10001,10005)),training_examples_per_parent=4096,
            continuation_commands=3072,critic_updates=8192,critic_slices=[0,512,2048,8192],
            critic_sampling_seed=18000,actor_minibatch_seed=16000,maximum_actor_updates=480,
            test_episode_seed=9801,test_seeds=list(range(9901,9905)),d_updates=0),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for path in (Path(__file__),Path('scripts/study_acceleration_reward_updates.py'),
                 Path('scripts/audit_acceleration_window_bootstrap.py'),
                 Path('scripts/audit_acceleration_window_amp.py'),PROTOCOL):
        manifest['sources'][str(path)]=e.sha256(path);shutil.copy2(path,output/'sources'/path.name)
    write(output/'protocol.json',manifest)
    result=dict(status='running',reward_name=reward_name,reward=reward,parents={},critic_updates=0,accepted_updates=0)
    for label in ('best','last'):
        data=dict(np.load(DATA/label/'rollout.npz'))
        histories=np.load(ROOT/f'ARU01/{label}_histories.npz')['history']
        with torch.no_grad():s,_=d(torch.tensor(histories),code)
        rewards=e.amp_reward(s).numpy().astype(np.float64)
        actor_mc=discounted(rewards,np.zeros(len(rewards)),.99)[:1024]
        model,env,_=e.load(PARENT/(label+'.zip'),resume=True)
        actor_before=actor_hash(model);frozen=network_hashes(model)[1:]
        x,y,cases=collect_value_data(model,env,d,code)
        np.savez_compressed(output/f'{label}_critic_data.npz',observations=x,mc=y,actor_mc=actor_mc)
        head=model.policy.value_net;rows=[]
        def diagnostics(update):
            train_v=values(model,x);heldout=values(model,data['observations'][:,0])
            return dict(updates=update,train_rmse=float(np.sqrt(np.mean((train_v-y)**2))),
                actor_heldout_rmse=float(np.sqrt(np.mean((heldout-actor_mc)**2))),
                train_value_mean=float(train_v.mean()),train_target_mean=float(y.mean()),
                actor_value_mean=float(heldout.mean()),actor_target_mean=float(actor_mc.mean()),
                value_scale=float(head.scale))
        rows.append(diagnostics(0))
        head.update(y[:,None],model.policy)
        scale=float(head.scale);rng=np.random.RandomState(18000)
        for update in range(1,8193):
            index=rng.randint(len(x),size=128)
            value=model.policy.predict_values(torch.tensor(x[index])).flatten()
            loss=.5*(value-torch.tensor(y[index])).square().mean()/scale**2
            if not torch.isfinite(loss):raise FloatingPointError(f'critic {label} at{update}')
            model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(),.5);model.policy.optimizer.step()
            if update in (512,2048,8192):
                rows.append(diagnostics(update));print('VALUE',label,rows[-1],flush=True)
        assert actor_before==actor_hash(model) and frozen==network_hashes(model)[1:]
        calibrated=dict(policy=copy.deepcopy(model.policy.state_dict()),optimizer=copy.deepcopy(model.policy.optimizer.state_dict()))
        torch.save(calibrated,output/f'{label}_critic.pt');model.get_env().close()
        result['critic_updates']+=8192
        result['parents'][label]=dict(critic=dict(cases=cases,history=rows,actor_unchanged=True),dev={},test={})
        dev_snapshots=torch.load(DATA/label/'physical_snapshots.pt',weights_only=False)
        initial,_,_=e.load(PARENT/(label+'.zip'));before=panel(initial,dev_snapshots,tuple(range(9301,9305)));initial.get_env().close()
        trained={}
        for arm in ('old_gae','calibrated_gae','mc_constant'):
            model,_,_=e.load(PARENT/(label+'.zip'),resume=True)
            if arm=='calibrated_gae':
                model.policy.load_state_dict(calibrated['policy']);model.policy.optimizer.load_state_dict(calibrated['optimizer'])
            v=values(model,data['observations'][:,0]);nv=values(model,data['next_obs'])
            advantage=(actor_mc-actor_mc.mean()) if arm=='mc_constant' else gae64(rewards[:1024],v,nv,data['dones'])
            model._setup_learn(1024,reset_num_timesteps=False);model.rollout_buffer=make_buffer(model,data)
            model.rollout_buffer.advantages=advantage.astype(np.float32)[:,None].copy()
            model.rollout_buffer.returns=actor_mc.astype(np.float32)[:,None].copy()
            model.collection_audit=dict(offline=True,arm=arm)
            np.random.seed(16000);model.train()
            after=panel(model,dev_snapshots,tuple(range(9301,9305)))
            record=dict(audit=copy.deepcopy(model.last_audit),after=after,comparison=improvement(before,after),
                advantage=describe(advantage),value=describe(v))
            result['parents'][label]['dev'][arm]=record
            result['accepted_updates']+=model.last_audit['accepted_steps']
            trained[arm]=copy.deepcopy(model.policy.state_dict())
            torch.save(dict(policy=trained[arm],optimizer=model.policy.optimizer.state_dict()),output/f'{label}_{arm}_policy.pt')
            print('VALUE_UPDATE',label,arm,record['comparison']['summary'],flush=True)
            model.get_env().close()
        model,_,_=e.load(PARENT/(label+'.zip'))
        test,burn_failures=fresh_snapshots(model);torch.save(test,output/f'{label}_test_snapshots.pt')
        before=panel(model,test,tuple(range(9901,9905)))
        result['parents'][label]['test_before']=before;result['parents'][label]['test_burnin_failures']=burn_failures
        for arm in trained:
            model.policy.load_state_dict(trained[arm]);after=panel(model,test,tuple(range(9901,9905)))
            result['parents'][label]['test'][arm]=dict(after=after,comparison=improvement(before,after))
            print('VALUE_TEST',label,arm,result['parents'][label]['test'][arm]['comparison']['summary'],flush=True)
        model.get_env().close();write(output/'summary.json',result)
    gate={}
    for mode in ('mean','sampled'):
        summaries=[result['parents'][p]['test']['calibrated_gae']['comparison']['summary'][mode] for p in ('best','last')]
        relative=float(np.mean([x['relative_cost_change']['mean'] for x in summaries]));improved=sum(x['improved_states'] for x in summaries)
        fail=sum(x['after_failures'] for x in summaries)
        gate[mode]=dict(relative_cost_change=relative,improved_states=improved,after_failures=fail,
                       passed=relative<=-.02 and improved>=8 and fail==0)
    calibration=all(result['parents'][p]['critic']['history'][-1]['actor_heldout_rmse']<result['parents'][p]['critic']['history'][0]['actor_heldout_rmse'] for p in ('best','last'))
    result['full_ppo_gate']=dict(calibration_improved=calibration,modes=gate,passed=calibration and all(x['passed'] for x in gate.values()))
    for field in ('inputs','sources'):
        assert all(e.sha256(Path(p))==h for p,h in manifest[field].items())
    result.update(status='complete',elapsed_s=time.monotonic()-started,d_updates=0)
    write(output/'summary.json',result);print('COMPLETE',result['elapsed_s'],result['full_ppo_gate'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
