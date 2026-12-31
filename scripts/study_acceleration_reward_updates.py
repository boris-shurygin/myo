"""ARU01: reward-only local PPO comparison, then open a fresh test episode."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from myo import vertical_acceleration_window as original
from myo import vertical_acceleration_window_amp as e
from scripts.audit_acceleration_discriminator_geometry import DATA,PARENT,write
from scripts.audit_acceleration_discriminator_vdb import ProbeDiscriminator
from scripts.audit_acceleration_window_amp import (
    FORK_INDICES,PhysicalRecorder,cost,describe,discounted,make_buffer,network_hashes,
)
from scripts.audit_acceleration_window_amp_advantage import improvement

PROTOCOL=Path('docs/acceleration-reward-update-protocol.md')
ROOT=Path('runs/acceleration_reward_studies')


def load_reward(path):
    state=torch.load(path,weights_only=False)
    has_vdb=any(k.startswith('log_variance.') for k in state['model'])
    discriminator=ProbeDiscriminator(original.WindowDiscriminator(),bottleneck=has_vdb)
    discriminator.load_state_dict(state['model']);discriminator.requires_grad_(False)
    return discriminator,state['code'].float(),state


def candidate_list():
    fit=json.loads((ROOT/'ARF01/summary.json').read_text())
    reg=json.loads((ROOT/'ARR01/summary.json').read_text());assert reg['status']=='complete'
    candidates={}
    for arm in ('finite','continuous'):
        value=fit['selected'][arm]
        if value is not None:candidates[arm+'_early']=dict(value,kind='native',source='FIT-01')
    options=[dict(v,kind=k) for k,v in reg['selected'].items() if v is not None]
    if options:
        best=max(p['dev_score'] for p in options)
        near=[p for p in options if p['dev_score']>=best-.00625-1e-12]
        complexity={'native':0,'instance_noise':1,'vdb':2}
        chosen=max(near,key=lambda p:(p['macro_gain_rank'],-p['updates'],-complexity[p['kind']]))
        candidates['regularized_best']=dict(chosen,source='REG-01')
    seen={};unique={};duplicates={}
    for name,value in candidates.items():
        assert e.sha256(value['path'])==value['sha256']
        d,_,_=load_reward(value['path']);identity=e.parameter_hash(d)
        if identity in seen:duplicates[name]=seen[identity]
        else:seen[identity]=name;unique[name]=dict(value,reward_weights_sha256=identity)
    return unique,duplicates


def collect(label,output):
    model,env,_=e.load(PARENT/(label+'.zip'),resume=True)
    before=network_hashes(model)
    recorder=PhysicalRecorder(env)
    _,callback=model._setup_learn(1024,callback=recorder,reset_num_timesteps=False)
    callback.on_training_start({},{});assert model.collect_rollouts(model.get_env(),callback,model.rollout_buffer,1024)
    callback.on_training_end()
    archive=dict(np.load(DATA/label/'rollout.npz'))
    np.testing.assert_array_equal(model.rollout_buffer.actions,archive['actions'])
    np.testing.assert_array_equal(np.asarray(recorder.histories),archive['histories'])
    history=list(recorder.histories);reward=[r['raw_reward'] for r in recorder.rows]
    obs=env.observation()
    for _ in range(2048):
        action,_=model.predict(obs,deterministic=False)
        obs,r,terminated,truncated,info=env.step(action)
        assert not terminated and not truncated
        history.append(info['amp_history'].copy());reward.append(r)
    reward=np.asarray(reward)
    mc=discounted(reward,np.zeros(len(reward)),.99)[:1024]
    np.testing.assert_allclose(mc,archive['mc_targets'],rtol=0,atol=1e-12)
    assert before==network_hashes(model)
    model.get_env().close()
    np.savez_compressed(output/(label+'_histories.npz'),history=history,historical_rewards=reward)
    return archive,np.asarray(history),reward,recorder.snapshots


def panel(model,snapshots,sampled_seeds):
    env=e.WindowEnv();env.reward_evaluator=lambda h:0.
    cases=[]
    for mean,seeds in ((True,(0,)),(False,sampled_seeds)):
        for index in FORK_INDICES:
            for seed in seeds:
                torch.manual_seed(seed);env.restore(snapshots[index]);obs=env.observation()
                a=[];errors=[];failed=False
                for _ in range(60):
                    command,_=model.predict(obs,deterministic=mean)
                    obs,_,terminated,truncated,info=env.step(command)
                    assert not truncated
                    a.append(info['acceleration_m_s2']);errors.append(cost(info['amp_history'][None])[0])
                    if terminated:failed=True;break
                metric=e.window_metrics(a)
                cases.append(dict(index=index,seed=seed,mode='mean' if mean else 'sampled',failed=failed,
                    m=metric['m'],coverage=metric['coverage'],nearest_cost=float(np.mean(errors)),
                    acceleration_rms=float(np.sqrt(np.mean(np.asarray(a)**2)))))
    summaries={}
    for mode in ('mean','sampled'):
        selected=[c for c in cases if c['mode']==mode]
        summaries[mode]=dict(failures=sum(c['failed'] for c in selected),
            m=describe([c['m'] for c in selected]),nearest_cost=describe([c['nearest_cost'] for c in selected]))
    return dict(cases=cases,summary=summaries)


def fresh_snapshots(model):
    env=e.WindowEnv();env.reward_evaluator=lambda h:0.;obs,_=env.reset()
    torch.manual_seed(9401);snapshots={};failures=0
    for index in range(1024):
        if index in FORK_INDICES:snapshots[index]=env.snapshot()
        action,_=model.predict(obs,deterministic=False)
        obs,_,terminated,truncated,_=env.step(action);assert not truncated
        if terminated:failures+=1;obs,_=env.reset()
    return snapshots,failures


def macro_comparison(parents,arm,phase='dev'):
    summaries=[parents[p][phase][arm]['comparison']['summary'][mode]
               for p in parents for mode in ('mean','sampled')]
    return dict(score=float(np.mean([x['relative_cost_change']['mean'] for x in summaries])),
        after_failures=sum(x['after_failures'] for x in summaries),
        improved_states=sum(x['improved_states'] for x in summaries))


def run(output):
    output.mkdir(parents=True,exist_ok=False);(output/'sources').mkdir()
    started=time.monotonic();torch.set_num_threads(1)
    candidates,duplicates=candidate_list()
    manifest=dict(study='ACC-REWARD-UPDATE-02',version='1.0',run='ARU01',base='PPO-MUSCLE-1.0',
        sources={},inputs={},candidates=candidates,duplicates=duplicates,
        plan=dict(estimator='observed MC with constant baseline; old native critic targets fixed',
            contexts=FORK_INDICES,dev_seeds=list(range(9301,9305)),test_seeds=list(range(9501,9505)),
            new_test_episode_seed=9401,minibatch_shuffle_seed=16000,seconds=1.2,d_updates=0),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for path in (Path(__file__),Path('scripts/study_acceleration_reward_fit.py'),
                 Path('scripts/audit_acceleration_window_amp.py'),
                 Path('scripts/audit_acceleration_window_amp_advantage.py'),PROTOCOL):
        manifest['sources'][str(path)]=e.sha256(path);shutil.copy2(path,output/'sources'/path.name)
    for path in [Path(x['path']) for x in candidates.values()]+[ROOT/'ARF01/summary.json',ROOT/'ARR01/summary.json']:
        manifest['inputs'][str(path)]=e.sha256(path)
    for label in ('best','last'):
        for path in (PARENT/(label+'.zip'),Path(str(PARENT/(label+'.zip'))+'.metadata.json'),DATA/label/'rollout.npz'):
            manifest['inputs'][str(path)]=e.sha256(path)
    write(output/'protocol.json',manifest)
    result=dict(status='running',candidates=candidates,duplicates=duplicates,parents={},accepted_updates=0)
    trained={}
    for label in ('best','last'):
        data,histories,historical,snapshots=collect(label,output)
        model,_,_=e.load(PARENT/(label+'.zip'),resume=True)
        before=panel(model,snapshots,tuple(range(9301,9305)));model.get_env().close()
        result['parents'][label]=dict(before=before,dev={},test={})
        for arm in ('historical',*candidates):
            model,_,_=e.load(PARENT/(label+'.zip'),resume=True)
            frozen=network_hashes(model)[1:]
            if arm=='historical':rewards=historical
            else:
                d,code,_=load_reward(candidates[arm]['path'])
                with torch.no_grad():s,_=d(torch.tensor(histories,dtype=torch.float32),code)
                rewards=e.amp_reward(s).numpy().astype(np.float64)
            mc=discounted(rewards,np.zeros(len(rewards)),model.gamma)[:1024]
            advantage=mc-mc.mean()
            model._setup_learn(1024,reset_num_timesteps=False)
            model.rollout_buffer=make_buffer(model,data)
            model.rollout_buffer.advantages=advantage.astype(np.float32)[:,None].copy()
            np.testing.assert_array_equal(model.rollout_buffer.returns[:,0],data['native_returns'])
            model.collection_audit=dict(offline=True,reward_arm=arm)
            np.random.seed(16000);model.train()
            after=panel(model,snapshots,tuple(range(9301,9305)))
            comparison=improvement(before,after)
            assert frozen==network_hashes(model)[1:]
            record=dict(audit=copy.deepcopy(model.last_audit),after=after,comparison=comparison,
                reward=describe(rewards[:1024]),mc=describe(mc))
            result['parents'][label]['dev'][arm]=record
            result['accepted_updates']+=model.last_audit['accepted_steps']
            state={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
            trained[(label,arm)]=state
            torch.save(dict(policy=state,optimizer=model.policy.optimizer.state_dict(),arm=arm,
                parent=str(PARENT/(label+'.zip'))),output/f'{label}_{arm}_policy.pt')
            np.savez_compressed(output/f'{label}_{arm}_labels.npz',rewards=rewards,mc=mc,advantages=advantage)
            write(output/'summary.json',result)
            print('UPDATE',label,arm,comparison['summary'],flush=True)
            model.get_env().close()
    scores={arm:macro_comparison(result['parents'],arm) for arm in candidates}
    viable=[arm for arm,s in scores.items() if s['after_failures']==0]
    if not viable:result['chosen']=None
    else:
        best=min(scores[arm]['score'] for arm in viable)
        close=[arm for arm in viable if scores[arm]['score']<=best+.002]
        complexity={'native':0,'instance_noise':1,'vdb':2}
        result['chosen']=min(close,key=lambda arm:(complexity[candidates[arm]['kind']],candidates[arm]['updates']))
    result['dev_selection']=scores
    # This file is written before the first creation/opening of fresh test episodes.
    write(output/'selection_before_test.json',dict(chosen=result['chosen'],scores=scores,candidates=candidates))
    if result['chosen'] is not None:
        chosen=result['chosen']
        for label in ('best','last'):
            model,_,_=e.load(PARENT/(label+'.zip'))
            snapshots,burn_failures=fresh_snapshots(model)
            torch.save(snapshots,output/f'{label}_test_snapshots.pt')
            before=panel(model,snapshots,tuple(range(9501,9505)))
            result['parents'][label]['test_before']=before
            result['parents'][label]['test_burnin_failures']=burn_failures
            for arm in ('historical',chosen):
                model.policy.load_state_dict(trained[(label,arm)])
                after=panel(model,snapshots,tuple(range(9501,9505)))
                record=dict(after=after,comparison=improvement(before,after))
                result['parents'][label]['test'][arm]=record
                print('TEST',label,arm,record['comparison']['summary'],flush=True)
            model.get_env().close()
        gate={}
        for mode in ('mean','sampled'):
            summaries=[result['parents'][p]['test'][chosen]['comparison']['summary'][mode] for p in ('best','last')]
            relative=float(np.mean([x['relative_cost_change']['mean'] for x in summaries]))
            improved=sum(x['improved_states'] for x in summaries)
            fail=sum(x['after_failures'] for x in summaries)
            gate[mode]=dict(relative_cost_change=relative,improved_states=improved,after_failures=fail,
                passed=relative<=-.02 and improved>=8 and fail==0)
        result['full_ppo_gate']=dict(modes=gate,passed=all(g['passed'] for g in gate.values()))
    for field in ('inputs','sources'):
        assert all(e.sha256(Path(p))==h for p,h in manifest[field].items())
    result.update(status='complete',elapsed_s=time.monotonic()-started,d_updates=0)
    write(output/'summary.json',result);print('COMPLETE',result['elapsed_s'],result['chosen'],result.get('full_ppo_gate'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
