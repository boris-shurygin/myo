"""ARU02: test the active VDB reward through the same actual PPO update."""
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
from scripts.study_acceleration_reward_updates import ROOT,load_reward,panel

PROTOCOL=Path('docs/acceleration-reward-vdb-update-protocol.md')


def fresh_snapshots(model):
    env=e.WindowEnv();env.reward_evaluator=lambda h:0.;obs,_=env.reset()
    torch.manual_seed(9601);snapshots={};failures=0
    for index in range(1024):
        if index in FORK_INDICES:snapshots[index]=env.snapshot()
        action,_=model.predict(obs,deterministic=False)
        obs,_,terminated,truncated,_=env.step(action);assert not truncated
        if terminated:failures+=1;obs,_=env.reset()
    return snapshots,failures


def run(output):
    output.mkdir(parents=True,exist_ok=False);(output/'sources').mkdir()
    started=time.monotonic();torch.set_num_threads(1)
    previous=json.loads((ROOT/'ARU01/summary.json').read_text());assert previous['status']=='complete'
    selected=json.loads((ROOT/'ARR01/summary.json').read_text())['selected']['vdb']
    assert selected is not None and e.sha256(selected['path'])==selected['sha256']
    simple=previous['chosen'];assert simple is not None
    paths=[ROOT/'ARU01/summary.json',ROOT/'ARR01/summary.json',Path(selected['path'])]
    for label in ('best','last'):
        paths.extend((PARENT/(label+'.zip'),ROOT/f'ARU01/{label}_histories.npz',
            DATA/label/'rollout.npz',DATA/label/'physical_snapshots.pt'))
    manifest=dict(study='ACC-REWARD-UPDATE-VDB-01',version='1.0',run='ARU02',sources={},
        inputs={str(p):e.sha256(p) for p in paths},vdb=selected,simple_control=simple,
        plan=dict(dev_seeds=list(range(9301,9305)),test_episode_seed=9601,test_seeds=list(range(9701,9705)),
            minibatch_seed=16000,ppo_rounds=2,maximum_updates=160,d_updates=0),
        resources=dict(cpu=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),threads=1))
    for path in (Path(__file__),Path('scripts/study_acceleration_reward_updates.py'),PROTOCOL):
        manifest['sources'][str(path)]=e.sha256(path);shutil.copy2(path,output/'sources'/path.name)
    write(output/'protocol.json',manifest)
    result=dict(status='running',simple_control=simple,vdb=selected,parents={},accepted_updates=0)
    trained={}
    for label in ('best','last'):
        model,_,_=e.load(PARENT/(label+'.zip'),resume=True)
        frozen=network_hashes(model)[1:]
        data=dict(np.load(DATA/label/'rollout.npz'))
        h=np.load(ROOT/f'ARU01/{label}_histories.npz')['history']
        d,code,_=load_reward(selected['path'])
        with torch.no_grad():s,_=d(torch.tensor(h,dtype=torch.float32),code)
        rewards=e.amp_reward(s).numpy().astype(np.float64)
        mc=discounted(rewards,np.zeros(len(rewards)),model.gamma)[:1024]
        model._setup_learn(1024,reset_num_timesteps=False);model.rollout_buffer=make_buffer(model,data)
        model.rollout_buffer.advantages=(mc-mc.mean()).astype(np.float32)[:,None].copy()
        np.testing.assert_array_equal(model.rollout_buffer.returns[:,0],data['native_returns'])
        model.collection_audit=dict(offline=True,reward_arm='vdb')
        np.random.seed(16000);model.train()
        snapshots=torch.load(DATA/label/'physical_snapshots.pt',weights_only=False)
        after=panel(model,snapshots,tuple(range(9301,9305)))
        before=previous['parents'][label]['before']
        record=dict(audit=copy.deepcopy(model.last_audit),after=after,comparison=improvement(before,after),
                    reward=describe(rewards[:1024]),mc=describe(mc))
        assert frozen==network_hashes(model)[1:]
        result['accepted_updates']+=model.last_audit['accepted_steps']
        result['parents'][label]=dict(dev_vdb=record,test={})
        trained[label]={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
        torch.save(dict(policy=trained[label],optimizer=model.policy.optimizer.state_dict()),output/f'{label}_vdb_policy.pt')
        np.savez_compressed(output/f'{label}_labels.npz',rewards=rewards,mc=mc)
        write(output/'summary.json',result)
        print('UPDATE_VDB',label,record['comparison']['summary'],flush=True)
        model.get_env().close()
    vdb_summaries=[result['parents'][p]['dev_vdb']['comparison']['summary'][m] for p in ('best','last') for m in ('mean','sampled')]
    vdb_score=float(np.mean([x['relative_cost_change']['mean'] for x in vdb_summaries]))
    simple_score=previous['dev_selection'][simple]['score']
    vdb_fail=sum(x['after_failures'] for x in vdb_summaries)
    chosen='vdb' if vdb_fail==0 and vdb_score<simple_score-.002 else simple
    result.update(chosen=chosen,dev_scores=dict(vdb=vdb_score,simple=simple_score))
    write(output/'selection_before_test.json',dict(chosen=chosen,dev_scores=result['dev_scores']))
    for label in ('best','last'):
        model,_,_=e.load(PARENT/(label+'.zip'));snapshots,failures=fresh_snapshots(model)
        torch.save(snapshots,output/f'{label}_test_snapshots.pt')
        before=panel(model,snapshots,tuple(range(9701,9705)))
        result['parents'][label]['test_before']=before;result['parents'][label]['test_burnin_failures']=failures
        for arm in ('historical',simple,'vdb'):
            state=trained[label] if arm=='vdb' else torch.load(ROOT/f'ARU01/{label}_{arm}_policy.pt',weights_only=False)['policy']
            model.policy.load_state_dict(state)
            after=panel(model,snapshots,tuple(range(9701,9705)))
            result['parents'][label]['test'][arm]=dict(after=after,comparison=improvement(before,after))
            print('TEST_VDB',label,arm,result['parents'][label]['test'][arm]['comparison']['summary'],flush=True)
        model.get_env().close()
    gate={}
    for mode in ('mean','sampled'):
        summaries=[result['parents'][p]['test'][chosen]['comparison']['summary'][mode] for p in ('best','last')]
        relative=float(np.mean([x['relative_cost_change']['mean'] for x in summaries]));improved=sum(x['improved_states'] for x in summaries)
        failed=sum(x['after_failures'] for x in summaries)
        gate[mode]=dict(relative_cost_change=relative,improved_states=improved,after_failures=failed,
            passed=relative<=-.02 and improved>=8 and failed==0)
    result['full_ppo_gate']=dict(modes=gate,passed=all(g['passed'] for g in gate.values()))
    for field in ('inputs','sources'):
        assert all(e.sha256(Path(p))==h for p,h in manifest[field].items())
    result.update(status='complete',elapsed_s=time.monotonic()-started,d_updates=0)
    write(output/'summary.json',result);print('COMPLETE',result['elapsed_s'],chosen,result['full_ppo_gate'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
