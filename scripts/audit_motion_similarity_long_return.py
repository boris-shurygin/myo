"""Check late critic command ranking against long sampled physical continuations."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import betaincinv
import torch

from myo import motion_similarity_ppo as c
from myo.motion_similarity import sha, write
from scripts.audit_motion_similarity_ppo_signal import distribution, value

OUT=c.ROOT/'runs/motion_similarity_ppo/MP02/long_return_audit'
PROTOCOL=c.ROOT/'docs/motion-similarity-ppo-long-return-audit.md'
H=1200


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True);OUT.mkdir(exist_ok=False)
    short=json.loads((OUT.parent/'signal_audit_last/results.json').read_text())
    parent=OUT.parent/'signal_audit_last/family_best.zip'
    lower,lower_id=c.native.load_lower();model,env,meta=c.load(parent,lower,lower_id)
    assert model.num_timesteps==139264
    frozen=c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy)
    write(OUT/'protocol.json',dict(schema='myo.similarity_ppo.long_return_audit.v1',
        parent_sha=sha(parent),context=1,prefix=1,sigmas=[-2,0,2],seeds=[9001,9002,9003],
        horizon=H,gamma=.99,pair_tail_bound=220*.99**H,
        sources={str(p):sha(p) for p in (PROTOCOL,Path(__file__),c.ROOT/'scripts/audit_motion_similarity_ppo_signal.py')},
        optimizer_updates=0,CPU=sorted(__import__('os').sched_getaffinity(0))))
    env.burnin_predictor=lambda obs:model.predict(obs,deterministic=True)[0]
    obs,_=env.reset(seed=0,options=dict(skill=3,context=1,reference_start=False))
    for _ in range(10):obs,_,failed,_,_=env.step(model.predict(obs,deterministic=True)[0]);assert not failed
    initial=copy.deepcopy(env.snapshot());std=float(distribution(model,obs).stddev[0,0]);V0=value(model,obs)
    started=time.monotonic();cases=[];steps=0;prefix_checks=0
    for seed in range(9001,9004):
        uniform=np.random.default_rng(seed+100).uniform(1e-12,1-1e-12,(H,2))
        for multiple in (-2,0,2,0):
            env.restore(copy.deepcopy(initial));env.scored_steps=H+10
            current=env.observation();trace=[]
            expected=next(r for r in short['cases'] if r['context']==1 and r['prefix']==1 and r['seed']==seed and r['multiple']==multiple)
            for t in range(H):
                d=distribution(model,current)
                if t==0:
                    action=d.mean[0].numpy().copy();action[0]+=multiple*std;action=np.clip(action,0,1)
                else:action=betaincinv(d.concentration1[0].numpy(),d.concentration0[0].numpy(),uniform[t])
                if t<30:before=value(model,current)
                current,reward,failed,_,info=env.step(action);steps+=1
                row=[reward,info['q_m'],info['v_m_s'],*action,*info['excitation'],*info['activation'],int(failed)]
                trace.append(row)
                if t<30:
                    old=expected['trace'][t]
                    np.testing.assert_array_equal(action,old['action'])
                    np.testing.assert_array_equal([reward,info['v_m_s'],before,value(model,current)],
                        [old['reward'],old['velocity'],old['V'],old['next_V']])
                if failed:break
            a=np.asarray(trace);ret=float((.99**np.arange(len(a)))@a[:,0])
            first=float((.99**np.arange(min(30,len(a))))@a[:30,0])
            row=dict(seed=seed,multiple=multiple,steps=len(a),failed=bool(a[-1,-1]),
                full_return=ret,first30_return=first,continuation_return=ret-first,
                critic_V0=V0,short_bootstrapped_return=expected['bootstrapped_return'],
                short_GAE=expected['advantage'],q_last_mm=float(a[-1,1]*1000),trace=trace)
            old=next((r for r in cases if r['seed']==seed and r['multiple']==multiple),None)
            if old is not None:
                np.testing.assert_array_equal(a,old['trace']);prefix_checks+=1
            else:cases.append(row)
            print('BRANCH '+json.dumps({k:v for k,v in row.items() if k!='trace'}),flush=True)
    pairs=[];bound=220*.99**H
    for r in cases:
        if r['multiple']==0:continue
        base=next(x for x in cases if x['seed']==r['seed'] and x['multiple']==0)
        long=r['full_return']-base['full_return']
        short_gap=r['first30_return']-base['first30_return']
        gae=r['short_GAE']-base['short_GAE']
        pairs.append(dict(seed=r['seed'],multiple=r['multiple'],long_return_gap=long,
            short_return_gap=short_gap,GAE_gap=gae,pair_tail_bound=bound,
            long_order='uncertain' if abs(long)<=bound else 'same_as_short' if long*short_gap>0 else 'opposite_to_short'))
    assert frozen==(c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy))
    write(OUT/'results.json',dict(cases=cases,pairs=pairs,physical_steps=steps,preparation_steps=15,
        total_physical_steps=steps+15,exact_first30_branches=12,exact_zero_replays=prefix_checks,
        elapsed_s=time.monotonic()-started,frozen_unchanged=True,optimizer_updates=0))
    print('RESULT '+json.dumps(dict(pairs=pairs,steps=steps,elapsed_s=time.monotonic()-started)),flush=True)
    env.close()


if __name__=='__main__':main()
