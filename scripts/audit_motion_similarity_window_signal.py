"""Frozen finite-episode command ranking: actual mean-S return versus GAE."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import betaincinv
import torch

from myo import motion_similarity_window as c
from myo.motion_similarity import sha, write
from scripts.audit_motion_similarity_ppo_signal import distribution, value


def main():
    torch.set_num_threads(1);torch.set_flush_denormal(True)
    out=c.OUT/'signal_audit';out.mkdir(exist_ok=False)
    lower,identity=c.native.load_lower();started=time.monotonic();cases=[];steps=0
    write(out/'protocol.json',dict(kind='posthoc frozen QA, no fitting',source_sha=sha(Path(__file__)),
        checkpoints={tag:sha(c.OUT/f'{tag}.zip') for tag in ('best','last')},
        skills=['up','down','fast_up'],context=1,seeds=[9001,9002,9003],prefixes=[1,4],
        variants=['mean','q-','q+','v-','v+'],sign_tolerance=1e-6,
        horizon='true task end at900ms; zero continuation; gamma1/lambda.95'))
    for tag in ('best','last'):
        model,env,_=c.load(c.OUT/f'{tag}.zip',lower,identity)
        frozen=c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy)
        env.burnin_predictor=lambda obs:model.predict(obs,deterministic=True)[0]
        for skill in (1,2,3):
            obs,_=env.reset(seed=0,options=dict(skill=skill,context=1,reference_start=False))
            for _ in range(10):obs,_,_,_,_=env.step(model.predict(obs,deterministic=True)[0])
            snapshot=copy.deepcopy(env.snapshot());std=distribution(model,obs).stddev[0].numpy()
            for prefix in (1,4):
                for seed in range(9001,9004):
                    uniform=np.random.default_rng(seed+100).uniform(1e-12,1-1e-12,(30,2))
                    for label,channel,multiple in [('mean',0,0),('q-',0,-2),('q+',0,2),('v-',1,-2),('v+',1,2)]:
                        env.restore(copy.deepcopy(snapshot));current=env.observation();trace=[]
                        for t in range(30):
                            dist=distribution(model,current)
                            if t<prefix:
                                action=dist.mean[0].numpy().copy();action[channel]+=multiple*std[channel];action=np.clip(action,0,1)
                            else:action=betaincinv(dist.concentration1[0].numpy(),dist.concentration0[0].numpy(),uniform[t])
                            before=value(model,current);current,reward,terminated,truncated,info=env.step(action)
                            after=0. if terminated else value(model,current)
                            assert not truncated and not info['physical_failure']
                            trace.append([reward,before,after,info['v_m_s'],*action,terminated,info['style_reward']]);steps+=1
                        assert env.done and current[-1]==0
                        a=np.asarray(trace);weight=.95**np.arange(30)
                        reward_part=float(weight@a[:,0]);value_part=float(weight@(a[:,2]-a[:,1]))
                        cases.append(dict(checkpoint=tag,steps=model.num_timesteps,k=model.concentration,
                            skill=skill,prefix=prefix,seed=seed,variant=label,
                            return_S=float(a[:,0].sum()),GAE=reward_part+value_part,
                            reward_part=reward_part,value_part=value_part,
                            v_rmse_mm_s=float(np.sqrt(np.mean((a[5:,3]-c.native.SPEEDS[skill])**2))*1000),trace=trace))
                    print(json.dumps(dict(checkpoint=tag,skill=skill,prefix=prefix,seed=seed,steps=steps)),flush=True)
        assert frozen==(c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy))
        env.close()
    pairs=[]
    for r in cases:
        if r['variant']=='mean':continue
        base=next(x for x in cases if all(x[k]==r[k] for k in ('checkpoint','skill','prefix','seed')) and x['variant']=='mean')
        gap=r['return_S']-base['return_S'];adv=r['GAE']-base['GAE']
        pairs.append(dict(checkpoint=r['checkpoint'],skill=r['skill'],prefix=r['prefix'],seed=r['seed'],
            variant=r['variant'],return_gap=gap,GAE_gap=adv,
            order='flat' if min(abs(gap),abs(adv))<=1e-6 else 'correct' if gap*adv>0 else 'inverted'))
    summary={tag:{channel:{order:sum(p['checkpoint']==tag and p['variant'].startswith(channel) and p['order']==order
        for p in pairs) for order in ('correct','inverted','flat')} for channel in ('q','v')} for tag in ('best','last')}
    write(out/'results.json',dict(cases=cases,pairs=pairs,summary=summary,physical_steps=steps,
        preparation_steps=90,optimizer_updates=0,frozen_unchanged=True,elapsed_s=time.monotonic()-started))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
