"""Frozen counterfactual acceleration of fast-up: physical error -> reward -> GAE."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.special import betaincinv
import torch

from myo import motion_similarity_ppo as c
from myo.motion_similarity import sha, write

OUT = c.ROOT/'runs/motion_similarity_ppo/MP02/signal_audit'
PROTOCOL = c.ROOT/'docs/motion-similarity-ppo-signal-audit.md'


@torch.no_grad()
def distribution(model, observation):
    return model.policy.get_distribution(torch.as_tensor(observation[None])).distribution


@torch.no_grad()
def value(model, observation):
    return float(model.policy.predict_values(torch.as_tensor(observation[None])).flatten()[0])


def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    OUT.mkdir(exist_ok=False)
    source=OUT.parent/'family/best.zip'; snapshot=OUT/'family_best.zip'
    shutil.copyfile(source,snapshot)
    shutil.copyfile(Path(str(source)+'.metadata.json'),Path(str(snapshot)+'.metadata.json'))
    lower, lower_id=c.native.load_lower()
    model,env,meta=c.load(snapshot,lower,lower_id)
    frozen=c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy)
    env.burnin_predictor=lambda obs:model.predict(obs,deterministic=True)[0]
    write(OUT/'protocol.json',dict(schema='myo.similarity_ppo.signal_audit.v1',version='1.0',
        parent_sha=sha(snapshot),steps=model.num_timesteps,arm=model.reward_kind,
        sources={str(p):sha(p) for p in (PROTOCOL,Path(__file__))},
        contexts=[0,1,2],prefixes=[1,4],sigmas=[-2,0,2],seeds=[9001,9002,9003],
        significance_v_mm_s=.02,tolerance=1e-4,PPO_updates=0,D_updates=0,S_updates=0))
    began=time.monotonic(); results=[]; physical_steps=0; replay_checks=0
    for context in range(3):
        obs,_=env.reset(seed=0,options=dict(skill=3,context=context,reference_start=False))
        for _ in range(10):
            obs,_,failed,_,_=env.step(model.predict(obs,deterministic=True)[0]);assert not failed
        initial=copy.deepcopy(env.snapshot())
        std=float(distribution(model,obs).stddev[0,0])
        for prefix in (1,4):
            for seed in range(9001,9004):
                uniforms=np.random.default_rng(seed+100*context).uniform(1e-12,1-1e-12,(30,2))
                for multiple in (-2,0,2):
                    env.restore(copy.deepcopy(initial)); current=env.observation(); trace=[]; clipped=0
                    for t in range(30):
                        dist=distribution(model,current)
                        if t<prefix:
                            action=dist.mean[0].numpy().copy();action[0]+=multiple*std
                            bounded=np.clip(action,0,1);clipped+=int(np.any(action!=bounded));action=bounded
                        else:
                            action=betaincinv(dist.concentration1[0].numpy(),dist.concentration0[0].numpy(),uniforms[t])
                        v0=value(model,current)
                        current,reward,failed,_,info=env.step(action)
                        trace.append(dict(reward=reward,V=v0,next_V=value(model,current),
                            failed=failed,velocity=info['v_m_s'],action=action.tolist()))
                        physical_steps+=1
                        if env.done:break
                    assert len(trace)==30 and not any(r['failed'] for r in trace)
                    rewards=np.array([r['reward'] for r in trace]); discount=.99**np.arange(30)
                    delta=np.array([r['reward']+.99*r['next_V']-r['V'] for r in trace])
                    results.append(dict(context=context,prefix=prefix,seed=seed,multiple=multiple,
                        q_offset_unit=multiple*std,clipped=clipped,
                        v_rmse_mm_s=float(np.sqrt(np.mean([(r['velocity']-.012)**2 for r in trace]))*1000),
                        discounted_reward=float(discount@rewards),
                        bootstrapped_return=float(discount@rewards+.99**30*trace[-1]['next_V']),
                        advantage=float(((.99*.95)**np.arange(30))@delta),trace=trace))
                # The same zero intervention and common random numbers must exactly replay.
                expected=next(r for r in results if r['context']==context and r['prefix']==prefix and r['seed']==seed and r['multiple']==0)
                env.restore(copy.deepcopy(initial)); current=env.observation(); actual=[]
                for t in range(30):
                    dist=distribution(model,current)
                    action=dist.mean[0].numpy() if t<prefix else betaincinv(dist.concentration1[0].numpy(),dist.concentration0[0].numpy(),uniforms[t])
                    current,reward,failed,_,info=env.step(action)
                    actual.append([reward,info['v_m_s']]);physical_steps+=1
                np.testing.assert_array_equal(actual,[[r['reward'],r['velocity']] for r in expected['trace']])
                replay_checks+=1
    pairs=[]
    for r in results:
        if r['multiple']==0:continue
        base=next(x for x in results if x['context']==r['context'] and x['prefix']==r['prefix'] and x['seed']==r['seed'] and x['multiple']==0)
        improvement=base['v_rmse_mm_s']-r['v_rmse_mm_s']
        if abs(improvement)<.02:continue
        row={k:r[k] for k in ('context','prefix','seed','multiple')};row['physical_improvement_mm_s']=improvement
        for key in ('discounted_reward','bootstrapped_return','advantage'):
            gap=r[key]-base[key]
            row[key]=dict(gap=gap,order='flat' if abs(gap)<=1e-4 else 'correct' if gap*improvement>0 else 'inverted')
        pairs.append(row)
    summary={str(prefix):{key:{order:sum(p['prefix']==prefix and p[key]['order']==order for p in pairs)
        for order in ('correct','inverted','flat')} for key in ('discounted_reward','bootstrapped_return','advantage')}
        for prefix in (1,4)}
    assert frozen==(c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy))
    write(OUT/'results.json',dict(cases=results,pairs=pairs,summary=summary,
        physical_evaluation_steps=physical_steps,preparation_steps=45,total_physical_steps=physical_steps+45,zero_replay_checks=replay_checks,
        optimizer_updates=0,elapsed_s=time.monotonic()-began,frozen_unchanged=True))
    print(json.dumps(dict(summary=summary,steps=physical_steps,replay_checks=replay_checks,elapsed_s=time.monotonic()-began)))
    env.close()


if __name__=='__main__':main()
