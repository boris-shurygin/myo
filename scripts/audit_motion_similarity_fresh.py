"""Read-only MFA01 reward, rollout and frozen physical counterfactual audits."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import betaincinv
import torch

from myo import motion_similarity_fresh as c
from myo import motion_similarity as s
from scripts.audit_motion_similarity_ppo_signal import distribution, value

OUT = c.ROOT/'runs/motion_similarity_fresh_audit/MFA01'
PROTOCOL = c.ROOT/'docs/motion-similarity-fresh-audit-protocol.md'


def read_lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


@torch.no_grad()
def offline():
    began = time.monotonic()
    model = c.previous.read_similarity('family').eval()
    refs = torch.as_tensor(s.canonical())
    panels = read_lines(c.OUT/'evaluations.jsonl')
    ls = json.loads((c.OUT/'historical/fresh_LS/final.json').read_text())
    panels += [dict(steps=ls['best']['train']['steps'], cases=ls['best']['train']['cases']+
                   ls['best']['dev']['cases'], origin='historical_LS')]
    scored = []; errors = []
    for panel in panels:
        for case in panel['cases']:
            a = np.asarray(case['burnin']+case['samples'])
            histories = np.stack([(a[i-15:i+1, 1:3][::-1]/[.05,.1]).astype(np.float32).ravel()
                                  for i in range(15, len(a))])
            tensor = torch.as_tensor(histories)
            scores = torch.stack([model(tensor, r.expand(len(tensor), -1)) for r in refs], -1).numpy()
            k = case['skill']; own = scores[:, k]
            if panel.get('origin') != 'historical_LS':
                errors.extend(abs(own-a[15:,9]).tolist())
            steady = a[15:,13] > 15
            scored.append(dict(origin=panel.get('origin','MF01'), steps=panel['steps'],
                skill=k,name=s.NAMES[k],split=case['split'],context=case['context'],
                M=case['M'],passed=case['passed'],v_rmse_mm_s=case['v_rmse_mm_s'],
                v_mean_mm_s=case['v_mean_mm_s'],S=float(own[steady].mean()),
                S_all_known=float(own.mean()),S_matrix=scores[steady].mean(0).tolist(),
                scores=scores.tolist(), times=a[15:,13].tolist()))
    pairs=[]
    for i,a in enumerate(scored):
        for b in scored[i+1:]:
            if (a['skill'],a['split'],a['context'])!=(b['skill'],b['split'],b['context']):continue
            gap=b['v_rmse_mm_s']-a['v_rmse_mm_s']
            if abs(gap)<.02:continue
            reward=a['S']-b['S']
            pairs.append(dict(skill=a['skill'],a=[a['origin'],a['steps']],b=[b['origin'],b['steps']],
                physical_improvement=gap,reward_gap=reward,
                order='flat' if abs(reward)<=1e-4 else 'correct' if reward*gap>0 else 'inverted'))
    velocities=np.linspace(-.030,.030,601)
    h=np.array([np.stack((v*(-.02*np.arange(16))/.05,np.full(16,v/.1)),-1).ravel()
                for v in velocities],dtype=np.float32)
    curve=torch.stack([model(torch.as_tensor(h),r.expand(len(h),-1)) for r in refs],-1).numpy()
    np.savez_compressed(OUT/'speed_curve.npz',speeds_mm_s=velocities*1000,scores=curve)
    # Validate exactly the physical, non-bootstrap reward before analyzing GAE.
    max_gae=0.; rollouts=[]; episodes=[]
    pending=[]
    for path in sorted(c.OUT.glob('rollout_*.npz')):
        with np.load(path) as b:
            rows=b['rows']; n=len(rows)
            rewards=b['rewards'].ravel().astype(float); values=b['values'].ravel().astype(float)
            adv=b['advantages'].ravel().astype(float); starts=b['episode_starts'].ravel()
            nonterminal=1-starts[1:]
            deltas=rewards[:-1]+.99*values[1:]*nonterminal-values[:-1]
            err=adv[:-1]-(deltas+.99*.95*nonterminal*adv[1:])
            max_gae=max(max_gae,float(abs(err).max()))
            timeout=rewards-rows[:,4]+10*rows[:,5]
            parts=[]
            for k in range(5):
                mask=rows[:,6]==k
                parts.append(dict(skill=k,physical_reward=float(rows[mask,4].mean()),
                    V=float(values[mask].mean()),adv=float(adv[mask].mean()),
                    velocity_mm_s=float(rows[mask,1].mean()*1000),
                    velocity_rmse_mm_s=float(np.sqrt(np.mean((rows[mask,1]-s.SPEEDS[k])**2))*1000)))
            rollouts.append(dict(steps=int(path.stem.split('_')[1]),skills=parts,
                max_timeout=float(timeout.max()),timeouts=int((timeout>1e-4).sum()),
                max_V=float(values.max()),max_target=float(b['returns'].max())))
            for i,row in enumerate(rows):
                if starts[i] and pending:
                    ep=np.asarray(pending);k=int(ep[0,6]);steady=ep[:,8]>(10 if ep[0,10] else 15)
                    if steady.any():episodes.append(dict(steps=int(path.stem.split('_')[1]),skill=k,
                        reference_start=bool(ep[0,10]),context=int(ep[0,7]),
                        reward=float(ep[:,4].mean()),adv=float(ep[:,12].mean()),
                        rmse_mm_s=float(np.sqrt(np.mean((ep[steady,1]-s.SPEEDS[k])**2))*1000)))
                    pending=[]
                pending.append(np.r_[row,adv[i]])
    assert max(errors)<2e-6
    assert max_gae<3e-5
    summary=dict(reward_recompute_max_error=max(errors),reward_checks=len(errors),
        GAE_recurrence_max_error=max_gae,rollouts=len(rollouts),
        pair_orders={name:{order:sum(p['skill']==k and p['order']==order for p in pairs)
                          for order in ('correct','inverted','flat')} for k,name in enumerate(s.NAMES)},
        elapsed_s=time.monotonic()-began)
    s.write(OUT/'offline.json',dict(summary=summary,trajectories=scored,pairs=pairs,
                                  rollouts=rollouts,episodes=episodes))
    print('OFFLINE '+json.dumps(summary),flush=True)


@torch.no_grad()
def branches(mode, long_channel='q'):
    lower, lower_id = c.native.load_lower()
    began=time.monotonic(); results=[]; physical=0; preparation=0
    horizon=30 if mode=='short' else 1200
    for tag in ('best','last'):
        model,env,_=c.load(c.OUT/f'{tag}.zip',lower,lower_id)
        frozen=(c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy))
        env.burnin_predictor=lambda obs:model.predict(obs,deterministic=True)[0]
        skills=range(5) if mode=='short' else (3,2)
        contexts=range(3) if mode=='short' else (1,)
        for k in skills:
            for context in contexts:
                obs,_=env.reset(seed=0,options=dict(skill=k,context=context,reference_start=False))
                preparation+=5
                for _ in range(10):
                    obs,_,failed,_,_=env.step(model.predict(obs,deterministic=True)[0]);assert not failed
                    preparation+=1
                initial=copy.deepcopy(env.snapshot())
                std=distribution(model,obs).stddev[0].numpy()
                channel=0 if mode=='short' or long_channel=='q' else 1
                name='q' if channel==0 else 'v'
                variants=[('mean',0,0),(name+'-',channel,-2),(name+'+',channel,2)]
                if mode=='short':variants += [('v-',1,-2),('v+',1,2)]
                prefixes=(1,4) if mode=='short' else (1,)
                for prefix in prefixes:
                    for seed in range(9001,9004):
                        uniforms=np.random.default_rng(seed+100*context).uniform(1e-12,1-1e-12,(horizon,2))
                        for label,channel,multiple in variants:
                            env.restore(copy.deepcopy(initial));env.scored_steps=horizon+20
                            current=env.observation(); trace=[]; v0=value(model,current); clipped=0
                            nextobs=None
                            for t in range(horizon):
                                dist=distribution(model,current)
                                if t<prefix:
                                    action=dist.mean[0].numpy().copy();action[channel]+=multiple*std[channel]
                                    clipped+=int(np.any((action<0)|(action>1)));action=np.clip(action,0,1)
                                else:
                                    action=betaincinv(dist.concentration1[0].numpy(),dist.concentration0[0].numpy(),uniforms[t])
                                before=value(model,current) if t<30 else 0.
                                current,reward,failed,_,info=env.step(action);physical+=1
                                after=value(model,current) if t<30 else 0.
                                if t==0:nextobs=current.tolist()
                                trace.append([reward,before,after,info['q_m'],info['v_m_s'],
                                              *action,int(failed)])
                                if failed:break
                            a=np.array(trace); short=a[:30]
                            discount=.99**np.arange(len(a)); w=(.99*.95)**np.arange(len(short))
                            reward_part=float(w@short[:,0]); value_part=float(w@(.99*short[:,2]-short[:,1]))
                            row=dict(checkpoint=tag,steps=model.num_timesteps,skill=k,name=s.NAMES[k],
                                context=context,prefix=prefix,seed=seed,variant=label,clipped=clipped,
                                horizon=len(a),failed=bool(a[-1,-1]),V0=v0,next_observation=nextobs,
                                return_S=float(discount@a[:,0]),return30=float(discount[:len(short)]@short[:,0]),
                                reward_part=reward_part,value_part=value_part,GAE30=reward_part+value_part,
                                Vnext=float(a[0,2]),
                                continuation_return=float((.99**np.arange(max(0,len(a)-1)))@a[1:,0]),
                                rmse_mm_s=float(np.sqrt(np.mean((short[:,4]-s.SPEEDS[k])**2))*1000),
                                trace=trace)
                            results.append(row)
                        print('BRANCHES '+json.dumps(dict(mode=mode,checkpoint=tag,skill=k,
                            context=context,prefix=prefix,seed=seed,physical_steps=physical)),flush=True)
                        s.write(OUT/f'{mode}_partial.json',dict(cases=results,physical_steps=physical))
        assert frozen==(c.reward_hashes(model),c.native.parameter_hash(model.policy),c.native.parameter_hash(lower.policy))
        env.close()
    pairs=[]
    for r in results:
        if r['variant']=='mean':continue
        base=next(x for x in results if all(x[key]==r[key] for key in
            ('checkpoint','skill','context','prefix','seed')) and x['variant']=='mean')
        improvement=base['rmse_mm_s']-r['rmse_mm_s']
        pair={key:r[key] for key in ('checkpoint','skill','context','prefix','seed','variant')}
        pair.update(physical_improvement=improvement)
        for key in ('return_S','return30','reward_part','value_part','GAE30','Vnext','continuation_return'):
            pair[key]=r[key]-base[key]
        pair['GAE_vs_return']='correct' if pair['GAE30']*pair['return_S']>0 else 'inverted'
        pairs.append(pair)
    summary=dict(physical_steps=physical,preparation_steps=preparation,optimizer_updates=0,
        elapsed_s=time.monotonic()-began,frozen_unchanged=True)
    s.write(OUT/f'{mode}.json',dict(summary=summary,cases=results,pairs=pairs))
    print('DONE '+json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('offline','short','long'))
    parser.add_argument('--long-channel',choices=('q','v'),default='q')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protocol.json').exists():
        s.write(OUT/'protocol.json',dict(study='MOTION-SIMILARITY-FRESH-AUDIT-01',version='1.0',
            sources={str(p.relative_to(c.ROOT)):s.sha(p) for p in (PROTOCOL,Path(__file__))},
            checkpoints={name:s.sha(c.OUT/f'{name}.zip') for name in ('initial','best','last')},
            similarity_sha=s.sha(c.previous.similarity_path('family')),CPU=sorted(os.sched_getaffinity(0))))
    if args.mode=='offline':offline()
    else:
        s.write(OUT/f'{args.mode}_protocol.json',dict(version='1.1' if args.mode=='long' else '1.0',
            long_channel=args.long_channel,protocol_sha=s.sha(PROTOCOL),source_sha=s.sha(Path(__file__))))
        branches(args.mode,args.long_channel)


if __name__=='__main__':main()
