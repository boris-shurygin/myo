"""Independent physical/reward verification and plots for K5T01."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_five_skills as c


@torch.no_grad()
def verify(out,final,data,lower,identity):
    checks=0;rewards=0;max_reward_error=0.;max_metric_error=0.;replays=0
    for tag in ('best','last'):
        model,env,_=c.load(out/f'{tag}.zip',lower,identity)
        z=model.policy.mlp_extractor.encoder(torch.as_tensor(c.canonical_references()))
        for split in ('train','dev','test','sampled_test'):
            actual_split='test' if split=='sampled_test' else split
            for case in final[tag][split]['cases']:
                a=np.array(case['samples']);k=case['skill'];q0=case['q0_mm']/1000
                selected=a[:,13]>15
                if not selected.any():selected=np.ones(len(a),bool)
                speed=c.SPEEDS[k];err=a[selected,2]-speed
                vr=float(np.sqrt(np.mean(err*err)));drift=float(a[-1,1]-q0);span=float(np.ptp(a[:,1]))
                gain=float(a[selected,2].mean()/speed) if speed else None
                failed=bool(a[:,10].any());m=float(np.mean((err/.005)**2))+100*failed
                if not speed:m+=(drift/.003)**2
                passed=(not failed and vr<=(.004 if k>=3 else .003) and
                        (.5<=gain<=1.5 if speed else abs(drift)<=.003 and span<=.003))
                assert passed==case['passed'] and failed==case['failed']
                max_metric_error=max(max_metric_error,abs(m-case['M']))
                np.testing.assert_allclose([m,vr*1000,drift*1000,span*1000],
                    [case['M'],case['v_rmse_mm_s'],case['drift_mm'],case['span_mm']],rtol=0,atol=1e-10)
                # Build D windows from the actual restored history and physical q/v only.
                history=data['starts'][actual_split][case['context']]['history'][0].copy()
                for r in case['burnin']:
                    history[1:]=history[:-1].copy();history[0]=r[1:3]
                windows=[]
                for r in a:
                    history[1:]=history[:-1].copy();history[0]=r[1:3]
                    windows.append((history/[.05,.1]).astype(np.float32).ravel().copy())
                d=model.discriminator(torch.as_tensor(np.array(windows)),z[k:k+1].expand(len(a),-1))
                rr=(1-.25*(d-1).square()).clamp_min(0).numpy()-10*a[:,10]
                max_reward_error=max(max_reward_error,float(abs(rr-a[:,9]).max()))
                np.testing.assert_allclose(rr,a[:,9],rtol=0,atol=1e-10)
                checks+=1;rewards+=len(a)
        # Full five-skill deterministic train replay, one context per skill.
        replay=c.evaluate(model,env.dataset,lower,identity,data,'train')
        for k in range(5):
            original=next(x for x in final[tag]['train']['cases'] if x['skill']==k and x['context']==0)
            repeated=next(x for x in replay['cases'] if x['skill']==k and x['context']==0)
            np.testing.assert_array_equal(original['samples'],repeated['samples']);replays+=1
        env.close()
    assert c.parameter_hash(lower.policy)==identity['policy_sha256']
    record=dict(physical_cases=checks,D_rewards=rewards,exact_native_replays=replays,
                max_metric_error=max_metric_error,max_reward_error=max_reward_error,lower_unchanged=True)
    c.write(out/'verification.json',record);return record


def plots(out,final,data):
    for what,column,unit in (('velocity',2,'мм/с'),('position',1,'мм')):
        fig,axes=plt.subplots(5,2,figsize=(12,15),sharex=True,constrained_layout=True)
        for i,name in enumerate(c.NAMES):
            for j,tag in enumerate(('best','last')):
                ax=axes[i,j]
                cases=[x for x in final[tag]['train']['cases'] if x['skill']==i]
                for k,case in enumerate(cases):
                    a=np.array(case['samples']);b=np.array(case['burnin']);all_a=np.vstack((b,a))
                    t=.02*np.arange(1,len(all_a)+1)
                    line,=ax.plot(t,1000*all_a[:,column],label=f"q₀={case['q0_mm']:.1f}мм")
                    if what=='position':
                        ax.plot(t,1000*all_a[:,3],ls='--',color=line.get_color(),alpha=.5)
                if what=='velocity':ax.axhline(c.SPEEDS[i]*1000,color='k',ls='--',label='Навык')
                ax.axvspan(0,.1,color='gray',alpha=.15);ax.axvline(.3,color='gray',ls=':',alpha=.6)
                ax.set(title=f'{name}: {tag}',ylabel=unit);ax.grid(alpha=.2)
                if i==0:ax.legend(fontsize=8)
        axes[-1,0].set_xlabel('Время,с');axes[-1,1].set_xlabel('Время,с')
        fig.suptitle('Пять постоянных кодов;серое —прогрев;пунктир —начало приёмки'+
                     (';цветной штрих —q* среднему→нижнему' if what=='position' else ''))
        for ext in ('png','svg'):fig.savefig(out/f'{what}.{ext}',dpi=140)
        plt.close(fig)
    evaluations=[json.loads(line) for line in (out/'evaluations.jsonl').read_text().splitlines()]
    updates=[json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True,constrained_layout=True)
    x=[r['steps'] for r in evaluations]
    axes[0].plot(x,[r['mean_profile_mse'] for r in evaluations],marker='o');axes[0].set_yscale('log');axes[0].set_ylabel('Физическая M↓')
    for name in c.NAMES:
        axes[1].plot(x,[r['families'][name]['successes'] for r in evaluations],marker='.',label=name)
    axes[1].set_ylabel('Успехов из5');axes[1].legend(ncol=5)
    axes[2].plot([r['steps'] for r in updates],[r['critic_explained_variance'] for r in updates])
    axes[2].set(ylabel='Critic EV',xlabel='Scored middle transitions')
    for ax in axes:ax.grid(alpha=.2)
    for ext in ('png','svg'):fig.savefig(out/f'learning.{ext}',dpi=140)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=c.ROOT/'runs/five_skills/K5T01/main')
    args=p.parse_args();torch.set_num_threads(1);torch.set_flush_denormal(True)
    final=json.loads((args.run/'final.json').read_text());data=c.read_data();lower,identity=c.load_lower()
    print(json.dumps(verify(args.run,final,data,lower,identity)),flush=True)
    plots(args.run,final,data)
    hashes={str(q.relative_to(args.run)):hashlib.sha256(q.read_bytes()).hexdigest()
            for q in args.run.rglob('*') if q.is_file() and q.name!='integrity.json'}
    c.write(args.run/'integrity.json',hashes)


if __name__=='__main__':main()
