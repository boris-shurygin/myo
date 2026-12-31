"""Summarize MFA01 diagnostics without changing any source checkpoint."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import motion_similarity_fresh as c
from myo import motion_similarity as s
import torch
from myo.vertical_calm_value import critic_parameter
from scripts.audit_motion_similarity_critic import weights, delta

OUT=c.ROOT/'runs/motion_similarity_fresh_audit/MFA01'


def main():
    torch.set_num_threads(1)
    d=json.loads((OUT/'offline.json').read_text());curves=np.load(OUT/'speed_curve.npz')
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for k,name in enumerate(s.NAMES):
        rows=[r for r in d['trajectories'] if r['origin']=='MF01' and r['skill']==k]
        steps=sorted({r['steps'] for r in rows})
        scores=[np.mean([r['S'] for r in rows if r['steps']==n]) for n in steps]
        errors=[np.mean([r['v_rmse_mm_s'] for r in rows if r['steps']==n]) for n in steps]
        ax=axes.flat[k];ax.plot(np.array(steps)/1000,errors,color='C0',label='Physical velocity RMSE')
        other=ax.twinx();other.plot(np.array(steps)/1000,scores,color='C1',label='S, steady history')
        ax.set(title=name,xlabel='Middle decisions, thousands',ylabel='RMSE, mm/s')
        other.set(ylim=(0,1.02),ylabel='S');ax.grid(alpha=.2)
    ax=axes.flat[5]
    for k,name in enumerate(s.NAMES):ax.plot(curves['speeds_mm_s'],curves['scores'][:,k],label=name)
    ax.set(title='Kinematically consistent constant speeds',xlabel='Performed speed, mm/s',ylabel='S',ylim=(0,1.02))
    ax.grid(alpha=.2);ax.legend()
    for ext in ('png','svg'):fig.savefig(OUT/f'reward_audit.{ext}',dpi=150)
    plt.close(fig)
    result=dict(offline=d['summary'])
    for mode in ('short','long'):
        path=OUT/f'{mode}.json'
        if not path.exists():continue
        data=json.loads(path.read_text());summary={}
        for tag in ('best','last'):
            for k,name in enumerate(s.NAMES):
                rows=[p for p in data['pairs'] if p['checkpoint']==tag and p['skill']==k]
                if not rows:continue
                physical=[p for p in rows if abs(p['physical_improvement'])>=.02]
                tail=(220*.99**1200) if mode=='long' else 1e-4
                significant=[p for p in rows if abs(p['return_S'])>tail and abs(p['GAE30'])>1e-4]
                summary[f'{tag}/{name}']=dict(physical_pairs=len(physical),
                    S_vs_physical_correct=sum(p['return30']*p['physical_improvement']>0 for p in physical),
                    GAE_vs_physical_correct=sum(p['GAE30']*p['physical_improvement']>0 for p in physical),
                    significant_return_pairs=len(significant),
                    GAE_vs_return_correct=sum(p['GAE30']*p['return_S']>0 for p in significant),
                    GAE_vs_return_inverted=sum(p['GAE30']*p['return_S']<0 for p in significant))
        result[mode]=dict(summary=data['summary'],orders=summary)
        lambdas={}
        for tag in ('best','last'):
            for lam in (.9,.95,.98,1.):
                correct=total=0
                for r in data['cases']:
                    if r['checkpoint']!=tag or not r['variant'].startswith('v'):continue
                    base=next(x for x in data['cases'] if all(x[key]==r[key] for key in
                        ('checkpoint','skill','context','prefix','seed')) and x['variant']=='mean')
                    def gae(case):
                        trace=np.asarray(case['trace'])[:30]
                        return float(((.99*lam)**np.arange(len(trace)))@
                                     (trace[:,0]+.99*trace[:,2]-trace[:,1]))
                    gap=r['return_S']-base['return_S'];adv=gae(r)-gae(base)
                    threshold=220*.99**1200 if mode=='long' else 1e-4
                    if abs(gap)>threshold and abs(adv)>1e-4:
                        total+=1;correct+=int(gap*adv>0)
                lambdas[f'{tag}/lambda{lam}']=dict(correct=correct,total=total)
        result[mode]['lambda_recomputation']=lambdas
        if mode=='long':
            calibration={}
            for tag in ('best','last'):
                for k in (3,2):
                    rows=[r for r in data['cases'] if r['checkpoint']==tag and r['skill']==k]
                    errors=[r['Vnext']-r['continuation_return'] for r in rows]
                    calibration[f'{tag}/{s.NAMES[k]}']=dict(
                        sampled_continuation_bias=float(np.mean(errors)),
                        sampled_continuation_RMSE=float(np.sqrt(np.mean(np.square(errors)))))
            result[mode]['calibration']=calibration
            fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
            for row,tag in enumerate(('best','last')):
                for col,k in enumerate((3,2)):
                    ax=axes[row,col];pairs=[p for p in data['pairs'] if p['checkpoint']==tag and p['skill']==k]
                    for j,p in enumerate(pairs):
                        xs=np.arange(3)+j*4
                        ax.bar(xs,[p['return_S'],p['reward_part'],p['GAE30']],color=['C0','C2','C3'])
                    ax.axhline(0,color='k',linewidth=.6)
                    ax.set(title=f'{tag}: {s.NAMES[k]}',ylabel='Difference from mean-action branch',
                           xticks=np.arange(len(pairs))*4+1,
                           xticklabels=[f"{p['seed']} {p['variant']}" for p in pairs])
                    ax.tick_params(axis='x',labelrotation=50);ax.grid(axis='y',alpha=.2)
            fig.suptitle('Blue: real 24s return gap; green: reward-only GAE gap; red: actual GAE gap')
            for ext in ('png','svg'):fig.savefig(OUT/f'credit_assignment.{ext}',dpi=150)
            plt.close(fig)
            fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
            for row,tag in enumerate(('best','last')):
                for col,k in enumerate((3,2)):
                    ax=axes[row,col]
                    rows=[r for r in data['cases'] if r['checkpoint']==tag and r['skill']==k and r['seed']==9001]
                    base=next(r for r in rows if r['variant']=='mean')
                    for r in rows:
                        if r['variant']=='mean':continue
                        gap=np.cumsum(.99**np.arange(1200)*(np.array(r['trace'])[:,0]-np.array(base['trace'])[:,0]))
                        ax.plot(np.arange(1,1201)*.02,gap,label=r['variant'])
                        ax.scatter([.6],[r['GAE30']-base['GAE30']],marker='x',s=70)
                    ax.axhline(0,color='k',linewidth=.6);ax.axvline(.6,color='grey',linestyle=':')
                    ax.set(title=f'{tag}: {s.NAMES[k]}',xlabel='Continuation, seconds',
                           ylabel='Real cumulative discounted reward gap',xlim=(0,8))
                    ax.grid(alpha=.2);ax.legend()
            fig.suptitle('Lines: physical reward; crosses at 0.6s: GAE30 signal (seed9001)')
            for ext in ('png','svg'):fig.savefig(OUT/f'horizon_audit.{ext}',dpi=150)
            plt.close(fig)
    s.write(OUT/'analysis.json',result)
    states={tag:weights(c.OUT/f'{tag}.zip') for tag in ('initial','best','last')}
    critic={tag:delta(states['initial'],states[tag]) for tag in ('best','last')}
    lower,identity=c.native.load_lower();model,env,_=c.load(c.OUT/'last.zip',lower,identity)
    optimized={id(p) for g in model.policy.optimizer.param_groups for p in g['params']}
    params=[(n,p) for n,p in model.policy.named_parameters() if critic_parameter(n)]
    critic['runtime']=[dict(name=n,trainable=p.requires_grad,optimized=id(p) in optimized,
        updates=float(model.policy.optimizer.state[p]['step'])) for n,p in params]
    with np.load(c.OUT/'rollout_0319488.npz') as data:
        obs=torch.as_tensor(data['observations'][:128]);target=torch.as_tensor(data['returns'][:128]).flatten()
    model.policy.optimizer.zero_grad(set_to_none=True)
    loss=.5*((model.policy.predict_values(obs).flatten()-target)/model.policy.value_net.scale).square().mean()
    loss.backward()
    critic['critic_gradients']={n:float(p.grad.norm()) for n,p in params}
    assert all(r['trainable'] and r['optimized'] and r['updates']>0 for r in critic['runtime'])
    assert all(x>0 for x in critic['critic_gradients'].values())
    critic['optimizer_updates']=0;s.write(OUT/'critic_trainability.json',critic);env.close()
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
