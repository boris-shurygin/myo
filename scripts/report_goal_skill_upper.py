"""Posthoc coordinate/reference and skill-choice plots for the three-level upper."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import goal_skill_upper as u


def live():
    out=u.OUT;progress=json.loads((out/'progress.json').read_text())
    panels=[json.loads(line) for line in (out/'evaluations.jsonl').read_text().splitlines()]
    selected=next(p for p in panels if p['steps']==progress['best_steps'])
    heuristic=json.loads((out.parent/'preflight03/heuristic.json').read_text())['train']['cases']
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,name,title in zip(axes,('train_hold_-0.006','train_step_-0.006_0.006'),
                            ('Удержание −6 мм','Переход −6 → +6 мм')):
        c=next(c for c in selected['cases'] if c['task']['name']==name)
        h=next(c for c in heuristic if c['task']['name']==name)
        a,b=np.asarray(c['samples']),np.asarray(h['samples'])
        ax.plot(a[:,0]*1000,a[:,1]*1000,label='PPO best',linewidth=2)
        ax.plot(b[:,0]*1000,b[:,1]*1000,':',label='Эвристика выбора навыка',linewidth=1.8)
        ax.plot(a[:,0]*1000,a[:,3]*1000,'--',color='black',label='Заданная цель',linewidth=1.5)
        ax.set(title=title,xlabel='Время задачи, мс',ylabel='Координата, мм');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle(f"Промежуточный GSU01: best {selected['steps']}, {selected['successes']}/16; нижние сети одинаковы")
    for ext in ('png','svg'):fig.savefig(out/f'progress_best_positions.{ext}',dpi=150)
    plt.close(fig)
    print(json.dumps(dict(steps=selected['steps'],successes=selected['successes'],simulations=0)))


def probe():
    import torch
    torch.set_num_threads(1)
    out=u.OUT;meta=json.loads((out/'best.zip.metadata.json').read_text())
    if u.similarity.sha(out/'best.zip')!=meta['sha']:raise ValueError('Best changed during probe')
    model=u.UpperPPO.load(out/'best.zip',device='cpu');model.policy.epsilon=model.exploration_epsilon
    panels=[json.loads(line) for line in (out/'evaluations.jsonl').read_text().splitlines()]
    selected=next(p for p in panels if p['steps']==meta['steps']);rows=[];checked=0
    with torch.no_grad():
        for case in selected['cases']:
            a=np.asarray(case['samples']);task=u.Task(**case['task'])
            for i in range(19,len(a)-1,5):
                t=a[i,0];now=np.array(task.reference(t));future=np.array(task.reference(t+.1))
                x=np.r_[(a[[i,i-5,i-10],1:3].astype(np.float32)/[.05,.1]).ravel(),
                    now/[.05,.1],future/[.05,.1],(now-a[i,1:3])/[.05,.1],
                    np.eye(5)[int(a[i,5])],6-t].astype(np.float32)
                xx=torch.tensor(x[None]);latent=model.policy.mlp_extractor.forward_actor(xx)
                raw=model.policy.action_net(latent).softmax(-1)[0].numpy()
                probs=model.policy.get_distribution(xx).distribution.probs[0].numpy()
                assert int(probs.argmax())==int(a[i+1,5]),(case['task']['name'],t)
                checked+=1
                if task.name=='train_hold_0.006' and round(t*100)%100==0:
                    responsibility=(1-model.exploration_epsilon)*raw/probs
                    rows.append(dict(time_s=t,q_mm=float(a[i,1]*1000),error_mm=float((now[0]-a[i,1])*1000),
                        softmax=raw.tolist(),sampling_probabilities=probs.tolist(),
                        policy_responsibility=responsibility.tolist()))
    result=dict(checkpoint_sha=meta['sha'],steps=meta['steps'],epsilon=model.exploration_epsilon,
        reconstructed_decisions_checked=checked,simulations=0,updates=0,codes=list(u.native.NAMES),hold_plus6=rows)
    u.similarity.write(out/'actor_probe.json',result)
    print(json.dumps(result),flush=True)


def main():
    out=u.OUT;final=json.loads((out/'final.json').read_text())
    progress=json.loads((out/'progress.json').read_text())
    panels=[json.loads(line) for line in (out/'evaluations.jsonl').read_text().splitlines()]
    updates=[json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
    integrity={};frozen=None
    for tag in ('initial','best','last'):
        path=out/f'{tag}.zip';meta=json.loads(path.with_suffix('.zip.metadata.json').read_text())
        assert u.similarity.sha(path)==meta['sha'],f'{tag}: checkpoint SHA mismatch'
        for source,digest in meta['contract']['sources'].items():
            assert u.similarity.sha(u.ROOT/source)==digest,f'{tag}: changed source {source}'
        if frozen is None:frozen=meta['contract']['frozen']
        assert meta['contract']['frozen']==frozen,f'{tag}: frozen identities changed'
        integrity[tag]=dict(sha=meta['sha'],steps=meta['steps'],sources=len(meta['contract']['sources']))
    assert u.similarity.sha(u.MIDDLE)==frozen['middle_sha']==u.MIDDLE_SHA
    audit=dict(frames=0,max_cost_error=0.,max_reward_error=0.,max_goal_error=0.)
    for report in final.values():
        for split in ('train','validation','test'):
            for case in report[split]['cases']:
                a=np.asarray(case['samples']);task=u.Task(**case['task'])
                goals=np.asarray([task.reference(t) for t in a[:,0]])
                cost=((a[:,1]-goals[:,0])/.005)**2+.25*((a[:,2]-goals[:,1])/.010)**2
                reward=-np.minimum(cost,25)+.15*a[:,8]
                np.testing.assert_allclose(a[:,3:5],goals,rtol=0,atol=1e-14)
                np.testing.assert_allclose(a[:,10],cost,rtol=0,atol=1e-10)
                np.testing.assert_allclose(a[:,11],reward,rtol=0,atol=1e-10)
                audit['frames']+=len(a)
                audit['max_cost_error']=max(audit['max_cost_error'],float(abs(a[:,10]-cost).max()))
                audit['max_reward_error']=max(audit['max_reward_error'],float(abs(a[:,11]-reward).max()))
                audit['max_goal_error']=max(audit['max_goal_error'],float(abs(a[:,3:5]-goals).max()))
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    x=np.array([p['steps'] for p in panels])/1000
    axes[0].plot(x,[p['successes'] for p in panels]);axes[0].set(ylabel='Пройдено /16',ylim=(0,16.5))
    axes[1].plot(x,[p['mean_profile_mse'] for p in panels]);axes[1].set(ylabel='M, меньше лучше')
    axes[1].set_yscale('log')
    axes[2].plot(x,[np.mean([c['style'] for c in p['cases']]) for p in panels])
    axes[2].axhline(.8,color='black',linestyle=':');axes[2].set(ylabel='Средний S-style',ylim=(0,1.02))
    for ax in axes:ax.set(xlabel='Решения верхнего, тыс.');ax.grid(alpha=.25)
    for ext in ('png','svg'):fig.savefig(out/f'learning.{ext}',dpi=150)
    plt.close(fig)
    for split in ('train','validation','test'):
        for family in ('hold','step'):
            cases=[c for c in final['best'][split]['cases'] if c['task']['family']==family]
            fig,axes=plt.subplots(2,2,figsize=(11,6),constrained_layout=True)
            for ax,case in zip(axes.ravel(),cases):
                for tag,style in (('best','-'),('last',':')):
                    c=next(r for r in final[tag][split]['cases'] if r['task']['name']==case['task']['name'])
                    a=np.asarray(c['samples'])
                    ax.plot(a[:,0]*1000,a[:,1]*1000,style,
                            label=f"Система {tag}, {final[tag]['steps']}",linewidth=1.8)
                a=np.asarray(case['samples'])
                ax.plot(a[:,0]*1000,a[:,3]*1000,'--',color='black',label='Заданная цель',linewidth=1.5)
                onset=case['task']['onset_s']+1. if family=='step' else .4
                ax.axvspan(onset*1000,6000,color='green',alpha=.05)
                ax.set(title=f"{case['task']['start_m']*1000:g} → {case['task']['end_m']*1000:g} мм",
                       xlabel='Время задачи, мс',ylabel='Координата, мм')
                ax.grid(alpha=.25);ax.legend(fontsize=8)
            fig.suptitle(f"{split}: {'удержание' if family=='hold' else 'смена цели'}, три уровня")
            for ext in ('png','svg'):fig.savefig(out/f'{split}_{family}_positions.{ext}',dpi=150)
            plt.close(fig)
        cases=[c for c in final['best'][split]['cases'] if c['task']['family']=='step']
        fig,axes=plt.subplots(2,2,figsize=(11,5),constrained_layout=True)
        for ax,c in zip(axes.ravel(),cases):
            a=np.asarray(c['samples']);ax.step(a[:,0]*1000,a[:,5],where='post')
            ax.set(yticks=range(5),yticklabels=u.native.NAMES,xlabel='Время, мс',title=c['task']['name'])
            ax.grid(alpha=.25)
        fig.suptitle(f'{split}: выбор навыков верхним best, каждые100мс')
        for ext in ('png','svg'):fig.savefig(out/f'{split}_skill_choices.{ext}',dpi=150)
        plt.close(fig)
    summary=dict(progress=progress,integrity=integrity,physical_reward_audit=audit,accepted_minibatches=sum(r['accepted_steps'] for r in updates),
        KL_rejections=sum(len(r['rejected_kl']) for r in updates),
        final={tag:{split:{k:v for k,v in report[split].items() if k!='cases'}
            for split in ('train','validation','test','sampled_test')} for tag,report in final.items()},
        mean_style={tag:{split:float(np.mean([c['style'] for c in report[split]['cases']]))
            for split in ('train','validation','test')} for tag,report in final.items()},
        skill_time_fraction={tag:{split:dict(zip(u.native.NAMES,
            (np.sum([c['skill_counts'] for c in report[split]['cases']],axis=0)/
             sum(sum(c['skill_counts']) for c in report[split]['cases'])).tolist()))
            for split in ('train','validation','test')} for tag,report in final.items()},
        limitations='One seed; fresh baseline, no matched previous three-level upper; local style proxy, not human naturalness')
    u.similarity.write(out/'analysis.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='progress'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true')
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    if args.probe:probe()
    elif args.live:live()
    else:main()
