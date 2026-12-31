"""Physical reference/skill plots and honest best/last CALM comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('runs/servo_skills/calm1'))
    args=p.parse_args();run=args.run
    rows=[json.loads(s) for s in (run/'evaluations.jsonl').read_text().splitlines()]
    x=np.array([r['steps'] for r in rows])
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,key,label in zip(axes.flat,('mean_profile_mse','successes','q_rmse_mm','v_rmse_mm_s'),
            ('Physical M (lower is better)','Passed dev cases','q RMSE, mm','v RMSE, mm/s')):
        ax.plot(x,[r[key] for r in rows]);ax.set_ylabel(label);ax.set_xlabel('Middle20ms decisions');ax.grid(alpha=.25)
    fig.suptitle('CALM over frozen5ms learned muscle servo')
    for ext in ('png','svg'):fig.savefig(run/f'learning.{ext}',dpi=150)
    plt.close(fig)
    updates=[json.loads(s) for s in (run/'updates.jsonl').read_text().splitlines()]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].plot(x,[np.mean([np.mean(np.asarray(case['samples'])[:,-1])
        for case in row['cases']]) for row in rows],label='Raw dev style reward')
    axes[0].set_ylabel('Reward [0,1]');axes[0].set_xlabel('Middle20ms decisions')
    for key,label in (('real_accuracy','D real accuracy'),('wrong_accuracy','D wrong-code accuracy'),('margin','D reward margin')):
        axes[1].plot([r['steps'] for r in updates],
            [r['discriminator'][key] for r in updates],label=label)
    axes[1].set_xlabel('Middle20ms decisions')
    for ax in axes:ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Raw physical-rollout reward vs train-only D QA (different panels)')
    for ext in ('png','svg'):fig.savefig(run/f'reward.{ext}',dpi=150)
    plt.close(fig)
    panel=json.loads((run/'best_validation.json').read_text())
    families=list(dict.fromkeys(r['family'] for r in panel['cases']))
    fig,axes=plt.subplots(len(families),2,figsize=(12,3*len(families)),layout='constrained',squeeze=False)
    for i,family in enumerate(families):
        for r in panel['cases']:
            if r['family']!=family:continue
            a=np.asarray(r['samples']);t=np.arange(1,len(a)+1)*.02
            color='C0' if r['start_frame']==0 else 'C2'
            for j,(actual,target) in enumerate(((1,3),(2,4))):
                axes[i,j].plot(t,a[:,actual]*1000,color=color,label=f'actual start{r["start_frame"]}')
                axes[i,j].plot(t,a[:,target]*1000,color=color,linestyle='--',label=f'reference start{r["start_frame"]}')
        axes[i,0].set_ylabel(f'{family}\nq, mm');axes[i,1].set_ylabel('v, mm/s')
        for ax in axes[i]:ax.set_xlabel('Episode time, s');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8);axes[0,1].legend(fontsize=8)
    fig.suptitle(f'CALM best at {panel["steps"]}: physical trajectories vs native references')
    for ext in ('png','svg'):fig.savefig(run/f'trajectories.{ext}',dpi=150)
    plt.close(fig)
    comparison=[]
    for name in ('best','last'):
        file=run/f'{name}_evaluation.json'
        if not file.exists():continue
        data=json.loads(file.read_text())
        for split in ('train','validation','test'):
            r=data[split];row=dict(checkpoint=name,split=split,**{k:r[k] for k in (
                'steps','successes','total','failures','mean_profile_mse','q_rmse_mm','v_rmse_mm_s')})
            if 'sampled_'+split in data:
                s=data['sampled_'+split];row.update(sampled_successes=s['successes'],sampled_total=s['total'],
                    sampled_M=s['mean_profile_mse'],sampled_failures=s['failures'])
            comparison.append(row)
    (run/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    print(json.dumps(comparison,indent=2))


if __name__=='__main__':main()
