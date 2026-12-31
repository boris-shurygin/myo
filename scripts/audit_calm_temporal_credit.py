"""Describe stored on-policy discoveries and their initial conditional score.

This is not the actual minibatch PPO gradient: it uses the rollout-wide
advantage normalization before clipping, parameter updates and minibatch order.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import digamma

def audit(directory):
    summary=json.loads((directory/'summary.json').read_text())
    steps={}; rollout_rows=[]
    for path in sorted((directory/'rollouts').glob('*.npz'),key=lambda p:int(p.stem)):
        with np.load(path) as archive:
            a={key:archive[key] for key in archive.files}
        end=int(path.stem); n=len(a['observations'])
        advantages=a['advantages'].reshape(-1)
        # Same std convention as torch.std, but across the entire rollout.
        normalized=(advantages-advantages.mean())/(advantages.std(ddof=1)+1e-8)
        for i in range(n):
            action=float(a['actions'][i,0,0]); alpha=float(a['alpha'][i,0]);beta=float(a['beta'][i,0])
            p=alpha/(alpha+beta)
            derivative=(alpha+beta)*p*(1-p)*(np.log(action)-np.log1p(-action)-digamma(alpha)+digamma(beta))
            steps[end-n+i+1]=dict(action=action,base=float(a['base_mean'][i,0]),
                conditional=float(a['conditional_mean'][i,0]),probe=float(a['observations'][i,0,14]),
                value=float(a['values'][i,0]),gae_return=float(a['returns'][i,0]),
                advantage=float(advantages[i]),normalized_advantage=float(normalized[i]),
                mean_log_odds_score=float(derivative),directional_signal=float(normalized[i]*derivative))
        returns=a['returns'].reshape(-1);values=a['values'].reshape(-1)
        variance=np.var(returns)
        rollout_rows.append(dict(end_step=end,critic_explained_variance=(
            float(1-np.var(returns-values)/variance) if variance else None)))
    episodes=[]; previous=summary['initial_steps']
    for case in summary['episodes']:
        begin=previous+1;previous=case['upper_step']
        if case['task']['name']!='train_step_0.006_-0.006':continue
        # Original upper period0.1 s, onset0.4 s; inspect ten decisions.
        indices=range(begin+4,min(begin+14,previous+1))
        rows=[steps[k] for k in indices if k in steps]
        if len(rows)!=10:continue
        episodes.append(dict(end_step=previous,passed=case['passed'],in_tolerance=case['in_tolerance'],
            first_second={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}))
    groups={}
    for name,passed in (('successful',True),('unsuccessful',False)):
        rows=[e['first_second'] for e in episodes if e['passed']==passed]
        groups[name]=dict(episodes=len(rows),means=(
            {k:float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}))
    return dict(large_down=groups,episodes=episodes,critic_by_rollout=rollout_rows,
        caveat='Descriptive first-second GAE and score, not actual minibatch/clipped PPO weight update. '
               'Direction score varies base mean log-odds at fixed total Beta concentration; '
               'negative favors lower code coordinate. Normalization is rollout-wide, not actual minibatches.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=audit(args.run)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['large_down'])


if __name__=='__main__':main()
