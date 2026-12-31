"""Plot the registered q/v servo study without changing or selecting weights."""
import json
from pathlib import Path
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('runs/muscle_kinematic/fresh5'))
    run=p.parse_args().run
    study=json.loads((run/'summary.json').read_text())
    rows=[(0,json.loads((run/'initial_evaluation.json').read_text()))]
    for path in sorted(run.glob('evaluation_*.json')):
        d=json.loads(path.read_text());rows.append((int(path.stem.split('_')[1]),d))
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for split,label in (('train','train24'),('validation','dev8')):
        axes[0].plot([n for n,_ in rows],[d[split]['mean_profile_mse'] for _,d in rows],label=label)
        axes[1].plot([n for n,_ in rows],[d[split]['successes']/d[split]['total'] for _,d in rows],label=label)
    for ax in axes:ax.grid(alpha=.25);ax.legend();ax.set_xlabel('5ms excitation decisions')
    axes[0].set_ylabel('q/v M (lower is better)');axes[1].set_ylabel('Passed fraction')
    fig.suptitle('Small q/v muscle servo: same full mechanics and 5ms feedback')
    for ext in ('png','svg'):fig.savefig(run/f'learning.{ext}',dpi=150)
    plt.close(fig)
    comparison=[]
    for label in ('best','last'):
        path=run/f'{label}_evaluation.json'
        if not path.exists():continue
        data=json.loads(path.read_text())
        for split,v in data.items():
            comparison.append(dict(checkpoint=label,split=split,**{k:v[k] for k in (
                'successes','total','failures','mean_profile_mse','q_rmse_mm','v_rmse_mm_s')}))
        if label!='best':continue
        # Largest-amplitude train version2 plus the held-out test families.
        for split in ('train','test'):
            cases=[c for c in data[split]['cases'] if split=='test' or c['name'].endswith('_2')]
            fig,axes=plt.subplots(4,2,figsize=(11,11),layout='constrained')
            for i,family in enumerate(('hold','smooth_transfer','sine','asymmetric')):
                for case in cases:
                    if case['family']!=family:continue
                    a=np.asarray(case['samples']);t=np.arange(1,len(a)+1)*.02
                    color='C0' if case['start_frame']==0 else 'C2'
                    for j,(actual,target) in enumerate(((1,3),(2,4))):
                        axes[i,j].plot(t,a[:,actual]*1000,color=color,label=f'actual start{case["start_frame"]}')
                        axes[i,j].plot(t,a[:,target]*1000,color=color,ls='--',label=f'target start{case["start_frame"]}')
                axes[i,0].set_ylabel(f'{family}\nq, mm');axes[i,1].set_ylabel('v, mm/s')
                for ax in axes[i]:ax.grid(alpha=.25);ax.set_xlabel('Episode time, s')
            axes[0,0].legend(fontsize=8);axes[0,1].legend(fontsize=8)
            fig.suptitle(f'Best q/v servo at {study["best_steps"]}: {split}')
            for ext in ('png','svg'):fig.savefig(run/f'{split}_trajectories.{ext}',dpi=150)
            plt.close(fig)
    (run/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    print(json.dumps(comparison))


if __name__=='__main__':main()
