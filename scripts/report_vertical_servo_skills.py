"""Summarize skill-servo ASE without assigning random codes to specific clips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo.vertical_servo_skills import ServoDataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('runs/servo_skills/ase1'))
    args = p.parse_args()
    run = args.run
    rows = [json.loads(x) for x in (run/'evaluations.jsonl').read_text().splitlines()]
    x = np.array([r['steps'] for r in rows])
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    axes[0,0].plot(x,[r['metric'] for r in rows]); axes[0,0].set_ylabel('M (lower is better)')
    for key in ('precision','coverage'):
        axes[0,1].plot(x,[r[key] for r in rows],label=key)
    axes[0,1].axhline(.8,color='gray',linestyle='--'); axes[0,1].legend()
    for k in ('up','down','hold'):
        axes[1,0].plot(x,[int(r['directions'][k]) for r in rows],label=k)
    axes[1,0].set_ylabel('Repertoire exists (0/1)'); axes[1,0].legend()
    axes[1,1].plot(x,[1000*r['center_displacement_std_m'] for r in rows])
    axes[1,1].set_ylabel('Code displacement SD, mm')
    for ax in axes.flat:
        ax.set_xlabel('Middle decisions (20 ms)'); ax.grid(alpha=.25)
    fig.suptitle('Skill policy over frozen 5 ms muscle servo')
    for ext in ('png','svg'):
        fig.savefig(run/f'learning.{ext}',dpi=150)
    plt.close(fig)
    dataset = ServoDataset()
    best = json.loads((run/'best_validation.json').read_text())
    traces = np.array(best['traces_qv'])
    n = len(best['codes']); center = traces[n:2*n]
    displacements = np.array(best['displacements_m'])[n:2*n]
    choices = [('max delta',int(displacements.argmax())),('min delta',int(displacements.argmin())),
               ('nearest zero delta',int(abs(displacements).argmin()))]
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for clip in dataset.records['train']:
        qv = clip['pairs']
        axes[0,0].plot(np.arange(len(qv))*.02,qv[:,0]*1000,color='gray',alpha=.3)
        axes[1,0].plot(np.arange(len(qv))*.02,qv[:,1]*1000,color='gray',alpha=.3)
    seen = set()
    for name,i in choices:
        if i in seen: continue
        seen.add(i)
        label = f'code {i}: delta {displacements[i]*1000:+.1f} mm ({name})'
        axes[0,1].plot(np.arange(1,51)*.02,center[i,:,0]*1000,label=label)
        axes[1,1].plot(np.arange(1,51)*.02,center[i,:,1]*1000,label=label)
    axes[0,0].set_title('Recorded physical reference bank (12 clips)')
    axes[0,1].set_title(f'Best: examples of random codes from q=0, step {best["steps"]}')
    for ax in axes[0]: ax.set_ylabel('q, mm')
    for ax in axes[1]: ax.set_ylabel('v, mm/s')
    for ax in axes.flat:
        ax.set_xlabel('Time, s'); ax.grid(alpha=.25)
    axes[0,1].legend(); axes[1,1].legend()
    fig.suptitle('ASE repertoire: no fixed code-to-reference assignment')
    for ext in ('png','svg'):
        fig.savefig(run/f'repertoire.{ext}',dpi=150)
    plt.close(fig)
    table = []
    for name in ('best','last'):
        file = run/f'{name}_evaluation.json'
        if not file.exists(): continue
        data = json.loads(file.read_text())
        for split in ('validation','test'):
            r = data[split]
            noisy = data['sampled_'+split]
            table.append(dict(checkpoint=name,split=split,steps=r['steps'],M=r['metric'],
                precision=r['precision'],coverage=r['coverage'],directions=r['directions'],
                failures=r['failures'],success=r['success'],
                sampled_M=float(np.mean([v['metric'] for v in noisy])),
                sampled_successes=sum(v['success'] for v in noisy),
                sampled_failure_cases=sum(v['failures'] for v in noisy)))
    (run/'comparison.json').write_text(json.dumps(table,indent=2)+'\n')
    print(json.dumps(table,indent=2))


if __name__ == '__main__':
    main()
