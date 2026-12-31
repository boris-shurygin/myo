"""Summarize full-bank continuation against its unchanged last204800 parent."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo.vertical_kinematic_skills_full_bank import ROOT, combine_panels


def main():
    root = ROOT/'runs/kinematic_skills'
    run = root/'fullbank1'
    variants = {'Parent last204800': json.loads((root/'direct1/last_evaluation.json').read_text())}
    for selected in ('best', 'last'):
        variants[selected] = json.loads((run/f'{selected}_evaluation.json').read_text())
    compact = lambda row: {k: v for k, v in row.items() if k != 'cases'}
    tables, families, holds = {}, [], []
    for label, panels in variants.items():
        combined = combine_panels(panels['train'], panels['validation'])
        tables[label] = {split: compact(panel) for split, panel in panels.items()}
        tables[label]['train_validation'] = compact(combined)
        for split in ('train', 'validation', 'test'):
            for family in dict.fromkeys(case['family'] for case in panels[split]['cases']):
                rows = [case for case in panels[split]['cases'] if case['family'] == family]
                families.append(dict(model=label, split=split, family=family,
                    successes=sum(case['passed'] for case in rows), total=len(rows),
                    M=float(np.mean([case['M'] for case in rows])),
                    q_rmse_mm=float(np.mean([case['q_rmse_mm'] for case in rows])),
                    v_rmse_mm_s=float(np.mean([case['v_rmse_mm_s'] for case in rows]))))
            for case in panels[split]['cases']:
                if case['family'] == 'hold' and case['start_frame'] == 0:
                    trace = np.asarray(case['samples'])
                    holds.append(dict(model=label, split=split, name=case['name'], passed=case['passed'],
                        reference_q_mm=float(trace[:, 3].mean()*1000),
                        final_q_mm=float(trace[-1, 1]*1000),
                        steady_task=(trace[-50:, 5:7].mean(0)*1000).tolist(), M=case['M']))
    controls = [json.loads(row) for row in (run/'evaluations.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    for split in ('train', 'validation'):
        axes[0].plot([p['steps'] for p in controls],
                     [p['components'][split]['mean_profile_mse'] for p in controls], label=split)
        axes[1].plot([p['steps'] for p in controls],
                     [p['components'][split]['successes']/p['components'][split]['total'] for p in controls], label=split)
    axes[0].plot([p['steps'] for p in controls], [p['mean_profile_mse'] for p in controls], label='macro32')
    for ax, label in zip(axes, ('Physical M', 'Fraction passed')):
        ax.set(xlabel='Cumulative middle decisions', ylabel=label)
        ax.legend()
        ax.grid(alpha=.25)
    fig.savefig(run/'full_bank_learning.png', dpi=160)
    plt.close(fig)
    chosen = [case for case in variants['best']['train']['cases'] if case['start_frame'] == 0]
    # All three train holds and one example of each moving family.
    rows = [case for case in chosen if case['family'] == 'hold']
    for family in ('smooth_transfer', 'sine', 'asymmetric'):
        rows.append(next(case for case in chosen if case['family'] == family))
    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 2.5*len(rows)), constrained_layout=True)
    for i, row in enumerate(rows):
        ref = np.asarray(row['samples'])
        for j, (actual, reference, label) in enumerate(((1, 3, 'q, mm'), (2, 4, 'v, mm/s'))):
            ax = axes[i, j]
            ax.plot(np.arange(1, len(ref)+1)*.02, ref[:, reference]*1000, 'k--', label='Reference')
            for name in ('Parent last204800', 'last'):
                case = next(c for c in variants[name]['train']['cases']
                            if c['name'] == row['name'] and c['start_frame'] == 0)
                trace = np.asarray(case['samples'])
                ax.plot(np.arange(1, len(trace)+1)*.02, trace[:, actual]*1000, label=name)
            ax.set(title=row['name'], xlabel='Time, s', ylabel=label)
            ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(run/'train_parent_comparison.png', dpi=150)
    plt.close(fig)
    result = dict(finals=tables, per_family=families, hold_commands=holds)
    (run/'full_bank_comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
