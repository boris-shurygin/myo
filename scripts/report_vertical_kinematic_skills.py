"""Plot the recorded KSC1 physical evaluations without changing policies."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'runs/kinematic_skills/calm1')
    args = parser.parse_args()
    run = args.run.resolve()
    summary = read(run/'summary.json')
    if not summary['final_evaluation_complete']:
        raise ValueError('Wait for complete final evaluations')
    protocol = read(run/'protocol.json')
    for relative, expected in protocol['contract']['sources'].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Source changed: {relative}')
    evaluations = [json.loads(line) for line in (run/'evaluations.jsonl').read_text().splitlines()]
    updates = [json.loads(line) for line in (run/'updates.jsonl').read_text().splitlines()]
    final = {name: read(run/f'{name}_evaluation.json') for name in ('best', 'last')}
    checked_cases = 0
    for panels in final.values():
        for split in ('train', 'validation', 'test'):
            for case in panels[split]['cases']:
                trace = np.asarray(case['samples'])
                q, v = np.sqrt(np.mean((trace[:, 1:3]-trace[:, 3:5])**2, axis=0))
                cost = .5*(q/.005)**2+.5*(v/.01)**2
                if case['failed']:
                    cost += 100*(120-len(trace))/120
                np.testing.assert_allclose([1000*q, 1000*v, cost],
                                           [case['q_rmse_mm'], case['v_rmse_mm_s'], case['M']],
                                           rtol=0, atol=1e-12)
                checked_cases += 1
    best = min(evaluations, key=lambda row: (row['failures'], row['mean_profile_mse']))
    if best['steps'] != summary['study']['best_steps']:
        raise ValueError('Best selection disagrees with evaluation history')
    plots = run/'plots'
    plots.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    steps = [row['steps'] for row in evaluations]
    scope = 'Train+validation' if evaluations[0]['split'] == 'train_validation' else 'Validation'
    count = evaluations[0]['total']
    for ax, key, label in zip(axes.flat, ('mean_profile_mse', 'q_rmse_mm', 'v_rmse_mm_s', 'successes'),
                              (f'{scope} M (lower is better)', 'Position RMSE, mm',
                               'Velocity RMSE, mm/s', f'{scope} cases passed / {count}')):
        ax.plot(steps, [row[key] for row in evaluations], marker='.', label='Mean policy')
        ax.axvline(best['steps'], color='gray', ls=':', label='Selected best')
        ax.set(xlabel='Middle decisions (20 ms)', ylabel=label)
        ax.grid(alpha=.25)
    axes.flat[0].legend()
    fig.savefig(plots/'learning.png', dpi=160)
    fig.savefig(plots/'learning.svg')
    plt.close(fig)
    for split in ('validation', 'test'):
        rows = final['best'][split]['cases']
        last = {(row['name'], row['start_frame']): row for row in final['last'][split]['cases']}
        fig, axes = plt.subplots(len(rows), 2, figsize=(12, 2.4*len(rows)), constrained_layout=True)
        for i, row in enumerate(rows):
            trace = np.asarray(row['samples'])
            other = np.asarray(last[(row['name'], row['start_frame'])]['samples'])
            for col, actual, reference, label in ((0, 1, 3, 'q, mm'), (1, 2, 4, 'v, mm/s')):
                ax = axes[i, col]
                t = trace[:, 0]-trace[0, 0]+.02
                ax.plot(t, trace[:, reference]*1000, color='black', ls='--', label='Reference')
                ax.plot(t, trace[:, actual]*1000, label='Best')
                ax.plot(other[:, 0]-other[0, 0]+.02, other[:, actual]*1000, alpha=.7, label='Last')
                ax.set(xlabel='Time, s', ylabel=label,
                       title=f"{row['name']} start={row['start_frame']} | best {'PASS' if row['passed'] else 'FAIL'}")
                ax.grid(alpha=.25)
        axes[0, 0].legend(ncol=3)
        fig.savefig(plots/f'{split}_trajectories.png', dpi=140)
        fig.savefig(plots/f'{split}_trajectories.svg')
        plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    motor = [row for row in updates if not row.get('bootstrap_only')]
    for key in ('real_accuracy', 'wrong_accuracy', 'real_reward', 'margin'):
        axes[0].plot([r['steps'] for r in updates], [r['discriminator'][key] for r in updates], label=key)
    axes[1].plot(steps, [float(np.mean([np.mean(np.asarray(case['samples'])[:, -1])
                                       for case in row['cases']])) for row in evaluations],
                 label=f'Raw {scope} D reward')
    axes[1].plot([r['steps'] for r in motor], [r['critic_explained_variance'] for r in motor],
                 label='Critic explained variance (train)')
    for ax in axes:
        ax.set_xlabel('Middle decisions (20 ms)')
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(plots/'training_signals.png', dpi=160)
    plt.close(fig)
    compact = lambda row: {k: v for k, v in row.items() if k != 'cases'}
    report = dict(source_contract_unchanged=True, best_selection_replayed=True,
                  independent_metric_cases=checked_cases,
                  summary=summary, initial=compact(evaluations[0]),
                  final={name: {split: compact(panel) for split, panel in panels.items()}
                         for name, panels in final.items()},
                  bootstrap=updates[0].get('physical_reward_audit'))
    (run/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
