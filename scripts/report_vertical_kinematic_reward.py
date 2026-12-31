"""Compare a reward-only study using the same fixed physical metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_panels(run):
    paths = [(0, run/'initial_evaluation.json')]
    paths.extend((int(p.stem.split('_')[1]), p) for p in sorted(run.glob('evaluation_*.json')))
    rows = {}
    for steps, path in paths:
        value = json.loads(path.read_text())
        cases = value['train']['cases']+value['validation']['cases']
        costs = []
        for case in cases:
            a = np.asarray(case['samples'])
            cost = .5*((a[:, 1]-a[:, 3])/.005)**2+.5*((a[:, 2]-a[:, 4])/.05)**2
            if case['failed'] and case['control_decisions'] % 4:
                cost[-1] = 25.
            costs.append(float((cost.sum()+25*(120-len(cost)))/120))
        rows[steps] = dict(M10=value['combined']['mean_profile_mse'], M50=float(np.mean(costs)),
            passed=value['combined']['successes'], total=len(cases),
            failures=value['combined']['failures'],
            q_rmse_mm=float(np.mean([c['q_rmse_mm'] for c in cases])),
            v_rmse_mm_s=float(np.mean([c['v_rmse_mm_s'] for c in cases])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/muscle_kinematic/speed50'))
    parser.add_argument('--control', type=Path, default=Path('runs/muscle_kinematic/error5'))
    args = parser.parse_args()
    for run in (args.control, args.run):
        assert json.loads((run/'summary.json').read_text())['final_evaluation_complete']
    control, variant = load_panels(args.control), load_panels(args.run)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    fields = ('M10', 'M50', 'q_rmse_mm', 'v_rmse_mm_s')
    labels = ('Fixed metric M10 (lower is better)', 'Weaker-speed cost M50 (lower is better)',
        'Position RMSE, mm', 'Velocity RMSE, mm/s')
    for rows, label in ((control, 'MKE1: reward speed10'), (variant, 'MKR1: reward speed50')):
        steps = sorted(rows)
        for ax, field in zip(axes.flat, fields):
            ax.plot(np.asarray(steps)/1000, [rows[n][field] for n in steps], label=label)
    for ax, label in zip(axes.flat, labels):
        ax.set_ylabel(label)
        ax.set_xlabel('5ms excitation decisions, thousands')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0, 0].set_yscale('log')
    axes[0, 1].set_yscale('log')
    fig.suptitle('Same inputs, physics, initial weights and acceptance; one training seed')
    for extension in ('png', 'svg'):
        fig.savefig(args.run/f'reward_comparison.{extension}', dpi=150)
    plt.close(fig)
    common = [dict(steps=n, control=control[n], variant=variant[n]) for n in sorted(control.keys() & variant.keys())]
    (args.run/'common_counter_comparison.json').write_text(json.dumps(common, indent=2)+'\n')
    print(json.dumps(common[-1]))


if __name__ == '__main__':
    main()
