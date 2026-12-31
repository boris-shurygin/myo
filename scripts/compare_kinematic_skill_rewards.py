"""Compare common physical metrics for KSC1 D reward and its direct control."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo.vertical_kinematic_skills import ROOT


def main():
    root = ROOT/'runs/kinematic_skills'
    runs = {'D reward': root/'calm1', 'Direct q/v reward': root/'direct1'}
    curves = {name: [json.loads(line) for line in (run/'evaluations.jsonl').read_text().splitlines()]
              for name, run in runs.items()}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, metric, label in zip(axes.flat, ('mean_profile_mse', 'q_rmse_mm', 'v_rmse_mm_s', 'successes'),
                                  ('Validation M (5 mm / 10 mm_s)', 'Position RMSE, mm',
                                   'Velocity RMSE, mm/s', 'Validation cases passed / 8')):
        for name, rows in curves.items():
            ax.plot([row['steps'] for row in rows], [row[metric] for row in rows], label=name)
        ax.set(xlabel='Middle decisions (20 ms)', ylabel=label)
        ax.grid(alpha=.25)
    axes[0, 0].legend()
    out = root/'direct1'
    for suffix in ('png', 'svg'):
        fig.savefig(out/f'reward_comparison.{suffix}', dpi=160)
    plt.close(fig)
    common = set.intersection(*(set(row['steps'] for row in rows) for rows in curves.values()))
    metrics = ('steps', 'mean_profile_mse', 'q_rmse_mm', 'v_rmse_mm_s', 'successes', 'total', 'failures')
    comparison = {name: [{key: row[key] for key in metrics} for row in rows if row['steps'] in common]
                  for name, rows in curves.items()}
    finals = {name: {selected: json.loads((run/f'{selected}_evaluation.json').read_text())
                    for selected in ('best', 'last')} for name, run in runs.items()}
    direct = finals['Direct q/v reward']['best']['validation']
    control = finals['D reward']['best']['validation']
    families = list(dict.fromkeys(row['family'] for row in direct['cases']))
    fig, axes = plt.subplots(len(families), 2, figsize=(12, 3*len(families)), constrained_layout=True)
    for i, family in enumerate(families):
        row = next(row for row in direct['cases'] if row['family'] == family and row['start_frame'] == 0)
        old = next(case for case in control['cases'] if case['name'] == row['name'] and case['start_frame'] == 0)
        a, b = np.asarray(row['samples']), np.asarray(old['samples'])
        for j, (actual, reference, label) in enumerate(((1, 3, 'q, mm'), (2, 4, 'v, mm/s'))):
            ax = axes[i, j]
            ax.plot(np.arange(1, len(a)+1)*.02, 1000*a[:, reference], 'k--', label='Reference')
            ax.plot(np.arange(1, len(b)+1)*.02, 1000*b[:, actual], label='D reward best')
            ax.plot(np.arange(1, len(a)+1)*.02, 1000*a[:, actual], label='Direct reward best')
            ax.set(title=family, xlabel='Time, s', ylabel=label)
            ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out/'trajectory_comparison.png', dpi=160)
    plt.close(fig)
    compact = lambda panel: {k: v for k, v in panel.items() if k != 'cases'}
    report = dict(common_counter_comparison=comparison,
        finals={name: {selected: {split: compact(panel) for split, panel in panels.items()}
                       for selected, panels in checkpoints.items()} for name, checkpoints in finals.items()})
    holds = []
    for label, checkpoints in finals.items():
        for split in ('train', 'validation', 'test'):
            for case in checkpoints['best'][split]['cases']:
                if case['family'] != 'hold' or case['start_frame'] != 0:
                    continue
                trace = np.asarray(case['samples'])
                holds.append(dict(reward=label, name=case['name'], split=split, passed=case['passed'],
                    reference_q_mm=float(trace[:, 3].mean()*1000),
                    first_task=(trace[0, 5:7]*1000).tolist(),
                    steady_task=(trace[-50:, 5:7].mean(0)*1000).tolist(),
                    steady_actual=(trace[-50:, 1:3].mean(0)*1000).tolist(),
                    q_rmse_mm=case['q_rmse_mm'], v_rmse_mm_s=case['v_rmse_mm_s']))
    report['best_hold_commands'] = holds
    raw_direct = {}
    for selected, panels in finals['Direct q/v reward'].items():
        raw_direct[selected] = {}
        for split in ('train', 'validation', 'test'):
            rewards = []
            for case in panels[split]['cases']:
                trace = np.asarray(case['samples'])
                error = trace[:, 1:3]-trace[:, 3:5]
                reward = 1-np.minimum(.5*(error[:, 0]/.005)**2+.5*(error[:, 1]/.05)**2, 25.)
                if case['failed']:
                    reward[-1] -= 10
                rewards.append(float(reward.mean()))
            raw_direct[selected][split] = float(np.mean(rewards))
    report['raw_direct_tracking_reward'] = raw_direct
    (out/'reward_comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
