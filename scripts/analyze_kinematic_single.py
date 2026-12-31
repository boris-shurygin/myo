"""Independent physical checks and trajectory plots for KS-SINGLE-01."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_single as c

BASE = c.ROOT/'runs/kinematic_single/KS01'
RUN = BASE/'sine1'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    lower, identity = c.load_lower()
    checked, exact = 0, 0
    panels = {name:read(RUN/f'{name}_evaluation.json') for name in ('best', 'last')}
    for name, result in panels.items():
        for panel in result.values():
            for row in panel['cases']:
                a = np.asarray(row['samples'])
                qr, vr = np.sqrt(np.mean((a[:, 1:3]-a[:, 3:5])**2, axis=0))
                m = .5*(qr/.005)**2+.5*(vr/.01)**2
                if row['failed']:
                    m += 100*(120-len(a))/120
                cost = .5*((a[:, 1]-a[:, 3])/.005)**2+.5*((a[:, 2]-a[:, 4])/.05)**2
                reward = 1-np.minimum(cost, 25)
                if row['failed']:
                    reward[-1] -= 10
                np.testing.assert_allclose(a[:, 12], reward, atol=1e-10, rtol=0)
                np.testing.assert_allclose([qr*1000, vr*1000, m, cost.mean()],
                    [row['q_rmse_mm'], row['v_rmse_mm_s'], row['M'], row['C50']], atol=1e-10, rtol=0)
                span = np.ptp(a[:, 3]); moving = span >= .005
                gain = np.ptp(a[:, 1])/span if moving else None
                corr = np.corrcoef(a[:, 1], a[:, 3])[0, 1] if moving and a[:, 1].std() > 1e-12 else 0.
                passed = not row['failed'] and qr <= .005 and vr <= .01 and (not moving or (.5 <= gain <= 1.5 and corr >= .5))
                assert bool(passed) == row['passed']
                checked += 1
        model, env, _ = c.load(RUN/f'{name}.zip', lower, identity)
        replay = c.evaluate(model, env.dataset, lower, identity)
        for a, b in zip(replay['cases'], result['mean']['cases'], strict=True):
            np.testing.assert_array_equal(a['samples'], b['samples'])
            exact += 1
        env.close()
    initial = json.loads((RUN/'evaluations.jsonl').read_text().splitlines()[0])
    oracle = read(BASE/'preflight/oracle.json')
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
    for col, start in enumerate((0, 90)):
        reference = next(r for r in initial['cases'] if r['start_frame'] == start)
        a = np.asarray(reference['samples']); t = np.arange(len(a))*.02
        axes[0, col].plot(t, a[:, 3]*1000, 'k--', label='reference')
        axes[1, col].plot(t, a[:, 4]*1000, 'k--', label='reference')
        axes[0, col].plot(t, a[:, 1]*1000, label='initial')
        for name, result in panels.items():
            row = next(r for r in result['mean']['cases'] if r['start_frame'] == start)
            a = np.asarray(row['samples']); t = np.arange(len(a))*.02
            axes[0, col].plot(t, a[:, 1]*1000, label=name)
            axes[1, col].plot(t, a[:, 2]*1000, label=name)
            axes[2, col].plot(t, a[:, 5]*1000, label=name+' q*')
        row = next(r for r in oracle['cases'] if r['start_frame'] == start)
        a = np.asarray(row['samples']); t = np.arange(len(a))*.02
        axes[0, col].plot(t, a[:, 1]*1000, ':', label='reference directly to lower')
        axes[1, col].plot(t, a[:, 2]*1000, ':', label='reference directly to lower')
        axes[2, col].plot(t, a[:, 3]*1000, 'k--', label='reference q')
        for i, unit in enumerate(('Position, mm', 'Velocity, mm/s', 'Lower target, mm')):
            axes[i, col].set(xlabel='Time, s', ylabel=unit, title=f'{c.REFERENCE}, start {start}')
            axes[i, col].grid(alpha=.25); axes[i, col].legend(fontsize=8)
    fig.savefig(RUN/'trajectories.png', dpi=150); plt.close(fig)
    controls = [json.loads(line) for line in (RUN/'evaluations.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    steps = [p['steps'] for p in controls]
    axes[0].plot(steps, [p['mean_profile_mse'] for p in controls], marker='.')
    axes[1].plot(steps, [p['successes'] for p in controls], marker='.')
    for ax, label in zip(axes, ('Mean M10', 'Passed / 2')):
        ax.set(xlabel='Middle decisions', ylabel=label); ax.grid(alpha=.25)
    fig.savefig(RUN/'learning.png', dpi=150); plt.close(fig)
    assert c.parameter_hash(lower.policy) == identity['policy_sha256']
    report = dict(physical_metric_and_reward_checks=checked, exact_native_replays=exact,
        initial={k:v for k,v in initial.items() if k != 'cases'},
        final={name:{group:{k:v for k,v in panel.items() if k != 'cases'} for group,panel in result.items()}
               for name,result in panels.items()}, lower_unchanged=True)
    (RUN/'analysis.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
