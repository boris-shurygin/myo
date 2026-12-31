"""Independent scored-window checks and full-prefix plots for KB01."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_burnin as c

BASE = c.ROOT/'runs/kinematic_burnin/KB01'
RUN = BASE/'sine1'


def read(path):
    return json.loads(Path(path).read_text())


def compact(panel):
    return {key:value for key,value in panel.items() if key != 'cases'}


def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    lower, identity = c.load_lower()
    panels = {name:read(RUN/f'{name}_evaluation.json') for name in ('best', 'last')}
    checked = exact = 0
    for name, result in panels.items():
        for panel in result.values():
            for row in panel['cases']:
                a = np.asarray(row['samples']); prefix = np.asarray(row['burnin_samples'])
                assert prefix.shape == (5, 13) and row['scored_start_frame'] == row['start_frame']+5
                np.testing.assert_allclose(a[0, 0]-prefix[-1, 0], .02, rtol=0, atol=1e-12)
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
                moving = np.ptp(a[:, 3]) >= .005
                gain = np.ptp(a[:, 1])/np.ptp(a[:, 3]) if moving else None
                corr = np.corrcoef(a[:, 1], a[:, 3])[0, 1] if moving and a[:, 1].std() > 1e-12 else 0.
                passed = not row['failed'] and qr <= .005 and vr <= .01 and (not moving or (.5 <= gain <= 1.5 and corr >= .5))
                assert bool(passed) == row['passed']
                checked += 1
        model, env, _ = c.load(RUN/f'{name}.zip', lower, identity)
        replay = c.evaluate(model, env.dataset, lower, identity)
        for a, b in zip(replay['cases'], result['mean']['cases'], strict=True):
            np.testing.assert_array_equal(a['samples'], b['samples'])
            np.testing.assert_array_equal(a['burnin_samples'], b['burnin_samples'])
            exact += 1
        env.close()
    historical = read(c.ROOT/'runs/kinematic_single/KS01/sine1/best_evaluation.json')
    frozen = read(RUN/'frozen_baseline.json')
    for old in historical['mean']['cases']:
        new = next(r for r in frozen['cases'] if r['start_frame'] == old['start_frame'])
        joined = np.asarray(new['burnin_samples']+new['samples'])[:120]
        # D is deliberately not called during burn-in; physical/command/reward traces coincide.
        indices = list(range(11))+[12]
        np.testing.assert_array_equal(joined[:, indices], np.asarray(old['samples'])[:, indices])
    oracle = read(BASE/'preflight/oracle.json')
    controls = [json.loads(line) for line in (RUN/'evaluations.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), constrained_layout=True)
    for col, start in enumerate((0, 45, 90)):
        ref = next(row for row in frozen['cases'] if row['start_frame'] == start)
        a = np.asarray(ref['burnin_samples']+ref['samples']); t = a[:, 0]-.02*start
        for i, index in enumerate((3, 4, 3, 4)):
            axes[i, col].plot(t, a[:, index]*1000, 'k--', label='reference')
        if start != 45:
            row = next(r for r in controls[0]['cases'] if r['start_frame'] == start)
            initial = np.asarray(row['burnin_samples']+row['samples'])
            for i, index in enumerate((1, 2)):
                axes[i, col].plot(initial[:, 0]-.02*start, initial[:, index]*1000, color='.6', alpha=.7, label='initial')
        for name, result in panels.items():
            panel = result['extra_start_mean'] if start == 45 else result['mean']
            row = next(r for r in panel['cases'] if r['start_frame'] == start)
            a = np.asarray(row['burnin_samples']+row['samples']); t = a[:, 0]-.02*start
            for i, index in enumerate((1, 2, 5, 6)):
                axes[i, col].plot(t, a[:, index]*1000, label=name)
        for panel, label in ((frozen, 'old KS01 best, same burn-in'), (oracle, 'reference directly to lower')):
            row = next(r for r in panel['cases'] if r['start_frame'] == start)
            a = np.asarray(row['burnin_samples']+row['samples']); t = a[:, 0]-.02*start
            for i, index in enumerate((1, 2)):
                axes[i, col].plot(t, a[:, index]*1000, ':', label=label)
        for i, unit in enumerate(('Position, mm', 'Velocity, mm/s', 'Lower q target, mm', 'Lower v target, mm/s')):
            ax = axes[i, col]
            ax.axvspan(0, .1, color='.8', alpha=.7, label='unscored burn-in')
            ax.set(xlabel='Time since native reset, s', ylabel=unit, title=f'{c.REFERENCE}, start {start}')
            ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.savefig(RUN/'trajectories.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    steps = [p['steps'] for p in controls]
    axes[0].plot(steps, [p['mean_profile_mse'] for p in controls], marker='.')
    axes[1].plot(steps, [p['successes'] for p in controls], marker='.')
    frozen_main = np.mean([r['M'] for r in frozen['cases'] if r['start_frame'] in (0, 90)])
    axes[0].axhline(frozen_main, color='.5', ls='--', label='old KS01 best with burn-in')
    axes[0].legend()
    for ax, label in zip(axes, ('Scored mean M10', 'Passed / 2')):
        ax.set(xlabel='Scored middle decisions (burn-in excluded)', ylabel=label); ax.grid(alpha=.25)
    fig.savefig(RUN/'learning.png', dpi=150); plt.close(fig)
    arrays = sorted(RUN.glob('rollout_*.npz'))
    scored = 0
    for path in arrays:
        with np.load(path) as a:
            assert len(a['rows']) == len(a['observations']) == 1024
            assert a['rows'][:, 13].min() >= 6 and a['rows'][:, 13].max() <= 125
            assert a['burnin_rows'].shape[1] == 15
            # SB3 adds gamma*V(terminal_observation) to timeout rewards AFTER callback.
            # This is the old episode's terminal state, never the next warmed reset.
            ordinary = (a['rows'][:, 14] == 0) | (a['rows'][:, 7] != 0)
            np.testing.assert_allclose(a['rows'][ordinary, 6], a['rewards'].reshape(-1)[ordinary], rtol=0, atol=2e-6)
            scored += len(a['rows'])
    assert scored == read(RUN/'summary.json')['steps']
    assert c.parameter_hash(lower.policy) == identity['policy_sha256']
    result = dict(physical_metric_and_reward_checks=checked, exact_native_replays=exact,
        old_baseline_physical_trace_exact=True, scored_rollout_steps=scored,
        rollout_prefix_exclusion=True, lower_unchanged=True, frozen_baseline=compact(frozen),
        frozen_baseline_main_M=float(frozen_main), initial=compact(controls[0]),
        final={name:{group:compact(panel) for group,panel in result.items()} for name,result in panels.items()})
    (RUN/'analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
