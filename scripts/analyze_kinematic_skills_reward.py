"""Independent arithmetic replay and plots for KS-REWARD-AUDIT-01."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import vertical_kinematic_skills_full_bank as s

ROOT = s.ROOT/'runs/kinematic_skills_reward_audit/KSRA01'
MODES = ('mean', 'first_minus', 'first_plus', 'first_goal', 'prefix_minus',
         'prefix_plus', 'prefix_goal', 'proxy_q', 'proxy_both')


def main():
    data = json.loads((ROOT/'results.json').read_text())
    summary = dict(physical_trials=0, physical_steps=0, physical_failures=0, clipped_steps=0,
                   independent_credit_checks=0, checkpoints={})
    for checkpoint, result in data['results'].items():
        arrays = np.load(ROOT/f'{checkpoint}_forks.npz')
        traces, values = arrays['traces'], arrays['values']
        for row, tr, vs in zip(result['rows'], traces, values, strict=True):
            cq = .5*((tr[:, 0]-tr[:, 2])/.005)**2
            cv = .5*((tr[:, 1]-tr[:, 3])/.05)**2
            r = 1-np.minimum(cq+cv, 25)-10*tr[:, 10]
            np.testing.assert_allclose(r, tr[:, 6], rtol=0, atol=1e-12)
            for lam, key in ((.95, 'A'), (1., 'A1')):
                delta = r+.99*vs[1:]-vs[:-1]
                np.testing.assert_allclose((.99*lam)**np.arange(60)@delta, row[key], atol=1e-10)
                summary['independent_credit_checks'] += 1
            np.testing.assert_allclose(np.mean(cq+25*cv), row['M10'], atol=1e-10)
        summary['physical_trials'] += len(traces)
        summary['physical_steps'] += traces.shape[0]*traces.shape[1]
        summary['physical_failures'] += int(traces[:, :, 10].sum())
        summary['clipped_steps'] += int((traces[:, :, 7:9].sum(-1) >= 25).sum())
        pairs = result['pairs']
        local = [r for r in pairs if r['mode'].startswith(('first_', 'prefix_'))]
        for row in local:
            row['reward_only_inversion'] = row['G']*row['reward_term'] < 0
        summary['checkpoints'][checkpoint] = dict(by_mode=result['by_mode'],
            local_G_reward_only_inversions=sum(r['reward_only_inversion'] for r in local),
            local_comparisons=len(local), raw_V_min=float(values.min()), raw_V_max=float(values.max()),
            raw_V_above_physical_upper_bound=int((values > 100.+1e-8).sum()),
            local_positive_G_negative_A=sum(r['G'] > 1e-6 and r['A'] < -1e-6 for r in local),
            local_positive_G=sum(r['G'] > 1e-6 for r in local))
    stochastic = []
    for fork in sorted({r['fork'] for r in data['stochastic']}):
        for mode in ('first_minus', 'first_plus'):
            selected = [r for r in data['stochastic'] if r['fork'] == fork and r['mode'] == mode]
            differences = []
            for row in selected:
                base = next(r for r in data['stochastic'] if r['fork'] == fork and r['mode'] == 'mean' and r['seed'] == row['seed'])
                differences.append([row[k]-base[k] for k in ('G', 'A', 'A1', 'reward_term', 'critic_term', 'terminal_bootstrap')])
            a = np.asarray(differences)
            means, half = a.mean(0), 2.364624*a.std(0, ddof=1)/np.sqrt(len(a))
            stochastic.append(dict(fork=fork, name=selected[0]['name'], mode=mode,
                n=len(a), delta={k:dict(mean=float(m), CI95=[float(m-h), float(m+h)])
                    for k, m, h in zip(('G', 'A', 'A1', 'reward_term', 'critic_term', 'terminal_bootstrap'), means, half)}))
    summary['stochastic'] = stochastic
    updated = []
    for row in data['physical_updated']:
        base = next(r for r in data['results']['best']['rows'] if r['fork'] == row['fork'] and r['mode'] == 'mean')
        updated.append(dict(fork=row['fork'], name=row['name'], start=row['start'], offset=row['offset'],
            delta_G=row['G']-base['G'], delta_M10=row['M10']-base['M10'],
            delta_q_target_mm=1000*(row['first_mean_target'][0]-base['first_mean_target'][0]),
            delta_v_target_mm_s=1000*(row['first_mean_target'][1]-base['first_mean_target'][1])))
    summary.update(physical_updated=updated, update=data['update'], elapsed_s=data['elapsed_s'],
                   elapsed_scope=data.get('elapsed_scope', 'whole audit'))
    (ROOT/'analysis.json').write_text(json.dumps(summary, indent=2)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, checkpoint in zip(axes, ('best', 'last')):
        pairs = data['results'][checkpoint]['pairs']
        for prefix, color in (('first_', 'C0'), ('prefix_', 'C1'), ('proxy', 'C2')):
            selected = [r for r in pairs if r['mode'].startswith(prefix)]
            ax.scatter([r['G'] for r in selected], [r['A'] for r in selected], s=15, color=color, alpha=.7, label=prefix.rstrip('_'))
        ax.axhline(0, color='k', lw=.7)
        ax.axvline(0, color='k', lw=.7)
        ax.set(xlabel='Delta discounted physical reward, 1.2 s', ylabel='Delta GAE(lambda=.95)', title=checkpoint)
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(ROOT/'reward_credit.png', dpi=160)
    plt.close(fig)
    result = data['results']['best']
    arrays = np.load(ROOT/'best_forks.npz')
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    candidates = [r for r in result['rows'] if r['mode'] == 'mean' and r['start'] == 90 and r['offset'] == 60]
    for axs, base in zip(axes, candidates):
        for mode in ('mean', 'proxy_q', 'proxy_both'):
            index = next(i for i, r in enumerate(result['rows']) if r['fork'] == base['fork'] and r['mode'] == mode)
            tr, vs = arrays['traces'][index], arrays['values'][index]
            t = np.arange(1, 61)*.02
            axs[0].plot(t, tr[:, 0]*1000, label=mode)
            axs[1].plot(t, tr[:, 6], label=mode)
            axs[2].plot(np.arange(61)*.02, vs, label=mode)
        axs[0].axhline(tr[0, 2]*1000, color='k', ls='--', label='reference')
        for ax, label in zip(axs, ('q, mm', 'Physical reward', 'Critic raw V')):
            ax.set(xlabel='Time after fork, s', ylabel=label, title=base['name'])
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(ROOT/'hold_reward.png', dpi=160)
    plt.close(fig)
    # Local, roughly one-standard-deviation commands; avoid relying on far-OOD proxies.
    base = next(r for r in result['rows'] if r['fork'] == 17 and r['mode'] == 'mean')
    base_index = result['rows'].index(base)
    baseline, baseline_v = arrays['traces'][base_index], arrays['values'][base_index]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    selected = []
    for mode in ('first_minus', 'first_plus'):
        index = next(i for i, r in enumerate(result['rows']) if r['fork'] == 17 and r['mode'] == mode)
        row, tr, vs = result['rows'][index], arrays['traces'][index], arrays['values'][index]
        axes[0].plot(np.arange(1, 61)*.02, tr[:, 6]-baseline[:, 6], label=mode)
        axes[1].plot(np.arange(61)*.02, vs-baseline_v, label=mode)
        selected.append({key: row[key]-base[key] for key in ('G', 'A', 'reward_term', 'critic_term')})
    keys = ('G', 'reward_term', 'critic_term', 'A')
    for j, mode in enumerate(('first_minus', 'first_plus')):
        axes[2].bar(np.arange(4)+(j-.5)*.35, [selected[j][key] for key in keys], width=.35, label=mode)
    axes[0].set(xlabel='Time after fork, s', ylabel='Delta physical reward', title='Hold +18 mm: first command +/-1 mm')
    axes[1].set(xlabel='Time after fork, s', ylabel='Delta raw V', xlim=(0, .3), title='Critic reacts before physical reward')
    axes[2].set(xticks=range(4), xticklabels=['G60', 'Reward part', 'V part', 'GAE'], title='Paired credit decomposition')
    for ax in axes:
        ax.axhline(0, color='k', lw=.7)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(ROOT/'local_credit.png', dpi=160)
    plt.close(fig)
    native = np.load(ROOT/'native_rollout.npz')
    a = native['advantages'].ravel()
    d = native['after_logp']-native['before_logp']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].scatter(a-a.mean(), d, s=8, alpha=.5)
    axes[0].set(xlabel='Advantage minus rollout mean', ylabel='Delta log probability', title='One native PPO round')
    axes[1].bar(np.arange(len(updated)), [r['delta_G'] for r in updated])
    axes[1].set(xlabel='Same frozen fork (3 holds x 2 starts x 3 times)', ylabel='Delta physical discounted reward', title='Mean policy after the PPO round')
    for ax in axes:
        ax.axhline(0, color='k', lw=.7)
        ax.grid(alpha=.2)
    fig.savefig(ROOT/'native_update.png', dpi=160)
    plt.close(fig)
    print(json.dumps({k:v for k, v in summary.items() if k != 'checkpoints'}, indent=2))
    for checkpoint, result in summary['checkpoints'].items():
        print(checkpoint, json.dumps(result))


if __name__ == '__main__':
    main()
