"""Independent physical metric replay and matched-budget KCN01 comparisons."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import vertical_kinematic_code_norm as n

BASE = n.ROOT/'runs/kinematic_code_normalization/KCN01'


def read(path):
    return json.loads(path.read_text())


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    lower, identity = n.load_lower()
    results = {}
    metrics_checked = 0
    native_replays = 0
    for variant in ('raw', 'standardized'):
        run = BASE/variant
        protocol, summary = read(run/'protocol.json'), read(run/'summary.json')
        rows = [json.loads(line) for line in (run/'evaluations.jsonl').read_text().splitlines()]
        updates = [json.loads(line) for line in (run/'updates.jsonl').read_text().splitlines()]
        result = dict(summary=summary, evaluations=[{k:v for k,v in row.items() if k != 'cases'} for row in rows],
            PPO_accepted_new=summary['accepted']-protocol['parent']['counters']['accepted'],
            PPO_rejected_new=summary['rejected']-protocol['parent']['counters']['rejected'],
            D_updates_new=summary['disc_updates']-protocol['parent']['counters']['D'],
            whole_rollout_backoffs=sum(e['kind'] == 'whole_rollout_KL_backoff' for e in summary['study']['events']),
            rollout_V_above100_fraction=float(sum(r['raw_V_above100'] for r in updates)/(1024*len(updates))))
        final = {}
        for checkpoint in ('best', 'last'):
            panels = read(run/f'{checkpoint}_evaluation.json')
            model, env, _ = n.load(run/f'{checkpoint}.zip', lower, identity)
            replay = n.evaluate(model, env.dataset, lower, identity, 'validation')
            assert replay == panels['validation']
            native_replays += replay['total']
            for split in ('train', 'validation', 'test'):
                for case in panels[split]['cases']:
                    trace = np.asarray(case['samples'])
                    error = trace[:, 1:3]-trace[:, 3:5]
                    qr, vr = np.sqrt(np.mean(error**2, axis=0))
                    cost = .5*(qr/.005)**2+.5*(vr/.01)**2
                    if case['failed']:
                        cost += 100*(120-len(trace))/120
                    np.testing.assert_allclose([qr*1000, vr*1000, cost],
                                               [case['q_rmse_mm'], case['v_rmse_mm_s'], case['M']], atol=1e-10)
                    span = np.ptp(trace[:, 3])
                    moving = span >= .005
                    gain = np.ptp(trace[:, 1])/span if moving else None
                    corr = np.corrcoef(trace[:, 1], trace[:, 3])[0, 1] if moving and trace[:, 1].std() > 1e-12 else 0.
                    passed = not case['failed'] and qr <= .005 and vr <= .01 and (not moving or (.5 <= gain <= 1.5 and corr >= .5))
                    assert bool(passed) == case['passed']
                    metrics_checked += 1
            final[checkpoint] = {split:{k:v for k,v in panel.items() if k != 'cases'} for split, panel in panels.items()}
            final[checkpoint]['family_train'] = {family:dict(
                passed=sum(c['passed'] for c in panels['train']['cases'] if c['family'] == family),
                total=sum(c['family'] == family for c in panels['train']['cases']),
                M=float(np.mean([c['M'] for c in panels['train']['cases'] if c['family'] == family])))
                for family in sorted({c['family'] for c in panels['train']['cases']})}
            env.close()
        result['final'] = final
        results[variant] = result
    p = read(BASE/'raw/protocol.json')['normalization']
    q = read(BASE/'standardized/protocol.json')['normalization']
    assert p['mu'] == q['mu'] and p['sigma'] == q['sigma']
    origin, origin_env, _ = n.parent.load(n.PARENT, lower, identity)
    refs = np.stack([n.parent.reference(clip, frame)
                     for clip in origin_env.dataset.records['train'] for frame in range(210)])
    with torch.no_grad():
        codes = origin.policy.mlp_extractor.encoder(torch.as_tensor(refs)).numpy()
    np.testing.assert_allclose(codes.mean(0), p['mu'], atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.maximum(codes.std(0), 1e-6), p['sigma'], atol=1e-14, rtol=0)
    assert len(refs) == p['fit_frames'] == 2520
    origin_env.close()
    assert all(row['summary']['final_evaluation_complete'] for row in results.values())
    assert n.sha256(n.PARENT) == n.PARENT_SHA
    assert n.parameter_hash(lower.policy) == identity['policy_sha256']
    report = dict(variants=results, physical_metrics_checked=metrics_checked, exact_native_validation_cases=native_replays,
                  origin_unchanged=True, lower_unchanged=True, train_only_statistics_recomputed=True)
    (BASE/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for variant, result in results.items():
        rows = result['evaluations']
        x = [(r['steps']-n.PARENT_STEPS)/1024 for r in rows]
        axes[0].plot(x, [r['mean_profile_mse'] for r in rows], marker='.', label=variant)
        axes[1].plot(x, [r['successes'] for r in rows], marker='.', label=variant)
        for split, style in (('train', '-'), ('validation', '--')):
            axes[2].plot(x, [r['components'][split]['mean_profile_mse'] for r in rows], style, label=f'{variant} {split}')
    axes[0].axhline(results['raw']['evaluations'][0]['mean_profile_mse'], color='grey', ls=':', label='initial')
    axes[1].set_ylim(0, 32)
    for ax, title in zip(axes, ('M32 (lower is better)', 'Passed / 32', 'Split M10')):
        ax.set(xlabel='New middle decisions, thousands (1024)', title=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(BASE/'learning.png', dpi=160)
    plt.close(fig)
    panels = {v:read(BASE/v/'last_evaluation.json')['train']['cases'] for v in results}
    holds = [r for r in panels['raw'] if r['family'] == 'hold' and r['start_frame'] == 0]
    fig, axes = plt.subplots(len(holds), 2, figsize=(11, 3*len(holds)), constrained_layout=True)
    for axs, case in zip(axes, holds):
        reference = np.asarray(case['samples'])
        for v in results:
            row = next(r for r in panels[v] if r['name'] == case['name'] and r['start_frame'] == 0)
            trace = np.asarray(row['samples'])
            axs[0].plot(np.arange(len(trace))*.02, trace[:, 1]*1000, label=v)
            axs[1].plot(np.arange(len(trace))*.02, trace[:, 5]*1000, label=v+' q*')
        for ax, label in zip(axs, ('Actual q, mm', 'Issued q*, mm')):
            ax.plot(np.arange(len(reference))*.02, reference[:, 3]*1000, 'k--', label='reference')
            ax.set(xlabel='Time after reset, s', ylabel=label, title=case['name']+' / last')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.savefig(BASE/'holds.png', dpi=160)
    plt.close(fig)
    moving = [r for r in panels['raw'] if r['family'] != 'hold' and r['start_frame'] == 0]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    for ax, case in zip(axes.flat, moving):
        for v in results:
            row = next(r for r in panels[v] if r['name'] == case['name'] and r['start_frame'] == 0)
            trace = np.asarray(row['samples'])
            ax.plot(np.arange(len(trace))*.02, trace[:, 1]*1000, label=v)
        reference = np.asarray(case['samples'])
        ax.plot(np.arange(len(reference))*.02, reference[:, 3]*1000, 'k--', label='reference')
        ax.set(xlabel='Time, s', ylabel='q, mm', title=case['name']+' / last')
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8)
    fig.savefig(BASE/'motions.png', dpi=160)
    plt.close(fig)
    print(json.dumps({v:dict(new=r['summary']['new_steps'], stop=r['summary']['study']['stop_reason'],
        best_steps=r['summary']['study']['best_steps'], final=r['final']) for v,r in results.items()}, indent=2))


if __name__ == '__main__':
    main()
