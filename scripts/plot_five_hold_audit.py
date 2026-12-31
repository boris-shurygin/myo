"""Summarize saved diagnostic panels; no simulation or learning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, default=Path('runs/five_hold_audit/H01c'))
    p.add_argument('--run', type=Path, default=Path('runs/five_skills/K5S01/main'))
    p.add_argument('--output', type=Path, default=Path('runs/five_hold_audit/plots'))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = json.loads((args.audit/'physical.json').read_text())['cases']
    comparisons = []
    for split, context in dict.fromkeys((x['split'], x['context']) for x in cases):
        group = [r for r in cases if r['split']==split and r['context']==context]
        base = next(r for r in group if r['dq_mm']==r['dv_mm_s']==0)
        best = min(group, key=lambda x:x['v_rmse_mm_s'])
        comparisons.append(dict(split=split, context=context, q0_mm=base['q0_mm'],
            baseline_rmse_mm_s=base['v_rmse_mm_s'], probe_rmse_mm_s=best['v_rmse_mm_s'],
            dq_mm=best['dq_mm'], dv_mm_s=best['dv_mm_s'],
            delta_mean_reward=best['reward_mean']-base['reward_mean'],
            delta_discounted_return=best['finite_discounted_return']-base['finite_discounted_return'],
            delta_TD_lambda=best['frozen_TD_lambda_advantage']-base['frozen_TD_lambda_advantage']))
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    x = np.arange(len(comparisons))
    axes[0].bar(x-.18, [r['baseline_rmse_mm_s'] for r in comparisons], .36, label='Исходная policy')
    axes[0].bar(x+.18, [r['probe_rmse_mm_s'] for r in comparisons], .36, label='Лучшая физическая проба из 11')
    axes[0].set_ylabel('RMSE скорости, мм/с')
    axes[0].legend()
    for ax, key, title in ((axes[1], 'delta_mean_reward', 'Изменение средней награды D'),
                           (axes[2], 'delta_TD_lambda', 'Изменение frozen TD-lambda A₀')):
        val = [r[key] for r in comparisons]
        ax.bar(x, val, color=['tab:green' if v>=0 else 'tab:red' for v in val])
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_ylabel(title)
    axes[-1].set_xticks(x, [f"{r['split']}\nq₀={r['q0_mm']:.2f} мм" for r in comparisons])
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Замороженные сети: более точное удержание и обучающий сигнал\n'
                 'Это диагностические поправки к заданиям, не выученная новая policy')
    for ext in ('png', 'svg'):
        fig.savefig(args.output/f'physical_corrections.{ext}', dpi=150)
    plt.close(fig)

    evaluations = [json.loads(line) for line in (args.run/'evaluations.jsonl').read_text().splitlines()]
    selected = [r for r in evaluations if r['steps']>=65536]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    for i, initial in enumerate([r for r in selected[0]['cases'] if r['skill']==0]):
        split, context = initial['split'], initial['context']
        vv = [next(x['v_mean_mm_s'] for x in r['cases'] if x['skill']==0 and x['split']==split and x['context']==context) for r in selected]
        axes[0].plot([r['steps'] for r in selected], vv, marker='.', label=f"{split}, q₀={initial['q0_mm']:.1f} мм")
    axes[0].axhline(0, color='black', linewidth=.8)
    axes[0].set_ylabel('Средняя скорость hold, мм/с')
    axes[0].legend(fontsize=8, ncol=3)
    axes[1].plot([r['steps'] for r in selected], [r['mean_profile_mse'] for r in selected], marker='.', label='Общая M (пять навыков)')
    axes[1].set(ylabel='Общая M ↓', xlabel='Моторные переходы')
    axes[1].legend()
    for ax in axes:
        ax.axvspan(180224, 188416, color='gray', alpha=.2)
        ax.grid(alpha=.2)
    fig.suptitle('Последний probe: удержание ухудшилось, общая M улучшилась\n'
                 'Серое — k81; ранее k729. Это временная связь, не изолированный A/B шума.')
    for ext in ('png', 'svg'):
        fig.savefig(args.output/f'hold_progress.{ext}', dpi=150)
    plt.close(fig)

    episodes = []
    for path in sorted(args.run.glob('rollout_*.npz'))[-8:]:
        with np.load(path) as a:
            rows, starts = a['rows'], a['episode_starts'].ravel()
            for start in np.flatnonzero(starts):
                reference = bool(rows[start, 10])
                end = start+(25 if reference else 40)
                if end>len(rows) or rows[start, 6]!=0:
                    continue
                block = rows[start:end]
                if block[-1, 8] != (25 if reference else 45):
                    continue
                tail = block[block[:, 8]>(10 if reference else 15)]
                episodes.append(dict(file=str(path), reference_start=reference, context=int(block[0, 7]),
                    v_rmse_mm_s=float(1000*np.sqrt(np.mean(tail[:, 1]**2)))))
    summary = dict(comparisons=comparisons, complete_hold_episodes=episodes,
        rmse_counts={str(t): sum(r['v_rmse_mm_s']<=t for r in episodes) for t in (.2, .5, 1., 3.)},
        note='Threshold bins are diagnostic only; old acceptance unchanged.', optimizer_updates=0)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
