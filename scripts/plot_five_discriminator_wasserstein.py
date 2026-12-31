"""Matched physical curves and progress of D-only LS/W fitting."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import study_five_discriminator_wasserstein as study

c, w = study.c, study.w


def save(fig, path):
    for ext in ('png', 'svg'):
        fig.savefig(path.with_suffix('.'+ext), dpi=140)
    plt.close(fig)


def mean_by_group(scores, rows, offsets, *, skill, kind, panel='physical'):
    result = []
    for alpha in np.linspace(0, 1, 9):
        values = [float(scores[offsets[i]:offsets[i+1]].mean()) for i,r in enumerate(rows)
                  if r['panel']==panel and r['skill']==skill and r['kind']==kind and r['alpha']==alpha]
        result.append((np.mean(values), min(values), max(values)))
    return np.array(result)


def main():
    out = study.DEFAULT
    rows = json.loads((study.PANEL/'records.json').read_text())
    data = np.load(study.PANEL/'windows_scores.npz')
    offsets = data['offsets']
    colors = dict(initial='#777777', ls='#bd6b16', w='#167dad')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for row_index, parent in enumerate(('best', 'last')):
        for objective in ('ls', 'w'):
            evaluations = [json.loads(s) for s in (out/(parent+'_'+objective)/'evaluations.jsonl').read_text().splitlines()]
            steps = [e['updates'] for e in evaluations]
            for tag, style in (('linear', '-'), ('amp', '--')):
                values = [e['fast_up_slow'][tag]['correct']/e['fast_up_slow'][tag]['eligible'] for e in evaluations]
                axes[row_index, 0].plot(steps, values, 'o'+style, ms=4, color=colors[objective], label=f'{objective}, {tag}')
            axes[row_index, 1].plot(steps, [e['calibration']['std'] for e in evaluations], 'o-',
                                    ms=4, color=colors[objective], label=objective)
        axes[row_index, 0].set(title=f'Parent {parent}: порядок fast_up slowdown', ylabel='Правильных пар /39', ylim=(-.025, 1.025))
        axes[row_index, 1].set(title=f'Parent {parent}: масштаб D на fixed replay', ylabel='std(D)')
        axes[row_index, 1].set_yscale('log')
        for ax in axes[row_index]:
            ax.set_xlabel('Новых D updates'); ax.set_xscale('symlog', linthresh=256)
            ax.set_xlim(0, w.UPDATES*1.05)
            ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('Одинаковые данные/Adam/R1; различаются LS/W loss; PPO updates=0')
    save(fig, out/'progress')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for row_index, parent in enumerate(('best', 'last')):
        initial = np.load(out/(parent+'_ls')/'scores_000000.npz')
        fitted = {objective:np.load(out/(parent+'_'+objective)/f'scores_{w.UPDATES:06d}.npz')
                  for objective in ('ls', 'w')}
        for col, mapping in enumerate(('amp', 'linear')):
            ax = axes[row_index, col]
            for name, scores in (('initial', initial[mapping]), ('ls', fitted['ls'][mapping]), ('w', fitted['w'][mapping])):
                v = mean_by_group(scores, rows, offsets, skill=3, kind='slow')
                ax.plot(np.linspace(0, 1, 9), v[:, 0], 'o-', ms=4, color=colors[name], label=name)
                ax.fill_between(np.linspace(0, 1, 9), v[:, 1], v[:, 2], color=colors[name], alpha=.12)
            ax.set(title=f'Parent {parent}: {mapping}', xlabel='Замедление задания α', ylabel='Средняя награда')
            ax.grid(alpha=.2); ax.legend()
    fig.suptitle('Fast_up: чем больше α, тем медленнее подъём; тень — диапазон 5 контекстов')
    save(fig, out/'fast_up_mapping')

    for parent in ('best', 'last'):
        fig, axes = plt.subplots(3, 5, figsize=(16, 9), constrained_layout=True)
        initial = np.load(out/(parent+'_ls')/'scores_000000.npz')
        fitted = {o:np.load(out/(parent+'_'+o)/f'scores_{w.UPDATES:06d}.npz') for o in ('ls', 'w')}
        for skill, name in enumerate(c.NAMES):
            kinds = ('slow', 'ripple', 'pause') if skill else ('drift_up', 'drift_down', 'ripple')
            for row_index, kind in enumerate(kinds):
                ax = axes[row_index, skill]
                for tag, scores in (('initial',initial['linear']),('ls',fitted['ls']['linear']),('w',fitted['w']['linear'])):
                    v = mean_by_group(scores, rows, offsets, skill=skill, kind=kind)
                    ax.plot(np.linspace(0, 1, 9), v[:, 0], 'o-', ms=3, color=colors[tag], label=tag)
                ax.set(title=f'{name}: {kind}', xlabel='Сила искажения α', ylabel='Affine reward')
                ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'Parent {parent}: одинаковый mapping, сравнение исходного D и32768 LS/W updates')
        save(fig, out/('physical_'+parent))
    print('PLOTS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
