"""Standalone figures for the frozen five-skill D audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.audit_five_discriminator_degradation import LEVELS, c


def save(fig, path):
    for ext in ('png', 'svg'):
        fig.savefig(path.with_suffix('.'+ext), dpi=135)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=c.ROOT/'runs/five_D_degradation/FD02')
    out = parser.parse_args().run
    rows = json.loads((out/'records.json').read_text())
    colors = dict(best='#1475ad', last='#c04438')
    for panel in ('synthetic', 'physical'):
        nrows = 4 if panel=='synthetic' else 3
        fig, axes = plt.subplots(nrows, 5, figsize=(16, nrows*2.7), sharex=True, sharey=True,
                                 constrained_layout=True)
        for skill, name in enumerate(c.NAMES):
            kinds = (['slow', 'reverse', 'ripple', 'pause'] if skill else
                     ['drift_up', 'drift_down', 'ripple', 'pause']) if panel=='synthetic' else (
                     ['slow', 'ripple', 'pause'] if skill else ['drift_up', 'drift_down', 'ripple'])
            for idx, kind in enumerate(kinds):
                ax = axes[idx, skill]
                selected = [r for r in rows if r['panel']==panel and r['skill']==skill and r['kind']==kind]
                ax.set(title=f'{name}: {kind}', ylim=(-.025, 1.025))
                if not selected:
                    ax.text(.5, .5, 'Не применимо', ha='center', transform=ax.transAxes)
                    continue
                for tag, color in colors.items():
                    rr = [[r[tag]['reward_mean'] for r in selected if r['alpha']==alpha] for alpha in LEVELS]
                    mean = np.array([np.mean(a) for a in rr])
                    ax.plot(LEVELS, mean, 'o-', ms=3, color=color, label=f'D {tag}')
                    ax.fill_between(LEVELS, [min(a) for a in rr], [max(a) for a in rr], color=color, alpha=.12)
                ax.grid(alpha=.2)
                if skill==0:
                    ax.set_ylabel('Средняя награда')
        for ax in axes[-1]:
            ax.set_xlabel('Сила искажения α')
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(('Согласованная синтетика' if panel=='synthetic' else 'Физические исполнения lower')+
                     ': frozen D; линии — среднее, тень — диапазон контекстов'+
                     (' и фаз колебания' if panel=='synthetic' else ''))
        save(fig, out/(panel+'_curves'))

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True, sharey=True)
    for row_index, tag in enumerate(('best', 'last')):
        for col, kind in enumerate(('slow', 'ripple', 'pause')):
            ax = axes[row_index, col]
            selected = [r for r in rows if r['panel']=='physical' and r['skill']==3 and r['kind']==kind]
            for index, (split, context) in enumerate((('train', 0), ('train', 1), ('train', 2), ('dev', 0), ('dev', 1))):
                rr = sorted([r for r in selected if r['split']==split and r['context']==context], key=lambda r:r['alpha'])
                ax.plot([r['v_rmse_mm_s'] for r in rr], [r[tag]['reward_mean'] for r in rr],
                        '.-', label=f'{split}/{context}', color=f'C{index}')
                ax.scatter(rr[0]['v_rmse_mm_s'], rr[0][tag]['reward_mean'], facecolors='none',
                           edgecolors=f'C{index}', s=80)
            ax.set(title=f'fast_up, {kind}, D {tag}', xlabel='Физическая ошибка скорости, мм/с',
                   ylabel='Средняя награда', ylim=(-.025, 1.025))
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Быстрый подъём: при большей ошибке награда должна снижаться; круг — исходный oracle')
    save(fig, out/'fast_up_ranking')

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.5), constrained_layout=True, sharey=True)
    for skill, ax in enumerate(axes):
        selected = [r for r in rows if r['panel']=='synthetic' and r['skill']==skill and r['kind']=='translate']
        for tag, color in colors.items():
            rr = [[r[tag]['reward_mean'] for r in selected if r['alpha']==a] for a in LEVELS]
            ax.plot((2*LEVELS-1)*5, [np.mean(a) for a in rr], 'o-', ms=3, color=color, label=tag)
            ax.fill_between((2*LEVELS-1)*5, [min(a) for a in rr], [max(a) for a in rr], color=color, alpha=.12)
        ax.set(title=c.NAMES[skill], xlabel='Сдвиг q, мм', ylim=(-.025, 1.025))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Средняя награда'); axes[0].legend()
    fig.suptitle('Контроль координаты: скорость прежняя; сдвиг не считается ухудшением навыка')
    save(fig, out/'translation_control')
    c.write(out/'plot_sources.json', {str(Path(__file__)):c.sha256(Path(__file__)),
                                    'records_sha':c.sha256(out/'records.json')})
    print('PLOTS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
