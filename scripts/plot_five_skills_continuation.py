"""Plot the registered noise cycles and physical parent/best/last trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import vertical_five_skills_reference_start as c
from myo.five_skill_continuation import family_errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=c.ROOT/'runs/five_skills/K5C01/main')
    args = p.parse_args(); out = args.run
    panels = [json.loads(s) for s in (out/'evaluations.jsonl').read_text().splitlines()]
    events = [json.loads(s) for s in (out/'monitor.jsonl').read_text().splitlines()]
    summary = json.loads((out/'summary.json').read_text())
    start = panels[0]['steps']
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    x = [(p['steps']-start)/1000 for p in panels]
    axes[0].plot(x, [p['mean_profile_mse'] for p in panels], 'o-', label='Общая M')
    axes[0].set_ylabel('M ↓'); axes[0].legend()
    for name in c.NAMES:
        axes[1].plot(x, [family_errors(p)[name] for p in panels], '.-', label=name)
    axes[1].set_yscale('log'); axes[1].set_ylabel('M навыка ↓'); axes[1].legend(ncol=5)
    axes[2].plot(x, [p['successes'] for p in panels], 'o-', label='Пройдено /25')
    lost = [len(set(summary['monitor']['protected'])-
                {f"{r['split']}:{r['skill']}:{r['context']}" for r in p['cases'] if r['passed']})
            for p in panels]
    axes[2].plot(x, lost, '.-', label='Потеряно родительских pass')
    axes[2].set(xlabel='Тысяч новых решений среднего (после188416)', ylabel='Число случаев')
    axes[2].legend()
    for event in events:
        if event['evaluated_phase'] == 'probe':
            t = (event['steps']-start)/1000
            for ax in axes:
                ax.axvspan(t-8.192, t, color='orange', alpha=.18)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.axvline((summary['best_steps']-start)/1000, color='green', ls=':', alpha=.7)
    fig.suptitle('K5C01: оранжевое — k81; остальное k729; зелёное — best')
    for ext in ('png', 'svg'):
        fig.savefig(out/f'cycles.{ext}', dpi=145)
    plt.close(fig)

    parent = json.loads((c.ROOT/'runs/five_skills/K5S01/main/final.json').read_text())['last']
    final = json.loads((out/'final.json').read_text())
    fig, axes = plt.subplots(5, 3, figsize=(15, 14), sharex=True, sharey='row',
                             constrained_layout=True)
    for col, (name, record) in enumerate((('Родитель', parent), ('Best', final['best']), ('Last', final['last']))):
        for k, skill in enumerate(c.NAMES):
            ax = axes[k, col]
            for case in record['train']['cases']:
                if case['skill'] != k:
                    continue
                a = np.vstack((case['burnin'], case['samples']))
                t = np.arange(1, len(a)+1)*c.DT
                ax.plot(t, a[:,2]*1000, label=f"q₀ {case['q0_mm']:.1f} мм")
            ax.axhline(c.SPEEDS[k]*1000, color='black', ls='--')
            ax.axvspan(0, .1, color='gray', alpha=.12)
            ax.axvline(.3, color='gray', ls=':', alpha=.5)
            ax.set(title=f'{skill}: {name}', ylabel='v, мм/с')
            ax.grid(alpha=.2)
            if k == 0:
                ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Время, с')
    fig.suptitle('Средние команды; прежняя короткая приёмка, не длительная стабилизация')
    for ext in ('png', 'svg'):
        fig.savefig(out/f'comparison.{ext}', dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    main()
