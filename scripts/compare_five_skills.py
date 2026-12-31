"""Plot saved five-skill physical evaluations without simulation or fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


NAMES = ('Удержание', 'Вверх', 'Вниз', 'Быстро вверх', 'Быстро вниз')
SPEEDS = (0, 5, -5, 12, -12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(args.runs) != len(args.labels):
        parser.error('Provide one label per run')
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {}
    fig, axes = plt.subplots(5, 2, figsize=(13, 14), sharex=True, constrained_layout=True)
    summary = []
    for path, label in zip(args.runs, args.labels):
        source = path / 'final.json'
        final = json.loads(source.read_text())
        sources[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        panel = final['last']['train']
        summary.append({'label': label, 'last': {
            split: {key: value for key, value in data.items() if key != 'cases'}
            for split, data in final['last'].items()}})
        for skill in range(5):
            case = next(row for row in panel['cases'] if row['skill'] == skill and row['context'] == 1)
            trace = np.vstack((case['burnin'], case['samples']))
            time = .02 * np.arange(1, len(trace) + 1)
            axes[skill, 0].plot(time, 1000 * trace[:, 2], label=label)
            axes[skill, 1].plot(time, 1000 * trace[:, 1] - case['q0_mm'], label=label)
    for skill, name in enumerate(NAMES):
        axes[skill, 0].axhline(SPEEDS[skill], color='black', ls='--', label='Целевая скорость')
        axes[skill, 0].set(title=name, ylabel='Скорость, мм/с')
        axes[skill, 1].set(title=name, ylabel='Смещение от старта, мм')
        for ax in axes[skill]:
            ax.axvspan(0, .1, color='gray', alpha=.12)
            ax.axvline(.3, color='gray', ls=':')
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Время от rest reset, с')
    fig.suptitle('Последние сети: один центральный старт; пять постоянных кодов\n'
                 'Серое — прогрев; вертикальный пунктир — начало приёмки')
    for extension in ('png', 'svg'):
        fig.savefig(args.output / f'trajectories.{extension}', dpi=140)
    plt.close(fig)
    (args.output / 'comparison.json').write_text(json.dumps({
        'sources': sources, 'summary': summary, 'optimizer_updates': 0,
        'note': 'Last checkpoints, central train context; final test not used for model selection.'
    }, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
