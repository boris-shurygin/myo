"""Aggregate the read-only successful-motion audit and plot two fixed reaches."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from myo.train_vertical_ppo import write_json


def weighted(rows, key):
    n = sum(r['samples'] for r in rows if key in r)
    return {'samples': n, 'value': sum(r['samples']*r[key] for r in rows if key in r)/n if n else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    derived = args.input/'derived.json'
    if any((args.input/name).exists() for name in ('derived.json', 'comparison.csv', 'reaches.png')):
        raise FileExistsError('Report artifacts already exist')
    source = json.loads((args.input/'summary.json').read_text())
    if source['status'] != 'complete' or not source['weights_unchanged']:
        raise ValueError('A complete immutable audit is required')
    result = {'source_sha256': source['source_sha256'], 'conditions': [], 'initial_reach_comparisons': []}
    for alignment in ('runtime_preview_200ms', 'covered_history', 'held_clip_2s'):
        for name in ('original', 'calibrated'):
            rows = [e['alignments'][alignment]['models'][name] for e in source['episodes']]
            condition = {'alignment': alignment, 'model': name,
                'good_accepted': weighted([r['good_phase_accurate'] for r in rows], 'acceptance'),
                'ideal_accepted': weighted([r['ideal_reference'] for r in rows], 'acceptance'),
                'phases': {p: weighted([r['phases'][p] for r in rows], 'acceptance')
                           for p in ('approach', 'braking', 'holding')}, 'counterexamples': {}}
            for variant in rows[0]['counterexamples']:
                cc = [r['counterexamples'][variant] for r in rows]
                condition['counterexamples'][variant] = {
                    'clear_ranking': weighted([c['clear_style_pairs'] for c in cc], 'good_above_bad'),
                    'all_ranking': weighted([c['all'] for c in cc], 'good_above_bad'),
                    'clear_margin_T5': weighted([c['clear_style_pairs'] for c in cc], 'reward_margin_T5_mean'),
                    'phase_wrong': sum(c['phase_wrong_samples'] for c in cc),
                    'phase_wrong_but_style_compatible': sum(c['phase_wrong_but_style_compatible'] for c in cc)}
            result['conditions'].append(condition)
    arrays = np.load(args.input/'traces.npz')
    for i, episode in enumerate(source['episodes']):
        task = episode['task']
        if task['family'] != 'reach' or task['start_m'] != 0: continue
        t = arrays[f'{i}_time']; early = (t >= .5-1e-9) & (t < 2.-1e-9)
        for name in ('original', 'calibrated'):
            prefix = f'{i}_held_clip_2s_{name}'
            good = arrays[f'{prefix}_good_logit'][early]
            stuck = arrays[f'{prefix}_stuck_start_logit'][early]
            result['initial_reach_comparisons'].append({
                'task': task['name'], 'model': name, 'samples': int(early.sum()),
                'good_above_stuck': float(np.mean(good > stuck+1e-6)),
                'stuck_accepted': float(np.mean(stuck > 0)),
                'good_reward_T5': float((2*np.logaddexp(0, good/5)).mean()),
                'stuck_reward_T5': float((2*np.logaddexp(0, stuck/5)).mean()),
                'stuck_style_compatible': float(np.mean(arrays[f'{i}_held_clip_2s_stuck_start_distance'][early] <= 1.))})
    with (args.input/'comparison.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['alignment', 'model', 'good_accepted', 'variant', 'clear_samples', 'correct_rank', 'margin_T5'])
        for c in result['conditions']:
            for variant, row in c['counterexamples'].items():
                writer.writerow([c['alignment'], c['model'], c['good_accepted']['value'], variant,
                                 row['clear_ranking']['samples'], row['clear_ranking']['value'], row['clear_margin_T5']['value']])
    try:
        import matplotlib
    except ModuleNotFoundError:
        result['plot'] = None
        result['plot_note'] = 'Optional matplotlib is unavailable; CSV and JSON contain the measured results'
        write_json(derived, result)
        print(json.dumps(result['initial_reach_comparisons']), flush=True)
        return
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    chosen = ['validation_reach_0_0.012', 'validation_reach_0_-0.012']
    for column, target in enumerate(chosen):
        i = next(i for i, e in enumerate(source['episodes']) if e['task']['name'] == target)
        t = arrays[f'{i}_time']; ref = arrays[f'{i}_desired']
        axes[0, column].plot(t, ref[:, 0]*1000, 'k--', label='Эталон')
        for variant, color, label in [('good', 'tab:green', 'Рабочая иерархия'),
                                      ('stuck_start', 'tab:blue', 'Остаться в начале'),
                                      ('offset_plus', 'tab:orange', 'Смещение +10 мм')]:
            axes[0, column].plot(t, arrays[f'{i}_{variant}'][1:, 0]*1000, color=color, label=label)
            for row, name in ((1, 'original'), (2, 'calibrated')):
                score = arrays[f'{i}_held_clip_2s_{name}_{variant}_logit']
                axes[row, column].plot(t, np.minimum(20, 2*np.logaddexp(0, score/5)), color=color)
        axes[0, column].set_title('Подъём к +12 мм' if column == 0 else 'Опускание к −12 мм')
        for row in range(3):
            axes[row, column].axvline(2., color='gray', linestyle=':', linewidth=1)
            axes[row, column].set_xlim(0, 4)
            axes[row, column].grid(alpha=.2)
        axes[2, column].set_xlabel('Время, с; пунктир — смена эталонного кода')
    axes[0, 0].set_ylabel('Положение, мм')
    axes[1, 0].set_ylabel('Исходный D: награда T=5')
    axes[2, 0].set_ylabel('Калиброванный D: награда T=5')
    axes[0, 0].legend(fontsize=8, loc='best')
    fig.suptitle('Реальная физика и неизменные сети; эталонный код удерживается 2 с')
    fig.tight_layout()
    fig.savefig(args.input/'reaches.png', dpi=150)
    plt.close(fig)
    result['plot'] = 'reaches.png'
    write_json(derived, result)
    print(json.dumps(result['initial_reach_comparisons']), flush=True)


if __name__ == '__main__':
    main()
