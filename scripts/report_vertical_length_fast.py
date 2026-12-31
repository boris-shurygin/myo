"""Compare fresh5 PPO with small20 and frozen5 on the common physical grid."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def report(output):
    base = Path('runs/muscle_length_size/small20/fresh')
    frozen = Path('runs/muscle_length_frequency')
    summaries = [read(base/'summary.json'), read(output/'summary.json')]
    lines = ['# Fresh5 PPO: common20ms metrics', '',
        '| Model | Split | Pass | M | Length RMSE mm | Velocity RMSE mm/s | Failures |',
        '|---|---|---:|---:|---:|---:|---:|']
    panels = {}
    for name in ('small20', 'frozen5', 'fresh5_best', 'fresh5_last'):
        panels[name] = {}
        for split in ('train', 'validation', 'test'):
            if name == 'small20':
                path = base/f'selected_{split}.json'
            elif name == 'frozen5':
                path = frozen/f'5ms_{split}.json'
            else:
                path = output/f'{"selected" if name.endswith("best") else "last"}_{split}.json'
            p = panels[name][split] = read(path)
            lines.append(f'|{name}|{split}|{p["successes"]}/{p["total"]}|{p["mean_profile_mse"]:.6f}|'
                         f'{p["length_rmse_mm"]:.4f}|{p["velocity_rmse_mm_s"]:.4f}|{p["failures"]}|')
    lines += ['', '## Training', '', '| Model | Decisions | Equivalent20ms | Simulated seconds | Best decisions | Stop | Wall seconds incl final evaluation |',
              '|---|---:|---:|---:|---:|---|---:|']
    for name, summary, dt in zip(('small20', 'fresh5'), summaries, (.02, .005)):
        n = summary['trained_steps']
        lines.append(f'|{name}|{n}|{n*dt/.02:g}|{n*dt:g}|{summary["best_steps"]}|{summary["stop_reason"]}|{summary["elapsed_s"]:.1f}|')
    lines += ['', '## Unpassed train cases', '']
    for name in panels:
        lines.append(f'- {name}: '+', '.join(f'{c["name"]}@{c["start_frame"]}' for c in panels[name]['train']['cases'] if not c['passed']))
    lines += ['', '## Updates', '']
    for name, folder in (('small20', base), ('fresh5', output)):
        audits = [json.loads(s) for s in (folder/'updates.jsonl').read_text().splitlines()]
        lines.append(f'- {name}: {sum(a["accepted_steps"] for a in audits)} accepted updates; '
                     f'{sum(bool(a["rejected_kl"]) for a in audits)}/{len(audits)} rollouts with rejected updates; '
                     f'{len(read(folder/"summary.json").get("lr_backoffs", []))} backoffs.')
    lines += ['', '## Sampled test', '']
    for name, folder, prefix in (('small20', base, 'selected'), ('fresh5_best', output, 'selected'), ('fresh5_last', output, 'last')):
        p = read(folder/f'{prefix}_sampled.json')
        lines.append(f'- {name}: {p["successes"]}/{p["total"]}, M={p["mean_profile_mse"]:.6f}, failures={p["failures"]}.')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for name, s, dt in zip(('Small20 PPO', 'Fresh5 PPO'), summaries, (.02, .005)):
        x = [r['steps']*dt for r in s['history']]
        axes[0].plot(x, [r['m'] for r in s['history']], marker='.', label=name)
        axes[1].plot(x, [r['successes'] for r in s['history']], marker='.', label=name)
    axes[0].set(yscale='log', ylabel='Validation cost M')
    axes[1].set(ylabel='Validation pass / 8', ylim=(-.2, 8.3))
    for a in axes:
        a.set_xlabel('Training physical seconds'); a.grid(alpha=.3); a.legend()
    fig.savefig(output/'learning.png', dpi=160); fig.savefig(output/'learning.svg'); plt.close(fig)
    for split in ('train', 'test'):
        names = [c['name'] for c in panels['small20'][split]['cases'] if c['start_frame'] == 0]
        if split == 'train':
            names = [n for n in names if n.endswith('_2')]
        fig, axes = plt.subplots(len(names), 2, figsize=(11, 2.8*len(names)), squeeze=False, layout='constrained')
        for row, name in enumerate(names):
            for muscle in (0, 1):
                ax = axes[row, muscle]
                for label in ('small20', 'frozen5', 'fresh5_best', 'fresh5_last'):
                    c = next(c for c in panels[label][split]['cases'] if c['name'] == name and c['start_frame'] == 0)
                    x = np.asarray(c['samples'])
                    ax.plot(x[:, 0]-x[0, 0]+.02, x[:, 1+muscle]*1000, label=label, alpha=.8)
                    if label == 'small20':
                        ax.plot(x[:, 0]-x[0, 0]+.02, x[:, 5+muscle]*1000, 'k--', label='Reference')
                ax.set(title=f'{name}: {"upper" if muscle == 0 else "lower"} fiber', xlabel='Episode seconds', ylabel='Length mm')
                ax.grid(alpha=.3)
                if row == 0:
                    ax.legend(fontsize=8)
        fig.savefig(output/f'{split}_trajectories.png', dpi=150)
        fig.savefig(output/f'{split}_trajectories.svg'); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/muscle_length_fast/fresh5'))
    report(p.parse_args().output)
