"""Compare the success parent with best and last of the plateau continuation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import vertical_length_fast_continue as policy


def read(path):
    return json.loads(Path(path).read_text())


def report(folder):
    parent = Path('runs/muscle_length_fast/fresh5')
    s = read(folder/'summary.json')
    n0 = s['continuation_start_steps']
    panels = {}
    lines = ['# Продолжение5мс до плато', '',
        '| Модель | Split | Pass | M | Length RMSE, мм | Velocity RMSE, мм/с |',
        '|---|---|---:|---:|---:|---:|']
    for label, root, prefix in (('parent', parent, 'selected'), ('best', folder, 'selected'), ('last', folder, 'last')):
        panels[label] = {}
        for split in ('train', 'validation', 'test'):
            p = panels[label][split] = read(root/f'{prefix}_{split}.json')
            lines.append(f'|{label}|{split}|{p["successes"]}/{p["total"]}|{p["mean_profile_mse"]:.7f}|'
                         f'{p["length_rmse_mm"]:.4f}|{p["velocity_rmse_mm_s"]:.4f}|')
    lines += ['', f'Остановка: {s["stop_reason"]}; всего{s["trained_steps"]} решений, '
        f'новых{s["trained_steps"]-n0}; best{s["best_steps"]}.',
        f'Время продолжения с финальными оценками: {s["elapsed_s"]:.2f}с.', '',
        '| Общие решения | Стадия | Dev M | Dev pass | Train M | Train pass | Stale | LR | k |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    rows = s['history'][s['inherited_history_length']:]
    for r in rows:
        lines.append(f'|{r["steps"]}|{r["evaluated_phase"]}|{r["m"]:.7f}|{r["successes"]}/8|'
                     f'{r["train_m"]:.7f}|{r["train_successes"]}/24|{r["stale"]}|{r["lr"]:g}|{r["k"]:g}|')
    lines += ['', '| Исходный train-пропуск | Parent, мм | Best, мм | Last, мм |', '|---|---:|---:|---:|']
    missing = [c for c in panels['parent']['train']['cases'] if not c['passed']]
    for c in missing:
        values = []
        for label in ('parent', 'best', 'last'):
            x = next(x for x in panels[label]['train']['cases'] if (x['name'],x['start_frame'])==(c['name'],c['start_frame']))
            values.append(f'{max(x["length_rmse_m"])*1000:.4f} ({"pass" if x["passed"] else "fail"})')
        lines.append(f'|{c["name"]}@{c["start_frame"]}|'+'|'.join(values)+'|')
    lines += ['', '## Финальный motor noise', '']
    for label, root, prefix in (('parent', parent, 'selected'), ('best', folder, 'selected'), ('last', folder, 'last')):
        p = read(root/f'{prefix}_sampled.json')
        meta = read(root/f'{"best" if prefix == "selected" else "last"}.zip.metadata.json')
        candidate, _, _ = (policy.previous if label=='parent' else policy).load(root/f'{"best" if prefix == "selected" else "last"}.zip')
        concentration = candidate.concentration
        candidate.get_env().close()
        lines.append(f'- {label}: {p["successes"]}/{p["total"]}, M={p["mean_profile_mse"]:.7f}, k={concentration:g}; '
                     f'policy SHA={meta["policy_sha256"]}.')
    audits = [json.loads(r) for r in (folder/'updates.jsonl').read_text().splitlines()]
    lines += ['', f'Принято{sum(r["accepted_steps"] for r in audits)} updates, '
        f'KL-отказы в{sum(bool(r["rejected_kl"]) for r in audits)}/{len(audits)} rollout, '
        f'backoff{len(s.get("lr_backoffs",[]))}.']
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    x = [r['steps']*.005 for r in rows]
    for ax, split, field in ((axes[0], 'validation', 'm'), (axes[1], 'train', 'train_m')):
        y = [panels['parent'][split]['mean_profile_mse']]+[r[field] for r in rows]
        ax.plot([n0*.005]+x, y, '.-')
        ax.axvline(n0*.005, color='gray', ls='--', label='Continuation start')
        for event in s['events']:
            if event['kind']=='phase' and event['steps']>=n0:
                ax.axvline(event['steps']*.005, color='gray', alpha=.3)
                ax.text(event['steps']*.005, max(y), event['new'], rotation=90, va='top', fontsize=8)
        ax.set(yscale='log', xlabel='Total training physical seconds', ylabel=f'{split} cost M')
        ax.grid(alpha=.3)
    fig.savefig(folder/'learning.png', dpi=160); fig.savefig(folder/'learning.svg'); plt.close(fig)
    fig, axes = plt.subplots(len(missing), 2, figsize=(11, 2.8*len(missing)), squeeze=False, layout='constrained')
    for row, c in enumerate(missing):
        for muscle in (0,1):
            ax = axes[row,muscle]
            for label in ('parent','best','last'):
                case = next(x for x in panels[label]['train']['cases'] if (x['name'],x['start_frame'])==(c['name'],c['start_frame']))
                x = np.asarray(case['samples'])
                t = x[:,0]-x[0,0]+.02
                ax.plot(t, x[:,1+muscle]*1000, label=label)
                if label=='parent':
                    ax.plot(t, x[:,5+muscle]*1000, 'k--', label='Reference')
            ax.set(title=f'{c["name"]}@{c["start_frame"]}, {"upper" if muscle==0 else "lower"}',
                   xlabel='Episode seconds', ylabel='Fiber length mm')
            ax.grid(alpha=.3)
            if row==0: ax.legend(fontsize=8)
    fig.savefig(folder/'hard_cases.png', dpi=160); fig.savefig(folder/'hard_cases.svg'); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/muscle_length_fast/continued5'))
    report(p.parse_args().output)
