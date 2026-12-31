"""Frozen S tempo sensitivity and cross-reference scores on MD01 trajectories."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import motion_similarity as s
from myo.motion_similarity_ppo import read_similarity, similarity_path
from myo import vertical_five_skills_reference_start as native


BASE = native.ROOT / 'runs/motion_similarity_discovery/MD01'
OUT = BASE / 'tempo_audit'
LEVELS = np.array([.25, .4, .5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.])


def constant_windows(velocities_mm_s):
    t = -.02 * np.arange(16)
    return np.array([np.stack((v / 1000 * t / .05, np.full(16, v / 100)), -1).ravel()
                     for v in velocities_mm_s], dtype=np.float32)


@torch.no_grad()
def all_scores(model, histories):
    refs = model.encode(torch.as_tensor(s.canonical()))
    scores = []
    for start in range(0, len(histories), 2048):
        z = model.encode(torch.as_tensor(histories[start:start + 2048]))
        scores.append((1 - (z[:, None] - refs[None]).square().sum(-1) / 4).numpy())
    return np.concatenate(scores)


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    OUT.mkdir(exist_ok=True)
    sources = [BASE / 'evaluations.jsonl', similarity_path('family'), native.DATA]
    manifest = {str(p): s.sha(p) for p in sources}
    model = read_similarity('family').eval().requires_grad_(False)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    velocities = np.linspace(-24, 24, 481)
    curve = all_scores(model, constant_windows(velocities))
    np.savez_compressed(OUT / 'speed_sweep.npz', speeds_mm_s=velocities, scores=curve)
    np.testing.assert_allclose(np.diag(all_scores(model, s.canonical())), 1, atol=1e-6, rtol=0)

    histories, metadata, slices = [], [], []
    for skill in range(1, 5):
        begin = len(histories)
        histories.extend(constant_windows(LEVELS * s.SPEEDS[skill] * 1000))
        metadata.extend(dict(skill=skill, ratio=float(r), relative_speed_error=float(abs(r - 1))) for r in LEVELS)
        slices.append((begin, len(histories)))
    histories = np.asarray(histories)
    probe_scores = all_scores(model, histories)
    known_pairs, rankings = [], {}
    for skill, (begin, end) in enumerate(slices, 1):
        counts = {scope: dict(correct=0, inverted=0, flat=0) for scope in ('all', 'same_side')}
        for i in range(begin, end):
            for j in range(i + 1, end):
                ei, ej = metadata[i]['relative_speed_error'], metadata[j]['relative_speed_error']
                if abs(ei - ej) < 1e-8:
                    continue
                good, bad = (i, j) if ei < ej else (j, i)
                gap = float(probe_scores[good, skill] - probe_scores[bad, skill])
                result = 'flat' if abs(gap) <= 1e-4 else 'correct' if gap > 0 else 'inverted'
                same_side = bool((metadata[i]['ratio'] - 1) * (metadata[j]['ratio'] - 1) >= 0)
                counts['all'][result] += 1
                if same_side:
                    counts['same_side'][result] += 1
                known_pairs.append(dict(skill=skill, better_index=good, worse_index=bad,
                                        S_gap=gap, order=result, same_side=same_side))
        rankings[s.NAMES[skill]] = counts
    # These are analytical probes, not a split training/evaluation corpus.
    np.savez_compressed(OUT / 'tempo_probes.npz', histories=histories,
                        references=s.canonical()[[r['skill'] for r in metadata]], scores=probe_scores)
    s.write(OUT / 'known_order_pairs.json', dict(examples=metadata, pairs=known_pairs,
        criterion='Absolute relative speed error, constant coherent q/v windows only; equal errors skipped',
        status='Diagnostic probes only; no fitting and no independent held-out dataset'))

    panels = [json.loads(line) for line in (BASE / 'evaluations.jsonl').read_text().splitlines()]
    records, windows = [], []
    for panel in panels:
        for case in panel['cases']:
            a = np.asarray(case['burnin'] + case['samples'], dtype=float)
            h = np.stack([(a[i - 15:i + 1, 1:3][::-1].astype(np.float32) / [.05, .1]).astype(np.float32).ravel()
                          for i in range(20, 45)])
            windows.extend(h)
            records.append(dict(steps=panel['steps'], skill=case['skill'], name=case['name'],
                split=case['split'], context=case['context'], passed=case['passed'],
                v_mean_mm_s=case['v_mean_mm_s'], v_rmse_mm_s=case['v_rmse_mm_s'],
                mean_velocity_seen_by_S_mm_s=float(h.reshape(-1, 16, 2)[:, :, 1].mean() * 100),
                saved_S=case['window_score']))
    scores = all_scores(model, np.asarray(windows)).reshape(len(records), 25, 5)
    errors = []
    for record, values in zip(records, scores):
        means = values.mean(0)
        k = record['skill']
        errors.append(abs(float(means[k]) - record['saved_S']))
        record.update(scores=means.tolist(), highest_reference=s.NAMES[int(means.argmax())])
    assert max(errors) < 2e-6
    s.write(OUT / 'actual_case_scores.json', records)

    coverage = {}
    data = native.read_data()
    for split in ('train', 'dev'):
        bank = s.bank(data, split).numpy()
        coverage[split] = {}
        for k, name in enumerate(s.NAMES):
            speed = bank[k].reshape(-1, 16, 2)[:, :, 1].mean(1) * 100
            coverage[split][name] = dict(min_mm_s=float(speed.min()), max_mm_s=float(speed.max()),
                                        mean_mm_s=float(speed.mean()), windows=len(speed))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    for ax, sign, ids in ((axes[0], 1, (1, 3)), (axes[1], -1, (2, 4))):
        mask = velocities * sign >= 0
        for k in ids:
            ax.plot(velocities[mask] * sign, curve[mask, k], label=f'Reference: {s.NAMES[k]}')
        for target in (5, 12):
            ax.axvline(target, color='grey', ls=':', lw=.7)
        ax.set(xlabel='Performed speed magnitude, mm/s', ylabel='S (not probability)',
               title='Upward' if sign == 1 else 'Downward', ylim=(0, 1.02), xlim=(0, 24))
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    chosen = []
    for key in (('train', 2, 0), ('train', 3, 2), ('train', 4, 2)):
        for step in (139264, 393216):
            chosen.append(next(r for r in records if r['steps'] == step and
                               (r['split'], r['skill'], r['context']) == key))
    matrix = np.array([r['scores'] for r in chosen])
    axes[2].imshow(matrix, aspect='auto', vmin=0, vmax=1, cmap='viridis')
    axes[2].set_xticks(range(5), s.NAMES, rotation=40, ha='right')
    axes[2].set_yticks(range(6), [f"{r['name']} {'best' if r['steps'] == 139264 else 'last'}" for r in chosen])
    for i in range(6):
        for j in range(5):
            axes[2].text(j, i, f'{matrix[i,j]:.3f}', ha='center', va='center', fontsize=8,
                         color='black' if matrix[i, j] > .55 else 'white')
    axes[2].set(title='Actual 300ms windows vs all references', xlabel='Reference')
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'tempo_scores.{ext}', dpi=150)
    plt.close(fig)
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert manifest == {str(p): s.sha(p) for p in sources}
    result = dict(unchanged_inputs=manifest, recomputed_cases=len(records), windows=len(windows),
        max_saved_reward_error=max(errors), synthetic_rankings=rankings, original_data_coverage=coverage,
        representative_cases=chosen, S_updates=0, PPO_updates=0,
        limits='Frozen diagnosis; rankings use a declared speed-error criterion, not blind labels. '
               'Kinematically coherent synthetic windows are not new physically simulated trajectories. '
               'High S is not a calibrated percentage of correct execution.')
    s.write(OUT / 'audit.json', result)
    print(json.dumps({k: result[k] for k in ('recomputed_cases', 'windows', 'max_saved_reward_error',
                                            'synthetic_rankings', 'S_updates', 'PPO_updates')}), flush=True)


if __name__ == '__main__':
    main()
