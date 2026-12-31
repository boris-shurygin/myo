"""Posthoc comparison of MT01 labels, reward contrast, and frozen physical panels."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import motion_similarity as s
from myo.motion_similarity_ppo import read_similarity
from scripts import study_motion_similarity_tempo as study
from scripts.audit_motion_similarity_tempo import constant_windows, all_scores


@torch.no_grad()
def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    out = study.BASE / 'MT01'
    config = json.loads((out / 'protocol.json').read_text())['identity']
    for path, digest in config['sources'].items():
        assert s.sha(study.ROOT / path) == digest
    result = json.loads((out / 'summary.json').read_text())
    assert result['status'] == 'complete'
    shared = {}
    for seed in (0, 1):
        old_path = study.ROOT / f'runs/motion_similarity/MS01/seed{seed}_family/evaluations.jsonl'
        old = {r['step']: r for r in map(json.loads, old_path.read_text().splitlines())}
        new = {r['step']: r['family'] for r in map(json.loads,
               (out / f'seed{seed}_control/evaluations.jsonl').read_text().splitlines())}
        common = sorted(old.keys() & new.keys())
        for step in common:
            for name, value in new[step].items():
                assert old[step][name] == value
        shared[str(seed)] = dict(exact_family_panels=len(common), through_step=max(common), old_log_sha=s.sha(old_path))
    s.write(out / 'shared_control_prefix.json', shared)
    data = torch.load(out / 'tempo_data.pt', weights_only=False)
    dev = s.bank(study.native.read_data(), 'dev')
    models = {'historical family S': read_similarity('family').eval()}
    gates, rows = {}, []
    for seed in (0, 1):
        control = result['evaluations'][f'seed{seed}_control']['best']
        for arm in ('control', 'tempo'):
            key = f'seed{seed}_{arm}'
            for tag in ('best', 'last'):
                model, _, _, state = s.load(out / key / f'{tag}.pt', study.arm_identity(config, seed, arm))
                actual = study.t.metrics(model, dev, data['physical_dev'])
                saved = result['evaluations'][key][tag]
                assert abs(actual['M'] - saved['dev']['M']) < 1e-10
                assert actual['tempo'] == saved['dev']['tempo']
                model.eval().requires_grad_(False)
                models[f'{key}/{tag}'] = model
                family, tempo = actual['family'], actual['tempo']
                physical = saved['physical']['0.0001']['physical']
                protected = {}
                for name, value in physical.items():
                    reference = control['physical']['0.0001']['physical'][name]
                    protected[name] = value['correct'] / value['eligible'] >= reference['correct'] / reference['eligible'] - .1
                gate = dict(dev_tempo=tempo['correct'] / tempo['total'] >= .95,
                            family=family['family_relations'] >= .9,
                            own=min(family['own_top1']) >= .95,
                            synthetic_inversions=saved['synthetic_order']['inverted'] <= control['synthetic_order']['inverted'],
                            physical=all(protected.values()))
                gates[f'{key}/{tag}'] = dict(**gate, passed=all(gate.values()), protected=protected)
                rows.append(dict(seed=seed, arm=arm, tag=tag, step=state['step'], M=actual['M'],
                    tempo_correct=tempo['correct'], tempo_total=tempo['total'], tempo_hinge=tempo['M'],
                    mean_S_gap=tempo['mean_S_gap'], family=family['family_relations'], own=family['own_top1'],
                    synthetic=saved['synthetic_order'],
                    physical_correct=sum(r['correct'] for r in physical.values()),
                    physical_total=sum(r['eligible'] for r in physical.values()),
                    physical_families=physical, primary_fast_up=saved['physical']['0.0001']['fast_up']))
    velocities = np.linspace(-24, 24, 481)
    histories = constant_windows(velocities)
    curves, contrasts = {}, {}
    for name, model in models.items():
        curves[name] = all_scores(model, histories)
        v = all_scores(model, constant_windows([6, 8.4, 10.8, 12, 13.2, 16.8, 24]))[:, 3]
        contrasts[name] = dict(fast_up_speeds=[6, 8.4, 10.8, 12, 13.2, 16.8, 24], scores=v.tolist(),
                               gap_8_4_vs_16_8=float(v[1] - v[5]))
    tail_diagnostics = {}
    for name, values in curves.items():
        tail_diagnostics[name] = {str(speed): float(values[np.argmin(abs(velocities-speed)), 0])
                                  for speed in (-24, -20, -12, -5, 0, 5, 12, 20, 24)}
    np.savez_compressed(out / 'speed_curves.npz', speeds_mm_s=velocities, **curves)

    ps = [json.loads(line) for line in (study.ROOT / 'runs/motion_similarity_discovery/MD01/evaluations.jsonl').read_text().splitlines()]
    actual_windows, cases = [], []
    for panel in ps:
        if panel['steps'] not in (139264, 393216):
            continue
        for case in panel['cases']:
            a = np.asarray(case['burnin'] + case['samples'], float)
            h = np.stack([(a[i-15:i+1, 1:3][::-1].astype(np.float32)/[.05,.1]).astype(np.float32).ravel()
                          for i in range(20, 45)])
            actual_windows.extend(h)
            cases.append(dict(step=panel['steps'], skill=case['skill'], split=case['split'], context=case['context'],
                              v_mean_mm_s=case['v_mean_mm_s'], rmse=case['v_rmse_mm_s']))
    actual_windows = np.asarray(actual_windows)
    for name, model in models.items():
        values = all_scores(model, actual_windows).reshape(len(cases), 25, 5).mean(1)
        for case, value in zip(cases, values):
            case.setdefault('scores', {})[name] = value.tolist()
    s.write(out / 'analysis.json', dict(rows=rows, gates=gates, contrasts=contrasts, physical_cases=cases,
        hold_tail_diagnostics=tail_diagnostics,
        shared_control_prefix=shared,
        external_panel_sha={name: s.sha(study.ROOT / f'runs/five_D_degradation/FD02/{name}')
                            for name in ('records.json', 'windows_scores.npz')},
        note='No PPO, fresh S-only matched pairs; diagnostic probes are not blind tests'))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for seed in (0, 1):
        for arm, style in (('control', '--'), ('tempo', '-')):
            records = [json.loads(line) for line in (out / f'seed{seed}_{arm}/evaluations.jsonl').read_text().splitlines()]
            x = np.array([r['step'] for r in records]) / 1000
            label = f'seed{seed} {arm}'
            axes[0,0].plot(x, [max(r['M'], 1e-8) for r in records], style, label=label)
            axes[0,1].plot(x, [100*r['tempo']['correct']/r['tempo']['total'] for r in records], style, label=label)
            axes[1,0].plot(x, [100*min(r['family']['own_top1']) for r in records], style, label=label)
            axes[1,1].plot(x, [r['tempo']['mean_S_gap'] for r in records], style, label=label)
    axes[0,0].set(ylabel='Common dev M', yscale='log')
    axes[0,1].set(ylabel='Dev tempo correct, %')
    axes[1,0].set(ylabel='Worst identity own top-1, %')
    axes[1,1].set(ylabel='Mean dev S(better)-S(worse)')
    for ax in axes.flat:
        ax.set_xlabel('S updates, thousands'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    for ext in ('png', 'svg'):
        fig.savefig(out / f'learning.{ext}', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for seed in (0, 1):
        for col, k in enumerate((3, 4)):
            ax = axes[seed, col]
            mask = velocities >= 0 if k == 3 else velocities <= 0
            for name, style in (('historical family S', ':'), (f'seed{seed}_control/best', '--'), (f'seed{seed}_tempo/best', '-')):
                ax.plot(abs(velocities[mask]), curves[name][mask, k], style, label=name)
            ax.axvline(12, color='grey', ls=':', lw=.7)
            ax.set(title=f'Seed{seed}: {s.NAMES[k]} reference', xlabel='Performed speed magnitude, mm/s',
                   ylabel='S (not probability)', ylim=(0, 1.02), xlim=(0,24))
            ax.grid(alpha=.2); ax.legend(fontsize=8)
    for ext in ('png', 'svg'):
        fig.savefig(out / f'speed_curves.{ext}', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for seed, ax in enumerate(axes):
        for name, style in (('historical family S', ':'), (f'seed{seed}_control/best', '--'), (f'seed{seed}_tempo/best', '-')):
            ax.plot(velocities, curves[name][:, 0], style, label=name)
        ax.set(title=f'Seed{seed}: hold reference, additional tail diagnostic',
               xlabel='Performed constant speed, mm/s', ylabel='S (not probability)', ylim=(0, 1.02))
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    for ext in ('png', 'svg'):
        fig.savefig(out / f'hold_tail.{ext}', dpi=150)
    plt.close(fig)
    print(json.dumps(dict(rows=rows, gates=gates)), flush=True)


if __name__ == '__main__':
    main()
