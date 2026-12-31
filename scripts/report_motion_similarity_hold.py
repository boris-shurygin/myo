"""Verify MH01 selection and its prospective gate before any PPO use."""
from __future__ import annotations

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from myo import motion_similarity as s
from scripts import study_motion_similarity_hold as study
from scripts.audit_motion_similarity_tempo import constant_windows, all_scores


@torch.no_grad()
def main():
    torch.set_num_threads(1); torch.set_flush_denormal(True)
    out = study.BASE/'MH01'
    config = json.loads((out/'protocol.json').read_text())['identity']
    for path, digest in config['sources'].items():
        assert s.sha(study.ROOT/path) == digest
    summary = json.loads((out/'summary.json').read_text())
    assert summary['status'] == 'complete'
    speeds = np.linspace(-30, 30, 601)
    windows = constant_windows(speeds)
    curves, rows, gates, shared = {}, [], {}, {}
    dev = s.bank(study.native.read_data(), 'dev')
    data = torch.load(out/'tempo_data.pt', weights_only=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for seed in (0, 1):
        old = {r['step']: r for r in map(json.loads, (study.ROOT/f'runs/motion_similarity_tempo/MT01/seed{seed}_tempo/evaluations.jsonl').read_text().splitlines())}
        new = {r['step']: r for r in map(json.loads, (out/f'seed{seed}_control/evaluations.jsonl').read_text().splitlines())}
        common = sorted(old.keys() & new.keys())
        for step in common:
            assert old[step]['family'] == new[step]['family'] and old[step]['tempo'] == new[step]['tempo']
        shared[str(seed)] = dict(exact_MT01_control_panels=len(common), through_step=max(common))
        ctrl = summary['evaluations'][f'seed{seed}_control']['best']
        for arm in ('control', 'hold'):
            key = f'seed{seed}_{arm}'
            evaluations = list(map(json.loads, (out/key/'evaluations.jsonl').read_text().splitlines()))
            axes[seed, 0].plot([r['step'] for r in evaluations], [r['M'] for r in evaluations], label=arm)
            axes[seed, 0].set_yscale('log'); axes[seed, 0].set_title(f'Seed {seed}: dev hinge sum')
            for tag in ('best', 'last'):
                name = f'{key}/{tag}'
                model, _, _, state = s.load(out/key/f'{tag}.pt', study.arm_identity(config, seed, arm))
                actual = study.h.metrics(model, dev, data['physical_dev'], data['hold_dev'])
                saved = summary['evaluations'][key][tag]
                assert actual == saved['dev']
                curves[name] = values = all_scores(model, windows)
                scores = values[:, 0]
                eligible = abs(speeds[:, None]) + 3 - 1e-8 <= abs(speeds[None, :])
                inversion = scores[None, :] - scores[:, None]
                maximum = float(inversion[eligible].max())
                tails = {str(v): float(scores[np.argmin(abs(speeds-v))]) for v in (-30,-24,-12,-3,0,3,12,24,30)}
                physical = saved['physical']['0.0001']['physical']
                protected = {k: v['correct']/v['eligible'] >= ctrl['physical']['0.0001']['physical'][k]['correct']/ctrl['physical']['0.0001']['physical'][k]['eligible']-.1 for k,v in physical.items()}
                gate = dict(dev_hold=actual['hold']['correct']/actual['hold']['total']>=.95,
                    dev_tempo=actual['tempo']['correct']/actual['tempo']['total']>=.95,
                    family=actual['family']['family_relations']>=.9,
                    own=min(actual['family']['own_top1'])>=.95,
                    dense_hold=maximum<=.01,
                    tails=tails['-24']<tails['-12'] and tails['24']<tails['12'] and abs(tails['0']-1)<1e-6,
                    physical=all(protected.values()))
                gates[name] = dict(**gate, passed=all(gate.values()), max_hold_inversion=maximum, protected=protected)
                rows.append(dict(name=name, step=state['step'], dev=actual, tails=tails, max_hold_inversion=maximum,
                    physical_correct=sum(v['correct'] for v in physical.values()), physical_total=sum(v['eligible'] for v in physical.values()),
                    synthetic=saved['synthetic_order'], gate=gates[name]))
                if tag == 'best':
                    axes[seed, 1].plot(speeds, scores, label=arm)
        axes[seed, 1].set_title(f'Seed {seed}: S(hold), best'); axes[seed, 1].set_xlabel('Velocity, mm/s')
        for ax in axes[seed]: ax.legend(); ax.grid(alpha=.25)
    fig.savefig(out/'hold_learning.png', dpi=150); fig.savefig(out/'hold_learning.svg'); plt.close(fig)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.5), constrained_layout=True)
    for k, ax in enumerate(axes):
        for name, values in curves.items():
            if name.endswith('/best'): ax.plot(speeds, values[:,k], label=name)
        ax.set_title(study.native.NAMES[k]); ax.set_xlabel('Velocity, mm/s'); ax.set_ylim(-.02,1.02); ax.grid(alpha=.25)
    axes[-1].legend(fontsize=6)
    fig.savefig(out/'all_skill_curves.png', dpi=150); plt.close(fig)
    selected = out/'seed0_hold/best.pt'
    gate = dict(passed=all(gates[f'seed{seed}_hold/best']['passed'] for seed in (0,1)),
        selected=str(selected.relative_to(study.ROOT)), selected_sha=s.sha(selected),
        sources=config['sources'], checks=gates, selection='seed0 fixed before fitting; both seeds must pass')
    s.write(out/'gate.json',gate)
    s.write(out/'analysis.json',dict(rows=rows, shared_control_prefix=shared, gate=gate,
        summary_pairs=summary['pairs'],elapsed_s=summary['elapsed_s']))
    np.savez_compressed(out/'speed_curves.npz',speeds_mm_s=speeds,**curves)
    print(json.dumps(dict(gate_passed=gate['passed'],rows=[{k:r[k] for k in ('name','step','tails','max_hold_inversion','physical_correct')} for r in rows]),indent=2))


if __name__ == '__main__': main()
