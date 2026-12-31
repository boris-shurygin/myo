"""Plot measured load coordinates for the four moving skill codes; no simulation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/motion_similarity_hold_ppo/MHP01'
CONTROL = ROOT/'runs/motion_similarity_discovery/MD01'
REFERENCE_DATA = ROOT/'runs/five_skills/K5T01/data.pt'
TITLES = {1:'Подъём', 2:'Спуск', 3:'Быстрый подъём', 4:'Быстрый спуск'}
COLORS = {1:'tab:blue', 2:'tab:orange', 3:'tab:green', 4:'tab:red'}


def position_trace(case):
    trace = np.asarray(case['burnin'] + case['samples'], dtype=float)
    np.testing.assert_array_equal(trace[:, 13], np.arange(1, 46))
    assert np.isfinite(trace[:, 1]).all()
    # Column 13 is the episode control step; column 0 is absolute world time.
    time_ms = np.r_[0., trace[:, 13] * 20.]
    coordinate_mm = np.r_[case['q0_mm'], trace[:, 1] * 1000.]
    return time_ms, coordinate_mm


def main():
    torch.set_num_threads(1)
    current_path, old_path = OUT/'final.json', CONTROL/'final.json'
    current, old = [json.loads(p.read_text()) for p in (current_path, old_path)]
    bank = torch.load(REFERENCE_DATA, map_location='cpu', weights_only=False)
    references = np.asarray(bank['references']).reshape(5, 21, 2) * [.05, .1]
    reference_times = np.linspace(0., .4, 21)
    speeds = references[:, :, 1].mean(axis=1)
    np.testing.assert_allclose(references[:, :, 1], np.repeat(speeds[:, None], 21, axis=1), atol=1e-9, rtol=0)
    np.testing.assert_allclose(references[:, :, 0] - references[:, :1, 0],
                               speeds[:, None] * reference_times, atol=1e-9, rtol=0)
    cases = [c for c in current['best']['test']['cases'] if c['skill'] in TITLES]
    assert len(cases) == 8
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    records = []
    for context, ax in enumerate(axes):
        selected = sorted((c for c in cases if c['context'] == context), key=lambda c:c['skill'])
        starts = [c['q0_mm'] for c in selected]
        np.testing.assert_allclose(starts, starts[0], atol=1e-10, rtol=0)
        for case in selected:
            time_ms, coordinate_mm = position_trace(case)
            ax.plot(time_ms, coordinate_mm, color=COLORS[case['skill']], linewidth=2,
                    label=f"{TITLES[case['skill']]} ({case['name']})")
            # The stored canonical code is a straight constant-speed segment.
            # Translate its origin to the rollout q0 and continue the same segment.
            reference_mm = case['q0_mm'] + speeds[case['skill']] * time_ms
            ax.plot(time_ms, reference_mm, color=COLORS[case['skill']],
                    linestyle='--', linewidth=1.6, alpha=.9)
            records.append(dict(skill=case['name'], context=context, time_ms=time_ms.tolist(),
                                coordinate_mm=coordinate_mm.tolist(), reference_mm=reference_mm.tolist(),
                                displacement_mm=float(coordinate_mm[-1]-coordinate_mm[0])))
        ax.set(title=f'Начальная координата {starts[0]:.2f} мм', xlabel='Время с начала эпизода, мс',
               ylabel='Координата груза, мм', xlim=(0, 900))
        handles=[Line2D([0],[0],color=COLORS[k],label=TITLES[k],linewidth=2) for k in TITLES]
        handles += [Line2D([0],[0],color='black',linestyle=style,label=label)
                    for style,label in (('-','Сеть'),('--','Эталон'))]
        ax.grid(alpha=.25); ax.legend(handles=handles,fontsize=8,ncol=2)
    fig.suptitle(f"Новая сеть и канонические эталоны: четыре кода, best {current['best']['steps']}")
    for basename in ('test_movement_positions', 'test_movement_positions_with_references'):
        for ext in ('png', 'svg'):
            fig.savefig(OUT/f'{basename}.{ext}', dpi=160)
    plt.close(fig)

    for skill, title in TITLES.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True)
        for case in cases:
            if case['skill'] != skill:
                continue
            ax = axes[case['context']]
            previous = next(c for c in old['best']['test']['cases']
                            if c['skill'] == skill and c['context'] == case['context'])
            for row, label, style in ((previous, 'Прежняя сеть MD01', ':'), (case, 'Новая сеть MHP01', '-')):
                ax.plot(*position_trace(row), style, label=label, linewidth=1.8)
            time_ms, _ = position_trace(case)
            ax.plot(time_ms,case['q0_mm']+speeds[skill]*time_ms,'--',color='crimson',
                    label='Канонический эталон',linewidth=1.6)
            ax.set(title=f"Начальная координата {case['q0_mm']:.2f} мм",
                   xlabel='Время с начала эпизода, мс', ylabel='Координата груза, мм', xlim=(0, 900))
            ax.grid(alpha=.25); ax.legend(fontsize=8)
        fig.suptitle(f'{title}: координата груза во времени')
        name = next(c['name'] for c in cases if c['skill'] == skill)
        for ext in ('png', 'svg'):
            fig.savefig(OUT/f'test_{name}_positions.{ext}', dpi=160)
        plt.close(fig)
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(source_final_SHA=digest(current_path), control_final_SHA=digest(old_path),
                    canonical_data_SHA=digest(REFERENCE_DATA), reference_speeds_m_s=speeds.tolist(),
                    plot_script_SHA=digest(Path(__file__)), policy='MHP01 best', split='test',
                    columns='episode step13 *20ms; physical position1 *1000mm/m',
                    reference='stored canonical q/v; q(t)=rollout q0 + v_reference*t; constant-speed extension of 0.4s segment to 0.9s',
                    reference_position_imposed=False, simulations=0, traces=records)
    (OUT/'movement_positions.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(status='complete', coordinate_traces=len(records), simulations=0,
                         displacements_mm=[dict(skill=r['skill'],context=r['context'],dq=r['displacement_mm']) for r in records]), indent=2))


if __name__ == '__main__':main()
