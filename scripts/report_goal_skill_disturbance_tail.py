"""Report unchanged-policy continuations of the six-second recovery failures."""
from __future__ import annotations

import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import goal_skill_disturbance as d

OUT = d.OUT / 'tail12'


def trace(row):
    with np.load(OUT / row['trace']) as arrays:
        return arrays['rows'].copy(), arrays['fine'].copy()


def main():
    final = json.loads((OUT / 'final.json').read_text())
    if final['status'] == 'not_needed':
        print('No six-second failures required a tail', flush=True)
        return
    assert final['status'] == 'complete' and final['frozen_unchanged']
    contract = final['protocol']
    assert d.u.similarity.sha(d.OUT / 'final.json') == contract['parent_result_sha']
    for path, digest in contract['sources'].items():
        assert d.u.similarity.sha(d.ROOT / path) == digest, path
    parent = json.loads((d.OUT / 'final.json').read_text())
    original = {r['id']:r for r in parent['controls'] + parent['cases']}
    force = [r for r in final['cases'] if not r['control']]
    controls = [r for r in final['cases'] if r['control']]
    assert [r['id'] for r in force] == contract['selected_ids']
    table = []
    for row in final['cases']:
        assert d.u.similarity.sha(OUT / row['trace']) == row['trace_sha']
        a, f = trace(row)
        old = original[row['id']]
        assert d.u.similarity.sha(d.OUT / old['trace']) == old['trace_sha']
        with np.load(d.OUT / old['trace']) as arrays:
            np.testing.assert_array_equal(a[:len(arrays['rows'])], arrays['rows'])
            np.testing.assert_allclose(f[:len(arrays['fine'])], arrays['fine'], rtol=0, atol=1e-12)
        if not row['control']:
            table.append(dict(id=row['id'], force_N=row['pulse']['force_N'],
                duration_s=row['pulse']['duration_s'], onset_s=row['pulse']['onset_s'],
                passed6=old['passed'], passed12=row['passed12'],
                error6_mm=old['final_error_mm'], error12_mm=row['final_error_mm'],
                v_error6_mm_s=old['final_v_error_mm_s'], v_error12_mm_s=row['final_v_error_mm_s'],
                recovery_after_force_s=row['recovery_delay_s']))
    with (OUT / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    selected = [max(force, key=lambda r:abs(original[r['id']]['final_error_mm'])),
                min(force, key=lambda r:abs(original[r['id']]['final_error_mm']))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    for ax, row in zip(axes, selected):
        a, _ = trace(row)
        control = next(c for c in controls if c['task']['name'] == row['task']['name'])
        b, _ = trace(control)
        onset, duration = row['pulse']['onset_s'], row['pulse']['duration_s']
        ax.plot(a[:, 0], a[:, 1]*1000, label='С воздействием, без reset', linewidth=2)
        ax.plot(b[:, 0], b[:, 1]*1000, ':', label='Без воздействия', linewidth=1.6)
        ax.plot(b[:, 0], b[:, 3]*1000, '--', color='black', label='Заданная цель', linewidth=1.4)
        ax.axvspan(onset, onset+duration, color='orange', alpha=.18, label='Действует сила')
        ax.axvline(6., color='purple', linestyle=':', label='Исходная граница 6 с')
        ax.axvspan(11.5, 12., color='green', alpha=.08)
        q = row['task']['end_m']*1000
        ax.set(title=f"Цель {q:g} мм; {row['pulse']['force_N']:+g} Н × {duration*1000:g} мс",
               xlabel='Время задачи, с', ylabel='Координата, мм', xlim=(0, 12))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle('Те же веса и первые 6 секунд: продолжение до 12 секунд')
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'continuation_positions.{ext}', dpi=150)
    plt.close(fig)
    delays = [r['recovery_delay_s'] for r in force if r['recovery_delay_s'] is not None]
    tails = {r['id']:r for r in force}
    all_delays = [r['recovery_delay_s'] if r['recovery_delay_s'] is not None else
                  tails[r['id']]['recovery_delay_s'] for r in parent['cases']]
    assert all(value is not None for value in all_delays)
    result = dict(selected=len(force), passed12=sum(r['passed12'] for r in force),
        controls=len(controls), controls_passed12=sum(r['passed12'] for r in controls),
        native_failures=sum(r['native_failed'] for r in final['cases']),
        first6_exact=True, frozen_unchanged=True,
        median_recovery_after_force_s=float(np.median(delays)) if delays else None,
        maximum_recovery_after_force_s=max(delays) if delays else None,
        first_recovery_all_cases=dict(total=len(all_delays),
            median_after_force_s=float(np.median(all_delays)), maximum_after_force_s=max(all_delays),
            latest_confirmation_task_time_s=max(r['pulse']['onset_s']+r['pulse']['duration_s']+delay+.5
                for r,delay in zip(parent['cases'],all_delays))),
        cases=table,
        scope='Only the original six-second failures plus8 zero-force controls; not all512 at12s')
    d.u.similarity.write(OUT / 'analysis.json', result)
    print(json.dumps({k:v for k,v in result.items() if k != 'cases'}), flush=True)


if __name__ == '__main__':
    main()
