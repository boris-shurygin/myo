"""Summarize physical recovery, coverage exits and matched force controls."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from myo import goal_skill_disturbance as d


def aggregate(cases):
    delays = [r['recovery_delay_s'] for r in cases if r['passed'] and r['recovery_delay_s'] is not None]
    return dict(total=len(cases), passed=sum(r['passed'] for r in cases),
        native_failures=sum(r['native_failed'] for r in cases),
        coverage_exits=sum(r['coverage_exit'] for r in cases),
        strict_parent_passed=sum(r['strict_parent_passed'] for r in cases),
        final_style_passed=sum(r['final_style'] is not None and r['final_style'] >= .8 for r in cases),
        recovered_then_lost=sum(r['recovery_delay_s'] is not None and not r['passed'] for r in cases),
        median_recovery_s=float(np.median(delays)) if delays else None,
        maximum_recovery_s=max(delays) if delays else None,
        median_peak_control_deviation_mm=float(np.median([r['peak_control_deviation_mm'] for r in cases])),
        maximum_peak_control_deviation_mm=max(r['peak_control_deviation_mm'] for r in cases))


def cell(cases, onset, sign, force, duration):
    return [r for r in cases if r['pulse']['onset_s'] == onset and
            r['pulse']['force_N'] == sign*force and r['pulse']['duration_s'] == duration]


def heatmap(cases, field, title, filename, *, recovery=False):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    grids = []
    for onset in d.ONSETS:
        for sign in (-1, 1):
            grids.append(np.array([[aggregate(cell(cases, onset, sign, force, duration))[field]
                                    for force in d.FORCES] for duration in d.DURATIONS], dtype=float))
    maximum = max((np.nanmax(a) for a in grids if np.isfinite(a).any()), default=1.) if recovery else 8
    maximum = max(maximum, .02) if recovery else maximum
    for ax, grid, (onset, sign) in zip(axes.ravel(), grids,
                                     [(t, s) for t in d.ONSETS for s in (-1, 1)]):
        cmap = plt.get_cmap('viridis' if recovery else 'RdYlGn_r' if field == 'coverage_exits' else 'RdYlGn').copy()
        cmap.set_bad('#dddddd')
        im = ax.imshow(np.ma.masked_invalid(grid), vmin=0, vmax=maximum, cmap=cmap, aspect='auto')
        for i in range(len(d.DURATIONS)):
            for j in range(len(d.FORCES)):
                value = grid[i, j]
                label = '—' if not np.isfinite(value) else f'{value:.2f}' if recovery else f'{int(value)}/8'
                white = np.isfinite(value) and (value < maximum*.45 if recovery else
                                                value < maximum*.2 or value > maximum*.8)
                ax.text(j, i, label, ha='center', va='center', fontsize=11,
                        color='white' if white else 'black')
        ax.set(xticks=range(4), xticklabels=[f'{f:g}' for f in d.FORCES],
               yticks=range(4), yticklabels=[f'{t*1000:g}' for t in d.DURATIONS],
               xlabel='Модуль внешней силы, Н', ylabel='Длительность, мс',
               title=f"{'Вниз' if sign < 0 else 'Вверх'}, начало {onset:g} с")
        ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
        ax.grid(which='minor', color='white', alpha=.35, linewidth=.6)
        ax.tick_params(which='minor', bottom=False, left=False)
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Секунды, среди успешных' if recovery else 'Эпизодов из восьми')
    fig.suptitle(title)
    for ext in ('png', 'svg'):
        fig.savefig(d.OUT / f'{filename}.{ext}', dpi=150)
    plt.close(fig)


def load_trace(row):
    with np.load(d.OUT / row['trace']) as arrays:
        return arrays['rows'].copy(), arrays['fine'].copy()


def main():
    final = json.loads((d.OUT / 'final.json').read_text())
    if final['status'] != 'complete' or not final['frozen_unchanged']:
        raise ValueError('Finish the full frozen evaluation before reporting')
    cases, controls = final['cases'], final['controls']
    assert len(cases) == 512 and len({r['id'] for r in cases}) == 512
    for source, digest in final['protocol']['sources'].items():
        assert d.u.similarity.sha(d.ROOT / source) == digest, source
    assert d.u.similarity.sha(d.UPPER) == final['protocol']['parent_sha'] == d.UPPER_SHA
    audit = dict(cases=0, middle_frames=0, fine_frames=0, max_impulse_error=0., max_cost_error=0.,
                 max_reward_error=0., max_goal_error=0.)
    for row in controls+cases:
        assert d.u.similarity.sha(d.OUT / row['trace']) == row['trace_sha']
        a, f = load_trace(row)
        task = d.u.Task(**row['task'])
        goal = np.asarray([task.reference(t) for t in a[:, 0]])
        cost = ((a[:, 1]-goal[:, 0])/.005)**2+.25*((a[:, 2]-goal[:, 1])/.010)**2
        reward = -np.minimum(cost, 25)+.15*a[:, 8]
        np.testing.assert_allclose(a[:, 3:5], goal, rtol=0, atol=1e-14)
        np.testing.assert_allclose(a[:, 10], cost, rtol=0, atol=1e-9)
        np.testing.assert_allclose(a[:, 11], reward, rtol=0, atol=1e-9)
        error = abs(float(np.sum(f[:, 1]*f[:, 2]))-row['delivered_impulse_N_s'])
        assert error < 1e-10
        audit['cases'] += 1
        audit['middle_frames'] += len(a)
        audit['fine_frames'] += len(f)
        audit['max_impulse_error'] = max(audit['max_impulse_error'], error)
        audit['max_cost_error'] = max(audit['max_cost_error'], float(abs(a[:, 10]-cost).max()))
        audit['max_reward_error'] = max(audit['max_reward_error'], float(abs(a[:, 11]-reward).max()))
        audit['max_goal_error'] = max(audit['max_goal_error'], float(abs(a[:, 3:5]-goal).max()))
    groups = []
    tables = []
    for onset in d.ONSETS:
        for sign in (-1, 1):
            tables.extend([f"## {'Вниз' if sign < 0 else 'Вверх'}, начало {onset:g} с", '',
                           '| Длительность | 0,2 Н | 1 Н | 5 Н | 10 Н |',
                           '| --- | ---: | ---: | ---: | ---: |'])
            for duration in d.DURATIONS:
                values = []
                for force in d.FORCES:
                    result = aggregate(cell(cases, onset, sign, force, duration))
                    groups.append(dict(onset_s=onset, force_N=sign*force, duration_s=duration, **result))
                    values.append(f"{result['passed']}/8")
                tables.append('| '+f'{duration*1000:g} мс'+' | '+' | '.join(values)+' |')
            tables.append('')
    (d.OUT / 'tables.md').write_text('\n'.join(tables)+'\n')
    heatmap(cases, 'passed', 'Возврат к цели: последние 500 мс в допуске, без дообучения', 'force_duration_success')
    heatmap(cases, 'coverage_exits', 'Выходы за прежнюю область ±18 мм (исполнение продолжалось)', 'coverage_exits')
    heatmap(cases, 'median_recovery_s', 'Начало подтверждённого 500-мс восстановления после силы', 'recovery_delay', recovery=True)

    requests = [('test_hold_-0.0055', -1., .04, 3.), ('test_hold_-0.0055', -5., .2, 3.),
                ('test_step_-0.0055_0.0055', 5., .2, .8), ('test_hold_-0.0055', 10., .8, .8)]
    examples = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, (name, force, duration, onset) in zip(axes.ravel(), requests):
        row = next(r for r in cases if r['task']['name'] == name and r['pulse'] ==
                   dict(force_N=force, duration_s=duration, onset_s=onset))
        control = next(r for r in controls if r['task']['name'] == name)
        a, _ = load_trace(row)
        b, _ = load_trace(control)
        ax.plot(a[:, 0], a[:, 1]*1000, label='С воздействием', linewidth=2)
        ax.plot(b[:, 0], b[:, 1]*1000, ':', label='Без воздействия', linewidth=1.7)
        ax.plot(b[:, 0], b[:, 3]*1000, '--', color='black', label='Заданная цель', linewidth=1.4)
        ax.axvspan(onset, onset+duration, color='orange', alpha=.18, label='Действует сила')
        ax.axvspan(5.5, 6., color='green', alpha=.07)
        if row['coverage_exit']:
            for height in (-18, 18):
                ax.axhline(height, color='gray', linestyle=':', linewidth=.7)
        q0, q1 = row['task']['start_m']*1000, row['task']['end_m']*1000
        title = f"{q0:g} → {q1:g} мм; {force:+g} Н × {duration*1000:g} мс; "
        title += 'успех' if row['passed'] else 'не прошёл'
        ax.set(title=title, xlabel='Время задачи, с', ylabel='Координата, мм', xlim=(0, 6))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        examples.append(row['id'])
    fig.suptitle('Одна и та же замороженная политика: воздействие, контроль и цель')
    for ext in ('png', 'svg'):
        fig.savefig(d.OUT / f'examples.{ext}', dpi=150)
    plt.close(fig)

    equal_impulse = []
    for onset in d.ONSETS:
        for sign in (-1, 1):
            equal_impulse.append(dict(onset_s=onset, sign=sign, impulse_N_s=.2*sign,
                one_N_200ms=aggregate(cell(cases, onset, sign, 1., .2)),
                five_N_40ms=aggregate(cell(cases, onset, sign, 5., .04))))
    result = dict(overall=aggregate(cases), control=aggregate(controls), cells=groups,
        families={name:aggregate([r for r in cases if r['task']['family'] == name]) for name in ('hold', 'step')},
        onsets={str(t):aggregate([r for r in cases if r['pulse']['onset_s'] == t]) for t in d.ONSETS},
        directions={name:aggregate([r for r in cases if np.sign(r['pulse']['force_N']) == sign])
                    for name, sign in (('down', -1), ('up', 1))},
        covered_successes=sum(r['passed'] and r['coverage_exit'] for r in cases),
        truncated_pulses=sum(abs(r['delivered_duration_s']-r['pulse']['duration_s']) > 1e-9 for r in cases),
        equal_impulse_comparison=equal_impulse, examples=examples, audit=audit,
        note='One frozen checkpoint; observed recovery is limited by the time remaining to6s; no retuning or training')
    d.u.similarity.write(d.OUT / 'analysis.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cells', 'equal_impulse_comparison')}), flush=True)


if __name__ == '__main__':
    main()
