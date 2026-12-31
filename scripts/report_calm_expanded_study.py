"""Summarize completed lower/upper evaluations without selecting on test."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/calm_aggregate'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    s = read(args.root/'seed0/summary.json')
    lines = ['# Расширенный репертуар: результаты', '',
             f"Нижний: {s['status']}; сохранено{s['trained_steps']} native transitions.",
             f"Причина остановки: `{s.get('stop_reason', 'обучение идёт')}`.",
             'RMSE ниже — среднее RMSE отдельных случаев, не pooled RMSE.', '']
    for split in ('train', 'validation'):
        panels = [r['panel'][split] for r in s['history']]
        observed = {c['skill']['name'] for panel in panels for c in panel['cases'] if c['passed']}
        peak = max((p['passed'] for p in panels), default=0)
        lines.append(f'{split}: одновременно максимум{peak}/50; хотя бы раз на записанных проверках{len(observed)}/50.')
    lines += ['', 'Объединение успехов разных checkpoint не считается готовым репертуаром.', '']
    evaluation = read(args.root/'seed0/selected_evaluation.json')
    if evaluation:
        lines += ['| Набор | Семейство | Pass | q RMSE, мм | v RMSE, мм/с | Конечная абсолютная ошибка, мм |',
                  '|---|---|---:|---:|---:|---:|']
        for split, panel in evaluation.items():
            for family in ('hold', 'move', 'brake'):
                cases = [c for c in panel['cases'] if c['skill']['family'] == family]
                lines.append(f"| {split} | {family} | {sum(c['passed'] for c in cases)}/{len(cases)} | "
                             f"{sum(c['position_rmse_m'] for c in cases)/len(cases)*1000:.3f} | "
                             f"{sum(c['velocity_rmse_m_s'] for c in cases)/len(cases)*1000:.3f} | "
                             f"{sum(abs(c['final_error_m']) for c in cases)/len(cases)*1000:.3f} |")
        lines += ['', 'Pass нижнего — грубая phase-free совместимость с покрытием размаха,',
                  'не точное воспроизведение времени. Test не управлял выбором/остановкой.', '']
    lines += ['| Верхний | Переходы верхнего | Выбран на | Train | Dev | Test | Dev RMSE, мм | Test RMSE, мм |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    upper_panels = {}; upper_summaries = {}; upper_notes = []
    for name in ('expanded50', 'original9'):
        root = args.root/'upper_study'/name
        summary, panel = read(root/'summary.json'), read(root/'selected_evaluation.json')
        if not summary or not panel:
            lines.append(f'| {name} | ещё нет завершённого результата | | | | | | |')
            continue
        upper_panels[name] = panel
        upper_summaries[name] = summary
        p = {k:v['passed'] for k,v in panel.items()}
        lines.append(f"| {name} | {summary['trained_steps']} | {summary['selected_steps']} | "
                     f"{p['train']}/8 | {p['validation']}/8 | {p['test']}/8 | "
                     f"{panel['validation']['scored_rmse_m']*1000:.3f} | {panel['test']['scored_rmse_m']*1000:.3f} |")
        native = summary['progress']['native_transitions']
        upper_notes.append(f"{name}: `{summary['stop_reason']}`; фактически{native} native transitions.")
    lines += ['', *upper_notes, '']
    if len(upper_panels) == 2:
        common = min(s['trained_steps'] for s in upper_summaries.values())
        lines += ['', f'Последняя записанная оценка при общем бюджете≤{common} решений верхнего (development):', '',
                  '| Репертуар | Решения | Pass | RMSE, мм |', '|---|---:|---:|---:|']
        for name, report in upper_summaries.items():
            row = max((r for r in report['history'] if r['steps'] <= common), key=lambda r: r['steps'])
            p = row['panel']['validation']
            lines.append(f"| {name} | {row['steps']} | {p['passed']}/8 | {p['scored_rmse_m']*1000:.3f} |")
        for split in ('validation', 'test'):
            lines += ['', f'По заданиям, {split}:', '',
                      '| Задание, мм | 50: pass / доля | 9: pass / доля | 50 RMSE, мм | 9 RMSE, мм |',
                      '|---|---:|---:|---:|---:|']
            for a, b in zip(upper_panels['expanded50'][split]['cases'], upper_panels['original9'][split]['cases']):
                assert a['task'] == b['task']
                task = a['task']
                label = f"{task['family']} {task['start_m']*1000:g}→{task['end_m']*1000:g}"
                cells = [('да' if c['passed'] else 'нет')+f" / {c['in_tolerance']*100:.1f}%" for c in (a, b)]
                errors = ['штраф' if c['scored_rmse_is_penalty'] else f"{c['scored_rmse_m']*1000:.3f}" for c in (a, b)]
                lines.append(f'| {label} | {cells[0]} | {cells[1]} | {errors[0]} | {errors[1]} |')
    sampled = read(args.root/'sampled_evaluation.json')
    if sampled:
        lines += ['', 'Исполнение с выборкой из categorical (нижний по-прежнему mean):', '',
                  '| Репертуар | Набор | Pass по seed0/1/2 | Всего | Средний q RMSE, мм |',
                  '|---|---|---|---:|---:|']
        for name, groups in sampled.items():
            for split, panel in groups.items():
                passes = [r['passed'] for r in panel['runs']]
                lines.append(f"| {name} | {split} | {' / '.join(map(str, passes))} | "
                             f"{sum(passes)}/24 | {panel['mean_rmse_m']*1000:.3f} |")
        lines += ['', 'Три seed исполнения одних весов, не три независимых обучения; не использовались для выбора модели.', '']
    zero_shot = read(args.root/'zero_shot_lower.json')
    if zero_shot:
        p = zero_shot['result']
        lines += ['', f"Старые моторные веса на новых50 TRAIN-эталонах без дообучения: {p['passed']}/50, "
                  f"workspace failures{p['failures']}, q RMSE{p['position_rmse_m']*1000:.3f} мм.",
                  'Это проверка новых reference inputs, не обучение верхнего над расширенным codebook старого lower.', '']
    lines += ['', 'Верхний: fresh categorical PPO, тот же набор8 целей и архитектура.',
              'Нижний исполняет средние мышечные команды, веса заморожены.',
              'Различие числа доступных категорий — часть проверяемого репертуара.',
              'Исторический continuous chart3 — отдельный, немatched контекст.',
              'Один seed не устанавливает статистическую воспроизводимость.', '']
    args.output.write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
