"""Read-only summaries and plots for the completed registered R1 sweep."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/kinematic_fixed_cycle/KR01'


def mean(rows, getter):
    return float(np.mean([getter(r) for r in rows]))


def main():
    data = json.loads((RUN / 'summary.json').read_text())
    selected = data['selected']['r1']
    summary = []
    table = []
    failures = []
    for choice in data['comparison']:
        value = choice['r1']
        arms = [r for r in data['runs'] if r['r1'] == value]
        stops = {}
        for r in arms:
            stops[r['stop_reason']] = stops.get(r['stop_reason'], 0) + 1
        row = dict(r1=value, stable=choice['stable_seeds'],
            min_updates=min(r['updates'] for r in arms), max_updates=max(r['updates'] for r in arms),
            mean_last_dev_LS=mean(arms, lambda r: r['last']['dev_LS']),
            mean_common4096_dev_LS=mean(arms, lambda r: r['common']['4096']['dev_LS']),
            noise_real_mean_p95=mean(arms, lambda r: r['last']['robustness']['real_dev']['reward_delta_p95']),
            noise_real_mean_D_p95=mean(arms, lambda r: r['last']['robustness']['real_dev']['D_delta_p95']),
            noise_worst_p95=max(v['reward_delta_p95'] for r in arms for v in r['last']['robustness'].values()),
            noise_worst_flip=max(v['sign_flip_fraction'] for r in arms for v in r['last']['robustness'].values()),
            stops=stops)
        row['clean_sign_pass_seeds'] = sum(
            r['last']['report']['real_dev']['positive_fraction'] >= .9
            and r['last']['report']['oracle']['positive_fraction'] >= .9
            and all(r['last']['report'][k]['negative_fraction'] >= .9
                    for k in ('replay', 'policy_external', 'hold_dev_center', 'hold_dev_minimum', 'hold_dev_maximum'))
            for r in arms)
        summary.append(row)
        table.append(f"|{value:g}|{row['stable']}/3|{row['min_updates']}…{row['max_updates']}|"
                     f"{row['mean_common4096_dev_LS']:.4f}|{row['mean_last_dev_LS']:.4f}|"
                     f"{row['noise_real_mean_p95']:.6f}|{row['noise_worst_p95']:.4f}|")
    seeds = []
    for r in data['runs']:
        x = r['last']
        seeds.append(f"|{r['r1']:g}|{r['seed']}|{r['updates']}|{r['best']['updates']}|"
                     f"{x['dev_LS']:.4f}|{'Да' if r['stable_last'] else 'Нет'}|{r['stop_reason']}|")
        if not r['stable_last']:
            bad = [f"{k}:p95 Δreward={v['reward_delta_p95']:.6f},flips={v['sign_flip_fraction']:.3f}"
                   for k, v in x['robustness'].items()
                   if v['reward_delta_p95'] > .05 or v['sign_flip_fraction'] > .05]
            if not bad:
                bad = ['Проверить per-family знаки/reward margin и последовательность tail QA в curve.jsonl']
            failures.append(f"- {r['name']}:{'; '.join(bad)}. Stop:{r['stop_reason']}.")
    test_table = []
    for r in data['test']:
        report = r['report']
        negative = [v for k, v in report.items() if k.startswith('test_')]
        test_table.append(f"|{r['r1']:g}|{r['seed']}|{report['oracle']['positive_fraction']:.3f}|"
            f"{min(v['negative_fraction'] for v in negative):.3f}|{report['oracle']['reward_mean']:.3f}|"
            f"{max(v['reward_mean'] for v in negative):.3f}|{'Да' if r['QA'] else 'Нет'}|")
    chosen = [r for r in data['test'] if r['r1'] == selected]
    success = sum(r['QA'] for r in chosen)
    selected_summary = next(r for r in summary if r['r1'] == selected)
    zero_summary = next(r for r in summary if r['r1'] == 0)
    text = f"""# Подбор R1: KF-D-R1-01

17 декабря 2026. [Протокол v1.0](fixed-cycle-r1-sweep-protocol.md).
**Завершён; PPO updates0.** Выбран R1={selected:g} по заранее заданному dev
правилу; stable dev {data['selected']['stable_seeds']}/3,
отложенная физическая панель {success}/{len(chosen)}.
Это качество D на указанном наборе, не новый автономный моторный контроллер.

## Практический результат

Ненулевой R1 удалось сохранить вместе с хорошим различением. Выбран
**lambda={selected:g}**;прежние нормировки и один эталон сохранены.
R1=0,05 также прошёл3/3 устойчивых dev проверок и требует меньше updates;
selected не объявляем единственным оптимумом. Без R1 контроль тоже прошёл
dev/test3/3,но на real существенно чувствительнее к малому sensor jitter.
Разные времена остановки не позволяют приписать всю разницу last только R1.

На общем4096 updates увеличение R1 последовательно замедляет fitting.
При более длинном обучении даже R1=5 правильно классифицирует чистые
панели во всех3 seeds;в одном не проходит лишь p95 Δreward0,057 против
порога0,05. Поэтому прежний короткий опыт не доказывал принципиальной
невозможности выучить D с5. Наименьшая classification loss сама по себе
также не гарантирует устойчивости ко всем отрицательным возмущениям.

Данные с physical holds были одинаковыми у всех вариантов. Этот sweep
не доказывает,что одного изменения R1 хватило бы без улучшения покрытия
отрицательных примеров. Практический кандидат для следующего отдельного PPO
опыта:lambda={selected:g},сохранение контрпримеров и online readiness по
real/актуальной генерации/контрпримерам. Совместное PPO здесь не запускалось.

## Нормировка входов

У всех вариантов сохранены q/0,05м и v/0,1м/с. На140 native windows
стандартные отклонения текущих normalized q/v: **0,0884383/0,0992337**.
Физические диапазоны: q5,576…18,005мм;v−14,749…14,082мм/с.
Разные делители относятся к разным единицам;вариации после них близки.
Это не доказывает оптимальность метрики R1,но явного дисбаланса амплитуд
этих двух компонент не показывает. Масштаб признаков в данном sweep не менялся.

## Что сравнивали

Четыре коэффициента R1:0/0,05/0,5/5,по три порядка minibatches.
Каждый run начинал с одного parent D1208 и одинаковых Adam moments;
seed менял выборки,не начальные веса. Данные постоянно augmented:
старый replay плюс physical holds min/center/max,никаких дополнительных
эталонов или кодов. Frozen E(M),actor,critic,малый lower и физика прежние.
Один raw M42 и frozen z8; h16×q/v за300мс. D2×128SiLU,linear output,
LS ±1,Adam3e−4,128real/128fake,clip5;прежние head/trunk L2 сохранены.
Reward max(0,1−.25(D−1)²);числа награды не являются вероятностями.

Новый diagnostic cap32768/min4096/check256/plateau16checks был задан
до первого fit. Stable QA требует три последних passes и ≥6/8 последних,
correct sign≥90% для real/oracle/каждого negative family,разрыв reward≥0,1,
а также устойчивость к sensor jitter. Это не остановка по одному удачному best.

## Сравнение и журнал

В столбце4096 одинаковое число updates,это причинное сравнение R1.
Last у вариантов имеет разную длительность из-за правил остановки и не
доказывает превосходство коэффициента при равном бюджете.

|R1|Stable last|Новых D updates,диапазон|Средняя dev LS на4096|Средняя dev LS last|Средний real noise p95 Δreward|Худший noise p95 Δreward|
|---|---|---|---|---|---|---|
{chr(10).join(table)}

Noise:4 фиксированных реализации независимого uniform jitter
q±0,1мм/v±0,2мм/с,normalized±0,002 на каждом snapshot;это только диагностика
сенсорных ошибок,не augmentation fitting или новая физическая траектория.
Предел p95 Δreward0,05 и sign flips5% проверяется по каждой family.
R1 штрафует производные только на real,поэтому real sensitivity и худшая
чувствительность среди отрицательных примеров показаны раздельно.
Сырой p95 |ΔD| на real,средний по seeds:контроль0
**{zero_summary['noise_real_mean_D_p95']:.6f}**,selected {selected:g}
**{selected_summary['noise_real_mean_D_p95']:.6f}**. Это позволяет не спутать
сглаживание D с уменьшением производной самой reward-параболы около D=1.

|R1|Sampling seed|Новых updates last|Best LS step|Last dev LS|Stable last|Stop reason|
|---|---|---|---|---|---|---|
{chr(10).join(seeds)}

Непрохождение полной QA не равнозначно неспособности различать примеры.
Причины непрохождения устойчивой готовности на last:

{chr(10).join(failures) if failures else 'Все last прошли полную устойчивую QA.'}

Предел noise p95 Δreward0,05 — зарегистрированный инженерный критерий,
не физическая граница обучаемости. Budget stop также не означает plateau.

Выбор lambda:больше seeds со stable last,затем выше средняя QA доля tail8,
затем меньше средняя tail8 dev LS;при точном равенстве больший lambda.
Selection JSON сохранён до открытия test;при его неуспехе победителя не меняем.
Best LS и last сохранены отдельно. Длительности/plateau rules одинаковы;
более длинное обучение не смешиваем с эффектом коэффициента.

## Отложенные физические движения

После выбора коэффициента проверены selected и контроль0,все3 seeds.
Новые q* на25%/75% между qmin и qmax native цикла,starts175/245:
4 непрерывных физических hold episodes,100мс прогрев+8,4с scored,
settled окна после1с. Ещё внешняя mean policy175/245;positive oracle175/245.
Никакие test histories не использованы в fitting/выборе. Ранее dev oracle
содержал только starts140/210. Motor delays/activation/elastic state сохранены.

|R1|Seed|Oracle correct sign|Худший negative correct sign|Oracle reward|Максимальный negative reward|Test QA|
|---|---|---|---|---|---|---|
{chr(10).join(test_table)}

## Проверки и артефакты

Суммарно **{data['total_new_D_updates']} новых D updates** по12 копиям;
fit wall {data['fitting_elapsed_s']:.2f}с,CPU12/nice19/ionice idle/threads1.
Счётчики каждой линии:parent1208 плюс updates соответствующего run;
сумму независимых копий не выдаём за одну длинную линию.
PPO0,исходные ZIP/E/actor/critic/lower/D weights и source hashes неизменны.
Literal LS/R1/L2 и один Adam update совпали точно,включая optimizer moments.
Для R1=0/5 первый seed на1024 точно повторил старые KD01 augmented fits
по dev LS и всем общим score summaries. Oracle dev здесь отделён от test.
Best/last всех12 runs загружены заново:{data['exact_reloaded_score_arrays']}
raw score arrays совпали точно;reward независимо пересчитан;noise metrics
и dev LS после reload также совпали. Historical motor serialization не менялась.
Отдельный verifier восстановил1480 test hold histories из raw q/v точно,
повторил42 test score arrays и проверил144 Adam parameter counters.
Сохранённые source/parent/frozen hashes совпали. Проверены и test signs/reward
независимым пересчётом после reload.
Full suite повторно не запускался:production механика/наблюдения/reward/
serialization не менялись. Реальные команды — [validation.md](validation.md).

[Кривые обучения](../runs/kinematic_fixed_cycle/KR01/learning.png),
[CDF выбранного D](../runs/kinematic_fixed_cycle/KR01/selected_cdf.png),
[чувствительность к шуму](../runs/kinematic_fixed_cycle/KR01/sensitivity.png),
[selection](../runs/kinematic_fixed_cycle/KR01/selection.json),
[summary](../runs/kinematic_fixed_cycle/KR01/summary.json),
[integrity](../runs/kinematic_fixed_cycle/KR01/integrity.json).
Entry points:`scripts/study_fixed_cycle_r1.py`,`scripts/report_fixed_cycle_r1.py`,
`scripts/verify_fixed_cycle_r1.py`.
Generated weights/данные/графики ignored.

## Границы вывода

Это stationary D-only fitting,не adversarial co-training. Три seeds —
перестановки minibatches одного parent,не независимые моторные сети.
Real dev — соседние фазы того же единственного цикла;hold test новые q*,
но тот же lower/физика. Oracle из разных starts через некоторое время
проходит близкие фазы того же цикла;не называем его новым видом движения.
Окна внутри эпизодов коррелированы. Проверка не доказывает монотонного
ранжирования любых near-miss траекторий и не создаёт метрику расстояния.
Снятие R1 оставляет прочую L2;нулевая чувствительность и общая обучающая
награда — разные требования. Для применения результата нужен отдельный
PPO протокол с online QA и сохранением покрытия negatives.
"""
    (ROOT / 'docs/fixed-cycle-r1-sweep-results.md').write_text(text)
    (RUN / 'report_table.json').write_text(json.dumps(summary, indent=2) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, key, label in ((axes[0], 'noise_real_mean_p95', 'Эталон: средний по seeds p95 Δreward'),
                           (axes[1], 'noise_worst_p95', 'Худший p95 Δreward среди всех families/seeds')):
        ax.bar([f"{r['r1']:g}" for r in summary], [r[key] for r in summary])
        ax.set(xlabel='R1', ylabel=label)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Малый сенсорный шум: last D, остановки при разном числе updates')
    fig.savefig(RUN / 'sensitivity.png', dpi=150)
    plt.close(fig)
    print(json.dumps(dict(selected=selected, test_successes=success,
                         test_total=len(chosen), table=summary), indent=2))


if __name__ == '__main__':
    main()
