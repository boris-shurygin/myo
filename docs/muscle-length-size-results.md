# MUSCLE-LENGTH-SIZE-01 — журнал

[Протокол v1.0](muscle-length-size-protocol.md),13 декабря2026.

| Run | Статус | Результат |
|---|---|---|
|ML-S0-audit|Проверки пройдены|3 behavioral checks; точный critic/RNG/physical state; strict next PPO update; smoke128/1 update|
|ML-S1-small|Завершён,success57344|Best=last57344;train18/24,validation8/8,test8/8;gate частоты пройден|

Порог перехода к частоте задаётся до main по train/validation; test не участвует.

До main: исходный dataset SHA `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`; baseline start совпал с fresh seed0. Пороги записаны в ignored `runs/muscle_length_size/comparison_gate.json`: validation M≤0,08326583 и≥6/8; train M≤0,13599824 и≥15/24; без срывов. Smoke accepted1, unchanged likelihood ratio error3,55e−15; smoke weights отбрасываются. Полный suite:382 passed,1 skipped,7 warnings за575,83с; localhost UDP выполнен вне sandbox. Main начат после этих проверок.

## Результат размера

На этом seed **малый actor не хуже контроля и обучился быстрее**.
Менялась архитектура actor4×128→2×32 SiLU; critic4×128, dataset, физика,
период20мс, transport40мс, reward, optimizer и расписание сохранены.
Начальные critic/value buffers, rollout RNG и физическое состояние совпали точно.
Начальные actors разных размеров не тождественны: initial M малого1,04580
против0,88245 у большого. Это fresh обучение, а не distillation/перенос actor.

| Показатель | Actor4×128 | Actor2×32 |
|---|---:|---:|
| Параметры actor с Beta-head |54020|2180|
| Параметры critic с головой |53761|53761|
| Первые validation8/8 |303104|16384|
| Два validation8/8 подряд / stop |311296|57344|
| Best по validation |303104|57344|
| Train pass |18/24|18/24|
| Validation pass |8/8|8/8|
| Test pass |7/8|8/8|
| Test M |0,02759|0,01283|
| Test length RMSE, мм |0,962|0,687|
| Test velocity RMSE, мм/с |2,348|1,832|
| Физические срывы, mean train/dev/test |0|0|
| Весь main с финальной оценкой, мин |23,17|8,55|

Actor меньше в24,78 раза; actor+critic вместе — в1,93 раза. Для исполнения
нужен только actor. Подтверждённый dev-порог потребовал в5,43 раза меньше
PPO-переходов. Финальные оценки занимают отдельное время, поэтому wall-time
не следует приравнивать к скорости одного forward или к числу параметров.

Best=last у малого:57344, k81; train M0,03603, dev M0,01324.
Пять заранее записанных условий gate выполнены без использования test.
`runs/muscle_length_size/gate_result.json` разрешает conditional опыт частоты.
Внешняя оценка test открыта после выбора checkpoint; другой best не выбирался.

## Ход обучения и KL

| Переходы | Стадия | Dev pass | M | Длина, мм |
|---:|---|---:|---:|---:|
|8192|discovery,k1|0/8|0,33011|3,820|
|16384|discovery,k1|8/8|0,01925|0,873|
|24576|discovery,k1|7/8|0,05354|1,548|
|32768|discovery→consolidation|6/8|0,07588|1,878|
|40960|consolidation,k81|6/8|0,06823|1,784|
|49152|consolidation,k81|8/8|0,03376|1,237|
|57344|consolidation,k81|8/8|0,01324|0,783|

Ранний8/8 не закрепился немедленно; стандартное сужение исследования и
уменьшение LR привело к двум последовательным успехам. Незапланированных
изменений, LR-backoffs или exploration probes не было.

На **одинаковых первых57344 переходах** большая сеть приняла2322 minibatch
updates и имела KL rejections в35 из56 rollout-блоков; малая —4480 updates
и0 из56 блоков с rejections. За весь большой run5533 updates,279/304 блоков
с rejections. Это наблюдение согласуется с более удобной оптимизацией малой
сети при тех же настройках; отдельно причинную роль KL guard не проверяли.
Unchanged-ratio audit малого max5,46e−12, ниже1e−8.

Sampled test seeds801…816: малый128/128 без срывов, M0,04329 при k81.
Большой112/128 при k729. Это пробы одной policy, не16 независимых обучений;
из-за разных k и выученных концентраций прямого matched-noise сравнения нет.

## Ограничения

- Один training seed; уменьшены одновременно ширина и глубина actor.
  Не установлено, что2×32 минимален или всегда лучше; critic не уменьшали.
- Train18/24: крайние условия ещё не освоены полностью. Dev уже train
  по диапазону, а test8/8 не означает все возможные положения/нагрузки.
- Возмущения, другие массы, утомление, экономия и полное тело не проверялись.
- Измерение SB3 single-observation predict под фоновой нагрузкой дало
  сопоставимые около0,54–0,58мс для двух размеров. Python/Beta/tensor wrappers
  существенны;25-кратного ускорения исполнения этим опытом не показано.

## Артефакты и воспроизведение

[Общая таблица и кривые](../runs/muscle_length_size/report/README.md),
[график обучения](../runs/muscle_length_size/report/learning_comparison.png),
[траектории обеих мышц](../runs/muscle_length_size/small20/fresh/report/README.md).
Веса и generated reports ignored. Проверки: [validation.md](validation.md).
Следующий этап: [частота одной frozen policy](muscle-length-frequency-protocol.md).

Этап завершён: [результаты частоты](muscle-length-frequency-results.md).
Итоговый audit4 strict checkpoints и280 траекторий прошёл; sources,
исходный dataset и сохранённые веса не изменены. Все графики просмотрены.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/train_vertical_length_size.py --output runs/muscle_length_size/another-fresh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 .venv/bin/python3 scripts/report_vertical_length_size.py
```

Первая команда создаёт новый fresh run; завершённый результат не перезаписывается.
