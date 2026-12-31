# MUSCLE-LENGTH-FAST-PPO-01 — продолжение, v1.1

14 декабря2026. Подготовлен до запуска ML-FP2-plateau.
База: **PPO-MUSCLE-1.0**, [FAST-PPO v1.0](muscle-length-fast-ppo-protocol.md).
Журнал: [результаты продолжения](muscle-length-fast-ppo-continuation-results.md).
Это версия правила остановки завершённой линии, не новый fresh seed.

## Вопрос и parent

Продолжает ли малая5-мс policy улучшаться после dev8/8 и позволит ли это
закрыть оставшиеся train-случаи? Продолжаем **до плато**, даже если выполнены
прежние допуски. Единственный исследуемый фактор — отмена остановки success.
Архитектура, данные, физика, награда, входы, LR/k schedule и приёмка неизменны.
Сравниваем с точкой прежней остановки; это не независимый seed и не matched
сравнение частоты при одинаковом количестве обновлений.

Parent: `runs/muscle_length_fast/fresh5/last.zip`,196608 решений,
zip SHA256 `59263d14a01611d419c166bdc939d89eb00c71fca834764403810c56ddeafe82`,
policy SHA256 `77a1c2f9029ccfbc70ec47718d1f908c2dc124c740836d015841b86071fa37b9`.
Сохраняются actor/critic weights, RMSprop moments, value statistics, RNG,
physical snapshot, FIFO, microphase, sensor/history buffers, sampler,
последний rollout audit, общий best и вся история контроля.
Parent остаётся нетронутым. Переход на v1.1 сохраняется отдельным start.zip
с новым strict contract и явной ссылкой на parent. Smoke-веса отбрасываются.

Исходный monitor: consolidation, phase_start131072, stale0, anchor0,01999064306246562,
confirmations2. На момент продолжения пройдено65536 из131072 решений этой стадии.
Не обнуляем phase_start/anchor/patience или num_timesteps. Подтверждения pass
продолжают журналироваться, но **не завершают обучение**.

## Постановка, оптимизация и остановка

Все предметные значения из v1.0 действуют буквально: actor2×32 SiLU2180,
critic4×128 SiLU53761,1кг/две80Н мышцы, series elasticity + passive muscle,
transport40мс, activation15/deactivation50мс, physics1мс, control5мс.
Цели/reward/метрики20мс; нулевые reward между macro-границами; sensor20мс,
history80мс в четырёх20-мс средних, actor30/critic31, episode2,4с.
Тот же dataset SHA `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
PPO4096/512/10, gamma0,99^(1/4), lambda0,95^(1/4), RMSprop(.99,1e−5),
clip.2, entropy.001, vf.5, grad norm.5, exact Beta KL.03, advantage/value norm.
Backoff только при полностью отвергнутом rollout:LR/2, floor1e−7.
Самопроизвольных изменений LR/noise, данных/сложности/награды нет; D отсутствует.

| Стадия | LR cap / Beta k | План |
|---|---|---|
|Оставшаяся consolidation|3e−5 /81|Ещё65536, до общего262144|
|acquisition|1,5e−5 /729|Не менее131072; далее до накопительного плато|
|refinement|7,5e−6 /729|Не менее131072; далее до плато|
|probe|7,5e−6 /81|Один32768 блок; сравнение с рекордом перед probe|
|post_probe, только при прогрессе|7,5e−6 /81|Не менее131072; далее до плато|

Контроль каждые32768 решений (163,84с физического опыта). M, best, допуски
не меняются: M — средняя необрезанная стоимость длины/скорости по8dev,
пропуски при физическом срыве стоят25. Значимый прогресс — накопительное
улучшение M на2% от последнего значимого рекорда. Четыре контроля без
такого прогресса плюс исчерпанный минимум стадии образуют плато стадии.
После acquisition/refinement выполняются следующие ступени таблицы;
безуспешная probe или plateau post_probe завершают run `motor_plateau`.
Общего motor cap нет, как в v1.0. Численный сбой — отдельный stop reason.
Успех любой панели **не** является условием остановки в v1.1.

Best выбирается по failures, затем M, earliest tie; parent участвует.
Между стадиями сохраняем общий best, optimizer/value/RNG. На границе
стадии checkpoint записывается уже с согласованным LR/k и monitor,
чтобы resume не пропустил изменение конфигурации. Обычный resume сохраняет
счётчики, probe anchor и плато. Нельзя ещё раз импортировать parent в тот
же output или превратить resume в новый warm start.

## Оценка и ресурсы

Дополнительно к dev на каждом контроле оцениваем mean train24; это **только
диагностика**, без влияния на reward, selection, plateau или sampler.
Журналируем4 прежних пропуска и сохранение остальных20; допуски2мм/20мм/с
каждой мышцы прежние. Test не читается для решений продолжения; финальные
best/last mean train/dev/test и sampled test seeds801…816, фактическое k.
Показываем best/last, общий и новый опыт, периоды стадий, KL/backoff и кривые.
Wall time продолжения отделяется от родительских823,09с.

Один training process, CPU12,nice19,idle I/O,threads1; headless локально.
До main: тест сохранения parent optimizer/RNG/monitor, отсутствия success-stop,
границ стадий/probe, strict resume после настоящего PPO update; smoke.
Smoke отдельно сокращает rollout/minibatch/epochs до128/128/1 и не идёт в main.
Полный pytest для нового checkpoint/runtime; результаты в validation.md.
Источники/конфиги/SHA копируются в отдельный ignored run. Веса/data не коммитятся.

## Запуски и версии

| Run | Parent | Назначение |
|---|---|---|
|ML-FP2-smoke|Тот же last196608, без изменения parent|Проводка warm continuation, веса отбросить|
|ML-FP2-plateau|Тот же last196608, всё состояние сохранено|Продолжить до плато|

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/train_vertical_length_fast_continue.py --parent runs/muscle_length_fast/fresh5/last.zip
```

| Версия | Изменение | С какого шага | Ограничение сравнения |
|---|---|---|---|
|1.1|Success-stop→только plateau; дополнительная train-диагностика без влияния на оптимизацию|Parent196608, до новых PPO updates|Другая длительность линии; не новый seed и не чистое сравнение частоты|
