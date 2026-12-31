# MOTION-SIMILARITY-DISCOVERY-01 v1.0

27 декабря 2026. Протокол зарегистрирован до первого PPO rollout.
База: **PPO-MUSCLE-1.0**. Непосредственный контроль:
[MOTION-SIMILARITY-WINDOW-01 v1.0](motion-similarity-window-protocol.md), MW01.
[Журнал и результаты](motion-similarity-discovery-results.md).

## Вопрос и исследуемый фактор

Поможет ли среднему контроллеру более длительное начальное широкое
исследование, заканчивающееся по застою, а не по фиксированному времени?
Один фактор — **условие выхода из discovery**. Новый MD01 начинается
с нуля, seed0. Веса, critic, RMSprop, V statistics и counters MW01
не наследуются. MW01 используется как готовый неизменный контроль.

| Поле | MW01 | MD01 | Гипотеза |
|---|---|---|---|
| Выход из discovery | После32 768 решений | Минимум32 768 и4 проверки подряд без значимого прогресса | Раннее уменьшение LR/шума может прекращать полезное исследование |

При наличии прогресса LR ceiling остаётся3e−4, Beta k=1. Фактический LR
может снижаться только существующим KL-backoff: whole-rollout rejection,
LR/2, floor1e−7. Этот guard не отменяется. Расширение discovery расходует
тот же общий cap1 048 576; отдельного лимита discovery нет. Если плато
не наступит до общего cap, запуск завершится на discovery по бюджету.

## Полностью наследуемая постановка

Все прочие параметры — MW01 v1.0, включая его overrides относительно базы:

- Полная физика:1кг,2×80Н, physics1мс/lower5мс/middle20мс,
  transport40мс, activation15/50мс, отдельное упругое сухожилие, fatigue off.
- Frozen lower `runs/muscle_kinematic/speed50/best.zip`,2×32SiLU;
  frozen family S seed0 `runs/motion_similarity/MS01/seed0_family/best.pt`.
  Их identities и все источники/данные сохраняются в resolved contract.
- Пять постоянных кодов hold/up/down/fast_up/fast_down, скорости0/±5/±12мм/с.
  Те же физические эталоны K5T01, RSI snapshots K5S01, sampler и splits.
- Наблюдение61:state18+canonical42+critic-only remaining seconds1.
  E42→2×128SiLU→unit z8; actor state18+z8→2×128SiLU→Beta2;
  critic state18+detached z8+remaining1→2×128SiLU→raw V.
  Actor без clock/phase. Отдельный D не обучается и не задаёт reward.
- S смотрит q/v за300мс,16 newest-first кадров, прежние нормировки.
  Reward S/25 на(400,900]мс,0 до начала оценки,−10 physical failure.
  Gamma1/lambda0,95. Конец задания terminal с V continuation0;
  технический конец rollout сохраняет bootstrap. Чистый100мс прогрев
  исключён из PPO; прежние действия100–400мс сохраняются с immediate reward0.
- Rollout1024/minibatch128/epochs10, RMSprop alpha0,99/eps1e−5/
  momentum0/decay0, clip0,2, entropy0,001, vf0,5, max_grad0,5,
  exact Beta KL0,03 с rollback weights/optimizer, normalized advantage
  и output-preserving normalized V с первого rollout.
- Физическая M и приёмка MW01 на(400,900]мс: velocity error/.005,
  для hold дополнительно drift/.003; physical failure добавляет100.
  RMSE≤3мм/с, fast≤4мм/с, gain0,5…1,5; hold drift/span≤3мм.
  Best: failures/−passes/M, initial участвует; два25/25 подряд — success.
- Проверка mean каждые8192 решения; sampled test seeds801…816 только
  после выбора best. Test не используется для управления стадиями.

## Прогресс и расписание

Рекорды и patience наследуются без изменения, включая discovery:

- Общая M ниже накопительного рекорда минимум на2%.
- Либо M отдельного семейства ниже его рекорда минимум наmax(0,002;2%).
- Либо впервые пройден хотя бы один train/dev случай.
- При физических срывах прогресс не засчитывается. Возврат к ранее
  виденным passes сам по себе не сбрасывает застой. Счётчик stale копится
  с начала стадии; минимум32 768 запрещает ранний переход.

| Стадия | LR ceiling | Beta k | Условие перехода |
|---|---:|---:|---|
| discovery |3e−4|1|Минимум32 768 и4 последовательных проверки без прогресса|
| consolidation |3e−5|81|Ещё32 768 решений|
| acquisition |1,5e−5|729|Минимум32 768 и4 проверки без прогресса|
| refinement |7,5e−6|729|Минимум32 768 и4 проверки без прогресса|
| probe |7,5e−6|81|8192 решений|
| narrow |7,5e−6|729|Минимум32 768 и4 проверки без прогресса|

Как в MW01: два полных неудачных probe→narrow цикла дают motor_plateau;
удачное закрепление сбрасывает failed cycles. Progress anchors между
стадиями сохраняются. При переходе LR=min(actual, ceiling), без скрытого
повышения. Значения и длительности consolidation/probe этим опытом не меняются.
Изначальное широкое исследование не равно более поздней короткой probe.

## Проверки до основного запуска

1. Synthetic monitor QA: продолжающийся прогресс после32 768 удерживает
   discovery; четыре stale после последнего прогресса разрешают переход;
   progress только одного навыка и первый pass также продлевают discovery.
   Resume сохраняет stale/anchors. Поздние стадии совпадают с Monitor MW01.
2. Fresh initialization hash должен совпасть с MW01 initial. Первый настоящий
   PPO rollout должен точно совпасть с сохранённым rollout1024 MW01:
   до момента изменения расписания это один алгоритм/seed/данные.
3. Native finite-window preflight: oracle25/25; actor без clock;
   корректная сумма reward, terminal/cut, разные окна; два настоящих rollout
   и точный повтор второго после strict resume. Temporary weights не main.
4. Старые schemas MW01/MF01 отвергаются loader MD01. Собственный schema
   сохраняет новый Monitor contract, источники, frozen/data hashes, optimizer,
   V statistics, RNG, очереди и полное упругое физическое состояние.
5. Существующий компактный pytest suite; новых тестовых модулей не добавляем.

Main — отдельный fresh MD01 с тем же seed0. Один тяжёлый процесс CPU12,
nice19, ionice idle, Torch/BLAS threads1. Без облака и стороннего tracking.
Generated outputs ignored `runs/motion_similarity_discovery/`.

## Сравнение и завершение

Сравнить стадии, момент первого сужения, кривые pass/M/S, best/last,
проверки при одинаковых8192-кратных числах решений вплоть до общего опыта.
Отдельно показать итог каждого запуска и его stop reason. Прежний control
не запускается повторно: это одна парная траектория seed0 при проверенных
одинаковых initial weights/первом rollout, не исследование устойчивости по seeds.
При cap остановка не объявляется плато. Иные изменения LR, шума, окон,
reward, архитектуры, данных или приёмки требуют новой версии до применения.

## План запусков и журнал версий

| Run | Версия | Начало | План |
|---|---|---|---|
|preflight|v1.0|Temporary fresh seed0|Monitor QA + native update/resume + сравнение с MW01|
|MD01|v1.0|Независимый fresh seed0|До success/plateau/общего cap|

| Дата / версия | Изменение | Основание | С какого запуска |
|---|---|---|---|
|27 декабря /v1.0|Discovery fixed32 768→min32 768+stale4|Поручение владельца: продолжать широкое исследование до застоя|До preflight/MD01|
