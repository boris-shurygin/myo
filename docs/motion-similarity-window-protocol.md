# MOTION-SIMILARITY-WINDOW-01 v1.0

27 декабря 2026. Зарегистрирован до первого PPO rollout.
База PPO-MUSCLE-1.0; исходный вариант [MF01](motion-similarity-fresh-protocol.md).
[Журнал](motion-similarity-window-results.md).

Вопрос: освоит ли средний пять режимов на finite-horizon среднем S?
Это совместное изменение постановки, не matched проверка одного scalar.
Исторический MF01 не перезаписывается; никакие его веса не наследуются.

## Задание, окна и награда

Для каждого из hold/up/down/fast_up/fast_down задана собственная запись
`score_start_s=0.4, score_end_s=0.9`. Значения сейчас одинаковы по результату
[аудита эталонов](five-skills-reference-timing.md), интерфейс допускает разные.
Начало исключено, конец включён:25 оценок на420…900мс, шаг20мс.
S смотрит прежние16 newest-first q/v кадров за300мс.

Rest: прежние100мс чистого прогрева вне PPO, затем40 решений до900мс.
RSI: прежний полный expert snapshot на400мс, затем25 решений до900мс.
PPO действия до начала оценки сохраняются; непосредственная награда там0,
но последующая награда обучает их. Чистый100мс прогрев по-прежнему исключён.
Текущий код не меняется в эпизоде. Окончание учебного задания не блокирует
будущий верхний контроллер на эту длительность в runtime.

`r_t = S_t/25` на выбранном участке, иначе0; дополнительно−10 за physical
failure на любом обучающем шаге. Gamma1 делает полный return равным среднему
S минус failure penalty. Lambda0,95 остаётся прежней. Gamma1 здесь часть
точного конечного среднего, не поиск оптимального gamma.
Конец задания — `terminated=True,truncated=False`, отдельно от признака
physical failure. Bootstrap на нём0. Технический конец1024-step rollout
внутри незавершённого задания по-прежнему bootstraps V; не обнулять его.
После окончания не симулируется фиктивное продолжение того же кода.

## Сети, физика и источники

Остальная физика, frozen lower speed50, family S seed0, data/RSI snapshots,
train/dev/test splits, relative q*/v* mapping — как MF01 v1.0. Сохраняются
physics1мс/lower5мс/middle20мс, transport40мс, activation15/50мс и независимое
упругое сухожилие. Входы S, его веса и нормировки не меняются.

Наблюдение61:state18 +canonical42 +remaining_seconds1. Encoder читает
только18:60, actor — прежние state18+z8→2×128SiLU→Beta2. Remaining seconds
попадает только critic:state18+detached z8+remaining1→2×128SiLU→raw V.
Actor не получает clock/phase. Все обучаемые сети, RMSprop/value stats
fresh seed0. S/lower frozen; unused D frozen и не задаёт награду.

LR/k, rollout1024/batch128/epochs10, RMSprop, entropy, value normalization,
KL/backoff, cap1048576 и evaluation8192 — как MF01 v1.0. Его Monitor
используется без изменения:per-family progress и два failed probe+narrow
цикла; не менять λ/шум/LR/данные по ходу опыта. Gamma1 и дополнительный
critic input записаны как намеренные overrides, а не изменение default.

## Приёмка и best

На том же участке(400,900] измеряются velocity RMSE/gain; hold drift/span
от физического q на400мс, без требования вернуть начальную координату.
M=mean(((v−v_skill)/.005)^2)+hold(drift/.003)^2+100failure.
Пороги прежние:RMSE≤3мм/с,fast≤4мм/с,gain0,5…1,5,hold drift/span≤3мм.
Контроль25 train/dev случаев,2 последовательных25/25 дляsuccess;
best failures/−passes/M,initial участвует. Test только после выбора.
Показать mean S отдельно от physical acceptance. Sampled test seeds801…816.
Сравнение с прежней M описательное: участок оценки изменился.

## Проверки и сохранение

До main:25 oracle случаев; reward sums равны среднему активных S; нулевой
terminal remaining; skill terminal отличается от physical failure;
нет SB3 timeout augmentation в buffer rewards. Проверка actor output при
изменении только clock — точное равенство; critic имеет clock input.
Прогнать два настоящих PPO rollout и exact повтор второго после strict
checkpoint, включая optimizer/RNG/полную физику; старый schema отвергается.
Дополнительно временный env с разными end times проверяет разные реальные
числа шагов, не только конфигурационный словарь. Эти временные данные не
входят в main. Запустить существующий pytest suite без расширения набора.

Strict checkpoint содержит окна, observation order/action map, gamma/λ,
источники/data/lower/S hashes, optimizer/value/monitor/RNG и runtime state.
Resume сохраняет все counters и фазу. Старые schemas несовместимы.
Один тяжёлый процесс CPU12/nice19/idle I/O/threads1, локально без облака.
Generated outputs ignored `runs/motion_similarity_window/`.

## План и журнал версий

| Run | Начало | План |
|---|---|---|
|preflight|temporary fresh seed0|2 rollouts+exact repeat; не main weights|
|MW01|независимый fresh seed0|Прежнее расписание до success/plateau/cap|

Первая версия — конечное усреднение S, terminal semantics, critic horizon
и согласованная приёмка. Вместе они задают новую задачу. Их индивидуальный
вклад нельзя выделить по одному сравнению с MF01. Все дальнейшие изменения
постановки требуют новой версии до запуска.
