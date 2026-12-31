# KS-EXPLORE-AUDIT-01 v1.0: что реально находило исследование

Регистрация16 декабря2026 до replay. База PPO-MUSCLE-1.0;
в точности воспроизводится [KS-LAMBDA-01 v1.0](kinematic-skills-lambda-protocol.md).
Это диагностическое повторение старых updates на disposable copies, не новая
гипотеза обучения, не продолжение mainline и не подбор параметров.
[Журнал и результат](kinematic-skills-exploration-audit-results.md).

## Вопрос и постановка

Находили ли sampled команды полезные последовательности, полноценные удачные
эпизоды и получает ли найденное поведение закрепление? Исторические aggregate
updates не сохраняют все траектории. Две ветки lambda095/lambda1 повторить
из их initial204800 до last237568: ровно32 genuine1024/80PPO+8D rounds/ветку.
Сохранить старые веса/optimizer/value/RNG/FIFO/историю и прежний алгоритм
с LR7,5e−6/k81,gamma.99,GAE.95/1. Параметры, dataset, reward, входы,
acceptance и lower полностью наследуются из версии1.0. Никаких новых
exploration schedules, дополнительных probes или early stopping по результату.
Бюджет replay фиксирован историческими32768 решениями, не новой plateau.
Предыдущие mainline checkpoints/logs неизменны. Исторический initial/best/last
hash и next-update hashes служат контролем точности воспроизведения.

## Запись и сопоставление

1. Callback записывает переданный sampled action, mean/std/alpha/beta того
   же распределения, causal obs, q/v/reference, raw physical reward, episode
   identity/start/frame. Callback не рисует noise, не меняет actions/rewards
   buffer, weights или случайные состояния. После каждого genuine update
   на тех же obs/actions измерить Δlogp и Δmean. Сохранить raw GAE/returns/V.
2. Shadow mean policy из **того же native snapshot** эпизода, с feedback,
   тем же текущим actor и тем же frozen lower. На границах PPO actor меняется
   одновременно для настоящего и shadow исполнения. Shadow не записывается
   в buffer/D replay и не потребляет RNG. Это причинное сравнение sampled
   против mean исполнения при одинаковых задаче/начале/расписании весов,
   не изолированный эффект конкретного одиночного действия.
3. Эпизоды, обрезанные началом/концом изучаемых32768 решений, пометить partial
   и не включать в full-episode success. Полные120 шагов оцениваются прежним
   gate5мм/10мм_с/gain/correlation. Отдельно C50, M10 и real discounted return
   **без** V/bootstrap. Улучшение C50≥10% относительно paired mean —
   диагностический порог заметной пользы, не новый acceptance/reward.
4. По holds отдельно: доля шагов sampled q* ближе к reference чем mean q*,
   длины серий с отклонением от mean в сторону reference, величина sigma
   относительно смещения среднего. Направление команды не объявлять доказанной
   физической полезностью: команды имеют задержку. Exact marginal probability
   q* попасть в reference±1мм вычислить через Beta CDF с сохранёнными α/β.
   Это свидетельство охвата конкретной команды, не необходимое условие PPO:
   среднее может сдвигаться постепенно без редкого прыжка сразу к reference.
5. Сравнить Δlogp полезных sampled последовательностей/направлений и GAE;
   per-rollout centered A — диагностическая агрегация, реальный optimizer
   нормирует A по minibatch. Не требовать увеличения каждого logp при общих
   весах. Не смешивать хорошую награду с высоким ответом D: D — observer.
6. До6 exemplars/ветку: первые3 successful sampled/failed paired mean;
   затем best positive paired C50 gain, min M10, best hold+18 gain без
   дублирования. Проверить mean финальной сохранённой policy из тех же
   native snapshots: это проверка сохранения выбранных свидетелей, не
   независимый test и не полная оценка всех найденных эпизодов.

## Контроль точности и границы

В первом1024 и на8192/32768 policy/D hashes обязаны совпасть с исходным
preflight/best/last. На всех32 шагах native last_audit fields совпадают со
старыми logs (кроме elapsed). Одинаковая последовательность mean shadow
actions из одного snapshot должна воспроизводить физику, если подать её
на две копии; включить короткий preflight. Проверить callback distribution
logp против native logp, reward C50, независимую рекурсию GAE с timeouts,
полные episode q/v metrics. Диагностические вычисления не потребляют RNG;
final mainline replay hash защищает от скрытого вмешательства.

Learning runtime/runner/протоколы не меняются. Full pytest повторно не нужен:
изменяется только diagnostic recording/analysis, без dynamics/timing/
observations/reward/checkpoint serialization. Проверки нативного replay
обязательны; smoke не заменяет оценку исполнения. Все реальные команды —
в docs/validation.md. Runroot `runs/kinematic_exploration_audit/KEA01/`:
protocol/source snapshots, per-rollout NPZ, episode rows/examples, reports/PNG.
Source SHA/parent hashes фиксировать до replay. CPU12/nice19/ionice3/threads1,
один тяжёлый процесс. Все generated artifacts ignored, нет cloud/downloads.

Ограничения: изучаются **последние32768** решений каждой ветки, не ранние
discovery200k. Random starts отличаются от фиксированных0/90, поэтому успех
training episode не означает освоение обязательного control bank. Нельзя
выводить отсутствие полезных действий из отсутствия успешных полных эпизодов.
Два matched seed0 replay — не два независимых training seeds. Проверка
выбранных extremal examples подвержена selection bias.

## Журнал изменений

| Версия | Изменение | До применения |
|---|---|---|
|1.0|Полный exact replay двух исторических λ веток; causal paired mean shadow; только новые измерения|KEA01|
