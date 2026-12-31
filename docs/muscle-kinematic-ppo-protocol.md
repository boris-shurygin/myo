# MUSCLE-KINEMATIC-PPO-01 v1.0

14 декабря 2026. Статус до запуска: подготовка.
База: **PPO-MUSCLE-1.0**; временное масштабирование из
[MUSCLE-LENGTH-FAST-PPO-01 v1.0](muscle-length-fast-ppo-protocol.md).
Журнал: [muscle-kinematic-ppo-results.md](muscle-kinematic-ppo-results.md).

## Вопрос и постановка

Может ли прежний малый actor непосредственно регулировать обобщённую
координату/скорость, вместо четырёх независимых мышечных заданий?
Новый совместный baseline задания и согласованной награды, не изолированное
сравнение только одной функции loss. Fresh actor/critic/optimizer; старые веса
и их best не переносятся. Никаких E/D/predictor/PD в этом lower.

Variant4: масса1кг, две мышцы80Н, независимая series-elastic state и passive
мышечная упругость, transport40мс, activation15/50мс, physics1мс,
excitation-control5мс. Банк неизменен: `runs/muscle_length_ppo/dataset.pt`,
SHA256 `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
12 train/4dev/4test клипа6с: удержания, smooth transfer, sine, asymmetric.
Цели — actual q/v записанного физического движения, не исходная эвристическая
кривая. Native snapshots, FIFO/активации/мышцы/предыстория восстанавливаются.
Balanced clip shuffle, random train start0…180 на сетке20мс, эпизод2,4с.
На входе только текущие q*/v*; цель обновляется20мс, не интерполируется.
Future actual student outcomes в observation отсутствуют.

## Входы и сети

Actor28: q*/.05, v*/.1; затем прежние26 causal sensory/history значений
(MT длины/скорости2+2, fiber длины/скорости2+2, tendon длины/скорости2+2,
force2, activation2, delivered2, issued excitation4×2). SI до нормировки.
Сенсорные скорости за20мс пересчитываются5мс. История16 последних5-мс
команд агрегируется в4 последовательных20-мс bins. Critic29 дополнительно
получает оставшуюся долю эпизода; actor отрезает clock. Целевые fiber lengths
не входят даже как дополнительные признаки.

Actor2×32 SiLU→linear4→две пары Beta alpha/beta→excitation2.
Critic4×128 SiLU→linear1 с value normalization с первого rollout.
Отдельные веса, никаких frozen частей. Seed0; начальный Beta mean равновесной
активации прежнего стенда при q=0, base concentration10; fresh RMSprop.
Два excitation канала остаются независимо исследуемыми при данном observation.

## Reward и приёмка

На каждом20-мс boundary после физического шага:
`cost=.5*((q-q_ref)/.005)^2+.5*((v-v_ref)/.01)^2`,
`reward=1-min(cost,25)`. Между boundaries reward0. Reference для ошибки —
текущий после шага native кадр. Physical failure получает дополнительный
штраф25 за каждую оставшуюся ещё не оценённую20-мс границу, включая ближайшую
при срыве между boundaries. Истинный finite-horizon terminal, bootstrap0;
PPO rollout сам по себе не заканчивает физический эпизод. Усилия пока не штрафуем.

M — средняя **необрезанная** cost по120 boundaries, пропущенные при failure
оцениваются25. Best: меньше failures, затем M. Контроль каждые32768 lower
решений на всех24 train +8dev случаях, starts0/120. M macro по32 случаям;
оба split показываем отдельно. Это явное отличие от прежнего dev-only выбора:
полный выбранный train-диапазон должен быть освоен до CALM.

Pass: qRMSE≤5мм,vRMSE≤10мм/с,без failures. Для reference span≥5мм также
actual/reference span∈[.5,1.5], correlation q≥.5 — прежний CALM критерий формы.
Успех: все32 случая на двух последовательных контролях. Test закрыт до
выбора best; финально best/last train/dev/test starts0/120, sampled test
seeds801…816. Noisy pass диагностический: в иерархии frozen lower работает mean.

Дополнительный gate перед CALM: native40-panel starts0/90 по тем же q/v
критериям должна пройти40/40, включая test. Это заранее заданный одноразовый
transfer gate, не выбор checkpoint по test. Если не пройден — останавливаемся
и разбираем lower; тестовые результаты не используются для тюнинга этого run.
При успехе регистрируем **отдельный** новый протокол CALM с q*/v* выходами,
frozen SHA нового lower и проверкой interface; старый CALM не resumes.

## PPO и расписание, отличия от default

RMSprop alpha.99 eps1e−5 momentum0 weight_decay0; clip.2,entropy.001,vf.5,
grad norm.5, normalized advantage, raw V для GAE, exact Beta KL.03 с откатом
weights+optimizer, PreciseBeta/PreciseBuffer. Backoff только если весь rollout
отклонён: LR/2 до1e−7. На смене стадии LR не повышаем.

| Поле | Default20мс | Здесь5мс | Основание |
|---|---|---|---|
|Rollout/minibatch/epochs|1024/128/10|4096/512/10|Тот же физический объём |
|gamma/lambda|.99/.95|.99^(1/4)/.95^(1/4)|Тот же физический горизонт |
|Eval/min stage/probe|8192/32768/8192|32768/131072/32768|Пересчёт времени |
|Motor cap|1048576|нет|Ранее принятый stop по успеху/плато |
|Selection/gate|исследование задаёт|train24+dev8, затем test/transfer gate|Не потерять сложные train |
|Task/reward|fiber-goals в родителе|q*/v* и их error|Пользовательская смена интерфейса |

Discovery LR3e−4/k1, consolidation3e−5/k81, acquisition1.5e−5/k729,
refinement7.5e−6/k729, одна probe7.5e−6/k81. Significant improvement2%
накопительно, patience4, минимум стадии131072; probe32768. Успех может
остановить раньше. После успешной probe post_probe7.5e−6/k81 минимум131072.
Probe сравнивается с anchor до её начала. Resume сохраняет все counters/RNG.

Один тяжёлый процесс CPU12,nice19,ionice3,Torch/BLAS1,локально/headless.
Snapshot включает source/protocol/dataset SHA, порядок наблюдений/action map,
физику/FIFO/sensors/history/native sampler, PPO/optimizer/value/RNG/monitor.
Fail на несовместимом checkpoint. Smoke128/128/1 отдельно, не motor result.

## План и журнал изменений

| Run | Протокол | Условия | Статус |
|---|---|---|---|
|MKP0-smoke|1.0|Fresh, сокращённый plumbing|Подготовка |
|MKP1-fresh5|1.0|Fresh2×32, full40, q*/v*|Подготовка |

| Версия | Изменение | Намерение | С какого запуска |
|---|---|---|---|
|1.0|Новое задание/награда, полный train+dev gate|Обобщённая координата вместо независимых мышечных целей|До MKP0/MKP1 |
