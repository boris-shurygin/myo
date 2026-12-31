# MUSCLE-KINEMATIC-REWARD-01 v1.0

14 декабря 2026. Протокол зарегистрирован до первого запуска.
База **PPO-MUSCLE-1.0**, конкретный контроль —
[MUSCLE-KINEMATIC-ERROR-01 v1.0](muscle-kinematic-error-protocol.md).
Журнал: [muscle-kinematic-reward-results.md](muscle-kinematic-reward-results.md).

## Паспорт и единственный фактор

Проверяем, мешал ли освоению q/v слишком большой относительный вес скорости
по сравнению с прежней fiber-goal наградой. Изменяем **только масштаб скорости
в обучающей награде**: 0,01→0,05 м/с, то есть уменьшаем её коэффициент в25раз.
Это не восстановление старого задания волокнам: система по-прежнему получает
положение/скорость груза, а внутреннее натяжение выбирает самостоятельно.
Вывод об информационной достаточности или ёмкости сети этим не доказывается.

Контроль — завершённый fresh MKE1-error5, новый вариант — fresh MKR1-speed50.
Один training seed0 и прежний банк; устойчивость по независимым seeds и новый
неизвестный benchmark не заявляем. Test уже известен из предыдущих исследований,
но не используется ни в PPO, ни при выборе checkpoint.

## Зафиксированная постановка

- Variant4,1кг,2×80Н, независимая series elasticity и пассивная упругость мышцы;
  transport40мс, activation15/50мс, physics1мс, excitation5мс, goals/reward20мс.
  Без fatigue, PD, predictor, D, effort reward и teacher excitation labels.
- Банк `runs/muscle_length_ppo/dataset.pt`, SHA256
  `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
  12train/4validation/4test clips6с, hold/transfer/sine/asymmetric;
  native q/v labels, физические snapshots/FIFO/history, balanced clip shuffle,
  train starts0…180 на20-мс сетке, episode2,4с=480команд. Данные не расширяем.
- Actor28: первые два `(q*−q)/.05,(v*−v)/.1`, остальные26 ощущений/истории
  буквально как MKE1. Волокна/сухожилия/force/activation/delivered — сенсоры,
  отдельно4×2 bins истории80мс. Будущих student outcomes нет.
  Critic29 дополнительно получает remaining episode fraction; actor clock не видит.
- Actor2×32 SiLU→linear4→Beta2,2116 параметров; отдельный critic4×128→normalizedV,
  53505 параметров. Те же fresh веса/initial Beta mean и base concentration10,
  что MKE1; новые optimizer/value/RNG. Старые checkpoint не продолжаем.

На каждой20-мс границе:

`reward_cost=.5*((q−q_ref)/.005)^2+.5*((v−v_ref)/.05)^2`

`reward=1−min(reward_cost,25)`.

Промежуточные5-мс rewards0. При physical failure прежний дополнительный
штраф25 за каждую оставшуюся неоценённую20-мс границу, включая ближайшую
при срыве между boundaries. Finite terminal bootstrap0; PPO buffer сам по
себе физику не сбрасывает. Цена failure, clipping и остальные веса прежние.

## Неизменные метрика и приёмка

Для сравнения **не ослабляем критерии вместе с наградой**:

`metric_cost=.5*((q−q_ref)/.005)^2+.5*((v−v_ref)/.01)^2`.

M — средняя необрезанная metric_cost на120границах, missing failures25,
macro train24+validation8. Best: failures first, затем M, initial участвует.
`info.cost` остаётся этой метрикой; отдельно `info.reward_cost` для PPO.
Reward и приёмка намеренно имеют разные скоростные веса: иначе улучшение
числа passes могло бы означать только облегчение проверки.

Pass: qRMSE≤5мм,vRMSE≤10мм/с,failures0; при reference span≥5мм также
gain[.5,1.5],q-correlation≥.5. Успех — все32 на двух последовательных controls.
Финально best/last train/dev/test starts0/120, noisy test seeds801…816;
best native40 gate starts0/90 и read-only q*±5мм dev probe. Test не выбирает best.
Оценочный runtime MKE1 можно использовать без изменения: его observations,
physics и metric совпадают, а rewards при оценке не используются.

## PPO, плато и ресурсы

Все значения буквально наследуются от MKE1 v1.0:

| Поле | Значение |
|---|---|
|Actor/critic optimizer|RMSprop alpha.99,eps1e−5,momentum0,decay0|
|Rollout/batch/epochs|4096/512/10|
|Gamma/lambda|.99^(1/4)/.95^(1/4)|
|Clip/entropy/vf/grad norm|.2/.001/.5/.5|
|Advantage/value normalization|С начала; GAE использует rawV|
|Exact Beta KL guard|.03,rollback weights+optimizer; ratio guard1e−8|
|Discovery|131072,LR3e−4,k1|
|Consolidation|Ещё131072,LR3e−5,k81|
|Acquisition|Минимум131072,LR1.5e−5,k729,затем plateau|
|Refinement|Минимум131072,LR7.5e−6,k729,затем plateau|
|Одна probe|32768,LR7.5e−6,k81; сравнение с anchor до probe|
|После удачной probe|Минимум131072,LR7.5e−6,k81,затем plateau|
|Controls/patience/significant improvement|32768/4/2% накопительно|
|Успех|Два подряд32/32,может остановить раньше|
|Motor cap|Нет,как в MKE1; success/plateau/numerical/interrupted|
|LR backoff|Только whole-rollout rejected→LR/2,floor1e−7|
|Ресурсы|Один CPU12,nice19,ionice3,Torch/BLAS1,локально/headless|

На переходе стадии optimizer/value/RNG сохраняются. Resume сохраняет все
counters/anchor/best и не возобновляет завершённый run под той же версией.
Общие срезы сравнения — каждые32768 до меньшего фактического stop, в частности
196608/393216/524288, если достигнуты. Дополнительно final best/last.
Если новая линия короче, не объявляем несостоявшийся срез результатом.

## Проверки и план запусков

До main: behavioral test одной физической траектории при одинаковых actions:
те же observations/physics/metric, меняется только reward; одинаковые fresh
веса и точный next PPO/physical resume; неправильный reward contract отвергается.
`python3 -m pytest -q` по связанной ветке, native smoke128/128/1 отдельно.
Smoke не становится parent основного обучения. Веса/data/rollouts ignored.
Source/protocol/data/reward/observation/action/physics SHA сохраняются;
старые runtime/протоколы не меняются. После main strict best/last replay,
независимый RMSE/monitor/best audit и просмотр графиков.

| Run | Версия | Условия | Статус до запуска |
|---|---|---|---|
|MKR0-smoke|1.0|Fresh128/128/1,отдельный каталог|Подготовка|
|MKR1-speed50|1.0|Fresh4096/512/10,reward velocity50мм/с|Подготовка|

Entry point: `.venv/bin/python3 -u scripts/train_vertical_kinematic_reward.py`,
output `runs/muscle_kinematic/speed50/`. Smoke `--smoke --output
runs/muscle_kinematic/speed50_smoke`. Старые MKP/MKE не перезаписываются.

| Дата/версия | Намеренное отличие | С какого запуска |
|---|---|---|
|14 декабря2026/v1.0|Только learning reward velocity scale10→50мм/с; metric/gates10 сохранены|До MKR0/MKR1|
