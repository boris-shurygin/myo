# MUSCLE-KINEMATIC-ERROR-01 v1.0

14 декабря2026. **Условный опыт**, до завершения MKP1 не запускается.
База PPO-MUSCLE-1.0, все численные overrides из
[MUSCLE-KINEMATIC-PPO-01 v1.0](muscle-kinematic-ppo-protocol.md).
Журнал: [muscle-kinematic-error-results.md](muscle-kinematic-error-results.md).

## Гипотеза и единственное изменение

MKP1 учится правильному знаку q*/v* коррекции, но feedback слабый и есть
большое запаздывание/смещение. Возможная причина — PPO труднее самостоятельно
выделить разности целевых и текущих обобщённых координат из коррелированных
абсолютных сигналов. Это гипотеза, не установленная причина.

Меняем **только представление двух целевых входов**:

`[q*/.05, v*/.1] → [(q*−q)/.05, (v*−v)/.1]`.

Внешнее задание остаётся абсолютными q*/v*. Текущие q/v берём из текущей
физики; в прежнем входе они уже выводились из MT-path lengths/velocities.
Новой информации и будущих outcomes не добавляем, размерность не меняем.
Это преобразование координат входа, не готовый PD и не вычисление torque.
На теле аналог — ошибки суставных углов/угловых скоростей.

## Остальные поля закреплены буквально

- Variant4,1кг/две80Н мышцы, series elasticity+passive elasticity,
  transport40мс,activation15/50мс,physics1мс,control5мс,goal/reward20мс.
- Тот же native банк SHA `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`,
  те же12train/4dev/4test clips6с,balanced shuffle,start0…180,эпизод2,4с,
  native physical snapshots/FIFO/history. Test переиспользуется для сравнения
  исследований, policy на нём не обучается; новый неизвестный benchmark не заявляем.
- Actor28→2×32 SiLU→Beta2 (2116 params),critic29→4×128→normalized V (53505).
  Fresh seed0/optimizer/value/RNG, **те же начальные веса**, что в MKP1;
  начальный balanced Beta mean/base concentration10. Clock только critic.
- Reward/M/pass/selection: абсолютно те же q5мм/v10мм/с, gain[.5,1.5],corr≥.5,
  macro train24+dev8,success all32 twice; native40 gate starts0/90 и final test.
  Никаких effort/D/predictor/teacher action labels.
- RMSprop(.99,1e−5,momentum0,decay0),rollout4096/batch512/epochs10,
  gamma.99^(1/4),lambda.95^(1/4),clip.2,entropy.001,vf.5,grad norm.5,
  normalized advantage/value,raw V для GAE,exact Beta KL.03/rollback.
- Fresh discovery LR3e−4/k1,consolidation3e−5/k81,acquisition1.5e−5/k729,
  refinement7.5e−6/k729; каждый минимум131072; одна probe32768 LR7.5e−6/k81.
  Eval32768,patience4,cumulative2%,success confirmations2,whole-rollout
  rejected→LR/2 floor1e−7. Motor cap нет. Не наследуем fine-tuning LR/critic
  или optimizer от MKP1. Resume сохраняет counters; готовый run не resumes.
- Best/last mean train/dev/test0/120,sampled test seeds801…816,40-case
  transfer0/90,local±5мм dev probe. Test не выбирает best.
- Один CPU12,nice19,ionice3,Torch/BLAS1,локально/headless. Полные source/
  protocol/data/goal-view/checkpoint SHA и physical/PPO/RNG snapshots;
  absolute/error checkpoint несовместимы по contract, не только по shape.

## План и выводы

Запускаем MKE1 с нуля только если MKP1 не проходит gate после своего
неизменного протокола. Ранний старт второй линии/остановка первой ради неё
запрещены. До начала — same-initial-weights/physics и strict-resume tests.
MKP1 не переписываем. Сравнение на общих5-мс counters, best/last отдельно.
Улучшение свидетельствует о пользе координат входа в данном PPO, не о большей
ёмкости сети или изменении физической возможности. Один training seed.

В CALM возвращаемся только с проверенным q/v lower; goal-view и SHA
включаются в его adapter contract. Существующий fiber-goal CALM не resumes.

| Run | Версия | Изменение | Статус |
|---|---|---|---|
|MKE0-smoke|1.0|128/128/1,отдельная plumbing проверка|Подготовка |
|MKE1-error5|1.0|Absolute→error при той же сети/протоколе|Условный,не запущен |

| Дата/версия | Намерение | С какого запуска |
|---|---|---|
|14 декабря2026/v1.0|Один causal factor: goal input coordinates|До MKE0/MKE1; MKP1 без изменений |
