# KS-READY-D-01 v1.0: один автономный навык с обученным D

18 декабря 2026. Зарегистрирован до первого PPO.
База [PPO-MUSCLE-1.0](training-protocol.md), постановка
[KS-FIXED-CYCLE-01 v1.0](kinematic-fixed-cycle-protocol.md),
выбор D [KF-D-R1-01 v1.0](fixed-cycle-r1-sweep-protocol.md).
[Журнал](fixed-cycle-ready-d-results.md).

## Вопрос и область вывода

Обучить один автономный синусоидальный навык с постоянным кодом,без clock,
фазы,скользящего контекста и покадрового q/v reward. Frozen muscle controller
5мс исполняет q*/v* среднего20мс. Это новая линия с заранее обученным D и
сохранением физических контрпримеров,не one-factor A/B с KF01.

## Постановка и входы

Данные/физика/action mapping/метрики полностью KS-FIXED-CYCLE-01 v1.0:
один native train_sine_1 frames140…280,период2,8с;raw M42 неизменен.
Resets140…279 с полными native состояниями/FIFO/упругостью/history;
100мс pure unscored warm-up вне PPO/GAE/D,120 scored решений2,4с.
Физика1кг,2×80Н,physics1мс,transport40мс,activation15/50мс,
независимая series elasticity. Frozen lower
`runs/muscle_kinematic/speed50/best.zip`,policy SHA
`e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
Actor/critic state18+z8→каждый2×128SiLU→Beta2/normalized value.
State18:q/v,fiber lengths/velocities,tendon lengths/forces,activations,
3 прошлые пары q*/v*. Выход absolute q*/v*:center[.0135,.0035],
scale[.0316,.0185] SI. Никаких внешних target q/v на входе actor.
E42→2×128SiLU→unit8, D history32+z8→2×128SiLU→linear1.
D history16 q/v snapshots20мс,newest-first300мс,scales[.05м,.1м_с].
Motor reward max(0,1−.25(D−1)^2)−10*failure;без прямой ошибки q/v.

## Инициализация

- Actor/critic свежие,seed0,RMSprop/value statistics/моторные counters свежие.
- E взят из строгого KF01/sine1/last.zip и **заморожен**. Один M не требует
  изучения новых identity;это намеренное отличие,чтобы сохранённый D получил
  точно тот же z. В будущем репертуаре это решение нужно пересмотреть.
- D/Adam из **KR01/r1_0.5_seed20261217/last.pt**. Seed выбран первым в заранее
  заданном списке,не по test. Это D-only weights,не полный PPO checkpoint;
  импортировать явно,проверить parent SHA/E(M)/source hashes.
- D inherited updates1208+20480=21688;счётчик Adam не сбрасывать. Отдельно
  считать новые D updates и новые PPO transitions. D trainable,не фиксирован.
- Initial replay8192 и train/dev holds из KD01/data.npz;3 train holds
  min/center/max. Oracle dev только starts140/210;closed extra175/245 не QA.
  Физические test holds KR01 q25/q75 не используются для нового D fitting.

## PPO и остановка

Стандарт без изменений:rollout1024/minibatch128/epochs10,RMSprop alpha.99,
eps1e−5,momentum0,decay0,gamma.99,GAEλ.95,clip.2,entropy.001,vf.5,
gradnorm.5,adv/value normalization,raw V GAE/bootstrap,exactBetaKL.03 rollback.
Первый rollout **сразу PPO**,поскольку D уже обучен;не повторять пустой bootstrap.
Discovery32768 LR3e−4/k1,consolidation32768 LR3e−5/k81,
acquisition≥32768 LR1.5e−5/k729,refinement≥32768 LR7.5e−6/k729,
одна probe8192 LR7.5e−6/k81;при прогрессе post_probe≥32768.
Whole-rollout rejection→LR/2,floor1e−7;на сменах стадий LR не повышается.
Контроль8192,значимый накопительный прогресс2%,patience4 после минимума,
cap1048576 scored решений. Начальный checkpoint участвует в best.

Оценка как KF01:mean starts140/210,420 scored8,4с;один global phase shift,
M10=.5(qRMSE/.005)^2+.5(vRMSE/.01)^2. Успех:no failures,q≤5мм,v≤10мм/с,
gain.5…1.5,corr≥.5,period ratio.8…1.2. Два2/2 подряд→success.
Не ослаблять эти условия. Best failures→M→earliest tie.
Final best/last:extra mean175/245 иsampled801…816×140/210,новые виды
движений не объявлять test. Показать trajectories/q*/v*/phase portrait.

## Online D

LS ±1,Adam3e−4,batch128real/128fake,R1=0,5,head L2.01,trunk L2 1e−4,
gradnorm5,прежняя reward-парабола. Все поколения policy остаются source-fake
для adversarial LS;похожесть не меняет provenance labels.
Real train indices i%5!=4;dev i%5==4. Fake128:32current+32 replay(current+
retained history)+64 train holds. Replay recent8192 обновлять после fit.
E/actor/critic не меняются во время D fitting;PPO не дифференцирует через D.
Текущий rollout оценивается прежним D;PPO использует именно эти сохранённые
rewards/GAE,затем D доучивается перед следующим rollout. Reward задним числом
не пересчитывать. До следующего сбора обязательно пройти QA.

Online QA сохраняет KR01 positive/holds/jitter thresholds:
real/oracle positive≥.9,oracle reward≥.65;каждый dev hold negative≥.9,
real-minus-hold reward≥.1;noise sign flips≤5%,p95 |Δreward|≤.05 для
real/oracle/dev holds,4 fixed uniform jitter q±0,1мм/v±0,2мм_с.
Проверять current и replay **явно далёкие** windows:nearest real history
normalized MSE≥.01 (coarse KF01 threshold);для каждой непустой группы
≥.9 negative иreal-minus-far reward≥.1. Если far group пуста,показать
not_applicable_overlap,не требовать отвергать похожие на real движения.
Это QA,не motor reward/teacher/новый эталон. Показать также все generated
raw scores без фильтра ичисло near/far;не путать provenance accuracy с distance.

Первый fit:minimum8 updates,checks затем каждые64;готовность3 последних
passes и≥6/8 последнего tail (до8 проверок ready=False). Это применение
stable QA из KR01 к каждому новому fixed current pool. Minimum8 не означает
разрешение на выход после8 при отсутствии стабильности.
Fit32768/recovery131072 с последнего motor rollout,total1048576 включая
inherited21688. До32768 не объявлять D plateau;далее checks chunks512,
6 checks без накопительного0,5% dev LS прогресса→discriminator_plateau.
Dev LS:real dev и .5 replay+.5 dev holds,для диагностики как KR01.
QA passed→fit завершён;не прошла→нет следующего motor rollout.
Initial pretrained D должен пройти anchor QA до learning. Fitting может
начать менять fake pool только после первого1024 scored rollout.

## Наследование/изменения

|Поле|KF01|Новый опыт и гипотеза|
|---|---|---|
|E|Обучался actor PPO|Frozen imported;сохраняем смысл pretrained z|
|D init|Fresh|Обученный R1=0,5;перенос результата KR01|
|Negative pool|Current/replay|Добавлены постоянные physical train holds|
|Readiness|В основном real|Stable real/holds/oracle/jitter +current/replay far|
|Bootstrap|Первый rollout без PPO|D уже готов;первый PPO сразу|
|PPO schedule/physics/architecture/M|Default KF01|Без изменений|

Совместный проверяемый пакет,не причинный вывод об одном R1. Никаких новых
движений,увеличения сети или смены LR/шума/бюджетов вне таблицы.
Один heavy процесс CPU12/nice19/ionice idle/threads1,локально/headless.

## План и проверки

|Run|Что проверяет|Статус до запуска|
|---|---|---|
|KRD01/preflight|Импорт D/E/Adam,constant code,native oracle,real PPO+D exact resume|Не запущен|
|KRD01/sine1|Один автономный навык,default PPO+online D|Не запущен|

Entry point `scripts/train_kinematic_ready_d.py`,runtime
`src/myo/vertical_kinematic_ready_d.py`. Новый schema/строгий loader;
исторические pinned файлы не редактировать. До learning snapshot source
SHA/config/parent/data identities. Сохранять физику/очереди/оба optimizer,
value stats/RNG/counters/QA history. Regression для frozen E ибез clock,
приёма/отклонения far QA иexact resume. Full pytest по AGENTS.md;
реальные результаты в validation.md. Финальные independent metric/reward
и strict replay,графики. Generated weights/data только ignored runs.

## Журнал версий

|Версия|Изменение|Применение|
|---|---|---|
|1.0|Новая линия с pretrained D иfrozen E,stable online QA|До всех KRD01 runs|
