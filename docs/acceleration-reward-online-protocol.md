# ONLINE-01: небольшие обновления D между раундами PPO

**ACC-REWARD-ONLINE-01 v1.0, 6 декабря2026.** База PPO-MUSCLE-1.0;
контроль [ACC-REWARD-PPO-01 v1.0](acceleration-reward-full-protocol.md).
Отдельный APF02; протокол записан до запуска. Начать после завершения
APF01, если статическая reward не дала успешного lower.

## Гипотеза / один фактор

Ранний D помогает отдельному update, но actor со временем может получать
большую награду за неподходящее поведение. Проверяем **только расписание
обновления D**: вместо полного замораживания —короткий refresh на свежем
replay после каждого PPO round. Не возвращаем тысячи updates до readiness,
не меняем loss, положительные данные, архитектуру или кодирование.

Статический APF01 и online APF02 стартуют из **одних** parent actor,
prefit critic, finite128 D, frozen reward encoder, saved actual physics,
RNG и optimizer. APF02 не продолжает APF01. Первый PPO block до refresh
должен совпасть точно. Warmup D128 —общее исходное состояние, не128 updates
после каждого rollout.

## Расписание D

1. Выполнить неизменный блок APF01:1024 sampled commands,2048 actual future
   labels, ordinary actor GAE, observed MC VF targets, guarded PPO update.
   Reward D/E неподвижны внутри всех3072 команд и данного PPO update.
2. Число D minibatches равно **числу принятых PPO minibatches** этого блока,
   диапазон0…80. Это единый заранее выбранный ratio1:1, не tuning по loss.
3. Adam3e−4 с сохранёнными moments исходного finite128; batch128 real/128
   fake. Real —равномерные11 finite windows, как в APF01. Fake —7/8 из
   актуального replay8192 (равномерно episodes, затем frames),1/8 прежний
   equilibrium bootstrap. Отдельный унаследованный `discriminator_rng`;
   D sampling не расходует RNG actor/noise.
4. LS labels+1/−1, R1 real5, final-weight L2=0,01, grad clip5; без VDB,
   instance noise и error labels. Code вычисляется **frozen reward E**,
   а не плавающим actor E. Обновляется D; reward E не меняется.
5. После refresh скопировать D в reward D, не вызывая старый `freeze_reward`,
   который заменил бы также encoder. Новая reward действует со следующего
   физического шага. Сохраняются D optimizer/RNG/total counters.

Actor/V не дообучаются во время refresh. Не relabel старые actor advantages;
не смешивать reward versions внутри rollout или MC future. Изменение D
создаёт реальную задачу для critic: V следующего блока должен адаптироваться
к новой reward. Это следствие проверяемого фактора, не скрытая поправка.

## Всё остальное / stop / сравнение

Полностью наследуем APF01: physics, observations143, actor/critic, predictor,
Beta64, LR/noise stages, budgets1048576 physical commands,1024+2048,
gamma0,99/lambda0,95, guarded PPO,2% plateau/4 checks/min32768, одна probe,
приёмка acceleration M≤0,5/coverage≥70%/no failure в q0 и actual states
на двух regular checks. Считаем все lookahead команды; actor counters,
elapsed time и D updates сообщаем раздельно. Fixed reward E остаётся
неизменным; new D count больше нуля только в этом варианте.

Best выбирается по failures и max M(q0,actual), earliest tie; final strict
reload mean и16 sampled seeds801…816. Сравнить старт, общие nominal slices,
best/last, q0 отдельно от actual, coverage, noise stage, failures, reward
и её drift, accepted PPO, D updates и время. Изменение actual probe state
означает, что это сравнение целых runs, не парные одинаковые test states.
До финального вывода дополнительно replay обоих policies из общей панели
состояний, уже зафиксированных ARU02; без обучения и нового выбора D.

Это один training seed/warm start; не заявлять статистическую гарантию,
универсальность ratio1:1 или полный ASE. Внешнюю награду позы/скорости,
phase locking и дополнительные эталоны не добавлять. Если online тоже
останавливается без освоения, фиксируем отрицательный результат, не
подменяем успехом локальные проценты улучшения.

## Проверки / воспроизводимость

Новый opt-in runner `scripts.train_acceleration_reward_online`, schema
`myo.acceleration_reward_online.v1`; APF01 runner не редактируется.
Копия алгоритма APF01 с явным diff сохраняется вместе с pre-run sources.
Тест: D refresh меняет только D, сохраняет actor/reward E/global RNG,
а его optimizer/RNG восстанавливаются точно после checkpoint reload.
Повторить полный pytest перед run. Отдельный `--preflight` —один полный
блок с refresh, не обученный skill; strict reload. Первый блок APF02
до refresh сверить с APF01. Один CPU12/nice19/idle I/O/threads1.

## Журнал

| Run | Статус | Результат |
|---|---|---|
| APF02 | Завершён `motor_plateau` | 175104 physical commands,3930 PPO и3930 D minibatches; лучший срез132096, полного успеха нет |
| Pre-run decision | APF01 остановился `motor_plateau` на116736 commands | Online contrast обоснован: reward выросла без освоения ускорительной формы |
| Targeted check | 3 passed за6,66с | Инварианты D-only refresh и точного восстановления optimizer/RNG прошли до full suite |
| Full pytest | 341 passed,1 skipped,7 warnings за387,40с | Перед APF02; original runtime/runner неизменны |
| APF02-preflight | Exit0;3072 commands,80 PPO и80 D minibatches,19,96с | Strict reload прошёл; первый PPO audit до refresh точно совпал с APF01; это smoke, не освоение |

## Результат APF02

979,51с до final replay;58368 actor samples и116736 actual future labels.
Motor budget1048576 не исчерпан: plateau после refinement и единственной
неудачной probe. Новые D updates3930 считаются отдельно от initial128
и legacy history parent275968. Первая PPO audit строка совпала с APF01;
policy+critic hash после первого PPO в двух preflights совпал побайтно.
Strict load/replay best иlast прошли; physical failures0.

| Policy /режим | q0 M | Actual M | q0 coverage | Actual coverage |
|---|---:|---:|---:|---:|
| Best132096 /mean | 0,93606 | 0,25598 | 0 | 100% |
| Best /sampled, среднее16 | 0,56110 | 0,52053 | 37,5% | 61,4% |
| Last175104 /mean | 0,91576 | 26,5632 | 0 | 0 |
| Last /sampled, среднее16 | 3,32839 | 27,4356 | 0,57% | 0 |

Есть **частичное исполнение**: actual случай best проходит прежние M/C
criteria, а q0 не проходит в первом1,2с. Best actual RMS a0,192м/с²,
D reward≈0,0040; низкая adversarial reward сама по себе не опровергает
внешнюю soft metric. Дальнейшее обучение ухудшает actual результат.

Но это не общий winner: [COMPARE-01](acceleration-reward-comparison-protocol.md)
даёт на общих16 states mean M102,22 против84,67 у frozen best и95,45 у
start,coverage0. Изменение current actual state создавало оптимистичную
оценку переносимости. [REPLAY-01](acceleration-reward-replay-protocol.md)
разделяет задержку старта, устойчивое движение и плохие initial states.
Не называем полный PPO protocol решённым и не меняем stop rules задним числом.

## Изменения

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Frozen D →ограниченный refresh1:1 | Проверить, удерживает ли online D полезность reward при последовательных actor updates |
