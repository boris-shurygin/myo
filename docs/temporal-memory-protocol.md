# TEMPORAL-MEMORY-01 v1.0

29 декабря2026, зарегистрирован до первого PPO rollout. База организации
**PPO-MUSCLE-1.0**; непосредственный контроль —
[MHP01 v1.0](motion-similarity-hold-ppo-protocol.md).
Журнал: [temporal-memory-results.md](temporal-memory-results.md).

## Вопрос и единственный фактор

Помогут ли причинные EMA-следы текущих ощущений и выданных q*/v* команд
среднему контроллеру точнее исполнять пять кодов и восстанавливаться после
возмущений? TM01 fresh seed0 против готового MHP01 seed0. Единственный
фактор — доступ к фиксированной памяти50/150/500мс и12 соответствующим
входам actor/critic. S/lower/физика/задачи/награда/протокол неизменны.
Возраст команды верхнего, фаза эталона, новый tempo input и GRU не добавляются.

## Фиксированная память и инициализация

x=(q,v,q*_issued,v*_issued) вSI; issued — последняя уже выданная команда
среднего. После каждого20мс физического интервала, когда новые q/v известны:
`m_tau(t)=exp(-dt/tau)*m_tau(t-dt)+(1-exp(-dt/tau))*x(t)`.
Три tau50/150/500мс. Наблюдение не изменяет память; update ровно один раз
после каждого реального шага, включая100мс прогрева. Следы не сбрасываются
при техническом PPO cut, вызове observation, смене стадии или сохранении.
При новом эпизоде их начальное значение — фактический x текущего исходного
состояния. Для RSI400мс они восстанавливаются из реального исходного состояния
и20 записанных прошлых переходов K5T01, включая q/v и применённые q*/v*;
использование trace после400мс запрещено. Физические очереди/упругие состояния
RSI не меняются. EMA хранится в checkpoint вSI с counters/init flag.

Наблюдение73:state18 + canonical42 + memory12 + critic-only remaining1.
Memory order:tau ascending, внутриq/v/issuedq/issuedv. Масштабы памяти
50мм/100мм·с⁻¹/50мм/100мм·с⁻¹, только на границе observation. E получает
прежние42canonical. Actor:state18+z8+memory12. Critic:тот же контекст с
отсоединённым z плюс remaining1. Скрытые слои прежние2×128SiLU.

Память входит дополнительной линейной проекцией12→128 без bias в первый
preactivation actor и critic. Это эквивалентно расширению первой матрицы,
+3072 trainable weights, новых hidden layers нет. Новые проекции изначально0;
все прежние fresh weights берутся из идентичной seed0 инициализации MHP01,
**не из обученного актора**. Initial distributions/V обязаны точно совпасть
с контролем даже при ненулевой памяти. Optimizer/V statistics fresh.
Это не отделяет пользу информации от3072 дополнительных weights и не
сравнивает отдельные tau. Контроль PPO повторно не обучаем.

## Полное наследование MHP01

1кг/2×80Н, MuJoCo physics1мс/lower5мс/middle20мс; transport40мс,
activation15/50мс, независимое упругое сухожилие, fatigueoff. Frozen lower
runs/muscle_kinematic/speed50/best.zip; frozen S — MH01 seed0_hold/best.pt,
прошедшая gate обоих seed. Пять прежних canonical кодов0/±5/±12мм/с,
один код на episode. K5T01 splits и RSI400мс с вероятностью0,5 неизменны.

Чистый100мс прогрев без PPO; до400мс reward0, на(400,900]мс S/25,
failure−10. S видит прежние16q/v за300мс, центрирует q; часы/память кS
не добавляются. True terminal900мс, bootstrap только technical cut.
Gamma1/lambda0,95, normalized V с начала. Rollout1024/minibatch128/epochs10;
RMSprop alpha0,99/eps1e−5/momentum0/decay0, clip0,2/entropy0,001/value0,5/
gradnorm0,5; exact Beta KL0,03 с rollback и прежним whole-rollout LR-backoff.

M/приёмка/выбор best — MHP01: v error/.005, hold также drift/.003,
failure+100; RMSE≤3мм/с (fast≤4), moving gain0,5..1,5; hold span/drift≤3мм.
Best failures/−passes/M, initial участвует. Mean25/25 дважды — success;
test10 только после выбора, sampledtest801..816 с действующим k.
Дополнительная диагностика ниже не меняет success и не управляет обучением.

Расписание MD01/MHP01: discovery LR3e−4/k1 минимум32768 до stale4;
consolidation3e−5/k81 ещё32768; acquisition1,5e−5/k729 min32768+stale4;
refinement7,5e−6/k729 min32768+stale4; probe8192/k81;
narrow min32768/k729+stale4, два failed probe/narrow цикла — plateau.
Significant progress — cumulative aggregateM−2% либо familyM−max(0,002;2%),
либо first-ever pass; failures не дают прогресса. Evaluation8192,
cap1048576 решений всей линии, resume сохраняет все counters/RNG/optimizer.
Success разрешает остановку до закрепления. Не продлеваем обучение после
success ради успеха дополнительных stress tests.

## Дополнительная общая панель после выбора

Одинаково best/last TM01 и MHP01, deterministic, test contexts±7,5мм
(фактические settled q0 записываются), seed0. Не участвует в выборе/стадиях.

1. Длительное удержание3с вместо0,9с, только hold. Показываем q(t), drift/
span на(0,4;3]с и vRMSE; диагностический pass при прежних3мм/3мм·с⁻¹.
Длительные moving episodes не вводим: можно упереться в диапазон lower.
2. Все5кодов×2контекста×2знака внешнего вертикального усилия: ±0,2Н
на(400,440]мс, episode900мс. Сила задаётся MuJoCo xfrc_applied для тела
вертикального сустава; не заменяет мышечный силовой путь, не меняет q/v
напрямую, задержки/activation/compliance сохраняются. Ощущения обновляются
обычным причинным путём, значения будущего импульса актор не получает.
3. Метрики: vRMSE и M на(400,900] и recovery(440,900]; max|v−v_skill|,
hold drift, средняяS, failures и время восстановления — первый момент после
440мс, с которого до конца сохраняется обычный velocity tolerance3/4мм·с⁻¹;
если не восстановился, null. Успех основной панели не отменяется этой.
4. Координаты q(t) и отклонения скоростей сохраняются; основная визуализация
по запросу владельца — координаты во времени, четыре moving кода с
каноническими эталонами, отдельные hold/perturbation графики.

## Проверки и ресурсы

Preflight: аналитический EMA constant/step response, SI/dt/tau; observation
idempotent; разные прошлые histories при одинаковом текущем x дают разные
следы; warmup/RSI prefix без future labels, physical snapshot RSI unchanged;
state persists technical cuts; initial common policy/V точно MHP01 с
нулевыми новыми проекциями; first1024 rollouts совпадают по plant/actions/
rewards/common observations, память каузально пересчитывается независимо.
Реальный gradient update обучает новые проекции; strict next rollout/update/
optimizer/RNG/environment resume. Actor игнорирует critic-only remaining.
Иное schema/memory layout отклоняется. Oracle25/25, finite-window reward/
terminal/cut QA и full compact pytest. Preflight weights не main.

Исторические pinned файлы не меняются. Новый module/runner/evaluator с
собственными source/protocol SHA, snapshot layout и strict loader. Артефакты
ignored runs/temporal_memory/{preflight,TM01}. Один тяжёлый процессCPU12,
nice19/idle I/O, Torch/BLAS threads1, локальныйPython3.12. Никаких облаков.

|Run|Версия|Начало|Статус до запуска|
|---|---|---|---|
|preflight|1.0|temporary fresh seed0|не запущен|
|TM01|1.0|fresh seed0; common init matched MHP01|не запущен|
|stress|1.0|frozen best/last MHP01 иTM01|после main|

v1.0 — добавление причинных EMA; все overrides перечислены до запуска.
Любые изменения budgets/LR/noise/data/reward/критериев требуют новой версии
до применения. Предыдущие конфиги, неудачные попытки иsource snapshots сохраняем.
