# MOTION-SIMILARITY-HOLD-PPO-01 v1.0

28 декабря2026, до первого rollout. База PPO-MUSCLE-1.0;
непосредственный контроль [MD01 v1.0](motion-similarity-discovery-protocol.md).
Вопрос: улучшит ли S с упорядоченными tempo+hold примерами освоение пяти
навыков? Единственный фактор PPO — frozen reward network. Внутренние вклады
разметки темпа и удержания отдельно проверяются S-only MT01/MH01; этот PPO
не разделяет их эффект. MD01 остаётся готовым историческим контролем seed0.

## Постановка и полное наследование

Физика/нижний/эталоны/splits/входы/выходы/сети/награда/приёмка/monitor/LR/
noise/budgets — MD01 v1.0 без изменений. В частности1кг/2×80Н,
physics1мс/lower5мс/middle20мс, transport40мс, activation15/50мс,
series elasticity, fatigue off. Frozen lower speed50/best.zip.
E/actor/critic2×128SiLU, unit code8, observation61 с critic-only remaining1;
нет actor clocks/фазы или новых временных входов. RMSprop alpha0,99/eps1e−5.
Rollout1024/minibatch128/epochs10, gamma1/lambda0,95, normalized V с начала,
clip0,2/entropy0,001/value0,5/max_grad0,5/exact Beta KL0,03 rollback.

Награда S/25 на(400,900]мс,0 до этого,−10 failure; terminal в900мс,
bootstrap только для технического cut. Чистый прогрев100мс исключён PPO.
S окно300мс/newest-first16 q/v, q centered, масштабы5мм/10мм·с⁻¹.
S=1−distance²(unit embedding)/4. Skill code постоянен, пять скоростей0/±5/±12.

MD01 использовал MS01 seed0 family. Новый запуск MHP01 использует
`runs/motion_similarity_hold/MH01/seed0_hold/best.pt` только после gate
MH01 для обеих seed, сохранённого в gate.json с SHA сетей/источников.
Никакие веса среднего от MD01 не наследуются. Fresh actor/E/critic/RMSprop/
V statistics/counters/seed0; initial policy hash обязан совпасть с MD01.
Первый sampled rollout должен совпасть по observations/actions/физике,
но reward/values после updates/advantages могут различаться.

## Расписание и оценка

MD01 целиком: discovery3e−4/k1 минимум32768 до stale4; consolidation3e−5/
k81 ещё32768; acquisition1,5e−5/k729 минимум32768+stale4; refinement7,5e−6/
k729 минимум32768+stale4; probe8192/k81; narrow минимум32768/k729+stale4.
Два полных failed probe/narrow цикла — plateau. Общий cap1048576 решений,
evaluation8192. Significant progress: cumulative aggregateM−2% либо
familyM−max(0,002;2%), либо first-ever pass; failures не дают прогресса.
Ничего не сбрасываем на resume; на стадиях продолжаем current weights.

M/приёмка неизменны: v error/.005, hold дополнительно drift/.003,
physical failure+100. Скорость RMSE≤3мм/с, fast≤4мм/с; moving gain0,5..1,5;
hold drift/span≤3мм. Best failures/−passes/M, initial участвует.
Два25/25 подряд — success. Test используется только после выбора;
mean train15/dev10/test10, sampledtest seeds801..816 с сообщением k.
Сравниваем best/last, общее число решений, общие budget срезы и семейства.
Один PPO seed не устанавливает устойчивости результата.

## Проверки и записи

Preflight как MD01/MW01: oracle25/25, actor ignores remaining time,
variable windows и сумма reward, terminal/cut, strict next rollout/update/
optimizer/RNG/environment resume. Fresh optimizer empty/value count0,
critic trainable, reward frozen; исходный MD01 policy hash совпадает,
старый schema отклоняется. Новая S/gate/source SHA входят в contract.
Полный компактный pytest suite после новых reward/checkpoint bindings.

Runner: python3 -m scripts.train_motion_similarity_hold_ppo --mode preflight/main.
ЛокальноCPU12 nice19 ionice idle,1 thread. Один тяжёлый процесс.
Generated runs/motion_similarity_hold_ppo/{preflight,MHP01}; artifacts ignored.
Отчёт motion-similarity-hold-results.md и docs/validation.md.

|Run|Версия|Начало|Условие старта|
|---|---|---|---|
|preflight|1.0|temporary fresh seed0|MH01 gate passed|
|MHP01|1.0|fresh seed0|preflight+pytest passed|

Изменений протокола после запуска нет; новые решения регистрируются новой
версией. Время верхнего200мс/среднего20мс — отдельный дизайн в
[temporal-context-for-skills.md](temporal-context-for-skills.md), не фактор MHP01.
