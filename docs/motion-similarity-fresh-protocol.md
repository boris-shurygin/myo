# MOTION-SIMILARITY-FRESH-01 v1.0

25 декабря 2026. Протокол зарегистрирован до первого PPO rollout.
База: **PPO-MUSCLE-1.0**. [Журнал и результаты](motion-similarity-fresh-results.md).

## Паспорт и вопрос

Обучится ли средний контроллер пяти навыкам **с нуля** на фиксированной
награде нового оценщика подобия? Один вариант `family`, seed PPO0;
оценщик заранее выбран: `runs/motion_similarity/MS01/seed0_family/best.pt`.
Выбор не зависит от результатов нового PPO. Identity S и контроль LS заново
не обучаем по указанию владельца. Исторический контроль MP02 уже существует,
но это warm-start: сравнение с ним **не является matched reward-only A/B**.
Это совместный вариант: fresh actor/E плюс широкое начало базового расписания.
Из результата нельзя отдельно вывести вклад сброса весов и широкого шума.

## Постановка и интерфейсы

Физика, данные, наблюдения, reward и приёмка как в
[MP02 v1.1](motion-similarity-ppo-protocol.md), без новой генерации:
1 кг, 2×80 Н, physics1 мс, lower5 мс, middle20 мс, transport40 мс,
activation15/50 мс, независимое упругое сухожилие, fatigue off.
Frozen lower `runs/muscle_kinematic/speed50/best.zip`, actor2×32SiLU.
Два независимых excitation, прежняя очередь и динамика; прямых сил/rescue нет.

Пять постоянных canonical references hold/up/down/fast_up/fast_down,
скорости0/±5/±12 мм/с. Банк `runs/five_skills/K5T01/data.pt`, RSI states
`runs/five_skills/K5S01/motion_starts.pt`. Train положения−5/0/+5 мм,
dev−2,5/+2,5 мм, test−7,5/+7,5 мм. Shuffle15, 50% эпизодов rest:
5 unscored warmup +40 scored decisions; 50% reference-state initialization:
готовое полное физическое состояние из демонстрации, 25 scored decisions.
Начальные скорости, мышечные состояния/FIFO берутся из прежних банков.
Приёмка остаётся из покоя; прогрев не входит в PPO/GAE и отдельно учитывается.

E: canonical42 q/v→128SiLU→128SiLU→unit8, один код на навык без фазы/часов.
Actor и critic: state18+z8→2×128SiLU; critic использует detached z.
State18 — текущие q/v, длины/скорости волокон, растяжение сухожилий, силы,
активации и три ранее выданные absolute q*/v*. Future physical outcomes нет.
Actor Beta2 выдаёт relative q*=clip(q+(2a_q−1)×10мм,−18,1,+45,1мм),
v*=3,5+(2a_v−1)×18,5мм/с. Это задания lower, не прямые возбуждения мышц.
Вся средняя policy (actor/E/critic/value stats/RMSprop) свежая, seed0;
**никакие веса прежней средней policy не загружаются**. Сохраняется прежний
E uniform regularizer .05; critic loss не обновляет E, actor loss обновляет.

Награда `r=S(h, canonical_history(skill))−10×physical_failure`.
S Siamese fixed family seed0; окно16×q/v newest-first за300 мс,
вычитание newest q каждого окна, масштабы5мм/10мм·с⁻¹, raw S∈[0,1].
Нет степени, температуры, смеси с прямой ошибкой, D reward или D fitting.
Технически унаследованный неиспользуемый D фиксирован со случайными весами;
его updates=0, его ответ не вычисляет награду. S не является входом actor/critic.
Timeout bootstrap и failure terminal как прежде, GAE использует raw V.

## PPO, стадии и остановка

RMSprop alpha.99/eps1e−5/momentum0/decay0; rollout1024/batch128/epochs10;
gamma.99/lambda.95, clip.2, entropy.001, vf.5, gradnorm.5;
normalized advantage и output-preserving value normalization с первого rollout.
Exact Beta KL .03 с rollback weights/optimizer. Только whole-rollout rejection
уменьшает LR вдвое до floor1e−7. На стадии LR=min(actual, ceiling), не повышается.

| Стадия | LR ceiling | Beta k | Переход |
|---|---:|---:|---|
| discovery | 3e−4 | 1 | 32768 новых решений |
| consolidation | 3e−5 | 81 | ещё32768 |
| acquisition | 1,5e−5 | 729 | минимум32768, затем4 проверки без прогресса |
| refinement | 7,5e−6 | 729 | минимум32768, затем4 проверки без прогресса |
| probe | 7,5e−6 | 81 | 8192; затем всегда narrow |
| narrow после probe | 7,5e−6 | 729 | минимум32768, затем4 проверки без прогресса |

Шум — независимый новый Beta sample каждого действия; alpha/beta обучаются.
Два полных probe→narrow цикла без прогресса дают `motor_plateau`;
прогресс в narrow обнуляет failed_cycles. Probe сам по себе не сбрасывает plateau.
Успех может остановить раньше; общий cap1048576 middle decisions, включая все
стадии, отдельно от физического времени/прогрева. Остановка по cap — `motor_budget`.

Каждые8192 решений train15+dev10, initial и final. Физическая M:
mean(((v−v_skill)/.005)^2) + hold(drift/.003)^2 +100failure,
устоявшаяся часть steps>15, macro mean25. Success: vRMSE≤3мм/с (fast≤4),
gain.5…1.5/sign, hold span/drift≤3мм, failure0. Успех25/25 подтверждается
двумя последовательными проверками. Этот короткий hold pass не доказывает
отсутствие медленного дрейфа. Best: failures, затем −passes, затем M, earliest tie.
Initial участвует; случайные initial passes не объявляются защищёнными навыками.

Прогресс накопительный: aggregate M−2% либо family M−max(2%anchor,.002),
либо впервые пройденный основной случай, при отсутствии physical failures.
Рекорды сохраняются между стадиями. Дообученной parent policy нет, поэтому
защиты её20 passed нет. В narrow каждой probe учитывается прогресс всего периода
закрепления. Успехи и M отдельных навыков журналируются, не только общий M.

## Отличия от PPO-MUSCLE-1.0

| Поле | База | Здесь | Причина |
|---|---|---|---|
| Исполнитель | команды мышцам | q*/v* для frozen lower5мс, middle20мс | согласованная трёхуровневая схема |
| Награда / D | study-specific | frozen family S, updates D/S0 | проверить новый оценщик |
| Progress | aggregate−2% | также family и novel passes | не скрывать прогресс отдельного навыка |
| Probe | одна, без обязательного narrow | два failed полных probe+narrow цикла | ранее согласованное закрепление после проб |
| Best | failures/M | failures/−passes/M | как в истории пяти навыков, без parent protection |

Начальный LR/k, остальные PPO параметры, cap, частота контроля и минимум
стадии наследуются из базы. Архитектуру, физику, sampler, reward и приёмку
не меняем во время run. Новая версия обязательна до любых изменений.

## Проверки, воспроизводимость и ресурсы

До main: два независимых fresh constructors дают одинаковые веса seed0;
нет загрузки parent actor; critic trainable и в RMSprop, optimizer empty,
value count0. Strict reward/lower identities и source/data SHA.
Oracle lower train/dev проходит все случаи. На временной копии два настоящих
PPO rollout и повтор второго после strict save/reload: точное совпадение
rollout/весов/optimizer/FIFO/упругого состояния/RNG. Проверка несовместимого
contract и всех стадий monitor. Эта временная policy не используется в main.
Проверяем имеющийся компактный pytest suite, новые тестовые модули не добавляем.

В checkpoint хранятся timing/order/action maps, source/data hashes, lower/S
identities, optimizer/value/monitor/counters/RNG/environment. Resume не reset.
Финальные best/last: strict load, повтор train/dev/test mean, sampled test
seeds801…816 с фактическим k; lower oracle test. Test открываем после выбора best.
Графики q/v с эталоном и кривые обучения, ошибки каждого навыка, critic/GAE
диагностика, шум/LR/backoff и причины stop. EV не подменяет исполнение.
Один PPO seed и один S seed: устойчивость и full-body перенос не установлены.

Один тяжёлый процесс CPU12, nice19, ionice idle, threads1, без облака.
Generated ignored `runs/motion_similarity_fresh/{preflight,MF01}`, веса не коммитятся.
Entry `.venv/bin/python3 -m scripts.train_motion_similarity_fresh --mode preflight|main|finalize`.
Resolved protocol.json и копии источников сохраняются до первого rollout.
Старые MP02/C01/C02 источники и архивы не меняются.

## План и журнал версий

| Run | Версия | Начало | Статус при регистрации |
|---|---|---|---|
| preflight | v1.0 | временная свежая seed0 policy | Не запущен |
| MF01 | v1.0 | свежая seed0 policy, frozen family S/lower | Не запущен |

Первая версия — новое исследование по явному запросу владельца. Сравнение
с историей descriptive; свежий LS контроль по запросу не запускается.
