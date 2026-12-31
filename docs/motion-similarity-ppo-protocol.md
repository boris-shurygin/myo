# MOTION-SIMILARITY-PPO-01 v1.1

24 декабря 2026. Зарегистрирован до нового PPO.
База: **PPO-MUSCLE-1.0**, структура research-protocol-template.md.
[Журнал и результаты](motion-similarity-ppo-results.md).

## Вопрос и сравнение

Помогает ли фиксированный оценщик S дообучить пять переносимых навыков
среднего контроллера лучше прежней фиксированной награды LS D?
Три matched ветви: `ls`, `identity`, `family`. Меняется только функция
моторной награды. Две последние используют заранее выбранные seed0 best
из MOTION-SIMILARITY-RANKING-01; выбор не зависит от нового PPO.
Это не проверка обучения с нуля и не сравнение с продолжающим обучаться D.
Случайный S не сравнивается: нельзя приписать всю пользу именно его fitting.

## Стенд и интерфейсы

Прежние физика/данные K5S01: 1 кг, 2×80 Н, physics1 мс,
нижний5 мс, средний20 мс, transport40 мс, activation15/50 мс,
независимое упругое сухожилие, fatigue off. Frozen lower:
`runs/muscle_kinematic/speed50/best.zip`, actor2×32SiLU, прошедший
native/transfer gate. Новых прямых сил, изменённых задержек и rescue нет.

Пять постоянных canonical эталонов: hold/up/down/fast_up/fast_down,
0/±5/±12 мм/с. Банк `runs/five_skills/K5T01/data.pt`, состояния
`runs/five_skills/K5S01/motion_starts.pt`, без новой генерации эталонов.
Train q=−5/0/+5 мм; dev=−2,5/+2,5; test=−7,5/+7,5.
Train: прежняя смесь 50% rest (5 unscored warmup+40 scored),
50% reference-state initialization (0+25); shuffled deck15.
Приёмка остаётся из покоя; test открывается только после выбора best.

Вход E: неизменный canonical42 q/v; E42→128SiLU→128SiLU→unit8.
Actor/critic: state18+z8→2×128SiLU, critic получает detached z.
State18: прежние ощущения физики и три выданные absolute q*/v*.
Выход среднего: Beta2, relative q*=clip(q+(2a−1)×10мм,−18,1,+45,1мм),
v*=3,5+(2a−1)×18,5мм/с. Lower получает absolute q*/v* каждые5 мс.
Ни внешней фазы, ни часов, ни будущих физических исходов во входе нет.
S не является представлением actor или PPO critic.

## Начало и награда

Общий parent: `runs/five_skills/K5C01/main/last.zip`, 524288 решений
старой линии, 20/25 основных случаев, fast_up0/5. Parent не меняется.
В новый study переносятся actor и E. Critic trunk/head/value statistics
свежие из одной seed0 инициализации; RMSprop states свежие в трёх ветвях.
Это **новая линия warm-start adaptation**, не resume прежнего stop:
новые counters начинаются с0, старый опыт отдельно записан в origin.
Причина сброса critic: его прежние return targets относятся к другой
награде; этот общий сброс не является исследуемым фактором.

- `ls`: parent D и отдельная копия parent E фиксируются. Награда
  `max(0,1−.25×(D(h,E_parent(raw))−1)^2)`.
- `identity`: фиксированный `MS01/seed0_identity/best.pt`.
- `family`: фиксированный `MS01/seed0_family/best.pt`.
- У S: `r=S(h,canonical_history(skill))`, без степени/температуры/смеси
  с прямой q/v ошибкой. Оба окна16×q/v newest-first за300 мс;
  canonical содержит скорость навыка, не текущую фазу.
  S вычитает newest q каждого окна и масштабирует на5мм/10мм·с⁻¹.
  Выбор canonical по входному raw42 не добавляет неизвестный policy ID.
- Во всех ветвях reward минус10 при physical failure; timeout bootstrap
  и terminal/truncation прежние. D/S/его reference encoder не обновляются.
  Reward [0,1] до failure и добавления SB3 timeout bootstrap.

Actor/E/critic обучаются PPO. Сохраняется прежний E uniform regularizer
`.05×(logsumexp(−2×pdist(z)^2)−log10)` с тем же routing.
D в `ls` получает фиксированное E_parent, поэтому PPO изменение E не
меняет семантику самой награды. Все три reward stationary.

## PPO и расписание

RMSprop alpha.99/eps1e−5/momentum0/decay0; rollout1024/batch128/epochs10;
gamma.99/lambda.95, clip.2, entropy.001, vf.5, gradnorm.5;
advantage и output-preserving value normalization с первого rollout;
exact Beta KL .03, rollback weights+optimizer, LR/2 только если rollout
не принял ни одного update, floor1e−7. Seed PPO0 во всех трёх ветвях.

| Стадия | LR ceiling | Beta k | Правило |
|---|---:|---:|---|
| adaptation | 3e−5 | 81 | 32768 новых решений |
| narrow | 1,5e−5 | 729 | минимум32768, затем4 проверки без прогресса |
| probe | 7,5e−6 | 81 | 8192; всегда перейти к narrow |
| narrow после probe | 7,5e−6 | 729 | минимум32768, затем4 без прогресса |

LR не повышается скрыто. Два полных probe+narrow цикла без прогресса
останавливают ветвь; удачный цикл сбрасывает число безуспешных циклов.
Это заранее выбранное наследование FIVE-SKILLS-CONTINUATION-01 с новой
adaptation стадией, не изменение noise по результату текущего опыта.

От default отличаются: warm actor/E; fresh critic/optimizer; frozen reward;
начало3e−5/k81 вместо fresh discovery3e−4/k1, затем полные циклы
probe→narrow вместо одной пробы. Причина: адаптация уже умеющей20/25
policy, а не случайная моторная discovery. LR в4 раза выше старой доводки;
не наследуем7,5e−6 как старт нового исследования. Общий cap прежний:
1048576 **новых** middle решений на ветвь. Новых D/S updates0.

## Метрики, остановка, выбор

Основная панель train15+dev10 каждые8192 и initial/final.
Прежняя M: mean(((v−v_skill)/.005)^2)+hold(drift/.003)^2+100failure,
устоявшаяся часть steps>15, macro mean25. Success: vRMSE≤3мм/с
(fast≤4), gain.5…1.5/sign; hold span/drift≤3мм, failure0.
Успех25/25 на двух последовательных контролях. Короткий hold pass
не доказывает нулевой дрейф или длительную стабилизацию.

Значимый прогресс: aggregate−2%, либо family−max(2%anchor,.002M),
либо впервые пройденный основной случай; только без physical failure
и потери любого из20 parent passed. Cumulative anchors сохраняются.
На probe записываются метрики, но narrow progress не засчитывается.
Best rank=[failures,lost_parent_passes,−successes,M], earliest tie;
initial участвует. Stale/anchors/cycles/counters не сбрасываются на resume.

Ветви выполняются последовательно по одному rollout, каждая со своим
сохранённым Python/NumPy/Torch/env RNG. Initial policy/optimizer и первые
obs/actions/physical outcomes совпадают. Дальше политики закономерно
расходятся. Одинаковое правило остановки применяется независимо;
показываем общий бюджетный срез, а также best/last каждой ветви.

Final: строгая загрузка best/last, повтор mean train/dev/test;
noisy test seeds801…816, фактический k указан; oracle lower test.
Отдельно fast_up каждого контекста, hold drift, потери остальных навыков,
сырые returns, GAE/critic diagnostics, rejected PPO/LR. Рост S не считается
сам по себе motor success. Одно PPO начало и один S seed ограничивают вывод.

## Проверки и ресурсы

До main: strict parent/S contracts и source/data SHA; matched warm actor/E,
fresh critic/optimizer; oracle lower; сравнение reward на физических окнах;
два настоящих PPO rollout на временных копиях, exact next update после
save/reload (policy/optimizer/RNG/buffer/очереди/упругие состояния), frozen
lower/reward и отсутствие future inputs. Проверяется protocol monitor без
создания отдельного большого набора unit tests. Затем compact full pytest.

Новый strict checkpoint schema хранит study version, timing/observation/action
contract, frozen lower/reward identities, parent origin, sources и все RNG/
optimizer/value/monitor/environment states. Иные контракты отвергаются.
Generated weights/rollouts ignored `runs/motion_similarity_ppo/{preflight,MP01}`.
Один heavy процесс CPU12, nice19, ionice idle, threads1, без облака.
Snapshots прежних исследований не меняются.

Entry: `python3 -m scripts.train_motion_similarity_ppo --mode preflight|main|finalize`.
Фактические команды/результаты — validation.md; протокол и resolved
config сохраняются до первого нового rollout.

## План и журнал версий

| Run | Вариант | Начало | Статус при регистрации |
|---|---|---|---|
| preflight | ls/identity/family | временные warm copies | Не запущен |
| MP01 | ls/identity/family | общий parent actor/E, fresh critic | Не запущен |

v1.0 — новое исследование; указанные общие отличия от default не являются
отдельными causal факторами. Изменения reward/данных/приёмки/бюджета/расписания
после запуска требуют следующей версии **до** затронутого rollout.


### v1.1 — исправление журнала, до MP02

MP01 прервался после первого LS контроля8192: `dict(**panel, **event)`
получил два ключа steps. Исправлен только вывод строки через объединение
словарей. Ошибка не относится к физике, reward, critic или PPO update.
Старый MP01, его source/protocol snapshots и частичные логи сохраняются.
Last strict checkpoints на7168 в трёх arms; LS8192 оценён, но следующий
checkpoint не записан. Не используем частично записанный best_monitor
MP01 для выбора или вывода о сравнении.

MP02 — **fresh restart той же warm-start постановки**, снова из исходного
parent actor/E и fresh critic/RMSprop, не resume MP01 и не его continuation.
Расписание, seeds, reward, приёмка и cap прежние. Version/source hashes
новые; старые contracts не переписываются. Preflight_v5 повторяет строгий
следующий PPO update с исправленным logger; main MP02 проходит тот же
первый контроль8192 и далее. Числа MP01 учитываются отдельно как потраченный
опыт прерванного запуска, не добавляются к новым counters MP02.
