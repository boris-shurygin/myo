# KS-FIVE-REFERENCE-START-01 v1.1

19 декабря 2026. Версия 1.0 зарегистрирована до подготовки snapshots;
уточнение 1.1 — до native fitting/PPO. Основа
[PPO-MUSCLE-1.0](training-protocol.md); контроль —
[KS-FIVE-RELATIVE-01 v1.0](five-relative-goal-protocol.md).
[Журнал](five-reference-start-results.md).

## Вопрос и условие запуска

Поможет ли reference-state initialization освоить пять фиксированных кодов,
включая недоисследованный быстрый подъём, при сохранении приёмки из покоя?
Запускаем только после завершения K5R01 без подтверждённого success 25/25;
его работу не останавливаем досрочно. Это новый fresh seed 0, а не доводка
четырёх выученных навыков с малым LR. Нейронные веса, optimizers и RNG до
первого reset совпадают с fresh K5R01.

## Исследуемый пакет: sampler физических фрагментов

Контроль начинает все эпизоды из rest snapshot. Новый sampler с вероятностью
0,5 начинает из того же rest, с 0,5 — из физического состояния соответствующего
эталона на 400 мс. Навыки и исходные contexts −5/0/+5 мм по-прежнему образуют
равномерный shuffled deck из 15 сочетаний. Один M/z на identity при фиксированных
весах E: фазы, времени и индекса фрагмента нет ни в E, ни в actor/critic.
Скорости 0/±5/±12 мм/с прежние.

Motion snapshot создаётся replay 20 **реальных** 20-мс шагов frozen lower
с теми же q*/v* profile, что в K5T01/data.pt. Копируются все q/v/elastic states,
активации, моторная FIFO и истории. Проверяем точное совпадение q/v history с
существующей physical demonstration frame 20, а не устанавливаем скорость
вручную. Ни одного учительского действия после начала PPO. Reference state
уже прогрет учительским физическим прошлым. Offline preparation: 300 middle
commands, учитывается отдельно.

В исходном физическом эталоне только 900 мс. Для rest сохраняем 5 unscored
warmup + 40 scored; для reference frame 400 мс — 0 warmup + 25 scored,
чтобы не выйти за имеющийся физический фрагмент. Это **совместный пакет
выбора начального фрагмента и его оставшейся длины**, не чистый causal A/B
одной скорости или только одного episode horizon. Дополнительные команды
policy перед PPO для reference starts не выдаются: FIFO/истории уже подготовлены.
Rest сохраняет прежний 100-мс policy warmup. Длина команды 20 мс не меняется.
При равной вероятности эпизодов доля reference переходов будет меньше половины
из-за разной длины; фактические counters сохраняются.

Причина: в wide-noise discovery K5R01 ни один из 819 полных эпизодов не прошёл
приёмку. Это не доказывает отсутствия полезных локальных фрагментов. Самый
трудный код может получать очень мало подходящих motion windows из rest.
Подготовленная мышечная активация/velocity дают проверку «сохранять движение»,
при этом половина rest trials и прежняя rest-приёмка требуют также его
самостоятельного начала. Успех только на подготовленных states не считается успехом.

## Без изменений

Физика 1 кг / 2×80 Н / physics 1 мс / lower 5 мс / middle 20 мс,
transport 40 мс, activation 15/50 мс, series elasticity. Frozen lower SHA:
`e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
Данные E/D и original corpus SHA прежние:
`575373dd552acc4ec49a6a29b42d370d65224a4577c922de70e24acd60c00470`.
Новые motion starts — только sampler, не новые D positives или M.

Actor/critic 2×128 SiLU, E42→2×128→unit8, D32+z8→2×128→linear1.
State18 прежний: включая три past absolute q*/v*, без phase/time/start_kind.
Относительное action mapping K5R01 неизменно: q*=clip(q+(2a−1)·10 мм),
v*=0,0035+(2a_v−1)·0,0185 SI. D: 300 мс absolute q/v, scales [0,05; 0,1],
LS ±1, R1=0,005, Adam 3e−4, conditional negative pool/replay8192/stable QA.
Motor reward **только D**, нет BC/прямой velocity error/supervised actor loss.

PPO/RMSprop alpha 0,99 / eps 1e−5 / momentum 0 / decay 0;
rollout1024/minibatch128/epochs10; gamma0,99/GAE λ0,95/clip0,2/entropy0,001/
vf0,5/gradnorm0,5/exact Beta KL0,03. Advantage/value normalization,
raw V GAE/bootstrap, timeout bootstrap.

Schedule: 32 768 discovery LR3e−4/k1; 32 768 consolidation LR3e−5/k81;
acquisition≥32 768 LR1,5e−5/k729; refinement≥32 768 LR7,5e−6/k729;
probe8 192 LR7,5e−6/k81; postprobe≥32 768 при прогрессе.
Eval8 192, cumulative significant2%, patience4 после minimum32 768,
success25/25 twice, cap1 048 576. Whole-rollout reject→LR/2, floor1e−7,
без повышения на phase change. D min32 768/fit131 072/total1 048 576,
6 checks without 0,5% dev LS progress, три последних и 6/8 QA passes,
как в контроле. Все counters/optimizers/RNG/remaining deck/start_kind/scored_steps
в checkpoint. Инициализация из подготовки не сбрасывает счётчики при resume.

## Независимая приёмка

Главная панель — те же **rest** train15/dev10 и M: mean squared velocity
error / 0,005², hold drift / 0,003², 100 за failure. После 200 мс scored:
velocity RMSE≤3 мм/с hold/ordinary, ≤4 мм/с fast; hold span/drift≤3 мм;
moving gain0,5…1,5; правильный знак; failures0. Никаких послаблений или
замены приёмки на RSI/dense D return. Final best/last: rest test10 и
sampled seeds801…816×test10, как контроль. RSI trials отдельно диагностируются,
не заменяют generalization из rest.

## План

| Run | Действие | Родитель |
|---|---|---|
| K5S01/data | 15 physical frame20 snapshots и native history parity | Frozen lower, original corpus |
| K5S01/preflight | Fresh params/RNG equality, reference/rest resets, next1024 resume | Fresh |
| K5S01/main | Совместное обучение пяти skills с mixture starts | Fresh, не preflight weights |

Ресурсы: один heavy CPU12/nice19/ionice idle/threads1, короткие CPU13 probes.
Старые pinned runtimes/protocols/corpus не менять. Новый schema строгий;
source/protocol/old data/motion starts/lower SHA до обучения. Перед main —
full pytest и native preflight; финально — rest physical metrics/D rewards/
replay/plots. Generated snapshots/checkpoints ignored; команды и результаты
в [validation.md](validation.md).

## Изменение до обучения: v1.1

RSI: 5 unscored policy commands + 20 scored → 0 unscored + 25 scored.
Общая физическая reference часть остаётся 400…900 мс, без продления эталона.
Дополнительная необученная policy до PPO разрушала бы предназначенный
reference start. Rest warmup5 и rest-приёмка без изменений.
Версия 1.0 не запускала PPO/D fitting: только toy regressions и подготовка
15 physical states. Эти states не меняются: используем исходный motion_starts.pt
с hash/протоколом generation1.0, который сохраняется в
[архиве](five-reference-start-protocol-v1.0.md). Runtime/contract обучения — 1.1.
