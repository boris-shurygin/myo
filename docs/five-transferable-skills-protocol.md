# KS-FIVE-TRANSFER-01 v1.1: пять навыков из разных положений

19 декабря 2026. Статус: зарегистрирован до генерации новых эталонов/PPO.
Базовый протокол: [PPO-MUSCLE-1.0](training-protocol.md).
[Журнал и результаты](five-transferable-skills-results.md).

## Вопрос и границы

Освоит ли CALM-like средний контроллер пять постоянных identity: hold, up,
down, fast_up, fast_down, над прежним frozen 5-мс мышечным регулятором?
Один навык из разных физических положений получает **один и тот же** M/z.
Синусоиды и скользящих кодов в новом банке нет. Это новая совместная постановка,
не причинный A/B с прежней синусоидой. Верхний контроллер пока не обучаем.

Hold означает поддержание текущего места/нулевой скорости без заданной внешней
координаты; возвращение к запомненной исходной точке после возмущения здесь
не требуем. Обычные движения имеют скорость ±5 мм/с, быстрые — ±12 мм/с.
Остановка у конечной точки и выбор расстояния принадлежат будущему верхнему.
Каждый эпизод движения заканчивается сбросом, а не длинным удержанием.

## Физика и данные

Без изменений: variant4, масса1кг,2×80Н,physics1мс, transport40мс,
activation15/50мс, независимая series elasticity. Frozen lower:
`runs/muscle_kinematic/speed50/best.zip`,policy SHA
`e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
Lower5мс, middle20мс, absolute q*/v* mapping center[.0135,.0035],
scale[.0316,.0185] SI — прежние. Target q всегда внутри[-.0181,.0451]м.

Начальные q:train −5/0/+5мм;dev −2,5/+2,5мм;test −7,5/+7,5мм.
Начальная скорость около0; перенос по разным начальным скоростям/возмущениям
не объявлять проверенным. Каждый старт создаётся штатным reset_position(q),
затем1с реального исполнения lower с q*=q,v*=0; сохраняются полный physical
snapshot/FIFO/activation/elastic state и обе истории, без правки q/v после
settling. Исторический dataset используется только для native lower interface,
не как банк навыков. Сам q после settling записывается фактический.

Физические эталоны создаёт frozen lower: целевая скорость плавно возрастает
за200мс по smoothstep до соответствующего v, q* — её интеграл от стартовой
точки. Длина0,9с. D real windows берём в[.4,.9]с (steady часть),16 q/v
через20мс. Это physical demonstrations, не нарисованные идеальные labels.
В D train только train-положения,dev отдельно, test закрыт до выбора best.
Перед PPO oracle должен пройти все25 train/dev случаев по критериям ниже.

Для E есть ровно5 канонических M42:21 q/v пары при q0=0 с постоянной
скоростью соответствующего навыка на[0,.4]с;hold M=0. Пары нормируются[.05,.1].
M не содержит фактическое начальное положение, времени эпизода или фазового
сдвига. Это фиксированный дескриптор поведения; реальные D-примеры одного M
взяты из нескольких физических контекстов. Все source/data SHA архивируются.

## Интерфейсы и архитектура

E42→2×128SiLU→unit z8; actor иcritic отдельно state18+z8→2×128SiLU→Beta2/raw V.
State18 прежний:q/v, fiber lengths/velocities, tendon lengths/forces,
activations,3 ранее выданные пары q*/v*. Clock, phase, q0, velocity label,
текущий желаемый q/v ибудущий исход отсутствуют во входе обеих motor policies.
Actor обучает E, critic/D используют detached E. E codes равны для одного
навыка при любых q/steps; E меняется только при PPO updates.
Alignment одного M с собой0; uniformity по5 различным canonical codes с
коэффициентом0,05, без скользящих окон. Actor/critic/E/D свежие seed0,
новые RMSprop/Adam/value statistics. Никаких старых sine weights.

D:history32+z8→2×128SiLU→linear1. History —300мс абсолютных q/v,нормировка
[.05м,.1м_с], newest-first,как раньше. D видит разные q при одном M и реальные
скорости; эталонная позиция не привязана к внешним часам.

## Эпизоды, награда и оценка

100мс sampled текущей policy прогрев вне PPO/GAE/D recording; failure не
пересэмплируем. Затем40 scored решений=.8с. Начала balanced shuffled deck
5 skills×3 train contexts; все15 входят в1024-step rollout. Для короткого
движения это сохраняет lower workspace. Evaluation тем же способом,
mean policy; до принятия native lower oracle использует заданный профиль.

Motor reward только `max(0,1−.25*(D−1)^2)−10*physical_failure`.
Прямой ошибки скорости/положения в PPO reward нет. Оба окончания: physical
failure terminal; horizon timeout bootstrap по состоянию перед reset.

Физическая приёмка фазонезависима. После первых200мс scored части:
velocity RMSE≤3мм/с hold/ordinary и≤4мм/с fast;
hold span q≤3мм иdrift≤3мм; движения должны иметь среднюю скорость того же
знака иgain v_mean/v_nominal в[.5,1.5]. Физических failures0.
M — средняя по навыкам/контекстам squared velocity error/.005², плюс100 за
failure; для hold добавляется squared drift/.003². Не требуем попасть в
заданную конечную координату или совпасть с внешней фазой.
Monitor train15+dev10, equal case weights. Success25/25 дважды подряд.
Показывать все5 family counts; один средний M не скрывает пропавший навык.
Final best/last:закрытый test10 иsampled seeds801…816×test10, одинаковые
начала; lower oracle на test после выбора best. Выбор best failures→M→earliest.

## D fitting и QA

LS real+1/fake−1;Adam3e−4,batch128real/128fake,R1=0,005,head L2.01,
trunk L2 1e−4,gradnorm5. Это явное отличие от выбранного для sine R1=0,5:
новые nearby speeds должны разделяться при прежних малых normalized dv.
Это не исследование единственного R1 и не автоматическое разрешение менять его.

Real иfake sampling сбалансированы по5 identities;fake половина current/replay,
половина физических real других навыков с неправильным кодом. Wrong examples
только при различии steady mean velocities≥3мм/с, один и тот же код не negative.
Provenance generated остаётся fake для loss, но похожее исполнение не обязано
быть отрицательным по QA. Replay8192,после каждогоfit;E fixed при D fit.

QA по physical dev windows:для каждой identity real positive≥90%,mean reward≥.65;
wrong-code negative≥90%,real−wrong reward margin≥.1. Кроме того,для current
иreplay windows с |mean_v−nominal_v|≥6мм/с (hold≥4мм/с) требуются negative≥90%
иreal−far margin≥.1, если≥32 таких windows; near не отвергаем readiness-тестом.
Это coarse QA,не доказательство локального ранжирования.
Stable readiness:3 последних passes и≥6/8 последнего tail. Первое D обучение
до motor PPO на physical train negative pairs, minimum64; далееminimum8,
checks каждые64. Бюджеты/плато D по default:32768 до recovery plateau,
131072 заmotor block,1048576 всего;после32768 шесть checks512 без.5% dev LS
прогресса→D plateau. После каждого PPO rollout доучиваем D до QA перед новым
сбором. Старые rewards не пересчитываем. При невозможной QA остановка,
новую настройку только отдельной версией протокола.

## PPO и остановка

Default без изменений:RMSprop alpha.99/eps1e−5/momentum0/decay0,
1024/128/10,gamma.99/GAEλ.95,clip.2,entropy.001,vf.5,gradnorm.5,
adv/value normalization с первогоrollout,raw V GAE/bootstrap,exactBetaKL.03.
Discovery32768 LR3e−4/k1;consolidation32768 LR3e−5/k81;
acquisition≥32768 LR1.5e−5/k729;refinement≥32768 LR7.5e−6/k729;
probe8192 LR7.5e−6/k81;при прогрессеpost_probe≥32768.
Контроль8192,significant cumulative2%,patience4 послеstage minimum,
cap1048576 scored решений. Whole-rollout KL rejection→LR/2,floor1e−7;
переходы стадий не повышают LR. Optimizers/RNG/monitor/counters приresume
сохраняются. Plateau не доказательство невозможности навыков.

## План, ресурсы и проверки

|Run|Что делает|Исходные веса|
|---|---|---|
|K5T01/data|Физические starts/oracles/допустимость lower|Frozen lower|
|K5T01/preflight|Invariant5 M,hold targets,real/wrong QA,next1024 exact resume|Fresh|
|K5T01/main|Совместное обучение5 навыкам из3 train contexts|Fresh,не preflight|

Один heavy процесс CPU12/nice19/ionice idle/threads1, локально/headless.
Реализация в новых файлах,исторические pinned runtimes не менять.
До main:компактная регрессия constant-code/context independence/native lower
bridge и strict resume,затем полный `.venv/bin/python3 -m pytest -q`.
Generated checkpoints/oracles/plots ignored. Реальные commands/results в
[validation.md](validation.md). Финально strict best/last replay, независимый
пересчёт reward/physical metrics, сохранность lower,плоты целей и движения.

## Журнал версий

v1.0 —новый совместный baseline, зарегистрирован до data/preflight/PPO.

19 декабря, v1.1 до повторного data generation: oracle length1,2→0,9с,
D steady windows[.4,1.1]→[.4,.9]с. Первый data-only запуск остановлен
assert допустимости target q; готовый corpus не создан, PPO/D updates0.
Причина: длинный fast_down из нижних начальных точек выходил за lower action
range.40 scored+5 warmup уже занимают0,9с; длительность PPO не меняется.
Test physical starts создаются до обучения, test demonstrations/метрики
не вычисляются до выбора best. [Архив v1.0](five-transferable-skills-protocol-v1.0.md).
