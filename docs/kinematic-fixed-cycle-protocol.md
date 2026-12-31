# KS-FIXED-CYCLE-01 v1.0: один постоянный эталон

17 декабря 2026. База [PPO-MUSCLE-1.0](training-protocol.md).
Статус регистрации: до первого запуска. [Журнал](kinematic-fixed-cycle-results.md).

## Вопрос и границы

Обучить средний контроллер одному автономному периодическому движению над
прежним frozen muscle controller. В течение исполнения E получает **один и
тот же массив M**, actor/critic — физическое состояние и E(M). Скользящих
окон задания, номера текущего кадра, времени, фазы или текущих целевых q/v
во входах нет. Разные native начальные состояния — условия исполнения
одного навыка; они не меняют M или его код при неизменных весах E.

Это новая постановка задачи, а не причинный A/B с KS01/KB01. Совместно и
явно заменяются скользящий контекст, временная синхронизация reward/приёмки
и начальные состояния на фазы одного установившегося цикла. Пользователь
попросил один эталон после обсуждения автономного генератора колебаний.
Пользователь явно выбрал «Автономный цикл без внешних часов» до первого
запуска. Поэтому прежняя покадровая q/v-награда здесь не используется;
конфиги и результаты прошлых опытов сохраняются.

## Единственный эталон и физика

Исходная запись `train_sine_1`, оригинальный train index7, dataset
`runs/muscle_length_ppo/dataset.pt`, SHA256
`a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
M — **один** установившийся цикл native frames140…280,2,8с. Closure исходных
q/v:0,036681мм/0,029074мм_с. Его первые140 точек140…279 используются как
периодический q/v шаблон; последний кадр280 служит проверкой closure, не
добавляет нулевой или длинный удерживающий хвост.
E получает21 равномерную пару frames140,147,…280, нормировку[.05м,.1м_с],
raw42. Этот массив идентичен во всех состояниях и эпизодах.
Другие clips/смещения M/темпы не генерируются. Resets uniform integer140…279
того же native clip с полными snapshots/FIFO/history, без редактирования q/v.

Физика прежняя:1кг,две80Н мышцы,physics1мс,transport40мс,activation15/50мс,
series elasticity. Frozen lower5мс `runs/muscle_kinematic/speed50/best.zip`,
ZIP SHA `dcddf4b2bf4f704f64c21ddf21b3fecd0a452865d93ff77a7cb0414768ed66e4`,
policy SHA `e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
Middle20мс→absolute q*/v*, center[.0135,.0035],scale[.0316,.0185] SI.
Первые5 решений/100мс — прежний pure burn-in вне PPO/GAE/D recording; затем
120 scored решений2,4с. Во время исполнения ни physical, ни histories не
сбрасываются. Physical failures при подготовке не пересэмплируем, stop
`warmup_failure`. Scored и physical warmup counters раздельные.

## Сети и маршруты градиентов

E42→2×128SiLU→unit8; actor/critic отдельно state18+z8→2×128SiLU→Beta2/value1.
State18 прежний: q/v, fiber lengths/velocities, tendon lengths/forces,
activations и3 пары собственных ранее выданных q*/v*. Lower actor2×32SiLU
заморожен, его native causal interface не меняется. Actor PPO обучает E;
critic и D используют detach(E). Временных входов не добавлять.
Один M не требует uniformity/separation разных кодов. Auxiliary E
alignment/uniformity выключены явно: их применение к одному идентичному
входу не даёт полезной задачи различения. E может меняться между PPO updates;
при фиксированных весах его z постоянен независимо от физической фазы.

## Награда и D

Motor reward — conditional LS D `max(0,1−.25*(D(h,E(M))−1)^2)−10*failure`.
Прямой ошибки q(t)−q_ref(t) или v(t)−v_ref(t) в reward нет. Это CALM-like
условное подражание с ранее выбранной LS формулировкой AMP; не объявлять
точной репродукцией CALM с исходным BCE.

D40→2×128SiLU→scalar; h —16 actual q/v snapshots через20мс, окно300мс,
newest-first, scales[.05,.1]. Real windows:140 **физических фазовых окон**
единственного M, с циклическим переходом через границу. Это разные примеры
**исполнения одного кода**, а не140 кодов. Fake — текущие physical rollouts
и replay8192. Всем real/fake сопоставляется один raw M42 и текущий E(M).
Wrong-code negatives отсутствуют: при единственной identity другой код
невозможно корректно разметить. Моторные веса во время D-fit заморожены.
Adam3e−4,batch128,R1=5,head L2.01,trunk L2 1e−4,gradnorm5,LS real+1/fake−1.

Первый1024 motor rollout только bootstrap D, как прежде. Readiness:
real accuracy≥.7,real reward≥.65; wrong-code QA=`not_applicable`.
Bootstrap physical QA использует ближайшее real **окно** по q/v history,
без совпадения абсолютной фазы: для normalized history100*MSE≥1 требуются
≥32 pairs, native ranked better fraction≥.6,margin≥.02. Пороги прежние;
вместо некорректного lookup по одинаковому raw M используется nearest window.
Это coarse QA, не доказательство правильного локального ранжирования.
Остальные D limits/readiness recovery наследуются как в KS01 v1.1:
min64 updates bootstrap/min8 далее,fit32768/recovery131072,total1048576,
после32768 plateau6 checks без.005 накопленного QA score progress.
D failure — отдельный stop; не менять пороги ради продолжения.

## Оценка автономного движения

Обязательные mean starts140/210, **420 scored решений=8,4с=3 периода** после
100мс подготовки. Внешний observer подбирает один постоянный циклический
сдвиг δ из140 вариантов с шагом20мс, минимизирующий
M10=.5*(qRMSE/.005)^2+.5*(vRMSE/.01)^2 на всём scored эпизоде.
Нельзя подбирать фазу независимо в каждом кадре или менять темп шаблона.
M не передаётся policy; сдвиг допускает автономную начальную фазу, но не
маскирует дрейф темпа. Во входах и reward δ не используется.

Success каждого случая: no failure,qRMSE≤5мм,vRMSE≤10мм_с,span gain.5…1.5,
q correlation≥.5; дополнительно оценённый период в[.8T,1.2T]. Период оценить
по положительному slope unwrap(atan2((q−center)/A,v/(A*2π/T))) по времени.
Стояние не проходит gain/correlation/progression. M и best: failures,затем
M10,earliest tie, включая initial. Два2/2 подряд — success. Это memorization
одного цикла, не validation/test новых движений или всего тела.
Extra mean starts175/245; final best/last sampled seeds801…816×starts140/210.
Показать q/v, q*/v*, phase portrait, наложение одного globally aligned
эталона, прогрев, gain/correlation/period; не объявлять naturalness по D-return.
Восстановление после внешних возмущений — последующая отдельная проверка.

## PPO и ресурсы

Fresh seed0, свежие E/actor/critic/D/RMSprop/Adam/value statistics/RNG.
RMSprop alpha.99/eps1e−5/momentum0/decay0,1024/128/10,
gamma.99/lambda.95,clip.2,entropy.001,vf.5,gradnorm.5,
advantage/value normalization,raw V GAE/bootstrap,exactBetaKL.03 rollback.
Default schedule:discovery32768 LR3e−4/k1,consolidation32768 LR3e−5/k81,
acquisition≥32768 LR1.5e−5/k729,refinement≥32768 LR7.5e−6/k729,
одна probe8192 LR7.5e−6/k81;при прогрессе post_probe≥32768. Контроль8192,
значимый прогресс2%,patience4 после минимума;cap1048576 scored решений.
Whole-rollout rejection→LR/2,floor1e−7,stage change не повышает LR.
Все counters/optimizers/value/RNG сохраняются при стадиях/resume.
Один heavy процесс CPU12/nice19/ionice idle/threads1, локально/headless.

## План, журнал изменений и проверки

|Run|Вариант / начальные веса|Статус регистрации|
|---|---|---|
|KF01/preflight|Fresh; constant-M invariant, native continuity, oracle,exact next1024/PPO+D|До запуска|
|KF01/sine1|Fresh seed0, один фиксированный M, autonomous D reward|До запуска|

Исторические pinned runtimes/protocols/checkpoints не менять. Сохранить
source SHA/config до learning; строгий loader проверяет fixed-M SHA и
не принимает rolling-input checkpoints. Regression должна менять состояние,
frame/time/start и проверять точное равенство M и z, отсутствие temporal input,
native физику/FIFO, cyclic real windows и exact resume. Full pytest обязателен;
sandbox UDP повторить отдельно при необходимости. Before main — native
oracle и genuine1024/PPO+D resume; финально независимые metric/reward checks,
strict best/last replay, графики и docs/validation.md. Generated weights ignored.
Entry point `scripts/train_kinematic_fixed_cycle.py`, runtime
`src/myo/vertical_kinematic_fixed_cycle.py`.

|Версия|Изменение / причина|До применения|
|---|---|---|
|1.0|Один постоянный M; phase-free D reward и cyclic external evaluation. Совместная постановка задачи, не one-factor causal A/B с KB01|Все KF01 runs|
