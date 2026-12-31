# KS-SINGLE-01 v1.0: один кинематический эталон

16 декабря 2026. База: [PPO-MUSCLE-1.0](training-protocol.md).
Статус регистрации: до первого запуска. [Журнал](kinematic-skills-single-results.md).

## Вопрос и границы

Может ли средний контроллер с кодировщиком освоить ровно одну синусоиду,
если исключить остальные эталоны из motor sampling и банка E/D?
Это fresh проверка обучаемости, не продолжение low-LR ветки и не matched
A/B с прежним многозадачным warm обучением. Успех покажет возможность
выучить выбранный эталон; сам по себе не докажет, что прежнее плато вызвано
конфликтом разных навыков. Rollout/minibatch в этом опыте не варьируются.

## Постановка

Выбран `train_sine_1` из неизменного native банка
`runs/muscle_length_ppo/dataset.pt`, SHA256
`a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
В исходном train это индекс7. Фильтруется sampler, а не физическая индексация:
нижний должен получать snapshot именно этого clip, не clip0.
Каждый эпизод120×20мс=2,4с, start uniform integer0…90, native q/v,
мышечные состояния/FIFO/sensor history. Банк E/D — frames1…210 только этой
синусоиды; replay образуется только из её исполнений. Другие эталоны не
участвуют ни в motor PPO, ни во вспомогательном loss кодировщика.

Стенд/сети/награда — как в [DIRECT-01](kinematic-skills-direct-protocol.md):
полная механика,1кг/две80Н мышцы,physics1мс,transport40мс,activation15/50мс,
series elasticity сохранена. Frozen lower5мс
`runs/muscle_kinematic/speed50/best.zip`, ZIP SHA
`dcddf4b2bf4f704f64c21ddf21b3fecd0a452865d93ff77a7cb0414768ed66e4`,
policy SHA `e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
Middle20мс→absolute q*/v*; center[.0135,.0035],scale[.0316,.0185] SI.
Obs60=causal state18+reference42. E42→2×128SiLU→unit8;
actor/critic отдельно26→2×128SiLU. Beta2. D40→2×128SiLU→scalar.
E получает actor PPO+.1*(overlap alignment+.5uniformity), V/D detach E.
Будущие ЗАДАННЫЕ q/v разрешены; будущих физических outcomes во входах нет.

Motor reward `1−min(.5*(qerror/.005)^2+.5*(verror/.05)^2,25)−10*failure`.
D — прежний LS±1 observer, НЕ источник motor reward. Adam3e−4,batch128,
R1=5,head L2.01,trunk L2 1e−4,grad norm5,replay8192; начальный bootstrap
и readiness/physical QA как в KSC1 v1.2. Банк QA теперь содержит только
фазы выбранного эталона; менять пороги после запуска нельзя. Observer failure
фиксируется отдельно и не объявляется неспособностью motor PPO.

## Протокол оптимизации

Fresh E/actor/critic/D, seed0, свежие RMSprop/Adam/value statistics/RNG.
RMSprop alpha.99/eps1e−5/momentum0/decay0;1024/128/10,
gamma.99/lambda.95,clip.2,entropy.001,vf.5,gradnorm.5,
advantage/value normalization с начала,raw V GAE/bootstrap,exactBetaKL.03 rollback.
Параметры инициализации и gradient routing неизменны относительно fresh DIRECT-01.

Все стадии PPO-MUSCLE-1.0: discovery32768 LR3e−4/k1;
consolidation32768 LR3e−5/k81; acquisition≥32768 LR1.5e−5/k729;
refinement≥32768 LR7.5e−6/k729; одна probe8192 LR7.5e−6/k81;
при её успехе post_probe≥32768 с теми же LR/k. Моментумы/счётчики не
сбрасываются на стадиях. Whole-rollout KL rejection→LR/2,floor1e−7;
переход стадии не повышает фактический LR. Контроль8192, значимый накопленный
прогресс2%,patience4 после минимума стадии;success дважды подряд.
Motor cap1048576; D total cap1048576, fit32768/recovery131072 с прежними QA.
Бюджет/плато/пороги не меняются без новой версии до применения.

## Приёмка и выбор

Основная панель — два mean исполнения **этого же** эталона, starts0/90,
равный вес каждого. M10=.5*(qRMSE/.005)^2+.5*(vRMSE/.01)^2.
Pass: qRMSE≤5мм,vRMSE≤10мм/с,no failures;span≥5мм→gain.5…1.5,corr≥.5.
Success2/2 на двух последовательных контролях. Best: failures,M10,earliest tie;
initial участвует. Это контроль запоминания, НЕ validation/test обобщения.
Финально best/last: mean starts0/45/90 и sampled seeds801…816 starts0/90;
кадр45 — диагностический дополнительный старт, не новое движение/holdout.
Показать траектории, q*/v*, C50/M10, A/V и distribution mean/std.
Сохранять каждый настоящий rollout: raw physical q/v/reference/reward,
выбранные q*/v*, mean/std, starts/episode boundaries и native buffer
obs/actions/reward/values/advantages/returns/logp. Запись не меняет RNG или
updates; native preflight сравнивает следующий update с recording и без него.

## Проверки и исполнение

Перед долгим PPO: выбор единственного clip и bank E/D, правильный native
snapshot (сравнить с исходной средой при одинаковом clip/start/action),
полная физическая oracle проба q/v→frozen lower, actual architecture/optimizer,
строгий save/reload и следующий настоящий1024/80PPO+8D update на копии.
Узкие behavioral тесты защищают ошибку clip7→clip0 и exact resume/sampler/bank.
Для нового serialization/sampler контракта выполнить full pytest; sandbox UDP
ошибку при наличии повторить отдельно с доступом к socket, не скрывать.
Исторические pinned runtime/protocol/weights не менять.

Run `runs/kinematic_single/KS01/sine1`, entry point
`scripts/train_kinematic_single.py`; resume сохраняет counters, stage,
patience, best, RNG, native state и оба optimizer. Source/lower/dataset SHA,
resolved protocol/actual package versions и snapshots сохранить до learning.
Один heavy process CPU12,nice19,ionice idle,Torch/BLAS1, headless/local;
никаких cloud runs/generated weights в git. После stop — strict best/last
reload, independent metric recompute, native replay, графики и отчёт.

## Отличия от default и сравнение с историей

| Поле | Default / прежний fresh DIRECT | Здесь | Причина |
|---|---|---|---|
| Задача/банк |12 train эталонов|Одна синусоида, motor и E/D|Проверить обучаемость одного движения|
| Motor reward |D в исходной базе|Прямой q/v C50 как DIRECT|Продолжить текущую диагностическую постановку|
| Success/selection |Панель исследования|Два старта одного эталона|Контроль запоминания, не общего репертуара|
| Fresh против последних warm опытов|Последние λ ветки LR7.5e−6/k81|Fresh default schedule,lambda.95|Это новая baseline, не matched сравнение с λ1|
| Все остальные PPO параметры |PPO-MUSCLE-1.0|Без изменений|Не исследуем batch/архитектуру|

## Журнал изменений

| Версия | Изменение | До запуска |
|---|---|---|
|1.0|Новая fresh single-reference baseline по зафиксированному default, без настройки batch|KS01/sine1|
