# KS-FIXED-DIRECT-01 v1.0: постоянный код и прямая q/v награда

18 декабря2026. Зарегистрирован до PPO. База
[PPO-MUSCLE-1.0](training-protocol.md),наследование
[KS-READY-D-01 v1.0](fixed-cycle-ready-d-protocol.md).
[Журнал](fixed-code-direct-results.md).

## Вопрос и фактор

Может ли прежний middle2×128SiLU научиться синусоиде из одного постоянного
кода и сенсорного состояния,если вместо D reward дать прямую q/v награду?
Новая fresh линия KFD01;контроль — сохранённый KRD01. Изменяем источник
моторной награды. Архитектуру,инициализацию,данные,reset/warmup,физику,
PPO schedule и внешнюю приёмку KRD01 не меняем. D остаётся обучаемым
наблюдателем с прежними QA/fitting,но не добавляется в motor reward.

Прямая ошибка **покадровая**,как в успешных KS01/KB01. Учебная среда знает
время эталона;актор/критик не получают часы,фазу,текущую цель или скользящее
окно. Это проверка представимости/обучаемости одной замкнутой policy через
PPO,не отдельное доказательство полной ёмкости сети. Постоянный код одного
эталона сам по себе не доказывает полезное кодирование многих движений.

## Зафиксированная постановка

Все численные поля KS-READY-D-01 v1.0 сохранены:один native train_sine_1,
frames140…280,период2,8с;raw M42 иunit z8 постоянны. Random reset140…279
с native q/v/мышцами/FIFO/history;pure100мс прогрева вне PPO/GAE/D,
затем120 scored решений2,4с. Никаких reset после прогрева.

Полная механика1кг/2×80Н,physics1мс,transport40мс,activation15/50мс,
series elasticity. Frozen lower5мс,средний20мс→absolute q*/v*.
State18 (q/v,fiber lengths/velocities,tendon lengths/forces,activations,
3 прошлые q*/v*)+z8→actor2×128SiLU→Beta2;critic отдельно2×128SiLU→normalized V.
E42→2×128SiLU→unit8 заморожен из того же KF01 parent,D32+z8→2×128SiLU→linear1
из того же KR01/R1=.5/seed20261217. D inherited21688;оба optimizer states
как в KRD01:свежий motor RMSprop и импортированный D Adam,счётчики сохранены.
Никакие успешные motor weights/preflight weights не импортируются.

## Единственное изменение motor reward

После физического шага целевая пара:
`cycle[(frame−140) % 140]`,где frame уже увеличен. Это момент измерения
полученных q/v,не будущий outcome. Данные не поступают в observation.

C50=.5*((q−q_ref)/.005)^2+.5*((v−v_ref)/.05)^2.
Reward=1−min(C50,25)−10*physical_failure.
Это точная формула прежнего direct q/v опыта,включая scales/cap.
На5 warm-up шагах возвращаем0 и не записываем их в PPO/GAE/D.
Отдельно сохраняем D reward и фактическую motor reward,не подменяем телеметрию.
Оценка остаётся прежней M10 сv scale.01,включая gain/corr/period;C50/M10
явно различаются,как в предыдущих успешных опытах.

## PPO, D, бюджеты и остановка

Без override относительно KRD01:seed0,RMSprop alpha.99/eps1e−5,
1024/128/10,gamma.99/GAEλ.95,clip.2,entropy.001,vf.5,gradnorm.5,
adv/value normalization,exactBetaKL.03 rollback/whole-rollout LR-backoff.
Discovery32768 LR3e−4/k1,consolidation32768 LR3e−5/k81,
acquisition≥32768 LR1.5e−5/k729,refinement≥32768 LR7.5e−6/k729,
одна probe8192 LR7.5e−6/k81;при прогрессе post_probe≥32768.
Eval8192,значимый накопительный прогресс2%,patience4 после minimum32768,
cap1048576 scored решений. Resume сохраняет все состояния/счётчики.

D остаётся observer:LS±1/Adam3e−4,R1=.5,32current+32replay+64holds,
готовность после PPO перед следующим сбором — в точности KRD01 stable
real/oracle/holds/jitter/far QA;не использовать его ответ для motor reward.
Fit32768/recovery131072/total1048576 including21688;plateau recovery6checks
после32768 без накопительного0,5% devLS. Не менять source-fake labels.
Если observer остановит опыт,сообщить именно D stop,не motor plateau.

## Приёмка и сравнение

Прежние mean starts140/210,420 scored8,4с после100мс. Один global phase
shift на всю оценочную траекторию. M10=.5(qRMSE/.005)^2+.5(vRMSE/.01)^2.
Success:no failures,q≤5мм,v≤10мм/с,gain.5…1.5,corr≥.5,periodratio.8…1.2;
два2/2 подряд. Best failures→M→earliesttie;initial участвует.
Final best/last:meanextra175/245 иsampled801…816×140/210;одна известная
синусоида,не test общего репертуара. Показывать M10 и time-aligned C50,
форма/темп важнее одной средней ошибки. Сравнить KRD01 на общем бюджете
при его наличии,отдельно best/last. D не интерпретировать как teacher целей.

## План, ресурсы, воспроизводимость

|Run|Назначение|Статус до запуска|
|---|---|---|
|KFD01/preflight|Reward/clock isolation,initial physical parity,exact next PPO+D resume|Не запущен|
|KFD01/sine1|Fresh one fixed code/direct reward,default stages|Не запущен|

Runtime `src/myo/vertical_kinematic_fixed_direct.py`,runner
`scripts/train_kinematic_fixed_direct.py`;отдельный strict schema/source SHA.
Исходные KF01/KRD01 sources/checkpoints не менять. Сохранить
source/config/parent/data SHA до первого обучения. Native preflight и
компактная regression против возврата D reward/скользящего кода;full pytest
по AGENTS.md. Независимые final metrics/rewards/native replay и PNG.
Записывать команды/результаты в validation.md. Generated только ignored runs.
Один heavy процесс CPU12/nice19/ionice idle/threads1,без облака.

## Журнал версий

|Версия|Изменение|Применение|
|---|---|---|
|1.0|Motor reward D→time-aligned C50;constant code ипрочее KRD01 сохранены|До PPO|
