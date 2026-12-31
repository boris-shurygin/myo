# Один навык с чистым прогревом: результат KB01

Уточнение постановки (17 декабря): в этом историческом опыте одна запись
подавалась через **скользящее окно**, поэтому код менялся вместе с эталоном.
Результат показывает слежение с меняющимся кодом, а не автономное исполнение
одного постоянного кода. Для последнего создан отдельный
[KS-FIXED-CYCLE-01](kinematic-fixed-cycle-protocol.md).

17 декабря 2026. **Завершён по success на24576 scored решениях.**
[Протокол KS-SINGLE-BURNIN-01 v1.0](kinematic-skills-burnin-protocol.md).
Лучший checkpoint —16384, прежняя сеть сохранена отдельно.

Прогрев реализован именно как100мс исполнения текущей policy **вне PPO/GAE**.
После него та же одна синусоида освоена в рамках прежних допусков mean tracking.
Улучшение относительно прежней best при одинаковом окне оценки умеренное;
стартовый рывок и неточность при широком исследовании остались.

## Что изменили

Один `train_sine_1`, исходный native clip7. Fresh seed0, E/actor/critic по2×128
SiLU, frozen мышечный actor2×32SiLU. Middle20мс→q*/v*, lower5мс→excitation.
Полная физика: transport40мс, activation15/50мс, series elasticity,1кг/80Н.
PPO RMSprop,1024/128/10,gamma.99/lambda.95,value/advantage normalization,
прямая q/v C50 reward; D — LS observer, не motor reward. Всё это сохранено.
Начальные **веса policy** точно совпали с fresh initial KS01; optimizer свежий.

Native reset starts0…90, затем5 policy команд по20мс без recording для PPO/D.
Reference продолжает идти. Ещё120 команд=2,4с образуют scored эпизод.
В train прогрев sampled с действующим k, в mean оценке — deterministic mean.
Нет reset на границе: сохраняются q/v, активации, упругие состояния, FIFO,
истории ощущений и команд. Prefix transitions отсутствуют в rollout/GAE/D replay;
в scored истории закономерно остаётся их физическое влияние.

Банк одного native эталона покрывает frames1…215 вместо1…210; новых движений нет.
Счётчик PPO/стадии/бюджет исключает prefix, физические warmup шаги считаются
отдельно. Исторический KS01 не является matched A/B: окно scoring/банк и
расход RNG при подготовке изменились. Прежняя best дополнительно выполнена
в **новом** режиме, без обновления её весов.

## Ход обучения

|Scored решения|Mean pass|q RMSE, мм|v RMSE, мм/с|M10|
|---:|---:|---:|---:|---:|
|0|0/2|5.605|13.844|1.67126|
|8192|1/2|2.777|7.870|0.50590|
|16384|2/2|1.895|4.403|0.20196|
|24576|2/2|3.054|5.958|0.37676|

Два2/2 на16384/24576 дали `success`, не plateau/budget. Best выбран по M10;
last хуже best, хотя тоже проходит прежние допуски. Остановка в discovery:
LR3e−4/k1, consolidation не начиналась. Шум искусственно не уменьшали.

## Сравнение в одном окне после100мс

Основная панель starts0/90, равный вес случаев. M10 использует q scale5мм,
v scale10мм/с; training C50 сохраняет speed scale50мм/с. Первые5 кадров
не входят ни в эти RMSE, ни в success. Допуск q5мм/v10мм_с и gain/correlation
сохранён: success не означает точного совпадения анимации.

|Сеть / режим|Mean pass|q RMSE, мм|v RMSE, мм/с|M10|
|---|---:|---:|---:|---:|
|Прежняя KS01 best, новый прогрев|2/2|2.087|5.049|0.22834|
|Новая KB01 best16384|2/2|1.895|4.403|0.20196|
|Новая KB01 last24576|2/2|3.054|5.958|0.37676|
|Текущий эталон напрямую в frozen lower|2/2|1.064|2.259|0.04828|

M новой best ниже прежней с таким же прогревом на11.55%. Это один
fresh training seed; не статистическое доказательство пользы burn-in.
У старой best в **исходной** оценке без обрезки M=0,35277; только новый
режим оценки снижает её до0.22834. Поэтому сравнение новой
M=0,20196 сразу со0,35277 сильно завысило бы эффект нового обучения.
Direct-to-lower всё ещё точнее; это передача текущего q/v эталона через ту же
механику и задержки, не оптимальный упреждающий верхний контроллер.

Дополнительный start45: новая best q1,401мм/v1,360мм_с,1/1;
last q2,951мм/v3,490мм_с,1/1. Это тот же эталон, не test нового движения.
Wide-noise k1, seeds801…816×starts0/90: best0/32,q2,939/v28,619;
last0/32,q2,361/v24,910. Срывов физики нет, но noisy precision не освоена.

## Что произошло с началом

У новой best start0 к концу прогрева t=100мс: q2,241мм/v54,548мм_с,
эталон q0,007мм/v1,356мм_с. У прежней best в том же месте v51,717мм_с.
То есть **рывок не устранён**, и его хвост попадает в scored участок.
Best start0 имеет qRMSE1,883мм/v6,979мм_с; start90 —q1,908/v1,828.
В старте90 скорость на100мс тоже отличается: −17,048 вместо−5,676мм_с.

Это не доказательство неизбежного запаздывания: первые команды среднего
сильно уводят цель lower от эталона. У direct-to-lower такого рывка нет.
Pure burn-in не обучает policy на самих подготовительных действиях; её
общие веса меняются по последующему scored управлению, но отдельного
сигнала закрепить удачную подготовку здесь намеренно нет.
Качество после подготовки несколько улучшилось; вопрос правильного запуска
движения таким исключением100мс не решён. Новый фактор в ходе run не добавлялся.

## Графики и артефакты

[Полные траектории и команды lower](../runs/kinematic_burnin/KB01/sine1/trajectories.png):
три native старта, q/v и q*/v*, initial/best/last, прежняя сеть в том же
режиме и direct-to-lower. Серый участок0…100мс не оценивается, но показан.
[Ход обучения](../runs/kinematic_burnin/KB01/sine1/learning.png).
Внутренние q*/v* — выбранные задания нижнему; им не предписано буквально
совпадать с текущим эталоном. Все generated артефакты локальные и ignored.

Main `runs/kinematic_burnin/KB01/sine1/`: initial/best/last ZIP+metadata,
24 настоящих rollout NPZ с отдельными `burnin_rows`, raw physical reward,
obs/actions/values/advantages/returns/logp/границы эпизодов; protocol.json,
source snapshots,monitor/evaluations.jsonl,final mean/sample и frozen_baseline.
Runtime [vertical_kinematic_burnin.py](../src/myo/vertical_kinematic_burnin.py),
runner [train_kinematic_burnin.py](../scripts/train_kinematic_burnin.py),
анализ [analyze_kinematic_burnin.py](../scripts/analyze_kinematic_burnin.py).

## Журнал исполнения и проверок

|Run|Протокол|Scored / warmup|Результат / stop|
|---|---|---|---|
|KB01/preflight|v1.0|3072 уникальных +1024 exact повтор;130 warmup на основной ветви|Native bridge3 starts, oracle3/3, exact next1024/PPO+D|
|KB01/sine1|v1.0|24576 /1025|Best16384; success24576, main2/2 дважды|
|KB01/frozen_baseline|v1.0|0 PPO/D updates,375 физических решений оценки|Прежняя best3/3 с новым прогревом; original trace первых120 кадров точно совпал|

Main205 warmup эпизодов,всего25601 физических20-мс решений=512,02с
симуляции; scored время491,52с. Нет отбрасывания неудачных warmup/reset.
1817 accepted PPO, 1 partial KL rollback,
whole-rollout LR-backoff0, max accepted KL0.02941, D568.
Raw rollout V>100 count0. Нижние веса неизменны.
Training+regular controls287.47с wall наCPU12/nice19/threads1;
финальные sampled панели выполнены после stop и в это время не входят.

Regression защищает полное snapshot совпадение после5 заданных команд,
включая FIFO/series-elastic state, отсутствие prefix в pending D,120 scored
команд после5 warmup, автоматический reset и exact следующий PPO update.
Первая попытка assertion сравнивала `repr` объектов и адреса памяти;
заменён только assertion на pickle полных snapshots:1 passed(7,07с).
Full suite416 passed/1 skipped плюс sandbox UDP failure(667,71с); isolated
localhost повтор1 passed(0,29с). Новых failures нет, heavy runs последовательны.

Native preflight: original clip7, физическое совпадение на starts0/45/90,
oracle3/3,q1,022мм/v2,319мм_с. Checkpoint2048→next1024 с recording/без recording
совпали policy/D/observations/actions/rewards/values/advantages/returns/physical.
Logger не берёт cached distribution после auto-reset: та может принадлежать
уже следующему прогреву. Mean/std вычислены из старого obs без sampling;
exact update comparison подтвердил отсутствие влияния на обучение.

Независимый final анализ:70 reward/physical metric/gate проверок,4 strict
native replays с prefix, все24576 rollout rows имеют episode_step6…125.
Raw reward проверен отдельно: в timeout transition SB3 добавляет
`gamma*V(terminal_observation)` после callback; это terminal старого эпизода,
а не новое состояние после reset/прогрева. Такой bootstrap унаследован,
он не включает prefix в GAE. Main первые3072 audit точно совпали с preflight.
Integrity85 source/snapshot/checkpoint checks, unique prefix205/1025 и
исторические sources/weights сохранены. Logs/versions/integrity/manifest в KB01.
Фактические команды и подробности sandbox —[validation.md](validation.md).
