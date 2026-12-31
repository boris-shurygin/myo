# Верхний PPO над новым поэтапно обученным lower

Начало:2026-11-24. Продолжение [опыта с D budget](calm-d-budget-extension.md).
Источник lower:`runs/calm_staged_normalized_extended/seed0/controller/best.zip`,
122880 native transitions; проверенные9/9 train/development по грубому gate.
Fast-коды не считаются освоившими ускоренный темп.

## Итог

Верхний **обучен частично, stage0 не завершён**. Лучший по development:
`runs/calm_staged_upper/position_focused_lr/best.zip`,122880 решений верхнего,
7/8 train и development,dev RMSE **0,624 мм**. Пройдены все4 удержания,
смены цели0→±6 мм и переход−6→+6 мм (development:±5 мм).
Остаётся большой step сверху вниз:в зачётном допуске77,83% train/83,04% dev
вместо90%;конечная ошибка всего0,09/0,45 мм. Проблема — поздний приход,
а не невозможность удержать конечную цель.

Нижний/E/predictor заморожены,верхний учился PPO на task q/v reward без D.
До stage1 с reaches/синусом/разными темпами новая линия **не дошла**.
Рабочие исторические upper/demo сохранены;этот partial checkpoint их не заменяет.
Все9 обучающих ветвей завершены. Сумма фактических затрат:296960 решений
верхнего /1484800 native lower commands,132,48 мин по trainer elapsed
(без начальных проверок,pytest и read-only аудитов). Счётчик выбранной lineage
122880 не включает отброшенные продолжения. Ранее обученный lower122880 —
отдельная стоимость;совпадение счётчиков lower/upper случайно.

| Ветвь | Новых upper decisions | Лучший train/dev | Лучший dev RMSE,мм |
|---|---:|---:|---:|
| initial LR3e−4 |32768|5/8;5/8|1,254|
| продолжение1,5e−4 |8192|parent5/8;5/8|1,254|
| LR5e−5 |32768|5/8;6/8|1,223|
| concentration1→9 |57344|6/8;7/8|0,646|
| LR1e−5 |32768|7/8;7/8|0,624|
| GAE lambda1 |32768|parent7/8;7/8|0,624|
| velocity scale0,4 |32768|parent7/8;7/8|0,624|
| conditional concentration,LR1e−5 |32768|parent7/8;7/8|0,624|
| conditional concentration,LR5e−5 |34816|parent7/8;7/8|0,624|

`parent` означает,что продолжение не улучшило выбранный development best;
затраченные transitions учтены. Первоначальный cap32768 дал новый рекорд
и был продолжен. Последующие ветви остановлены по независимому
train/development plateau после оговорённого минимума,не просто по cap.
В последней ветви появился отдельный train-рекорд149504:
7/8 оба,dev0,647 мм;он сохранён как `position_state_lr/train_record149504.zip`.
Внешний gate/физика/набор задач не смягчались.

Физический witness проходит8/8 оба;reward предпочитает его успешные спуски.
Это не доказательство,что PPO не способен решить задачу. Проверенные LR,
GAE,velocity scale и noise-пробы полного результата не дали;глобальное
сужение шума оказалось полезным для точности,но сделало сильные команды
крайне редкими. Условное расширение не подтвердило улучшения за проверенный
бюджет. Дальнейший шаг требует исследования обучения переходным режимам,
а не заявления о готовом upper или ещё одного произвольного LR.

Проверки реализации:267 passed,1 skipped;последний полный прогон412,32 с.
Подробности и команды —ниже и в [validation.md](validation.md).

## План до обучения

1. Заморозить lower/E/predictor. Проверить все9 известных train-кодов из пяти
   equilibrium starts и все переключения400 мс→600 мс из трёх стартов. Записать
   реальные позиции/скорости при сохранённых FIFO/активации/упругости.
2. Использовать проверенный компактный интерфейс: три известных кода,
   соседняя интерполяция и L2-нормировка. Выбор опор основан только на train-кодах
   и физическом аудите, без downstream test. Это ручной интерфейс, не прямой
   выход сети в физическую скорость или ускорение.
3. Верхний с нуля: state12+текущие q_ref/v_ref, один bounded выход по chart.
   4×128 SiLU actor/critic,RMSprop,normalized value с первого rollout.
   Верхний100 мс,lower20 мс,motor delay40 мс;native1 мс и1 кг прежние.
4. Stage0:8 удержаний/смен целей,train±6/±2 мм,development±5/±3 мм.
   После двух полных gates — stage1:8 прежних+6 reaches/циклов.
   Награда верхнего — существующая q/v;velocity scale0,02 м/с из прошлого
   опыта применяется с начала. D не участвует в верхней награде и не обучается.
5. Rollout1024 upper decisions,batch128,10 epochs,clip0,2,KL≤0,03 с rollback,
   gamma0,99^5,GAE lambda0,95. Начальный LR3e−4;при измеренном застое одна
   ветвь закрепления с LR5e−5 от best. Для motion — накопительное продолжение
   с меньшим LR,при необходимости отдельная уже проверенная GAE lambda1-проба.
6. Train/development каждые2048 upper decisions. Не менее32768 новых решений
   перед плато;четыре проверки без рекорда pass или накопленного улучшения
   RMSE≥2%. Fixed cap — только граница записи/продолжения,не доказательство
   застоя. Успех — все текущие train/dev случаи дважды подряд. Gate прежний:
   |q−q_ref|≤2 мм и|v−v_ref|≤10 мм/с для90% зачётного времени;
   step получает1 с после смены цели,остальным не засчитываются первые400 мс.
7. После выбора — read-only удержания,переключения,толчки и фактические
   траектории;новые test случаи не используют для настройки. Test этого
   семейства уже открывался в старой линии,его нельзя выдавать за новый
   независимый test методологии. Старое demo/upper не заменяется автоматически.

Один тяжёлый процесс,Torch/BLAS1,nice19,ionice idle,affinity12,13.
Generated weights/traces остаются ignored. Исторические source-pinned runtime
и trainers не меняются;новая подготовка использует существующий velocity trainer.

## Read-only аудит lower

`scripts/audit_calm_staged_primitives.py`:288 episodes,16650 lower commands,
66,9 с,0 physical failures;policy/D weights не изменились. Артефакты:
`runs/calm_staged_upper/audit/`. Выбраны train-коды5/1/2:

| Код | Смысл эталона | q через2 с из0,мм | v,мм/с |
|---:|---|---:|---:|
|5|0→−8 мм|−8,983|−1,806|
|1|hold0|−1,630|−0,642|
|2|hold+8 мм|+10,057|+1,529|

После400 мс кодом2 скорость+8,57 мм/с;переключение на1 даёт+1,40 через100 мс
и−2,20 через200 мс. После400 мс кодом5 скорость−7,46 мм/с;код1 даёт−0,48
и+0,51 мм/с соответственно. Это реальное торможение,не подмена скорости.
Конечные положения за2 с не объявляются асимптотическими равновесиями.

`scripts/prepare_calm_staged_upper.py` строго загружает staged lower и создаёт
отдельный fresh upper. Родительский contract/SHA,полные frozen weights,опоры,
статистика lower value и распределение возбуждений сохранены в bundle.
У верхнего — собственные новые value statistics и RMSprop. Новый snapshot
декларирует существующий целевой trainer и сохраняет SHA/описание подготовки;
это не перенос ранее обученного upper.

Проверка `scripts/probe_calm_staged_chart.py`:27 физических эпизодов,
2700 lower commands,0 failures. Из0 координаты0/0,125/…/1 дали
−8,98/−8,51/−6,87/−4,20/−1,63/+2,91/+7,13/+9,41/+10,06 мм за2 с.
Интерполированный chart в этой проверке монотонен и покрывает диапазон задач.
Это измеренный результат для текущего lower,не общее свойство интерполяции.
Артефакты:`runs/calm_staged_upper/chart/`.

## Запуск верхнего

После267 passed,1 skipped подготовлен `runs/calm_staged_upper/initial.zip`.
Верхний fresh,lower из best122880 frozen. Команды с прежним ресурсным prefix:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/prepare_calm_staged_upper.py \
  --output runs/calm_staged_upper/initial.zip

env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/train_calm_compact_upper_velocity.py \
  --resume runs/calm_staged_upper/initial.zip --stage 0 --learning-rate 0.0003 \
  --max-steps 32768 --minimum-steps 32768 --rollout-steps 1024 --gae-lambda 0.95 \
  --output runs/calm_staged_upper/position0
```

Лог:`runs/calm_staged_upper_position0.log`. Шаг в этой ветви —100-мс решение
верхнего,пять native20-мс команд нижнего. Старт lower имеет122880 переходов;
это отдельная ранее выполненная стоимость,не часть счётчика fresh upper.

Первый блок фактически завершён на32768 upper decisions:5/8 train/development,
dev RMSE1,254 мм против исходных≈4,2 мм. KL backoff снизил LR3e−4→1,5e−4.
Причина `step_cap`,не плато:последняя проверка дала новый рекорд.
Поэтому начато strict продолжение `position_continue` от `position0/last.zip`
без заданного нового LR и без сброса optimizer/monitor/value statistics.
`--minimum-steps 0` не обнуляет уже пройденный минимум32768:исторические
рекорды/patience сохранены,дальнейшая остановка — четыре stale checks либо ready.

`position_continue` завершён на40960:8192 новых решений,train3/8/dev1/8,
dev RMSE2,141 мм,`train_development_plateau`. Best остался32768,5/8 оба.
Запланированное закрепление `position_refine` начинается от этого **best**,
LR5e−5,минимум32768 новых решений до плато. Optimizer/value/RNG перенесены,
lower frozen. Отброшенные8192 решения предыдущей ветви входят в фактическую
стоимость эксперимента,но не в counter нового parent-checkpoint.

`position_refine` завершён на65536:32768 новых upper decisions,
last4/8 train,6/8 development,`train_development_plateau`. Best57344:
5/8 train,6/8 dev,dev RMSE1,223 мм. Меньший LR помог улучшить dev5→6,
но полного stage0 не дал. Разброс верхней coordinate всё ещё≈0,13.
Следующая отдельная гипотеза — training/evaluation mismatch из-за широкого
шумового распределения при нелинейном chart/activation. До изменения
параметров сравниваем frozen best при mean и sampled upper,без обучения.

Read-only best57344:mean policy dev6/8,RMSE1,223 мм,signed bias−0,994 мм.
Три sampled прогона с фиксированными evaluation seeds81000/81001/81002 дали
6/8,4/8,6/8;RMSE1,094/1,261/0,965 мм,bias−0,026/+0,174/+0,127 мм.
Это не обучение на разных seeds:weights до/после совпали. Артефакт:
`runs/calm_staged_upper/exploration_audit.json`. Измерение поддерживает
training/evaluation mismatch,но не устанавливает его единственной причиной.

`position_focused` от best57344 сохраняет LR5e−5,reward/physics/chart/optimizer,
меняет только mean-preserving Beta concentration1→9. Sample/log_prob/entropy/KL
используют одно новое распределение;команды после выборки не корректируются.
Начальное mean execution прежнее;дальнейшее обучение проверяет,поможет ли
меньший разброс убрать bias и освоить весь stage0. Исторические рекорды
monitor и стоимость прошлых ветвей сохранены.

Ветвь `position_focused` завершилась на114688 (`train_development_plateau`),
57344 новых upper decisions. Best106496:6/8 train,7/8 development,
dev RMSE0,646 мм;last6/8+7/8,0,711 мм. Сужение распределения уменьшило
ошибку почти вдвое относительно best57344,но полного gate не дало.
Coordinate std≈0,045 вместо≈0,13. Некоторые PPO rollouts принимают лишь
2–22 из80 minibatches из-за KL guard;частичная остановка не включает
автоматический LR backoff,который предназначен для0 принятых обновлений.
Низкая explained variance критика сама по себе не доказывает большой
абсолютной ошибки value. Следующая проверяемая гипотеза — меньший LR1e−5
при тех же concentration9,reward,physics и chart. Parent:focused/best106496;
выход:`position_focused_lr`,минимум32768 новых решений до объявления плато.

## Физическая выполнимость stage0

Read-only `scripts/probe_calm_staged_feasibility.py` использует тот же frozen
lower/chart. Простая причинная формула в координатах code:
`equivalent=q_ref+0.7*v_ref+(q_ref-q)-0.2*v`,затем обратная интерполяция
измеренного train chart. Это диагностический алгоритм,не обученный upper и
не источник учительских действий для PPO. Физическое состояние во время
движения не подменяется.

Результат:все8/8 position-задач в train и development;на полных14 случаях
8/14 оба,6 motion задач не пройдены. Всего28 эпизодов,8400 lower commands,
21,24 с,0 physical failures,lower неизменен. Для трудных cross-steps
train доля в допуске97,39%/95,65%,dev100%/99,13%. Значит,полный stage0
доступен через выбранный chart;неуспех PPO не объясняется невозможностью
этих перемещений. Неудача одного untuned регулятора на motion не доказывает
невозможности motion. В probe сохранена базовая velocity reward0,4 м/с,
поэтому его reward нельзя сравнивать с PPO0,02;физический gate q/v одинаков.
Артефакты:`runs/calm_staged_upper/feasibility/`.

## Меньший LR и временная атрибуция

`position_focused_lr`:LR1e−5 от best106496,concentration9,остальное прежнее.
Ветвь завершена139264 после32768 новых решений,794,42 с,
`train_development_plateau`. Best122880:7/8 train и development,
dev RMSE0,624 мм. Last6/8 оба,0,904 мм.
При меньшем LR все80 minibatches последних rollouts принимались,но полный
gate не достигнут:недостаток принятых обновлений не является единственной
причиной. Остался большой step вниз;hold-задачи у best пройдены.

Следующая однопараметрическая проба `position_lambda1` от best122880:
GAE lambda0,95→1,при тех же LR1e−5/concentration9/reward/rollout/physics.
Мотивация — проверить временную атрибуцию и зависимость advantage от
промежуточных оценок критика;это не backprop через MuJoCo.
Максимум65536 дополнительных решений,минимум32768 до вывода о застое.
В каждой ветви actual discarded transitions учитываются отдельно от
`num_timesteps` выбранной lineage. Нижний/E/predictor не обновляются.

`position_lambda1` завершён155648,32768 новых решений,1004,46 с,
`train_development_plateau`. Нового best нет;сохранён parent122880
(7/8 train/dev,0,624 мм),last6/8 оба,dev0,813 мм. Последние rollouts
принимают80/80 minibatches. Увеличение lambda само по себе не устранило
оставшийся медленный step. После остановки выполняется read-only
`scripts/audit_calm_staged_upper_reward.py`:сравнение физических PPO/witness
траекторий с исходным velocity scale0,02 и прежним position-stage scale0,4.
Это проверка ранжирования награды,не учительское обучение и не новый test.

Аудит completed:в обоих не пройденных PPO cross-steps успешный witness
имеет **больший** discounted task return. Train8,5247→8,6520,
dev8,6618→8,7837 при scale0,02. При scale0,4 разница растёт:
train8,5948→8,7645,dev8,7129→8,8745. Включены position/velocity/effort
и изменения native muscle commands;первый change term пропущен у обоих,
максимальная неопределённость разницы0,0002,намного меньше результата.
Discount0,99 на20 мс по полным6 с. Это counterfactual rescoring фиксированных
траекторий;обучения или test-tuning не было. Lower и upper hashes неизменны.
Артефакт:`runs/calm_staged_upper/reward_audit/`,включая реальные PPO traces.

Вывод ограниченный:награда не предпочитает наблюдаемый медленный провал
успешному witness. Сильный velocity term уменьшает contrast на≈25%,но
не переворачивает ranking. Это не доказательство оптимальности формулы
или корректности каждого advantage.

`position_velocity` — следующая однопараметрическая проверка от best122880:
velocity scale0,02→0,4 м/с,как в успешной старой position-stage линии.
LR1e−5/concentration9/lambda0,95/rollout1024 и физический gate прежние.
Смена objective явно сбрасывает monitor награды,weights/optimizer/value
statistics перенесены. Минимум32768 новых решений до плато.
Это curriculum гипотеза для ступенчатых целей с v_ref=0 во время перехода,
не решение о слабом velocity reward для слежения за траекториями.

`position_velocity` completed155648,32768 новых решений,1012,37 с,
`train_development_plateau`. Best остаётся начальным122880,7/8 оба,
dev0,624 мм;last6/8 оба,0,892 мм. Ослабление velocity term не помогло
в этом продолжении. Оно не заменяет исходную выбранную награду0,02.

## Амплитуда исследования в трудном переходе

Из сохранённых traces восстановлена coordinate верхнего (inverse chart,
1001 точка,точность до0,001). За первую секунду после команды спуска
PPO выбирает среднее coordinate≈0,287 train/0,319 dev;успешный witness
≈0,013/0,086,включая0. Нельзя заключать,что крайние команды необходимы:
это один измеренный успешный способ.

Отдельный `scripts/audit_calm_staged_upper_exploration.py` измерил точные
Beta CDF в состояниях,посещаемых mean policy,без обучения. На интервале
0,4–1,4 с средняя вероятность одной команды coordinate<0,1:
9,82e−9 train,4,84e−11 dev;для<0,2 —1,50%/0,150%.
Conditional std≈0,039/0,041. Артефакт:`runs/calm_staged_upper/action_probability/`.
Это не вероятность полной альтернативной траектории:после другой команды
состояния изменятся. Данные поддерживают гипотезу,что глобальное сужение
шума закрепило умеренный спуск,хотя помогло точности удержания.

Следующая проверка — условное исследование через
`myo.compact_state_exploration.StateFocusedCompactPolicy`:
при |q−q_ref|≤2 мм concentration9,при≥4 мм concentration1,
между ними линейная интерполяция. Используются только текущие q/ref;
среднее не меняется,команда после sampling не исправляется. Все пути
forward/get_distribution/evaluate_actions используют одну conditional Beta,
включая exact KL и entropy. Policy source/settings сохранены в checkpoint;
исторические runtime/trainers не менялись. Новый тест проверяет реальный
PPO update и exact resume после этой миграции,а также совпадение rollout
и PPO log_prob. LR1e−5,reward0,02/lambda0,95 и физический gate сохраняются.

После focused test1 passed и полного267 passed,1 skipped (412,32 с)
best122880 мигрирован в `runs/calm_staged_upper/state_initial.zip`.
`prepare_calm_state_exploration.py` сохранил weights/optimizer/native/RNG,
добавил parent SHA/settings/source identity. Запущен прежний velocity trainer:
`--resume runs/calm_staged_upper/state_initial.zip --stage 0 --learning-rate 0.00001 --max-steps 65536 --minimum-steps 32768 --rollout-steps 1024 --gae-lambda 0.95 --velocity-scale 0.02 --output runs/calm_staged_upper/position_state`.
Глобальный `--concentration` намеренно не передаётся:он заменил бы новый
policy class историческим constant-temperature классом. Один тяжёлый
процесс,прежний низкоприоритетный CPU prefix. Лог:
`runs/calm_staged_upper_position_state.log`.

`position_state` завершён155648,32768 новых upper decisions,1021,57 с,
`train_development_plateau`. Last6/8 train,7/8 development,0,811 мм;
best остался начальным122880 (mean-policy7/8 оба,0,624 мм).
Условное расширение само по себе не улучшило точность за этот бюджет.
Все80 minibatches принимаются,средний rollout std≈0,053 вместо≈0,045.
Гипотеза о недостаточной амплитуде исследования поддержана CDF-аудитом,
но успешность её исправления в обучении не подтверждена.

Адресная проверка LR при **том же** conditional exploration:
`position_state_lr` от того же `state_initial.zip`122880,только LR1e−5→5e−5.
Это LR закрепления,который ранее улучшал upper,не новый произвольный sweep.
Reward0,02/lambda0,95/rollout1024/conditional thresholds/frozen lower прежние;
минимум32768 новых решений. Начальное качество и optimizer такие же,
как у предыдущей ветви,а не её регрессировавший last.

`position_state_lr` завершён157696 после34816 новых решений,1080,07 с,
`train_development_plateau`. На149504 появился train-рекорд:RMSE0,729 мм
против0,747 мм у parent,dev0,647 мм;7/8 оба. Он сохранён отдельно как
`train_record149504.zip` с проверкой ZIP SHA/metadata. Затем четыре проверки
не дали нового независимого рекорда. Last7/8 оба,RMSE train0,724/dev0,650 мм;
development-best остаётся parent0,624 мм. При LR5e−5 часть rollouts снова
принимает лишь11–18 из80 updates по KL. Полного gate не было.

## Завершающие проверки

`scripts/audit_calm_staged_upper_discovery.py` сравнивает original best и
`state_initial.zip` при **одинаковых learned weights**,но разном исследовании.
По8 frozen sampled episodes на train/dev трудном спуске,seeds9000–9007:
constant0/8+0/8,conditional0/8+0/8. Всего32 эпизода,0 training updates,
hashes неизменны. Constant доля в допуске68,70–77,83% train/74,35–82,17% dev;
conditional56,96–75,65%/66,09–77,39%. Это не training seed selection и
не доказательство отсутствия удачных случаев в ранее собранных rollouts.
В данной небольшой диагностической выборке полный успешный спуск не найден.
Артефакты:`runs/calm_staged_upper/discovery/`.

Headless smoke выбранного best:
`scripts/demo_calm_compact.py --controller runs/calm_staged_upper/position_focused_lr/best.zip --seconds 12 --mode hold`
с прежним CPU prefix.600 native commands,0 physical failures,0 restarts,
позиционный RMSE1,211 мм для hold0. Лог:`runs/calm_staged_upper_demo_smoke.log`.
Это проверка запуска и одного удержания,не новый full gate и не проверка GUI.

Для ручного просмотра partial policy (все обучающие процессы завершены):

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/demo_calm_compact.py \
  --controller runs/calm_staged_upper/position_focused_lr/best.zip --view
```

Вверх/вниз меняют цель на1 мм,диапазон±6 мм. Motion-кнопки существуют в
старом viewer,но эта новая policy ещё не обучалась новым motion-задачам.
Сравнение проблемных q/v trajectories хранится в `ppo_traces.npz` из
`runs/calm_staged_upper/reward_audit/` и `traces.npz` из `feasibility/`.

Дополнительная [проверка обнаружения большого спуска](calm-upper-discovery.md):
256 sampled эпизодов не дали полного успеха. Однако координата0,1 на1 с
с возвратом управления прежней сети даёт90,9%/100% в допуске на train/dev.
Нижний способен выполнить движение;гипотеза — недостаток длительных
согласованных проб. Эти вмешательства не являются новым обучением.

Следующий исследовательский шаг — связное во времени исследование и запись действий/returns/advantages
именно на переходных режимах и проверить чувствительность policy к ошибке
положения/скорости и баланс transient/hold samples. Это пока гипотезы,
а не выполненные исправления. Утверждать недостаточность ёмкости сети,
необходимость другой иерархии или неисправность D по этим данным нельзя.
На текущем этапе новый upper остаётся partial;серия остановлена по застою.

25 ноября выполнен [опыт со связными пробами выбора навыков](calm-temporal-exploration.md).
Frozen successes19/64+24/64 против1/64+2/64 у iid той же амплитуды;
в matched PPO20/68 против1/68 успешных train-спусков. Однако после32768
новых решений в каждой ветви базовая политика без проб не улучшилась.
Исходный best7/8 оба сохранён,все новые jobs завершены. Таким образом,
отсутствие удачных эпизодов уже не объясняет весь неуспех закрепления.
