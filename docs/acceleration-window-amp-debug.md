# Диагностика ACC-WIN03: D → reward → advantage → веса

Последующее исследование [геометрии D и VDB](acceleration-discriminator-geometry-audit.md)
проверило численный pipeline, D-only regularization и согласованность positive
окон с continuous physics. AWA01–05 ниже сохранены как завершённый аудит;
новое исследование не возобновляет их PPO и не меняет исходные weights.

**ACC-WIN03-DEBUG-01 v1.0, 6 декабря2026. Run AWA01.**
База: [PPO-MUSCLE-1.0](training-protocol.md);
parent: завершённый [ACC-WINDOW-03 v1.0](acceleration-window-amp-protocol.md).
Протокол зафиксирован до диагностического запуска. Основное обучение
не возобновляем; source-pinned runtime/runner и исходные checkpoints сохраняем.

**Диагностика AWA01–05 завершена.** Найдены поддерживаемые самой policy
колебания из actual training states, плохая калибровка V и слабое различение
физических улучшений наградой D. Это не ошибка пересчёта GAE/log_prob.
Подробные [результаты и ограничения](#результаты-awa0105) ниже; нового
рабочего lower или исправленного полного training run ещё нет.

## Вопрос и гипотезы

Нужно разделить четыре возможных препятствия, а не одновременно менять
формулу, LR и шум:

| Гипотеза | Проверка | Что позволит заключить |
|---|---|---|
| H1: D не ранжирует физически близкие движения | Один frozen D оценивает реально исполненные gain-варианты того же native witness | Геометрия score относительно физического отклонения; классификация real/fake сама по себе недостаточна |
| H2: clipping AMP теряет имеющееся в score различие | Сравнить rank/ties raw D и AMP на одних окнах | Отделить потерю в отображении reward от исходной ошибки D |
| H3: умеренный V всё ещё искажает advantage | Реальный on-policy rollout, точный replay GAE, observed return с длинным продолжением, разложение GAE и actor gradients | Измерить масштаб и направление влияния V; это не объявляет каждый знак GAE верным/неверным |
| H4: PPO не закрепляет локально полезные действия | Native PPO на копии одного зафиксированного rollout; физические вилки отдельных команд до update и likelihood до/после | Проверить фактическое изменение весов и вероятностей, отдельно от качества reward |

Это диагностика завершённого опыта, не новый кандидат успешного lower.
Физика, actor inputs, action mapping, rewards среды, D/actor architectures,
frozen predictor, gamma/lambda, optimizer, LR/k каждого parent не меняются.
Никакого q/v target и фазы в обучение не добавляем. Future outcomes —только
диагностические labels, не дополнительные входы actor/critic/D.

## A. Физические контроли D без updates

Строго загружаем ready, discovery_end, best, consolidation_end,
acquisition_end, refinement_end и last ACC-WIN03.
Во всех используем именно frozen reward D/E; live D не подменяет источник
собранной награды. Положительные11 окон сравниваем с:

- 12 реальными воспроизведениями native command waveform с gain
  `0/.25/.5/.75/.9/.95/1/1.05/1.1/1.25/1.5/2` относительно equilibrium.
  Меняется только амплитуда отклонения мышечной команды; q/v не задаём.
- 10 прежними архивными physical controls: exact, delays40/80/120мс,
  command stretches1,25/1,5/2, equilibrium, прежние best/last mean.
  Архив воспроизводим той же физикой, сверяем velocities.

Отдельно оцениваем aligned11 окон на интервалах reference и весь rollout;
без фазового входа D. Показываем raw score, AMP reward, долю нулей,
nearest-window physical error, pair ranking с ties=0,5. Для gain-пар
исключаем различия physical error≤1e−10. Нормировки не переобучаем.

## B. Реальные переходы и веса

Для best и last: из сохранённого физического состояния/FIFO собираем
1024 on-policy команды плюс2048 дополнительных sampled future commands.
Weights, frozen D/E и optimizer при сборе неизменны. Восстанавливаем
SB3 GAE независимо, проверяем environment/buffer/batched D reward.
Показываем V против observed discounted return, std reward/V составляющих
GAE, centered rankings и actor-gradient cosines. MC с постоянным baseline
и физическая nearest-window cost используются только как диагностика;
они не объявляются идеальной advantage или новой обучающей наградой.

Для last дополнительно4 independent sampled continuations по2048 команд
из одного actual training state, seeds9101…9104. Остаток discounted return
ограничен `[-1000*gamma**T, 100*gamma**T]`; failure обрывает continuation.
Это оценка при frozen D, не обещание stationarity будущих D fits.

На восьми состояниях rollout (индексы64/192/320/448/576/704/832/960)
ветвим первую sampled команду: исходная и ±1 policy std отдельно для
каждой мышцы, clipping в [1e−10,1−1e−10] для конечного Beta log_prob.
Последующие39 команд одинаковы
между ветками и взяты из исходного rollout. Сравниваем discounted D-return
и nearest-window physical cost с общей причинной историей. Это controlled
physical continuation, не вмешательство в PPO sampling/log_prob.

Затем на отдельной копии parent выполняем **ровно один native PPO round**
на том же1024-step buffer: до80 minibatches, штатный exact KL/rollback.
Переносим настоящие advantages/returns/log_probs, не нулевые placeholders.
Измеряем изменение weights, likelihood веток и долю правильного предпочтения
по обоим критериям. D/E награды не обновляются. Это local-update audit,
не продолжение motor study и не проверка сходимости. Дополнительные PPO/D
опыты требуют следующей записи протокола до запуска.

## Отличия от default, ресурсы и воспроизводимость

От default меняется назначение и бюджет: bounded diagnostics вместо
долгого обучения/plateau; 2 native PPO rounds суммарно≤160 minibatches,
**0 D updates**. Исходные LR/k и все правила native update сохраняются.
Новых успешных acceptance gates нет. Одна тяжёлая задача CPU12/nice19,
idle I/O, Torch/BLAS threads1. Generated trajectories/weights ignored.
Сохраняем parent ZIP/sidecar/source hashes, версии среды, RNG и полный
resolved plan; проверяем неизменность parent файлов после диагностики.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_window_amp \
  --output runs/acceleration_window_debug/AWA01
```

## Журнал

| Дата / версия | Событие | Статус |
|---|---|---|
| 2026-12-06 /1.0 | План A/B зафиксирован до запуска | Подготовка отдельного diagnostic script; новые runtime/runner не меняются |
| 2026-12-06 /1.0 | Проверка offline PPO buffer | 1 passed за1,38с; настоящие advantages/returns и float64 actions сохранены |
| 2026-12-06 /1.0, AWA01 | Запуск диагностики | Frozen панели D, затем actual on-policy transitions/physical forks/native update и calibration; один CPU |
| 2026-12-06 /1.0, AWA01 | Завершено | Exit0 за72,81с; parent/source hashes неизменны, 0 D updates. Native local updates приняты10/80 у best и80/80 у last. Calibration last: V0,145502 против observed0,004766±0,001321 |

## Расширение v1.1: шум при заведомо правильном среднем

Зафиксировано6 декабря2026 **после** AWA01, **до** AWA02. Новый вопрос H5:
мешает ли временная структура исследования получать награду даже при
идеальном среднем управлении? Первые результаты AWA01: on-policy D≈−1,
std ускорений существенно важнее, чем демонстрация правильного noiseless
среднего. Это гипотеза, проверяемая AWA02, не готовый диагноз.

Только read-only physics/D, 0 PPO/0 D updates. Parents ready(k1),
consolidation_end(k81), acquisition_end(k729), last(k81). Native witness
из30 команд —заведомо выполнимое noiseless среднее. На его причинных
наблюдениях вычисляем действующую суммарную Beta concentration каждого
parent. В диагностическом распределении меняем mean на witness command,
concentration сохраняем. Учителю не передаём управление в motor training.

Сравниваем независимый noise и Gaussian-copula noise с correlation time
100/200мс. В каждой точке **одинаковы Beta marginal mean/concentration**:
стационарный normal AR(1) с rho=exp(−dt/tau), normal CDF, Beta inverse CDF.
Распределение задано только для open-loop физического контроля; не используем
product Beta log_prob для PPO на коррелированных данных. Это не реализация
нового exploration policy и не способ незаметно исправлять sampled actions.

Seeds9201…9208 общие; на каждом seed одинаковые normal innovations для
трёх tau. Сохраняем полные команды/ускорения, оцениваем aligned11 окон,
AMP reward, нулевую долю, physical error, acceleration RMS и action increments.
Noiseless witness проверяем отдельно. Marginals равны теоретически;
малый конечный набор не обязан иметь побитно равные выборочные mean/std.
Physics/control/delay/reward/входы и D/E родителей неизменны.

Это однофакторный контроль временной связности при заданных marginals,
не A/B итогового PPO и не доказательство достаточности коррелированного шума.
При failure фиксируем его и не объявляем неполное окно хорошим исполнением.
Run AWA02, отдельный script/manifest/source snapshots, CPU12/nice19/threads1.

Команда: тот же resource prefix, затем
`.venv/bin/python3 -m scripts.audit_acceleration_window_amp_noise --output runs/acceleration_window_debug/AWA02`.

AWA02 завершён: exit0,8,27с, 0 PPO/0 D updates, source/parent hashes прежние.
Noiseless witness reward≈1 у всех parents. При независимом шуме правильное
среднее даёт reward0,3502 у consolidation(k81),0,9713 у acquisition(k729),
0,5237 у last(k81). Связность не улучшает reward последовательно. H5 в сильной
форме «правильное среднее не может получить reward из-за шума» не подтверждена.

## Расширение v1.2: разделить credit assignment, baseline и reward

Зафиксировано6 декабря2026 **до** AWA03. AWA01/02 завершены, их scripts и
артефакты не переписываем. На исходных best/last и уже собранных AWA01 buffers
выполняем четыре локальных native PPO rounds:

| Arm | Actor advantage labels | Причинное отличие от предыдущей строки |
|---|---|---|
| native | Прежний GAE | Контроль; должен точно повторить native audit AWA01 |
| mc_value | Observed D-return − прежний V(s) | Только временной estimator: полный return вместо GAE/bootstrap |
| mc_constant | Observed D-return − константа | Только baseline; константа уйдёт при штатной batch normalization |
| physical_mc | Observed discounted negative nearest-window error − константа | Только reward labels относительно mc_constant; диагностический физический ориентир |

Во всех arms **critic targets остаются прежними native returns**, чтобы
не смешать изменение actor labels с другим fitting критика. Observations,
actions/log_probs, RMSprop states, LR/k, 10 epochs/batch128, native value
normalization и shared gradient clipping/KL guard одинаковы. Порядок minibatches
seed16000, как AWA01. Каждая копия начинает с parent, максимум80 updates;
итого8 rounds≤640 updates,0 D updates. Это не новое обучение до плато и не
новая награда среды. Physical labels не выдаются за универсальное решение.

До/после —closed-loop physics по1,2с из восьми сохранённых **actual training**
states/FIFO/history. Mean и sampled seeds9301…9304 отдельно. Фиксируем
physical window M/nearest cost/coverage, D-return и failures. Цели q/v
отсутствуют. Сравнение по общим initial states/seeds;80 пар вилок AWA01 и
несколько sampled futures не являются независимыми80 успешными/провальными
эпизодами. Показываем величины изменений, не только число побед.

Дополнительно измеряем variation state-conditioned means, sampled residuals
и ускорений AWA01. Это проверит, не объясняется ли большой разброс уже
самой обратной связью policy, а не только выходным noise.

Run AWA03, отдельный script/manifest/source snapshots, CPU12/nice19/threads1.
Entry point `python3 -m scripts.audit_acceleration_window_amp_advantage`.
Полноценный motor run после этой диагностики автоматически не запускается.

AWA03 завершён: exit0 за118,95с; native controls точно повторили AWA01.
Суммарно519 accepted updates на копиях,0 D updates. Старые файлы/данные прежние.
У best mean physical cost: native+0,30%, MC−V+1,77%, MC constant−1,24%,
physical MC−7,56%. У last: −1,51%/−1,47%/−1,59%/−5,43% соответственно.
Это local-update эффекты, не полученная сходимость нового motor policy.

## Расширение v1.3: источник колебаний

Зафиксировано6 декабря2026 **до** AWA04. AWA03 показал RMS ускорений≈3,87
у mean policy из actual best training states при reference RMS0,232.
Пока нельзя отличить поддерживаемые policy колебания от затухания энергии
упругой системы. Проверяем из тех же восьми snapshots best/last:

1. Замкнутая deterministic mean policy без noise.
2. Постоянная первая mean команда этой policy.
3. Постоянная equilibrium команда native witness.

Только физика/D, 0 PPO/0 D updates; каждый контроль2с/100 команд,
RMS a/v отдельно на первых/последних500мс. Исходные q/v, мышцы/FIFO/history
одинаковы, сил/скоростей/поз не исправляем. Delay и activation действуют
обычным образом. Меняется только наличие обратной связи команд во времени;
второй контроль сохраняет также первую команду. Это диагностическое
выключение feedback, не новый рабочий контроллер и не подмена muscle law.
Run AWA04, отдельные script/manifest, CPU12/nice19/threads1.

AWA04 завершён: exit0,14,90с, 0 PPO/0 D updates. Во всех восьми states
обоих parents постоянная первая команда даёт затухание, mean feedback
поддерживает колебания; snapshots/источники/сети сохранены.

## Расширение v1.4: возникновение режима по сохранённой линии

Зафиксировано6 декабря2026 до AWA05, после завершения AWA01–04. Один фактор —
policy weights разных stages. Из одинаковых actual best snapshots
64/320/576/832 исполняем2с mean control: ready, discovery_end, best,
consolidation_end, acquisition_end, refinement_end, last. 0 PPO/0 D updates.
Сравниваем RMS ускорения последних500мс. D reward при этом не используется.
Дополнительно autodiff чувствительность mean commands к15 измеренным
ускорениям в initial snapshot, с переводом derivative в физические м/с².
Это локальный Jacobian, не доказательство глобальной устойчивости.
Script/manifest AWA05 отдельные, CPU12/nice19/threads1; параметры main run
не меняем. Контроль должен отличить исходную чувствительность сети от
возникшего при обучении усиления feedback.

AWA05 завершён: exit0,10,50с, 0 PPO/0 D updates. Initial ready гасит те же
возмущения; discovery_end RMS0,0333, best57344 RMS3,7451. На доступных
checkpoints переход к большим самоподдерживаемым колебаниям локализован
между32768 и57344. Точный minibatch возникновения не сохранён.

## Результаты AWA01–05

### 1. Контроль из покоя скрывал поведение внутри training episode

Mean M≈0,959 исходного опыта измерен из q=v=0. В непрерывной training
episode политика посещала другие состояния. Из восьми таких snapshots
**без action noise**, при прежних FIFO/мышцах, она продолжает колебаться.

| Управление из одного и того же состояния | Best: RMS a в последние500мс | Last: RMS a в последние500мс |
|---|---:|---:|
| Deterministic mean policy | 3,7980 м/с² | 2,8334 м/с² |
| Удерживать её первую команду | 0,003692 м/с² | 0,004595 м/с² |
| Удерживать equilibrium command | 0,002480 м/с² | 0,002828 м/с² |

Каждая цифра —среднее по8 исходным states за2с прогона. Reference RMS0,2320
м/с². Failure0. Команды проходят обычные40мс задержки и activation dynamics.
Следовательно, большие колебания в этих проверках поддерживает изменяющаяся
обратная связь policy, а не только медленное затухание упругой механики.
Постоянные команды здесь —диагностическая абляция, не выполнение навыка.

В on-policy данных std средних команд верхней мышцы0,0660 у best и0,0464
у last, при conditional noise std0,0114/0,0121. RMS ускорений3,922/2,726.
Значительная часть колебания команд уже находится в mean feedback.
Просто выключить sampling noise после попадания в такой режим недостаточно.
Эти дополнительные starts не меняют приёмку ACC-WIN03 задним числом.

На четырёх одинаковых initial snapshots сравнили также веса всех сохранённых
стадий. Архитектура/входы/физика одинаковы; меняется только policy:

| Policy checkpoint | Шаг | Mean RMS a последних500мс | Локальная норма d(command)/d(a_history), в физических единицах |
|---|---:|---:|---:|
| Ready, initial actor | 0 | 0,00228 | 0,00179 |
| Discovery end | 32768 | 0,03327 | 0,01584 |
| Best | 57344 | 3,74505 | 0,02146 |
| Consolidation end | 65536 | 3,75160 | 0,02237 |
| Acquisition end | 98304 | 3,52461 | 0,02201 |
| Refinement end | 131072 | 3,08054 | 0,02195 |
| Last | 139264 | 2,97806 | 0,02216 |

Значит, в этих состояниях исходная сеть не имела такого режима: его
поддерживают изменённые обучением веса. На доступных checkpoints он появляется
в consolidation, между32768 и57344, хотя M из покоя в этот период улучшался.
Чувствительность к истории выросла примерно в12 раз относительно initial.
При фиксированных weights изменение k само по себе не меняет mean Beta;
в этих прогонах action sampling выключен.
Одна норма Jacobian не задаёт универсального порога неустойчивости: важны
направления, временные веса и остальные feedback inputs. Точный источник
в конкретном minibatch этим сравнением не установлен.

![Mean feedback против тех же зафиксированных команд](../runs/acceleration_window_debug/AWA01/analysis/feedback.png)

### 2. V меньше по масштабу, но всё ещё плохо откалиброван

Из одного actual last state предсказано **V0,145502**, четыре независимых
2048-command futures дают0,005929/0,002534/0,005112/0,005488.
Mean0,004766, std0,001321. Неучтённый tail ограничен
[−1,15e−6,+1,15e−7]; короткий горизонт не объясняет разницу. Это4 samples
одного состояния, не точное математическое ожидание по всем futures.

| Frozen 1024-step rollout | Mean V | Mean observed MC target | MC RMSE V |
|---|---:|---:|---:|
| Best | 0,255585 | 0,015008 | 0,267174 |
| Last | 0,082566 | 0,191827 | 0,404258 |

В других states возможна и недооценка: нельзя описывать проблему только
единым завышенным offset. MC targets здесь получены из одной реальной
sampled траектории с2048 дополнительными будущими шагами и содержат шум.

Независимый пересчёт GAE совпал с SB3. Для чистого линейного разложения
`GAE(r,V)=GAE(r,0)+GAE(0,V)` получены:

| Std компоненты | Best | Last |
|---|---:|---:|
| Native GAE | 0,116749 | 0,107045 |
| Только reward | 0,000590 | 0,017971 |
| Только V | 0,116764 | 0,105509 |

Вклад V по std больше reward-компоненты примерно в198/5,87 раза. Само
доминирование V не доказывает неверной advantage; важны калибровка и
контроль реальных updates ниже. Прежняя `dataflow.json:value_component_std`
вычитала centered reward-компоненту и включала также постоянную reward
часть; чистое разложение сохранено отдельно как `analysis/gae_decomposition.json`.
Различие знаков centered advantage не выдаём за процент неверных действий.

### 3. D распознаёт эталон, но награда ненадёжна в посещаемой области

Noiseless native replay точен и получает reward≈1. На gain-панели
last D правильно ранжирует55/66 raw-score пар, AMP56/66. Главные инверсии
не появились только из-за clipping: исходный score уже неоднозначен.

| Gain физически исполненного waveform | Mean nearest error, aligned11 | Mean D score | Mean AMP reward |
|---|---:|---:|---:|
| 0, неподвижность | 1,228160 | −1,000070 | 0 |
| 0,5 | 0,353164 | 0,113191 | 0,802950 |
| 0,9 | 0,014209 | 0,927932 | 0,998644 |
| 1, точный witness | ≈0 | 1,000255 | ≈1 |
| 1,5 | 0,358351 | 0,905127 | 0,997503 |
| 2 | 1,444011 | 0,666372 | 0,970176 |

Удвоенный waveform хуже неподвижности **по принятой acceleration distance**,
но почти максимален по reward. Это не утверждение, что всякое более сильное
движение неестественно; D не реализует требуемый здесь порядок ошибок.

В actual on-policy данных mean D≈−1, reward mean0,000151/0,000309,
нулевых61,33%/74,41%. На fixed40-command forks из восьми states D-return
правильно упорядочил36/80 пар best и35/80 last относительно discounted
nearest physical error. Это80 зависимых пар из8 states, не80 независимых
проверок качества и не универсальная оценка policy gradient.

Вилки изменённой первой команды впервые отличаются по ускорению на интервале
40–60мс, как и требует transport delay. Actor weights действительно меняются:
native accepted10/80 у best и80/80 у last. Ни missing backprop, ни скрытое
прямое управление ускорением для объяснения результата не требуются.

### 4. Что изменилось после одного контролируемого PPO round

Одинаковые parent/data/minibatches, прежние critic targets/optimizer/LR/k;
меняются только actor advantage labels по таблице v1.2. После update —
closed-loop1,2с из8 actual states; sampled дополнительно4 seeds на state.
Ниже среднее относительное изменение **nearest physical cost**; минус лучше:

| Actor labels | Best mean / sampled | Last mean / sampled | Accepted updates best/last |
|---|---:|---:|---:|
| Native D+GAE | +0,30% /+0,26% | −1,51% /−1,86% | 10/80 |
| D MC−V | +1,77% /+1,74% | −1,47% /−1,37% | 80/80 |
| D MC−constant | −1,24% /−1,25% | −1,59% /−1,41% | 80/80 |
| Physical MC−constant | −7,56% /−7,49% | −5,43% /−5,18% | 29/80 |

На best замена baseline при том же MC-return изменила ухудшение8/8 states
на улучшение8/8. На last сравнимой явной выгоды нет. Поэтому «убрать
критика —и всё решится» не подтверждено. Простая замена GAE на более
длинный return с тем же V также не является найденным исправлением.

Замена только reward labels при MC/constant baseline дала более сильное
улучшение обоих parents. Это локальное свидетельство недостатка D-сигнала,
а не готовая замена D на универсальную формулу. Physical cost односторонняя,
не равна полному symmetric M/coverage и тоже допускает неполное покрытие
движений. Даже после неё M из этих сложных states остаётся большим:
mean163,03 у best и86,63 у last. Нового успешного lower здесь нет.

![PPO: causal controls advantage и reward](../runs/acceleration_window_debug/AWA01/analysis/advantage_controls.png)

### 5. Action noise не делает правильное среднее недостижимым

При заведомо правильном физическом mean waveform и matched Beta marginals:

| Frozen parent | k | Независимый noise: mean reward | Correlation200мс: mean reward |
|---|---:|---:|---:|
| Ready | 1 | 0,1490 | 0,1180 |
| Consolidation end | 81 | 0,3502 | 0,4353 |
| Acquisition end | 729 | 0,9713 | 0,9501 |
| Last | 81 | 0,5237 | 0,4817 |

По8 seeds/вариант, failures0. Strong hypothesis «даже правильное среднее
не может получить reward с нашим noise» отвергнута для проверенного k729.
Корреляция не улучшает reward последовательно. Это не исследование
вероятности **найти** правильное среднее с нуля: идеальный waveform здесь
задан как диагностический контроль. В PPO коррелированные команды не подавались.

![D, calibration, GAE и идеальное среднее под noise](../runs/acceleration_window_debug/AWA01/analysis/diagnosis.png)

### Вывод и следующий отдельный фактор

Наблюдаем сочетание самоподдерживаемой неправильной обратной связи, почти
плоской D reward в её области и неточной value baseline. Эти результаты
объясняют, почему продолжение прежнего run само по себе малообещающе.
Появление режима локализовано между32768 и57344 на доступных checkpoints;
точный update и вклад каждого предыдущего training round не восстановлены.
Единственную первопричину всей истории не объявляем.

Следующий приоритет —отдельно проверить более сглаженную/регуляризованную
оценку D **на тех же физических примерах и forks**, сохранив PPO и AMP mapping.
Критерий полезности —не только real-vs-equilibrium QA, но и направление
реального policy update. Калибровка/раздельное fitting критика требует
другого изолированного опыта. Обе правки одновременно сейчас не внедрены.
В следующих runs полезно журналировать mean behavior из фактических train
states; это предложение диагностики, не тайное ужесточение старой приёмки.

### Воспроизводимость

AWA01/02/03/04/05 завершены с exit0 за72,81/8,27/118,95/14,90/10,50с. 0 D updates
во всей диагностике. AWA01:90 accepted local PPO updates; AWA03:519 на
отдельных копиях, включая точный replay native controls. Это не motor
experience, добавленный в ACC-WIN03. Его ZIP/sidecar/counters неизменны.
Новых параметров production physics/timing/observation/reward не вводили.
Все source/protocol snapshots и parent/data hashes сохранены отдельно.

Scalar/batched reward error≤3,58e−7, независимый GAE replay точен с учётом
float32 buffer; переход на64бит не меняет centered signs. Actual Beta ratio
error3,64e−12. Physical archive replay error<1e−9. Inverse Beta CDF в AWA02
проверена обратным CDF на каждой использованной команде. Новый regression
test защищает фактические advantages/returns offline buffer от замены нулями.
Команды/результаты проверок —в [validation](validation.md).

Ignored артефакты: `runs/acceleration_window_debug/AWA01…AWA05`;
полные JSON/NPZ/snapshots/логи и PNG/SVG с helper в `AWA01/analysis/`.
