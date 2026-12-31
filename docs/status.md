# Статус Linux-демо и обучения — 2026-12-24

24 декабря: [MS01, оценщик сходства S](motion-similarity-ranking-results.md).
Два matched seed: identity/family, fresh Siamese encoder + reconstruction,
49 152 updates, обе пары остановлены по dev plateau. Семейная разметка дала
100% отношений родства против 83–84% контроля; own identity 100% у обоих.
Physical order 509–514/518, primary family 37/39 против identity 38/39. Initial
уже 37/39: всё качество нельзя приписать обучению. При этом разница S
между fast_up и почти остановкой выросла с 0,10–0,20 до 0,66.
Новые motor/PPO updates — 0.
Wasserstein приостановлен, оценка естественности отложена; S как награда
среднего ещё не проверена. Полный эксперимент/ограничения — в отчёте.

23 декабря: [W01, matched LS/W D-only](five-discriminator-wasserstein-results.md).
Четыре ветви по 32 768, всего 131 072 новых обновлений D, stop comparison_budget;
PPO/E/actor/critic/lower не обучались. Fast_up slowdown: W — 37/39 у обоих parent,
LS — 21/39 и 31/39; порядок сырых оценок улучшается в 4/5 семейств. Масштаб W
не удержан native регуляризацией: replay std — 56–70 тыс., в основном
межкодовые различия. В fixed-code проверке up/down предпочитают fast_up/fast_down; hold/fast codes
предпочитают свои эталоны. Cross-code top1 оказался недостаточно обоснован
для W; исправление оценки зарегистрировано отдельно до его выполнения.
Готовой полной замены D нет; следующий вопрос — регуляризация условного критика.

23 декабря: [FD02: frozen D и постепенные искажения](five-discriminator-degradation-results.md).
Best/last D со своими E оценили65 180 общих окон.675 физических ветвей,
30 375 переходов,75 exact replays;0 optimizer updates. Плоскость reward
и обратный физический порядок fast_up подтверждены: при замедлении best
правильно различает20/39 пар,last18/39; остальные inverted/flat.
Raw D тоже ошибается, поэтому одной отмены clipping недостаточно.
При паузах/колебаниях порядок существенно лучше; не вся награда случайна.
Перенос q на±5мм не даёт обвала fast_up. Следующая гипотеза —matched
D-only noise, без одновременной сменыR1/mapping. Новое обучение не запущено.

22 декабря: [K5C01, продолжение среднего](five-skills-continuation-results.md).
Проверен новый protocol progress/noise/selection: четыре k81→k729 цикла,
stop motor_plateau524288 после двух failed cycles; +335872 решений.
Best237568: train14/15,dev9/10,test9/10,M25=0,195684; родитель22/25→23/25.
Новые main/test passes близки к границам; last20/25, fast_up0/5.
Индивидуальный прогресс действительно продлил обучение, но уточнение уже
проходящих навыков откладывало широкие пробы. Новый best получен ещё
до циклов; их польза для трудного навыка не подтверждена. Noisy143/160
против135/160 при разных k729/81. Проверены390 физических случаев,
15600 D rewards,10 exact replays. Parent/lower сохранены.

21 декабря: [аудит удержания от D до PPO](five-hold-reward-audit-results.md).
77 frozen физических ветвей и48 пар одиночных команд: существенный дрейф
можно уменьшить, D иTD-lambda это различают. Рекурсия GAE совпала точно
на8031 сохранённом элементе; в2 почти неподвижных случаях D неточно ранжирует
остаточную ошибку. Один отдельный native1024 раунд на диагностической копии
(80PPO/456D) немного улучшил все7 mean hold исполнений; parent/lower сохранены.
История основной линии: нафинальном probe hold M выросла0,0170→0,0494,
общая M снизилась0,2396→0,2218;выборbest скрыл регресс удержания.
Причинное отдельное сравнение noise k пока не проведено; длительный hold
по-прежнему не подтверждён.

21 декабря: уточнена интерпретация удержания K5S01. Формальные5/5 получены
при допуске3 мм/с и3 мм за0,9 с; остаточная скорость −0,13…−0,95 мм/с
сохраняется. Длительная стабилизация не подтверждена; прежняя формулировка
«удержание освоено» без этой оговорки была слишком сильной.
[Разбор](five-reference-start-results.md).

20 декабря: [пять навыков без синусоиды](five-skills-study-results.md).
Пять постоянных входов E, один код на identity для разных q. Frozen lower
5 мс, middle20 мс, полная физика прежняя. Absolute mapping остановлен по
D plateau118784; relative mapping —motor plateau139264, четыре навыка5/5.
Relative + reference initialization: motor plateau188416, train13/15,
dev9/10, test8/10, sampled135/160, M25=0,221751. Последняя rest-панель22/25:
hold/up/down/fast_down5/5, fast_up2/5. В подготовленном движении fast_up
тоже1/3, поэтому проблема не только в начале. Lower oracle35/35.
Полный репертуар/верхний контроллер не заявляются. Отдельные протоколы,
сравнение одинаковых бюджетов, графики и ограничения — в отчёте.

19 декабря: [Независимый MC-аудит критика KFD01](fixed-code-critic-mc-results.md):
8 состояний × 8 продолжений текущей k81 policy, 64000 решений, без bootstrap V;
физических отказов и optimizer updates 0. На шести естественных состояниях
V32,64…36,85 против MC15,79…57,83. Контрфактическая пара одинаковых
ощущений/физики даёт V36,19 для обоих, но MC28,30/50,21 при разных внешних
фазах эталона. Подтверждена скрытая неоднозначность награды по текущему входу;
единственная причинная роль критика в провале актора не доказана.

[Постоянный код с прямой q/v-наградой проверен](fixed-code-direct-results.md).
Fresh PPO с той же сетью/физикой/KRD01 initialization остановился по плато139264:
mean0/2,extra0/2,sampled0/32;best остался initial. Last M10=1,15973 против
0,88351 у D-контроля на том же бюджете. Сам C50 тоже ухудшился0,50194→0,68809.
Все10880 PPO updates приняты,клиппинг C50 ни разу не сработал. Замены D reward
недостаточно для автономной синусоиды;это не доказанный предел ёмкости сети.
[Протокол](fixed-code-direct-protocol.md),графики и проверки в отчёте.

[Один автономный навык с подготовленным D](fixed-cycle-ready-d-results.md)
проверен: fresh PPO завершилось по плато139264,цикл не выучен.
Best24576:mean0/2,extra0/2,sampled0/32;last также0/2,0/2,0/32.
D/R1=0,5 доучивался после каждого rollout и проходил stable QA;
на32768 неподвижный хвост получал reward≈0,050 вместо прежних≈0,81.
Это исправило тот контрпример,но не обеспечило освоение цикла.
Frozen lower и E сохранены,oracle lower4/4. [Протокол](fixed-cycle-ready-d-protocol.md).

[Подбор силы R1](fixed-cycle-r1-sweep-results.md) завершён:12 D-only runs,
R1=0/0,05/0,5/5,три sampling seeds при одних parent weights/Adam moments/data.
Выбран0,5:stable dev3/3,отложенная physical panel3/3,новые holds имеют100%
отрицательных raw D,physical oracle reward0,994…0,999. Контроль0 также passed,
но normalized real p95 |ΔD| от малого шума0,0322 против0,000703 у selected.
Нормировки прежние и сопоставимы по разбросу признаков. R1=5 на более длинном
fitting правильно классифицирует чистые панели3/3;полная noise QA2/3.
212992 D updates по12 копиям,36,73мин fit wall;PPO0,исторические политики
не менялись. Последующая проверка reward в совместном PPO описана выше.

[Аудит обучения D](fixed-cycle-discriminator-audit-results.md) нашёл два ограничения.
На знакомых negatives исходный D уже давал97% правильных знаков,но путал
непредъявленные удержания. R1=5 сильно противодействовал fitting. В D-only
опыте снятие R1 вместе с physical hold negatives дало best:real reward0,955,
holds0,345/0,127/0,608,QA пройдена. Исходные политики не менялись,PPO0;
это результат классификации;последующий PPO с подготовленным D описан выше.


[KF01: один постоянный код автономного цикла](kinematic-fixed-cycle-results.md) — plateau139264,цикл не освоен.
Один неизменный native M,без внешних часов/фазы;mean0/2,extra0/2,sampled0/32.
Best остался initial;last выходит к+22мм и замирает. Финальный D даёт циклу0,809,
удержанию центра0,812:исчезновение цикла почти не штрафуется. Это слабость награды,
не доказанная единственная причина провала PPO. Oracle нижнего4/4;его веса сохранены.
Предыдущие KS01/KB01 были слежением со скользящим кодом;это отдельная постановка.

[KB01: чистый100мс прогрев завершён](kinematic-skills-burnin-results.md).
Те же E/actor/critic и frozen5мс lower/full40,один `train_sine_1`.
Fresh default LR3e−4/k1,100мс вне PPO/GAE/D recording;120 scored решений.
Success24576,best16384:M10=0,20196,q1,895мм/v4,403мм_с,mean2/2,extra45 1/1.
У старой best в этом же режиме M=0,22834; умеренное улучшение11,55%,один seed.
Начальный рывок сохраняется; wide-noise best/last0/32. Last хуже best.
Всего24576 scored+1025 warmup физических решений;1817 acceptedPPO/1 partial
KL rollback,D568. Native exact resume,full suite с isolated UDP повтором,
70 independent metrics/4 native replays/85 integrity checks пройдены.
Начальные policy weights совпали с fresh KS01,исторические источники и ZIP сохранены.

[KS-SINGLE-01 v1.1 завершён](kinematic-skills-single-results.md): один
`train_sine_1`, fresh seed0, default LR/noise schedule, тот же learned lower.
Mean2/2 на16384 и24576→success;best16384 q2,031мм/v6,819мм_с,M10=0,35277
против initial1,97522. Дополнительный start45 также passed. Остановка ещё
в discovery LR3e−4/k1, batch1024/128/10 без изменений. Wide-noise best/last
0/32: mean tracking выучено, noisy precision нет. Нижний direct oracle3/3,
q1,002мм/v2,346мм_с; средний пока хуже него и имеет стартовый рывок.
Single bank обнаружил empty wrong-reference QA→NaN; до motor PPO оформлена
v1.1 с not_applicable для0 eligible pairs и прежним physical bootstrap QA.
Main1783 acceptedPPO/2 partial KL rollback,D504,lower unchanged;70 independent
physical/reward/gate checks и4 native replays. Это memorization baseline,
не matched A/B с прежней warm λ1 и не подтверждение всего репертуара.

[Reward-only опыт MKR1](muscle-kinematic-reward-results.md): малый q/v muscle
actor2×32SiLU с тем же full40/control5мс освоил весь выбранный банк.
Только learning reward speed scale10→50мм/с; прежняя M10/приёмка сохранена.
Success229376,train24/24,dev8/8,test8/8,native40/40,noisy test128/128.
Test qRMSE0,933мм/v1,907мм/с; M10train+dev0,07405 против0,44323 у MKE1.
Один training seed; новые массы, все произвольные q*/v* и экономичность не проверялись.
[CALM v1.2](kinematic-skills-calm-results.md) с этим frozen lower завершён по
motor_plateau139264 middle решений: best train4/24,validation0/8,test2/8.
M validation8,486→6,600; полный репертуар не освоен. Финальные mean/sampled
best/last панели,80 metric checks и16 exact validation replays завершены;
external code interface совпал на1920 решениях, lower weights неизменны.
D предпочёл native history в99,884% из860 грубых физических пар best,
но локальная полезность reward для PPO этим не доказана.
Третий контроллер целей не обучался.

[Контроль с прямой q/v наградой](kinematic-skills-direct-results.md) завершён:
заменили только motor reward D, сохранив E/actor/critic/D и frozen lower.
Best188416:train0/24,dev7/8,test0/8; last204800:train0/24,dev8/8,test0/8.
Best M train3,409/dev0,347/test2,758 против8,178/6,600/1,588 у D best.
Validation сильно улучшилась, test ухудшился; полного репертуара нет.
Runner остановился по двум dev8/8, не по плато train+dev. Его success
не равен освоению всего банка. [Продолжение v1.1 с train+dev32](kinematic-skills-full-bank-results.md)
завершено по plateau237568: ещё32768 решений, M32 2,6455→2,9031.
Best остался parent last204800; новый last train0/24,dev7/8,test0/8,
noisy dev100/128,test0/128. Полного репертуара нет.
Все2560 новых PPO updates приняты, KL rollback0; нижние веса неизменны.
Сохранены optimizers/value/RNG/фазы/counters; final mean/noisy и
80 metric/16 replay/1920 code checks завершены. Продление при прежних
LR7,5e−6/k81 не помогло.
[Frozen-E decoding выполнен](kinematic-code-decoding-results.md): normalized
MLP z8→2×128SiLU→q/v0/20/60мс даёт train current RMSE0,129мм/0,281мм/с,
dev1,457/0,785,test1,142/0,923 для best E. Strict decoder gate12/12,0/4,3/4.
На одинаковых4096 updates normalization уменьшает M13,7× (best),13,0×(last).
Информация о train целях сохранилась; это не физическое управление.
Рабочие E/actor/critic/D/lower/counters unchanged,0 PPO/D updates;220 metric
checks и exact readout reload завершены. Затем по запросу пользователя
проверена награда, после неё — нормировка кодовой ветви PPO (ниже).
[Аудит reward→GAE→PPO](kinematic-skills-reward-audit-results.md) завершён:
324 frozen forks,72 sampled пробы, один genuine1024/80 PPO раунд на копии
и exact native copy control. На+18мм полезные ±1мм поправки ранжируются
GAE наоборот в обоих snapshots; вклад наград верен, порядок меняет V.
На−18/0мм таких локальных инверсий нет. Native122/1024 raw V>100 при
теоретическом return ceiling100. PPO в среднем закрепляет переданный A;
после раунда12/18 физических hold probes улучшились,6/18 ухудшились.
Исходные checkpoints/counters/lower unchanged. Последующий причинный фактор —
lambda.95→1 при неизменных reward/архитектуре/LR/шуме — проверен ниже.
Один training seed; зарегистрированные исходники сохранены.

[GAE lambda, KS-LAMBDA-01 завершён](kinematic-skills-lambda-results.md):
matched raw-code warm continuation λ.95/1, все optimizer/value/RNG/physical
states сохранены, LR7,5e−6/k81. Обе motor_plateau237568,+32768 решений.
Last M32 2,90310/2,81008 против initial2,64552; train0/24/test0/8 обеих.
Best λ.95 initial204800,λ1 212992 с улучшением M32 всего0,0215%; train0/24.
Noisy best test8/128→14/128; это не освоение репертуара. Контроль побитно
повторяет исторические fullbank last policy/D. Все2560 новых PPO updates
приняты каждой веткой, D+256, KL rollback/backoff0. Независимые160 metrics
и32 native replays прошли. На last local probes actual ΔGAE/ΔG согласованы
4/6 у λ.95 и6/6 уλ1: локальный дефект исправлен, но этого недостаточно
для успеха PPO. При пересчёте λ1 critic с A95 инверсия на+18мм остаётся;
исправили GAE, не V. Bootstrap/baseline сохраняются, fresh λ1 не проверялась.

[Аудит исследования KEA01 завершён](kinematic-skills-exploration-audit-results.md):
exact replay 32 раундов/32768 решений каждой λ ветки с paired mean из тех же
272 native начал. Sampled gate 19/272 и 20/272 против mean 3/272 и 1/272;
большинство успехов — пограничное удержание +18 мм. По 24 эпизода уменьшили C50
≥10%, но немедленная плотность записанных действий выросла лишь у 9/24 и
11/24; это не вероятность всех хороших движений. Все шесть выбранных примеров
каждой ветки финальная mean-policy не повторила в пределах прежней приёмки.
Полезные пробы есть; уверенного открытия всего репертуара не обнаружено.
Последнее исследование локальное: σ q* около 0,65–1,10 мм при смещении
среднего от цели на 6–9 мм. Все native audits и доступные first/best/last
hashes совпали, 1096 независимых физических metric checks; mainline/lower
неизменны. Это диагностика позднего warm обучения, не новый training seed.

[Нормировка кода в PPO, KS-CODE-NORM-01](kinematic-skills-code-normalization-results.md):
две matched warm ветки отbest204800 с равным initial поведением, общим fresh
RMSprop и fixed train-only mu/sigma перед actor/critic. Обе motor_plateau237568,
по32768 новых решений. Initial M32 2,64552; raw last2,92803,standardized2,90070.
Train0/24 обеих, devlast6/8 и7/8,testlast0/8; best остался initial,
sampled best test8/128 обеих. Практического улучшения не получено;
нормировка уменьшила last M32 относительно raw лишь на0,93%.
PPO+2560 accepted/0 rejected,D+256 на ветку; source/working lower сохранены.
Full suite покрыт с отдельным повтором UDP вне sandbox; native preflight,
160 independent metrics и32 exact final validation replays прошли.
Это результат продолжения LR7,5e−6/k81, не fresh-training ablation.


[Предыдущие два контроля малого 5-мс регулятора по q*/v*](muscle-kinematic-error-results.md): два fresh
PPO с actor2×32 SiLU, critic4×128 и RMSprop, полная упругость/transport40мс.
Абсолютные цели: plateau589824,best train16/24,dev4/8,test6/8,transfer25/40.
Однофакторный error-view: plateau557056,best196608 train19/24,dev7/8,test6/8,
transfer32/40. M train+dev уменьшилась на30,6%, local±5мм probes6/16→13/16.
Все финальные панели завершены; два strict audits по120 mean случаев прошли.
Один training seed, полный диапазон не освоен; [новый CALM](kinematic-skills-calm-results.md)
проверен с успешным MKR1, полный репертуар ещё не освоен. Это замена задания нижнего на обобщённые координаты,
не перенос старых fiber-goal checkpoint под новым названием.


[ASE-REPRO-01 v1.1](ase-reference-protocol.md): отдельный ASE2022 baseline
со случайными sphere codes, unconditional D и q по выполненному движению,
без CALM checkpoints/teacher excitation labels. Fresh lower остановлен по
M-plateau589824/27648 joint updates; best393216. Mean test precision53%/
coverage47%, с моторным шумом≈4%/12%; failures0. Коды выбирают переходы к
разным положениям равновесия, полный gate не пройден. Upper не обучался.
Это перенос алгоритма на мышечный стенд, не воспроизведение humanoid-результатов
статьи. [Итог, временная динамика и аудиты](ase-reproduction-results.md).

[ACC-DIRECT-STYLE-01](direct-acceleration-style-protocol.md): новая схема
с прямой a-error reward нижнему и отдельным q/v discriminator для верхнего.
L0 завершён по success на622592 переходах: best NRMSE0,266, gain0,924.
Это mean policy одного эталона из q=v=0; с действующим шумом0/16.
L1 остановлен по motor_plateau на843776 (221184 новых) переходах:
best M0,798582,train0/45,dev1/27,test1/27; без физических срывов.
Слабые ускорения не освоены; D/upper не запускались. Неуспех прямого PPO
уже не объясняется наградой D. [Таблица и графики](direct-acceleration-style-results.md).

[ACC-CODE-DECODE-01](acceleration-code-decoding-results.md): frozen коды и
фаза позволяют восстановить известные ускорительные задания отдельной
supervised-сетью. Single NRMSE≈0,032; nine code0,039 /one-hot0,037 /
без кода0,933. Nine strict threshold не пройден всеми профилями/горизонтами;
code/ID остановлены по бюджету, не plateau. Новых PPO/D updates нет,
моторные policy не менялись; это диагностика представления задания.

[ACC-REWARD-PLAN-01](acceleration-reward-study-results.md): завершены10
отдельных протоколов. Finite128 —лучший local actor signal, active VDB
KL≈0,518 не помог real updates; prefit V полезен в среднем. Frozen APF01
plateau116736, online APF02 plateau175104. Online best actual проходит
M0,256/C100% и сохраняет сходство10с; из q0 best/last начинают проходить
через≈8/4с. На общих16 states mean M95,45 start /84,67 frozen best /
102,22 online best,coverage0. Есть частичный навык, но нет переносимого
training protocol. Full suite341 passed/1 skipped, strict resumes и
побайтное совпадение первого PPO update пройдены; original sources/weights
сохранены. Подробные протоколы, бюджеты и ограничения —по ссылке.

[ACC-D-GEOMETRY-01 / AWR01–03](acceleration-discriminator-geometry-audit.md):
завершён read-only аудит и D-only A/B VDB,0 PPO/16384 D updates на копиях.
Reward plumbing верен, float64 сохраняет local inversions. Real window
distribution имеет mean a−0,06473м/с² из-за overlap weighting конечного clip;
все11 positive окон имеют отрицательное mean. Exact stationary matching
такой поддержки несовместим с continuous bounded plant. Реальные повторения
того же witness дают M0,204/0,231 и coverage100%: это не невозможная приёмка.
VDB last local rank31/80 против42/80 matched native, при росте reward;
information KL1,394 пока выше target0,5. Полноценный отрицательный вывод
о VDB или успешный новый lower не получены. Original checkpoints сохранены.

[ACC-WIN03-DEBUG-01 v1.0–1.4](acceleration-window-amp-debug.md): AWA01–05
завершены. Из реальных train states mean feedback поддерживает RMS a3,80/2,83
м/с² у best/last, а та же первая постоянная команда даёт затухание до≈0,004.
В одном last state V0,1455 против observed return0,00477±0,00132.
На local PPO controls physical labels улучшают cost сильнее D labels;
замена critic baseline помогает best, но не даёт общей явной выгоды на last.
GAE/log_prob/реальные updates проверены. Это диагностика без нового полного
training run; original checkpoints/physics/reward не менялись.
Initial actor гасит те же возмущения. По сохранённой линии большие колебания
возникают между32768 и57344; чувствительность команд к a-history выросла≈12×.

[ACC-WINDOW-03 v1.0](acceleration-window-amp-protocol.md): реализован отдельный
runtime/runner с квадратичной AMP reward вместо softplus в PPO.
LS обучение D и readiness прежние; остальных изменений нет.
Два targeted tests passed; полный suite337 passed,1 skipped за384,90с.
ACC-WIN03 завершён по motor_plateau:139264 motor/275968 D updates,
около80мин на CPU12/nice19/threads1. Initial D fit15232 updates и ready
weights совпали с ACC-WIN02. Общий срез40960: M0,964187 против0,986189
у softplus, coverage0. Best57344 M0,958793; last0,959465, coverage0,
sampled0/16 у обоих. Эталон не освоен. Нулевых reward48,10%; на
acquisition/refinement mean≈0,0003/0,0004. Raw V−40…17 за весь run,
на acquisition/refinement около±0,3; прежнего взрыва нет, калибровка этим не доказана.
Все136 D fits ready; source hashes/strict mean replay и следующие1024/128
motor/D updates на двух копиях actual last совпали. Верхнего не обучали.

[ACC-WINDOW-02 v1.0](acceleration-window-continuous-protocol.md): подготовлен
новый opt-in runtime/runner с continuous training collection. Физика
продолжается за1024-командным rollout, reset только при физическом срыве;
оценка1,2с и прочий протокол без изменений. Полный suite335 passed,1 skipped;
начальные веса/identity совпали с ACC-WIN01. ACC-WIN02 остановлен владельцем:
45056 motor/133888 D, best40960 M0,986189/coverage0. Это interrupted,
не плато. V max рос немонотонно до≈695, затем≈320, прежних1,99e12 нет.
Следующая [диагностика](acceleration-window-continuous-debug.md) сравнивает
V с наблюдаемой отдачей и отделяет его вклад в GAE от вариации награды.
Диагностика завершена: V≈290 против наблюдённого return≈133; native GAE
std15,59 против0,000066 от reward variation. Critic-only moving GAE
уменьшил mean V275→149, fixed MC→131. KL guard останавливает также critic,
но продолжение fitting старых targets само по себе калибровку не исправляет.
Motor/D обучение остаётся остановленным.

[ACC-WIN-DEBUG-01 v1.0/1.1](acceleration-window-debug.md): на fixed data
из best при неподвижных actor/E/D critic-only fitting воспроизводит
расходимость. Собственный boundary V417→24041, при том же бюджете
measured physical continuation даёт144 против наблюдённой отдачи133.
GAE/bootstrap replay точен, affine value normalization сохраняет raw V;
float64 recurrence не меняет знаков centered advantage. На actual окнах
D-reward почти постоянна, std0,000234 у best. Диагноз причинной feedback
петли подтверждён; новый continuous-collection PPO вынесен в ACC-WINDOW-02.
Основные motor checkpoints прежние до нового запуска.

[ACC-WINDOW-01](acceleration-window-protocol.md) завершён по motor_plateau:
139264 перехода/330624 D updates, около90мин на одном CPU. Causal obs143,
D15/300мс, no reference clock; forward/Beta64 при параметрах32. Best65536:
M0,564941/coverage4 из11; last M93,693177/coverage0. Навык освоен частично,
успеха нет; sampled best/last0 из16. Обнаружен рост raw V до1,99e12 при
истинной верхней границе2000 и награде≈61,5 за эпизод: bootstrap раздувает
targets критика. Контроль этой петли проведён выше; исправление сбора данных
в полном PPO проверяется отдельно в ACC-WINDOW-02. Все136 D fits ready,
9357 принятых PPO updates, precision gate≤3,64e−11. Strict mean replays и
следующие1024/128 motor/D updates на двух копиях actual last совпали.
Полный suite331 passed+отдельный UDP1 passed,1 skipped; последние4 targeted
повторены после локальных monitor/evaluation правок. Графики/таблицы в протоколе.

[Исследование fixed-phase ускорений закрыто](acceleration-phase-study-conclusion.md).
Переносимый code+phase lower не получен; есть успешный одиночный direct
goal-preview sanity и частичный LS прогресс. Ни «PPO не способен», ни
«во всём виновата фаза» результатами не установлено. Старые stop reasons
сохранены; незапущенный полный PPO ACC-LS02-PPO снят с плана.

[ACC-WINDOW-01 v1.0](acceleration-window-protocol.md) первоначально зафиксирован:
15 интервалов/300мс, conditional D без clock, история у actor/critic,
симметричная window metric вместо phase MSE для best/plateau. Один прежний
native-reference, cold start; LR/noise/value/KL по PPO-MUSCLE-1.0.
Предусмотрено исправление известной likelihood precision ошибки до запуска.
На момент первоначальной фиксации протокола реализации не было; последующий
запуск и его отрицательный итог описаны выше. Все результаты ниже относятся
к завершённой прежней линии.

[ACC-TIME-ALIGN-01](acceleration-time-alignment-audit.md):20 контролей
разделяют ошибку времени и формы. Реальная задержка120мс: profile M3,062
против1 у неподвижности, после полного affine alignment≈0. D-return
28,677 всё ещё выше28,537 у нуля; по полному return D не предпочёл нуль
ни одному ненулевому контролю, хотя отдельные окна его предпочитают.
Best/last не стали точными после выравнивания.0 PPO/D updates,
11 targeted tests passed;10 физических replay/пересчёт scores точны.
Новых обученных весов нет; прежний полный suite ниже не перезапускался.

[ACC-REWARD-UPDATE-01](acceleration-reward-update-audit.md): завершены8192
on-policy перехода/32 локальных PPO rounds,0 D updates,195,12с.
Matched physical-MC улучшил sampled profile/window ошибку8/8,
D-MC4/8. Штатный D+GAE4/8 и в среднем ухудшил. Награда D не случайна,
но недостаточно надёжна; critic/credit assignment — отдельная следующая
проверка. Это не доказательство единственной причины plateau и не новая
готовая motor policy.32 snapshot mean replays и8 optimizer replays точны;
326 passed с отдельным sandbox UDP retry,1 skipped.

[ACC-D-LS-02 v1.0](acceleration-discriminator-training-protocol.md) зафиксирован
как следующая серия: квадратичная ошибка D и новый допуск после подготовки/
дообучения D; прохождения старого QA недостаточно без стабилизации J.
Шаг A завершён:65536 D updates/0 PPO updates. J ready0,390580→0,148041,
last0,186053→0,123066; близкие физические ошибки56,71%→53,15% и
55,49%→55,47%. Ранжирование не улучшилось. Новый D-only runtime и strict
resume проверены, реальные monitor/ranking после reload совпали точно.
Веса actor/E/replay/parents прежние. Полный PPO с новым допуском не запускался,
его runner пока не реализован: полезность ожидания сходимости J не подтверждена.
Проверки:324 passed с отдельным sandbox UDP retry,1 skipped;
строгий reload реальных D-only результатов совпал точно.

[ACC-LS-RANK-01: final D на физических samples](acceleration-final-discriminator-ranking.md)
завершён без обучения. Один frozen LS last D оценил121 различное исполнение:
85,99% правильных полных пар,55,49% одинаковых фаз с близкими ошибками;
для mean checkpoints50,13% близких окон. Новая панель на final mean даёт
5/8 правильных пар одной команды. Грубые контроли ранжируются верно,
точное уточнение ненадёжно. Физические архивы воспроизведены точно,
policy/D/checkpoint hashes не изменились; таблицы/графики по ссылке.

[ACC-LS01: BCE→least-squares loss D](acceleration-least-squares.md)
при неизменных данных/сетях/reward и правилах PPO-MUSCLE-1.0 завершён по
motor_plateau на188 416. Best MSE0,599836/active NRMSE0,672573 на114 688;
профиль не освоен. На общем139 264-step срезе LS0,628 против BCE1,152.
Все14 720 PPO updates приняты,184 D fits passed,30 976 D updates.
Общий физический audit: last BCE и LS правильно ранжируют8/16 пар;
LS не научился надёжной метрике отклонения, noisy исполнение остаётся плохим.
Это opt-in loss-only вариант, не полная AMP-связка и не исправление likelihood.
Проверки:322 passed с отдельным UDP retry,1 skipped;22 source hashes и
strict-loaded mean best/last совпали. Полный протокол/таблицы — по ссылке выше.

[Аудит переходов и обновлений lower](acceleration-transition-audit.md)
завершён: три frozen checkpoint,3072 настоящих перехода, по одному native
train на копии,624 физические ветки основных пар и9 sampled forks.
На конкретных переходах более точные ускорения получают меньше D reward
и advantage; PPO при этом действительно меняет веса/вероятности.
Beta log_prob вfloat32 при k729 даёт ложный ratio до9,83% без update;
float64 likelihood на тех же alpha/beta снижает расхождение на три порядка.
Полный replay observations/rewards/GAE точен. Прежние checkpoints и
runtime сохранены; исправления ещё не внесены в обучающий вариант.

[Зафиксирован PPO-MUSCLE-1.0](training-protocol.md) для новых исследований:
расписание LR/k, бюджет, aggregate plateau, выбор модели, D recovery и
правила изменений. Есть [шаблон](research-protocol-template.md),
[ускорительный baseline](acceleration-protocol-review.md) и
[журнал](acceleration-protocol-journal.md). Отдельный source-pinned runner
реализован. [ACC-B01 завершён](acceleration-protocol-baseline-results.md):
один native-профиль/старт без goal preview,139 264 перехода до motor_plateau
после discovery/consolidation/acquisition/refinement и одной пробы.
Last active NRMSE1,066461,k формы0,011963; best остался initial.
Все136 D fits прошли QA; бюджет1 048 576 не исчерпан. Принято5214 PPO
updates,96 KL rejections,3 плановых backoff. Научные параметры/источники
не менялись,20 runtime hashes и34 strict replay mean/sample исполнений
подтверждены.320 проверок кода прошли с отдельным UDP retry,1 skipped.
Старый успех по q/v и ускорительные попытки имели разные протоколы;
они не являются matched сравнением замены q/v на ускорения.

[Первый успешный одиночный ускорительный PPO](acceleration-native-single-sanity.md).
Один профиль, записанный из native variant4, один старт q=v=0. При явных
целевых a на0/40/80мс прямой PPO прошёл три проверки на24 576/28 672/32 768:
profile MSE0,050919, active NRMSE0,221871,k0,930593. Механика40мс transport,
активация/упругость прежние. Возбуждения свидетеля не используются в loss.
Код+фаза при D и direct reward остановились по plateau на98 304 каждый,
NRMSE около1. D+goal-preview завершён по бюджету262 144: best176 128
MSE0,081089, active NRMSE0,281195,k0,788860 проходит численные критерии,
но три проверки подряд не получены. Last хуже, active0,368811.
Все восемь mean-рядов best/last после strict reload совпали полностью;
source SHA и общий эталон подтверждены. Один frozen D предпочёл худшую
физическую траекторию: MSE0,147 против0,051 при return29,72 против29,36.
318 проверок кода прошли с отдельным UDP retry,1 skipped. Универсальность
или готовый latent-code-only lower этим санити-чеком не подтверждаются.

[Короткий ускорительный lower завершён по плато](calm-acceleration-short.md#итог-полного-обучения).
Корректный finite-run с нуля: 646 144 согласованных перехода, из них
253 952 в refinement с LR 7,5e−6. Верхний бюджет 1 048 576 не исчерпан.
Девять профилей не освоены; у сохранённого обученного refinement checkpoint
mean test MSE 0,944 против 0,943 у начальных весов, sampled dev 1/108 gates.
Частично выучен средний уровень однонаправленных ускорений, но быстрые
transfer-профили имеют коэффициент формы около 0,05 при идеале 1.
Global dev best остался на начальных необученных моторных весах.
Положение/скорость к концу не влияют на награду, best или остановку.

Исправлены timeout-bootstrap конечного навыка и сброс застоя от улучшения
отдельных случаев при ухудшении среднего. Ошибочная short.v1 ветка
остановлена на checkpoint 47 104 и сохранена отдельно. В корректном пути
50 480 принятых PPO updates, KL rejects 0; финальный critic EV 0,984 относится
к D return и не доказывает качества движения. Все 18 нейтральных рядов
trained/last точно повторились после strict reload. 313 проверок прошли
с отдельным UDP retry вне sandbox, один тест пропущен. Прежнее демо сохранено.

[Уточнена постановка следующего ускорительного опыта](acceleration-hierarchy-contract.md#короткие-ускорительные-эталоны):
длинный нулевой хвост убираем из эталонов, а не компенсируем его весом.
Сохраняем девять профилей; исходный ориентир для искусственных плато
и короткого окна реакции100 мс. Меняющееся движение может быть длиннее.
100 мс не означает полного спада активации/силы. Протокол реализован и
проверен полным опытом выше; удаление хвоста не обеспечило освоения формы.

[Проверена гипотеза длинного нулевого хвоста](calm-acceleration-reward-audit.md#1-декабря-доминирование-нулевого-хвоста):
из2 с профилю отведено0,5 с, хвосту1,3 с. На64 парных исполнениях
хорошая эвристика выигрывает у policy+2,391 discounted reward на движении,
но теряет−3,866 на хвосте. Балансировка масс меняет полную разность
−1,839→+1,264; D всё ещё предпочитает промежуточное худшее ускорение
внутри самого движения. Перекос длительностей подтверждён как фактор
суммы наград, полного объяснения неуспеха PPO нет. Нового обучения нет.

[Переоценка по эталонным ускорениям](calm-acceleration-profile-results.md):
исходный best9 в neutral контексте даёт NRMSE0,986…1,022 на transfer,
при1 у нулевого ответа. Однонаправленные импульсы лучше по RMSE,
но почти постоянны: например положительный обычный имеет NRMSE0,359,
коэффициент временной формы0,006 и смещение+0,026 м/с².
После131072 одиночных переходов NRMSE0,982, коэффициент формы0,018;
отрицательная часть эталона всё ещё вызывает положительное ускорение.
На64 sampled исполнениях87,8% active MSE приходится на ошибку среднего,
не на случайный разброс. Некоторые активные ответы last9 улучшились,
но ухудшился нулевой хвост. q/v не используются, нового обучения нет.

[Разделены цели верхнего и нижнего](acceleration-hierarchy-contract.md).
В награде lower q/v targets отсутствуют; в последнем одиночном опыте они
влияли на правила best/stop через practical pass и progress records.
Повтор решений без q/v дал тот же best и stop на131072: все practical/formal
passes были нулевыми, а минимум бюджета не позволял остановиться раньше.
Качество активного профиля слабое и по ускорениям: mean NRMSE0,982,
sampled1,053. Требования q/v из старых отчётов —диагностика, не приёмка lower.
Исторический acceleration gate тоже требует пересмотра: при текущем шуме
его не проходит даже диагностическая эвристика, несмотря на NRMSE0,455.
Новые weights/runner не создавались; старые source contracts сохранены.

[Аудит награды](calm-acceleration-reward-audit.md):320 новых физических
эпизодов на финальном single-skill checkpoint подтвердили перекос D/T20.
Эвристика имеет aRMSE0,15229 против0,20705 и31/64 practical passes против0,
но discounted reward62,160 против63,999. Связанная разность−1,839,
95% интервал[−2,615; −1,063]. Смена только mapping наT5 исправляет сравнение
с policy, но предпочитает промежуточный хуже тормозящий контроллер.
Ordinal QA не проверяет сопоставимость величин reward между фазами.
Дополнительные4×4096 updates только D, с replay и без его нового добавления,
не исправили предпочтение; все четыре D проходят прежний synthetic gate.
PPO и физика не изменены; новый успешный lower не получен.
Все304 выполненные проверки прошли с отдельным повтором UDP вне sandbox.

Завершено [одиночное дообучение fast +20 мм](calm-acceleration-fraction.md#одиночное-дообучение-быстрый-перенос-вверх)
отbest114688:131072 новых перехода, остановка по practical plateau.
PPO получает один профиль при q=v=0; D/regularization сохраняют прежние9.
Best/last:7,62 мм вместо20 к сроку, v15,30 мм/с вместо0; aRMSE0,16336
против0,16604 в начале.0/16 новых sampled и0 endpoint q/v passes среди1188
полных записанных train episodes.10240 PPO updates приняты, KL rejects0;
нового рабочего lower нет. Малое улучшение aRMSE продолжается, это plateau
по критерию2%/patience, а не доказанная невозможность обучения.

Физическая эвристика решает задачу. С тем же Beta noise на64 новых seeds
она даёт25 practical passes против0 у policy, однако reward D не обеспечивает
уверенного discounted преимущества хорошему движению: выигрыш активной
части перекрывается потерями длинного нулевого tail. Найден и ранний bias
GAE; на позднем checkpoint знаки правильные, одной причиной его не считаем.
Изоляция моторной задачи сама проблему не решила; приоритет —QA reward
на физических noisy исполнениях и баланс фаз/исследования.303 проверки
прошли с UDP retry; strict reload mean/sample точный,20 source files неизменны.


[Полное обучение нижнего на девяти профилях ускорений](calm-acceleration-fraction.md)
завершено по плато на **393216 переходах**. Фаза/темп в долях движения/с;
прежняя физика, девять эталонов, E/actor/critic/D. Перед PPO учтены112896
завершённых D updates; в полной ветке ещё65664 D updates и30720 принятых
minibatch updates PPO, отклонений по KL0. Один seed; короткого motor cap нет.
Допуск D проверяет фактическую clipped награду, absolute classification
сохраняется диагностикой; отдельный source-pinned runtime/schema проверен.

Best на114688: **8/45 train,6/27 dev,6/27 test**, RMSE ускорения
0,06389/0,06266/0,06236 м/с². Все три ненулевых успеха приходятся на общий
q=v=0; вне q=v=0 ненулевые задания0/32 train и0/16 dev/test.
Ни один профиль переноса не освоен. Нулевое ускорение проходит, но не
гарантирует удержания координаты. **Новый переносимый lower не получен.**
Last на393216:7/45 train,3/27 dev, хуже best. Пройдены все staged этапы,
включая длинное продолжение; остановка после шести проверок без прогресса.
D QA проходит у best и last, что не устанавливает полезность всего PPO signal.
Верхний не обучался. Checkpoints/trajectories ignored; строгий reload
воспроизвёл итоговые оценки точно. Код:301 непропущенный тест прошёл с
отдельным повтором UDP вне sandbox; подробности в validation.md.

[Изолированная диагностика D на девяти фиксированных профилях](calm-acceleration-discriminator.md)
завершена. Проверены R1, код, масштабы фазы, явный reference-контекст,
бюджет до16384 updates и отдельный matched контроль близких negatives.
Нормировка фазы и бюджет улучшают грубое различение, но даже D, прошедший
active QA, неверно упорядочивает небольшие ошибки на fast transfers.
Явное эталонное ускорение в контексте D даёт правильное локальное поле;
простое увеличение доли близких negatives проблему не решило.
Предложен отдельный reference decoder перед сравнением D, ещё не реализован.
Репертуар не расширялся, E/actor/critic прежней policy не менялись, PPO не запускался.

Начат [нижний с эталонами ускорений, фазой и темпом](calm-acceleration-phase.md).
Прежние физические входы, один код при разных q/v; D оценивает ускорения и фазу,
не абсолютные координаты. Первый запуск диагностически остановлен на22528
переходах из-за почти нулевой награды вдали от эталона; не plateau. T20 и
согласованная инициализация не дали ненулевых навыков. Найден дефект aggregate
QA D:unconditional предпочтение a=0 проходило gate. Исправленная active-profile
ветка остановилась по D plateau4992 updates,0 motor transitions. Рабочего
нового нижнего нет. Fixed-code decoder с73 эталонами вместо9 улучшил dev
RMSE на общем бюджете7168 updates:0,0575→0,0316 м/с²; это вспомогательный тест
обобщения на изменённые эталоны, а не основание расширять нужный репертуар.
Уточнение30 ноября:оставляем девять фиксированных профилей; отдельно
диагностируем R1, представление кода и фазовый контекст D без моторного PPO.

Завершён опыт: [50 эталонов нижнего](calm-expanded-repertoire.md), с нуля
для E/actor/critic/D. Десять положений, удержания/перемещения/торможения,
начальные скорости; затем fresh upper на прежних восьми целях.
Остановка по train/dev плато, без подмены высокой D reward успехом движения.
Нижний завершён по plateau:22/50 train,20/50 dev/test. Верхний над lower50
прошёл8/8 train/dev/test, test RMSE0,517 мм. Matched categorical upper над
lower9 остановлен по плато:4/8 train/dev,2/8 test, test RMSE1,764 мм.
Из50 кодов успешный верхний использует4; успех задачи не означает освоение
всех50 эталонов нижнего. Это не изоляция влияния одного количества эталонов:
нижние отличаются подготовкой и D sampling, исторический chart3 — другой интерфейс.
Результаты выше —argmax. С выборкой кодов:23/24 dev у нового против16/24
у старого, три seed исполнения одних весов. Полный pytest290 passed/1 skipped,
единственный sandbox UDP failure отдельно прошёл1 passed.

[Длинное продолжение joint_full](vertical-joint-extended.md) завершено:
276480 новых переходов,307200 суммарно; причина `total_budget_cap`.
По правилу6 stale checks plateau не установлен: максимальная серия3,
на последнем шаге новый sample-RMSE record/stale0. Last6/8 train/dev/test,
dev/test RMSE0,741/0,783 мм против1,166/1,159 у parent продолжения.
Best выбран на107520 total по числу успехов/худшему случаю/RMSE:
dev/test6/8 оба,0,827/0,857 мм; old9 phase-aligned2,278 мм.
Все удержания и малые перемещения у last проходят, большие переходы —нет.
В training0/115 полных больших спусков; частичный прогресс есть.
Аудит воспроизвёл monitor/selection, counters и216 блоков;21600/4320
accepted updates, rejects/backoff0. Миграция сохранила weights/RMSprop/value;
новый checkpoint поддерживает exact next rollout/update после reload.
Прежний parent/narrow_start всё ещё имеют более высокий dev gate;
новое demo не назначено. Focused4 passed; полный набор279 passed/1 skipped
и единственный UDP sandbox failure, отдельно UDP1 passed вне sandbox.
Все280 непропущенных проверок прошли с учётом повтора; все jobs завершены.


[Совместный task PPO двух уровней](vertical-joint-ppo.md): завершены три
запуска по30720 native transitions от той же готовой пары/task critic.
Оба уровня sample, два GAE формируются до изменения весов. Контроль —
короткое чередование; joint5 сохраняет1200/240 optimizer updates,
joint10 имеет2400/480. Все updates приняты, KL rejects/backoff0.
Все три дают mean train/dev/test5/8,6/8,5/8, sample dev/test16/24 оба.
Mean dev/test RMSE: control1,107/1,102 мм; joint5 1,120/1,117;
joint10 1,166/1,159. Общий опыт и больше эпох не дали преимущества.
Dev-спуск проходит у всех, но теряются отрицательное внутреннее удержание
и большой подъём; test-спуск немного ниже90% допуска. Исходный parent
и предыдущий narrow_start точнее, новое demo не назначено.
Аудит подтвердил общий первый rollout/оба GAE,92160 переходов и точный
mean/sample reload всех трёх пар. Это fixed-budget опыт с одним seed,
не доказательство невозможности совместного обучения или плато.
Проверки:277 passed/1 skipped в полном наборе, единственный sandbox failure
UDP отдельно прошёл (1 passed вне запрета socket). Все jobs опыта завершены.

[Согласование исполнения нижнего и annealing](vertical-consistent-exploration.md):
завершены три matched ветви и дополнительный narrow-start профиль, по 30720
native transitions, всего 122880. Lower sample одинаков в обеих фазах;
fixed-width reference prior отделён от exploration, действующая likelihood
и guard остаются при реальной ширине Beta. Архитектура/физика/encoder/chart
не менялись. Constant-consistent почти повторил mixed: mean dev/test 1/8 оба.
Широкий annealing дал mean 3/8 dev, 5/8 test, но ещё не восстановил качество.
Узкий старт с дальнейшим сужением: mean train/dev/test 6/8,7/8,7/8,
dev/test RMSE 0,721/0,746 мм; sample 21/24 оба, 0,606/0,662 мм.
Old9 mean RMSE 2,134 против исходных 2,084 мм. Все 4 final pairs прошли
точный mean/sample test reload. Независимые проверки подтвердили общий
первый блок/этап и реальные sigma; во всех ветвях по 800+320 accepted updates,
backoff 0. Frozen probe всех mean/sample сочетаний оставил только большой
спуск на dev: это уже не артефакт выбора режима проверки. Полного gate нет;
более точный новый controller/default demo не получен. Рабочий parent сохранён.
Полный pytest: 276 passed, 1 skipped, 6 warnings, 398,10 с.
Все обучения, аудиты и проверки завершены; фоновых jobs этого опыта нет.

[Исследование дообучения иерархии](vertical-adaptation-study.md): завершены
20 коротких сравнений и четыре полных запуска по 30720 native transitions.
Найдено несогласование mean/sample исполнения: шум при постоянных времени
активации 15/50 мс повышает среднее усилие. Warm lower PPO улучшил sampled
оценку с 2/24 до 16/24, RMSE 2,402→0,989 мм, одновременно ухудшив mean
с 7/8 до 2/8. Причинный scalar-контроль подтвердил зависимость от асимметрии
tau. Critic-only подготовка уменьшила held-out MC RMSE 9,227→0,139;
само это улучшение не устранило mean-дрейф. LR, optimizer slots, GAE,
batch/epochs, entropy, goal input, prior и rehearsal сравнены отдельно.
В узкой Beta обнаружена cancellation float32 KL; новый runtime использует
float64 density/prior, historical source-pinned runtime сохранены.
Полные mean dev/test: upper-only 6/8+6/8; обычный шум 3/8+2/8; narrow
6/8+6/8; narrow с короткими блоками 6/8+5/8. Narrow прошёл большой спуск
в длинном запуске, но потерял часть удержаний/подъёма; полного успеха нет.
Следующий шаг — согласовать исполнение lower между обеими фазами и переход
к mean-evaluation. Старый рабочий parent/demo сохранён, новый не назначен.
Полный pytest: 274 passed, 1 skipped, 6 warnings, 401,04 с; все jobs завершены.

[Попеременное дообучение уровней](vertical-alternating-ppo.md):завершён
matched pilot по40960 новых native transitions на ветвь. E/chart/physical
predictor фиксированы;lower учится через PPO по task reward,его actor видит
только state+code,а отдельный task critic также текущую цель и счётчик кода.
В обратной фазе lower frozen,учится upper. KL к исходному lower служит мягким
prior;conditional D не выдаётся за универсальную награду плавности.
После двух раундов train/dev5/8,3/8,test4/8;upper-only6/8,7/8,test7/8.
Dev RMSE1,750 против0,819мм;исходный parent7/8 оба,0,624мм сохранён.
Небольшое уменьшение jerk сопровождается потерей точности;прежние fixed-code
навыки ухудшились. Новый task critic имеет rollout EV около0;подготовка critic
до изменения actor —следующая гипотеза,не выполненное улучшение. Оба trained
pair reload воспроизводят test точно. Ни одно старое demo не заменено.
Полный pytest:270 passed,1 skipped,6 warnings,352,58с. Все training и test
jobs завершены;сохранён исходный рабочий контроллер.

[Аудит быстрого спуска](calm-fast-hypotheses.md): проверены четыре lower
checkpoint.163840 сохраняет9/9 train/dev и даёт fast-down t90 0,72/0,56 с
вместо1,48/1,08 у выбранного122880,но перелёт5,11/6,44 мм. Поэтому прежний
вывод об отсутствии ускорения относится к best,не ко всей сохранённой линии.
Native shooting без изменения физики нашёл быстрые спуски t90 0,38/0,46 с
без перелёта и с ошибкой конца0,574/0,283 мм. Это достижимость,не policy.
D даёт им больший полный return,но локально часто предпочитает медленный
темп. Коды различны;реакция actor слабая. В18 on-policy эпизодах измерен
локальный конфликт старых/fast policy gradients;подтверждён перекос real
окон D к удержанию. Нового обучения сетей не было,weights/optimizers
проверены неизменными. Все audit jobs завершены;рабочее demo не заменено.

[Предыдущая команда верхнего](calm-code-history.md): обе matched ветви
завершены по застою после32768 новых решений каждая. Первый rollout
побитно одинаков;различается только предыдущая chart coordinate против0
в новом входе actor/critic. Best остался parent7/8 train/dev;last6/8 оба,
dev RMSE0,887745/history и0,885880/control,спуск0/68 в каждой ветви.
Все16 парных pass-checks совпали;история влияет на mean action слабо
и не улучшила поиск. Она не сообщает успех и не гарантирует закрепление.
Полных успешных спусков не было,их закрепление здесь не проверено.
Физика/lower/reward/100-мс решения прежние,нет внешней OU-пробы и фиксации
длительности. Strict reload обеих best/last воспроизводит метрики.
Всего65536 новых upper decisions/327680 native commands;все training jobs
завершены. JSON-export native float32 исправлен без изменения checkpoints.
Финальный pytest после этой регрессии:268 passed,1 skipped,6 warnings,
326,99 с. Все процессы обучения и проверки завершены.

[Разбор закрепления](calm-temporal-retention.md):награда различает успешные
и неуспешные большие спуски в99,58% пар,GAE —98,96%. Replay32 rollout
побитно воспроизводит конечные weights/RMSprop. Обучение частично есть:
на fixed winning states номинальная вероятность диапазона0,05–0,15
выросла0,00866%→0,10647%,но остаётся низкой. Малый LR ослабляет первый
пограничный регресс;локально измерен конфликт задач. Главный кандидат —
внешний необучаемый z обеспечивает основную часть удачного способа действия,
а его выбор не получает обучаемой вероятности. Единственная причина
не установлена;новых длительных обучений не запускали,аудиты завершены.

[Согласованные пробы выбора навыков](calm-temporal-exploration.md):на frozen
верхнем iid-пробы той же амплитуды дали1/64+2/64 успешных больших спуска,
коррелированные с tau1 с —19/64+24/64. Веса неизменны;это обнаружение,
не обучение. Реализована условная Beta-плотность с наблюдаемым состоянием
исследования и точным resume;при z0 старое управление сохранено.
Оба matched PPO-продолжения завершены по32768 новых решений:
успешные train-спуски20/68 против1/68,но без проб лучшие остались исходными
7/8 train/dev. Last persistent6/8 оба,iid5/8 train+7/8 dev.
Закрепления с улучшением базовой политики не получено;все jobs завершены.
Проверки:266 passed,1 skipped;единственный sandbox UDP failure отдельно
перепроверен успешно. Исторические модели и runtime не изменялись.

[Обучение верхнего над новым lower](calm-staged-upper.md) завершено частично:
best upper122880 —7/8 train/development,dev RMSE0,624 мм. Все удержания,
небольшие смены цели и большой подъём пройдены;большой спуск слишком медленный.
Полный stage0 не подтверждён;новые reaches/циклы/sine не обучались.
Checkpoint:`runs/calm_staged_upper/position_focused_lr/best.zip`.
Нижний strict best122880 frozen,опоры5/1/2 после288 native episodes+27 chart
episodes. Верхний4×128 SiLU/RMSprop,normalized value,rollout1024,100-мс решения.
Сужение Beta1→9 помогло точности;меньший LR дал ещё один train pass.
GAE1,velocity scale0,4 и conditional exploration с двумя LR полного gate не дали.
Witness на тех же lower/chart проходит8/8 оба;reward правильно ранжирует
его успешные спуски. [Расширенная диагностика](calm-upper-discovery.md):
256 frozen sampled episodes не дали успеха трудного спуска. Заданная
координата0,1 на1 с с возвратом прежней сети проходит оба перехода:
90,9%/100% в допуске. Это поддерживает гипотезу о недостатке длительных
согласованных проб;нового обученного upper пока нет.
Всего296960 actual upper decisions/1484800 lower commands;девять ветвей
завершены,обучения не работают в фоне.267 passed,1 skipped,последний прогон
412,32 с. Старое рабочее upper/demo сохранено;новый partial его не заменяет.

24 ноября по запросу владельца [лимит warm D-fit увеличен](calm-staged-protocol.md)
8192→32768, QA/plateau/LR/reward прежние. Продолжение с5120 без сброса
weights/optimizer/value statistics завершено в `runs/calm_staged_normalized_extended/seed0`,
лог `runs/calm_staged_normalized_extended_seed0.log`. Исходный запуск ниже сохранён.
D восстановился за20384 updates,подготовка дошла до65536. Основные7 подтверждены
дважды7/7 train/dev на114688/122880;нормировка value с первого rollout.
Расширенные9 получались полностью,но не удержались;итог196608,
`train_development_plateau`,last5/9 оба. Отдельная оценка best122880:
9/9 train/dev,RMSE2,221/2,273 мм,веса неизменны. Fast темп не освоен;
полный [отчёт с ограничениями](calm-d-budget-extension.md). Новый upper не обучался.
Тесты:266 passed,1 skipped. Нагрузка прежняя,все процессы обучения завершены.

По запросу владельца восстанавливаем [поэтапный протокол](calm-staged-protocol.md)
для новой попытки с нуля. Версия1 сразу canonical7/value normalization
остановилась на17408 по D QA:train3/7/dev1/7,RMSE6,96/7,93 мм.
Версия2 с исторической подготовкой и поздней нормировкой остановилась на3072
по D QA (`warm_quality_failure`), shape/canonical не запускались.
По уточнению владельца версия3 включает value normalization с первого rollout;
статистика сохраняется на всех стадиях. Проверена и завершена попытка с нуля:
`runs/calm_staged_normalized/seed0`, лог `runs/calm_staged_normalized_seed0.log`.
Один Torch/BLAS thread,nice19,ionice idle,affinity12,13.
Итог5120 transitions/value count5120,1193,84 с;400 принятых PPO updates,
28256 D updates с bootstrap/recovery. Последний PPO сдвинул коды в среднем
на0,620,ranking D упал95,45%→48,60%. После8192+8192 D-only updates:
real92,31%,wrong73,89%<85%,ranking92,52%;остановка `discriminator_quality_failure`.
Восстановление ещё улучшалось,поэтому плато PPO/D не установлено.
Shape/canonical/fast в исходной попытке не запускались;её процесс завершён.
В этой исходной попытке готового нового lower не было;продолжение описано выше.

[Аудит прежнего и текущего протоколов](calm-training-protocol-audit.md):
старые57344/40960 — дополнительные transitions уже обученной сети;
первый7/7 достигнут при общем124928. Однако fresh7 после131072 ещё не готов:
best2/7 train/dev, last2/7+0/7. У текущего E средний сдвиг кодов0,284 против
0,030 в успешном нормированном продолжении; после PPO падает ranking D,
затем D приходится восстанавливать. Это измеренная нестабильность интерфейса,
не доказательство единственной причины провала. Изменились также LR,
разброс исследования и накопленное состояние оптимизаторов. Следующая
предложенная диагностика — отдельная стабилизация E на найденных движениях.
[Matched свежие7/9](calm-repertoire-ab.md): А завершён по budget131072,
Б остановился по D QA на36864, общий7 pass0; равный конечный budget не достигнут.
Нового рабочего lower/upper нет; исторические рабочие модели сохранены.

[Совместный обычный/ускоренный репертуар](calm-tempo-joint.md):по просьбе
владельца повышенный fast gate заменён прежним общим phase-free критерием.
Прежний tempo lower проходит9/9 train/dev,но ускорение новых кодов не
подтверждается. Совместный fresh E/actor/critic/D с нормировкой value:
87040 narrow +29696 broad transitions,0/9,RMSE≈77→25 мм.
Wide остановлен по D-quality failure после8192 D attempts,не по плато
policy или исчерпанию полного бюджета. Новый быстрый навык не получен;
исходный compact upper сохранён. Все jobs завершены,260 passed,1 skipped.

[Отдельные быстрые нижние навыки](calm-tempo-skills.md):завершён ограниченный
опыт с прежними7 эталонами и двумя быстрыми переносами0→±8 мм за0,5 с.
Гипотеза —сделать быстрый отклик удобнее для upper,а не только физически
достижимым. Архитектура,физика,D/PPO и нормировка прежние;новые gate отдельно
проверяют скорость и торможение.65536+8192 новых transitions не дали fast
skills0/2;wide-регресс старых7/7→3/7,исследование остановлено на lower.
Sampled пики25–44 мм/с не закрепились как полный перенос с торможением.
Польза уже освоенного fast skill для upper ещё не проверена.
Проверки259 passed,1 skipped;прежний upper сохранён.

[Продолжение compact upper на движениях](calm-compact-motion.md):
замороженный lower с тремя кодами прежний. Более долгий PPO,velocity scale
0,4→0,02 м/с и продолжение GAE lambda1 дали14/14 development,на train
достигались13/14. Отдельного fast/slow lower repertoire нет,но его исходные
8-мм/1-с quintic эталоны уже имеют peak15 мм/с. Ручная train-only проверка
усиления v_ref2,25/2,5 проходит все6 motion случаев тем же lower/code chart.
Значит, оставшийся провал быстрого train-подъёма нельзя автоматически
объяснять отсутствием достаточного нижнего навыка. Эти пробы не являются
PPO-training или новой learned policy. Lambda1 остановлен по четырём stale checks;полного gate нет,
test новых motion случаев не открыт. Default no-D демо прежнее.

[Верхний над малым adversarial репертуаром](calm-compact-hierarchy.md):
выбраны3 известных train-кода; lower/E/predictor заморожены. Верхний PPO с нуля
после61440 решений прошёл дважды8/8 train/dev;финальные проверки57/57,включая
отложенные цели8/8 сRMSE0,713 мм,12-с удержания,толчки±0,25 Н и9 cross-start
случаев. Диапазон малый:±6 мм/1 кг,gate2 мм/10 мм/с. Это новый рабочий путь
задача→код→adversarial lower→мышцы без освоения lower всего каталога.
В первой серии синус и циклы верхний не освоил:три8192-пробы (rollout256/1024,GAE0,774/0,95)
остановлены по застою. Алгоритмический code-level upper на тех же кодах
проходит четыре из шести dev движений;для них проблема не в отсутствии lower
возможности. Результат этой серии был только позиционным;последующее обучение движений
описано выше. Jobs этой первой серии завершены,default no-D демо прежнее;
[проверки](validation.md).

[Поэтапное обучение с нормировкой](calm-value-protocol.md): завершена серия
320512 новых сохранённых main transitions. Малый набор подтверждён двумя проверками7/7
train/development; расширенный train достиг9/9, с повторением старых движений
также наблюдались9/9 development. Одновременное устойчивое сохранение всех
старых+новых случаев не получено. Потеря навыка преимущественно проявляется
в actor; возврат старого E её не устраняет. В пяти потерянных случаях текущий
D правильно предпочитает физическое исполнение старого успешного actor.
Накопительная ветвь остановлена по четырём retention-stale проверкам;
последняя8192-проба широкого исследования не улучшила её рекорды.
Старые данные реально40,19% production replay, но каждый PPO rollout покрывает
только7–9 из15 refs. Баланс покрытия и предотвращение забывания до регресса —
следующая гипотеза. Полного готового CALM lower пока нет; stage2/upper и
final-test закрыты. Все jobs остановлены, default no-D демо прежнее.
Проверки257 passed,1 skipped суммарно; [команды](validation.md).

[Нормировка value в CALM-подобном PPO](calm-value-normalization.md): matched
2×32768 новых переходов от одного checkpoint. Первый rollout побитово совпал;
raw воспроизвёл историческую базовую линию. Нормировка снизила медианную норму
critic-gradient 105,286→2,910 и увеличила принятые обновления 2067→2401,
но полного репертуара не дала: train 7/9→4/9, development 6/9→6/9,
dev RMSE 4,917→4,400 мм. Состав освоенных движений различается. Собственные
rollout EV нельзя выдавать за проверку на общем датасете. Нормировка существенно
меняет оптимизацию; отсутствие её эффекта заранее исключать было нельзя.
Следующая проверка этой линии — баланс value loss/ограничения градиентов,
отдельно от известного ограничения D-objective. Рабочее no-D демо прежнее,
upper не обучался, final test закрыт. Проверки:255 passed,1 skipped суммарно;
подробности в [validation.md](validation.md). Обе ветви завершены.


[Наблюдаемость и нижний CALM-репертуар](calm-observability-study.md):завершена
серия385024 новых PPO transitions. Добавление180-мс q/v-history,заморозка
E/D,active prior,меньший шум и16 env не дали полного repertoire. Исправлено
покрытие wrong-code negatives для медленных обратных движений:30→5 мм/с.
Canonical curriculum прошёл7/7 train/development дважды после57344 transitions,
но с грубыми перелётами;расширение диапазона32768 дало7/9 и6/9.
Парный native control проходит9/9 при том же code/D,но два development
недохода получают большую mean reward,чем точное полное движение. Последний
D при этом имеет real100%,wrong98,31%,ranking99,89%,direction100%.
Это конкретное ограничение quality gate,не доказательство глобального
оптимума бездействия. Серия остановлена на этом методологическом узле;
stage2/новый upper не обучались,final-test закрыт. Default рабочей no-D
hierarchy остаётся прежним;сводка тестов в [validation.md](validation.md).
Итого253 tests passed,1 skipped:252 в полном прогоне и1 loopback-тест
повторён отдельно после запрета сокета песочницей. Все jobs завершены.

[Аудит награды за циклы](calm-cycle-objective.md):frozen E/D оценены на40 native
эпизодах,полное движение рабочей hierarchy проходит8/8,mean RMSE1,339 мм.
При200-мс кодах full выше center-hold3/8 на активных участках;при2-с кодах8/8.
По discounted return всех12 с основной вариант предпочитает full7/8,но
во втором цикле —1/8. Это неоднозначность локальной objective,не доказанная
глобальная оптимальность неподвижности. Даже ideal full проигрывает half
в двух fast_up. Read-only проверка самой policy:0/8 для200 мс,2 с и causal
past-context;смена расписания не дала готового навыка. Training updates0.
Следующий шаг —управляемость нижнего репертуара по фиксированным кодам,
затем task-PPO верхнего уровня при достаточном диапазоне. Default прежнее.

[CALM:исследование и калибровка gate](calm-exploration.md):согласование reset
и уменьшение Beta-разброса увеличили совместимые окна первого rollout4→513
из1024. Начальный sampled RMSE19,555→9,849 мм уже без обучения,поэтому это
не выдаётся за выученное управление. Четыре PPO-ветви остановились после
1024–2048 transitions по нулевому classification threshold D.
Train-only калибровка при прежних85%/85% позволила пройти ещё32768 transitions
совместного PPO без остановок D:1056 D updates,2480 принятых SGD.
Raw reward сохранён. Final sampled1/16,RMSE8,194 мм;mean3/16,7,526 мм.
Полные reaches/cycles ещё не освоены;стоп по бюджету,не доказанное плато.
Исправлена pending seed/options queue SB3,exact replay подтверждён.
Следующая проверка —D-награда за полный цикл против неполного движения
при одинаковом коде. Default рабочей tracking-иерархии остаётся прежним.
Полный pytest245 passed,1 skipped,6 warnings;все jobs этой серии завершены.

[Полный PPO с покрытием/нормировкой D](calm-coverage-ppo.md):реализован opt-in
joint E/actor/critic/D с новым schema и точным resume. Corrected low-LR
прошёл16384 новых transitions;sampled0/16 и mean0/16,RMSE17,329/21,621 мм.
Контроль low-LR остановлен D-gate на5120 transitions,mean4/16;неравные
фактические бюджеты не выдаются за matched A/B. Старые данные/новые данные
на matched3072 с LR3e−4 тоже не дали пригодного навыка.
Новая панель D144 reference histories:corrected принимает100%,но в свежих
policy-пробах только0,25% histories близки к reference,94,08% reward<0,001.
Default tracking-демо прежнее. Следующий вопрос —перекрытие распределений
исследования/reference и calibration quality-gate,не новый позиционный reward.
Полный pytest241 passed,1 skipped,6 warnings;все запуски завершены.

[Методология D:покрытие,количество и R1](calm-discriminator-methodology.md):
завершены7 условий×2 sampling seeds,57344 D updates и27 новых native-эпизодов.
При3→33 conditioning-целях mean peak error4,625→0,659 мм;близкие negatives
дают0,114 мм. 4096→32768 negatives при том же покрытии не улучшили результат.
R1=5→0,05 увеличил reward gap на±1 мм с0,099 до1,046 без смены reward mapping;
контроль единиц подтвердил зависимость сглаживания от масштаба входа.
Native near ranking исходного D43,33%,dense94,17%,dense+near96,67%,less R1
100% на трёх диагностических целях. Это не подтверждение успешности PPO.
Рабочее tracking-демо не заменено;следующий шаг —полный набор движений,
покрытие conditioning и train-only нормировка D,без новой позиционной формулы.

[D на успешных движениях](calm-successful-motion-audit.md):рабочая tracking-
иерархия прошла26/26 текущих CALM train/validation задач,RMSE0,851 мм.
На156 физических эпизодах подтверждены ошибочное локальное ранжирование
исходного D и почти равная оценка продвижения/повторения допустимой начальной
паузы. Корректные состояния он при этом принимает в99,82% случаев.
Local-калибровка улучшает ранжирование смещения+10 мм с74,15 до99,34%,
но немного ухудшает принятие переходов. Все веса неизменны;нового обучения
PPO не было. Тогда следующим узлом была предложена адаптация generated/replay
к переизбытку статических фрагментов. Последующая проверка данных/R1 выше
разделила искусственность идеальных удержаний и общие ограничения D-награды.

[Контраст награды и локальное ранжирование D](calm-reward-temperature.md):
реализована карта `2 softplus(logit/T)` с сохранением ceiling20 и failure−10,
явным checkpoint-contract и запретом загрузки со старой семантикой награды.
Matched T=1/5/20 дали RMSE18,055/12,490/15,564 мм за16384 новых перехода.
Дополнительно train-калибровка D исправила максимум для+12 мм с+23,5 на+12,5 мм;
прежние quality thresholds сохранены. В опыте E/D фиксированы,а actor/critic
обучаются PPO. Best продолжения7,526 мм,last11,207 мм,phase0/13.
Остановка после двух последовательных ухудшений validation;нового устойчивого
нижнего исполнителя и нового upper эта серия пока не дала.
Best read-only audit:holds0/18,native совместимых окон8,92%,срывов0.
Полный pytest236 passed,1 skipped;все jobs серии завершены.

[Адаптивный D в CALM](calm-reward-quality.md): реализована проверка условной
награды перед следующим rollout, обучение до порогов, сохранение quality
contract и остановка при неприемлемом D. Изменение E заметно портит оценки;
восстановление возможно, но требует сотен/тысяч updates. Старое tracking-демо
остаётся выбранным; качество новой моторной policy оценивается отдельно.
Итог32768 transitions:D real100%,wrong86,54%,ranking99,0%;sampled
phase-tracking0/13,RMSE16,410 мм. Проверка постоянных hold-кодов тоже
не дала устойчивого управления. Новый upper не обучался. Следующий адресный
вопрос был в плотности scalar reward;адресные изменения и продолжение
описаны выше. Тогда полный pytest234 passed,1 skipped.

Завершён [двухуровневый вертикальный стенд](ase-vertical-stand.md) по
[плану кодов движения](ase-vertical-implementation-plan.md): задача→верхняя
нейросетевая policy→код→замороженный мышечный контроллер→native MuJoCo.
При1 кг/variant4 и целях±30 мм train20/20,validation20/20,test20/20;
scored RMSE validation0,665 мм,test1,066 мм. Длинные30-с программы4/4,
16/16 ненулевых внешних импульсов и4/4 controls, срывов0.

Есть ручные цели, синус, гладкий цикл, быстрый/мягкий подъём с обратным
спуском и последовательность удержаний. Окно, реальные события клавиатуры,
пауза, явный restart и закрытие проверены. Запуск локальной выбранной модели:
`.venv/bin/python3 scripts/demo_vertical_hierarchy.py --view`.
Default manifest и веса в ignored `runs/ase_vertical/`;один clone их не содержит.

Оба уровня обучены PPO, но полный репертуар получен после **train-калибровки
одного скоростного столбца весов actor**. Plain PPO достиг17/20 train,
19/20 validation;это не успех чистого PPO на всех движениях.
В этом выбранном контроллере adversarial discriminator не используется.
[CALM-серия с дискриминатором](calm-vertical.md) реализована отдельно:
полный путь E/actor/critic/D→frozen исполнитель→верхний task-PPO. Pilot
163840 lower transitions+16384 upper decisions завершён;верхний validation0/8,
на двух дополнительных noise-последовательностях тоже0/8. Новая policy
не заменяет рабочее демо. Mean/sampled режим явно входит в checkpoint contract.
Физика20-мс команд/40-мс транспорта и15/50-мс активации сохранена.
В прежней tracking-серии все jobs завершены;после её heldout test веса не менялись.
Полный pytest230 passed,1 skipped,6 warnings. Один seed, фиксированная масса,
утомление выключено;перенос на руку и повторяемость с другим seed не проверены.

Результаты завершённых исследований экономичности ниже сохраняются без изменений.

Выводы завершённой серии от13 ноября собраны в начале
[отчёта о накопительной экономизации](arm-accumulated-economy.md#выводы-для-следующих-опытов--2026-11-14).
Локальный выигрыш подтверждён; следующий этап — сохранение всего диапазона,
а не дальнейшее обучение только75°. Новых запусков обучения14 ноября не было.

Завершена [накопительная экономизация на одной цели75°](arm-accumulated-economy.md).
От прежнего10/10-мс parent,0,5 кг/плечо30°:11 принятых шагов подряд,
actual mean(a²)−15,07%,tail−15,13%,коактивация−8,73%,встречный момент−8,52%.
Локальные70/75/80→75° проходят3/3;RMSE0,226→0,471° в fixed допуске+0,25°.
Secondary после PPO даёт−14,34% при RMSE0,224° и меньшей ошибке каждого старта;
он выбран по локальным данным до transfer, primary критерий не менялся.
Выполнение использует собственные веса сети, без runtime-ослабления команд.

По22528 PPO transitions у weakening,контроля короткими раундами и непрерывного
контроля;всего67584 transitions,5280 PPO SGD,704 auxiliary SGD. Оба control
best=initial;continuous last дороже исходного на8,75%. На трёх принятых шагах
PPO реально исправлял ошибку без возврата всех усилий. Текущая слабая effort
reward не согласуется с допуском:у primary потеря позиционной награды в19,47
раза выше выигрыша от экономии на deterministic traces.

Перенос не прошёл:pilot19/20 primary,18/20 secondary вместо20/20;
known test9/11 и7/11 вместо10/11. Новые цели60/90°6/6 у обоих,20-с удержание75°
и два небольших импульса на75° пройдены,но появились регрессии15/125/130/135°.
Полный36-case gate не запускался после отказа retention. Default исходный,
все jobs завершены;после test веса не подбирались. Следующий этап — экономизация
нескольких целей с сохранением остальных навыков,а не дальнейшее ослабление75°.

Завершена [проверка ослабления команд](arm-weakening.md): собственные выходы
actor используются как auxiliary targets с согласованным уменьшением
встречного усилия, затем отдельно выполняется task-only PPO. Перебраны
auxiliary LR3e−5/3e−6 и сохранение активного момента-прокси в loss.
Всего20480 PPO transitions,1600 PPO SGD и159 auxiliary attempts.
Уменьшенный пакет изменения весов до PPO дал mean(a²)−1,95%,
коактивацию−0,95%, встречный момент−1,04%; pilot20/20 и строгий gate пройдены.
При выполнении дополнительного ослабления команд нет: изменились веса actor.

Дополнительные проверки кандидата:6/6 local test,35/36 прежних train+validation,
10/11 known test,3/3 удержания по20 с и8/8 небольших внешних импульсов.
Все прежние pass сохранены, но удержание30° ухудшилось с0,375° до0,738°,
что превышает строгий допуск+0,25°. Поэтому новая default policy не назначена,
цель≥15% экономии не достигнута. PPO после auxiliary частично возвращает
усилия и не исправляет gate; выбранный кандидат — результат auxiliary+backtracking,
не успех последующего PPO. Все jobs завершены. Следующая гипотеза — более
равномерное покрытие target angles с сохранением корректирующего поведения;
по итогам holdout повторной настройки не делали.

Завершён [опыт коррелированного остатка и коротких раундов экономизации](arm-correlated-exploration.md).
При одинаковых маргиналах на75° полезны42/64 correlated-проб против28/64
diagonal; средний100-мс return положителен на55–95°, отрицателен на125°.
PPO continuous/alternating по16384 перехода сохранили20/20 проверок,
но selected mean(a²) уменьшился лишь на0,000417%/0,001627%: практически
нулевой эффект, коактивация не снизилась. LR1e−5 оказался несовместим
с узким шумом(KL до40 после одного SGD);1e−7 позволил1923 SGD двух ветвей.
Диагностика выявила преобладание градиентов узких направлений над общим
расслаблением; это гипотеза ограничения оптимизации, не доказанная единственная
причина. Extended checks изменённых candidates не проводились из-за малого
эффекта. Демонстрационная policy исходная, все jobs завершены.

Завершено [сравнение согласованного расслабления антагонистов](arm-coordinated-relaxation.md).
В распределение команд встроена совместная смесь с корректной PPO likelihood;
контроль — независимые смеси с теми же маргинальными распределениями.
В физических пробах на55/75/95/125° квадрат активации через100 мс снизился
на30–31,5% при разнице угла менее0,025°. Matched PPO с replay33 заданий:
по65536 новых переходов, independent last20/20;1,113°;mean(a²)0,05893,
joint last20/20;1,492°;0,06564 против исходных0,796°;0,06016.
Joint увеличил mean(a²) на9,10%, коактивацию на6,23%; ни один обученный
checkpoint не сохранил прежнюю точность по quality gate. Best обоих=initial;
новая успешная экономичная policy не получена. Исходное демо сохранено.
В диагностике одиночных10-мс проб чистое направление расслабления дало
mean(a²)−1,52% за100 мс и положительную прибавку return. Со случайным
Beta-остатком joint дал8/64 экономных проб с положительным return против
3/64 independent, но в среднем скоростной проигрыш велик. Это не GAE;
причина всего обучения не установлена. Проверка согласованного остатка
выполнена в новом опыте выше.

[Дообучение на устойчивость и экономию при 10/10 мс завершено](arm-efficiency-10ms.md).
Исходный checkpoint:20/20 локальных/retention условий;0,796°,mean(a²)0,06016.
После скоростной стадии32768 и двух matched ветвей по65536: Control last
15/20;2,620°;0,07021,Effort last17/20;2,663°;0,06056. Последняя Effort
дешевле контроля на13,75%,но не исходной сети(+0,66%);нового допустимого
экономичного checkpoint нет. Все best остались initial,физика не менялась.
Дополнительная оценка неизменившейся policy:6/6 новых движений,3/3 удержаний
по20 с,35/36 прежних train+validation,10/11 известного test. Все jobs завершены.

Диагностика: асимметричный фильтр15/50 мс повышает среднюю активацию при
случайных командах относительно постоянного возбуждения с тем же средним.
В одном удержании75° без обучения Beta×16 уменьшила RMS скорости19,86→2,61°/s
и RMSE2,41→0,59°,mean-команды прежние. Это не новая выученная экономичная
policy. Эта диагностика использована в следующем опыте согласованного
расслабления выше; меньший разброс одинаков в обеих новых ветвях.

[Аудит экономичности](arm-tension-audit.md):старый parent допускает более
дешёвое управление —heuristic проходит те же45 условий с mean(a²) ниже
на37,5% в validation. У новой10/10-мс сети сильное встречное усилие:
на75° M_opp7,06 Н·м при net4,14 Н·м;0,5 кг,плечо30°.
Позиционные pass не означают экономичность. Новая reward/дообучение
в этом аудите не запускались;проверены282 эпизода,64000 решений.

Исходная сеть: [поэтапный прямой PPO с нуля при10/10 мс](arm-curriculum-10ms.md).
Программа начинает с0,5 кг,плеча30° и локальных переходов;LR3e−4→1e−4→3e−5→1e−5.
Переходы требуют deterministic gate и сохранения ранее освоенных условий.
Первые локальные задания освоены:9/9 train,6/6 validation;tail RMSE1,373°/0,945°.
Расширение диапазона:27/27 train;0,916°,8/9 validation;1,001°,physical failures0.
Test10/11;1,524°. Продолжение с LR3e−5 остановилось по плато после65536
переходов,best=parent. Всего425984 перехода;выбранная линия229376.
Один validation и один test проваливают промежуточную цель25°,которой нет
в train. Следующая гипотеза —плотность сетки целевых углов. Программа
остановлена перед добавлением грузов/ориентаций;они в этом10/10-прогоне
пока не освоены. Экономия усилий выключена.

Новая модель фиксированного стенда:
`runs/arm_timing/curriculum_10ms/angle_range/best.zip` с metadata.
Проверены0,5 кг,плечо30°,короткие4-секундные задания;GUI здесь не открывался.
[Команда демо,таблицы и остановки](arm-curriculum-10ms.md#сохранённая-модель-и-демо).

Предыдущий опыт: [прямой PPO с нуля при задержке/командах10/10 мс](arm-timing-10ms.md).
Сохранены прежние сеть, параметры PPO и локальный набор18/27/8 условий;
активация15/50 мс и физика1 мс прежние. Остановлен после262144 переходов по
validation-плато:0/18 train,0/27 validation,0/8 известных test;last test tail
RMSE17,432°. Best остался initial,полезный навык с нуля не получен.
Описанный ниже успешный checkpoint относится к прежним40/20 мс и длительному
предыдущему обучению,поэтому это не matched-сравнение влияния задержки.

Реализован физический стенд руки на скамье Скотта:MyoArm,один подвижный
угол локтя,закреплённая плечевая кость,шесть мышечных приводов. PPO выдаёт
возбуждения;MuJoCo рассчитывает движение с динамикой активации,
series-elastic сухожилиями и мягкими контактными оболочками.
Задержка/период команд:40/20 мс для прежнего демо,10/10 мс для нового опыта.
Положение плечевой кости и масса задаются между эпизодами. Linux-viewer
показывает кости,мышцы/сухожилия и телеметрию;подробная кожа/Flesh —будущая
[работа на десктопе](desktop-unreal-preacher-plan.md),не готовая UE-сборка.

## Последняя подтверждённая рабочая модель

Policy:`runs/arm_exploration/stall_audited_continuation/best.zip` с metadata.
Новые weights и исходные rollouts локальные ignored,в git не включаются.

| Набор | Пройдено | Средняя tail RMSE |
| --- | ---: | ---: |
| Train | 18/18 | 0,800° |
| Validation | 27/27 | 1,027° |
| Test | 8/8 | 0,670° |

Без случайного шума,physical failures0. Проверены короткие4-s задания в
локальной зоне локтя120–135°,наклоны плечевой кости115–155°,нагрузки0,5–2 кг.
Это не освоение всего диапазона движений/360° ориентаций. Test известен по
прошлым опытам,не является новым независимым holdout. Pass:≥90% последней
секунды с ошибкой≤3° и скоростью≤5°/s;начальный переходный процесс оценивается
отдельно. [Протокол,кривая обучения и ограничения](arm-stagnation-exploration.md).

Actor/critic —раздельные4×128 SiLU,без предиктора,PPO/RMSprop,LR1e−5.
При отсутствии прогресса в эпизоде detector расширяет Beta-распределения
команд,сохраняя средние;это не увеличение физического предела силы.
Последнее продолжение:114688 переходов,остановка по полному train+validation
gate,не по плато. Сохранены572 исходных учебных эпизода,raw GAE и изменение
вероятности выбранных действий после update. Награда —точность положения
на каждом шаге и штраф physical failure;экономия усилий пока выключена.

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_exploration/stall_audited_continuation/best.zip \
  --mass 2 --tilt 120 --initial-angle 135 --target 135 --view
```

Headless-запуск200 шагов проверен;новое GLFW-окно в последней проверке
не запускалось. Последний полный запуск кода:205 passed,включая UDP вне sandbox;
команды и результаты —[validation.md](validation.md).

## Попытка экономии усилий и следующий шаг

[Проведены две matched-пары](arm-effort-curriculum.md):коэффициент квадрата
активации0/0,1,LR1e−5(по65536 переходов) и3e−6(по32768).
Новой модели,сохранившей все pass и снизившей затраты,не получено;
best четырёх ветвей остался исходным parent. Последний checkpoint со штрафом
на меньшем LR дешевле своего контроля на4,40%,но теряет часть удержаний.
Это не принимается как успешная экономизация. Остаётся модель выше.

Native-пробы обнаружили колебания:в одном удержании RMS скорости control
вырос с0,779 до7,665°/s при нахождении в пределах3° от цели. Награда этой
фазы не оценивает скорость,а критерий pass оценивает;следующий обоснованный
опыт —сначала согласовать награду со спокойным удержанием у цели,затем
повторить экономию. В новой иерархии ниже уже реализована награда за ошибку
относительно эталонной скорости;экономизацию с ней ещё не повторяли.
Числа активации/утомления —proxies,не метаболические джоули/медицинская модель.
Опыты выполнены локально,последовательно,CPU12–15,nice19,ionice idle,
Torch/BLAS по одному потоку. Полный круг ориентаций и экономия остаются
дальнейшими задачами.

## Новая ветвь: иерархия ускорений

[Протокол и результаты](arm-acceleration-hierarchy.md). Покадровая траектория
положения/скорости/ускорения задаёт подъём, опускание, удержания, периодические
и асимметричные движения. Верхняя эвристика корректирует ускорение по ошибке
траектории и выдаёт его на интервал40–60 ms вперёд. Нижняя сеть не получает
целевой угол, фазу или имя движения; исходная физика не упрощается.
Диагностический распределитель мышечных усилий прошёл12/13 движений без
physical failure. Три PPO-попытки по65536 transitions не освоили задачу.
После supervised inverse-обучения и регулярной сетки холодных стартов:
11/11 train,5/5 расширенного validation,3/3 известных test;mean RMSE угла
1,075°/1,122°/1,136°,physical failures0. Нижний checkpoint:
`runs/arm_hierarchy/inverse_cold_grid/best.zip` и metadata,best update2000.
Вход нижнего уровня147 каналов;выход —шесть excitations,без predictor.
Проверены120–135°,1 kg,наклон120°,capacity1 при reset,короткие6-s эпизоды.
Это отдельная ветвь,не замена позиционного checkpoint;экономия не обучалась.

[Верхняя сеть также обучена](arm-neural-upper.md):151 вход,4×128 SiLU,
scalar Gaussian ускорения;нижний actor frozen. Вся neural hierarchy прошла
11/11 train,5/5 validation,3/3 известных test;RMSE угла1,030°/1,021°/1,043°,
failures0. Верхний PPO32768 не улучшил best:выбран imitation update1500.
Это обученные нейросети,но не успешное самостоятельное RL-освоение движения.
Default trajectory-demo теперь `runs/arm_hierarchy/neural_upper/best.zip` с
обоими policies внутри. Команды —в отчёте и README.
