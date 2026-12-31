# Карта проведённых экспериментов

24 декабря 2026: [MOTION-SIMILARITY-RANKING-01 v1.0](motion-similarity-ranking-results.md).
Новый reference-conditioned оценщик S, не adversarial D. Matched фактор —
семейные ordinal отношения при одинаковых данных/архитектуре/reconstruction/
initial weights/sampler; fresh seed 0/1. Пары plateau 13312/11264 на arm,
всего 49152 updates / 7,59 мин. Dev family 100% против 83–84%; physical best
509–514/518. Primary 37/39 у family против 38/39 у identity и 37/39 у initial:
преимущества семейной разметки по этой физической метрике нет. Исторический
D — не matched контроль. Контраст S fast_up/почти остановка вырос до 0,66
с initial 0,10–0,20. Новых PPO/physical transitions — 0; W/Naturalness pause.
Все best/last, графики, strict reload/independent scores сохранены.

23 декабря 2026: [FIVE-D-WASSERSTEIN-01 v1.0](five-discriminator-wasserstein-results.md)
и отдельный W01-SEMANTICS-01. Frozen E/policy, одинаковые native D/Adam/R1/data/
sampler, 4 ветви LS/W × best/last по 32 768 обновлений. Fast_up raw/affine order:
W — 37/39 против LS — 21/39, 31/39; стабильно 256…32768. Физический порядок
сырых оценок лучше в 4/5 семейств, но W std растёт до 56–70 тыс. Под fixed
up/down code выигрывают быстрые движения. Отдельно исправлена интерпретация
cross-code top1: смещения D(z) делают её ненадёжным критерием семантики.
PPO — 0; native weights сохранены, final scores независимо пересчитаны.
Остановка по сопоставимому бюджету, не плато; это не буквальная репликация WASABI.

23 декабря2026: [FIVE-D-DEGRADATION-01 v1.1](five-discriminator-degradation-results.md).
FD01/v1.0 остановлен assertion: ripple6мм/с выводил fast_down target
за допустимые−15мм/с. ДоFD02 зарегистрировано6→2мм/с, исходные файлы
сохранены. FD02:675 физических ветвей/30 375 переходов,75 exact replays,
согласованная синтетика иcross-score best/last под обоими frozen D/E;
0 PPO/D updates. Fast_up slowdown:reward order best20/18/1,last18/7/14
(correct/inverted/flat) на39 парах;raw-D тоже немонотонен. Mapping скрывает
различия, но не объясняет всё. Более гладкая награда от шума пока гипотеза.
Четыре графика,полные окна/счёты и независимый native пересчёт сохранены.

21–22 декабря2026: [FIVE-SKILLS-CONTINUATION-01 v1.0](five-skills-continuation-results.md).
Из K5S01/last188416: family-aware plateau, обязательное narrow после probe,
защита parent passes в best. Четыре цикла, +335872 transitions,
26240 PPO/149696 D, stop motor_plateau524288. Best237568=23/25,test9/10;
passes пограничные, last20/25,fast_up0/5. Best найден до wide probes;
временное расширение не дало устойчивого улучшения трудного навыка.
Архитектура/reward/физика/приёмка без изменений; parent/lower сохранены.

21 декабря: [FIVE-HOLD reward/credit/update audits](five-hold-reward-audit-results.md).
Отдельные протоколы: frozen77 ветвей/2310 переходов,48 пар одиночных команд/
2880 переходов,затем один native1024 раунд на диагностической копии.
Заметный drift получает корректный локальный reward/TD-lambda;8031 saved
GAE элемента повторены точно. В2 малодрейфующих случаях локальный D rank
неидеален. На копии80 принятыхPPO и456D updates,mean hold улучшился7/7,
исходныйparent/lower не менялся. Финальный probe основной линии сопровождался
регрессом hold M0,0170→0,0494 при улучшенииglobal M0,2396→0,2218.
Это не изолированный A/B noise и не новый успешный репертуар.

20 декабря: [пять навыков вместо синусоиды](five-skills-study-results.md).
K5T01/K5R01/K5S01 — три заранее оформленных протокола; один канонический M
на hold/up/down/fast_up/fast_down при разных q, без фазы/скользящего окна.
Frozen lower2×32SiLU/5мс, middle2×128SiLU/20мс, D-only LS/AMP reward,
PPO/RMSprop с default стадиями. Absolute q*: D plateau118784, last3/25;
relative q*: motor plateau139264, last20/25; relative + prepared starts:
motor plateau188416, last22/25, test8/10, sampled135/160, M0,221751.
На общем139264 M2,194678 против0,237792. Последний fast_up2/5 из покоя
и1/3 из prepared states; полноценного репертуара ещё нет. Нижний oracle35/35,
веса неизменны. Каждый финальный аудит:390 physical cases/15600 D rewards/
10 exact replays; latest full426passed/1skip/1sandboxUDPfailure.
Источники/корпус/протоколы сохранены с SHA; generated ignored.

19 декабря: [Независимый MC-аудит критика KFD01](fixed-code-critic-mc-results.md):
8 состояний × 8 продолжений текущей k81 policy, 64000 решений, без bootstrap V;
физических отказов и optimizer updates 0. На шести естественных состояниях
V32,64…36,85 против MC15,79…57,83. Контрфактическая пара одинаковых
ощущений/физики даёт V36,19 для обоих, но MC28,30/50,21 при разных внешних
фазах эталона. Подтверждена скрытая неоднозначность награды по текущему входу;
единственная причинная роль критика в провале актора не доказана.

18 декабря: [KS-FIXED-DIRECT-01 v1.0](fixed-code-direct-results.md).
Matched KRD01 fresh initialization/state/constant M/z;единственное изменение
motor reward —time-aligned C50 вместо D. D сохраняется observer,E frozen;
first1024 observations/actions/q/v точно совпали с KRD01. Native preflight
oracle4/4 иexact next1024PPO+D resume прошли. Main motor_plateau139264,
все18 controls0/2,bestinitial M0,975578,last1,159728. Final best/last
mean0/2,extra0/2,sampled0/32;last замирает на+8,074мм. Учебный C50 mean
initial0,501942→last0,688094;clipped training costs0%. Все10880 PPO updates
приняты,KL rollback0;D+64384,QA passed каждого rollout.43,35мин train wall.
108 independent metrics/8 native replays/30240 D rewards/139264 direct
reward иconstant-M rows проверены. Lower/E/source hashes прежние.
Замены D reward недостаточно;представимость движения сетью не опровергнута.

18 декабря: [KS-READY-D-01 v1.0](fixed-cycle-ready-d-results.md).
Один постоянный M/z,без внешних часов/фазы;fresh actor/critic seed0,
прежний default RMSprop/LR/noise schedule,pretrained D/R1=0,5 иfrozen E.
Online D сохраняет physical holds,stable signs/margins/jitter/far QA.
Stop motor_plateau139264;best24576,M10=0,858926 против initial0,975578,
mean0/2,extra0/2,sampled0/32;last M0,883505,те же нулевые success counts.
D ready после всех136 rollouts,64704 новых D updates;10364 acceptedPPO,
15 partial KL stops,raw V>100 не наблюдалось. Неподвижный хвост32768
получает reward≈0,050:старый hold false-positive исправлен на этой траектории,
автономный цикл не освоен. Lower oracle4/4,E/lower unchanged.
Это весь пакет изменения D-протокола,не изолированный R1 causal A/B.

17 декабря: [KF-D-R1-01 v1.0](fixed-cycle-r1-sweep-results.md).
Только R1=0/0,05/0,5/5;12 D-only copies,три sampling seeds,общие исходные
weights/Adam moments/augmented replay+holds. q/v scales неизменны,normalized
native std0,0884/0,0992. Stable readiness требует tail3 и6/8 passes плюс
class signs/reward margins/jitter;q±0,1мм/v±0,2мм_с только diagnostic.
Stable dev seeds3/3,3/3,3/3,2/3;updates до stop соответственно5,1…5,6k,
13,6…13,8k,20,5…23,3k,28,7…32,8k. На одинаковых4096 увеличение R1 замедляет
fitting. Выбран0,5 по predeclared tail QA/dev LS;locked test3/3 против control0
также3/3. Новые q25/q75 holds100% negative,oracle reward0,994…0,999;
real raw-noise p95 |ΔD|0,000703 против0,032213 у0 на last разных длительностей.
R1=5 clean classification3/3,один noise p95.057>.05 budget stop;не plateau.
212992 новых D updates/2203,63с fit wall;PPO0,все parent/frozen hashes прежние.
Literal Adam parity,264 exact best/last score panels,1480 новых physical
histories,42 test score panels и144 Adam counters проверены.

17 декабря: [KF-D-AUDIT-01 v1.0](fixed-cycle-discriminator-audit-results.md).
Заморожены E/actor/critic/lower,0 PPO.4 D-only ветки изодних last weights/
Adam moments;факторы R1=5/0 и replay/physical holds. Исходный D:real100%,
replay97,14% правильных знаков,но center hold false-positive100%;R1/LS
градиенты на фиксированном batch cosine−0,996. Без R1 знакомый replay fit
улучшился,holds остались положительными;снятие R1+holds дало best3968 QA True:
real reward0,95451,holds0,34549/0,12670/0,60848,oracle0,94738. Last4096 QA False
из-за25/28 вместо26/28 real-positive;best/last обе показаны. Это классификация
одного цикла и контрпримеров,не новый PPO. Всего13312 D-only updates/149,21с;
loss/Adam parity,7157 physical history reconstructions,44 reward checks,
88 checkpoint score replays. Original ZIP/политики/sources сохранены.

17 декабря: [KS-FIXED-CYCLE-01 v1.0](kinematic-fixed-cycle-results.md).
Один неизменный M42→z8,без clock/phase во входах;autonomous conditional LS D
reward,3-cycle external metric с одним global phase shift. Fresh default
schedule выполнен полностью,stop motor_plateau139264,все controls0/2.
Best остался initial;last q10,756мм/v11,024мм_с,M2,9291,mean0/2,extra0/2,
sampled0/32. Frozen lower oracle4/4,q0,257/v0,777;lower unchanged.
Read-only probe:real cycle D reward0,809,settled center hold0,812 — награда
не обеспечивает преимущество циклу. Это не изолированная причина провала PPO:
last фактически имеет D reward0,727.9886 acceptedPPO,20 partial KL,D1208.
Native exact resume и final replay,constant M/z и физические метрики проверены.
Ранее KS01/KB01 учили слежению с rolling code,не autonomous constant code.

17 декабря: [KS-SINGLE-BURNIN-01 v1.0](kinematic-skills-burnin-results.md).
Pure100мс policy prefix вне PPO/GAE/D transitions,та же одна синусоида,
120 scored решений и полная физика. Fresh default RMSprop/LR/k,без изменения сети.
Success24576,best16384:2/2 основных и1/1 extra starts,q1,895/v4,403,M0,20196.
Старая best с тем же прогревом M0,22834:новое обучение улучшило на11,55%,
но сам новый режим оценки уже снижает историческую M0,35277; окна не смешиваем.
Стартовый рывок остаётся,wide-noise0/32. Physical overhead1025 на24576scored,
1817PPO/1 partial KL rollback,D568;lower unchanged. Native exact resume и
first3072 replay,70 independent metrics/4 final replays/85 integrity checks.
Прежняя линия сохранена; один seed, не проверка многозадачного репертуара.

16 декабря: [KS-SINGLE-01 v1.0/v1.1](kinematic-skills-single-results.md).
Fresh один `train_sine_1` в motor sampler и bank E/D, прежние1024/128/10,
direct C50 reward, frozen5мс lower/full40. Default discovery LR3e−4/k1
дал mean2/2 на16384 и24576→success;best M10=0,35277 вместо initial1,97522,
q2,031мм/v6,819мм_с;start45 тоже passed. При training noise0/32 обеих final
policies; consolidation не наступила. Первое v1.0 D bootstrap остановлено:
0 eligible wrong-reference pairs→NaN, motor PPO0. v1.1 отмечает такую QA
not_applicable, сохраняя физическую QA и motor PPO. Main1783PPO/2 partial
KL rollback,D504;oracle3/3,exact next1024 и70 metric/4 native final checks.
Один эталон обучаем, но это не matched доказательство причины multi-skill плато.

16 декабря: [KS-EXPLORE-AUDIT-01 v1.0/v1.1](kinematic-skills-exploration-audit-results.md).
Точный диагностический replay двух KS-LAMBDA веток, по 32768 поздних решений;
272 общих native начала/ветку, feedback mean shadow без вмешательства в PPO.
Sampled gate 19/272 и 20/272 против mean 3/272 и 1/272; по 24 эпизода с
уменьшением C50≥10%. Успехи преимущественно пограничные holds +18 мм;
ни одного asymmetrical. Исследование узкое, закрепление смешанное: немедленная
плотность записанных полезных действий выросла у 9/24 и 11/24; финальная
mean-policy не повторила шесть выбранных примеров каждой ветки в пределах gate.
Все 64 native audit rounds, доступные hashes и 1096 физических metric checks
совпали; source/weights/lower сохранены. v1.1 исправила только допуск независимого
GAE float64/float32; первая неудачная диагностическая попытка сохранена.

16 декабря: [KS-LAMBDA-01 v1.0](kinematic-skills-lambda-results.md).
Matched warm λ.95/1 от fullbankbest204800, raw unit code, прежние
RMSprop/Adam/value statistics/RNG/FIFO; LR7,5e−6/k81 без нового discovery.
Обе motor_plateau237568,+32768 решений/+2560 acceptedPPO/+256D;
M32 initial2,64552→2,90310/2,81008. Train0/24 иtest0/8 обеих.
Bestλ1 212992 улучшил M32 всего0,0215%, noisy test14/128 против8/128.
На last±1мм holds actual ΔGAE согласуется с ΔG в4/6 против6/6 условных
средних: λ1 устраняет локальную инверсию, но не учит полный репертуар.
V не исправлен: A95 на том же λ1 critic снова инвертирует+18мм.
Контроль exact historical fullbank policy/D, native preflight/strict resume,
160 independent metrics/32 exact native replays и full suite с isolated UDP
repeat завершены. Исторические sources/weights/lower сохранены.

16 декабря: [KS-CODE-NORM-01 v1.0](kinematic-skills-code-normalization-results.md).
Matched warm raw/standardized от fullbankbest204800; initial функция сохранена
affine reparameterization, общий fresh RMSprop/first-layer double; фиксированные
train-only mu/sigma, E обучаемый, D raw-code observer. LR7,5e−6/k81/lambda.95
и физика прежние. Обе ветки motor_plateau237568,по32768 новых решений:
M32 initial2,64552→raw2,92803/standardized2,90070. Best initial в обеих;
train0/24/test0/8, sampled best test8/128; last dev6/8/7/8.
Приняты все2560 новых PPO minibatches каждой ветки, D+256; clipping KL не
объясняет отсутствие прогресса. Практического улучшения от нормировки нет
в этом режиме продолжения; fresh training не проверялось. Full pytest,
native exact resume обеих веток,160 metrics/32 exact final replays завершены.

16 декабря: [KS-REWARD-AUDIT-01 v1.0](kinematic-skills-reward-audit-results.md).
Frozen fullbank best/last:324 physical forks,72 sampled пробы; прямая reward
пересчитана, clipping0/failures0. На+18мм24/72 локальных сравнений ±1мм
каждого снимка имеют противоположные ΔG60/ΔGAE; у частей от награды
инверсий нет. На−18/0мм локальный порядок сохранён. Sampled8seeds также
подтверждают инверсию на+18мм. Native122/1024 raw V выше return ceiling100.
Один PPO раунд на копии1024/80 accepted (KL0,01009), exact native control
с тем же policy hash; correlation A/Δlogp+0,258. Mean hold G улучшился12/18,
ухудшился6/18: дефект GAE не означает случайность каждого обновления.
Source/working weights сохранены, новая основная линия не запускалась.

15 декабря: [KINEMATIC-CODE-DECODE-01 v1.0](kinematic-code-decoding-results.md).
Frozen E best204800/last237568 fullbank1,0 motor/0 D updates. Учились только
пять supervised readouts:raw/normalized z8 и raw42 control,2×128SiLU/RMSprop.
Best E normalized current train q/v0,129мм/0,281мм/с,dev1,457/0,785,test1,142/0,923.
Strict three-horizon decoder gate12/12,0/4,3/4; raw42 control16/16+test4/4.
Normalization на общих4096 updates при одинаковом LR даёт13,7×/13,0× меньше M.
43008 head updates,109,87с;4 plateau/1success,220 независимых clip metrics,
exact reload всех5 heads. Рабочие checkpoints/source hashes/counters неизменны.
Информация о train целях есть; успех управления и польза нормировки для PPO
не установлены. Графики/протокол/ограничения —по ссылке.


15 декабря: [SKILL-KINEMATIC-DIRECT-01 v1.1](kinematic-skills-full-bank-results.md).
Продолжение last204800 с train24+dev8 вместо dev-only мониторинга/selection/
success/plateau; архитектура/reward/данные/LR/шум прежние, состояния сохранены.
Motor plateau237568,32768 новых решений; M32 2,6455→2,9031, best initial204800.
Parent→last:train0/24→0/24,dev8/8→7/8,test0/8→0/8,noisy test8/128→0/128.
Новые2560 accepted PPO/0 KL rejected,D+256. Все финальные проверки завершены,
80 metric checks,16 exact replay,1920 external-code decisions; lower unchanged.
Правка мониторинга устранила ложный success, полного репертуара не дала.


15 декабря: [SKILL-KINEMATIC-DIRECT-01 v1.0](kinematic-skills-direct-results.md).
Однофакторный контроль KSC1: motor reward D→прямая квадратичная q/v reward;
E/actor/critic, данные, PPO и frozen muscle controller прежние, D наблюдатель.
На общем139264 dev M6,660→0,421. Stop204800 по двум dev8/8, не full-bank plateau.
Best188416 train0/24,dev7/8,test0/8; last train0/24,dev8/8,test0/8.
Train M8,178→3,409, test1,588→2,758 (best); полного репертуара нет.
Один seed, lower unchanged; final mean/noisy и80 metric/16 replay/1920 code
checks завершены. Выявлено ограничение мониторинга: success/selection
используют только dev8, не train24. Новый протокол ещё не запускался.


15 декабря: [SKILL-KINEMATIC-CALM-01 v1.2](kinematic-skills-calm-results.md).
Fresh CALM E+conditional LS D поверх frozen малого q/v lower MKR1.
Middle20мс→q*/v*,lower5мс→excitation; полная прежняя механика.
Motor plateau139264, best98304:train4/24,dev0/8,test2/8; noisy test32/128.
M dev8,486→6,600, failures0; репертуар не освоен. Нижний native40/40 сохранён.
Final best/last,80 metric checks и16 exact physical replays завершены;
state+code inference совпал на1920 решениях. D грубо предпочитает native
history в99,884% пар best; полезность локальной reward/advantage требует
отдельного контроля. Третий уровень не обучался; графики в отчёте.

14–15 декабря: [MUSCLE-KINEMATIC-REWARD-01](muscle-kinematic-reward-results.md).
Контроль MKE1 сохранён; единственное изменение learning reward speed10→50мм/с,
при тех же error-input goals/весах на старте/физике/данных/PPO и M10/pass.
Fresh MKR1 success229376:train24/24,dev8/8,test8/8,transfer40/40,noisy128/128.
Test q0,933мм,v1,907мм/с. Улучшились и положение, и скорость; вместо отказа
по плато получен подтверждённый успех на32/32 дважды. Один seed, не весь скелет.
После lower audit подготовлен новый format/стык CALM v1.2; его результат — выше.


14 декабря: [q/v малый мышечный регулятор](muscle-kinematic-error-results.md).
После замечания о некорректном независимом задании двум антагонистам:
fresh q*/v*→2 excitations, actor2×32 SiLU, critic4×128, control5мс/full40.
MKP1 absolute goals plateau589824,best20/32 train+dev,transfer25/40.
MKE1 меняет только координаты целей на ошибки при тех же начальных весах,
данных и PPO: plateau557056,best26/32,transfer32/40,M0,44323 против0,63887.
Test best6/8 у обоих; last MKE1 test8/8, но train+dev хуже, он не выбран по test.
Local±5мм probes6/16→13/16. Два strict replay audits по120 случаев прошли;
новый CALM не запускался, нижний ещё не покрывает полный выбранный банк.


10–12 декабря: [ASE-REPRO-01](ase-reproduction-results.md), самостоятельное
повторение алгоритма ASE2022 на прежней мышечной физике. По pinned исходнику
восстановлены случайные sphere codes, unconditional D, motion-posterior q,
joint updates и точные normalization/sampling операции rl-games1.1.4.
Первый1.0 run прерван технически113664; fresh1.1 завершён по M-plateau589824,
best393216. Mean test precision53%/coverage47%, stochastic≈4%/12%; failures0.
Найдены управляемые переходы к code-dependent равновесиям, полного gate нет.
Продление6с не обнаружило скрытого широкого репертуара; upper не обучался.
Протоколы, source parity, value/code diagnostics и оговорки к plateau —по ссылке.

7–8 декабря: [ACC-DIRECT-STYLE-01](direct-acceleration-style-protocol.md).
Новая схема с прямой a-error reward нижнему и q/v D для верхнего;
последовательные gates L0→L1→D→upper. L0 success622592 перехода,
best NRMSE0,266; L1 plateau843776, best dev/test1 из27,train0/45.
Переход к q/v D и upper закрыт: репертуар не освоен. Перекос масштабов
ускорений и калибровка V —кандидаты следующего отдельного исследования.
[Фактический журнал](direct-acceleration-style-results.md).

6 декабря: [ACC-CODE-DECODE-01 —supervised readout замороженных кодов](acceleration-code-decoding-results.md).
Отдельные11→2×128 SiLU→3 восстанавливают ускорения интервалов0/40/80мс.
Один native профиль, код неуспешной policy: test NRMSE0,032; только фаза0,032.
Те же девять short-профилей: code0,039,one-hot0,037,phase0,933.
99840 supervised updates,0 PPO/D; бюджеты/plateau/пороги заранее записаны.
Best/last строгая проверка18 панелей; исходные E/actor/V/D не менялись.
Это known-reference interpolation, не перенос на новую физику или новые z.

5 декабря: [ACC-WIN-DEBUG-01 —feedback критика](acceleration-window-debug.md).
Два frozen motor parents, точный SB3 rollout/GAE replay; парный critic-only
контроль на одних данных. Native boundary V417→24041 за2560 updates;
MC continuation target при том же бюджете даёт144 против observed≈133.
Нулевой boundary стабилен, но меняет смысл на конечный эпизод. Нормировка
сохраняет raw V; float64 recurrence не меняет знаки centered advantages.
Измерен слабый D reward на actual окнах: std0,000234 у best. Actor/E/D
не обучались; motor checkpoints прежние. Новый полный PPO с непрерывным
сбором данных ещё не запущен. Протоколы1.0/1.1 и журнал фиксировались до runs.

5 декабря: [ACC-WINDOW-01 —широкие окна без reference phase](acceleration-window-protocol.md).
Новый runtime, один прежний native-reference/старт, PPO с нуля по1.0.
Завершён по motor_plateau на139264 переходах,330624 D updates; все136
D fits ready. Best65536: M0,564941/coverage4 из11; last93,693177/0 из11.
Ненулевая динамика появилась, но gate не пройден; sampled best0/16.
Найдена расходимость raw V до1,99e12 при почти неизменном reward≈61,5
за эпизод: bootstrap начинает доминировать в targets. Причина требует
отдельного контроля границы эпизода; новая версия пока не запускалась.
Precision/reload/следующие обновления на двух actual копиях проверены.
До запуска [fixed-phase линия закрыта](acceleration-phase-study-conclusion.md);
её результаты сохранены, полный PPO ACC-LS02-PPO снят с плана без запуска.

4 декабря: [ACC-TIME-ALIGN-01 — время и форма ускорений](acceleration-time-alignment-audit.md).
Frozen D/E,10 синтетических сигналов и10 настоящих физических controls,
одна bounded affine alignment всей траектории. Задержка120мс даёт M3,062
по часам и≈0 после выравнивания, нуль остаётся1. Но D по полному return
всё ещё предпочёл движение нулю; гипотеза о глобально более выгодной
неподвижности в этой панели не подтвердилась. Best/last не являются просто
запаздывающими точными формами. Обучение0; source-pinned runtime прежний.

3 декабря: [ACC-REWARD-UPDATE-01 — источник награды и реальные обновления](acceleration-reward-update-audit.md).
Два frozen родителя best/last,4 независимых1024-step блока на каждого,
одни данные/weights/optimizer для D-MC, physical-MC, shuffled-MC и отдельного
штатного PPO.8192 motor transitions,0 D updates; sampled ошибки улучшены
8/8 при physical-MC,4/8 при D-MC и4/8 при штатном PPO. Последний в среднем
ухудшает исполнение. D содержит полезную информацию, но не обеспечивает
стабильного направления; строгий причинный вывод пока о локальной замене
награды в MC, не об одном критике и не о сходимости всего метода.
32 mean snapshots и8 повторов optimizer совпали точно.

3 декабря: [ACC-D-LS-02 — дополнительное обучение D](acceleration-discriminator-training-protocol.md).
Две frozen копии ready/last, по32768 новых D updates, без PPO/смены sampler,
разметки, reward или replay. J уменьшился на62,1%/33,9%, но физическая
градация не улучшилась: близкие ошибки56,71%→53,15% /55,49%→55,47%.
Грубое полное ранжирование ready77,62%→64,97%, last85,99%→85,18%.
Закончены по фиксированному диагностическому бюджету, не plateau;
QA в конце пройден. Source/parent/policy/replay hashes, Adam counters и
strict reload monitor/ранжирования проверены. Полный PPO нового протокола
не запускался; новый допуск по стабилизации J остаётся кандидатом.

3 декабря: [ACC-LS-RANK-01 — frozen final D](acceleration-final-discriminator-ranking.md).
121 физическое исполнение:85,99% правильных полных пар,55,49% близких
ошибок в одинаковой фазе; mean-only50,13%. Есть физические инверсии уже
до critic/GAE. Это отдельная диагностика, не новая motor policy.

2 декабря: [ACC-D-LS-01 — квадратичная ошибка дискриминатора](acceleration-least-squares.md).
Fresh LS lower с теми же initial tensors/источниками, что ACC-B01;
единственная ручная замена — D BCE→MSE с labels±1. Reward T20 и остальной
протокол сохранены. Частичный успех: best profile MSE0,599836 на114 688
вместо initial1,000442 у BCE; общий139 264-step срез0,628 против1,152.
Stop motor_plateau188 416,14 720 принятых PPO updates/0 rejects,
30 976 D updates/184 passed fits. Профиль не освоен, last noisy MSE6,206.
Одинаковые физические пары: last D обоих вариантов8/16. LS уменьшил
частоту почти нулевой награды ранних случайных проб, но не улучшил
физическую градацию. AMP reward mapping/VDB/float64 likelihood не добавлялись.

2 декабря: [аудит переходов ускорительного lower](acceleration-transition-audit.md).
Отделены reward, GAE, numerical likelihood и фактические weight updates.
Уменьшение ошибки в sampled transition188 снижает D-return/GAE,
а исходное действие получает+8,34% вероятности после штатного PPO train.
При k729 float32 Beta log_prob даёт ложное изменение ratio до9,83%
без обновления весов; float64 расчёт likelihood существенно точнее.
3072 записанные команды полностью воспроизвели observations/rewards/GAE.
Слабая фазовая специализация измерена, но не доказывает нехватки ёмкости:
matched initial preview имеет сходные градиенты и впоследствии учится.
Это диагностика старых checkpoint, не новое полное обучение или исправление.

2 декабря: [ACC-B01 по зафиксированному протоколу](acceleration-protocol-baseline-results.md).
Fresh code+phase lower, один native-профиль/старт, прежняя физика/D reward.
Все стадии PPO-MUSCLE-1.0 и одна noise probe; stop motor_plateau139 264,
не бюджет1 048 576. Last active NRMSE1,066,k формы0,012; best initial.
Все136 D fits passed,21 120 D updates;5214 принятых PPO updates,96 KL rejects,
3 запланированных backoff. Подготовка сама не обеспечила освоение профиля.
34 строгих mean/sample replay и source/protocol/monitor audit точны;
320 проверок с отдельным UDP retry,1 skipped. Менять несколько факторов
в следующем опыте без отдельного плана не требуется.

2 декабря: [общий протокол PPO-MUSCLE-1.0](training-protocol.md) и
[правила протокола отдельного исследования](research-protocol-template.md).
Документированы бюджеты, plateau, LR/Beta schedule и журналирование
отклонений до их применения. Подготовлена серия
[ACC-LOWER-BASELINE-01](acceleration-protocol-review.md) с
[журналом](acceleration-protocol-journal.md). После реализации отдельного
runner и проверок strict resume ACC-B01 запущен с нуля, discovery3e−4/k1;
итог —в отдельной записи выше. Параметры исследования и старые runtime не менялись.
Архивы сохраняют свои действительные параметры; новое сравнение с ними
не объявляется изолированным эффектом LR, шума или ускорительных целей.

1 декабря: [санити-чек одного физически достижимого ускорительного профиля](acceleration-native-single-sanity.md).
Vertical variant4, прежние40мс transport/активация/упругость, один профиль,
старт и темп. Эталон — запись native исполнения, точный повтор подтверждён.
PPO с кодом+фазой не освоил профиль ни через D, ни через прямую a-error
награду:98 304 перехода до plateau в каждой ветви, NRMSE около1.
Явные a-goals на0/40/80мс, вычисленные из того же заданного профиля,
позволили прямому PPO пройти три проверки за32 768: active NRMSE0,222,
k0,931. D+preview дошёл до бюджета262 144; best176 128 проходит численные
критерии с active0,281,k0,789, но три проверки подряд не получены.
Учительских возбуждений/градиента через физику нет; признаки
добавлены actor и critic одновременно. Это результат одного случая,
не готовый кодовый интерфейс upper и не обобщённый репертуар. Восемь
best/last рядов strict reload совпали полностью;318 проверок с UDP retry,
1 skipped. На одном frozen D подтверждено предпочтение менее точной
физической нейросетевой траектории, а не только synthetic perturbations.

1 декабря: [переобучение lower на коротких ускорительных эталонах](calm-acceleration-short.md#итог-полного-обучения).
Девять профилей без длинного нулевого дополнения. После исправления
terminal bootstrap — новый старт с нуля; на 392 192 продолжен с меньшим LR
и сохранением обоих optimizer. Критерий застоя исправлен на aggregate MSE.
Завершено по плато на 646 144; 253 952 свежих refinement, не верхний бюджет.
Новый репертуар не освоен: mean test MSE trained 0,944 против initial 0,943,
быстрый transfer k≈0,05. Частичное улучшение среднего ускорения не означает
воспроизведения формы. Global best — initial; test открыт после выбора.
313 проверок прошли с UDP retry, 18 физических рядов strict reload совпали.

1 декабря: [короткие эталоны ускорений](acceleration-hierarchy-contract.md#короткие-ускорительные-эталоны).
Отказались от длинного нулевого продолжения, унаследованного от задачи
достижения положения. Следующий протокол сохраняет девять профилей,
искусственные плато/окно реакции исходно порядка100 мс физического времени.
Это запись решения до реализации; его последующая проверка обучением
описана в предыдущем пункте.

1 декабря: [доля движения и нулевого хвоста](calm-acceleration-reward-audit.md#1-декабря-доминирование-нулевого-хвоста).
Повторная обработка финальной панели5×64: движение25%, нулевой хвост65%.
Хвост перекрывает выигрыш эвристики над policy; равная масса фаз меняет
разность discounted return−1,839→+1,264. Но более точная эвристика уступает
промежуточной даже внутри движения, так что балансировка не чинит всё D.
Исправлен учёт граничного интервала0,2 с в фазовой таблице:10/25/65.
Физика/веса/PPO не менялись; записан следующий контроль баланса фаз.

1 декабря: [результаты по самим ускорительным профилям](calm-acceleration-profile-results.md).
Повторная обработка best9 во всех99 контекстах, last9 neutral,32 срезов
single-обучения, финальных16 sampled и панели5×64. Координата, скорость
и reward не входят в метрики. Обнаружено частичное освоение среднего
ускорения без временной формы, отсутствие transfer waveform и преобладание
систематической ошибки над шумом. Новых симуляций/PPO updates0.
Метрики, CSV и32 среза сохранены в ignored runs/acceleration_profiles_audit/.

1 декабря: [разделение целей и аудит best/stop](acceleration-hierarchy-contract.md).
Награда ускорительного lower и D labels не содержали q/v целей; в single
runner они входили в practical success, best и сброс plateau counter.
Повтор32 сохранённых validation решений без q/v оставил best/stop131072.
Общий nine-profile runner уже выбирал по ускорениям. Оценку lower отделили
от достижения позы верхним; q/v сохранены диагностикой. Установлено также,
что старый строгий acceleration gate даёт0/64 успешных noisy исполнений
даже у диагностической эвристики; непрерывные a-errors остаются обязательными.
Моторного переобучения нет, исходные contracts сохранены.

30 ноября: [аудит награды ускорений](calm-acceleration-reward-audit.md).
Сохранённые192 эпизода и320 новых native исполнений, пять причинных
контроллеров, связанные Beta seeds, фиксированные E/D. D/T20 может
предпочитать худшее ускорение; чувствительность к одинаковой ошибке
различается по фазам примерно в9,5 раза. T5 помогает сравнению с policy,
но не всей градации. Проверка порядка synthetic errors и небольшой margin
недостаточна для допуска длительного PPO. Четыре D-only продолжения
по4096 updates, с replay/без нового replay и двумя seeds, этого не исправили;
все synthetic gates passed. Моторные веса не обучались,304 проверки
прошли с отдельным UDP retry.

30 ноября: [одиночное дообучение fast-up](calm-acceleration-fraction.md#одиночное-дообучение-быстрый-перенос-вверх).
Отbest114688, один профиль/neutral context PPO; прежниеD9/E uniformity,
LR/шум/сети/физика.131072 новых перехода до practical plateau,10240
принятых PPO updates,0 KL rejects; aRMSE0,16604→0,16336, q к сроку
5,51→7,62 мм при20, без остановки. Навык не освоен. Проверены достижимость,
физические counterfactuals, credit, геометрия фазовых updates, capacity и noise.
Эвристика с тем же шумом проходит25/64 против0 у policy, но не имеет уверенного
преимущества по discounted D reward. Ранний GAE иногда переворачивает
ранжирование; поздний повтор этого не дал. Приоритет —QA фактического
noisy reward/баланса фаз, а не расширение репертуара.303 проверки с UDP retry,
strict mean/sample reload точный. История pretrain/общиеE/D не изолированы.

30 ноября: [полная схема нижнего с нормированной фазой](calm-acceleration-fraction.md).
Прежние9 профилей, E/actor/critic/D, native physics. Бюджет D4096→112896
учтённых завершённых updates улучшил ранжирование; абсолютный знак logit
блокировал PPO при полезном порядке reward. Отдельный reward-readiness
runtime сохраняет ordinal пороги85/90%, classification остаётся диагностикой.
Полный PPO:393216 transitions до plateau, ещё65664 D updates,
30720 принятых PPO minibatch updates, KL rejects0. Best114688:8/45 train,
6/27 dev/test, RMSE0,06389/0,06266/0,06236 м/с². Ненулевые успехи только в
общем q=v=0; на новых состояниях0/16 dev/test. Переносы не освоены;
последние веса хуже best. Верхний не обучался. Один seed; длительное обучение
само по себе не решило задачу. Reload итоговых траекторий точный.

30 ноября: [диагностика D на тех же девяти профилях](calm-acceleration-discriminator.md).
R1/коды/фаза/reference-контекст, бюджет4096→16384, matched sampling небольших
ошибок. Показано:coarse QA может пропускать неправильное локальное поле награды;
больше updates и нормировка фазы улучшают грубое различение, но не устраняют
проблему fine ordering. Явный reference-контекст проходит оба типа проверок;
увеличение доли близких negatives на8192 проблему не решило. Следующий шаг —
отдельное декодирование задания перед D; ещё не реализован. Девять эталонов,
0 motor transitions, test не открывался.

29 ноября: [ускорения вместо q/v в эталоне; явная фаза/темп](calm-acceleration-phase.md).
Свежий нижний на9 профилях, затем перенос из разных состояний; encoder/D
получают ускорения. Первый запуск до22528 переходов диагностически прерван:
0/9 на проверках8192/16384, reward field почти нулевой при ошибках1–2 м/с².
T20 и balanced initialization не дали ненулевых навыков. Выявлен дефект
aggregate D gate, пропускавший предпочтение a=0 независимо от кода.
После active-profile QA D остановилась по plateau4992 updates, PPO не начался.
Decoder probe:73 эталона вместо9 дали0,0316 вместо0,0575 м/с² dev RMSE
на одинаковых7168 updates. Это проверка обобщения на изменённые эталоны,
не основание расширять поставленную задачу. Нового рабочего lower нет.
30 ноября по уточнению владельца оставлены девять фиксированных профилей;
начата отдельная диагностика D на том же репертуаре, без PPO.

28–29 ноября: [расширение репертуара до50](calm-expanded-repertoire.md), завершено.
Нижний с нуля, прежние архитектура/физика/adversarial reward/value norm;
разные положения/начальные скорости/торможения. После plateau — fresh upper
на старых целях, с matched контролем интерфейса ко всему набору кодов.
Нижний:22/50 train,20/50 dev/test после401408 переходов и plateau.
Upper50:8/8 все три набора, test RMSE0,517 мм; categorical upper9 после
plateau:4/8 train/dev,2/8 test, test RMSE1,764 мм. Upper50 использует4 кода,
два из них lower не воспроизводит как самостоятельные эталоны. Чистый эффект
числа навыков не изолирован; нижние имеют разную подготовку/D sampling.
С выборкой кодов dev23/24 против16/24, три исполнения одних весов.

28 ноября: [десятикратный бюджет совместного PPO](vertical-joint-extended.md).
От готового joint_full продолжены276480 свежих переходов, всего307200.
Stop —cap, не plateau:6 stale checks не накопились, новые рекорды ещё были.
Last6/8 train/dev/test, dev/test RMSE0,741/0,783 мм; начальные1,166/1,159.
Best по заранее заданному худшему сценарию выбран раньше, на107520 total:
dev/test6/8,0,827/0,857 мм. Наблюдаются улучшения и регрессии;
полные train-спуски0/115, хотя частичные движения полезны.
Длинного alternating-контроля не было, преимущество joint не установлено.
Новый checkpoint сохраняет оба optimizer/value, physical/FIFO/elastic/RNG
и monitor; next rollout/update после reload проверен точно.

27 ноября: [общий физический опыт для PPO двух уровней](vertical-joint-ppo.md).
Три ветви с одинаковыми parent/noise/LR/physics,92160 native transitions.
Совместные updates с пятью эпохами и с десятью сравниваются с коротким
чередованием по десять эпох. При равном числе updates общий rollout
даёт те же6/8 dev и5/8 test; удвоение updates также не помогает.
Большой dev-спуск освоен ценой прежнего удержания/подъёма; bias сохраняется.
Оба actor действительно обновляются, rejects0, первый rollout идентичен,
три final pairs проходят exact mean/sample reload. Старый parent сохранён.

27 ноября: [согласование мышечного исполнения и annealing](vertical-consistent-exploration.md).
Три matched ветви изолировали lower mode и расписание concentration при общих
LR/prior; затем проверен практический узкий старт с прежним малым LR.
Всего 122880 новых PPO native transitions. Constant-consistent не улучшил
число успехов относительно mixed. Annealing уменьшил mode gap с 2,19 до
0,26 мм, но широкий старт дал только 3/8 mean dev. Narrow-start сохранил
7/8 dev/test, sample 21/24 оба, Old9 2,134 мм. Исходный mean parent точнее;
новых полностью освоенных задач не показано. Frozen проверки upper/lower
режимов подтвердили остающийся большой спуск. Все final pairs строго
воспроизводят mean/sample test; новые runtime не меняют старые source contracts.
Полный pytest 276 passed, 1 skipped; все jobs завершены.

27 ноября: [исследование дообучения иерархии](vertical-adaptation-study.md).
Проверены 20 коротких вариантов: подготовка/скорость critic, LR и RMSprop,
GAE, batch/epochs, entropy, prior/rehearsal, входы actor, ширина Beta и
float64 likelihood. Независимые физические forks и frozen-policy проверки
показали полезные действия и улучшение sampled-исполнения. Важное уточнение
первого pilot: mean и sample дают разные средние активации при tau 15/50 мс.
Выключение шума при оценке меняет физический режим, к которому адаптируется PPO.
Полные сравнительные запуски, таблицы и переносимые выводы — в отчёте.
Четыре полных ветви завершены по 30720 native transitions: mean dev/test
upper-only 6/8+6/8, Warm 3/8+2/8, Narrow 6/8+6/8, Narrow short 6/8+5/8.
Narrow прошёл большой спуск ценой удержания/подъёма, общего успеха нет.
Old9 ухудшился также при sample: часть забывания реальна. Все strict paired
reload точно воспроизводят test; старый рабочий parent не заменён.

27 ноября: [попеременное task-driven дообучение уровней](vertical-alternating-ppo.md).
Готовый lower,E и chart взяты из текущей линии;коды фиксированы,actor нижнего
по-прежнему видит state+code. В lower-фазе свой task critic/GAE/PPO обучает
мышечные команды по общей задаче,upper frozen;затем наоборот. При одинаковых
40960 native steps чередование даёт dev3/8,test4/8,upper-only7/8,7/8.
Мягкий KL к исходному lower не предотвратил ухудшение прежних навыков;
новый task critic пока почти не объясняет rollout targets. Этот bounded
pilot не устанавливает плато или невозможность подхода. Подготовка critic,
удержание репертуара и отдельная проверка style reward —следующие гипотезы.

26 ноября: [восемь гипотез быстрого спуска](calm-fast-hypotheses.md).
Read-only сравнение четырёх lower checkpoint,условной награды D,кодовых
воздействий и реальных разных начальных состояний;18 новых on-policy
эпизодов только для gradient audit.163840 быстрее выбранного122880 при9/9,
но сильнее перелетает. Native shooting нашёл быстрые спуски с торможением
и t90 0,38/0,46 с. D предпочитает их суммарно,локальный tempo-ranking слабее.
Недостаток силы/схлопывание кодов не подтверждены,локальный конфликт
градиентов и перекос stationary/moving данных измерены. Отдельного
обучающего A/B балансировки ещё нет. Все сетевые weights/optimizers
неизменны,все jobs завершены. Нового рабочего контроллера не заявляли.

25–26 ноября: [предыдущий код во входе верхнего](calm-code-history.md).
Один дополнительный вход actor/critic против matched zero-channel control,
один parent,нулевые новые столбцы/optimizer slots,прежние100-мс решения,
без OU-проб и принудительного удержания. По32768 решений,2560 принятых
updates,plateau в обеих ветвях. Best исходный7/8 train/dev;last6/8 оба,
dev0,888/0,886 мм,трудный спуск0/68 в каждой. Все16 pass-checks совпали.
Фактическая история причинна;полных успешных последовательностей не нашли,
способность их закреплять не проверили. Новый вход сам не организовал поиск.
Все training jobs завершены;артефакты ignored,checkpoint контракты прежних
опытов не менялись. Сбой JSON-export исправлен и добавлен как регрессия.
Финальные проверки268 passed,1 skipped;strict reload обеих ветвей успешен.

25 ноября: [разбор закрепления удачных действий](calm-temporal-retention.md).
Read-only replay68 спусков и всех32 PPO rollout;конечные weights/RMSprop
совпадают побитно. Reward success>failure99,58% пар,GAE98,96%.
Шесть локальных one-update LR-контролей,без нового длительного обучения.
Nominal band probability на fixed winning states выросла в12,3 раза,
но осталась0,106%;выигрышная длительная проба z внешняя и не обучается.
Измерен локальный конфликт больших подъёмов с остальными задачами.
Единственная причина и исправление пока не установлены;награду/физику/контракты не меняли.

25 ноября: [согласованные пробы выбора навыков](calm-temporal-exploration.md).
При одинаковых frozen weights iid той же амплитуды даёт1/64+2/64 успеха,
tau1 с —19/64+24/64. Условная Beta с наблюдаемым случайным состоянием,
прежний actor14,добавленный вход critic и exact resume. Два matched
PPO-продолжения по32768 решений,LR1e−5:train-спуск20/68 против1/68,
но best остаётся исходным7/8 train/dev. Last6/8 оба против5/8+7/8;
строгий reload воспроизводит оценки. Поиск улучшен,закрепление базового
управления —нет. Все jobs завершены,старое демо сохранено.

24 ноября: [новый верхний PPO](calm-staged-upper.md) над best122880 новой линии.
Readonly аудит9 кодов/переключений,монотонный chart5/1/2;fresh upper,
замороженные lower/E/predictor,нормировка value с начала. Девять ветвей,
296960 actual upper decisions. Лучший7/8 train/dev,dev0,624 мм;
трудный большой спуск поздний,stage0 не готов,motion-stage не запускалась.
Beta concentration9 помогла;GAE1,velocity scale0,4 и conditional reheating
с двумя LR не дали полного успеха. Witness8/8 оба при правильно ранжирующей
награде;32 frozen sampled эпизода не нашли успешного трудного спуска.
267 passed,1 skipped;обучения остановлены по протоколу,старые upper/demo сохранены.

24 ноября: [увеличение лимита восстановления warm D](calm-staged-protocol.md).
Продолжение прежнего состояния5120, maximum_updates8192→32768,
без изменения порогов QA, patience, физики, LR и нормировки value.
Миграция сохраняет weights/оба optimizer/FIFO/RNG и записывает parent SHA.
Тесты266 passed,1 skipped;[продолжение завершено](calm-d-budget-extension.md).
После20384 D updates восстановление прошлоQA;основные7 подтверждены дважды,
расширение получало9/9,но теряло навыки. Итог196608,`train_development_plateau`.
Повторная read-only оценка best122880:9/9 оба,RMSE2,221/2,273 мм;
новые fast-коды не обеспечили устойчивого ускорения. Нового upper не учили.

23 ноября,уточнение владельца: [версия3 поэтапного протокола](calm-staged-protocol.md)
с value normalization с первого rollout. Позднее появление нормировки в старой
линии не было обоснованным этапом. Версия2 с поздним включением остановилась
на3072 по D QA. Новая реализация сохраняет подготовку фаз, LR/k и статистику
нормировки через все стадии; пройдена проверка реального PPO/D и strict resume.
Попытка завершилась на5120 transitions после не прошедшего D recovery:
отвержение несовместимых пар73,89%<85%,ranking92,52%. Учтены28256 D updates;
их кривая ещё улучшалась,это не установленное плато моторной policy.
Shape/canonical/fast и новое обучение верхнего не запускались.

23 ноября: [восстановление поэтапного протокола](calm-staged-protocol.md).
Новая попытка E/actor/critic/D с нуля: первичное освоение с большим LR и
широким исследованием, сужение разброса/снижение LR, затем накопительный7→9.
Архитектура и награда прежние. Версия1 с value normalization с начала
остановилась на17408 по D QA:train3/7,dev1/7,RMSE≈7–8 мм.
Версия2 восстанавливает также исходную фазовую подготовку и позднее
включение нормировки. Фазы, optimizer state, прогресс и ограниченный
D recovery сохраняются. Готовый новый lower пока не получен.

23 ноября: [аудит протоколов освоения нижних навыков](calm-training-protocol-audit.md).
Восстановлена цепочка parent checkpoints от0 до124928/198656; короткие
57344/40960 были дообучением. Новый fresh7 получил131072, но полного gate
нет. Изменились LR, исследование и состояния сетей/оптимизаторов;
измерены сильный code drift и падение D ranking сразу после PPO. Причина
не локализована только в добавлении двух fast clips. Отдельный matched7/9
опыт продолжается, новых обучений для аудита не запускали.

23 ноября:[обычные и ускоренные навыки совместно с нуля](calm-tempo-joint.md).
Повышенный fast gate отменён по уточнению владельца,всем9 оставлен прежний
phase-free gate. Переоценка старого tempo lower9/9 train/dev,но более
быстрый отклик не подтверждён. Fresh E/actor/critic/D,value normalized:
87040 narrow +29696 broad;ошибка≈77→25 мм,но навыки0/9.
Остановка broad по D-quality failure,не плато policy. Старый upper сохранён.

22 ноября: [два быстрых нижних навыка](calm-tempo-skills.md). Проверено
дообучение conditional adversarial lower на старых7+новых2 reference,
только темп0,5 с при прежних endpoints8 мм. Отделяем физическую выполнимость
от удобства кодов для PPO верхнего. Новые скорость/торможение gates
зафиксированы заранее;65536+8192 новых transitions дали fast0/2.
Wide-регресс old7/7→3/7;пики25–44 мм/с не образуют успешный навык.
Серия остановлена на lower,польза готового fast skill для upper не проверена;
исходный compact upper остаётся13/14 train,14/14 dev.

Продолжение22 ноября: [compact upper на движениях](calm-compact-motion.md).
По очереди проверены больший бюджет/LR,сужение Beta и согласование velocity
scale;последующее lambda1 дало14/14 development и достигало13/14 train.
Позиционные8 случаев сохранены. Нет отдельного fast lower кода,но ручные
v_ref gains2,25/2,5 дают6/6 train движений тем же frozen lower. Это
положительное свидетельство выполнимости,не успех PPO. Запуск остановлен по застою,
новые motion test профили закрыты;подробные таблицы и SHA в отчёте.

22 ноября: [малый adversarial репертуар и верхний PPO](calm-compact-hierarchy.md).
Вертикальный стенд4,цель —контроллер. Вместо расширения похожих lower clips
заморожены3 известных кода и обучен верхний на текущих q/v целях. Позиционирование:
дважды8/8 train/dev;финальные57/57,отложенный test RMSE0,713 мм,диапазон±6 мм/1 кг.
Для движений отдельно проверены размер on-policy rollout256→1024 и GAE lambda
0,774→0,95 из одинаковых weights;новые6 движений PPO не освоены. Короткий
алгоритмический upper подтверждает выполнимость четырёх dev движений тем же lower.
Нормировка V сохранена,lower/D не доучивались,рабочее no-D демо не заменялось.

Продолжение20 ноября: [поэтапный PPO с нормировкой и сохранение навыков](calm-value-protocol.md).
320512 сохранённых новых main transitions, smoke2048 отдельно. Малый набор
дважды7/7; расширенный train9/9, с накопительным повторением встречался
development9/9. Старые+новые навыки одновременно не сохранены. Frozen E/actor
интервенции локализовали основной регресс в actor, а парные native-проверки
D предпочли успешные старые движения всем пяти текущим провалам. Старые
примеры есть в replay, но PPO rollouts покрывают часть репертуара.
Остановка по диагностическому retention-плато и неудачной8192-пробе расширенного
исследования; не по окончательному бюджету. Все jobs завершены, stage2/upper
не запускались. Полные протоколы, таблицы и ограничения в отчёте.


Исследование20 ноября: [нормировка value в CALM-подобном PPO](calm-value-normalization.md).
Два matched продолжения по32768 transitions, общий начальный rollout одинаков.
Raw/normalized: train7/9 и4/9, development6/9 и6/9; dev RMSE4,917 и4,400 мм.
Нормировка существенно сместила баланс градиентов и число PPO updates,
но не решила освоение lower. Не точная копия нормировки CALM/RL-Games;
один warm start, final test закрыт. Полный отчёт разделяет motor metrics,
critic targets и QA D.


Исследование19 ноября: [наблюдаемость,коды и нижний CALM-репертуар](calm-observability-study.md).
Проверены state/history,заморозка E/D,active prior,Beta noise,1/16 env,
direction-negative coverage и canonical curriculum;385024 новых PPO transitions.
Малый набор7/7 дважды прошёл coarse skill gate,расширение —7/9 train и6/9
development. Native paired control показал два случая,где неполное движение
получает большую среднюю reward,чем точное полное,несмотря на высокие D QA.
Обучение остановлено на проверяемом ограничении objective;stage2/новый upper
не запускались. Структура всех опытов,бюджеты и оговорки в связанном отчёте.

Read-only продолжение18 ноября: [полный цикл и частичное движение](calm-cycle-objective.md).
Текущий E/D,40 native-эпизодов;full исполнение8/8,но его reward преимущество
над удержанием середины зависит от code/history alignment. Runtime active3/8,
held2 с8/8. Отдельная проверка24 эпизодов mean-policy не исправила cycles
сменой расписания;training0. Следующий вопрос —управляемость skill repertoire.

Продолжение18 ноября: [исследование и калибровка gate](calm-exploration.md).
Reset×Beta concentration:полезные окна в первом1024-transition rollout4→513;
меньший sampled RMSE проявился уже без обучения. Четыре ветви остановлены
по нулевому classification threshold D,а не по доказанному плато PPO.
Точный replay/GAE audit и явное исправление отложенных VecEnv reset seeds.
Продолжение с train-calibrated gate,без изменения reward:ещё32768 transitions
и1056 D updates,все32 gates пройдены. Sampled1/16,8,194 мм;mean3/16,7,526 мм.
При cycles mean excursion9–12 мм вместо27 мм;полного репертуара ещё нет.

Полный PPO18 ноября: [перенос покрытия и нормировки D](calm-coverage-ppo.md).
Реальные E/actor/critic/D updates,27648 новых transitions по всем ветвям.
Corrected16384 transitions не дали репертуара:sample/mean0/16;D принимает
новые эталоны,но on-policy support почти не пересекается с ними.
Контроль и code drift/quality-stop разобраны отдельно;default demo прежнее.

Продолжение18 ноября: [методология D —покрытие,количество примеров и единицы R1](calm-discriminator-methodology.md).
14 D-only запусков:разнообразие conditioning и физическое сглаживание
повлияли сильно,8× negatives при том же покрытии —почти нет.
27 новых native-эпизодов подтвердили локальное ранжирование;PPO не запускался.

Read-only продолжение17 ноября: [D на успешных движениях рабочей иерархии](calm-successful-motion-audit.md).
156 физических эпизодов,два фиксированных D,три согласования времени;
разделены правильное распознавание,локальное ранжирование и неоднозначность
фазы. Ни PPO,ни D в этой проверке не обучались.

Продолжение17 ноября: [плотность награды и локальное ранжирование CALM D](calm-reward-temperature.md).
Matched T=1/5/20 при фиксированных E/D, затем отдельная калибровка на dense
train-holds и несовместимых histories. Улучшение награды не объявляется
успешным моторным навыком без native-проверки.

Продолжение17 ноября: [CALM с адаптивным обучением D до качества награды](calm-reward-quality.md).
Отдельно измерены сдвиг оценок после изменения E и их восстановление;
качество классификатора не подменяет качество мышечного управления.

Исходный срез на **2026-11-07**, составленный во время документальной паузы;
ветка руки дополнена результатами **2026-11-13**.
Последующее возобновление опытов с общим кодировщиком отмечено в разделе 5.
Это краткий путеводитель;
параметры, команды, кривые и ограничения остаются в связанных отчётах.
Внутри каждого раздела опыты перечислены в порядке развития соответствующей
ветки. Параллельные ветки не образуют одну последовательность дообучения.

Навигация: [V0](#1-схематическая-рука-v0) ·
[контроллер MyoArm](#21-контроллер-и-критик) ·
[предиктор MyoArm](#22-предиктор-динамики) ·
[вертикальный предиктор](#31-предиктор) ·
[вертикальный контроллер](#32-контроллер-и-критик) ·
[выводы](#4-что-удалось-и-что-не-установлено) ·
[следующий шаг](#5-следующий-шаг-общий-кодировщик).

## Как читать результаты

- **Контроллер** выдаёт возбуждения; качество оценивается по замкнутому движению.
  **Предиктор** учится переходам состояния. **Критик** предсказывает ожидаемую
  дисконтированную сумму наград текущей стохастической policy.
- Различаем изменение **механики**, **заданий/данных**, **входов/памяти**,
  **награды или supervised loss**, **архитектуры** и **оптимизации/бюджета**.
  Где меняли несколько факторов, нельзя приписывать результат одному из них.
- «Пройдено N/M» означает критерий именно данного отчёта. Для позиционного PPO
  вертикального стенда это обычно ошибка ≤5 mm и скорость ≤0,03 m/s хотя бы
  90% последней секунды 4-секундного эпизода. У руки, ускорений и MuscleMimic
  другие критерии. RMSE последней секунды не равна RMSE всей траектории.
- Большинство сравнений — один seed, фиксированные данные/бюджет. Остановка
  по бюджету не означает плато; инженерное validation-плато не доказывает
  предел точности. Best и last часто существенно различаются.
- В опытах с предиктором split делается целыми эпизодами. Многошаговый прогноз
  условен на заданную последовательность команд; реальные будущие ощущения —
  только метки. Транспортная очередь обычно сдвигается точно, а не выучивается.
- Данные и веса локальны в игнорируемом `runs/`. Основная воспроизводимая
  документация — ссылки ниже и [журнал проверок](validation.md).

Быстрый поиск по сути изменения; обозначения относятся к строкам разделов ниже:

| Что варьировали | Где искать |
| --- | --- |
| Физика: упругость, транспорт, активация, контакт, масса | MyoArm M2/M3/M11/M30, вертикальные варианты 1–4, C9 |
| Задания, эталоны и покрытие состояний | M1/M2/M4/M7/M10/M12/M13/M37, C1/C3/C4/C5/C8 |
| Reward, supervised loss и критерий выбора | M4/M5/M12/M13/M36/M37, D3, P5/P8/P9, C2/C3/C4/C8 |
| Доступная информация, история и частота | M6/M7, D4/D5, P2/P3/P4/P5/P7; состав текущего PPO-входа — раздел 4 |
| Размер/глубина, активации нейронов, резервуар | M8, D2, P3/P6/P9, C5/C7 |
| Оптимизатор, learning rate, PPO-параметры, бюджет/плато | M5/M6/M36/M37, P6/P8/P9/P10, C2/C6/C7 |
| Проверка причин: GAE, critic, Jacobian и динамика движения | M9/M10, D1–D5, P1/P6/P7/P10, C8/C9/C10 |

## 1. Схематическая рука V0

Один сустав, четыре схематические мышцы, аналитический reference.
Это историческая физика и старые контракты, **не MyoArm и не вертикальный стенд**.

| Опыт / что меняли | Результат и границы | Подробности |
| --- | --- | --- |
| Контроллер: PPO tracking, увеличение бюджета с 4096 до 100096 переходов | На трёх проверочных эпизодах RMSE угла 6,97–8,38° против 2,79–3,30° у эвристики. Движение выучено частично; не приёмка D1. | [Историческая проверка V0](validation.md#историческая-проверка-v0) |
| Предиктор: история → ошибка угла/скорости через 100 ms, MLP 185→32→2 | Validation RMSE 0,008595 rad / 0,029475 rad/s, лучше двух простых baseline. Независимого test нет. | [Предиктор V0](validation.md#предиктор) |
| Связка predictor wrapper + PPO | Выполнен smoke на 128 переходов, загрузка и rollout. Работоспособность пути проверена; улучшение качества управления не измерено. | [Предиктор V0](validation.md#предиктор) |

## 2. Рука MyoArm: шесть мышц, один локоть

Моторная задержка, активация, независимое упругое сухожилие и capacity proxy.
В ходе разработки менялась и сама задача: от команды угла/триггера и release
к фиксированным коротким упражнениям. Физика до и после контакта несовместима.

Предварительная калибровка силы/утомления, снятие упора 130°, проверка
прикреплений/ориентаций и мягкие профильные оболочки — отдельные изменения
стенда, не достижения policy. См. [калибровку](calibration.md),
[геометрию](myoarm.md), [границы D1](first-stage.md).
Анатомическая точность и завершённая UE/Flesh/skin-интеграция не заявляются.

### 2.1. Контроллер и критик

| Опыт / категория | Что попробовали и что получилось | Подробности |
| --- | --- | --- |
| M1. Способ обучения | PPO с нуля и PPO после imitation не дали полезного управления; дообучение могло разрушать инициализацию. Imitation эвристики и исправления на состояниях actor дали рабочие отдельные движения. | [Первые сравнения D1](validation.md#обучение-проверка-поведения-включая-неудачные-опыты), [исправление демо](validation.md#исправление-нейросетевого-демо--2026-11-01) |
| M2. Данные и калибровка до контакта | Семь этапов imitation, 264 тыс. переходов: асимметрия capacity, достижимые состояния возле вертикали, release и переходы. Итоговый исторический actor удерживал 1 kg 300 s при целях 75/125°: 74,65/125,95°. Успех на этой прежней физике, не перенос на контактную модель. | [Итоговые проверки actor](validation.md#итоговые-проверки-сохранённого-actor) |
| M3. Адаптация к контактной механике | Повторные imitation/refinement/взвешивание данных. `contact_weighted` удерживал 300 s цели 75/125° и расслаблялся после release; отдельный подъём к 120° застревал на 104,87°, слабый триггер оставался неточным. | [Контроллер под контакт](validation.md#обучение-контроллера-под-профильный-контакт--2026-11-0102) |
| M4. Задания и награда за результат | Вместо длинных случайных сценариев: проход 15–150° вверх/вниз, 20→75°, 75→20°, три триггера и две capacity. PPO продолжен до плато: 0/12 движений и 0/6 проходов. | [Оценка](evaluation.md), [компактный PPO](validation.md#продолжение-компактного-ppo-до-результата-или-плато--2026-11-02) |
| M5. Масштаб, входы, шум, PPO-параметры | Масштаб reward/value 0,01 и центрирование устранили воспроизводимое насыщение critic в коротких проверках. Варьировали gSDE, длительность шума, rollout, lambda, амплитуду исследования. Улучшение общей оценки не дало успешных упражнений. | [Диагностика PPO](ppo-diagnosis.md) |
| M6. Распределение действий и память | Gaussian заменён ограниченной Beta; отдельно проверена авторегрессионная смесь с прежней командой. Связанное исследование расширяло охват, но упражнения не освоены. Искусственная persistent-семантика отвергнута; далее команды — прямые возбуждения. | [Ограниченный контроллер](bounded-controller.md) |
| M7. Подготовленные состояния | Перед передачей управления actor эвристика физически готовила удержание. Первый этап вышел на плато: best 3/18 коротких удержаний; следующие этапы не достигнуты. Persistent Beta в этом опыте — исторический вариант. | [Подготовленный curriculum](prepared-curriculum.md) |
| M8. Размер и глубина сети | Раздельные actor/critic 128×128 против 1024×1024×512, 773 входа истории/состояния, Tanh. Обе серии остановились на 117760 шагах без освоенных движений. Простое увеличение ёмкости проблему не решило. | [Архитектура](bounded-controller.md#сравнение-ширины-и-глубины-mlp--2026-11-02), [разбор весов](controller-learning-review.md) |
| M9. Аудит GAE, исследования и critic | Полезные случайные движения действительно находились; веса не просто перестали обновляться. Рекурсия GAE воспроизводилась, но локальное ранжирование critic могло быть неверным. Короткие обновления по GAE/MC не превратились в готовый навык. | [Аудиты обучения](controller-learning-review.md) |
| M10. Поэтапные задания | Лестница от подъёма 20→30° до полного compact. Реально выполнен только первый этап: 64768 переходов с продолжением, 0/6. Случайные разгоны до 145° при цели 30°, устойчивое попадание не найдено. | [Curriculum](movement-curriculum.md), [разбор траекторий](controller-learning-review.md) |
| M11. Упрощение механики | Одновременно убраны транспорт, постепенная активация и compliance сухожилия; тот же PPO/curriculum и бюджет. Ранний прогресс быстрее, итог 0/6 у упрощённой и полной модели. Задержки не оказались достаточным объяснением провала. | [Абляция приводов](controller-learning-review.md) |
| M12. Эталон команд против эталона ускорений | На упрощённой механике: регрессия возбуждений эвристики против ошибки ускорения через механический отклик. После добавления меток на собственных состояниях обе ветви прошли 6/6 на 4 s; на 20 s команды — 0/6, ускорения — 6/6. Это узкий подъём 20→30°, не полный диапазон. | [Supervised-сравнение](controller-learning-review.md) |
| M13. Отложенное ускорение на исходной механике | Градиенты будущего native-отклика с сохранением задержки/упругости и teacher-продолжением. Fresh capacity: 3/3, capacity 0,8: 0/3; локально полезный градиент есть. Полной задачи и обобщения не получено; PPO/GAE здесь не применялись. | [Отложенные ускорения](controller-learning-review.md) |
| M14. Возврат с вертикального стенда на MyoArm | Шесть мышц, 1 kg, исходные упругость/задержки. По 131072 PPO-перехода: без h1 test 7,334°;2/11, frozen h1 28,085°;1/11. На motor-test q20/q60 0,049/0,221°, на новых PPO-состояниях q20 0,31–0,33°; [обнаружен сдвиг распределения проб](arm-predictor-movement-coverage.md). Достигнут бюджет, не подтверждённое плато. | [Протокол и результаты](arm-preacher-training.md) |
| M15. Расширенные данные предиктора руки | 67400 train-переходов; та же сеть/нормировка, дообучение 78000 updates. На новых policy-test q20/v20 улучшились 0,289°/10,39°/s→0,075°/3,45°/s; старый motor-test не ухудшился. PPO131072: best3/9 validation, но 0/11 test и 29,643°; last1/11 и 21,430°. Все validation-успехи одной цели 75°; улучшения управления не получено. | [Расширенные данные и PPO](arm-balanced-predictor.md) |
| M16. Learning rate и масштаб frozen-h1 | Меньший LR1e−4/3e−5 почти устранил KL-stop, но test32,547°/56,944° не улучшил. При прежнем LR3e−4 gain0,25 дал10,400°;2/11 против29,643°;0/11 у gain1. Baseline без h1 остаётся точнее:7,334°;2/11; остаётся провал20→75° и плохое непрерывное демо. Предиктор/физика/награда неизменны, один seed. | [Таблицы и диагностика](arm-ppo-conditioning.md) |
| M17. Readout и глубина после concat | Компенсация h×0,25/weights×4 сохраняет prediction/команды/V точно. В initial меняющийся вклад h/private отличается≈9,1 раза, при gain0,25≈2,3. Добавление2→4 слоёв после concat при том же PPO не помогло: test33,856°;1/11 против10,400°;2/11, KL-stop106/128 против85/128. Один seed, общий бюджет131072, frozen predictor; это не доказательство предела глубокой сети. | [Разбор масштабов и опыт глубины](arm-predictor-readout-and-depth.md) |
| M18. Диагностика переноса и исполнения | Вертикальный reset предварительно балансирует груз, arm стартует с0,03 и падает до доставки команд. У frozen gain0,25 на20→75° mean RMSE53°, stochastic14–16°; оба неточны. Найдены два режима≈22°/84° и переключение200-ms импульсом сгибателей. Асимметрия активации15/50 ms преобразует шум в смещение средней активации. Парные полезные импульсы имеют положительные Δreturn/ΔGAE; систематического переворота знака не найдено. Нового обучения нет, trigger постоянно1. | [Измерения и гипотезы](arm-learning-bottlenecks.md) |
| M19. Гипотезы и раздельные проверки | Начальные V занижают независимый12-s MC, но подавление actor нормой critic не найдено. Замороженная policy зависит от шума; удлинение/расширение начального исследования не дало достижения. Лучшие старые ветви не вышли на установленное плато. Из none131072 выполнены три продолжения по32768: прежний PPO test8,618°;3/11, только меньший LR1e−4 —4,002°;4/11, только чередование целей —5,122°;3/11. LR уменьшил разовый exact KL и позволил1997 SGD вместо153; одна исходная policy/seed, остальные условия сохранены. | [План, измерения и ограничения](arm-hypotheses.md) |
| M20. Продолжение с меньшим LR | Без предиктора, LR1e−4, прежние сеть/физика/reward/порядок задач. Ещё49152 перехода и1410 SGD дали validation9/9 и test10/11; test tail RMSE4,002→1,940°. Все пять перемещений прошли, удержание15° осталось неточным5,668°. Остановка по успеху validation, не плато; один seed, знакомые задания. | [Протокол, кривая и демо](arm-low-lr-continuation.md) |
| M21. Возврат frozen и ещё меньший LR | Четыре продолжения по65536 из лучших отдельных родителей, LR1e−4/3e−5. Frozen gain0,25: test4,483°;5/11 →3,492°;5/11, validation6/9→7/9. None: best по validation при3e−5 ухудшил test1,940°;10/11→2,264°;8/11. Замена h1 константой у лучшего frozen сохраняет7/9; сильная причинная польза представления не установлена. Остановка по бюджету, не плато; последний frozen ещё улучшался. | [Таблицы, признаки и демо](arm-predictor-lower-lr.md) |
| M22. Разные грузы и начальная capacity | Без предиктора,4×128 SiLU/RMSprop. Массы0,5/1/2 kg;capacity0,7/1: общий mass-test26/33;1,782°,четыре20-s удержания приcapacity0,85 —4/4;0,860° вместо0/4;6,624° у родителя. Ориентация30°. | [Серия E2/E4](arm-load-orientation-efficiency.md) |
| M23. Полный круг ориентации и коррекция отклонений | При1 kg:validation22/24,test21/24;1,424°. С разными массами baseline остановилась на плато:56/72;2,240°,корректирующие старты после131072 —57/72;2,098°. На12 сложных учебных условиях6/12 против12/12 эвристики. Сбалансированный reset тоже не спасает125°/tilt135°/2 kg: learned17,912°,heuristic0,0155°. | [E5/E8/E10/E11 и диагностика](arm-load-orientation-efficiency.md) |
| M24. Стоимость активации/утомления | Парная добавкаa² не достигла efficiency-gate. Добавка0,3·mean(a·capacity) после общего validation-only отбора далаtest26/33 против25/33 контроля,active fraction−4,26%.20-s holds обе4/4;общая net-loss capacity−1,25%,максимальная−23,74%,но coactivation выросла. Один seed;10%-gate active fraction не пройден. | [Парные E6/E7](arm-load-orientation-efficiency.md) |
| M25. Сначала точность, затем экономия | Matched-пилот65536: native9/27;10,567°,position-only9/27;10,547°. Ещё229376 position-only до двух plateau-блоков:train13/18,val13/27;7,974°,test4/8 против2/8 пилотов. Возврат из контакта физически возможен,но при2 кг запас мал; эвристика прошла52 известных провала сетей,на удержании до64% активации трицепса,в переходах до100%. Экономизация не запускалась. | [Награда, проверки и активации](arm-reward-curriculum.md) |
| M26. Исследование при застое | Причинный400-ms detector,явный pressure у actor/critic,снижение Beta-concentration доT16 без сдвига mean. Парные65536:off train13/18,val14/27;7,50°,test4/8;7,80°;stall14/18,17/27;4,89°,6/8;2,71°. После отдельного продолжения(всего229376) —16/18,25/27;1,19°,6/8;2,67°,failures0,assessment без дополнительного шума. Стоп по validation-gate,train18/18 не освоен;оставшиеся2-кг удержания130–135° и sampled/mean разница разобраны отдельно. Временная корреляция проб ещё не добавлена. | [Протокол, результаты и demo](arm-stagnation-exploration.md) |
| M26,продолжение с аудитом | Ещё114688 переходов без изменения PPO/физики/награды:полный текущий gate18/18 train,27/27 validation,8/8 test;mean tail RMSE0,800°/1,027°/0,670°. Стоп по успеху,не плато. Сохранены572 исходных учебных эпизода и114688 переходов с raw GAE/изменением action logp после update;два трудных2-кг удержания теперь проходят без шума. Суммарно344064 перехода stall после общего parent. Локальная зона удержаний;не полная программа360° или экономия усилий. | [Продолжение и checkpoint](arm-stagnation-exploration.md#продолжение-с-журналом-эпизодов--2026-11-10) |
| M27. Экономия после точности | Две matched-пары от успешного M26:activation² weight0/0,1;LR1e−5,по65536 transitions;LR3e−6,по32768. Во всех best=initial,новой допустимой экономичной policy нет. Last меньшего LR со штрафом дешевле control на4,40%,но теряет pass. Native-пробы выявили колебания при малой position error:скорость нужна в pass,но не входит в reward этой фазы. Исходная позиционная policy сохранена;196608 transitions суммарно,без доказанного плато. | [Протокол,таблицы и диагностика](arm-effort-curriculum.md) |
| M28. Траектория → будущее ускорение → мышцы | Эвристический верх задаёт ускорение на40–60 ms вперёд;нижний actor не получает позиционную цель. Три PPO-попытки по65536 полного навыка не дали. Inverse supervision по достигнутым ускорениям:6/7 train,3/3 val,2/3 test;провал high cold-start. Регулярные train-starts120..135° с шагом3° и native-отбор:11/11 train,5/5 расширенного val,3/3 известных test;test RMSE1,136°,failures0. Только1 kg/наклон120°;экономия не обучалась. | [Все варианты,ошибки,график и demo](arm-acceleration-hierarchy.md) |
| M29. Нейронный верх над frozen lower | Верхний actor/critic4×128 SiLU,151 inputs,один Gaussian acceleration-output;heuristic proposal маскируется до вычисления actor/critic. Imitation upper до2000 updates,затем PPO32768 по q/v-reference reward. Best=imitation1500:11/11 train,5/5 val,3/3 известных test;test RMSE1,043°,failures0. PPO last3/5 validation против5/5 warmup;RL-улучшение не получено. Оба policies self-contained в checkpoint,lower заморожен. | [Протокол,тайминг и результаты](arm-neural-upper.md) |
| M30. Прямой PPO с нуля,10-мс задержка/команды | Прежние4×128 SiLU/RMSprop/LR1e−5,position-only и stall-Beta;без predictor/иерархии/teacher. Новый native transport10 мс,control10 мс,activation15/50 мс прежняя. После262144 transitions/20480 SGD остановка по отсутствию прогресса:train0/18,val0/27,test0/8;last test tail RMSE17,432°,failures0. Best=необученный initial;полезной policy нет. Старый успех получен продолжением обученного parent,это не matched-абляция задержки. | [Контракт,кривая и ограничения](arm-timing-10ms.md) |
| M31. Поэтапный PPO с нуля,10/10 мс | Прежние4×128 SiLU/RMSprop,stall-Beta,position-only.0,5 кг/плечо30°:после приобретения на3e−4 и точности на1e−4 локально9/9 train,6/6 val,6/6 test. Расширение углов:27/27 train;0,916°,8/9 val;1,001°,10/11 test;1,524°,failures0. Уточнение3e−5 ещё65536 не улучшило parent;gate не пройден,грузы/ориентации не запускались. Провалыval/test относятся к цели25° между учебными15/35°. Всего425984 transitions,выбранная линия229376. | [Программа,кривые,демо и ограничения](arm-curriculum-10ms.md) |
| M32. Аудит экономичности без обучения | Старый parent+4 last иheuristic на всех18/27 условиях,новый10/10 отдельно;282 эпизода/64000 решений. Parent C_a2,30%,но встречный момент1,541 Н·м;heuristic сохраняет45/45 и снижает val mean(a²) на37,5%. Effort3e−6 ослабляет C_a/M_opp примерно12–13%,но не перераспределяет основное усилие и теряет спокойное удержание,как и control. Первые1024 matched transitions:effort доходит доGAE/actor-gradient,начальное доминирование entropy не подтверждено. Новая сеть существенно коактивирует мышцы даже при0,5 кг. | [Метрики,градиенты,пассивная пружина и ограничения](arm-tension-audit.md) |
| M33. Устойчивость и экономия10/10 мс | Новый плавный штраф скорости у цели;Stability32768,matched Control/Effort по65536 с lambda0/0,1. Last15/20;2,620°;mean(a²)0,07021 против17/20;2,663°;0,06056. Effort дешевле контроля13,75%,но дороже исходной0,66%;все best=initial. Подтверждён bias активации от шумных команд при tau15/50 мс. Без обучения Beta×16 улучшила одну stochastic пробу75°:RMS скорости19,86→2,61°/s;RMSE2,41→0,59°. Новая экономичная policy не получена;noise/replay остаются гипотезами следующего обучения. | [Протокол,таблицы,filter/closed-loop probes](arm-efficiency-10ms.md) |
| M34. Согласованное расслабление | Причинные active-torque gains; совместные/независимые смеси Beta с одинаковыми одномерными маргиналами и точной likelihood. Физические пробы55/75/95/125°:через100 мс mean(a²) ниже30–31,5%,разница угла<0,025°. Matched PPO по65536 с replay33 заданий:independent last20/20;1,113°;mean(a²)0,05893,joint20/20;1,492°;0,06564 против исходных0,796°;0,06016. Joint дороже9,10%,коактивация+6,23%;оба best=initial,успешной экономизации нет. Без дополнительного исследования при оценке. | [Механизм,протокол и результаты](arm-coordinated-relaxation.md) |
| M35. Корреляция остатка и чередование effort | Full-rank logit-normal mixture; correlated/diagonal с одинаковыми маргиналами. Полезные10-мс пробы75°42/64 против28/64; на55–95° средний short-return положителен,на125°отрицателен. LR1e−5 даёт KL до40 после одного SGD;локальный PPO-пилот1e−7:continuous/alternating по16384,восемь candidates20/20. Selected экономия0,000417%/0,001627%,коактивация не снизилась;практического успеха нет.1923 SGD,исходное демо сохранено. Измерена анизотропия градиента;extended checks новых candidates пропущены. | [Калибровка,короткие раунды и диагностика](arm-correlated-exploration.md) |
| M36. Auxiliary-ослабление собственных команд | Согласованное уменьшение встречных команд в settled-состояниях, anchors при движении; task-only PPO отдельно, одинаковая Beta×16. LR3e−5/3e−6, затем moment-aware loss. Всего20480 PPO transitions/1600 SGD и159 auxiliary attempts. Auxiliary+backtracking даёт mean(a²)−1,95%,коактивацию−0,95%;pilot20/20. Прежние35/36 train+val,10/11 known test,6/6 local,3/3 long и8/8 mild perturbations сохранены. Строгий retention не пройден:30° RMSE0,375→0,738° (>+0,25°). Экономизация частичная,default прежний;последующий PPO не дал лучшего результата. | [Правило,диагностика,таблицы и ограничения](arm-weakening.md) |
| M37. Накопительное ослабление одной цели |75°,старты70/75/80°,fraction2%,moment-aware auxiliary и PPO с effort0,1;11 принятых циклов. Mean(a²)−15,07%,коактивация−8,73%;secondary−14,34% при исходной локальной точности0,224° против0,226°. По22528 PPO transitions у intervention/короткого/continuous control;оба control best=initial,continuous last дороже8,75%. На75°20-с удержание и±pulse пройдены,но transfer pilot19/20 и18/20 вместо20/20,known test9/11 и7/11 вместо10/11;новые60/90°6/6. Общая экономичная policy не получена,default прежний;после holdout обучения нет. Всего67584 transitions,5280 PPO SGD,704 auxiliary SGD. | [Протокол,цепочка,награда и перенос](arm-accumulated-economy.md) |

Итог ветки: отдельные imitation/supervised-навыки и полезные позиционные PPO-policy
получены; устойчивый PPO
для согласованной полной программы MyoArm не получен. Высокоуровневый/низкоуровневый
контроллер обсуждался и [записан как идея](controller-learning-review.md),
но два обученных уровня не реализованы.

### 2.2. Предиктор динамики

Задача: предсказывать физический переход по состоянию и командам, затем оценить
пригодность для управления. Данные — моторные пробы, не reward/метки actor.
Контроллер в этих опытах не обучался.

| Опыт / категория | Что меняли и результат | Подробности |
| --- | --- | --- |
| D1. One-step против BPTT | MLP 128×128 предсказывает приращения физического состояния за 20 ms; BPTT — шесть шагов. Обе лучше сохранения скорости, преимущество BPTT на 120 ms небольшое. Резкие нижние остановки/отскоки предсказываются плохо; Jacobian команд недостоверен. | [Динамика руки](dynamics-prediction.md) |
| D2. Ширина/глубина | Повтор на 1024×1024×512, те же данные и updates. Ошибки скорости уменьшились, достоверность градиента для actor не обеспечена. | [Большая сеть](dynamics-prediction.md#повтор-с-большой-сетью-10241024512--2026-11-05) |
| D3. Ускорение вместо скорости в loss | На одном шаге нормированные ошибки эквивалентны; изменена именно многошаговая ошибка — локальные приращения вместо накопленной скорости. Устойчивого выигрыша по ускорению/производным нет. | [Цель ускорения](dynamics-acceleration.md) |
| D4. Доступные ощущения | Добавлены причинные скорости волокон и силы сухожилий. На 120 ms RMSE скорости уменьшилась примерно на 6%, но общий Jacobian ухудшился. Расширение входа не решило задачу управления через модель. | [Сенсоры](dynamics-sensors.md) |
| D5. Шаг и память команд — остановлен | 20/5/1 ms, также история уже дошедших команд; физика всё время 1 ms. Обучения дошли до 2000 updates, последняя оценка не завершена, `stopped_by_user`. Найдена локальная чувствительность развёртки через конечную разность скорости волокна. Завершённого общего рейтинга нет. | [Частота предиктора](dynamics-timestep.md) |
| D6. Прямой прогноз60 ms и поздний ввод команды | Encoder33→4×128, head concat128+u6→128→20, без BPTT, те же621 эпизод с whole-episode splits.150000 updates; на общем test угол/скорость0,1559°/3,441°/s против0,1800°/3,999°/s у старой модели×3. Активации и прогноз актуальных policy хуже. В16 парах команд ошибка эффекта скорости9,07 против3,37°/s, эффекта угла0,114 против0,205°. Бюджет, не плато; PPO не запускался. | [Схема, все каналы и проверка команд](arm-anticipation60.md) |
| D7. Бюджет прямого60-ms предиктора | Продолжение150000→450000 с полным RMSprop/RNG, прежними данными/LR; best448000. Validation MSE0,02775→0,00960, test0,1559°/3,441°/s→0,1009°/2,229°/s. На актуальном none0,208°/5,597°/s→0,091°/3,081°/s. Отклик скорости улучшился9,07→6,35°/s, но старый×3 ещё точнее3,37°/s. Последнее улучшение почти в конце, остановка по бюджету; PPO не обучался. | [Продолжение и сопоставимые оценки](arm-anticipation60-continuation.md) |
| D8. PPO со старым/новым/без предиктора, общий старт | Один none-parent212992, одинаковые trainable weights/RMSprop moments, нулевые начальные readout-колонки, gain0,25. По65536 переходов, LR3e−5. Last test: none2,264°;8/11, old20 2,144°;8/11, new60 2,709°;7/11. Best old20 2,125°;9/11; у new60 best остаётся initial без вклада признаков. Новый прогноз не улучшил PPO; прежнее демо сохранено. | [Схема, общий старт, best/last и test](arm-anticipation-ppo.md) |

## 3. Вертикальный стенд: груз между двумя мышцами

Переход к минимальному примеру после трудностей с рукой. MuJoCo движет груз
по одной вертикальной оси; верхняя/нижняя мышцы тянут в противоположные стороны.
Физика 1 ms, типичное управление 20 ms, исходная масса 1 kg, без утомления
и контакта. Четыре механики:

| Вариант | Упругость мышц/отдельного сухожилия | Транспорт 40 ms | Постепенная активация 15/50 ms |
| --- | --- | --- | --- |
| 1 | Нет | Нет | Нет |
| 2 | Есть | Нет | Нет |
| 3 | Есть | Есть | Нет |
| 4 | Есть | Есть | Есть |

Все четыре проверялись в основных predictor/PPO-сериях. Поздние архитектурные
сравнения, новый log-reward, mass/critic audits ограничены механикой 4.
MuscleMimic-адаптация управляет с частотой 100 Hz — отдельный протокол.

### 3.1. Предиктор

Исходные данные: движения эвристики, по 6/3/3 train/validation/test эпизода
на механику. Обычные прогнозы и чувствительность к командам проверяются отдельно.

| Опыт / категория | Что меняли и результат | Подробности |
| --- | --- | --- |
| P1. Четыре механики, one-step/BPTT | MLP 128×128 Tanh, приращения всего физического состояния, BPTT 120 ms. Получен полезный прогноз обычных движений. В механике 4 историческая RMSE положения 0,0117 mm на 20 ms и 0,1105 mm на 120 ms; малые ошибки состояния не обеспечивают правильный отклик на команды. | [Первый предиктор](vertical-predictor.md) |
| P2. Явная история ощущений 200 ms | В полной механике test velocity RMSE на 20 ms уменьшилась 0,506→0,263 mm/s, на 120/400 ms ухудшилась. В других механиках общего выигрыша нет. | [История ощущений](vertical-sensory-history.md) |
| P3. Рекуррентный резервуар | Вместо явного окна — фиксированный резервуар 256 с MLP или линейным readout. Сравнение во всех четырёх механиках; универсального выигрыша нет, линейный readout особенно слаб на длинном горизонте. | [Резервуар](vertical-reservoir.md) |
| P4. Короткая история 60 ms | Три прошлых кадра вместо десяти. В механике 4 test MSE состояния ниже на 46% относительно отсутствия истории, velocity RMSE 120 ms — 0,876 mm/s. Не лучше на каждом горизонте; при BPTT история сдвигается собственными прогнозами. | [Сокращение истории](vertical-sensory-history.md#сокращение-истории-до-60-ms--2026-11-05) |
| P5. Локальные ощущения вместо координаты груза | Прогноз относительных длин волокон/сухожилий; отдельные ветви с производными на входе и с их ошибкой в loss. Ошибка ускорений местами уменьшилась ценой длин/скоростей; только добавление производных во вход могло ухудшить развёртку. | [Локальный предиктор](tissue-predictor.md) |
| P6. Ширина, глубина и validation-плато | 128×128, 512×512, 512×512×256, до 6000 BPTT updates. В механике 4 deep уменьшил нормированную ошибку местных скоростей примерно на 15%, Jacobian — на 22%, но ухудшил base MSE длин/активаций. Единой лучшей сети нет. | [Ёмкость и качество](tissue-quality-and-capacity.md) |
| P7. Более частые ощущения | История через 20/5/1 ms при командах каждые 20 ms; отдельно менялся нейронный шаг развёртки. Текущая скорость стала лучше наблюдаема, прогноз не улучшился универсально. В механике 4 на 60 ms 1-ms развёртка хуже; часть метрик Jacobian лучше. | [Частота истории](tissue-sampling.md) |
| P8. Аудит оптимизации/loss | На частом шаге первый Adam-update BPTT при lr=0,001 резко ухудшал loss; локальная проба меньшего lr устраняла скачок. STD-нормировка задаёт сильные неявные веса каналов. Это аудит копий, не полноценное новое обучение с меньшим lr. | [Параметры обучения](tissue-training-review.md) |
| P9. Возврат к исходному стенду: lr, затем активации | Без локальной/частой истории. Последовательно сравнили lr, Tanh/SiLU/LeakyReLU, линейный/обычный/масштабированный Tanh-выход. Общий validation-выбор не дал универсального test-выигрыша. Обычный Tanh ±1 STD ограничивал представимые приращения. | [Подбор параметров](vertical-tuning.md) |
| P10. Бюджет ×10 и уменьшенный lr | 10000 one-step + 20000 BPTT updates, четыре lr. Выбрана общая пара 0,001/0,0003; основная польза пришла от бюджета. Механика 4: position RMSE 0,0083/0,0306/0,0635 mm на 20/60/120 ms. Относительная ошибка Jacobian скорости на 60 ms всё ещё 52,5% в шести пробах. | [Длинное обучение](vertical-budget.md) |
| P11. Отдельное обучение текущего h1 на моторных пробах | Та же 4×128 SiLU/8 входов/RMSprop, фиксированные 32/12/12 эпизодов independent/reciprocal/common/multisine, 50000 updates. Новый test q20/v20: 0,041 mm/2,53 mm/s против 1,00 mm/101,16 mm/s у parallel actor-best. Прогноз заметно лучше, но Jacobian 60 ms на 12 общих пробах хуже: 61,0% против 30,1%. Новый PPO не проводился. | [Моторное исследование](body-predictor-pretraining.md) |

Результаты P10 относятся к исходной компактной схеме без истории ощущений
и резервуара, не являются финальной моделью, вобравшей все изменения P2–P8.
Результаты получены на фиксированном распределении эвристики; их перенос
на текущую PPO-policy, другую массу или произвольные команды не установлен.

### 3.2. Контроллер и критик

| Опыт / категория | Что меняли и результат | Подробности |
| --- | --- | --- |
| C1. PPO за положение/скорость | Отдельные actor/critic 128×128 Tanh, прямые Beta-команды. Test pass вариантов 1/2/3/4: **5/5, 5/5, 2/5, 3/5**; steady RMSE 0,359/2,887/6,256/4,213 mm. Задержанные механики чаще дают постоянное смещение. | [Позиционный PPO](vertical-ppo.md) |
| C2. Изолированный подбор десяти параметров | На вариантах 2/3/4 по одному меняли lr, rollout, entropy, lambda, gamma, batch, epochs, clip, target KL и ширину position reward. 48 ветвей продолжения с общим родителем, не обучения с нуля. Есть локальные улучшения; полного освоения задержанных механик нет. | [Таблицы sweep](vertical-ppo-sweep.md) |
| C3. Награда за ускорение из PD | Заменено только позиционное слагаемое на совпадение фактического среднего ускорения с PD-эталоном в начале интервала. Варианты 1–4: test по положению по 1/5, хуже C1. Уменьшение acceleration RMSE не дало точного позиционирования. | [Acceleration PPO](vertical-acceleration-ppo.md) |
| C4. Низкоуровневая цель «ускорение через 40 ms» | Задание с очередью и preview 0/20/40 ms, новые профили ускорений; целей положения нет. **0/16** ненулевых test-профилей освоено. Нулевой профиль прошёл только вариант 4. Это другая задача, не изолированная поправка тайминга C3. | [Scheduled PPO](vertical-scheduled-ppo.md) |
| C5. Методология MuscleMimic, CPU-адаптация | Reference imitation, preview, нормировки, Gaussian, SiLU/LayerNorm, исходные PPO/GAE/Muon. Реально **4×256**, а не source-config 4×1024; 128 updates, 327680 transitions на механику. Все клипы завершаются, strict test 2/5, 2/5, 1/5, 0/5. Полной репликации исходной статьи нет, плато не установлено. | [MuscleMimic](vertical-musclemimic.md) |
| C6. Adam против Muon в C5 | Только механика 4, одинаковые 128 итераций. Muon test RMSE 20,62 mm, Adam best 29,78 mm; оба strict 0/5. Adam после best ухудшается. CPU-замер полного PPO-update быстрее примерно в 11,7 раза у Adam; это отдельный benchmark. | [Оптимизаторы MuscleMimic](vertical-mimic-optimizers.md) |
| C7. Архитектура/оптимизатор собственного PPO | Механика 4, семь обучений с нуля по 131072 перехода: контроль, SiLU, 4×128, RAdam, RMSprop, Muon и комбинация 4×128 SiLU RMSprop. Muon best: steady test 2,44 mm, 4/5; deep 2,92 mm, 4/5; комбинация 2,52 mm, 4/5. Ни одна не прошла 5/5. Глубина и Muon помогли части метрик; комбинация не стала общей лучшей. | [Архитектурный опыт](vertical-architecture-ppo.md) |
| C8. Плотность заданий + нелинейная награда | Только 4×128 SiLU RMSprop: 9→33 train-сценария, логарифмическая позиционная награда с ε=5 mm. Старый test 4/5→5/5, RMSE 2,52→3,08 mm; расширенный test 9/11 у обеих, RMSE 2,87→3,57 mm. Перелёты вниз 6,02/9,59 mm исчезли, подъёмы медленнее; смещение равновесия осталось. | [Dense/log PPO и движение](vertical-precision-ppo.md) |
| C9. Масса — только оценка переноса | Замороженный C8 best, 0,5/1/1,5/2/3/5 kg. На 1 kg — 9/11; на остальных — 0/11, без физического выхода из workspace. При 1 kg пик верхней activation 33,4%, excitation 39,2%. Насыщение не объясняет ошибку; обучение на нескольких массах ещё не выполнено. | [Масса](vertical-mass-ppo.md) |
| C10. Независимое качество critic | Тот же C8 best, 12 состояний × 6 stochastic-продолжений по 16 s, без critic-bootstrap. Mean bias −0,409, RMSE 0,455 при returns 8,07–8,83; EV≈0,19 и пример неверного ранжирования. Погрешность средних MC меньше найденных расхождений; главная причинная роль critic не доказана. | [Аудит критика](vertical-critic-audit.md) |
| C11. Общий encoder и auxiliary prediction | Три новых обучения по 131072 перехода с единым exact-KL guard: раздельные / shared / shared+predictor. Test RMSE 8,26 / 6,81 / 10,09 mm; pass 5/11 / 5/11 / 3/11. Предиктор обучился, общего улучшения управления/critic нет; строгий guard часто отменял updates. | [Первое сравнение](shared-encoder-ppo.md) |
| C12. Признаки предиктора с раздельными градиентами | Собственный predictor обучает h1; actor/critic получают stop_gradient(h1) и собственные h2/h3. Frozen/online по 131072 перехода: best test 3/11 и 8,32 mm / 8/11 и 4,53 mm. Online выполняет все четыре движения, last хуже (5/11); critic MC RMSE хуже 0,315→0,465. Отдельное предобучение — P11, перенос — C13. | [Раздельное обучение](detached-predictor-ppo.md) |
| C13. PPO с предобученным h1 | Три matched ветви по131072 PPO-перехода: random frozen / pretrained frozen / pretrained online. Best test **3/11;8,32 mm / 10/11;3,19 mm /1/11;19,87 mm**. Фиксированный предобученный h1 помог на этом seed; online специализировался на узких траекториях и забыл широкие моторные пробы. Все4 движения frozen проходят, провал — hold+70 mm. Last хуже best; PPO ещё нестабилен, масштаб h1 отдельно не контролировался. | [Перенос признаков](pretrained-predictor-ppo.md) |

В C1–C10 сравниваются разные критерии и наборы: RMSE всего reference-клипа
MuscleMimic нельзя ранжировать напрямую вместе с RMSE последней секунды
позиционного эпизода. В C8 одновременно менялись reward, train и validation;
отдельные вклады не изолированы. Удаление перелёта не равно точному попаданию:
на подъёме к +60 mm новая модель останавливается примерно на +55,34 mm.

### 3.3. Коды движений и условный дискриминатор

Добавлено16 ноября. [Tracking-иерархия](ase-vertical-stand.md):E(R) и lower
actor обучаются PPO по q/v,затем frozen lower управляется верхней policy.
Финальная train-калибровка скоростных весов дала20/20 test,scored1,066 мм.
Это успешное локальное демо±30 мм/1 кг,не исходный adversarial ASE.

[Полный CALM-путь](calm-vertical.md):unit-sphere E,условный D на реальных,
generated/replay и несовместимых парах,чистая adversarial reward нижнего PPO;
затем task-PPO по frozen мышечным навыкам. Проверены частота D8/32,
длительность кода200…1000/1000…3000 мс и mode mean/sample.
163840 lower transitions,16384 upper decisions. Новая полезная policy
не получена:верхний validation0/8,два других noise набора0/8. При этом D
начал различать кодовое соответствие;исполнение среднего оказалось
неэквивалентным обученному распределению при нелинейной активации.
Рабочее tracking-демо сохранено. Дополнительная continuation с фиксированным E не исправила управление;
условное ranking D на1240 validation парах осталось около55%.

## 4. Что удалось и что не установлено

| Относительный успех | Что остаётся открытым |
| --- | --- |
| Imitation и обучение по механическому ускорению дали отдельные полезные навыки руки. | Это не успешное PPO на всей MyoArm-программе; контакт/утомление/смена условий требуют собственных проверок. |
| PPO действительно освоил позиционирование простого вертикального стенда, особенно вариантов 1/2. | Статические ошибки, перенос на другую нагрузку, стабильность поздних updates и выполнение ускорительных заданий. |
| Ближний прогноз положения стал очень точным на траекториях эвристики. | Точность воздействия новой команды и качество градиента; «хороший прогноз» не означает «готовая модель для actor». |
| История, размер, функции активации, lr и бюджет влияют на результат. | Ни одна настройка не стала универсальным решением; больше updates не создаёт новых физических примеров. |
| Есть реальные аудиты GAE, critic, native replay, переноса checkpoint и торможения. | Корреляция плохого critic с плохим actor не доказывает единственную причину неуспеха. |

**Не смешивать входы разных опытов.** В C8 у actor/critic по 13 входов:
q/v, две длины волокон, две активации, четыре pending-команды, два предыдущих
возбуждения и цель. Нет отдельных сил/strain-сенсоров и сенсорной истории.
Расширенные локальные ощущения из predictor-веток туда не переносились.
Actor и critic в C8 имеют **раздельные** 4×128 SiLU сети. Более поздний
эксперимент с общим кодировщиком описан в C11, detached-признаки — в C12;
они не меняют прежние defaults.

## 5. Следующий шаг: общий кодировщик

**Обновление 2026-11-07:** после документальной паузы владелец разрешил
[первый эксперимент с общим кодировщиком](shared-encoder-ppo.md). Реализация
добавлена, сравнение трёх ветвей завершено: общий encoder без предиктора дал
5/11 test, с предиктором — 3/11; подробности и ограничения — в отдельном отчёте. Ниже сохранена исходная постановка идеи: три задачи над общим
представлением состояния вертикального стенда:

Продолжение C12: [раздельное обучение признаков предиктора и PPO](detached-predictor-ppo.md).
PPO использует detached-представление и собственные ветви, не обучает predictor
своими ошибками. Там же записана следующая гипотеза: предварительные моторные
пробы плавными случайными командами до PPO. Их отдельное обучение предиктора
теперь выполнено в [P11](body-predictor-pretraining.md); перенос в PPO проверен
в [C13](pretrained-predictor-ppo.md).

```mermaid
flowchart LR
    S["Текущее состояние и память команд"] --> E["Общий кодировщик"]
    E --> A["Actor: распределение возбуждений"]
    E --> V["Critic: V состояния"]
    E --> P["Предиктор: следующий физический переход"]
    A --> U["Выбранная команда"]
    U --> P
    U --> M["Настоящая физика MuJoCo"]
    M --> Y["Фактический следующий сенсорный кадр"]
    Y -. "Только метка ошибки прогноза" .-> P
```

Кандидат архитектуры: **два общих слоя по 128 SiLU**, затем по два собственных
слоя actor/critic, отдельная голова предиктора. Команда добавляется в predictor
после её выбора actor; critic оценивает V(s), не Q(s,a). Канал цели и точный
состав общего входа нужно закрепить в протоколе до запуска. Нейронного
прогноза транспортной очереди не требуется: её причинный сдвиг остаётся явным.

Actor получает PPO-loss, critic — регрессию TD/GAE-return, predictor —
нормированную ошибку реально наблюдавшегося перехода. Общие веса получают
сумму этих градиентов с явно заданными коэффициентами. Будущие ощущения
не подаются в actor; PPO в первом опыте получает **настоящие физические
траектории**, не воображаемые rollouts и не градиент через модель динамики.
Это проверка пользы представления, а не готовый иерархический контроллер.

Перед запуском нужно зафиксировать:

1. **Контроль:** независимый текущий baseline; общий кодировщик без prediction-loss;
   тот же общий кодировщик с prediction-loss. В последних двух одинаковые
   архитектура/инициализация, данные заданий, reward и бюджет. Различие числа
   параметров с независимым baseline учитывать отдельно.
2. **Loss/обновления:** train-only масштабы сенсорных ошибок, вес prediction-loss,
   частоту updates и защиту PPO от чрезмерного сдвига общей representation.
   Обычный PPO clipping сам по себе не ограничивает изменения от auxiliary-loss;
   нужно контролировать KL policy с учётом всех updates.
3. **Проверку:** одинаковые tracking-критерии, full/steady RMSE, перелёты,
   торможение и установление; critic — независимые MC-продолжения стохастической
   policy; predictor — прогноз на 20/60 ms и ошибка воздействия команды.
   Известные test-сценарии не представлять новым независимым benchmark.
4. **Разнообразие:** обучение на нескольких массах и проверка промежуточных
   неучебных масс — отдельная гипотеза. Не приписывать его эффект общему
   кодировщику, меняя одновременно все условия без контроля.

Ожидаемый эффект — полезные физические признаки и возможность более частого
обучения представления по каждому переходу. Это не обещание улучшения critic
или устранения временного credit assignment; градиенты трёх задач могут
конфликтовать. В первоначальной постановке детали оставались открытыми;
параметры и фиксированный бюджет первого запуска теперь заданы в
[протоколе сравнения](shared-encoder-ppo.md).

Апикальные сигналы и замена backprop остаются темой отдельного проекта `bnn`;
в myo сейчас сохраняются обычный backprop и PPO. Двухуровневое управление,
мышечные синергии, обучение на модельных траекториях и прямое управление
через дифференцируемый предиктор остаются другими гипотезами, не результатами
или обязательными частями этого ближайшего опыта.
# 2026-12-05: continuous acceleration lower и калибровка critic

[ACC-WINDOW-02](acceleration-window-continuous-protocol.md) меняет один фактор:
продолжает физику/FIFO/историю через PPO rollout без training reset1,2с.
Остановлен владельцем на45056 motor/133888 D; best M0,986189/coverage0,
нового lower нет. Прежнего взрыва V до1,99e12 не наблюдали; max≈695→320.
[Frozen диагностика](acceleration-window-continuous-debug.md) показывает V≈290
против физического return≈133 и доминирование ошибки V в GAE над почти
плоской наградой. Critic умеет приблизить отдачу, но дополнительные updates
на старых завышенных targets не гарантируют правильной оценки. Run interrupted,
не plateau; motor/D обучение не возобновляли. Все исторические исходники сохранены.
