# Воспроизведение ASE на вертикальном стенде

## Паспорт

| Поле | Значение |
|---|---|
| Study / версия / дата | ASE-REPRO-01 v1.0, 10 декабря 2026 |
| Статус | v1.0 прерван технически на113664 переходах; точная зависимость перенесена в отдельную v1.1 |
| База | PPO-MUSCLE-1.0; намеренная совместная замена алгоритма по ASE |
| Журнал | [ase-reproduction-results.md](ase-reproduction-results.md) |
| Вопрос | Получится ли обучить направляемое разнообразное мышечное поведение оригинальной схемой ASE? |
| Контроль | Соответствие формулам/архитектуре официального ASE; прежний CALM не matched контроль |
| Ограничение | Адаптация метода к другой физике и CPU, не воспроизведение чисел humanoid-статьи |

Текущая [ревизия1.1](ase-reference-protocol.md) уточняет поведение pinned
зависимости. Этот документ сохраняет постановку1.0; его исходный snapshot
внутри run неизменен. Причина прерывания и фактические результаты — в журнале.

Основной источник: Peng et al., **ASE: Large-Scale Reusable Adversarial Skill
Embeddings for Physically Simulated Characters**, SIGGRAPH 2022,
[статья](https://arxiv.org/abs/2205.01906), разделы 5–8 и Appendix A.
Вторая опора — [официальный код](https://github.com/nv-tlabs/ASE/tree/6f9b4f1f289603eee6a4f45d082bc6e6d83fecec),
commit `6f9b4f1f289603eee6a4f45d082bc6e6d83fecec`.
Статья/PDF и 16 исходных файлов скачаны для чтения в ignored
`data/ase_reference/`; URL и SHA256 — `manifest.json`. Код NVIDIA имеет
research/evaluation non-commercial license; он не импортируется в runtime,
не копируется в tracked исходники и не задаёт лицензию проекта. Локальная
реализация формул написана отдельно. Весов и motion datasets авторов нет.

## Какую схему повторяем

`z ~ Uniform(S^63)` → `actor(s,z)` → мышцы → физическое окно `h`.

- **Actor** получает физическое состояние и случайный код, выдаёт среднее
  Gaussian. На нижнем уровне нет цели положения, фазы или эталонного окна.
- **Critic** получает те же `s,z`, предсказывает discounted return.
- **D(h)** получает только выполненное окно положения/скорости. Положительные
  примеры — окна записей, отрицательные — текущая политика и replay.
  D не получает код, clip ID, фазу или целевую траекторию.
- **q(z|h)** восстанавливает фактически выбранный случайный код из полученного
  движения. D и q имеют общий trunk с двумя головами. q не кодирует эталон
  для подачи на вход actor, как было в нашей CALM-линии.
- В одном optimizer step обновляются actor, V, D/q по их потерям; return
  считается заранее с фиксированными на rollout D/q. Нет ожидания readiness
  D и нет synthetic wrong-code negatives.

Одному клипу не назначается один код. Приёмка «повтори все N эталонов
по одному заданному коду» для ASE неверна. Проверяем распределение движений,
разнообразие и влияние кодов из одинакового физического состояния.

## Зафиксированная постановка

Физика прежняя: `VerticalConfig(variant=4)`, груз 1 кг, сила мышцы 80 Н,
physics 1 мс, control 20 мс, motor transport 40 мс, activation/deactivation
15/50 мс, независимое series-elastic состояние, fatigue off. MuJoCo
определяет движение. Никаких корректирующих сил или runtime teacher.

Записи: `vertical_muscles.heuristic`, семейства sine/steps/multisine,
12 с каждое, версии 0…3 train (12 записей), 4 dev (3), 5 test (3).
Сохраняются **фактически полученные** q/v, не аналитическая цель эвристики.
Сбор данных использует только существующие muscle commands. Полные snapshots
нужны для reference-state initialization с корректными активациями, сухожилиями
и FIFO; они не поступают в D/q. Команды учителя не являются метками обучения.
Split — целыми записями. Ни test, ни dev не участвуют в train normalization.
Каждая запись выбирается с одинаковой вероятностью, время окна равномерно
среди кадров, где имеется полная реальная история.

Reset: 50% стандартный сбалансированный preload в q=0,v=0; 50% полное
состояние случайного train-кадра (аналог Hybrid state initialization).
История D newest-first: 10 кадров q/v, интервал 20 мс, 180 мс между краями.
При reference reset используется настоящая предыдущая история записи;
при default reset текущий кадр повторяется, как в официальной реализации.
Episode limit 300 команд (6 с); early termination при выходе |q|>0,25 м
или native failure. Bootstrap на time limit берётся с реального следующего
наблюдения, на physical terminal равен нулю; GAE не проходит через reset.

Actor/V: 10 физических входов — q,v, две длины волокон, две активации,
четыре pending excitation; плюс z64. Нет predictor/frozen сети/целей/часов.
Нормировка входов и value с начала; raw V для GAE. Статистика наблюдений
фиксирована на время rollout и всех его updates; обновляется после блока
для следующего сбора. Это явное отличие от minibatch-обновлений RunningMeanStd
в rl_games; оно не меняет likelihood сохранённых действий внутри PPO-блока.
D/q: 20 входов (10 пар q/v), собственная running normalization.

Сети как официальный `ase_humanoid.yaml`: actor, V и общий D/q trunk
`1024→1024→512`, ReLU. Actor предварительно преобразует z через
`512→256→64,tanh`, затем concat со state. q-head64 с L2 normalization;
D-head1 linear logit. Actor-head2 linear; Gaussian independent channels,
`log_std=-2.9` фиксирован, не обучается. Полный latent_dim64 сохранён,
его избыточность для 1-DOF пока не исследуется. PyTorch default Linear
initialization, biases0; D/q heads uniform±0,1. Seed0, fresh все обучаемые
веса и Adam moments. Равенство инициализации rl_games не заявляется.

Gaussian action хранится до clipping; в мышцу идёт `(clip(a,-1,1)+1)/2`.
Log_prob/ratio относятся к исходному Gaussian action. Никакой Beta,
дифференцирования через MuJoCo или обучения возбуждениям учителя.

## Формулы и порядок обучения

При `d=D_logit(h)` официальный BCE mapping:

`r_D = 2 * min(softplus(d), -log(1e-4))`.

`r_q = max(dot(normalize(q_head(h)),z),0)`;
`r_lower = 0.5*r_D + 0.5*r_q`.

Это **BCE ASE**, а не least-squares вариант AMP. Фиксируем кодовый mapping
официальной реализации, включая clamp положительной части encoder reward.
`L_q = -mean(dot(q(h),z))`, пары только из текущего rollout.
`L_D = 0.5*(BCE(real,1)+BCE(concat(current,replay),0))`
`+5*E||grad_h d(real)||² +0.01*sum(w_logit²)+1e-4*sum(w_D²)`.
Weight penalties включают веса Linear, не biases; q-head не входит в D decay.

Общий loss: clipped PPO actor +5*value MSE +10*action-bound loss
+5*L_D +5*L_q +0.01*L_div. Без entropy bonus и gradient clipping.
`L_div = mean((mean((clip(mu(s,z1))-clip(mu(s,z2)))²)`
`/(0.5*(1-dot(z1,z2))+1e-5)-1)²)`.
Это executable формула официального кода; текст статьи описывает близкую
форму через KL фиксированных Gaussian.

Latents: normal64→unit sphere, hold randint[1,150) команд; обновляются
независимо от клипов, меняются и внутри episode. На переходе хранится
именно код, с которым выбрана команда. Default epsilon-greedy spectrum по
32 средам: `p_i=1-exp(10*(i/(N-1)-1))`, p0=1,p_last=0. В каждый шаг
с вероятностью p_i берётся Gaussian, иначе mean. Actor/advantage/diversity
учатся по stochastic mask; V/D/q используют все переходы, как в коде.

32 среды исполняются последовательно на одном CPU; inference батчем.
Rollout32 кадров на среду =1024 перехода, minibatch128, D/q32,
6 PPO epochs, gamma0,99/lambda0,95/clip0,2. Один Adam всех сетей,
LR2e−5/eps1e−8, constant. В каждой minibatch одновременно loss actor/V/D/q.
Веса D/q не меняются во время сбора/вычисления reward.
Demo/replay capacity200000, refresh demo512 за rollout, replay keep.01
после заполнения. Empty replay заменяется текущим rollout. Replay только D,
PPO не использует старые действия.

## Наследование и намеренные отличия от PPO-MUSCLE-1.0

| Поле | Default / прежняя линия | ASE-REPRO-01 | Причина |
|---|---|---|---|
| Метод | CALM conditional imitation | Unconditional D + skill discovery q | Повторение ASE целиком, не однофакторный A/B |
| Сеть / predictor | 2×128 + frozen body | Полные официальные сети, predictor отсутствует | Устранить смешение методик |
| Распределение / расписание | Beta k1/81/729 | Fixed Gaussian exp(-2.9), epsilon spectrum | Авторская exploration схема |
| Optimizer / LR | RMSprop, staged | Adam2e−5 constant, joint | Авторская конфигурация |
| Epochs / V coef / entropy | 10 /0,5 /0,001 | 6 /5 /0 | Авторская конфигурация |
| KL rollback / grad clip | .03 / .5 | Нет / нет; KL только диагностика | Авторская конфигурация |
| D readiness/recovery | До QA | Online joint updates, без gate | Исходный adversarial режим |
| Бюджет / stop | 1048576 / staged plateau | Без общего cap; ниже единое plateau | Не обрывать по малому pilot budget |
| Оценка | 8192 / tracking M | 32768 / distribution M | ASE не phase-locked tracking |

Отличия от авторской среды: MuJoCo+мышцы вместо PhysX+PD humanoid,
20 мс вместо 1/30 с, 32 CPU env вместо4096 GPU env. Размер rollout/batch
меньше в128 раз; отношение PPO batch/rollout и D/PPO batch сохранено.
10 history frames,300 episode frames,1…149 latent frames сохранены по числу,
но физические интервалы короче. Восстановление из fallen humanoid не имеет
прямого аналога и не добавляется скрытым reset или спасением.
Поэтому это проверка переноса метода, а не утверждение равенства эксперимента.

## Независимая оценка и остановка

Одинаковые 16 кодов seed6001, состояния q=−40/0/+40мм, v=0, balanced preload,
по1с mean rollout на пару. Эти 48 испытаний заново начинаются из одинаковых
состояний; код нельзя угадать из reset. D/q получают только causal history.
Физический terminal сокращает пробу, доля failures показывается отдельно.
После выбора best/last дополнительно stochastic seeds801…816 на финальной
панели и test-reference окна (не для подбора).

M: symmetric nearest-neighbor RMS distance между real generated q/v окнами
и фиксированными dev окнами. Каждый канал делится на train SD (floors
1мм/1мм/с); не используем выравнивание по фазе и не прибавляем D reward.
Пропущенные после failure окна не дополняются нулями; ранжирование best
сначала failures, затем M. Reference-панель фиксируется до PPO, до1024 окон
целыми клипами. Отдельно precision/coverage при пороге, равном95-му
процентилю dev→train ближайших расстояний, зафиксированному до обучения.
Показываем q/v distribution, зависимость поведения от z, направление,
размах, jerk proxy, D accuracy, encoder cosine, KL/value calibration.
Статистическое совпадение не объявляется естественностью полного тела.

Success gate: failures≤5%, precision≥80%, coverage≥80%; из q=0 хотя бы
один код даёт ≥5мм вверх, другой ≥5мм вниз, третий |Δq|≤3мм.
Два последовательных подтверждения. Это инженерный gate полезности стенда,
не критерий статьи. Кодам заранее не задаются семантические имена.
Plateau: минимум262144 перехода; затем6 проверок без совокупного улучшения
M на2% или уменьшения failures. Один постоянный режим LR/шума, без
придуманного curriculum или probe. Нет budget cap; stop reasons success,
motor_plateau,numerical_failure,interrupted. Счётчики не сбрасываются на resume.
Upper пока не обучается: сначала оцениваем, получился ли usable lower.
Следующий ASE upper: frozen lower+D, Gaussian→normalized z, каждые5 lower
команд, task/style0,9/0,1; его задачи/приёмка получат отдельный протокол.

## Запуск и воспроизводимость

До PPO: dataset physical feasibility, проверки формул против официальных
методов, новый sampling/likelihood, reset+history, GAE terminal/truncation,
точное save/resume следующего rollout/update; полный pytest.
Короткие plumbing проверки не считаются результатом motor learning.

Ресурсы наследуются: один heavy process CPU12/nice19/idle I/O/threads1,
короткие проверки CPU13. Python3.12 `.venv/bin/python3`; без облака.
Checkpoint хранит config, state/action order, model/source/dataset/protocol
SHA, веса/Adam/RMS/replay/demo/RNG, физику/FIFO каждой среды и latent clocks.
Иная physics/dataset/source/protocol — отказ strict resume.

| Run | Версия | Начало | Статус |
|---|---|---|---|
|ASE01-main|1.0|Seed0, все веса fresh|Прерван технически113664; продолжение алгоритма отдельным fresh1.1 |

Команды/фактический config и SHA записаны runner в `runs/ase_repro/`.
Исходный snapshot1.0 внутри run сохранён; текущие статусы не меняют его hash.

## Журнал изменений

| Дата / версия | Изменение | Намерение | Граница |
|---|---|---|---|
|10 декабря /1.0|Новая отдельная ASE-линия|Воспроизвести согласованную авторскую схему|До данных/PPO; прежние run не являются matched контролем|
