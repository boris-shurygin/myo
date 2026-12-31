# GOAL-SKILL-UPPER-01 v1.0

30 декабря 2026. Протокол до первого PPO rollout. База: **PPO-MUSCLE-1.0**;
расписание широкого исследования/закрепления — MHP01 v1.0.
Журнал: [goal-skill-upper-results.md](goal-skill-upper-results.md).

## Вопрос и граница уровней

Новый baseline трёхуровневой системы, не matched сравнение с историей:
может ли fresh верхний PPO решать прежние восемь задач удержания и смены
цели через пять фиксированных навыков MHP01 **без EMA-памяти**?
Нижний speed50/best, средний MHP01/best131072, его E и оценщик S/MH01
заморожены. TM01 не используется. Прямых q*/v* или мышечных команд верхний
не выдаёт. Пять канонических кодов получаются из TRAIN references через
сохранённый E; новых кодов/смесей/дообучения среднего в этом опыте нет.

## Физика, время и задачи

Прежняя физика 1 кг, две мышцы по 80 Н, независимое упругое сухожилие,
transport40мс, activation15/50мс, fatigue off. MuJoCo1мс/lower5мс/
middle20мс/**upper100мс**. Каждый верхний выбор действует пять middle
интервалов, но средний на каждом из них пересчитывает q*/v* по новым
ощущениям, а нижний — excitation каждые5мс. Никаких мгновенных коррекций.

Задачи — неизменённые `compact_tasks(split, stage=0)`: четыре hold и четыре
step (0→±width и −width↔+width), episode6с, step onset400мс.
Train width/inner=6/2мм, dev=5/3мм, test=5,5/2,5мм. Восемь случаев каждого
split; train предъявляются перемешанными полными восьмёрками. Синусоида,
дальние положения и движение по анимации в этот baseline не добавляются.

Reset: `reset_position(start)` с полной очередью/мышечными состояниями;
1с физической стабилизации нижним на(start,0), как при подготовке K5T01,
затем100мс чистого прогрева средним с кодом hold. Эти действия не PPO.
Состояния подготовки кэшируются по start, считаются отдельно и сохраняются;
test старты готовятся только после выбора. Часы задачи начинаются после
прогрева. При resume нет повторной подготовки/обнуления очередей.

Терминальные неуспехи: native physical failure либо выход q за±18мм.
Последнее — явно обозначенный guard области этого опыта, не медицинская
граница и не доказательство освоения средним всех состояний внутри неё.
Никакого rescue/reset скорости или изменения массы. По достижении6с — true
terminal, без bootstrap; technical rollout cut продолжает bootstrap.

## Входы и архитектура

Upper observation18: q/v history на0/100/200мс (6), заданные q/v сейчас и
через100мс (4), текущие ошибки q/v (2), one-hot последнего кода (5),
**critic-only remaining seconds** (1). Масштабы q50мм, v100мм/с.
Будущие заданные цели допустимы; будущих физических outcomes нет.
Actor получает первые17, critic все18; скрытые слои каждого2×128SiLU.
Critic ValueHead с output-preserving нормировкой returns с первого rollout.
Все обучаемые веса/RMSprop/value statistics fresh seed0. Среднему остаются
прежние state18+code8; входы нижнего и физика не меняются.

Upper action — Discrete(5): hold/up/down/fast_up/fast_down. Это намеренный
выбор интерфейса: проверяем знакомые точки latent пространства, не надеемся
на непроверенную интерполяцию между пятью кодами. Actor/critic/E среднего
не обучаются, D отсутствует. S используется только как frozen оценщик.

## Награда, стиль и независимая приёмка

На каждом20мс физическом отсчёте:

`cost=min(((q-q_goal)/.005)^2 + .25*((v-v_goal)/.010)^2,25)`.

S видит прежнее newest-first окно16q/v за300мс с прежней нормировкой.
`style=max_k S(history, canonical_k)` по пяти эталонам. Это прокси близости
к **любому знакомому локальному движению**, не отдельная доказанная сеть
человеческой естественности. Её максимум не заставляет верхний исполнять
один код300мс и не считает смену намерения ошибкой выбранного эталона.
Условная S текущего кода тоже записывается, но не определяет reward.

Reward верхнего — среднее пяти `−cost+.15*style`; при failure ещё−10.
Квадратичная cost даёт сигнал и далеко от цели, без плоского хвоста exp.
Заданные q/v относятся к реальному текущему моменту задачи, а не к кадру
эталона среднего. S/методика её обучения не меняются.

Приёмка прежних compact целей: доля отсчётов с|q−q_goal|≤2мм и
|v−v_goal|≤10мм/с не менее90%; hold после400мс, step после onset+1с.
Дополнительно mean style на этом же участке≥0,80, без failure/guard.
M случая = mean(uncapped squared cost+.15*(1−style))+100*failure.
Показываем q/v RMSE, долю попаданий, style, частоты и смены кодов отдельно.
Best: failures/−passes/M, равенство оставляет ранний. Mean train8+dev8 дважды
подряд — training success; отложенный test8 показываем отдельно и честно.
Test не управляет выбором/остановкой. Sampled test seeds801…816 для best/last.

## Наследование PPO и явные overrides

RMSprop alpha.99/eps1e−5/momentum0/decay0, rollout1024 upper решений,
minibatch128/epochs10, clip.2, entropy.001/value.5/gradnorm.5, lambda.95.
Gamma=.99^5 сохраняет физический discount исходного20мс γ=.99, а не
механически переносит среднее gamma1 на задачу6с.
Exact **Categorical** KL≤.03 по всему rollout, rollback weights+optimizer;
полностью отклонённый rollout делит LR пополам до1e−7. Нормировка V с начала.

Beta k неприменим к выбору одного дискретного навыка. Вместо него явно
регистрируется `p=(1−epsilon)*softmax(logits)+epsilon/5`. Это собственное
распределение policy: sampling/log_prob/entropy/KL используют одну p,
никакой подмены выбранной команды. Mean evaluation — argmax(p).
Смена epsilon меняет probabilities, а не только дисперсию; не называем
это эквивалентом Beta k. Детерминированный argmax при этом сохраняется.

|Стадия|Предел LR|epsilon|Переход|
|---|---:|---:|---|
|discovery|3e−4|.20|min32768 и stale4|
|consolidation|3e−5|.05|32768|
|acquisition|1.5e−5|.01|min32768 и stale4|
|refinement|7.5e−6|0|min32768 и stale4|
|probe|7.5e−6|.20|8192|
|narrow|7.5e−6|0|min32768 и stale4; два failed полных цикла → plateau|

Eval каждые8192 upper решений; cap1048576 upper решений всей линии.
Счётчики upper/middle/lower/physics и подготовки отдельные: один upper
обычно5 middle=20 lower=100 physics шагов. Не выдаём upper budget за число
нейронных/моторных обновлений нижнего. Success может остановить раньше.
Прогресс — cumulative M−2%, либо M отдельной семьи hold/step−max(.002,2%),
либо первый проход отдельной train/dev цели; последние четыре проверки без
прогресса после min-stage — plateau. Счётчики/resume не сбрасываются.

## Запуски, проверки и пределы

|Run|Версия|Инициализация|Статус до запуска|
|---|---|---|---|
|preflight|1.0|fresh temporary seed0; frozen MHP01 best|Не запущен|
|GSU01|1.0|fresh seed0; не веса preflight|Не запущен|

До main: strict identity/load frozen сетей; middle task_from_code равен
прежнему predict+relative mapping; все частоты/causal history/goal preview/
clock mask; пять кодов и смены без подмены мышц; reward/S и terminal/cut;
sampling likelihood + KL на полном categorical; реальный PPO update и exact
следующие rollout/weights/optimizer/RNG/world после resume; compact pytest.
Эвристический выбор навыка — только достижимый диагностический ориентир,
не учитель PPO и не обязательное отдельное обучение прямого исполнителя.

Один training seed, готовой matched upper контрольной сети этой трёхуровневой
схемы нет. Не проверяем новый репертуар, смеси кодов, EMA, возраст намерения,
joint training и полноценную естественность человека.
Один тяжёлый процессCPU12/nice19/idle I/O/Torch+BLAS1, headless локально.
Сохраняются source/protocol SHA, frozen identities, physics, task splits,
action/observation layouts и полный runtime. Generated runs/goal_skill_upper/
ignored. Все изменения — новой версией до применения, история сохраняется.
