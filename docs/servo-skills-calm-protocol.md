# SKILL-SERVO-CALM-01 v1.0

14 декабря2026. **PPO-MUSCLE-1.0**. Пользователь выбрал CALM: кодировщик
эталона и условный D. ASE1 завершён отдельно; ASE2 остановлен по этому выбору,
его незавершённые результаты не являются результатами CALM.

## Вопрос и зафиксированный baseline

Обучаем только уровень навыков над фиксированным мышечным регулятором.
Кодировщик получает q/v эталона; actor выдаёт4 задания длины/скорости волокон;
условный D формирует всю положительную награду. Прямого tracking reward нет.
Контроллер целей пока отсутствует. Это CALM-style адаптация, не утверждение
точного воспроизведения humanoid статьи. Учебный банк и адаптер те же, что
в [протоколе стыка](servo-skills-ase-protocol.md), источник физики и lower
не меняем. Новый fresh baseline, не matched сравнение ASE/CALM.

## Физика и данные

Variant4:1кг, две мышцы80Н, независимая series elasticity и пассивная
мышечная упругость, motor transport40мс, активация15/50мс, physics1мс.
Frozen `runs/muscle_length_fast/continued5/last.zip`, SHA256
`9b64c4d7b6d0bb5a5d90ca7182b56b6dc7556386578aef9c16a965c16e2ed49f`,
actor2×32 SiLU,2180 параметров, deterministic mean каждые5мс.
Middle20мс=4 нижних шага; target center[.48,.48,0,0],scale[.05,.05,.03,.03].
Подаём `target=center+scale*(2*Beta_action-1)`; мышцы и FIFO не обходим.

Native банк `runs/muscle_length_ppo/dataset.pt`, SHA256
`a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
12train/4dev/4test записанных6-с физических клипов:hold,transfer,sine,asymmetric.
Кинематический эталон — actual q/v из записи. Teacher excitations не labels.
Эпизод2,4с=120 middle шагов, start frame train0…90, clip sampler balanced
через перемешанный список. Native snapshot/FIFO/упругость и causal history
восстанавливаются точно. Dev/test starts0,90,8 случаев на split.

## Входы и смысл кода

- E:21 q/v пары с интервалом100мс, окно от reference t−300 до t+1700мс.
  Отрицательные reference индексы явно padded первым записанным состоянием.
  Максимальный использованный индекс≤295 из301; конец не синтезируем.
  Это будущие **заданные** состояния эталона, не будущая физика ученика.
- E:2×128 SiLU→linear8→L2 sphere; code обновляется каждые20мс вслед за
  reference window. Фаза не дана отдельным числом, она представлена окном.
  Будущий goal-controller сможет выдавать code непосредственно.
- Actor:24 causal состояния/история заданий из STATE_NAMES + code8→2×128 SiLU.
  Critic отдельный2×128 с теми же входами; code для critic detached.
  У обоих нет отдельного predictor. Beta head4 пары alpha/beta.
- D:16 q/v кадров newest-first (300мс span,32 значения) + code8→2×128 SiLU→scalar.
  Не получает excitation, reference raw42, target q/v или скрытую физику.
- E обучается actor PPO +.1*(overlap alignment+.5*uniformity); D не меняет E.
  При каждом D fit real/current/replay raw references **перекодируются текущим E**.
  Во время rollout E/D неизменны; уже собранные reward/GAE не пересчитываем.

## PPO и расписание

Наследуем default буквально: fresh seed0, RMSprop alpha.99 eps1e−5 momentum0,
rollout1024/minibatch128/epochs10, gamma.99/lambda.95, clip.2,entropy.001,
value coefficient.5, grad norm.5, exact Beta KL.03 с откатом optimizer/weights,
value normalization с начала и raw V для GAE/bootstrap, PreciseBeta/PreciseBuffer.
Начальная Beta mean.5 для всех4 setpoint (не начальное muscle excitation).
LR/k:discovery3e−4/1 32768,consolidation3e−5/81 32768,
acquisition1.5e−5/729 минимум32768,refinement7.5e−6/729 минимум32768,
probe7.5e−6/81 8192; затем post_probe минимум32768 только при улучшении.
Каждые8192 mean контроль. Плато4 проверки без накопительного2% улучшения M;
успех два подряд. One probe; общего motor cap нет (явное отличие от базы).
При полном rejected rollout LR/2 до1e−7, не повышаем LR на следующей стадии.
First1024 motor decisions — bootstrap физического fake банка, без PPO update;
они входят в общий счётчик discovery. Причина — D до первого actor update.

## D: квадратичная задача и адаптивное дообучение

Осознанно используем LS/AMP-вариант conditional D: target real+1,fake−1,
`reward=max(0,1−.25*(D−1)^2)`. Physical failure−10; нет q/v tracking/effort reward.
Это явное отличие от sigmoid BCE исходного CALM; сохраняем ранее выбранный
квадратичный вариант, не утверждаем, что он оценивает метрическое расстояние.
Adam3e−4,batch128,R1=5,head L2.01,trunk L2 1e−4,grad norm5.
Real:reference history с соответствующим raw reference window. Negatives:
current/replay physical history с исходным raw reference, плюс wrong-reference
real окна только при normalized q/v MSE>.05. Не называем общие hold окна
неверными только из-за другого clip id. Replay8192 хранит raw references.

Train-only QA отдельные фиксированные windows: correct-code reward≥.65,
reward margin correct−incompatible≥.10, real и incompatible accuracy≥.7.
Bootstrap fit минимум64 updates; после PPO минимум8, далее chunks64 до QA.
Один fit cap32768, при невозможности QA — D-only recovery до131072,
plateau после32768 и6 checks без накопительного.005 QA улучшения.
Все D updates и budgets отдельно от motor; при неготовом D новый PPO не делаем.
Не требуем классификации good-policy как fake со100% accuracy: overlap допустим.
Во время D-only frozen actor/E. При D-stop сохраняем причины и фактическую QA.

## Приёмка и best

Независимо от D считаем qRMSE и vRMSE относительно native q/v после каждого
20мс шага; диагностируем и форму траектории. M — macro среднее
`.5*(qerror/.005)^2+.5*(verror/.01)^2`, меньше лучше. Success всех8 dev:
qRMSE≤5мм,vRMSE≤10мм/с,0 физических failures; у движущихся reference span≥5мм
дополнительно actual/reference span∈[.5,1.5] и correlation q≥.5.
Это инженерная приёмка воспроизведения эталона, не медицинская точность.
Best:сначала меньше физических failures,затем M; initial учитывается, ties earlier.
На каждой панели показываем hold/moving отдельно. Phase RMSE — метрика,
не слагаемое reward. По условному D дополнительно смотрим правильный/wrong код.
Train24-панель диагностическая. Test открываем после выбора best;
final best/last mean dev/test и noisy seeds801…816. Нижний всегда mean.

## Ресурсы, snapshots и журнал

Один тяжёлый процесс,CPU12,nice19,idle I/O,Torch/OMP/BLAS1,локально/headless.
Храним config,фактические shapes E/actor/D,source/dataset/protocol/lower SHA,
лучший/последний checkpoint,D/optimizer/replay,E/PPO/RMS/value stats,RNG,
native environment/FIFO/sensor buffers/sampler и monitor,счётчики bootstrap/PPO/D.
Source-pinned прежние эксперименты не редактируем. Новые runtime/runner
`vertical_servo_calm.py`,`scripts/train_vertical_servo_calm.py`.
Журнал: [servo-skills-calm-results.md](servo-skills-calm-results.md).

| Версия | Изменение | Run |
|---|---|---|
|1.0/2026-12-14|Fresh CALM по выбору пользователя, inherited frozen servo; все отличия перечислены|SS-CALM1|
