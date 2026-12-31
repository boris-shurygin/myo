# KS-CODE-NORM-01 v1.0: нормировка кодовой ветви PPO

Регистрация16 декабря2026 до запуска. База [PPO-MUSCLE-1.0](training-protocol.md),
задача [DIRECT-01 v1.1](kinematic-skills-full-bank-protocol.md).
[Журнал и результат](kinematic-skills-code-normalization-results.md).

## Вопрос и сравнение

Поможет ли стандартизация z8 актору и критику использовать информацию
о кинематическом задании? В supervised readout такая обработка помогала,
но её полезность для PPO ещё не показана. Последующий аудит нашёл ошибки
V/GAE; в этом опыте их специально не исправляем и lambda не меняем.

Две ветки с общего `runs/kinematic_skills/fullbank1/best.zip`,204800 решений,
SHA `daa43b46fe243818e7d80246582df12ba0dd41983942368836a2b21bf861327e`:

- **raw**: прежний z8 перед actor/critic.
- **standardized**: `(z−mu)/max(sigma,1e−6)` перед actor/critic.

Mu и population sigma вычислить один раз из2520 train reference windows
(12clips × frames0…209) и parent E. Зафиксировать на всю ветвь; не использовать
dev/test, не обновлять во время PPO. E остаётся обучаемым: записывать дрейф
его распределения относительно исходных mu/sigma на каждом control.
Для D, его fitting/QA и E regularizer по-прежнему используется raw unit z.
Нормировка V и физических state18 уже существует и не меняется.

## Равный начальный контроллер и общий optimizer restart

Чтобы сравнение не стало случайной сменой уже выученных команд, выполнить
в standardized affine reparameterization первого слоя обеих голов:
`Wz_new=Wz_old*sigma`, `b_new=b_old+Wz_old*mu`. Тогда действие/V на том
же входе сохраняются до первого нового обучения. State18 weights прежние.
В обеих ветках первые actor/critic Linear переводятся в float64 (compute
и ранее double), чтобы не спутать нормировку с округлением компенсированных
весов. Остальные параметры/архитектура/dtype сохраняются.

После смены координат RMSprop diagonal moments нельзя точно преобразовать
при центрировании без отсутствующих cross moments. Поэтому **в обеих
ветках новый RMSprop** с теми же настройками. Это общий warm restart,
не обычный resume старого optimizer и не сравнение с исторической raw линией.
Все прочие веса E/actor/critic/D, D optimizer/replay, raw value statistics,
RNG/sampler/physical state/FIFO/history, `_last_obs` и накопленные counters
сохраняются. Parent study архивировать. Новый monitor начинается на204800,
anchor=initial M32, phase post_probe, minimum32768 новых решений;
новую discovery/probe не назначать. Это контроль продолжения готовой сети,
не проверка обучения с нуля. LR7,5e−6/k81 одинаков в обеих ветках.

## Неизменные параметры и приёмка

Frozen lower `runs/muscle_kinematic/speed50/best.zip`, policy SHA
`e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
Две80Н мышцы/1кг, physics1мс, transport40мс, activation15/50мс,
compliant muscle+series elastic tendon. Lower5мс, middle20мс.
Native dataset SHA `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`,
12train/4dev/4test clips; native snapshots, balanced shuffle/starts0…90,
episode120 шагов. Train/dev controls starts0/90,32 случая.

Obs60=state18+reference42; E42→2×128SiLU→unit8; state18+processed code8
→раздельные actor/critic2×128SiLU; Beta2→absolute q*/v* с прежними bounds.
History/observation order и gradient routing прежние: E actor PPO+regularizer,
critic/D не обучают E. D conditional LS±1,2×128SiLU, Adam3e−4, прежние
replay/R1/L2/QA/budgets — обучаемый наблюдатель без motor reward.

Motor reward `1−min(.5*(qerror/.005)^2+.5*(verror/.05)^2,25)−10*failure`.
M10 `.5*mean((qerror/.005)^2)+.5*mean((verror/.01)^2)`;
macro train24+dev8, failures first/M then earliest tie для best.
Pass: qRMSE≤5мм,v≤10мм/с,no failures; moving span≥5мм требует
gain.5…1.5,corr≥.5. Success32/32 дважды подряд. Test не управляет выбором.

PPO1024/128/10, RMSprop alpha.99/eps1e−5/momentum0/decay0,
gamma.99/lambda.95,clip.2,entropy.001,vf.5,gradnorm.5,
normalized advantage/value, raw V GAE/bootstrap, exact Beta KL.03 rollback.
При whole-rollout rejection LR/2 floor1e−7, без сброса stale.
Controls8192, значимый совокупный прогресс2%,patience4 после minimum32768.
Stop success/motor_plateau/численный/D gate; общий per-line cap1048576
включает parent204800. Это аварийный бюджет, не желаемая ранняя остановка.
Resume сохраняет состояние и правила, не сбрасывает новый monitor/optimizer.

## Исполнение, проверка и ограничения

Ветки последовательно на CPU12/nice19/ionice3/Torch+BLAS1, headless/local.
Raw и standardized стартуют с одинаковых сохранённых RNG; после расхождения
команд одинаковый seed не означает одинаковые траектории/noise variates.
Run root `runs/kinematic_code_normalization/KCN01/{raw,standardized}`;
runner `scripts/train_kinematic_code_normalization.py`.
Checkpoint schema/source/observation/action/norm stats hashes строгие;
external code API обязано применять тот же preprocessing. Historical sources
не изменяются. До PPO: initial native panel equivalence, equal beta/V
по train windows+states; save/load/resume exact next genuine update.
Тестировать именно normalizer serialization и сохранение поведения; full pytest
для нового learned-input/checkpoint контракта, затем native preflight.

Сравнить общие8192 cuts, best/last, pass/M по split/family, KL/steps,
critic V>100 и физическую награду. Финальные mean train/dev/test best+last.
Ресурсное отличие от старого отчёта: sampled801…816 только **best test**
каждой ветки (128 случаев), а не dev/test обоих checkpoints. Отсутствие
других sampled панелей явно отметить. Ещё один seed не добавляем.
Если normalized лучше — это эффект при данном common optimizer restart;
не доказательство пользы с сохранёнными старыми moments или fresh training.
Нормировка не обязана исправить ранее найденную ошибку GAE.
Все фактические команды/проверки — в docs/validation.md, generated data ignored.

| Версия | Изменение | До применения |
|---|---|---|
|1.0|Warm matched raw/standardized, affine-preserved outputs, общий fresh RMSprop, fixed train-only statistics|KCN01|
