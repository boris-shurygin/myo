# Нормировка кода движения в PPO

[KS-CODE-NORM-01 v1.0](kinematic-skills-code-normalization-protocol.md),16 декабря2026.
**В этом продолжении нормировка не дала нового лучшего контроллера.**
Она немного уменьшила ухудшение относительно raw-контроля, но обе ветки
остановились по плато, а best остался исходным checkpoint204800.
Полный учебный репертуар не освоен.

## Что именно сравнили

Два warm старта от fullbank best204800: raw unit z8 против fixed
train-only `(z−mu)/sigma` перед actor/critic. Mu/sigma один раз вычислены
по2520 окнам12 train clips, без dev/test; затем заморожены. E продолжал
обучаться. D и E regularizer по-прежнему получали raw unit z.
Нормировка V, state18, награда и GAE не менялись.

Начальное поведение сохранено affine reparameterization:
`Wz_new=Wz_old*sigma`, `b_new=b_old+Wz_old*mu`. Первые Linear обеих веток
переведены в double. Initial M32 идентична2,645519829719795;
max action mean error2,22e−16,raw V3,41e−13;64 native cases воспроизведены.
То есть стартовая разница поведения не объясняет результат.

После смены координат старые diagonal RMSprop moments нельзя точно
пересчитать при центрировании без cross moments. Поэтому **обе ветки
получили новый RMSprop**. Остальные веса, D optimizer/replay, value statistics,
RNG/sampler/FIFO/history, `_last_obs` и накопленные counters сохранены;
parent study и более ранняя ancestor_study сохранены отдельно.
Это matched warm restart с общей подготовкой, не обычный resume старого
optimizer и не сравнение с историческим raw запуском без подготовки.

Прежние физика1мс/1кг/две80Н мышцы, transport40мс, activation15/50мс,
упругость мышц/series tendons, frozen lower5мс, middle20мс.
E/actor/critic по2×128SiLU, unit code8, Beta2→absolute q*/v*.
LR7,5e−6/k81/gamma.99/lambda.95, PPO1024/128/10,
reward scales5мм/50мм_с и приёмка5мм/10мм_с — одинаковые.
Новых фаз discovery/probe не назначали: исследовали продолжение готовой сети.

## Динамика на одинаковом объёме

M32 — macro по train24+validation8, меньше лучше. Success требует32/32
дважды; best учитывает initial. Test в selection/monitor не входит.

| Новых middle решений | Raw M32 | Standardized M32 | Raw pass | Standardized pass |
|---:|---:|---:|---:|---:|
|0|2,645520|2,645520|8/32|8/32|
|8192|2,689097|2,682156|8/32|8/32|
|16384|2,739383|2,727347|7/32|7/32|
|24576|2,839231|2,816253|6/32|6/32|
|32768|2,928030|2,900703|6/32|7/32|

**Обе остановки — motor_plateau на накопленном237568**, не исчерпание
миллионного бюджета. После minimum32768 выполнены четыре контроля без
совокупного улучшения≥2%. Все четыре M32 хуже initial. Plateau означает
условие принятого протокола этой стадии, не предел обучаемости сети.

Разница last M32 в пользу нормировки0,02733, или0,93% относительно raw.
Но относительно initial raw ухудшилась на10,68%,standardized на9,65%.
Разница в одном pass — validation; **train остаётся0/24** в обеих ветках.
Нельзя объявлять уменьшение деградации успешным обучением репертуара.

[Кривые M32/pass/split](../runs/kinematic_code_normalization/KCN01/learning.png).

## Финальные физические проверки

Все best/last mean train/dev/test панели завершены, failures0.
На best дополнительно sampled test seeds801…816; noisy dev и noisy last
не запускались, как заранее оговорено для ограничения нагрузки ноутбука.
Знакомый test уже использовался ранее, это не новый независимый holdout.

| Снимок | Train pass / M | Dev pass / M | Test pass / M |
|---|---|---|---|
|Initial / best обеих веток|0/24 /3,40723|8/8 /0,36038|0/8 /2,79728|
|Raw last237568|0/24 /3,77723|6/8 /0,38042|0/8 /3,31392|
|Standardized last237568|0/24 /3,74482|7/8 /0,36836|0/8 /3,28491|

Best физически одинаков: q/v RMSE train9,297мм/13,060мм_с,
test9,631мм/11,670мм_с. Sampled best test8/128 в обеих ветках,
M2,75607. Last standardized test10,501мм/12,833мм_с против
raw10,554мм/12,891мм_с: различие небольшое и не меняет ни одного test pass.

[Последние удержания и выдаваемые q*](../runs/kinematic_code_normalization/KCN01/holds.png) ·
[Последние движения против эталонов](../runs/kinematic_code_normalization/KCN01/motions.png).

## Что исключили и чего не доказали

Нормировка реально действовала: initial channel sigma0,29443…0,39258
превратились в std≈1; в standardized last processed std0,9724…1,0187,
максимальный абсолютный mean0,0733. Fixed statistics не перестали
соответствовать распределению на протяжении этой короткой ветки.
Raw z в обеих ветках оставался на единичной сфере.

У каждой ветки **2560/2560 новых PPO minibatches приняты**, KL rollback0,
whole-rollout LR backoff0. Max KL raw0,01584,standardized0,01797 — ниже0,03.
D выполнил+256 updates на ветку и проходил readiness; motor reward от него
не зависел. Остановка не вызвана блокировкой optimizer или D gate.

Критик всё ещё даёт невозможные raw V>100 при reward≤1/gamma.99:
raw2783/32768 sampled rollout states,standardized2779/32768.
Это присутствие ошибки калибровки, не точное сравнение RMSE V и не новая
проверка ранжирования локальных действий. Высокий EV относительно
bootstrapped targets не выдаём за точность настоящего return.

Успех normalized supervised readout не перенёсся автоматически на PPO.
Этот опыт показывает: **одной данной стандартизации недостаточно в данном
режиме продолжения**. Он не исключает пользу нормировки при fresh training,
другом LR или сохранённых/иначе преобразованных optimizer states.
Один training seed; обе ветки происходят от одной линии. Не доказано,
что найденная ранее ошибка GAE — единственная причина плато.

Следующий причинный контроль — lambda.95→1 при остальных фиксированных
условиях. Нормировку и исправление credit assignment не смешивали в одном
опыте; обучение lambda1 здесь не запускалось. Рабочий source controller
и frozen lower не перезаписывались.

## Журнал исполнения и проверок

| Run / версия | Опыт | Статус / время |
|---|---|---|
|KCN01/preflight /1.0|64 initial cases; по2 повторения native1024/80 PPO+8D для каждой ветки|Exact resume и external code API passed; discarded copies|
|KCN01/raw /1.0|+32768 middle /+131072 lower решений;+2560 PPO/+256D|motor_plateau;training+controls432,64с|
|KCN01/standardized /1.0|+32768 middle /+131072 lower решений;+2560 PPO/+256D|motor_plateau;training+controls444,44с|

Время training+controls не включает final panels. Все тяжёлые процессы
последовательны, CPU12/nice19/ionice3/Torch+BLAS1, headless/local.
Unit2passed; full412passed/1failed/1skipped (611,43с), единственное падение —
прежний UDP socket запрет sandbox, отдельный loopback repeat1passed.
Новых learning source изменений после начала опытов нет.
Полные команды и independent final checks — в [validation](validation.md).
Generated artifacts ignored: `runs/kinematic_code_normalization/KCN01/`,
per-arm protocol/config/source snapshots, initial/best/last checkpoints,
evaluations/updates/code statistics; общий comparison.json и PNG.
