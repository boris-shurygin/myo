# SKILL-SERVO-ASE-01 v1.0

14 декабря2026. База: **PPO-MUSCLE-1.0**. Новый двухуровневый baseline,
а не причинное сравнение с прежним прямым ASE. Журнал и результаты:
[servo-skills-ase-results.md](servo-skills-ase-results.md).

## Вопрос и границы

Может ли уровень навыков изучить разнообразные плавные движения вертикального
стенда, управляя ранее обученным мышечным регулятором вместо возбуждений?
Нижний уровень фиксирован. Контроллер целей не обучаем.
Схема ASE: случайный непрерывный код, безусловный D естественности и сеть Q,
восстанавливающая код по физическому движению. Это не CALM: нет кодировщика
конкретного эталона и требования «один код = один клип».

## Физика, данные и интерфейс

- Variant4: груз1кг, две мышцы80Н, независимая упругость сухожилия и пассивная
  упругость мышцы, transport delay40мс, активация15/50мс, физика1мс.
- Frozen lower: `runs/muscle_length_fast/continued5/last.zip`, SHA256
  `9b64c4d7b6d0bb5a5d90ca7182b56b6dc7556386578aef9c16a965c16e2ed49f`.
  Actor2×32 SiLU,2180 параметров, Beta mean каждые5мс. Нижний critic не вызываем.
  Перед запуском проверяем strict loader и точное воспроизведение native траекторий.
- Банк тот же: `runs/muscle_length_ppo/dataset.pt`, SHA256
  `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
  Train12, dev4, test4 клипа6с: удержание, плавный перенос, синусоида,
  асимметричное движение. Берём **фактически записанные** q/v, не цели эвристики.
  Команды эвристики не становятся метками действий. Test не используется для выбора.
- Middle20мс: выдаёт4 абсолютных мышечных задания, удерживаемых4×5мс:
  `target=[.48,.48,0,0]+[.05,.05,.03,.03]*clip(raw,-1,1)` в м и м/с.
  Это диапазон заданий, а не обещание достижимости каждой независимой комбинации.
  Не вводим обратную связь напрямую в активацию и не обходим физику.
- Actor/critic:24 значения состояния +8D код. Порядок задан в STATE_NAMES:
  q/v, длины/скорости волокон, длины/силы сухожилий, активации, последние3
  выданных мышечных задания (60мс). Очередь возбуждений видит только нижний.
  Lower сохраняет исходные causal sensor/history30 входов; его critic clock
  не используется actor. Будущих результатов, фазы или номера эталона нет.
- D/Q:16 кадров q/v newest-first, шаг20мс, span300мс,32 значения.
  Ни код, ни эталон, ни мышечные команды не подаются в D.
- Reset:50% q0 с физическим preload и явным flat past,50% native train snapshot
  кадров15…180 с восстановленными FIFO/активацией/упругостью и реальным прошлым.
  Эпизод6с, workspace |q|>.25м — terminal; time limit bootstrap сохраняется.

## Сети, обучение и намеренные отличия от default

Все middle сети fresh seed0. Actor/critic и общий trunk D/Q:2×128 ReLU;
style8→64→64→8 Tanh. Code unit sphere8, длительность1…149 middle шагов.
Это компактный ASE-inspired baseline с прежним reference backend; не точная
реплика архитектуры статьи. Freeze lower, его optimizer не участвует.

| Поле | Default | Это исследование / причина |
|---|---|---|
| PPO optimizer | RMSprop | Adam eps1e−8, совместный ASE loss из reference backend |
| Rollout |1024×1|8 сред×128,1024 middle решений; lower решений в4 раза больше|
| Minibatch / epochs |128/10|128/6; auxiliary batch32|
| Gamma/lambda |.99/.95|Без изменения, период middle20мс|
| Распределение |Beta|Raw Gaussian4, likelihood до clamp; mean/sample соответствует ему|
| KL / gradient guard |Exact Beta.03 / norm.5|Как в ASE backend: только диагностика Gaussian KL, без rollback и grad clip|
| Value / entropy / bounds |.5/.001/нет|5/0/10; advantage/value normalization включены с начала|
| Шум |Beta k1/81/729|Gaussian log_std−1.5 discovery/probe/post_probe,−2.9 иначе|
| LR |3e−4→3e−5→1.5e−5→7.5e−6|То же расписание, fresh middle не наследует LR нижнего|
| Ресурсы |CPU12,1thread|Без изменений: nice19, idle I/O, локально/headless|

Стандартные LR стадии: discovery32768, consolidation32768, acquisition/refinement
минимум32768 каждая; плато4 проверки без накопительного2% улучшения.
Probe8192, при отсутствии прогресса motor_plateau; иначе post_probe минимум32768.
Один probe, общего cap нет (явное отличие от базового1048576; остановка по плато).
Evaluation каждые8192 middle решений. Успех два контроля подряд.
На стадиях сохраняем optimizer, нормировки, replay, физику и RNG.

## Награда и D

Используется реализация [ASE reference v1.1](ase-reference-protocol.md):
`style=2*min(softplus(D),-log(1e-4))`, `skill=max(dot(Q,z),0)`,
`reward=.5*(style+skill)`. Здесь **BCE D**, не AMP least-squares. Это явная
наследуемая ASE-постановка; менять на LSGAN внутри запуска нельзя.
D real=train physical q/v windows, fake=current+replay, BCE, gradient penalty5,
head decay.01, trunk decay1e−4; D coefficient5,Q5, diversity.01.
Demo/replay32768, refresh512, replay keep.01 после заполнения.
Нормировка/sampler как в существующем ReferenceTrainer.
Отдельного D-only readiness gate нет: online joint ASE, явное отличие от
базового recovery протокола. D accuracy не является критерием моторного успеха.
Перед долгим запуском проверяем конечность награды и joint update на физических
окнах. Во время PPO журналируем real/fake accuracy и reward statistics.
Постоянное окно не объявляем автоматически плохим: удержание входит в банк.
Достаточную естественность подтверждает независимая физическая панель,
а не уверенность классификации происхождения.

## Независимая приёмка

16 фиксированных случайных кодов seed6001, из q=−18/0/+18мм, по1с.
На нижнем всегда deterministic mean. M = полусумма средних ближайших расстояний
generated→dev и dev→generated для300мс q/v окон, с масштабами train std
(floors1мм и1мм/с). Это покрытие распределения, не RMSE одного клипа.
Порог95% ближайших dev→train расстояний, фиксирован до PPO.
Best: меньше физических срывов, затем меньше M; initial участвует.
Успех:0 срывов, precision≥.8, coverage≥.8, из q0 среди кодов имеются
подъём≥5мм, спуск≤−5мм, удержание |delta|≤3мм.
Проверяем фактические траектории; D-return не заменяет эти метрики.
После выбора best: test и отдельные noisy seeds801…816 для best/last.
Один training seed; новые веса/положения/параметры тела не проверяются.

## Воспроизводимость и журнал изменений

Entry point `scripts/train_vertical_servo_skills.py`. Resolved protocol.json:
полная config, SHA source/protocol/dataset/lower, версии, affinity; source snapshot.
Сохраняются best/last, runtime всех нижних сред, history, targets, code/RNG,
optimizer/value statistics. Resume не обнуляет счётчики и монитор.
Генерируемые веса/rollouts остаются ignored.

| Дата/версия | Изменение | Run |
|---|---|---|
|2026-12-14/1.0|Новый baseline: frozen servo + компактный ASE; все отличия перечислены заранее|SS-ASE1|
