# MUSCLE-LENGTH-SIZE-01 — протокол v1.0

13 декабря 2026. Статус до запуска: подготовка.
База: **PPO-MUSCLE-1.0** и **MUSCLE-LENGTH-PPO-01 v1.1**.
Журнал: [muscle-length-size-results.md](muscle-length-size-results.md).

## Паспорт и гипотеза

Проверяем только ёмкость актора: достаточно ли 2×32 SiLU вместо 4×128
для непосредственной регуляции длин/скоростей двух мышц? Critic остаётся
4×128 SiLU. Контроль — завершённый `runs/muscle_length_ppo/ML01-fresh`,
тот же seed0 и **тот же файл** `runs/muscle_length_ppo/dataset.pt`.
Это не сравнение частоты, transport, шума или новой награды.

Новая policy fresh; меньший actor не получает веса обученного контроля.
Начальные веса critic и его головы копируются из fresh baseline seed0,
а не из обученного checkpoint. Это исключает изменение critic initializer
из-за другого числа случайных чисел при создании малого actor.
Bias выхода Beta и базовая концентрация10 наследуются от fresh baseline.
Проверяем точное совпадение исходного critic, состояния среды и RNG после
инициализации. Actor имеет2180 параметров с Beta-head вместо54020;
critic53761. Во время исполнения critic не вызывается.

## Постановка без изменений

Полный вертикальный стенд:1кг, две мышцы80Н, независимое series-elastic
состояние сухожилия и пассивная упругость мышцы, transport40мс,
активация15мс/деактивация50мс, physics1мс, control20мс. Утомление выключено.
Возбуждение0…1 удерживается до следующего решения и проходит обычную очередь.
Нет PD, predictor, discriminator или силового обхода мышц.

Все20 native-клипов и physical snapshots переиспользуются без перепаковки:
12 train/4 validation/4 test, hold/smooth_transfer/sine/asymmetric,6с.
Эпизоды2,4с; train-start на прежней20-мс сетке; оценка из0 и2,4с.
Входы actor30/critic31, единицы, нормировка,4 пары80-мс истории excitation,
обратные20-мс скорости, служебное время только critic — без изменений.
На входе нет teacher actions, будущих outcomes, имени или фазы клипа.

Награда, clipping и terminal penalty наследуются буквально:
`c=.5*mean((dl/.005)^2)+.5*mean((dv/.05)^2)`;
`r=1-min(c,25)-25*remaining*physical_failure`.
M — средняя необрезанная c с failure padding по8 validation-случаям.
Выбор best: сначала failures, затем M, равенство оставляет ранний checkpoint.
Успех случая: обе мышцы length RMSE≤2мм и velocity RMSE≤20мм/с, без срыва.
Остановка успеха: два validation8/8 подряд. Gate ниже **не заменяет** эту остановку.

## Оптимизация, остановка, ресурсы

Все значения ML01 v1.1 сохраняются: RMSprop(.99,1e−5),1024/128/10,
gamma.99/lambda.95,clip.2,entropy.001,value.5,grad norm.5,exact KL.03,
нормировка value с первого rollout и advantage, backoff только после
полного отклонения rollout. Стадии: discovery3e−4/k1/32768;
consolidation3e−5/k81/32768; acquisition1.5e−5/k729;
refinement7.5e−6/k729; одна probe8192 при7.5e−6/k81.
Acquisition/refinement/post_probe минимум32768, progress2%,patience4,
контроль8192. Как ML01, motor cap отсутствует; stop success/plateau/numerical.
Resume сохраняет счётчики, веса, RMSprop, V, RNG, очередь и физику.

Один training process, CPU12,nice19,idle I/O,threads1; подготовка/тесты CPU13.
Headless и локально. Полные проверки и smoke выполняются до main;
smoke/audit weights отбрасываются. Источники и протокол входят в strict contract.
Исторический runtime/checkpoints не редактируем. Новые веса/data/графики ignored.

## Заранее заданный переход к опыту частоты

Выбранный по validation best малого actor считаем «не драматично хуже», если:

1. На mean train и validation нет физических срывов.
2. Validation pass≥6/8 и M≤2×M выбранного baseline.
3. Train pass≥15/24 и M≤2×M выбранного baseline.

Baseline — `selected_validation.json` и `selected_train.json` ML01-fresh;
их SHA и точные численные пороги фиксируются в `comparison_gate.json`
до main. Test **не влияет** на gate, выбор checkpoint или остановку.
После gate показываем selected/last train/dev/test и sampled seeds801…816
с фактическим k; один seed не доказывает статистическую эквивалентность.

Gate пройден — выполняем отдельный, заранее записанный протокол частоты
с тем же малым actor, сохраняя физику/transport40мс. До его запуска
фиксируем период, физические горизонты истории/discount/GAE/эпизода/стадий,
семантику временного шума и оценку на сопоставимых reference-кадрах.
Gate не пройден — частоту не запускаем; сначала отчёт об ограничении размера.
Нельзя менять gate после просмотра результатов или выбирать по test.

## План и журнал изменений

| Run | Начало | Назначение |
|---|---|---|
|ML-S0-audit|Fresh seed0|Равенство critic/RNG/среды, strict resume, smoke; веса отбросить|
|ML-S1-small|Fresh seed0|Единственная замена actor4×128→2×32|

Entry point: `scripts/train_vertical_length_size.py`.
Общие фактические срезы с baseline:32768/65536/131072/262144/303104,
если оба запуска дошли; не подставлять best в отсутствующий поздний срез.
Отчёт включает реальные траектории, время, KL rejects/backoffs, stop reason
и расходы обучения отдельно от оценки.

| Версия | Изменение | Основание |
|---|---|---|
|1.0|Новый однофакторный опыт размера, условный следующий опыт частоты|Запрос владельца; остальные условия ML01 сохраняются|
