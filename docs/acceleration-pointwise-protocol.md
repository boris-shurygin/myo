# Пошаговый масштаб ускорения в награде и приёмке

**ACC-POINTWISE-03 v1.0, 8 декабря 2026. Статус: завершён по motor_plateau.**
База: [PPO-MUSCLE-1.0](training-protocol.md); parent постановки:
[ADS01 v1.0](direct-acceleration-style-protocol.md).
Журнал: [отдельный отчёт](acceleration-pointwise-results.md).

## Вопрос и единственный исследуемый пакет изменений

Поможет ли согласованная пошаговая нормировка ошибки ускорения вместо
постоянного масштаба reward и отдельной нормировки приёмки по RMS профиля?
По решению владельца одновременно меняются reward, M, best и gate — это
один согласованный вариант objective/оценки, **не изолированный эффект
одной только награды**. Физика, данные, входы, сети и PPO прежние.

Для каждого оцениваемого20-мс интервала:

`s_k = max(abs(a_reference_k), 0.03 м/с²)`

`z_k = (a_actual_k - a_reference_k) / s_k`

`r_k = -z_k²`, при физическом срыве дополнительно−10.

Reference и actual — средние ускорения одного и того же интервала, не
мгновенный qacc.100мс preparation остаются unscored. Никаких q/v tracking,
усилий, D, supervision возбуждений или backprop через физику нет.

Floor0,03 выбран **до запуска** как масштаб RMS слабых эталонов ADS01,
чтобы близость reference к нулю не приводила к неограниченному весу, а
слабые задания не исчезли из цели. Входные a-previews по-прежнему /0,1:
масштабирование входов не является исследуемым фактором.

Case M=`mean(z_k²)`; case NRMSE=`sqrt(M)`. Gate: NRMSE≤0,3 и нет physical
failures. Вблизи нуля это абсолютный RMSE≤0,009м/с²; прежний zero gate
был0,03. Gain и active error остаются диагностикой, **не дополнительными
gate**. Нулевое исполнение слабых ненулевых профилей отдельно сравниваем
с результатом, чтобы облегчение части допусков не выдать за обучение.

Aggregate M — равное среднее case M по27dev случаям. Best: сначала меньше
physical failures, затем M, ранний при равенстве. Success: все27dev случаев
на двух регулярных проверках. Награда и case M используют одну функцию z;
macro веса случаев при оценке и разная длина train episodes остаются
унаследованными особенностями, это не обещание равенства PPO return и M.

## Стенд, данные, сети и старт

Без изменений относительно ADS01-L1: vertical variant4, масса1кг,F0=80Н,
physics1мс/control20мс, transport40мс, activation15/50мс, independent series
tendon state, fatigue off, workspace±0,28м. Тот же банк9 ShortSkill,
5train/3dev/3test контекста q/v/tempo и равномерная перестановка45 задач.
Генераторы и physics hashes записываются в checkpoint contract.

Actor/critic: state12+a0/40/80,15 inputs; private2×128SiLU и frozen
physical4×128SiLU, concat→2×128SiLU→Beta/V. Нет E, latent code или фазы.
Prediction head не используется. Future outcomes в inputs не поступают.

Старт — **тот же ADS01-L0 best**, что использовался в ADS01-L1:
`runs/direct_acceleration_style/ADS01-L0-run1/best.zip`.
Native parent проверяется прежним gate: новая метрика не меняет исторический
результат. Weight step614400, consumed ledger622592, optimizer/value/RNG
сохраняются. Это новая ветка, не resume завершённого ADS01-L1. Смена данных
и reset physical episode/FIFO совпадают с прежним L0→L1 launcher.

## PPO, плато и бюджет

Наследуем RMSprop0,99/1e−5, rollout1024/batch128/epochs10, gamma0,99,
GAE lambda0,95, clip0,2, entropy0,001, value0,5, grad norm0,5, value/advantage
normalization и precise float64 likelihood. Exact KL guard0,03 и backoff
только после полностью отклонённого rollout остаются прежними.

Плановые L1 caps: discovery LR3e−5/k81→consolidation1,5e−5/k729→
acquisition1,5e−5/k729→refinement7,5e−6/k729→одна probe7,5e−6/k81.
Фактический LR=`min(inherited LR,cap)`: parent уже7,5e−6, повышения нет.
Eval8192, минимумы стадий32768, probe8192, patience4, cumulative progress2%,
success2. Подробные правила — pinned PPO-MUSCLE-1.0; probe проверяет прогресс
от её общего anchor, не только последнюю точку. Общий motor cap1048576
включает parent622592: максимум425984 новых перехода. Stop отдельно
success/motor_plateau/motor_budget/numerical_failure/interrupted.

Один тяжёлый процесс CPU12/nice19/idle I/O, Torch/BLAS threads1. Краткие
проверки CPU13; полный pytest выполняется до большого обучения.

## Сравнение и воспроизводимость

ADS03-L1: новый пошаговый objective из прежнего L0 parent. Исторический
ADS01-L1 сохраняется целиком; его initial/evaluation/best/last traces
пересчитываем по новой метрике без обучения. Общие бюджетные срезы и
сохранённые best/last показываем вместе с абсолютным RMSE, старым profile
NRMSE, gain и noisy seeds801…816. Исторический best выбран другой метрикой,
поэтому не называем сравнение его best чистым A/B одной награды.

Один seed, фиксированный floor; floor sweep, новый curriculum, critic prefit,
новые эталоны, D/upper и смена architecture в этот опыт не входят.
Новый opt-in runtime/runner/schema, старые source-pinned файлы не меняем.
Snapshot протокола, transitive sources/package versions, predictor identity,
observation order/scales, parent SHA и counters фиксируются до PPO.
Проверяем reward↔метрику, нули/смену знака и strict следующий PPO update
после reload. Best/last повторно загружаются и исполняются; test открывается
после выбора best. Generated checkpoints/traces остаются ignored.

## План и журнал изменений

| Run | Старт | Вариант | Статус |
|---|---|---|---|
| ADS03-L1 | ADS01-L0 best, consumed622592 | Pointwise floor0,03; единая reward/M/gate | Завершён909312 total; dev2/27,test1/27 |
| ADS01-L1-rescore | Сохранённые traces | Новая метрика,0 PPO updates | Завершён |

Команда: `python3 -m scripts.train_acceleration_pointwise --parent runs/direct_acceleration_style/ADS01-L0-run1/best.zip --output runs/acceleration_pointwise/ADS03-L1`.

| Дата/версия | Изменение | Основание |
|---|---|---|
| 2026-12-08 /1.0 | Новый согласованный objective/оценка; floor0,03; gain только diagnostic | Прямой запрос владельца; сохранить остальные условия ADS01-L1 |
