# Программа выбора протокола ускорительного lower

**ACC-REWARD-PLAN-01 v1.3, 6 декабря2026.** База:
[PPO-MUSCLE-1.0](training-protocol.md). Исходная диагностика:
[AWR01–03](acceleration-discriminator-geometry-audit.md).
Цель — выбрать проверенную схему формирования награды и её использования
в PPO, пригодную для следующих стендов, а не только уменьшить D loss.

## От простого к сложному

| Этап | Отдельный протокол / фактор | Что остаётся фиксированным | Решение после результата |
|---|---|---|---|
| 1 | [DATA-01](acceleration-reward-data-protocol.md): конечный clip против непрерывного физического исполнения | LS/R1/AMP, fake batches, сети, optimizer и число D updates | Выбрать согласованную positive выборку; не увеличивать число кодов |
| 2 | FIT-01: насколько долго обучать D на неподвижных данных | Те же веса/данные/обновления этапа1; анализ заранее сохранённых срезов | Выбрать минимально достаточную длительность по dev reward quality, не по минимальному train loss |
| 3 | REG-01: native / instance noise / VDB | Выбранные positive данные, одинаковые fake batches и shared initialization | Оценить пользу сглаживания; для VDB проверить достижение information constraint |
| 4 | UPDATE-01: влияние выбранной reward на настоящий actor update | Frozen policies, фактические одни и те же transitions, MC estimator и постоянный baseline | Проверить изменение физического исполнения, а не только ранги D |
| 5, условно | VALUE-01: калибровка критика | Выбранный D, frozen actor | Нужен, если D-MC полезен, а native GAE не даёт сходного направления |
| 6, условно | PPO-01: целый кандидат протокола | Физика, actor inputs/architecture, default LR/noise stages | До успеха/плато/бюджета по заранее зафиксированному протоколу |
| 7, условно | [ONLINE-01](acceleration-reward-online-protocol.md): малый D refresh после PPO против frozen D | Те же initial weights/physics/data/encoder/loss и весь PPO-01 | Только после остановки APF01 без успеха; проверить адаптацию reward к текущему actor |
| 8 | [COMPARE-01](acceleration-reward-comparison-protocol.md): общая read-only панель и matched k729 | Заранее выбранные start/best/last,0 updates | Отделить weights от изменения actual state и внешнего масштаба исследования |
| 9 | [REPLAY-01](acceleration-reward-replay-protocol.md):10с вместо единственного1,2с probe | Уже сохранённые policies,0 updates, прежние M/C по блокам | Разделить startup delay, transient и устойчивое частичное исполнение |

Для каждого следующего этапа создаём отдельный protocol **до** запуска,
записываем фактор, контроль, конфигурацию, бюджет и stop rule. Эти строки
не заменяют протокол незапущенного опыта. Изменения в нескольких предыдущих
этапах можно собрать в финальный рецепт, но его полный прогон обозначается
проверкой комбинации, а не one-factor сравнением с историей.

## Общие ограничения серии

- Variant4: масса1кг, control20мс, transport40мс, activation15/50мс,
  physics1мс, independent series elasticity. Original runtime/runner/weights
  сохраняем, новые опыты opt-in. Один reference/code; phase и q/v targets
  не возвращаем. Предиктор/actor/critic не меняем на D-only этапах.
- Данные/бюджеты/приёмку не перестраиваем после просмотра результатов без
  новой версии. Старые failed ветви сохраняем. Generated данные ignored.
- Ранги физических forks — диагностика пригодности, не training labels D.
  80 пар внутри8 states зависимы; несколько seeds/новые initial states
  называем проверкой устойчивости, а не увеличением числа независимых пар.
- Старыми AWA01 physical forks пользуемся как **dev**, они уже просмотрены.
  Test episodes создаём/открываем только после выбора D candidate;
  не меняем выбор после просмотра test без новой версии исследования.
- На ноутбуке один тяжёлый процесс, CPU12/nice19/idle I/O, threads1.
  Продолжительный PPO запускаем только после полезного physical signal;
  дешёвый local update не объявляем успешным lower.

## Сравнение и итог

Для каждого фактора: таблица fixed common-budget срезов, физические ранги,
reward contrast/zero fraction, real/fake loss, время/updates и ограничения.
Для actor updates — одни и те же состояния до/после, mean+sampled,
ошибка ускорений/coverage и failures. Выбор кандидата делаем по dev;
финально обязательно сообщаем и best, и last, причину остановки и
насколько далеко проверен протокол: D-only /local PPO /полный PPO.

Итоговый «наилучший» означает лучший **среди фактически проверенных**
вариантов. Не объявляем общий оптимум или гарантированную переносимость
на тело. Если полный run не обоснован/неуспешен, фиксируем лучшую частичную
схему и конкретное оставшееся препятствие.

## Изменения программы

| Версия | Изменение | Основание |
|---|---|---|
| 1.0 | DATA→FIT→REG→UPDATE→VALUE→полный PPO | Отделить качество learned reward от её использования PPO |
| 1.1 | Добавлен условный ONLINE-01; до его запуска | Локальные updates полезны, но в APF01 reward растёт без воспроизведения эталона; отделить статический D от обновляемого малыми раундами |
| 1.2 | Отдельный COMPARE-01, до оценки APC01 | Одинаковые states и внешний k для сравнения weights; training rules APF01/APF02 не меняются |
| 1.3 | Отдельный REPLAY-01, до APR01 | Best online actual проходит короткие criteria, q0 нет; проверить startup/transient без нового обучения |

## Журнал серии

| Этап / study | Статус | Эффект / выбранный вариант |
|---|---|---|
| [DATA-01](acceleration-reward-data-protocol.md) | Завершён | Continuous исправляет sampling bias; эффект rank зависит от длительности fit |
| [FIT-01](acceleration-reward-fit-protocol.md) | Завершён | Eligible finite128 /continuous512 лучше поздних weights на dev |
| [REG-01](acceleration-reward-regularization-protocol.md) | Завершён | Instance noise512 немного лучше native512; active VDB32768 не обгоняет ранние простые модели |
| [UPDATE-01](acceleration-reward-update-protocol.md) | Завершён | Finite128 выигрывает локально и проходит новый test |
| [UPDATE-VDB-01](acceleration-reward-vdb-update-protocol.md) | Завершён | Active VDB ухудшает реальные updates; finite128 подтверждён ещё на новом test |
| [VALUE-01](acceleration-reward-value-protocol.md) | Завершён | Независимый V-fit улучшает RMSE; calibrated GAE macro−4,30% /−3,84%, без универсального выигрыша на каждом parent |
| [PPO-RECIPE-01](acceleration-reward-full-protocol.md) | Завершён | Plateau116736; best M42,24/last97,28; coverage0; локальный выигрыш не стал успешным полным run |
| [ONLINE-01](acceleration-reward-online-protocol.md) | Завершён | Plateau175104;3930 PPO/D updates; частичное исполнение actual, startup/generalization не решены |
| [COMPARE-01](acceleration-reward-comparison-protocol.md) | Завершён | Общая панель16 states плохая у всех; best online M102,22 против84,67 frozen; matched noise вывода не меняет |
| [REPLAY-01](acceleration-reward-replay-protocol.md) | Завершён | Online устойчиво проходит прежние criteria из своих states; из q0 нужен startup4–9с; на других states большие колебания |
