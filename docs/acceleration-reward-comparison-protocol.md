# COMPARE-01: общие состояния и одинаковый внешний масштаб исследования

**ACC-REWARD-COMPARE-01 v1.0, 6 декабря2026.** Read-only завершение
[серии](acceleration-reward-research-plan.md), run APC01. Записан до оценки
APC01; APF02 ещё выполняется. Training protocols APF01/APF02 v1.0 и их
stop/best/acceptance rules не меняются.

## Вопрос

Primary M каждого training run содержит текущий actual state, который
меняется вместе с policy. Best из двух runs могут также иметь разный
внешний масштаб исследования k. Для сравнения весов нужны общие стартовые
состояния и mean execution; для сравнения стохастического поведения —ещё
и общий внешний масштаб. Это диагностика, не новый способ выбрать best.

## Зафиксированная панель

- Сохранённые16 physical snapshots ARU02:8 из best-parent и8 из last-parent,
  `ARU02/{best,last}_test_snapshots.pt`. Это ранее просмотренные данные,
  не новый blind test. Разделяем их provenance от fresh test локальных опытов.
- Policies: общий start (проверить идентичность всех networks APF01/APF02),
  затем **заранее выбранные training best иlast** APF01/APF02. Не искать
  лучший checkpoint на этой панели и не переобучать.
- Каждому state60 commands по20мс, прежние M/coverage/nearest cost и
  physical failure. Mean плюс sampled seeds9701…9704. Reward evaluator
  выключен: только read-only физические метрики, никакого reward update.
- Сначала native saved k каждого checkpoint. Дополнительно общий k729;
  если он уже равен saved k, переиспользовать тот же результат. Сети и
  optimizer не меняются. Mean обязан совпасть при смене k с точностью
  численного вычисления (rtol/atol1e−6 для M/cost); sampled сравнение
  сообщить отдельно.

`k` в коде —**множитель** параметров Beta, а не стандартное отклонение и
не полная concentration: α=k(softplus(rawα)+0,05),β аналогично. Сеть может
учить и среднее, и базовую concentration. Общий k устраняет разницу именно
внешней schedule; не делает variance разных policies принудительно равной.

## Метрики и вывод

Сообщить mean/max M, mean nearest cost, coverage, failures, RMS acceleration,
saved k, matched k и сохранённые q/v/time training snapshots. Последние
не доказывают распределение всех состояний training: полный q trace
не записывался. Не объявлять различие training-state snapshots доказательством
единственной причины неуспеха.

Все snapshots/ZIP/sidecars/source hashes фиксируются до оценки. После неё
проверить неизменность weights и inputs. Один CPU12/nice19/idle I/O/threads1;
0 PPO/D/critic updates. Если найдено только успокоение, а не характерное
движение, это явно отделить от освоения эталона и от локальных выигрышей.

## Журнал

| Run | Статус | Изменение |
|---|---|---|
| APC01 | Завершён exit0;123,43с | 0 updates; networks/inputs неизменны, оба starts совпадают |

## Результат

Mean M усредняется по16 состояниям; sampled —по64 cases. Это уже
просмотренная общая панель, не новый blind test. Все failures0,coverage0.

| Policy | Mean M | Sampled M, saved k | Sampled M, общий k729 | Saved k |
|---|---:|---:|---:|---:|
| Общий start | 95,45 | 95,95 | 95,95 | 729 |
| Frozen best | 84,67 | 83,84 | 84,72 | 81 |
| Frozen last | 118,92 | 117,81 | 119,47 | 81 |
| Online best | 102,22 | 102,64 | 102,64 | 729 |
| Online last | 133,69 | 136,02 | 134,69 | 81 |

На общей панели frozen best снижает mean M примерно11,3% относительно
start, но эталон не выполняет; last хуже start. Online best проходит
actual случай своего training snapshot, но не эту панель. Смена внешнего
k вывода не меняет; mean при matched k совпал в tolerance1e−6.
Следовательно, primary M(q0,current actual) недостаточна для выбора
переносимого checkpoint. Это ограничение текущей проверки, не доказательство
невозможности generalization и не причина задним числом менять best.
