# REPLAY-01: движение или короткий переходный процесс

**ACC-REWARD-REPLAY-01 v1.0, 6 декабря2026.** Read-only run APR01,
создан после остановки APF02 и до длинного replay. Training и приёмку
APF01/APF02 не меняем; новый PPO не запускаем.

## Основание / гипотеза

В лучшем APF02 на132096 commands внешняя max M0,936 определяется q0.
Однако отдельно actual snapshot даёт M0,25598,coverage100% и RMS a0,192м/с²
на60 deterministic commands. D reward при этом≈0,0040. Нельзя называть
этот случай просто покоем; нельзя также утверждать, что навык устойчив,
пока не исключён затухающий переход из сохранённого состояния.

## Зафиксированная проверка

- Без обучения: APF01 best, APF02 best иlast; каждый из equilibrium и
  собственного saved actual snapshot. Mean commands,500 шагов по20мс=10с.
  Initial state сохраняется внутри каждого replay; сброса посередине нет.
- Прежняя acceleration M/coverage на каждом отдельном последовательном
  блоке60 команд (1,2с). Первые60 APF02 best обязаны воспроизвести его
  final mean panel с численной точностью1e−6; затем смотрим сохранение
  результата на последующих блоках. Это диагностический горизонт,
  не новое требование для best/stop уже завершённых runs.
- Контроль из equilibrium: реальные commands исходного native witness,
  первые5 pre-roll commands, затем repeat25 commands исходного движения;
  тот же10с, та же физика, evaluation reward D от APF02 best. Никаких
  instant force/velocity reset или изменения нагрузки. Это oracle
  физической выполнимости, не learned policy и не train data.
- Записать q/v/a, excitation, style reward и physical failure; M/coverage,
  RMS a и среднюю reward по блокам. Отдельно учесть warmup14 в q0 reward.
  No position/velocity target вводится: q/v —диагностика, не приёмка.
- Проверить hashes networks/inputs до/после; source/config snapshots.
  Один CPU12/nice19/idle I/O/threads1, после завершения APC01;0 updates.

## Интерпретация

Если metric проходит только первый блок и затем исчезает, это локальное
сходство перехода, не устойчиво воспроизводимый навык. Если проходит из
actual, но не q0, это частичное state-dependent исполнение. Если сохраняется
физически хорошее движение при малой D reward, mismatch между внешней
soft metric и adversarial source classification остаётся существенным.
Один replay не оценивает всё пространство initial states; для него APC01.

## Журнал

| Run | Статус | Результат |
|---|---|---|
| APR01 | Завершён exit0;13,96с | 3 policies×2 states и native oracle,10с;0 updates; inputs/networks unchanged |

## Результат

Каждый столбец —отдельный последовательный1,2с блок, прежние M/C criteria.
Все replays прошли10с без physical failure. Первые60 команд APF02 точно
повторили final mean panel в tolerance1e−6.

| Replay | M0–1,2с | M3,6–4,8с | M8,4–9,6с | Coverage в последнем блоке |
|---|---:|---:|---:|---:|
| Frozen best /q0 | 0,9568 | 0,9991 | 0,9999 | 0 |
| Frozen best /actual | 42,2435 | 67,3938 | 65,6227 | 0 |
| Online best /q0 | 0,9361 | 0,7747 | 0,3548 | 100% |
| Online best /actual | 0,2560 | 0,3196 | 0,3196 | 100% |
| Online last /q0 | 0,9158 | 0,2578 | 0,2693 | 100% |
| Online last /actual | 26,5632 | 75,5868 | 95,5228 | 0 |
| Native oracle /q0 | 0,2099 | 0,2337 | 0,2309 | 100% |

Online best actual проходит все8 blocks, то есть это не только первый
затухающий переход. Из q0 best начинает проходить в блоке8,4–9,6с;
last —уже3,6–4,8с. Есть существенная **задержка старта**, не транспортный
delay40мс. Это свойство learned feedback. Приёмка1,2с скрывала этот
частичный успех. Но одинаковый code не обеспечивает восстановление
из всех состояний: общая панель APC01 плохая, last actual развивается
в большие колебания. Картина совместима с разными режимами feedback
в зависимости от состояния; строгий анализ attractor basins не проводился.

Трассы q/v/a сохранены. На последних5с best actual RMS a≈0,153м/с²,
dominant FFT bin≈3,4Гц против RMS≈0,236/4,0Гц oracle; это диагностическая
оценка, не требование совпадения частоты или новое условие приёмки.
Mean D reward последнего блока≈0,0152 против oracle≈0,6206: внешняя
мягкая M/C и source classification оценивают разные свойства. Нельзя
из низкой D reward заключать, что learned движение отсутствует, или
из M/C утверждать точное восстановление waveform.
