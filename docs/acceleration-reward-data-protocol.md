# DATA-01: положительные окна конечного и непрерывного движения

**ACC-REWARD-DATA-01 v1.0, 6 декабря2026.** База PPO-MUSCLE-1.0;
parent ACC-WINDOW-03 v1.0; [план серии](acceleration-reward-research-plan.md).
Статус: ARD01 завершён; протокол зафиксирован до запуска.

## Вопрос и единственный фактор

Поможет ли positive data, согласованная с непрерывной физикой, улучшить
физическую reward quality? Контроль `finite`: прежние11 окон из25 reference
accelerations. Вариант `continuous`: окна физически повторяемого того же
native command waveform, включая границы циклов. Количество навыков1,
никаких дополнительных labels физической ошибки в D loss.

## Данные и конфигурация

Continuous corpus: variant4 из equilibrium q/v0, начальные мышцы/FIFO
не меняем;5 preroll commands, затем50 повторов25 suffix commands native
witness. Reset между циклами запрещён. Positive training windows —все25
окон последнего цикла, включая14 предыдущих ускорений. Это25 наблюдений
одного навыка, не25 отдельных кодов. Обе выборки `/ACC_SCALE=.1`.
Источник физики/все commands и corpus hashes сохраняем.

Actor/critic/body predictor не обучаем. Reference encoder frozen из
ACC-WIN03 last; один и тот же code для всех samples обеих arms. Прежняя
reference101 остаётся условием D-only сравнения; данные не попадают в
входы actor как будущие simulated outcomes. Корпус должен быть причинным
и реализованным физически; не склеиваем состояния после reset.

Fake distribution: last replay8192, episode sampler как parent, плюс
equilibrium1/8; одинаковые fake batches обеих arms. Инициализация общего
D seed17001, real draw RNG18001 (uniform quantiles→index), fake RNG19001
отдельно, чтобы разный размер positive corpus не менял negatives.

Сеть unchanged WindowDiscriminator: code8→128→32; [history15,code32]→128→128→1,
SiLU hidden, linear score. Loss `.5*(mean(Dreal−1)^2+mean(Dfake+1)^2)`
`+5*mean(||grad_h Dreal||²)+.01*||w_last||²`.
Adam3e−4,batch128 real+128 fake,grad clip5,AMP reward
`max(0,1−.25*(D−1)^2)`. R1 по real, никакой input noise/VDB.

## Бюджет, оценка и ограничения

По8192 D updates,0 PPO. Срезы128/512/1024/2048/4096/8192 заранее заданы.
Это bounded D-only causal comparison, не обучение lower до плато и не
замена default motor budget. Last обоих arms —основной common-budget
срез; все ранние срезы остаются для отдельного исследования FIT-01.

Dev: обе прежние AWA01 panels best/last, actual forks8×5×40; gain controls.
Основная диагностика —macro доля правильных физических предпочтений
forks по двум parents; дополнительно gain ranking/real-equilibrium contrast,
reward standard deviation/zero fraction и shape distribution. Политики и
критик неподвижны. Сравнение по старой acceleration metric показываем для
непрерывности с историей; отдельно nearest cost к своему positive corpus.
Новый reference corpus не используем, чтобы скрыто облегчить старую M.

Ранее просмотренные окна не называем test. Для данного D-only опыта
test не открываем; после выбора будущего candidate потребуются новые
physical episodes. Не выбираем D по train classification loss.
Числа рангов не доказывают сходимость PPO. Если эффект неоднозначный,
continuous остаётся согласованной базой для следующих isolated controls,
но не объявляется улучшением обучения.

## Наследование и отличия

Физика20/40мс, inputs/сети/LS/R1/AMP inherited ACC-WIN03. Default motor
training/LR/noise/plateau не запускаются; actor updates0. D-only cap8192
на arm, фиксированные срезы вместо readiness/plateau —явный override для
диагностики фактора positive data. No resume; counter каждой arm с0.
Один CPU12/nice19/idle I/O, threads1, local headless.

## Запуск и воспроизводимость

Entry point готовится отдельно: `scripts.study_acceleration_reward_data`.
До запуска сохраняются resolved protocol, source/parent/data hashes,
версии Python/Torch/NumPy, RNG и все срезы D+optimizer. Runtime источники
parent не правим. `runs/acceleration_reward_studies/ARD01` ignored.

## Журнал

| Дата / run | Версия | PPO /D | Статус / stop |
|---|---|---|---|
| 2026-12-06 / ARD01 | 1.0 | 0 /16384 | Exit0 за113,76с; fixed_budget, по8192 на arm, одинаковые fake batches |

## Изменения протокола

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Новый отдельный опыт positive data | Только finite→continuous при matched остальных факторах |

## Результаты

Continuous positive mean a≈0 вместо−0,06473м/с²; физика и1 code сохранены.
Общий initialization hash и полные hashes negative batches совпали.
Macro fork ranks: обе прежние panels best/last,160 зависимых пар суммарно;
это не160 независимых episodes. Оценка по старому finite target:

| D updates | Finite | Continuous | Continuous по своему corpus |
|---|---:|---:|---:|
| 128 | 65,63% | 66,88% | 66,25% |
| 512 | 64,06% | 61,25% | 61,88% |
| 1024 | 48,75% | 56,25% | 55,63% |
| 2048 | 50,00% | 48,13% | 47,50% |
| 4096 | 54,38% | 50,63% | 50,00% |
| 8192 | 35,63% | 50,00% | 50,63% |

На final common budget continuous лучше, но эффект не монотонен и на512
обратный. Поэтому нельзя утверждать, что одной коррекцией corpus решена
проблема reward. Сильный общий эффект —physical rank падает по мере
дальнейшего fitting. Ранний continuous128 не проходит прежний QA margin:
0,01118<0,02. Мы его не объявляем ready и не ослабляем gate.
Длительность fitting и regularization исследуются отдельно.

Artifacts: `runs/acceleration_reward_studies/ARD01`, оба корпуса/физическое
исполнение,12 D+optimizer snapshots, полные curves/inputs/source hashes.
Actor/critic/checkpoints original не обновлялись. Следующий анализ FIT-01
не является новым моторным обучением.
