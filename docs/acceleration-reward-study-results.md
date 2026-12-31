# Итог серии: награда D, критик и переносимость lower

**ACC-REWARD-PLAN-01, 6 декабря2026.**
[План от простого к сложному](acceleration-reward-research-plan.md).
Завершены10 отдельных протоколов: шесть локальных исследований, два полных
PPO runs и две read-only проверки. **Единого устойчивого training protocol
пока нет.** Online D refresh дал длительное эталоноподобное движение из
некоторых состояний, но переносимость и быстрый старт не получены.
Короткая evaluation скрывала часть успеха; общая панель выявила его узость.

## Что проверили по отдельности

| Фактор / протокол | Контроль и вариант | Измеренный эффект | Решение |
|---|---|---|---|
| [DATA-01](acceleration-reward-data-protocol.md) | Finite11 против physically continuous25, один code | На8192 D updates rank35,6%→50,0%; на ранних срезах эффект неоднозначен | Continuous исправляет dataset inconsistency, но не гарантирует лучшего policy signal |
| [FIT-01](acceleration-reward-fit-protocol.md) | Одна D trajectory,128…8192 updates | Поздние D лучше классифицируют, но хуже ранжируют физические улучшения | Выбирать D по dev reward quality; eligible finite128 /continuous512 |
| [REG-01](acceleration-reward-regularization-protocol.md) | Native /input noise /VDB при identical batches, до32768 | Noise512 даёт небольшой dev выигрыш; VDB KL≈0,518 достигнут, ранние простые D лучше | VDB не выбираем автоматически; complexity не заменяет physical validation |
| [UPDATE-01](acceleration-reward-update-protocol.md) | На одинаковых actions меняем только actor reward identity, MC constant | Finite128 даёт лучший macro local update; новый test−3,43% mean /−2,80% sampled | Finite128 —лучший локальный reward candidate |
| [UPDATE-VDB-01](acceleration-reward-vdb-update-protocol.md) | Eligible VDB против выбранного простого D | VDB actor updates ухудшают test в большинстве states; finite128 снова улучшает16/16 | Proxy ranking дополнен настоящей проверкой weights; VDB остаётся невыбранным |
| [VALUE-01](acceleration-reward-value-protocol.md) | Old V /prefit V на отдельных observed returns | Held-out RMSE снижается; calibrated GAE test macro−4,30% /−3,84% | Prefit полезен в среднем, но на last old GAE немного лучше; V всё ещё неточен |
| [PPO-RECIPE-01](acceleration-reward-full-protocol.md) | Полная комбинация локально проверенных компонентов | Plateau116736 commands,2449 PPO updates; best M42,24 /last97,28; coverage0 | Локальный выигрыш не превратился в освоение при frozen reward |
| [ONLINE-01](acceleration-reward-online-protocol.md) | Только расписание D: frozen →малые refresh1:1 | Plateau175104;3930 PPO/D updates; best actual M0,256/C100%,q0 M0,936/C0 | Частичное исполнение есть, общего успеха нет; last хуже |
| [COMPARE-01](acceleration-reward-comparison-protocol.md) | Все weights на общих16 states, native/matched k | Mean M: start95,45;frozen best84,67;online best102,22;coverage0 | Current actual state недостаточно для проверки переносимости |
| [REPLAY-01](acceleration-reward-replay-protocol.md) | Те же policies10с, прежние M/C по блокам | Online best actual проходит все8 blocks; q0 best/last начинают проходить через≈8/4с | Это устойчивый частичный навык со slow startup; восстановление из других states не освоено |

Все ranks —dev и зависимые pairs внутри physical states, не оценка
точности на160 независимых episodes. Test открывался только после выбора;
для последовательных этапов использованы отдельные episodes/seeds.
Один training initialization D не даёт статистической гарантии устойчивости.

У VDB есть измеренный частичный эффект: на общем позднем бюджете32768
fork rank≈50,6% против33,1% native и45,0% instance noise. Он замедляет
позднюю деградацию этого proxy. Однако выбранный по заранее заданному dev
правилу VDB всё равно хуже раннего простого D при реальном actor update.
Поэтому вывод —не выбирать этот VDB в текущий рецепт; это не утверждение,
что information bottleneck никогда не помогает adversarial обучению.

## Лучший рецепт по завершённым локальным проверкам

1. Фиксировать corpus, положительные/отрицательные examples и split до
   изменения optimizer/loss. Проверять, что выбранные окна совместимы
   с требуемым режимом физического исполнения.
2. Учить простой LS/R1 discriminator и оценивать промежуточные weights.
   Не добиваться минимального classification loss любой ценой. Здесь
   ранний finite128 оказался полезнее поздних weights; число128 не является
   универсальной константой и не означает128 updates после каждого rollout.
3. До длинного PPO проверять, улучшает ли reward настоящее обновление actor
   на одинаковых физических данных. Проверять mean и действующий noise,
   несколько actual initial states; D-return не заменяет acceleration M.
4. При новой reward проверять V на наблюдённых продолжениях. Prefit на
   отдельных branches улучшил калибровку и средний GAE update. Это не
   устраняет всю uncertainty return и не доказывает идеального baseline.
5. Проверять длительный recipe отдельно. Frozen APF01 не освоил движение;
   online APF02 с теми же initial weights/physics и малым refresh1:1 дал
   частичное устойчивое исполнение. Это работающий компонент кандидата,
   не универсальный default: на общей панели он хуже frozen best.
6. Оценивать fixed representative states, mean и sampled режимы с учётом
   внешнего k, затем startup и длинный replay. Не менять thresholds после
   результата; дополнительный diagnostic protocol явно отделять от
   исходного training stop/acceptance. По одному current actual state
   нельзя выбирать переносимый motor skill.

Dataset bias finite11 остаётся известным ограничением выбранного локального
winner. Мы не скрываем его и не объявляем finite выборку лучшей вообще:
continuous данные согласованнее, но здесь хуже помогают на части actual
states. Причины, по которым отличный local update может остановиться
позже, проверяет полный run, а не ещё один подбор D по уже открытым test.

## Что получилось в полном обучении

| Run | Physical commands /actor samples | Новые PPO /D minibatches | Stop /время до final replay | Результат |
|---|---|---|---|---|
| Frozen APF01 | 116736 /38912 | 2449 /0 | plateau /627,47с | Own best max M42,24,coverage0; длинный replay skill не показывает |
| Online APF02 | 175104 /58368 | 3930 /3930 | plateau /979,51с | Own best max M0,936,но actual M0,256/C100%; сохраняется10с |

Оба runs —warm start из одного ACC-WIN03 last с тем же prefitted critic,
initial finite128 D и frozen reward encoder; не обучение с нуля и не
полный ASE репертуар. Reward D меняется только во втором. Исторический
ACC-WIN03 не является matched control всей этой комбинации.

Два факта нужно держать вместе. Online best из своего actual snapshot
воспроизводит подходящее по прежним soft M/C движение все10с, а из q0
выходит на критерии лишь к8–9с. Но на общей панели старых состояний его
mean M102,22,coverage0; frozen best84,67 тоже не выполняет эталон.
Последующие updates могут вернуть большие колебания. Картина совместима
с разными feedback режимами, а не с одним переносимым навыком. Полный
анализ их basins и coverage training states ещё не выполнен.

Фактические бюджеты двух full runs различаются, потому что различается
динамика предписанного plateau monitor. Common-state таблица сравнивает
выходы двух протоколов, а не actor weights на одинаковом числе updates.
Изменение только D schedule не даёт оснований приписывать любое различие
одному D minibatch без учёта этого дальнейшего training path.

Удачный learned replay при этом получает от final D существенно меньше
reward, чем native oracle:≈0,015 против≈0,621 в последнем1,2с блоке.
Source classification и внешняя мягкая близость не совпадают даже у
реального устойчивого движения. Это не само по себе вычислительный bug
или доказательство ошибочности D: waveform/frequency не восстановлены
точно, и finite positive corpus остаётся несогласованным со стационарным
потоком. Но минимизировать classification loss вместо проверки поведения
явно недостаточно.

V также не объявлен решённым: например, после одного позднего APF02 update
raw predictions7,7–25,7 при observed targets3,0–9,1. Отрицательная explained
variance на одном шумном MC continuation не доказывает ошибку ожидаемой V
или единственную причину неуспеха. Повторного causal contrast калибровки
V на протяжении всего online training в этой серии не было.

## Выбор протокола и оставшийся вопрос

Лучший **локальный** вариант —ранний простой LS/R1 D и проверка/калибровка
V по observed returns. Для появления устойчивого эталоноподобного поведения
полезнее оказался малый online refresh при frozen reward E. Для переноса
на общую панель победителя нет: все варианты не проходят. Поэтому не
заменяем project default якобы готовым финальным протоколом.

Следующая причинная проверка должна сохранять найденный candidate и менять
один фактор. Наиболее обоснованные отдельные направления: (1) согласованный
continuous positive corpus уже в online PPO, вместо выбора только по local
update; (2) curriculum начальных физических состояний и заранее фиксированная
панель переноса; (3) повторная калибровка V при изменении reward. Они **не
проверены** этой серией как полные recipes и не должны вводиться одновременно.
Долгий startup нужно учитывать отдельно от точности установившегося движения,
а не молча продлевать приёмку и переименовывать plateau в success.

## Сравнение реального изменения actor

Изменение nearest acceleration cost относительно той же policy до update,
минус лучше. Mean/sample —режимы исполнения, не новые training runs.

| Reward, единый MC estimator | Best mean/sample | Last mean/sample |
|---|---:|---:|
| Старый frozen D | −1,24% /−1,25% | −1,59% /−1,41% |
| Finite128 | −2,77% /−2,64% | −3,27% /−3,03% |
| Continuous512 | −0,48% /−0,41% | −3,65% /−3,39% |
| Continuous +noise512 | −0,87% /−0,74% | −3,06% /−2,82% |
| Continuous +VDB32768 | +1,92% /+1,75% | +0,67% /+0,80% |

Отдельный VALUE test (общие observed VF targets в этих arms):

| Advantage /critic | Macro mean | Macro sampled |
|---|---:|---:|
| GAE /old V | −3,12% | −2,91% |
| GAE /prefit V | −4,30% | −3,84% |
| MC constant | −3,37% | −3,16% |

Разница между таблицами не приписывается одному prefit: в VALUE также
зафиксированы общие MC VF targets вместо прежних native GAE targets.
Изолированный prefit contrast —две GAE строки второй таблицы.

## Воспроизводимость / статус

Все исходные ACC-WIN03 source/checkpoint contracts сохранены. Generated
corpus/weights/rollouts игнорируются git. Каждый run содержит pre-run
protocol/source snapshots, resolved config, parent/data hashes, optimizer
и RNG. Ресурсы: один CPU12/nice19/idle I/O, threads1. Полные команды и
проверки —[validation](validation.md).

[Графики D и локального PPO](../runs/acceleration_reward_studies/analysis/protocol_comparison.png)
и SVG/plot helper находятся в ignored локальном `runs/acceleration_reward_studies/analysis`.
[Независимые local tests](../runs/acceleration_reward_studies/analysis/local_test_comparison.png),
[полные runs](../runs/acceleration_reward_studies/analysis/full_ppo_comparison.png),
[длинные replays и общая панель](../runs/acceleration_reward_studies/analysis/long_replay_comparison.png).
Результаты best/last обоих runs добавлены после protocol stop. Current
state test и common-state panel сообщены раздельно. Длительные replays
выявили частичный навык, но не закрывают generalization criterion.
