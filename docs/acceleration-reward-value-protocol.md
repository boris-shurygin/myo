# VALUE-01: калибровка V при выбранной неподвижной награде

**ACC-REWARD-VALUE-01 v1.0, 6 декабря2026.** База PPO-MUSCLE-1.0;
parents UPDATE-01/UPDATE-VDB-01. Протокол до ARV01; основной actor/D
во время critic fitting frozen. Исходные counters/weights ACC-WIN03 сохраняем.

## Вопрос и фактор

Позволяет ли обучение V на реально наблюдённых возвратах улучшить native
GAE policy update относительно прежнего V, когда функция reward неподвижна?
Награда —выбранный на dev победитель UPDATE-VDB-01, строго с сохранённым
identity. Его выбор не меняем по VALUE test. D/encoder не обучаем.

## Critic-only данные и fitting

Для каждого frozen parent best/last:4 независимых sampled continuations
из одного сохранённого actual physical state с seeds10001…10004. Каждая
3072 commands: первые1024 состояния/labels для V, следующие2048 только
для discounted future. Это4 noise branches, не4 независимых initial poses.
Сохраняются q/v/fibers/activation/FIFO; нет административных resets.
На physical failure использовать настоящий terminal и начать следующий
continuation, не подменять его успешным результатом.

MC labels gamma=.99, без собственного bootstrap критика, missing positive
tail≤100×gamma^2048. Все future outcomes —только labels. Получаем4096
training observations и MC returns на parent. Они не совпадают с actor
rollout AWA01/ARU01; actor advantages не строятся из V, выученного на тех
же уникальных действиях. Исходный actor/encoder/body predictor неизменны.

Critic fitting8192 minibatches128, optimizer —тот же policy RMSprop и LR
parent, grad clip.5; actor params не получают gradients. ValueHead
output-preserving normalization обновляется один раз train targets;
RMSprop moments пересчитываются штатным методом. VF loss=.5*MSE/scale².
RNG train sampling18000; срезы0/512/2048/8192. Это fixed-budget diagnostic,
не утверждение о плато. Final8192 выбирается заранее, не по actor MC/test.
Actor hash проверяется после fitting, D weights не меняются.

Показываем train RMSE, RMSE на отдельном old actor rollout и распределение
ошибок V/MC. Последняя панель служит диагностикой, не выбором checkpoint.
Четырёх branches недостаточно для точного доказательства V=E[return|s].

## Настоящий PPO update: три matched arms

| Arm | Actor advantage | Исходный critic |
|---|---|---|
| old_gae | GAE(.99,.95) новой reward | Старый |
| calibrated_gae | Та же GAE | После указанного независимого fitting |
| mc_constant | Observed MC minus constant | Старый |

Во всех PPO arms critic targets —одинаковые observed MC labels actor
rollout, а не прежние native targets. Это отдельная постановка VALUE-01;
поэтому MC control честно пересчитывается, а не берётся напрямую из ARU01.
Only old_gae→calibrated_gae isolates prefit V; old_gae→mc_constant меняет
estimator/baseline как diagnostic reference. Другие settings: parent
LR/k/batch/80 updates/KL guard, shuffle16000. Один round на arm/parent,
≤480 accepted updates суммарно. Global gradient clip может связать critic
и actor norms; это часть измеряемого практического эффекта prefit, не
доказательство влияния исключительно знаков GAE.

Данные actor —прежние1024 on-policy actions и3072 physical histories
ARU01 с выбранной reward. Не добавляем sensations/phase/teacher commands.
Перед actor update считаем GAE из raw V на observations/next observations,
настоящие terminal flags; не дифференцируем physical simulation.

## Test и допуск следующей стадии

Новая test episode seed9801 из equilibrium для каждого **исходного**
parent,1024 commands, snapshots до indices64/192/320/448/576/704/832/960.
Test mean+sampled seeds9901…9904. Все3 arms проверяются на тех же states;
не выбираем arm по этой test панели: основной treatment calibrated_gae.
Показатели —прежние acceleration M/coverage/cost и failures, без q/v goals.

Основание полного PPO с prefit: independent V RMSE ниже старого, а
calibrated_gae улучшает mean/sample macro cost≥2%,≥8/16 states,failures0.
Если нет, не переносим prefit в полный протокол автоматически. Разделяем
«V точнее» и «actor update полезнее». M/coverage успешного lower не меняем.
Новый источник данных/дополнительные counts явно относятся к этому study.

## Ресурсы, запуск и журнал

0 D updates,≤16384 critic-only updates и≤480 native PPO updates на копиях.
Один CPU12/nice19/idle I/O/threads1. Generated trajectories/weights ignored,
strict parent/source/data hashes сохраняем. Entry point:
`scripts.study_acceleration_reward_value`, artifacts
`runs/acceleration_reward_studies/ARV01`.

| Run | Critic-only /PPO /D | Статус |
|---|---|---|
| ARV01 | 16384 /424 /0 | Exit0 за356,39с; frozen actor при V-fit подтверждён, calibrated GAE gate пройден |

## Изменения

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Отдельный prefit V контроль | Не смешивать качество reward с ошибкой bootstrap/baseline |

## Качество V

Reward —finite128, policy при сборе/fitting неизменна. На parent по4096
training states,12 288 commands для labels и8192 critic minibatches.
Actor/D hashes не менялись. Held-out —не использованный для fitting
actor rollout; это наблюдённый возврат, не точное E[return|s].

| Parent | Train RMSE до→после | Held-out actor RMSE до→после | Mean held-out V после /observed target |
|---|---:|---:|---:|
| Best | 5,955→2,602 | 3,443→2,846 | 5,370 /3,175 |
| Last | 10,352→4,446 | 17,260→9,960 | 9,009 /15,830 |

Калибровка улучшилась, но остаётся далеко не идеальной. Разные noise
branches дают разные наблюдённые returns; четыре branches не позволяют
объявить conditional expected V точно известной. В частности, лучшее
приближение среднего train return не гарантирует идеального held-out V.

## Реальные policy updates / новый test

В этих arms общие VF targets MC, поэтому значения нельзя приписывать
только смене actor advantage относительно ARU01 (там VF targets native).

| Arm | Best mean /sampled | Last mean /sampled | Macro mean /sampled |
|---|---:|---:|---:|
| Old GAE | −1,82% /−1,79% | −4,43% /−4,04% | −3,12% /−2,91% |
| Calibrated GAE | −4,50% /−4,11% | −4,11% /−3,56% | −4,30% /−3,84% |
| MC constant | −3,07% /−3,09% | −3,67% /−3,23% | −3,37% /−3,16% |

Все calibrated states улучшились16/16, failures0; gate пройден.
Польза prefit не универсальна: на last old GAE немного лучше. По двум
parents в среднем prefit полезен и выбран для проверки совместного
рецепта; он не объявляется единственной причиной улучшения всей серии.
424 из≤480 updates приняты native guard; ограничения/rollbacks сохранены.
По arms: best old/calibrated/MC —80/24/80; last —80/80/80. У best prefit
дал более сильный полезный update даже при более ранней KL остановке.
Статический learned reward +observed VF supervision теперь проверяются
длительным PPO, не только одним round.
