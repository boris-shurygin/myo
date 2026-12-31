# Почему continuous lower не осваивает движение

**ACC-WIN02-DEBUG-01 v1.0, 5 декабря2026.** База PPO-MUSCLE-1.0;
parent [ACC-WINDOW-02 v1.0](acceleration-window-continuous-protocol.md).
Обучение остановлено владельцем, причина `interrupted`, не motor_plateau.
Сохранённый parent:45056 motor/133888 D updates, best40960.
Новых motor/D training updates этим исследованием не запускаем.

## Вопросы и план до запуска

1. На frozen best/last собрать1024 причинных continuing перехода с прежним
   шумом. Проверить SB3 GAE независимой float64 recurrence и отсутствие
   timeout-добавок. Разделить GAE на вклад настоящей вариации награды и
   отклонений V от стационарного масштаба mean(reward)/(1−γ).
2. Продолжить frozen policy ещё512 команд. Для первых1024 состояний
   вычислить observed discounted returns без learned bootstrap.
   Длина будущего для них513…1536 шагов; пропущенный хвост ограничен
   `[-1000γ^N,2000γ^N]`, либо0 при настоящем terminal. Это оценка
   отдачи одной физической реализации, не точное ожидание по всем futures.
   Отдельно4×512 sampled продолжения из фактического training snapshot
   last, seeds9101…9104, для проверки калибровки V в одной и той же точке.
3. На первой одинаковой128-строчной minibatch сравнить actor gradient
   от native GAE и от GAE вариации награды при постоянном калиброванном V.
   Это локальный диагностический контроль, не рекомендация выкинуть critic.
4. Critic-only fitting на fixed last data: три arms по32×80=2560 updates.
   A: пересчитываем GAE/собственный endpoint V каждый раунд.
   B: фиксируем исходные PPO targets.
   C: фиксируем observed MC targets из п.2.
   Меняется только target, одни исходные weights/optimizer/LR и minibatch
   order. Родительский фактический LR1,5e−5; RMSprop, value normalization,
   value coefficient0,5, gradnorm0,5, batch128/epochs10 сохраняются.
   Actor/E/frozen body/D неподвижны; записываем hashes и все updates.

Ресурсы: один тяжёлый процесс CPU12/nice19/idle I/O/threads1.
Остановка: завершение указанного диагностического бюджета или nonfinite.
Никаких продолжений motor study/изменения исходных source-pinned файлов.
Артефакты и source/config hashes в ignored `runs/acceleration_window_debug/AWC01`.
Каждый arm — диагностика critic-only, не обученный новый контроллер.

## Предварительные факты

Mean M:0,998744→0,986189, coverage всё время0%; успеха нет.
V растёт немонотонно: max≈263 на11264,≈186 на32768,
≈695 на37888,≈320 на45056. Это не прежняя экспоненциальная
расходимость до1,99e12. Награда после первого rollout≈1,337/шаг;
стационарный масштаб при γ0,99 —около134. Сопоставлять этот масштаб
с V необходимо на одних состояниях/политике/замороженной reward model.

## Журнал

| Дата / версия | Опыт | Статус |
|---|---|---|
| 2026-12-05 /1.0 | AWC01: frozen calibration/dataflow и три critic-only targets | Протокол записан до запуска |

## Ревизия1.1: общий KL guard и недообучение critic

AWC01 завершён за95,27с: no timeout, SB3 GAE replay точен.
Физическая отдача из actual last state≈132,917 при V289,567.
Native GAE std15,593 против0,0000662 от вариации награды.
Critic-only с moving GAE уменьшил mean V275→149; fixed MC275→131.
Это не неспособность сети вообще выучить V. В моторных логах после37888
guard часто допускает лишь1…4 updates из80, обрывая также critic.

**AWC02, версия1.1, план до запуска:** по одному offline PPO update на
тех же frozen best/last1024 samples из AWC01. Повторить ровно исходный
train(), сохранив80 minibatches/их порядок. После KL stop сохранить
native результат, затем выполнить только critic-loss на оставшихся
minibatches до80; actor/E/D уже не обновлять. Те же targets, value statistics,
optimizer moments/LR/value coefficient/gradnorm; повторного normalization
update нет. Проверить сохранность actor hash после продолжения и его KL,
показать before/native/critic-continued target RMSE и MC RMSE.
Меняется только разрешение закончить critic fitting после остановки actor.
Это разовый offline диагностический update копий, не возобновление motor study.
Budget:≤80 critic steps на parent, два parent; отдельный run/config/source
snapshot `runs/acceleration_window_debug/AWC02`, CPU12/nice19/threads1.

## Результаты AWC01 / AWC02-retry1

Новые motor/E/D политики не обучены. Все ниже — замороженные физические
пробы и offline fitting копий critic; source-pinned checkpoints сохранены.
AWC01 завершён за95,27с. Нет timeout/physical failure, SB3 GAE воспроизводится
точно. Float64 пересчёт не изменил знака ни одного centered advantage;
относительная RMS-разница с buffer32≈2…3e−6.

| Actual sampled rollout | Best40960 | Last45056 |
|---|---:|---:|
| Mean reward / шаг | 1,336915 | 1,336955 |
| Reward std | 0,0000365 | 0,0000261 |
| Mean predicted V | 399,822 | 275,183 |
| Mean observed discounted return | 133,616 | 133,620 |
| GAE std | 26,802 | 15,593 |
| GAE от отклонений reward от среднего, std | 0,0000885 | 0,0000662 |
| Cosine actor gradients native / reward-residual, первая batch | 0,360 | −0,290 |

Возвраты используют513…1536 фактических будущих шагов; худшая граница
неучтённого хвоста[−5,77;+11,53]. Независимые4 sampled продолжения из одного
actual last state дают mean132,9168 при V289,5665, с хвостом
[−5,82;+11,65]. Ошибка V существенно больше неопределённости этого хвоста.
Это не сравнение V в случайном начальном состоянии с наградой другой пробы.

**В текущей выборке колебания advantage почти полностью определяет ошибка
V, а не наблюдаемые различия reward.** Это не доказательство, что определённый
процент действий «неверный»: сравнение градиентов показывает чувствительность
к baseline/bootstrapping, а residual reward сама ещё не является oracle
похожести на эталон. Классификационный D почти одинаково оценивает эти
on-policy окна. Не установлено, что контраст можно восстановить одним
линейным масштабированием: оно усилило бы также ошибки D.

### Может ли critic вообще научиться?

Одни1024 состояния last, одинаковые2560 critic-only updates и LR1,5e−5.
Actor/E/D неподвижны, различается только target.

| Target | Mean V до→после | RMSE к observed MC после |
|---|---:|---:|
| Пересчитываемый обычный GAE | 275,18→149,37 | 16,57 |
| Замороженные исходные PPO targets | 275,18→254,28 | 120,98 |
| Наблюдённые MC targets | 275,18→130,90 | 5,29 |

При движущемся GAE V здесь **снижается**, в отличие от прежнего
time-limit feedback опыта. Удаление1,2с training reset не обучило навык,
но прежнюю расходимость нельзя считать неизменной. Сети хватает для
приближения текущей почти постоянной отдачи; фиксированные завышенные
targets обучают её неверному уровню даже при снижении regression loss.

### Общая остановка actor/critic по KL

| Parent / offline PPO | Native accepted /80 | Дополнительные critic-only steps | RMSE к fixed PPO targets native→после | RMSE к observed MC native→после |
|---|---:|---:|---:|---:|
| Best40960 | 1 | 79 | 27,53→23,34 | 210,22→233,26 |
| Last45056 | 28 | 52 | 15,10→14,05 | 123,51→123,29 |

Actor после native шага точно не изменился, KL=0; D неподвижен.
Общий guard действительно прекращает также critic updates. Но снятие
этого ограничения само по себе **не исправило калибровку**: в best точнее
выучены старые смещённые targets, а ошибка к физическому return выросла.
Обоснован следующий отдельный контроль стабильной оценки V и её targets;
нельзя объявлять независимый optimizer critic готовым решением по этой таблице.

Первый AWC02 помечен `failed_plumbing`: critic-only buffer helper оставил
нулевые advantages, поэтому это не был валидный PPO replay. Его артефакты
сохранены; при исправленном переносе actual advantages в AWC02-retry1
получены таблица и проверка их точного совпадения с AWC01 buffer.

## Вывод и границы

1. Новый lower всё ещё не освоил эталон. M≈0,986, coverage0.
2. V не растёт непрерывно и не повторил прежние1,99e12; он всё же заметно
   ошибается и его ошибка доминирует в sampled GAE.
3. Критик обучаем на этих данных. Опасно закреплять его собственные
   завышенные targets; просто увеличить число gradient steps недостаточно.
4. Награда D на текущих физических попытках почти плоская. Исправление
   critic само по себе ещё не доказывает полезности этой награды для навыка.
5. Ни новый motor run, ни смена reward/сети/протокола здесь не запускались.

![Калибровка V, targets и вклад награды в advantage](../runs/acceleration_window_debug/AWC01/diagnosis.png)

Журнал: AWC01 complete; AWC02 failed_plumbing, результаты не используются;
AWC02-retry1 complete. Самый первый CLI вызов AWC01 не дошёл до создания
run из-за import namespace `scripts`; рабочий запуск использует `python3 -m`.
Команды/результаты проверок —в [validation.md](validation.md).

## Отделяет ли D эталон от физических попыток?

Дополнительная read-only проверка `AWD-SEPARATION-01`: те же11 известных
эталонных окон против1024 новых последовательных физических окон каждого
parent из AWC01. Это перекрывающиеся окна одного continuing rollout,
не1024 независимых эпизода и не тест на новые виды эталонов.
Проверены и frozen D/E, фактически формировавшие reward, и live D/E
(у last live fit прерван). Никаких обновлений сетей нет.

**Во всех четырёх случаях разделение полное:** все11 real score>0,
все1024 policy score<0, balanced accuracy100%, pairwise AUC1.
LS score —не вероятность; обучение задаёт метки+1/−1.

| Frozen reward D | Mean LS score real / policy | Mean reward real / policy | Policy reward std |
|---|---:|---:|---:|
| Best40960 | 0,999112 /−1,000096 | 1,436874 /1,336915 | 0,0000365 |
| Last45056 | 1,000867 /−0,999263 | 1,436964 /1,336955 | 0,0000261 |

В last худшее real окно имеет score1,000261, лучшее policy окно−0,997630:
распределения score не перекрываются. Frozen batched reward воспроизводит
фактически полученную reward с max error1,19e−7.

Прежний readiness gate проверял только **reference против equilibrium**,
а не полноценную real-vs-policy accuracy; приведённая проверка расширяет
его диагностику, не меняя протокол. D действительно решает задачу
классификации на этой панели. Однако среди попыток самой policy оценки
собраны в очень узком диапазоне. Полное разделение источников не доказывает
верное ранжирование степени физического сходства или достаточность сигнала
для PPO; последнее по-прежнему проверяется движением и вкладом reward в GAE.

Артефакты: `runs/acceleration_window_debug/AWD-SEPARATION-01/report.json`,
checkpoint/data/network hashes и snapshot diagnostic script.
