# KFD-CRITIC-MC-01 v1.0: прямые продолжения для проверки V

18 декабря2026. Read-only диагностика завершённого
[KS-FIXED-DIRECT-01](fixed-code-direct-protocol.md).
[Результаты/журнал](fixed-code-critic-mc-results.md).
Обучение PPO/D отсутствует,optimizer updates0;production sources не менять.

## Вопрос

Насколько V frozen last совпадает со средним фактическим discounted return
текущей **stochastic** policy из конкретных полных физических состояний?
Предыдущий periodic mean diagnostic не отвечал этому вопросу напрямую.

## Зафиксированная панель

Checkpoint `runs/kinematic_fixed_direct/KFD01/sine1/last.zip`,последний k81.
Прежняя физика,lower/E/actor/critic,action mapping,C50 иgamma0,99.
Каждое начало сохраняет q/v,мышечные/упругие состояния,activation,FIFO,
истории команд/ощущений ивнешний reference frame. Никаких ручных q/v resets.

1. Четыре native reset140/175/210/245 после штатных100мс прогрева.
   Подготовительная policy sampled,torch seed6700+start;первые native
   physical states выбираются до долгих MC,не по ошибке критика.
2. Два продолжения той же sampled policy изnative140 доsteps65/115;
   использовать состояние иRNG после прогрева этого native140,один путь.
3. Два контрфактических начала:одно полное физическое состояние после280
   scored mean шагов отnative140,но внешние фазы35/105. Меняется только
   reference frame,не физическое время/скорости/FIFO/истории. Observation
   иV обязаны совпасть точно. Это диагностические states,не новые train cases.

Для каждого из8 состояний8 continuations,seeds9801…9808. Policy/критик
фиксированы,k81;не заменять noisy policy её mean. Между resets/snapshots
входы причинны. Коды постоянны. D evaluator выключен как неиспользуемый
observer;это не меняет motor reward.

## Return и продолжение time limit

H=1000 решений×20мс=20с;G1000=Σγ^t r_t. **Без bootstrap V на конце**.
Цель —continuing cyclic task,который critic bootstrap предполагает на
training time limit. Поэтому сохраняем первые native/causal состояния,
но удлиняем только evaluation episode horizon;не делаем resets каждые120
шагов. При физическом failure останавливаем path,последующие rewards0.

Reward≤1,|reward|≤34 с terminal penalty. Поэтому абсолютная граница
неизмеренного хвоста≤34·γ^1000/(1−γ)≈0,147 единицы return;показывать рядом
с MC error.20с —не окно D и не новый горизонт управления,а длина аудита
для малого discounted tail. Эффективный gamma horizon по-прежнему≈2с.

По8 seeds:mean/std/95% Student-t interval(df7,t=2,364624),bias V−MC mean.
Показать также расширение интервала на хвостовую границу. Это интервал
только MC sampling из фиксированного состояния,не неопределённость модели,
не доверительный интервал обобщения на все задачи. Не отбирать seed по результату.
На двух фазах одной физики одинаковыйseed должен давать те же physical
trajectories/actions;проверить hashes,а paired ΔG посчитать отдельно.
Это не paired ranking разных действий;сравнивается скрытый контекст награды.

## Предварительные проверки/артефакты

До долгих continuations:точный restore/replay16 шагов иphase-pair physical
parity,независимая C50 исумма discounted reward. Parent/source SHA/config
архивировать до прогона;policy/D/lower hashes прежние после него.
Сохранять по каждой попытке snapshot/trace/V0/returns/count/failures.
Поддержать только exact resume с совпадением audit source/protocol SHA;
готовые traces не перезаписывать. Generated artifacts ignored.
Один heavy процесс CPU12/nice19/ionice idle/threads1,без облака.

## Объяснение текущего обучения критика

GAEλ0,95 использует δ=r+γV_old(next)−V_old;target y=V_old+A_GAE.
V обучается MSE(V−stopgrad(y))/value_scale². Normalization stats once per
1024 rollout;нормировка сохраняет raw output при смене статистик.
В combined PPO loss коэффициент critic0,5,тот же RMSprop/LR schedule,
10 epochs×8 minibatches;actor/critic ветви отдельные,E frozen.
Это bootstrapped λ-return,не обучение по уже измеренному бесконечному G.

## Версия

v1.0 зарегистрирована до генерации MC samples;нового PPO нет.
