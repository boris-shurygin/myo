# SKILL-KINEMATIC-DIRECT-01 v1.0

Регистрация15 декабря2026 до первого запуска. База PPO-MUSCLE-1.0;
matched контроль — [KSC1 v1.2](kinematic-skills-calm-protocol.md).
Статус: подготовка. [Журнал и результаты](kinematic-skills-direct-results.md).

## Вопрос и единственное изменение

Освоит ли тот же средний контроллер q/v репертуар, если заменить его
обучающую награду D на прямую ошибку исполнения? [Диагностика удержаний](kinematic-skills-hold-debug.md)
показала: frozen lower выполняет прямые q*/v*10/10, middle4/10, E различает
коды, но actor выдаёт неверное q*. Исполнение всех native случаев нижним
ранее подтверждено40/40. Не меняем физику, представление, размеры сетей или данные.

Внешняя награда на каждом20мс после физического интервала:

```text
C = 0.5*((q_actual-q_reference)/0.005)^2
  + 0.5*((v_actual-v_reference)/0.05)^2
r = 1 - min(C,25) - 10*physical_failure
```

Reference берётся в конце соответствующего интервала. Масштабы5мм/50мм_с
и clipping25 взяты из успешного MKR1, а не подбираются внутри опыта.
В D-контроле r=max(0,1−.25*(D−1)^2)−10*failure. Это один фактор — источник
и формула motor reward. Не заявляем изоляцию математического класса D от
любых возможных шкал прямой награды. Нет teacher action labels или
дифференцирования через frozen lower/физику. По-прежнему PPO.

## Что сохраняется из KSC1 v1.2

- Frozen `runs/muscle_kinematic/speed50/best.zip`, zip SHA
  `dcddf4b2bf4f704f64c21ddf21b3fecd0a452865d93ff77a7cb0414768ed66e4`,
  policy SHA `e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
  Actor2×32SiLU, deterministic feedback5мс, transport40мс,
  activation15/50мс, compliant tendons/muscles, physics1мс,1кг/две80Н мышцы.
- Native dataset SHA `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
  12train/4dev/4test clips; hold/smooth_transfer/sine/asymmetric.
  Train balanced clip shuffle/start0…90,120×20мс; dev/test starts0/90.
  Native snapshots, FIFO и sensor/issued histories, без изменения начальных состояний.
- Actor obs60=state18+reference42. State: q/v, fiber lengths/velocities,
  tendon lengths/forces,activations,3 прошлые пары q*/v*. E reference21q/v
  через100мс, окно[t−300;t+1700]мс; код8 на единичной сфере.
  E2×128SiLU; actor state18+code8→2×128SiLU→Beta2;
  отдельный critic26→2×128SiLU→normalized value. Выход absolute q*/v*:
  center[.0135,.0035],scale[.0316,.0185],SI; ровно4 fresh lower feedback5мс.
  Future student outcomes не поступают в observation.
- Fresh seed0, alpha=beta5,k1, RMSprop(.99,eps1e−5,momentum0,decay0)
  actor/critic/E. Critic detach(code),D detach(code); E actor PPO+
  .1*(overlap alignment+.5*uniformity). Никаких новых supervised losses.
- PPO rollout1024/minibatch128/epochs10,gamma.99,GAE.95,clip.2,
  entropy.001,vf.5,grad norm.5,normalized advantage/value с первого update,
  raw V для GAE,exact Beta KL.03 с rollback weights/optimizer.
- Discovery32768 LR3e−4/k1,consolidation32768 LR3e−5/k81,
  acquisition≥32768 LR1.5e−5/k729,refinement≥32768 LR7.5e−6/k729,
  одна probe8192 LR7.5e−6/k81; после успешной probe≥32768/k81.
  Eval8192,cumulative progress2%,patience4,success twice. Whole-rollout
  rejection→LR/2,floor1e−7. Накопленные counters не сбрасываются на resume.
- Motor cap отключён, как у matched KSC1; stop success/plateau/numerical/D gate.
  Это унаследованное отличие от базового бюджета1048576, не новый override.
  Первый1024 rollout только bootstrap D без PPO, как в контроле.

## D как наблюдатель и граница сравнения

D продолжает получать прежние conditional q/v16 history300мс+code8,
LS labels±1, Adam3e−4,batch128,R1=5,head L2.01,trunk L2 1e−4,
grad norm5,replay8192. Его параметры и QA не меняются. Wrong-reference
negative только при normalized history MSE>.05. Current/replay fake сохраняются.
D reward записывается для диагностики, но **не входит в motor reward**.

Чтобы не менять второй фактор, сохраняются также bootstrap physical QA,
wrong-code QA и их gates/caps: initial min64,потом min8,chunk64,
fit32768/recovery131072,total1048576; plateau после32768 и6 checks без.005
прогресса. Bootstrap pairs≥32,coarse M≥1,native win fraction≥.6,margin≥.02;
real/wrong accuracy≥.7,real reward≥.65,correct−wrong margin≥.1.
Если observer D остановит опыт, это не вывод о неспособности прямого PPO.
Такой случай потребует отдельного изменения протокола, не скрытого обхода.

## Приёмка и выбор модели

**Не меняются:** M=.5*(qerror/.005)^2+.5*(verror/.01)^2, macro8dev.
Best: сначала failures,затем M,initial включён,ранняя модель при равенстве.
Pass qRMSE≤5мм/vRMSE≤10мм_с,no failures; moving span≥5мм требует
gain.5…1.5 и correlation≥.5. Все8dev дважды→success.
Награда скорости50мм_с не ослабляет приёмку10мм_с.

Final best/last train24/dev8/test8; sampled dev/test seeds801…816.
Mean evaluator использует прежнюю физику/референсы; D style_reward в traces
остаётся диагностическим. Прямую raw reward можно независимо вычислить
по сохранённым q/v ошибкам; PPO `reward_mean` содержит timeout bootstrap.
Test не выбирает best и не управляет расписанием. Сравнение с KSC1:
общие counters0/32768/65536/98304/131072/139264 при наличии и best/last отдельно.
Один training seed; это проверка конкретной reward замены, не превосходства метода вообще.

## Реализация и ресурсы

Отдельные runtime `vertical_kinematic_skills_direct.py`,runner
`scripts/train_vertical_kinematic_skills_direct.py`,schema и strict loader.
Исторический KSC1 loader должен отвергать новый checkpoint. Exact resume
сохраняет policy/E/D/RMSprop/Adam/value/RNG/physical/history/sampler/monitor.
Resolved protocol и source snapshot пишутся до первого rollout.
До обучения — проверка совпадения fresh weights,physics/inputs с KSC1,
настоящей reward формулы и следующего PPO/D update после reload.

Один CPU12,nice19,ionice3,Torch/BLAS1,local/headless. Нет cloud tracking,
новых данных/масс, утомления или effort reward. Generated weights/data ignored.
Run `runs/kinematic_skills/direct1`; журнал — отдельный results document.

## Журнал изменений

| Версия | Изменение | Когда |
|---|---|---|
|1.0|Только motor reward D→прямая квадратичная q/v reward, scale5мм/50мм_с; всё остальное KSC1 v1.2|До первого запуска|
