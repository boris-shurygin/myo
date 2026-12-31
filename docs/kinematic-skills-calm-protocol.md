# SKILL-KINEMATIC-CALM-01 v1.2

Первичная регистрация14 декабря2026; v1.2 зафиксирована15 декабря до native KSC1.
**Готов к запуску:** lower gate и полный native bridge replay пройдены.
База PPO-MUSCLE-1.0. Предыдущий [CALM](servo-skills-calm-protocol.md) сохранён;
это fresh baseline с другим нижним уровнем/интерфейсом, не его resume.

## Вопрос и входной gate

Обучить навыки с кодировщиком эталона и условным D поверх нового малого
q/v muscle servo. Lower берём из успешного MKR1-speed50 best (либо MKP1/MKE1 с теми же gates) после завершённых final
evaluations: два32-case success controls, transfer gate40/40, test8/8.
До запуска фиксируются zip/policy SHA и полный lower contract; нижние веса
заморожены и работают deterministic mean5мс. Локальные±5мм dev-пробы показываем
отдельно; при явной неспособности исправить смещение сначала разбираем lower.
Новых масс/физики/данных нет: full40,activation15/50мс,physics1мс,1кг/две80Н мышцы.

Goal-view lower (`absolute` или `target_minus_actual`) сохраняется в identity;
adapter выбирает строгий loader и runtime по schema lower, включая reward50. В обоих случаях внешний контракт
остаётся абсолютным q*/v*. Вариант выбирается по lower-исследованию до KSC1,
не меняется внутри KSC1; конкретный путь задаётся `--lower` и входит в SHA contract.

## Интерфейс и архитектура

Middle20мс выдаёт **q*/v***: Beta2, q*∈[−18,1;+45,1]мм,
v*∈[−15;+22]мм/с. Центр[.0135,.0035],масштаб[.0316,.0185] в SI;
`target=center+scale*(2*action−1)`. Bounds содержат весь native train q/v.
Четырёх независимо задаваемых fiber-goals нет. Каждый middle шаг включает
четыре свежих feedback5мс с одним q*/v*; physical delays не обходятся.

- E: прежние21 пары reference q/v через100мс, окно[t−300,t+1700]мс,
  нормировка[.05м,.1м/с];2×128 SiLU→linear8→L2 sphere. Raw reference42.
- State18: actual q/v, fiber lengths/velocities2+2,tendon lengths/forces2+2,
  activations2 (в сумме12), последние3 пары выданных q*/v* (6).
- Actor: state18+code8→2×128 SiLU→linear4→Beta2.
- Critic: state18+detach(code8)→отдельные2×128 SiLU→normalized value1.
- D: actual q/v16 newest-first,300мс +detach(code8)→2×128 SiLU→scalar.
- E gradients: actor PPO +.1*(overlap alignment+.5*uniformity); critic/D не
  обучают E. D replay raw reference, reencode current E при каждом fit.

Native банк тот же SHA `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
12train/4dev/4test, hold/transfer/sine/asymmetric, эпизод2,4с,start train0…90,
balanced clip shuffle, dev/test starts0/90. Физические snapshots/FIFO/history
native; no future student outcomes. Code обновляется20мс по заданному reference.
Третий goal-controller не обучаем.

## PPO и D

RMSprop(.99,1e−5,momentum0,decay0) для actor/critic/E; middle20мс:
rollout1024/minibatch128/epochs10,gamma.99/lambda.95,clip.2,
entropy.001,vf.5,grad norm.5,normalized advantage/value,raw V для GAE,
exact Beta KL.03 с rollback. Fresh seed0, base alpha=beta5, k1.
Расписание default: discovery32768 LR3e−4/k1,consolidation32768 LR3e−5/k81,
acquisition≥32768 LR1.5e−5/k729,refinement≥32768 LR7.5e−6/k729,
одна probe8192 LR7.5e−6/k81. Eval8192,patience4,cumulative2%,success twice.
Probe сравнивается с anchor до её начала. Whole-rollout KL rejection→LR/2
floor1e−7. Motor cap отключён как в прежнем CALM; stop success/plateau/D failure.

Conditional LS D: real+1,fake−1; reward=max(0,1−.25*(D−1)^2),failure−10.
Нет прямого q/v tracking reward или effort term. Adam3e−4,batch128,R1=5,
head L2.01,trunk L2 1e−4,grad norm5,replay8192. Correct/wrong-reference
negative только при normalized q/v history MSE>.05. Real bank h(t+20мс)
с reference(t), как online. QA train-only каждый5-й frame: real/wrong accuracy
≥.7,real reward≥.65,correct−wrong margin≥.1. Bootstrap min64Dupdates,
последующие min8,chunk64,fit32768/recovery131072,total D1048576;
plateau после32768 и6 checks без.005 накопительного QA score progress.

Первый1024-step rollout — только bootstrap D, без PPO. Перед первым PPO
дополнительно проверяем D на **физических парах** native history против
собранного initial policy при том же reference/code. Сопоставление по raw
reference, не по плавающему code. Берём windows с q/v M≥1 (масштабы5мм/10мм/с),
минимум32. Native должен получить большую reward не менее чем в60% пар,
средняя margin≥.02. Это coarse physical QA, не требование монотонности всех
близких ошибок. Bootstrap D доучивается до **обоих** QA в тех же limits,
без PPO; score=min отношений каждого порога к его требуемому значению,
clipped[0,1],то есть min(real/.7,wrong/.7,realreward/.65,margin/.1,
physicalfraction/.6,physicalmargin/.02,pairs/32).
Недостаточно32 пар — `reward_gate_failed`, D не тренируется бессмысленно.
После D fit ещё раз проверяем physical QA; при нарушении `reward_gate_failed`,
долгого PPO нет. При плато/бюджете D действуют обычные D stop reasons.
QA-пары только train bootstrap; test не используется. Эта дополнительная
проверка — явное отличие от предыдущего запуска: требуется базовым протоколом
проверить physical good/bad reward, а не только synthetic wrong-code QA.

## Оценка, бюджет и условия вывода

M=.5*(qerror/.005)^2+.5*(verror/.01)^2, macro по8 dev; failures first,затем M
для best,initial включён. Pass qRMSE≤5мм,vRMSE≤10мм/с,без failures; moving
span≥5мм требует gain∈[.5,1.5],correlation≥.5. Все8 дважды→success.
Финально best/last train24/dev8/test8 и sampled dev/test seeds801…816.
Reward/D accuracy/critic EV не заменяют физических метрик и графиков.
Один training seed; новый baseline не доказывает превосходства CALM/ASE.

Один CPU12,nice19,ionice3,Torch/BLAS1,локально/headless. Source/protocol/data/
lower SHA, shapes,optimizer/D/E/value/RNG/physical FIFO/sensor/history/sampler/
monitor сохранены; incompatible checkpoint отклоняется. Старые источники не меняем.
Точные команды/журнал будут в [kinematic-skills-calm-results.md](kinematic-skills-calm-results.md).

| Версия | Отличие от прошлого CALM | Run |
|---|---|---|
|1.0|Новый q/v lower и2-output интерфейс;18-state;physical bootstrap reward QA|KSC1,только после lower gate |
|1.1,до первого native run|Physical bootstrap QA входит в адаптивный D readiness; не останавливаем fit по одному wrong-code QA|KSC1 не запускался; новый runner1.1 |
|15 декабря2026/v1.2,до первого native KSC1|Добавлен допустимый lower MKR1-speed50: reward50/metric10 contract, тот же causal q/v API/physics; новые default path и schema dispatch. Middle PPO/E/D/reward/QA/gates без изменений|KSC1 ещё не запускался; подключается только после final lower audit|

Для KSC1 v1.2 конкретный lower — `runs/muscle_kinematic/speed50/best.zip`.
В resolved contract сохраняются фактические zip/policy SHA и полный lower
reward/metric/source contract. Его обучающая награда не используется при
работе frozen servo; middle получает прежнюю conditional D reward.
Регистрация на15 декабря2026 после32/32 twice и40/40 native gate; native
KSC1 начинается только после завершения final evaluations и strict audit lower.

Фактическая проверенная identity выбранного lower:

- Zip SHA256: `dcddf4b2bf4f704f64c21ddf21b3fecd0a452865d93ff77a7cb0414768ed66e4`.
- Policy SHA256: `e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
- Native bridge audit40/40:4800 boundary states и raw issued histories
  побайтно совпали с отдельным lower; weights unchanged.
- Это preflight lower/adapter. Качество E/D/skills определяется только будущим
  native KSC1; его обучение ещё не запускалось.
