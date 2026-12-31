# KS-LAMBDA-01 v1.0: влияние GAE lambda на обучение среднего уровня

Регистрация16 декабря2026 до первого обучения.
База [PPO-MUSCLE-1.0](training-protocol.md), постановка
[DIRECT-01 v1.1](kinematic-skills-full-bank-protocol.md).
Журнал: [результаты](kinematic-skills-lambda-results.md).

## Вопрос и единственный фактор

Устраняет ли lambda1 обнаруженный вредный credit assignment и помогает ли
освоить движения? Две matched warm ветки: **lambda095** и **lambda1**.
Меняем GAE lambda0,95→1 одновременно у model и rollout buffer. Gamma0,99
не меняем. При20мс e-fold весов TD-ошибок увеличивается с0,326 до1,990с.
Это не память сети. При lambda1 промежуточные V телескопически сокращаются;
baseline V(s) и bootstrap на границе rollout/timeout остаются.
GAE участвует также в targets критика; это не отключение обучения V.

Обе ветки из `runs/kinematic_skills/fullbank1/best.zip`,204800 решений,
SHA `daa43b46fe243818e7d80246582df12ba0dd41983942368836a2b21bf861327e`.
Сохраняются E/actor/critic/D, RMSprop и Adam moments, value statistics,
RNG, sampler, snapshots/FIFO/history, `_last_obs`, bootstrap/replay и counters.
Raw unit z8; нормировку кода, dtype/reparameterization и optimizer restart
предыдущего KCN01 не переносим. Контроль учится заново от общего parent,
исторический запуск не подменяет matched контроль.

Архивировать parent study, новая study получает initial M32 anchor,
stale0/confirmations0, post_probe start204800; minimum32768 новых решений.
Старая история фаз и использованной probe сохраняется, новую discovery/probe
не запускаем. Это явно зарегистрированное окно сравнения готовой сети,
не cold start большого репертуара. LR7,5e−6/k81 одинаковы. На resume
сохранять монитор, counters, время и оба optimizer, не повторять миграцию.

## Фиксированная задача, входы и сети

Frozen lower `runs/muscle_kinematic/speed50/best.zip`, policy SHA
`e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
1кг/две80Н, physics1мс, transport40мс, activation15/50мс,
упругость мышц и независимые series tendons; lower5мс, middle20мс.
Dataset SHA `a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
12train/4dev/4test clips; native snapshots, balanced shuffle, starts0…90,
эпизод120×20мс. Controls32 случая: train24+dev8, starts0/90.

Obs60=state18+reference42. State: q/v, длины/скорости волокон2+2,
длины/силы сухожилий2+2, активации2, последние3 пары выданных q*/v*.
E получает21 заданную q/v пару100мс[-300,+1700], scales.05м/.1м_с;
42→2×128SiLU→unit8. Actor/critic отдельно26→2×128SiLU,
Beta2→absolute q*/v*: center[.0135,.0035],scale[.0316,.0185] SI.
E обучается actor PPO+.1*(overlap alignment+.5uniformity), V/D detach E.
D: newest-first q/v16×20мс+unit8,2×128SiLU, LS±1, Adam3e−4,
старые replay/R1/L2/readiness/QA/caps. D — наблюдатель без motor reward.
Все будущие физические исходы остаются labels/метриками, не входами.

Reward `1−min(.5*(qerror/.005)^2+.5*(verror/.05)^2,25)−10*failure`.
M10 `.5*mean((qerror/.005)^2)+.5*mean((verror/.01)^2)`;
macro32, каждый случай1/32, failures first/M/earliest tie для best.
Pass qRMSE≤5мм,v≤10мм/с,no failures; span≥5мм:gain.5…1.5,corr≥.5.
Success32/32 дважды подряд. Test не входит в отбор/плато.

## PPO, плато и бюджет

RMSprop alpha.99/eps1e−5/momentum0/decay0;1024/128/10,
gamma.99, **lambda.95 либо1**, clip.2,entropy.001,vf.5,gradnorm.5,
normalized advantage/value,raw V GAE/bootstrap,exactBetaKL.03 rollback.
Whole-rollout rejection→LR/2 floor1e−7, stale не сбрасывается.
Controls8192, значимый совокупный прогресс2%,patience4 после minimum32768.
Stop success/motor_plateau/D gate/numerical/interrupted; аварийный cap1048576
на ветку включает parent204800. Это явное наследование cap KCN01 вместо
отключённого cap исторического fullbank; не ожидается достижение cap.
Новые дополнительные exploration rounds/изменения награды не предусмотрены.

## Исполнение и проверка

Run root `runs/kinematic_lambda/KL01/{lambda095,lambda1}`.
Один training seed, ветки последовательно CPU12/nice19/ionice3/Torch+BLAS1.
Runner `scripts/train_kinematic_lambda.py`, отдельный strict schema,
source/parent/dataset/lower hashes и actual lambda в model и buffer.
Historical learning sources/checkpoints не изменять. Сохранить развёрнутую
protocol.json, source snapshots, initial/best/last, updates/evaluations.

До основных запусков: одинаковые initial native32, policy/D/optimizer/RNG,
первый sampled rollout при разной lambda физически идентичен до update;
разные advantages сверить с независимой рекурсией и λ1 telescoping identity.
Native save/load/resume проверяет следующий полный1024/80PPO+8D update
обеих веток; preflight copies не входят в моторные counters mainline.
Тестирует конкретную регрессию model.lambda≠buffer.lambda и exact resume;
запустить full pytest для нового timing/GAE/checkpoint контракта.

Сравнить общие8192 budget cuts,best/last,pass/M по split/family,
KL/rejections/backoffs,Dupdates,rawV>100. Finalmean train/dev/test best+last;
sampled801…816 только best test (128 случаев/ветку), как в KCN01 ради ноутбука.
Переиспользованный test не новый holdout. Повторить локальные ±1мм probes
для final last на трёх train holds,start90,offset60: однократная поправка,
затем59 sampled текущей policy,8 pairedseeds; сравнить ΔG60 и ΔA95/ΔA1.
Поправки только диагностические, никогда не в PPO buffer. Это finite-horizon
проверка с terminal bootstrap, не точное Q∞ и не сравнение gradient variance.
Финальные метрики независимо пересчитать из traces, strict native replay,
проверить неизменность lower/parent/sources. Статус запуска не успех.

Ограничение: один warm low-LR seed; нет причинного вывода о cold training,
других горизонтах gamma, архитектуре/калибровке V. При λ1 variance может
вырасти, прежний critic может адаптироваться; это часть исследуемого фактора.
Все реальные проверки записать в [validation](validation.md), generated ignored.

## Журнал изменений

| Версия | Изменение | До применения |
|---|---|---|
|1.0|Matched continuation λ.95/1, исходный raw code и все moments сохранены; одинаковый новый monitor32768/cap1048576|KL01 mainline|
