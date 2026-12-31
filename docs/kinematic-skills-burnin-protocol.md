# KS-SINGLE-BURNIN-01 v1.0: чистый прогрев одного движения

17 декабря 2026. База [PPO-MUSCLE-1.0](training-protocol.md), постановка
[KS-SINGLE-01 v1.0](kinematic-skills-single-protocol.md) с
[поправкой QA v1.1](kinematic-skills-single-protocol-v1.1.md).
Статус регистрации: до первого запуска. [Журнал и результат](kinematic-skills-burnin-results.md).

## Вопрос и зафиксированный фактор

Поможет ли убрать начальный переход от native эвристики к среднему контроллеру
из оцениваемого участка? По просьбе пользователя делаем **чистый прогрев**,
а не нулевую награду с переносом будущего advantage на подготовительные команды.
Сохраняем ровно один эталон `train_sine_1`, оригинальный индекс7, исходный
native dataset и frozen lower с identity из KS-SINGLE-01. Сети, физика,
reward, критерии успеха и все гиперпараметры PPO не изменяются.

Перед каждым эпизодом native reset с uniform integer start0…90, затем
текущий средний контроллер делает5 решений по20мс. При training это обычная
выборка из действующего Beta(k*alpha,k*beta), при mean evaluation — средняя
команда, при sampled evaluation — та же выборка с seed панели.
Эталон и физическое время продолжаются во время прогрева. Затем120 решений
по20мс=2,4с образуют PPO эпизод; общая физическая длительность2,5с.
Например, start0: прогрев frames0→5, scoring frames5→125.
На границе **нет** reset q/v, активаций, FIFO, истории ощущений или команд.
Обратная связь lower5мс, transport40мс, activation15/50мс, физика1мс,
series elasticity, масса1кг и силы80Н сохранены.

Прогрев выполняется без градиентов; его переходов нет ни в PPO buffer,
ни в GAE/returns, ни в pending/replay observer D. На первом scored наблюдении
`episode_start=true`; critic bootstrap через reset не связывает эпизоды.
В нативном банке E/D остаётся одна синусоида, но frames1…215 вместо1…210:
это необходимое покрытие дополнительных пяти кадров, а не новый репертуар.
Окно E до+1700мс помещается в исходные301 frames. D по-прежнему LS observer,
**не** motor reward; его thresholds и пустой wrong-QA из v1.1 сохранены.
Если физический срыв происходит при прогреве, run останавливается отдельной
ошибкой `warmup_failure`; не отбрасываем такие reset и не пересэмплируем.

Счётчик PPO/стадии/контроль/бюджет считают **только scored** решения. Дополнительно
пишем число физических warmup решений и эпизодов; overhead около5/120.
Это явное отличие от базового счётчика всех физических переходов. Preflight,
финальные оценки и диагностические повторы не являются motor experience main.

## Наследование параметров

Fresh seed0, E42→2×128SiLU→unit8, actor/critic отдельно26→2×128SiLU,
Beta2→absolute q*/v*; causal state18+reference42. Frozen lower2×32SiLU/5мс.
Reward `1−min(.5*(qerror/.005)^2+.5*(verror/.05)^2,25)−10*failure`.
M10=.5*(qRMSE/.005)^2+.5*(vRMSE/.01)^2. Pass: q≤5мм,v≤10мм/с,
no failures;span≥5мм→gain.5…1.5,corr≥.5. Оценивается **только scoring**.
Обязательные mean starts0/90, два последовательных2/2; extra45 отдельно.
Best: меньше failures, затем M10, earliest tie, включая initial.
Final best/last: mean0/90, extra45, sampled seeds801…816×starts0/90.

RMSprop alpha.99/eps1e−5/momentum0/decay0;1024/128/10,
gamma.99/lambda.95,clip.2,entropy.001,vf.5,gradnorm.5,
advantage/value normalization с начала,raw V GAE/bootstrap,exactBetaKL.03 rollback.
Default schedule: discovery32768 LR3e−4/k1, consolidation32768 LR3e−5/k81,
acquisition≥32768 LR1.5e−5/k729, refinement≥32768 LR7.5e−6/k729,
единственная probe8192 LR7.5e−6/k81; при прогрессе post_probe≥32768.
Без сбросов optimizer/value/RNG на стадиях; whole-rollout KL rejection→LR/2,
floor1e−7, stage change не повышает LR. Контроль8192, значимый прогресс2%,
patience4 после минимума стадии; cap1048576 scored решений. D cap1048576,
fit32768/recovery131072, остальные loss/QA как KS-SINGLE-01 v1.1.
CPU12/nice19/ionice idle/threads1, локально/headless; один heavy process.

## Сравнение и допустимые выводы

Исторический KS01 — описательный ориентир, **не matched A/B**: оценивание
сдвинуто на100мс, банк расширен на5 кадров, sampling RNG потребляет дополнительные
выборки. Дополнительно выполнить замороженный KS01 best под новым прогревом,
чтобы отделить эффект обрезки/исполнения от нового обучения. Это диагностический
контроль, не новый training seed и не доказательство общего переноса.
Показать полный trace с серым unscored prefix и отдельные scored метрики.
Нельзя объявлять устранение динамической задержки: прогрев убирает reset,
но не отменяет transport/activation и не обучает действиям самого prefix.

## План, проверки и изменения

|Run|Веса/вариант|Статус регистрации|
|---|---|---|
|KB01/preflight|Fresh, native continuity/буферы/строгий resume|До запуска|
|KB01/sine1|Fresh seed0, pure100мс prefix|До запуска|
|KB01/frozen_baseline|KS01 best, только новый режим исполнения/оценки|До запуска|

Entry point `scripts/train_kinematic_burnin.py`; runtime
`src/myo/vertical_kinematic_burnin.py`. До motor learning сохранить resolved
protocol/actual config/source SHA. Исторические pinned файлы не редактировать.
Проверить:5 native команд сохраняют физическое состояние/FIFO/историю;
прогрев не вызывает observer recorder и отсутствует в PPO/GAE;
120 scored команд после5 unscored, нет раннего reset на120 физическом шаге;
recording не меняет distribution/RNG/update при auto-reset;
strict save/resume повторяет следующий genuine1024/PPO+D block.
Выполнить full pytest; sandbox UDP при необходимости повторить отдельно.
После stop — strict reload, независимый пересчёт reward/метрик, native replay,
графики и фактические команды в docs/validation.md. Веса/rollouts ignored.

|Версия|Изменение/намерение|До запуска|
|---|---|---|
|1.0|Новое исследование pure burn-in100мс; необходимые +5 frames и отдельные физические counters описаны выше|Все KB01 runs|
