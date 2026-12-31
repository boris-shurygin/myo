# KS-FIVE-RELATIVE-01 v1.0: относительная цель положения

19 декабря2026. Зарегистрирован до нового fitting/PPO.
База [PPO-MUSCLE-1.0](training-protocol.md);контроль
[KS-FIVE-TRANSFER-01 v1.1](five-transferable-skills-protocol.md).
[Журнал](five-relative-goal-results.md).

## Вопрос и единственный фактор

Если абсолютная q* не позволила освоить5 навыков,проверить относительную
параметризацию **того же** задания frozen lower. Условие запуска:baseline
K5T01 завершился по своему зарегистрированному правилу без25/25 success.
Его ход/weights/протокол не менять и не останавливать досрочно.

Вместо q*=.0135+(2a_q−1)*.0316м используем
q*=clip(q_факт+(2a_q−1)*.010м,−.0181м,+.0451м).
Скоростная команда прежняя:v*=.0035+(2a_v−1)*.0185м/с.
Это один фактор:action mapping q. Нижний по-прежнему получает абсолютные q*/v*.
При a_q=.5 цель совпадает с текущей координатой,без необходимости сначала
выучить копирование q через policy gradient. Физическое удержание всё ещё
выполняет обученный lower с40мс transport/activation/series elasticity;
никакой силы/скорости/активации физики напрямую не меняем.

Клиппинг — объявленная детерминированная часть environment mapping латентного
Beta action; sampling/log_prob/KL по исходным unit actions совпадают,как у
обычного bounded actuator. Показать фактическое число clipped commands.
История3 q*/v* сохраняет реальные абсолютные команды,а не deltas.

## Что сохраняется

Весь K5T01 v1.1:5 canonical M,train q−5/0/+5мм,dev±2,5мм,test±7,5мм,
скорости0/±5/±12мм/с,нижний frozen `speed50/best.zip`,data.pt SHA
`575373dd552acc4ec49a6a29b42d370d65224a4577c922de70e24acd60c00470`.
Данные не регенерировать. Унаследованный physical source/protocol SHA
продолжает ссылаться на generation v1.1;новый runtime/протокол фиксируются
дополнительно. Синусоиды в skill bank нет. Один M/z наidentity при всехq.

Actor/critic2×128SiLU,E42→2×128→unit8,D32+z8→2×128→linear1.
Fresh seed0,те же начальные weights/RNG/optimizer до resets,D prefit тот же.
Никакие моторные веса baseline/preflight не переносить.
Входы state18+M42,gradient routing,uniformity.05,300мс D q/v window,
нормировка[.05,.1],LS±1/R1.005/Adam3e−4/QA/fake pool/stable readiness прежние.
Motor reward толькоD;прямой q/v supervision отсутствует.

100мс pure unscored warmup+40 scored решений=.8с;физика1мс/lower5мс/middle20мс,
масса1кг/2×80Н/transport40мс/activation15/50мс/series elasticity прежние.
PPO RMSprop alpha.99/eps1e−5/momentum0/decay0,1024/128/10,
gamma.99/lambda.95,clip.2/entropy.001/vf.5/gradnorm.5/exactBetaKL.03,
adv/value normalization,raw V GAE/bootstrap,timeout continuation.
LR/k discovery32768 3e−4/1,consolidation32768 3e−5/81,
acquisition≥32768 1.5e−5/729,refinement≥32768 7.5e−6/729,
probe8192 7.5e−6/81,postprobe≥32768 при прогрессе.
Контроль8192,minimumstage32768,significant cumulative2%,patience4,
success25/25 twice,cap1048576. Whole-rollout KL reject→LR/2,floor1e−7,
без повышения на стадиях. D32768/131072/1048576 budgets/plateau прежние.

## Приёмка и сравнение

Без изменений:velocity RMSE≤3мм/с hold/ordinary и≤4мм/с fast;
hold span/drift≤3мм;moving mean gain.5…1.5 иправильный знак;failure0.
M одинаковая:mean squared v error/.005²,hold drift/.003²,100 заfailure.
Основная панель train15+dev10,final mean test10 иsampled801…816×test10.
Никакой обязательной конечной точки движения или внешней фазы.
Сравниваем common slices8192…139264,если достигнуты,иотдельно best/last.
Улучшение может показать эффект action geometry,не доказывает идеальный D
или перенос на полное тело. Test baseline не используется для настройки
mapping;он выбран до финальных результатов baseline по открытому train/dev.

## Запуски и проверки

|Run|Задача|Начало|
|---|---|---|
|K5R01/preflight|Exact fresh weights/RNG,правильные targets/history,lower oracle25/25,next1024 PPO+D resume|После завершения K5T01|
|K5R01/main|Один новый action mapping|Fresh,послеpreflight/full pytest|

Новые runtime/runner/strict schema;baseline pinned files не редактировать.
Один heavy процесс CPU12/nice19/ionice idle/threads1. До main full pytest,
source/config/data/lower SHA;финально strict replay,independent metrics/D
rewards,lower identity,plots actual q/v иq*/v*. Generated толькоignored runs.
Журнал каждой версии/ошибки/остановки,никаких скрытых resets counters наresume.
