# UPDATE-01: меняет ли новая награда направление обучения policy

**ACC-REWARD-UPDATE-02 v1.0, 6 декабря2026.** База PPO-MUSCLE-1.0;
parents DATA-01/FIT-01/REG-01; [план серии](acceleration-reward-research-plan.md).
Отдельный протокол до запуска ARU01, не продолжение motor counters ACC-WIN03.

## Вопрос и фактор

При одних и тех же actual on-policy transitions и одном estimator
сравнить **источник reward**: historical frozen D, finite early FIT,
continuous early FIT и лучший eligible REG candidate. Если последний
совпадает с continuous early по weights hash, не дублировать идентичную arm.
Выбор REG candidate по FIT-01 dev rule; VDB требует REG KL gate.
Это сравнение функций reward после отдельных исследований их происхождения,
не заявление, что historical→fresh меняет единственный training hyperparameter.

## Данные и управление

Frozen parents ACC-WIN03 best/last, в каждом собираем1024 прежних sampled
команды +2048 future commands при неизменных weights/RNG. Первые1024 должны
точно воспроизвести AWA01 actions/history: это plumbing assertion, не подбор
успешного seed. Новые outcomes —labels, не дополнительные actor inputs.
Для всех функций D оцениваем эти одинаковые histories post hoc. Return
считаем reverse recurrence gamma=.99, finite tail2048 ограничен100×gamma^2048.

Actor advantage —observed D-MC минус константа. Таким образом, неточный
V не смешивается с проверяемым фактором reward. Критик обучается на тех же
прежних native return targets **во всех arms**, как AWA03; это local actor
diagnostic, не предложенная production формула PPO. Старые values/log_probs/
actions сохранены. Actor/corpus encoders и physics не меняем. Все optimizer/
LR/k/clip/KL/batch settings соответствуют parent, minibatch seed16000.
Один native PPO round на отдельной копии на arm/parent,≤80 minibatches,
original exact KL guard/rollback; D weights фиксированы. Суммарно≤640 updates.

## Dev, выбор и test

Dev AWA01 snapshots8 states каждого parent, mean+4 sampled seeds9301…9304,
60 commands/1,2с. Регистрируем старую M/coverage, nearest acceleration
cost, RMS a/failures. Нет position/velocity target. Для каждой arm сравнить
before/after на тех же states/seeds. Основной score —среднее relative cost
change across parents и mean/sample modes. Ни classification D, ни его
return не заменяют результат физического update.

Выбрать candidate с меньшим dev score, без новых failures; tie≤0,002
в пользу более простой regularization, затем более короткого fit.
Historical baseline не считается новым candidate. После выбора записать
выбор на диск, затем открыть новые test contexts. Не менять выбор по test.

Test: для каждого frozen parent отдельное физическое исполнение из
equilibrium, sampled commands seed9401,1024 commands, snapshots до
indices64/192/320/448/576/704/832/960. Они не входят в обучение D/actor
и не являются соседними train windows; это новые episodes, хотя simulator
и q/v0 совпадают. Сравнить **только** выбранного candidate и historical
MC control до/после, mean+sampled seeds9501…9504. Новую test панель нельзя
переиспользовать как независимую после последующего подбора.

Основание полного PPO: выбранный candidate на test улучшает mean и sampled
macro cost хотя бы2%,≥половины states лучше, новых failures0; отчёт отдельно
показывает baseline. Если gate не пройден, следующий отдельный шаг —разбор
сигнала, а не долгий PPO ради бюджета. Gate не доказывает сходимость.
Если MC прошёл, native GAE/калибровка V проверяются отдельным протоколом
до запуска полной комбинации. Более строгой новой lower приёмки здесь нет.

## Ресурсы и overrides

Это bounded local diagnostic:0 D,≤8 PPO rounds, не motor plateau.
Исходные budgets/counters main run не продолжаются. Generated trajectories,
state dicts/optimizer snapshots игнорируются git. Один CPU12/nice19/idle I/O,
threads1. Не скачиваем новые данные. Sources/parent/D/data hashes/RNG и
протокол сохраняются в `runs/acceleration_reward_studies/ARU01`.
Entry point готовится: `scripts.study_acceleration_reward_updates`.

## Журнал

| Run | PPO /D | Статус |
|---|---|---|
| ARU01 | 640 /0 | Exit0 за186,35с;8 rounds×80 accepted; выбран finite128 до открытия test |

## Изменения

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Новый local-update опыт | Изолировать полезность reward от ошибочного critic baseline |

## Результаты

Все1024 actions/history каждого parent точно воспроизвели AWA01;
historical MC returns совпали до1e−12. D неподвижны, native critic targets
одинаковы. Ни один round не был досрочно отклонён guard.

Относительное изменение старой nearest acceleration cost, минус лучше:

| Reward identity | Best mean /sampled | Last mean /sampled | Dev macro |
|---|---:|---:|---:|
| Historical frozen D | −1,24% /−1,25% | −1,59% /−1,41% | −1,37% |
| Finite128 | −2,77% /−2,64% | −3,27% /−3,03% | −2,93% |
| Continuous512 | −0,48% /−0,41% | −3,65% /−3,39% | −1,98% |
| Continuous +input noise512 | −0,87% /−0,74% | −3,06% /−2,82% | −1,87% |

Выбран finite128. На новых test episodes mean macro cost снизилась на3,43%,
sampled на2,80%; improved16/16 states,failures0. Это полезный local update,
не выученный навык: абсолютные M остаются большими. Continuous положительная
выборка исправляет несогласованность, но не даёт универсального выигрыша
по обоим parents. Input noise также не лучше во всех контекстах.

Не исключаем VDB только по ranking proxy: для него до дополнительных
updates создан [отдельный UPDATE-VDB-01](acceleration-reward-vdb-update-protocol.md).
ARU01 source/protocol/weights/results сохраняются без изменения.
