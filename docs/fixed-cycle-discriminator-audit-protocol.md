# KF-D-AUDIT-01 v1.0: обучение дискриминатора отдельно

17 декабря 2026. Зарегистрирован до первого D-only fit.
База [PPO-MUSCLE-1.0](training-protocol.md), parent
[KS-FIXED-CYCLE-01 v1.0](kinematic-fixed-cycle-protocol.md).
[Журнал и результаты](fixed-cycle-discriminator-audit-results.md).

## Вопрос и границы

Почему D почти одинаково награждает цикл и остановку? Разделить раннюю
остановку fitting, влияние R1 и отсутствие близких отрицательных примеров.
PPO не запускаем. E/actor/critic/lower/физика заморожены; исходные ZIP,
источники и протокол KF01 не меняем. Новые D — диагностические копии,
не готовые замены reward для PPO. Один исходный seed, фиксированные данные;
это проверка возможности классификации, не успех моторного обучения.

## Постановка и данные

Parent `runs/kinematic_fixed_cycle/KF01/sine1/last.zip`,139264 motor,
1208 D updates; проверить source contract и SHA до работы. Сохранить
parent SHA/веса, Adam moments и все источники в resolved config.
D40→2×128SiLU→scalar, условие — frozen E(M)8 того же единственного M42;
actual history16×q/v,300мс,newest-first,scales[.05м,.1м_с].
Real bank140 cyclic windows прежний. Train real indices i%5!=4,dev i%5==4.
Эти adjacent фазы не являются независимыми новыми движениями.
Base negatives — сохранённый replay8192 финального checkpoint; половина
minibatch из последних1024,половина из всего replay. Это явно фиксированный
retained replay, не полная9216 pool последнего historical D-fit.
Replay уже участвовал в прежнем обучении D; метрики на нём — fitting audit,
не независимое обобщение.

Дополнительные physical negatives:hold q* в среднем/минимальном/максимальном
положении цикла,v*=0. Непрерывная native физика и frozen lower,100мс burn-in,
420 scored,без подмены скоростей/активаций. Train starts140,dev starts210.
Для fitting и QA использовать settled windows после первой1с scored.
Отдельная внешняя панель:фактические mean episodes140/210 последней модели
из сохранённого final evaluation. Истории восстановить из15 предшествующих
samples после100мс prefix; первые15 scored исключить,чтобы не синтезировать
недостающую раннюю историю. Все эти rollouts были вне training replay.
Ещё одна внешняя панель — physical oracle cycle из сохранённого preflight;
она положительная по поведению, не заменяет native real bank.
Никакие новые эталоны/коды не создаются.

## Начальный аудит

На frozen parent показать raw D и reward distributions,real/fake sign accuracy,
AUC ранжирования real против каждого fake family, real-minus-fake reward
margin, LS data loss, R1,head/trunk L2,gradient norms/клиппинг.
Повторить один **идентичный Adam update** старой формулы на двух копиях с
одними batch IDs:полное совпадение весов и optimizer step защищает от ошибки
нового diagnostic runner. Показать старый readiness и его положительный
ответ на тривиальный D=маленькая положительная константа.

## Факторный план, отличия и остановка

Все четыре D copies начинают из одних parent weights/Adam moments; common
Torch sampling seed20261217. Frozen encoder precomputed вне gradient graph.
Adam3e−4,batch real128/fake128,LS±1,head L2.01,trunk L2 1e−4,gradclip5 прежние.

|Run|R1|Negative data|Отличие / гипотеза|
|---|---:|---|---|
|A_more_fit|5|retained replay|Только продолжить D,без прежнего readiness stop|
|B_no_R1|0|тот же replay|От A отличается только R1:мешает ли gradient penalty|
|C_hold_data|5|replay + physical holds|От A отличается только набор negatives|
|D_no_R1_hold|0|replay + physical holds|2×2 interaction;от B только данные,от C только R1|

Для data+holds:fake128=32 last1024+32 replay8192+64 равномерно по3 train holds.
Replay-only fake128=64 last1024+64 replay8192. Это data-mixture intervention,
без изменения real batch,архитектуры,LR или reward formula.

D-only budget каждой копии:4096 новых updates,max;check каждые128,minimum1024.
После minimum stop plateau при8 checks без cumulative relative0,5% улучшения
balanced dev LS;initial включён в best. Для replay-only dev negative — старый
retained replay (seen fitting diagnostic). Для augmented dev negative — .5
retained replay+.5 dev holds. Real dev неизменный. Сравнение на общем1024
и best/last;budget stop не называть plateau. Это явное уменьшение default
recovery131072 ради ограниченного диагностического вопроса;не моторный протокол.
Readiness KF01 измерять,но не использовать как stop. Больше одних часов D
не выдавать за улучшенную PPO-награду;D reward не является расстоянием.

Success diagnostic QA (не stop):real_acc≥.9,external oracle reward≥.65,
real mean reward превосходит все dev hold families ≥.1,balanced real-vs-hold
sign accuracy≥.9. Проверить отдельно original replay и frozen policy negative.
Это не гарантирует монотонного ранжирования близких ошибок и не выбирает
новую reward для PPO автоматически. Все границы задаются до fitting.

Один heavy процесс CPU12/nice19/ionice idle/threads1. Не менять production
reward/observation/timing/serialization. Generated D checkpoints/data/plots
в ignored `runs/kinematic_fixed_cycle/KD01`.
Entry point `scripts/audit_fixed_cycle_discriminator.py`.

## Версии и проверки

|Версия|Изменение|Применение|
|---|---|---|
|1.0|Новый read-only audit + frozen-data D-only2×2;без PPO|До всех KD01 runs|

Сохранить resolved JSON и source SHA до fitting. Проверки:точная исходная
loss/Adam parity,frozen non-D weights и historical ZIP/source SHA после runs,
независимый пересчёт LS/reward из сохранённых raw scores,графики и
[validation.md](validation.md). Full pytest при изменении production механики,
наблюдений,награды или serialization;их в этом исследовании не меняем.
