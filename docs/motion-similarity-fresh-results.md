# Новый оценщик: средний контроллер с нуля

25 декабря 2026. [Протокол MOTION-SIMILARITY-FRESH-01 v1.0](motion-similarity-fresh-protocol.md).

**Завершено по плато на319488 решениях. Полный репертуар не освоен.**
Fresh family S:best15/25,test5/10; исторический fresh LS:22/25,test8/10.
Раннее широкое исследование находило fast_up5/5, но обучение его теряло.
Сброс средней policy и широкое начало сами по себе проблему не устранили.

Последующий [диагностический аудит](motion-similarity-fresh-audit-results.md)
проверил30 000 оценок S,312 buffers, локальные физические command/return пары
и точный replay ранних weights. Найдены ошибки critic credit и конфликт
горизонтов; сам MF01 не продолжался, его протокол и training sources прежние.

Запрос владельца: fresh actor/E/critic, широкое начало, только новый оценщик;
исторический LS контроль не повторяем. Family S seed0 выбран до PPO.
В предыдущем MP02 critic тоже был свежим; warm были actor/E. Этот запуск
устраняет перенос средней policy, не меняет ни физику, ни сам оценщик.

## Журнал

| Run | Версия | PPO / S updates | Результат / stop | Статус |
|---|---|---|---|---|
| preflight | 1.0 | 3072 temporary decisions /0 | fresh repeat, oracle25/25, exact resume, strict rejection пройдены | Завершён |
| MF01 | 1.0 | 319488 decisions /0 | motor_plateau; best81920:15/25,M0,86754; last10/25,M0,99598 | Завершён, final evaluation пройдена |

Источники/параметры фиксируются до запуска; smoke и preflight не являются
доказательством освоения навыков. Фактические команды — docs/validation.md.

Initial fresh policy:7/25,M3.02940, failures0; mean fast_up/down0/5.
Случайные initial passes обусловлены также возможностями готового lower,
не являются результатом PPO. Initial участвует в выборе best.
Два одинаковых fresh seed0 constructors дали одинаковые параметры;
critic6/6 trainable, optimizer empty, value count0, parent_sha=None.
Два настоящих rollout и повтор второго после strict load совпали точно,
включая PPO weights/optimizer и полное физическое состояние.160 accepted
minibatch updates на временной policy; main её веса не использует.
Компактный набор проверок:44 passed in13.44s; новых тестов не добавлено.

## Промежуточный журнал MF01

| Новые middle decisions | Стадия контроля | Cases /25 | M ↓ | Hold / up / down / fast_up / fast_down |
|---:|---|---:|---:|---|
|0|initial|7|3,02940|4 /1 /2 /0 /0|
|8192|discovery k1|9|2,77086|1 /3 /0 /0 /5|
|16384|discovery k1|3|3,54058|0 /0 /0 /3 /0|
|24576|discovery k1|6|2,40538|0 /1 /0 /5 /0|
|32768|discovery → consolidation|9|1,58713|4 /3 /0 /2 /0|
|40960|consolidation k81|10|1,45726|5 /4 /0 /1 /0|
|49152|consolidation k81|12|1,18182|5 /4 /0 /3 /0|
|57344|consolidation k81|12|1,00354|5 /4 /0 /3 /0|

Это mean физическая приёмка, не noisy training episodes. Достигнутый на24576
fast_up5/5 затем потерян; факт открытия движения не равен устойчивому освоению.
К57344 все PPO minibatch updates принимались, KL backoff не возникал.
Полная история39 регулярных измерений и initial (40 всего) — evaluations.jsonl;
выше сохранены начальные этапы, итог ниже получен независимым повторным исполнением.

## Завершение PPO

Stop `motor_plateau` на319488 новых middle decisions, до cap1048576.
Пройдены discovery32768, consolidation ещё32768, acquisition до163840,
refinement до237568, probe до245760 +narrow до278528, второй probe до286720
затем narrow до319488. Два полных failed cycles, не остановка по бюджету.
Best81920:train9/15,dev6/10,совокупно15/25,M0,8675363.
Last:train/dev10/25,M0,9959840. Лучший checkpoint не перезаписан last.
23666 accepted minibatch updates,32 rejected exact KL proposals;
whole-rollout rejections0, LR backoffs0. Финальные LR7,5e−6/k729.
Активный таймер PPO+контролей4280,16с (71,34мин), без checkpoint I/O
между вызовами и отдельной финальной проверки. Один CPU12/nice19/threads1.

### Лучший checkpoint: что получается физически

| Навык | Cases /5 | Целевая скорость, мм/с | Средняя фактическая, мм/с | Средний vRMSE, мм/с |
|---|---:|---:|---:|---:|
|hold|5|0|−0,550|0,550|
|up|5|5|5,948|1,154|
|down|0|−5|−13,214|8,242|
|fast_up|3|12|8,784|3,269|
|fast_down|2|−12|−16,360|4,886|

Удержание проходит короткую приёмку с допусками, но не является идеально
неподвижным. Спуск не отсутствует: он слишком быстрый. Усреднённый vRMSE
не заменяет проверку каждого стартового положения и формы полного trace.

Успешные исполнения fast_up5/5 были на24576 и fast_down5/5 на8192,
но в разных checkpoints и с провалами других навыков. Это не освоение
всего репертуара. Более широкое начало находило нужные движения, а затем
обучение их теряло; свежий старт сам по себе проблему не устранил.
Нельзя отделить эффект fresh actor/E от начального LR/k: это совместный вариант.

## Финальная независимая оценка и исторический контроль

| Линия / checkpoint | Новые решения до checkpoint | Train+dev /25 | M ↓ | Test /10 |
|---|---:|---:|---:|---:|
|MF01 fresh family S best|81920|15|0,86754|5|
|MF01 fresh family S last|319488|10|0,99598|3|
|K5S01 fresh, обучаемый LS D, исторический best|188416|22|0,22175|8|
|MP02 warm family S, исторический best|32768|20|0,34864|8|
|MP02 warm frozen LS, исторический best|286720|25|0,07266|9|

Исторический fresh LS использовал тот же стенд/RSI/интерфейс и другую методику
награды: D продолжал обучаться. MP02 начинался с524288 решений прошлого
опыта actor/E и20/25. Поэтому таблица описательная: это **не matched A/B**
и не оценка только одного причинного фактора. В MP02 critic/RMSprop уже
были fresh; гипотеза «там перенесли critic, обученный на старой награде» неверна.
Один полный успех MP02 LS не был подтверждён двумя последовательными проверками.

MF01 sampled test:best77/160,last48/160, seeds801…816, фактический k729
у обеих сетей. Best:hold32/32,up29/32,down0/32,fast_up16/32,fast_down0/32.
Mean test best:hold2/2,up2/2,down0/2,fast_up1/2,fast_down0/2.
Новых training seeds нет. Это проверка двух новых положений, а не новых масс.

Все25 best train/dev trajectories, warmup и M/pass/failure при strict reload
совпали с сохранённой приёмкой точно. Нижний oracle test10/10,M0,02908;
его hash прежний. S/D updates0, их frozen hashes также сохранены.
На319488 training transitions физических срывов0; clipping q*4689 команд
(1,47%) — это предусмотренное ограничение задания lower, не rescue.

## Критик и исследование

Initial MF01 policy SHA совпал с независимым fresh preflight; parent_sha=None,
initial steps0, RMSprop empty и value count0. Все6 critic tensors изменились
между initial и last, final value count319488 совпадает с числом решений.
Критик в этом опыте не был случайно зафиксирован.

Средний условный std в начале≈3,01мм по q* и5,58мм/с по v* против
≈0,30мм/0,62мм·с⁻¹ у прежнего warm-start. Затем k81/k729 последовательно
сужали исследование. Это std выдаваемых целей до возможного clipping,
не разброс фактической скорости груза. Временная корреляция шума не добавлялась.

Награда S выросла примерно0,55→0,93, но физические навыки после best ухудшились.
Высокая explained variance здесь относится к bootstrap labels, не к измеренному
длинному return. Raw V впервые превысил100,001 на90112, bootstrap target —
на129024; максимумы101,270/100,623. Для r≤1,gamma.99 истинный return≤100.
Overshoot существенно меньше прежнего MP02; одной этой цифрой нельзя объяснить
неправильное ранжирование команд. Нового counterfactual GAE/MC аудита здесь нет.

На32 rejected proposals пришлось23666 accepted updates; полностью отвергнутых
rollout0 и backoff0. Поэтому это не случай почти полностью остановленной
KL guard оптимизации. Причина отсутствия полного освоения этим опытом
не установлена; нельзя объявить доказанным предел PPO, ёмкости или S.

## Графики и артефакты

- [Кривые обучения и исторические линии](../runs/motion_similarity_fresh/MF01/learning.png).
- [Полные скорости best/last по25 основным случаям](../runs/motion_similarity_fresh/MF01/velocities.png).
- [Положения](../runs/motion_similarity_fresh/MF01/positions.png).
- [Задания q*−q](../runs/motion_similarity_fresh/MF01/targets.png).
- [Активации двух мышц](../runs/motion_similarity_fresh/MF01/activations.png).
- [S, critic и фактическое расписание разброса](../runs/motion_similarity_fresh/MF01/training_diagnostics.png).

Серый prefix —100мс чистого прогрева, вертикаль300мс — начало устоявшегося
участка приёмки. Чёрный пунктир — oracle profile с200мс разгоном;
это ориентир графика, а не дополнительная покадровая награда среднего.
Для движущихся навыков конечное положение не включалось в M или pass;
hold отдельно оценивается по drift/span. В заголовках фактический settled q0,
он отличается от requested стартов. SVG сохранены рядом с PNG.

Ignored `runs/motion_similarity_fresh/MF01`:resolved protocol/sources,
initial/best/last,312 rollout NPZ и update logs,40 evaluations с initial,
monitor/progress,final.json,analysis.json,critic_weights_audit.json.
Финализация:390 policy episodes и10 oracle episodes, нового PPO нет.
Копии исторических JSON для графика и их SHA — в historical/.
Веса и generated данные не коммитятся. Следующий отдельный опыт может
разбирать закрепление/credit assignment или свойства S, но здесь других
наград, сетей, λ, данных и правил остановки не пробовали.

Финальная проверка целостности пройдена:source pins прежние,312 NPZ без
пропусков,counters согласованы,best25/25 воспроизведены точно. Локальный
архив исследования `runs/motion_similarity_fresh_complete.tar.gz`,
71853621 байт/433 members,SHA256
`8f6f81b427980aa77107cdcc2dd175a80f7bbbbdcdddec7ae443b1a68db1a3f6`.
Архив содержит отчёт до этой строки; manifest в `.tar.gz.metadata.json`.
Это архив нового исследования, не автономный дистрибутив всего стенда:
ранее подготовленные lower/данные остаются по зарегистрированным SHA.
