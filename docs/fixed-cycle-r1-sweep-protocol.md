# KF-D-R1-01 v1.0: подбор силы R1

17 декабря 2026. Протокол зарегистрирован до fitting.
База: [PPO-MUSCLE-1.0](training-protocol.md); фиксированная постановка
[KF-D-AUDIT-01 v1.0](fixed-cycle-discriminator-audit-protocol.md).
Журнал: [результаты](fixed-cycle-r1-sweep-results.md).

## Вопрос и границы

Можно ли сохранить ненулевой R1 и устойчиво различать единственный цикл и
неправильные движения? Только D-only: PPO/E/actor/critic/lower не обучаются.
Один M42, постоянный frozen z8; никаких новых эталонов, фаз или часов.
Исследуемый фактор — только коэффициент R1. Нормировки не меняем:
q/0,05 м, v/0,1 м/с. Разные физические величины имеют разные масштабы;
они определяют метрику чувствительности, но сами по себе не являются ошибкой.
R1 штрафует сумму квадратов производных по 32 normalized h, не по z.
Это наш множитель lambda, без дополнительного деления на2.

## Фиксированные условия

- Parent всех копий: KF01/sine1/last.zip,139264 motor /1208 D updates.
  Те же исходные D weights и Adam moments, не KD01 best.
- D40→2×128SiLU→linear1; frozen E42→2×128SiLU→unit8.
  h16×q/v newest-first,300мс; исходные source/ZIP hashes проверяются.
- Физика прежняя:1кг,2×80Н,1мс physics,40мс transport,15/50мс activation,
  независимая series elasticity; frozen q/v lower5мс, middle20мс.
- Полностью прежний KD01/data.npz:112 real train,28 dev,8192 retained
  replay,3×370 train hold и3×370 dev hold,810 external policy,1620 oracle.
  Отрицательные minibatch128:32 latest1024 +32 replay +64 train holds.
  Real128 равномерно по112 train. Dev/oracle/external не входят в fitting.
  Старый replay уже видел historical D; соседние real phases не independent test.
- Loss=.5 E(real−1)^2+.5 E(fake+1)^2 +lambda E||grad_h D(real,z)||²
  +.01||W_head||²+1e−4 sum||W_matrix||² (head также в последней сумме).
  Adam3e−4,clip5; reward max(0,1−.25(D−1)^2), production не меняем.

## План, бюджет и оценка

Четыре lambda: **0;0,05;0,5;5**. Для каждого sampling seeds
**20261217,20261218,20261219**. Это три порядка minibatches при одних
parent weights, не три независимые инициализации/моторные политики.
Последовательности выборок одинаковы между lambda при данном seed.

Каждая копия:до32768 новых D updates,minimum4096,check256.
Значимый прогресс:накопительное относительное улучшение dev LS0,5%;
plateau16 проверок без такого улучшения после minimum.
Dev LS=.5 E_real_dev(D−1)^2+.5[.5 E_replay(D+1)^2+
.5 E_dev_holds(D+1)^2], одинаковая смесь у всех вариантов.
Best по меньшему dev LS,initial участвует. Общие срезы1024/4096;
отдельно best/last,фактическая длительность,причина остановки.

Диагностическая готовность на каждой проверке:

1. Real dev и physical oracle имеют ≥90% положительных raw D;
   oracle mean reward≥0,65.
2. Каждый dev hold,retained replay и external policy имеют ≥90%
   отрицательных raw D;real dev mean reward выше каждого ≥0,1.
3. Для real dev,oracle и каждого dev hold проверяем 4 фиксированных
   реализации независимого uniform sensor jitter:q±0,1мм,v±0,2мм/с,
   то есть normalized ±0,002 для обеих компонент каждого snapshot.
   Для каждой family sign flips≤5%,p95 |delta reward|≤0,05.
   Это проверка sensor robustness, не новые физические trajectories/labels.

Устойчивая готовность:три последних проверки прошли QA и не менее6 из
последних8 прошли QA. После minimum допускается stop D_stable_QA.
Раннее достижение не объявляется plateau. Иначе plateau или budget.
При выборе lambda сначала число seeds со stable last,затем средняя доля QA
на последних8 проверках,затем средний dev LS этих8;точное равенство — больший
lambda. Если ни один вариант не даёт3/3 stable last,фиксируем неполный успех.
Это определённый заранее выбор по dev,не выбор по закрытому test.

## Отложенная физическая панель

Открываем после выбора lambda;не используем для fitting/выбора/повторного
подбора. Четыре физические остановки:цели q_min+0,25/0,75 диапазона,
v*=0,starts175/245,100мс burn-in+420 scored,settled после1с.
Это два новых q*,не виденных в train/dev holds. Прежняя физика/lower;
никаких принудительных reset v/активации между шагами.
Ещё external last policy starts175/245 из сохранённой extra_start_mean.
Положительная панель — physical oracle starts175/245 отдельно от140/210;
для dev применяем только oracle starts140/210 (810 windows).
Все windows внутри одной траектории коррелированы;не считаем их независимыми
испытаниями. Сравнить selected lambda и контроль0 по всем3 seeds;требования
знака/разрыва/jitter те же,без последующего переключения победителя.
Best LS также показываем,но основная проверка стабильности — last.

## Отличия от базы и прошлого опыта

|Поле|KD01|Новый опыт / основание|
|---|---|---|
|Фактор|2×2 R1/data|Только R1,augmented data постоянно|
|Seeds|1|3 sampling seeds,устойчивость fitting|
|D cap/min/check/patience|4096/1024/128/8|32768/4096/256/16,не обрывать медленный fitting|
|QA|Одно прохождение diagnostic|Stable tail + external negatives + sensor jitter|
|Test|Нет новых q целей|Новые holds после выбора коэффициента|
|PPO|0|0,это подбор D,не моторный успех|

Короткий diagnostic minimum4096 вместо default recovery minimum32768 —
явное ограничение stationary sweep;cap одного fit соответствует default32768.
Бюджет/остановка общие у всех lambda;исторические KD01 не matched runs.
Один тяжёлый процесс,CPU12,nice19,ionice idle,threads1.

## Проверки и артефакты

Entry point `scripts/study_fixed_cycle_r1.py`. До fitting сохранить
protocol.json,source SHA/копии,parent weights/optimizer/data hashes.
Проверить точное совпадение исходной objective/одного Adam update;
по одному batch воспроизвести lambda5 иlambda0 шаги KD01.
Проверить веса всех frozen сетей/parent ZIP/source contracts после runs.
Best/last каждого run повторно загрузить;raw scores и noise metrics
пересчитать;сохранить RNG/optimizer counters для D-only weights.
Full pytest нужен при изменениях production;здесь их нет.
Записать реальные команды/результаты в validation.md. Generated данные/
веса/графики только ignored `runs/kinematic_fixed_cycle/KR01`.

## Журнал версий

|Версия|Изменение|Применение|
|---|---|---|
|1.0|Новый stationary R1 sweep + locked physical panel|До всех KR01 fits|
