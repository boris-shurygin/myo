# Продолжение малого5-мс регулятора до плато

**MUSCLE-LENGTH-FAST-PPO-01 v1.1,14 декабря2026 — завершён.**
[Протокол продолжения](muscle-length-fast-ppo-continuation-protocol.md),
[родительский опыт](muscle-length-fast-ppo-results.md).

После360448 дополнительных решений последняя сеть дала **train23/24**
вместо20/24 при dev8/8 и test8/8. Остановка **motor_plateau** на общем
счётчике557056. Полный диапазон не освоен; результат с моторным шумом
ухудшился. Best по неизменному validation-критерию остался родительским.

## Что продолжали и что меняли

ML-FP2-plateau начал с last ML-FP1 на196608 решениях, совпадающего с его best.
Свежие веса не создавались. Сохранены optimizer moments, value statistics,
RNG, физика, FIFO, microphase, sensor/history buffers, sampler и monitor.
На старте продолжения они побитно/по состоянию совпали с parent.

Единственное изменение оптимизационного протокола — отключён success-stop.
Новая mean train24-панель на каждом контроле служила диагностикой,
не выбором checkpoint и не обучающей наградой. Все прочие настройки прежние:
actor2×32 SiLU2180,critic4×12853761; full40,activation15/50мс,physics1мс,
control5мс,цели/reward/метрики20мс,sensor20мс,history80мс; PPO4096/512/10,
gamma.99^(1/4),lambda.95^(1/4),RMSprop,KL.03,value/advantage normalization.
Ни D, ни predictor, ни PD, ни teacher action labels нет.

Исходный consolidation phase_start131072 не сбрасывался. Его оставшиеся
65536 решений завершились на262144, затем acquisition до393216,
refinement до524288 и единственная probe до557056.
Общего motor cap не было. Parent и прежние source-pinned runtimes не менялись.

## Итоговые физические метрики

RMSE ниже усредняется по мышцам/случаям. Для pass **обе мышцы** должны
иметь lengthRMSE≤2мм и velocityRMSE≤20мм/с, без физического срыва.
Best и parent имеют одинаковые веса; новый файл best содержит контракт v1.1.

| Сеть | Split | Pass | M | Length RMSE, мм | Velocity RMSE, мм/с |
|---|---|---:|---:|---:|---:|
|Parent / best|train|20/24|0,03591|1,022|1,818|
|Last|train|**23/24**|**0,02398**|**0,916**|**1,731**|
|Parent / best|validation|8/8|0,01999|0,882|1,953|
|Last|validation|8/8|0,02595|1,077|2,288|
|Parent / best|test|8/8|0,01521|0,768|1,562|
|Last|test|8/8|0,02088|0,956|1,461|

У Last train M уменьшился примерно на33%, но dev M вырос на30%, test M —
на37%. Test length RMSE вырос примерно на24%; скорость стала точнее.
Это не единое улучшение управления. На всех перечисленных mean-панелях
физических срывов0.

С действующим моторным шумом (одинаковый k81, seeds801…816):

| Сеть | Test pass | M | Length RMSE, мм | Velocity RMSE, мм/с | Срывы |
|---|---:|---:|---:|---:|---:|
|Parent / best|127/128|0,03383|1,030|7,035|0|
|Last|**116/128**|0,04966|1,336|7,054|0|

Уровень k одинаковый, но параметры Beta сеть обучает: это не гарантия
одинаковой физической дисперсии. Статистика относится к16 evaluation seeds
одной продолжаемой сети, не к16 training seeds. Независимые повторные
обучения и новые массы/возмущения здесь не проверялись.

## Что стало с четырьмя прежними пропусками

LengthRMSE худшей мышцы, мм. Start120 —2,4с native-клипа.

| Случай | Parent | Last | Результат |
|---|---:|---:|---|
|smooth_transfer_2@120|4,674|**3,094**|Не проходит2мм; velocity3,61мм/с проходит|
|sine_2@120|2,070|**0,896**|Проходит|
|asymmetric_2@0|2,136|**1,050**|Проходит|
|asymmetric_2@120|2,098|**0,948**|Проходит|

Все прежние20 train-pass в Last сохранились.23/24 наблюдались на десяти
последовательных контролях, начиная с262144. На первом контроле229376
уже прошли3/4 прежних пропуска, но одновременно были потеряны другие
случаи: тогда получилось16/24. В дальнейшем они восстановились.
Это показывает, что три случая не были недоступны этому актору;
одновременное качество разных условий менялось в ходе PPO.
Не доказывает, что единственная причина оставшегося пропуска — ёмкость
сети, шум, reward или задержка. Эти факторы в продолжении не разделялись.

## Ход обучения и основание остановки

| Общие решения5мс | Оценённая стадия | Dev M | Dev pass | Train M | Train pass |
|---:|---|---:|---:|---:|---:|
|196608|parent|0,01999|8/8|0,03591|20/24|
|229376|consolidation|0.05904|4/8|0.04705|16/24|
|262144|consolidation|0.02988|8/8|0.02663|23/24|
|294912|acquisition|0.03219|8/8|0.02810|23/24|
|327680|acquisition|0.02961|8/8|0.02625|23/24|
|360448|acquisition|0.02624|8/8|0.02413|23/24|
|393216|acquisition|0.02788|8/8|0.02514|23/24|
|425984|refinement|0.02665|8/8|0.02437|23/24|
|458752|refinement|0.02383|8/8|0.02381|23/24|
|491520|refinement|0.02489|8/8|0.02343|23/24|
|524288|refinement|0.02370|8/8|0.02338|23/24|
|557056|probe|0.02595|8/8|0.02398|23/24|

На каждую acquisition/refinement ушло не менее131072 решений;
четыре регулярные проверки не побили общий рекорд dev M минимум на2%.
После refinement выполнена probe32768: k729→81 при том же LR7,5e−6.
Probe дала M0,02595 против рекорда перед ней0,01999 и завершилась без
значимого прогресса. Поэтому post_probe не запускался.

Плато определялось **по validation M**, а не по отсутствию улучшений train,
не по числу пройденных случаев и не по исчерпанному бюджету. Ближе к концу
train M ещё немного снижался. Это инженерное правило остановки данной
линии, а не доказанный предел обучаемости. Success8/8 больше не останавливал
run. История plateau/phase transitions независимо пересчитана audit-script.

| Ресурс | Значение |
|---|---:|
|Общие решения|557056|
|Новые решения|360448|
|Новое физическое время опыта|1802,24с|
|Общее физическое время|2785,28с|
|Новые rollouts / принятые updates|88 /7040|
|Rollouts с KL-отказами / LR-backoff|0 /0|
|Wall time продолжения с финальными оценками|1374,25с ≈22,9мин|
|Родительский run, отдельно|823,09с|

Один CPU12,nice19,idle I/O,threads1; без облака/GPU. Время подготовки,
полного pytest и последующего аудита не входит в wall time main.

## Что следует из результата

Дополнительное обучение улучшило train-покрытие и уменьшило ошибки трёх
сложных случаев. Но нового best по установленному validation-критерию нет,
а точность длины/успех при шуме на test ухудшились. Поэтому основной best
не заменён автоматически. Last сохранён отдельно как вариант с более
широким mean train-покрытием и явно указанными потерями.

Оставшийся smooth_transfer_2@120 стоит разбирать отдельно: способен ли
этот checkpoint в его локальных состояниях выдавать нужные возбуждения,
как reward/advantage ранжируют поправки и что меняется на других случаях.
Простое дальнейшее продолжение по тем же настройкам этот опыт не обосновал.
Полезно также отдельно проверить представительность dev: четыре dev-клипа
не включают train version2 с совместно большей амплитудой/другим стартом/
preload. Сейчас видно расхождение train и dev, но его причина не установлена.
Изменять dev/selection задним числом в этой линии нельзя.

## Артефакты и проверка

Все generated файлы ignored: `runs/muscle_length_fast/continued5/`.
В нём `protocol.json`,source snapshots,summary/history,updates,
регулярные dev/train панели,selected/last mean и sampled panels,
start/best/last и checkpoint каждой смены стадии,comparison.md,
`final_integrity.json`.

Локальные PNG+SVG:
[динамика dev/train](../runs/muscle_length_fast/continued5/learning.png),
[четыре прежних пропуска, оба волокна](../runs/muscle_length_fast/continued5/hard_cases.png).
Parent и best накладываются, поскольку их веса совпадают.

Last zip SHA256:
`9b64c4d7b6d0bb5a5d90ca7182b56b6dc7556386578aef9c16a965c16e2ed49f`.
Last policy SHA256:
`13d247f3ec689a0097c7f20ae6eb4d536c9ba02277f7e415367ae02e0ad7e565`.
Best policy SHA256 совпадает с parent:
`77a1c2f9029ccfbc70ec47718d1f908c2dc124c740836d015841b86071fa37b9`.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-mpl ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/report_vertical_length_fast_continue.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/audit_vertical_length_fast_continue.py
```

Финальный audit:passed.80 mean-траекторий best/last воспроизведены после
strict load и совпали со всеми samples/метриками. RMSE/M/pass пересчитаны
независимо, проверены20-мс сетка/480 команд, границы команд/активаций,
силы≥0. Все phase checkpoints содержат согласованные LR/k и monitor.
Replay monitor подтвердил plateau stop и границы262144/393216/524288.
Parent SHA и dataset не изменились; source SHA совпадают с preflight.
[Полные команды проверок](validation.md).

## Подготовка до main


- `tests/test_vertical_length_fast_continue.py`:2 passed за4,17с.
  Проверены отсутствие success-stop, оставшаяся consolidation, переходы
  acquisition/refinement/probe/post_probe и plateau; перенос optimizer/RNG/
  monitor и точное продолжение после настоящих PPO updates.
- ML-FP2-smoke: тот же parent, rollout/minibatch/epochs128/128/1,
  один принятый update, exact KL0,00037873, recompute ratio error1,82e−12.
  Это только plumbing; веса отброшены.
- Preflight actual parent ↔ smoke/start.zip:точно совпали policy weights,
  все RMSprop states, runtime snapshot/RNG/FIFO/sensors, last observation,
  monitor и общий196608 counter. `continuation_preflight.json`:passed.
  Parent validation M0,01999064306246562 воспроизведён точно.
- Для сравнения snapshots audit-helper обходит состояния Python-объектов
  мышц и deque по содержимому; сравнение по identity здесь неприменимо.
- Полный pytest до main:389 passed,1 skipped,8 warnings за604,53с.
- ML-FP2-plateau запущен после полного pytest с исходного parent196608,
  без сброса состояний; отдельный output `runs/muscle_length_fast/continued5/`.

