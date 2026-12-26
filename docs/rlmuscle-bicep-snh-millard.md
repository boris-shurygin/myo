# Стенд бицепса: ARAP + Volume + anisoARAP и контрольные материалы

Текущая маска после следующего запроса владельца:
[верх80мм / низ50мм / переход20мм](rlmuscle-bicep-mask8050.md).
Последние контролируемые сравнения используют mask8050-02. Исторические
результаты с прежней маской89 и команды для неё отмечены отдельно.

Следующий этап по явному запросу владельца: выбранный профиль перенесён
в [полную руку с MuJoCo](rlmuscle-biceps-full-arm.md). Это заменяет прежнюю
оговорку «offlineпрофиль не перенесён в live» для текущего запуска
`view-rlmuscle-mujoco.cmd`; исходный контроль доступен флагом original.

## Текущая выбранная ветка и светлый фон — 2026-12-26

Решение владельца: **Millard пока не используем**, продолжаем отдельный
стенд `ARAP-SVD + Volume + anisoARAP`. Выбранный сохранённый контроль:
`bicep90-arap-volume-aniso-soft1e2-01`,100шагов a0/a1, локоть90deg,
ARAPk1e6/VolumeB10MPa/anisoARAPk1e8/contraction_ratio.6,1080softK100/
171hard, исходные волокна, маска8050-02: верх80мм/низ50мм/переход20мм.
Формула объёма сохраняет КАЖДЫЙ signed rest V0 с конечной compliance,
не ограничивает только максимальный объём.

Из прежних actualчастиц выполнен только новый CPUрендер:
`bicep90-aniso-current-light-01/review-02` PASSED8,531s/children0.
Пассивное состояние слева, a1 справа, общий ракурс/масштаб/свет, кости40%
opaque, непрерывные цвета mask. Светлый нейтральный фон `#f3f5f7` теперь
default этого renderer, `review_theme=dark` остаётся доступен черезindex.
Для одной пары defaultlayout side-by-side; геометрия/solver не менялись.
Первая версияreview имела подрезанный двухстрочный заголовок; исправлен
только его anchor и повторён CPUрендер, исходные отчёты сохранены.

[Текущий бицепс, пассивно/активно](../.cache/rlmuscle/bicep90-aniso-current-light-01/review-02/volume-90.png),
[кости всей руки, обратный ракурс](../.cache/rlmuscle/bicep90-aniso-current-light-01/review-02/arm-270.png),
[те же состояния с мягкими привязками](../.cache/rlmuscle/bicep90-aniso-current-light-01/review-02/with-soft-links/volume-90.png).
Actual clean90/arm270/link90 просмотрены; finalclean90 после исправления
заголовка тоже просмотрен. Nativeкопии сSHAprovenance; не было новогоFEM/UE.

Прежние метрики redfiber a1/a0-1=-12.254826%, redV=-11.943671%, bluefiber
+11.790653% подтверждены в новомcomparisonJSON. Это усреднённое локальное
растяжение, НЕ длина всего брюшка; сохранение объёма всё ещё проблема,
100шагов не объявляются равновесием или принятымteacher. Рабочая ветка
выбрана для продолжения, не как доказанно исправленный конечный материал.

Основной full-arm viewer раньше уже был anisoARAP/K100; он не переводился
на Millard. Этот показанный fixed90offlineпрофиль сVolume/8050mask не был
молча перенесён в full-arm live. НовыхUE/ML/cache/source/engine/Git изменений
нет.9существующихCPU volume/angletests иcompilePASS, всеownedjobs вышли.

## Продолжение32/64/128 до TOTAL100 — 2026-12-26

**ЗАВЕРШЕНО:** `bicep90-millard-mid100-01` PASSED1148,375s/exit0/children0,
peakGPU1428MiB. По новому запросу владельца прежний лимит10 для последних
трёх коэффициентов увеличен до СУММАРНЫХ100. На каждый a1 реально выполнено
90новых макрошагов после его исторического10: всего270новых, не300новых
и не110итоговых. k32/64/128 считались последовательно с неизменными
8050mask/90deg/ARAP-SVD1e6/VolumeB10MPa/171hard/1080softK100/QS/contacts/
MGoff/sigma300kPa/ownscale1. Физическое время MuJoCo не продвигалось.

Продолжение — из ACTUAL mid10-01 checkpoint каждого коэффициента. Проверены
source seedSHA, материалы/BC/timestep/substeps/iterations, staticfields,
activation1/actualk/step10. Все7массивов pos/pprev/vel/c_L/dP/dPw/c_restvector
восстановлены bit-exact; ordinary-vs-graph проверка полного подшага при a0/a1
теперь выполнялась на самом checkpoint, все7массивов совпали точно.
Порядок constraints реконструирован неизменным builder/config/colorcounts
и проверен всей restvector-таблицей; отдельной topology-signature constraint
в старом снимке не было — не утверждаем её независимую проверку задним числом.
Результаты измерения начинаются с11, сохраняют checkpoints25/50/100;
исходный10 скопирован byte-identical с SHA. Historical trajectory скопирована
отдельно, новые native отчёты содержат start_step10/computed_steps90/step100.

Пассивный100 не пересчитывался: actual
`bicep90-arap-volume-millard-soft1e2-01/ARAP-Volume-Millard-soft100-a0.npz`,
SHA `bda6d2544c8f5d753c6a79dff33b5c2d1d492308d389bf751e26f4f06322af31`;
старый guardPASS/settings/seed/staticfields/step100 проверены. Этот старый
расчёт не выдаётся за новый guard пассивного FEM.

| kM | Red mean fiber,10→100, a1/a0-1 | Red signed объём,10→100 | Blue mean fiber при100 | Red инверсии при100 | Последний maxpointdx, мм |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | -4.026% → -4.785% | -5.415% → -5.957% | +3.906% | 20 | 8.505 |
| 64 | -1.003% → -1.394% | -4.400% → -6.436% | -6.173% | 40 | 11.617 |
| 128 | -0.410% → -0.105% | -7.338% → -6.326% | +43.281% | 69 | 19.668 |

Mean fiber — усреднённое локальное растяжение, НЕ длина всего брюшка и НЕ
толщина. Red abs volume ratios при100 .942672/.940127/.945550; harderror0.
AllpointRMS относительно своего passive10012.719/18.966/27.864mm. Эти RMS
НЕ являются утолщением. Сильное изменение голубой экспериментальной зоны
не является подтверждением физиологической деформации сухожилия.

**100шагов не исправили форму и не дали геометрического покоя.** Кадры10
и100 похожи по общей форме, остаются изгибы/неровности переходных зон,
у128 особенно заметно смятие у нижнего крепления. Native trajectory
показывает колебания redfiber/volume в течение всего интервала, а не плавное
приближение к постоянным значениям. Last5maxpointdx8.505/24.540/22.623mm.
Это НЕ geometry-stabilized/FEM force equilibrium/принятый teacher, хотя
guardPASS и все100шагов действительно завершены. Не установлена единственная
причина колебаний (материал/численная схема/контакты/BC), не объявляем баг
самого upstreamматериала и не продолжаем автоматически до400/4000.

CPU `mid100-review-01` PASSED12,765s/children0:6finalSHA, passiveSHA,
actualk/step100, independentredfiber/J, все3resumeSHA/7fieldrestores и
per-k graphchecksPASS. Actual volume90/arm270PNG просмотрены.
CPU `mid100-duration-01` PASSED23,328s/children0:12файлов10/100 сSHA,
exactarray10==actualresumeinput, общая камера/масштаб/свет, без alignment/
smoothing/повторного FEM. Historical5/10 +actual15..100 дают ровно20native
reportpoints на коэффициент. Actual durationvolume90 и trajectoryPNG
просмотрены. Пассивные10 и100 в соответствующих колонках — настоящие
состояния своей длительности, не один подменённый снимок.

[Сравнение реальных10 и100](../.cache/rlmuscle/bicep90-millard-mid100-duration-01/volume-90.png),
[траектории и изменение вершин](../.cache/rlmuscle/bicep90-millard-mid100-duration-01/trajectory.png),
[итог100: вся рука с обратной стороны](../.cache/rlmuscle/bicep90-millard-mid100-review-01/arm-270.png).
[Метрики длительности](../.cache/rlmuscle/bicep90-millard-mid100-duration-01/duration-comparison.json),
[native/restore/SHA проверки](../.cache/rlmuscle/bicep90-millard-mid100-review-01/paired-native-check.json).

13CPUtests/compilePASS. Всеownedjobs вышли. НовыхUE/ML/cache/source/engine/
live setting/Git изменений нет; viewer STILL aniso/K100. Resume variant
принимает только total100; старые10шаговые варианты сохранены.

```powershell
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-millard-mid-continue --input .cache/rlmuscle/bicep90-mask8050-02 --frames 100 --output .cache/rlmuscle/bicep90-millard-mid100-NEXT --timeout-seconds 1800
```

## Millard 32,64,128, по10шагов — 2026-12-26

**ЗАВЕРШЕНО:** `bicep90-millard-mid10-01` PASSED156,547s/exit0/children0,
peakGPU975MiB. Три независимых a1 из SAME8050seed, fixed90deg,10макрошагов.
Только3938nativeMillard stiffness=32/64/128; ARAP-SVD1e6/VolumeB10MPa/
sigma300kPa/ownscale1/171hard/1080softK100/QS/contacts/MGoff прежние.
Per-k actualarray/otherrows exact +ordinary-vs-graph fullsubstep a0/a1
по7массивам bit-exact. Измеряемое состояние после каждой проверки сброшено
на исходный seed/pprev/vel0/c_L0. Пассивный10шаговый файл из sweep10-02
переиспользован с прежней SHA/settings/BC/staticfields проверкой, НЕ пересчитан.

| kM | Red mean fiber stretch, a1/a0-1 | Red signed объём, a1/a0-1 | Blue mean fiber stretch, a1/a0-1 | Red инверсии | RMS всех точек относительно a0, мм |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | -4.026% | -5.415% | +1.859% | 18 | 12.976 |
| 64 | -1.003% | -4.400% | -3.873% | 30 | 19.786 |
| 128 | -0.410% | -7.338% | +43.883% | 84 | 27.722 |

Mean fiber stretch — volume-weighted локальная величина вдоль исходных
волокон, НЕ длина всего брюшка или анатомического сухожилия. Blue=m.89
в нашей экспериментальной маске, не медицински размеченное сухожилие.
Red abs volume ratios .948184/.960730/.933909; harderror0. Нельзя трактовать
почти нулевое среднее укорочение при128 как хороший результат: форма
неоднородно деформируется, при128 видны смятие/острые faces у нижнего
крепления и сильное изменение концевой зоны. При32 верхняя голубая зона
также заметно изгибается. Закреплённые вершины остаются на костях.
Это оценка фактических surfacePNG, не отказ только по счётчику инверсий.

Review `mid10-review-01` PASSED11,735s/children0:6snapshotSHA/reuseSHA/
actualk/step10/staticfields/CPUredfiberJ и per-k graphchecksPASS; volume90
фактически просмотрен. Дополнительный CPU `16-128-comparison10-01/review`
PASSED14,875s/children0: прежний k16 переиспользован byte-identical,
новые32/64/128 скопированы сSHAprovenance, same seedSHA/steps/settings,
общие камера/масштаб/свет, rest/mask/pins/bones проверены. Index теперь
поддерживает `cases`filter и `review_title`; старые2/4/8 заново не рисовались.

[Общее сравнение16/32/64/128, пассивная строка сверху](../.cache/rlmuscle/bicep90-millard-16-128-comparison10-01/review/volume-90.png),
[полная рука с обратной стороны](../.cache/rlmuscle/bicep90-millard-16-128-comparison10-01/review/arm-270.png).
Оба actualPNG просмотрены.
[Native проверки и метрики новых трёх](../.cache/rlmuscle/bicep90-millard-mid10-review-01/paired-native-check.json),
[происхождение всех8снимков сравнения](../.cache/rlmuscle/bicep90-millard-16-128-comparison10-01/review/provenance.json).

Не сходимость: lastmaxpointdx8.504/9.498/18.584mm, last5max8.504/15.606/
28.866mm. Без продления до100, без новых материалов/ML/cache/UE/исходников/
live setting/Git изменений.13CPUtests/compilePASS, всеownedjobs вышли.
Mainviewer STILL aniso/K100. Ни один новый коэффициент не принят в live;
увеличение kM не дало монотонного улучшения формы или сохранения объёма.

```powershell
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-millard-mid-sweep --input .cache/rlmuscle/bicep90-mask8050-02 --frames 10 --output .cache/rlmuscle/bicep90-millard-mid10-NEXT --timeout-seconds 900
```

## Малые коэффициенты Millard: 2,4,8,16 — 2026-12-26

**ЗАВЕРШЕНО:** `bicep90-millard-small10-01` PASSED198,891s/exit0/children0,
peakGPU1004MiB. Четыре a1, по10макрошагов из одного выбранного8050seed;
менялись только3938native Millard stiffness:2/4/8/16. ARAP-SVD1e6,
VolumeB10MPa, sigma300kPa/ownscale1,171hard/1080softK100, кости90deg,
QS/10substeps*100fine, bone+closedcontacts/MGoff прежние. Другие stiffness
rows exact. Per-k whole-substep ordinary-vs-graph при a0/a1 по7массивам
bit-exact; перед каждым измерением seed/pprev/vel0/c_L0 восстановлены.

Пассивный контроль10шагов **не пересчитывался**: `common-passive-a0.npz`
из предыдущего sweep10-02 переиспользован byte-identical. SHA
`dedcee1c1258c8c1e0003a8f527d5b44e62666fa4dabdcc7b02e7e1b8a335f74`;
проверены старый guardPASS, source seedSHA, timestep/substeps/iterations/QS/MG,
материалы/softK/counts, rest/tets/bones/mask/pins/targets/fibers/core/softIDs.
Его предыдущий guard не выдаётся за новый расчёт пассивного состояния.

Изменения a1/a0-1; red —1971полностью m0ячеек, blue —753полностью m.89:

| kM | Средний fiber stretch красного брюшка | Signed объём красного брюшка | Fiber stretch голубой зоны | RMS всех точек относительно a0, мм |
| --- | ---: | ---: | ---: | ---: |
| 2 | -2.516% | -2.154% | +0.001% | 4.277 |
| 4 | -4.377% | -3.835% | +2.505% | 5.588 |
| 8 | -6.259% | -5.581% | +5.180% | 6.938 |
| 16 | -5.655% | -6.047% | +2.507% | 9.533 |

Это изменение volume-weighted локального stretch вдоль исходных волокон,
НЕ изменение длины всего брюшка/мышечно-сухожильного комплекса и НЕ толщина.
Пропорциональности kM и укорочения нет. Суммы abs(Vtet)/V0 красных:
.978680/.961997/.944598/.940482; redinversions6/8/9/13, harderror0.
В этих состояниях отмена signed объёмов мала, в отличие от предыдущих
сильно разрушенных высокихk. Сохранение объёма всё ещё неудовлетворительно.

[Четыре коэффициента, пассивная строка сверху/активная снизу](../.cache/rlmuscle/bicep90-millard-small10-review-01/volume-90.png),
[полная рука с обратной стороны](../.cache/rlmuscle/bicep90-millard-small10-review-01/arm-270.png).
Оба actual CPU-render PNG просмотрены. В этих10шаговых пробах нет
катастрофического разлёта faces, замеченного при k1e4..1e7; при16
контур/поверхность неровнее. Это не подтверждённая физиологическая калибровка,
не volume/bulge fix и не принятое равновесие. Последние maxpointdx зашаг
1.939/4.593/3.407/3.309mm; решатель ещё двигает геометрию.

Review `bicep90-millard-small10-review-01` PASSED13,843s/exit0/children0;
8snapshotSHA, reuseSHA, actualstep10/k, staticfields, independent CPUredfiber/J
и все graphchecks подтверждены.
[Проверки, SHA, дополнительные метрики](../.cache/rlmuscle/bicep90-millard-small10-review-01/paired-native-check.json).
13CPUtests/compilePASS, всеownedjobs вышли. Новых100шаговых прогонов,
UE/ML/cache/source/engine/live setting/Git изменений нет; viewer STILL aniso/K100.

Формальная оценка коэффициента в миллионах не описала практическое поведение
конечных итераций native XPBD. Эти малые коэффициенты дают полезный диапазон
для дальнейших контролей, но не устанавливают единственную причину расхождения
с формальным балансом энергий и не объявляют ошибкой саму модель Millard.

```powershell
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-millard-small-sweep --input .cache/rlmuscle/bicep90-mask8050-02 --frames 10 --output .cache/rlmuscle/bicep90-millard-small10-NEXT --timeout-seconds 900
```

## Пять коэффициентов Millard, по10шагов — 2026-12-26

**ЗАВЕРШЕНО:** `bicep90-millard-sweep10-02`, guard PASSED253,875s,
exit0/children0, peakGPU1348MiB. По запросу владельца только10макрошагов,
не100 и не до сходимости. Варианты kM1e4/1e5/1e6/3.5e6/1e7, a1.
Общий a0 при kM1 рассчитан один раз10шагов; для каждой пары сохранена его
byte-identical копия с SHA. Все a1 начинают из ОДНОГО прежнего seed,
а не из результата предыдущего коэффициента или нового a0.

Не менялись: fixed90deg/selected8050-02mask/1251v3938t/171hard/1080softK100/
ARAP-SVD1e6/VolumeB10MPa/QS/10substeps*100fine/bone+closedcontacts/MGoff.
Менялся только native `c_stiffness`3938 Millard-ячеек; sigma300kPa/ownscale1.
Остальные constraint coefficients проверены на точное равенство исходным.
Для каждого kM ordinary-vs-graph проверка полного подшага при a0/a1 дала
bit-exact совпадение всех7массивов. Измеряемые случаи после проверки
сбрасываются на исходный seed/pprev/vel0/c_L0. Harderror0 во всех10finalstates.

**Все5 активных вариантов визуально неприемлемы:** вместо корректного
сокращения/утолщения появляются звёздчатые вытянутые треугольники и
сильное смятие. Посмотрены реальные CPU-рендеры nativeчастиц:
[все5, пассивная строка сверху/активная снизу](../.cache/rlmuscle/bicep90-millard-sweep10-review-01/volume-90.png),
[рука целиком, обратный ракурс](../.cache/rlmuscle/bicep90-millard-sweep10-review-01/arm-270.png).
Во всех колонках одинаковые камера/масштаб/освещение, кости40%opaque,
continuous red/orange/teal mask, частицы не сглаживались/не корректировались.

| kM | RMS смещения от общего пассивного состояния, мм, все1251точки | Максимум, мм | Инвертированные красные ячейки из1971 | Сумма abs(Vtet)/сумма V0 красных |
| --- | ---: | ---: | ---: | ---: |
| 1e4 | 73.985 | 210.535 | 999 | 4.209 |
| 1e5 | 65.414 | 268.038 | 955 | 19.344 |
| 1e6 | 64.938 | 412.228 | 945 | 29.627 |
| 3.5e6 | 66.841 | 406.275 | 962 | 26.112 |
| 1e7 | 66.939 | 408.033 | 945 | 30.239 |

RMS — смещение, НЕ процент сокращения или утолщения. Signedобъёмы из-за
инверсий взаимно сокращаются (red signed V/V0: .011557/-.299620/.656146/
.041068/.479039); это нельзя интерпретировать как физиологическую потерю
объёма. Сумма abs объёмов тоже не объём корректного непересекающегося тела.
Оценка отклонена по фактической поверхности, не только по счётчику инверсий.

Review `bicep90-millard-sweep10-review-01` PASSED18,063s/exit0/children0;
10snapshotSHA, общая пассивная копия, staticfields/fibers/softIDs, actual
macrostep10/actualk проверены. Независимая CPU реконструкция redfiber/J
совпала с native saved-state metrics.
[Проверки, SHA и числа](../.cache/rlmuscle/bicep90-millard-sweep10-review-01/paired-native-check.json).

Формальное сравнение производных энергий из следующего раздела НЕ стало
калибровкой native XPBD: в данном режиме большие kM дают неприемлемую
геометрию уже за10шагов. Не установлено, что единственная причина — материал,
compliance/energyprojection, число итераций или контакт; не объявляем баг
upstream и не повышаем бюджет до100 автоматически. Ни один kM не выбран
для live/cache/ML; основной viewer по-прежнему anisoARAP/K100.

Первый sweep10-01 FAILED22,297s/children0 ДО расчёта вариантов из-за ошибки
НАШЕЙ новой повторной проверки: attempted capture of already captured replay.
`captured_fine` теперь сохраняет оригинальную uncapturedfine функцию и
строит проверку из неё. Это не ошибка материала, исходник RLMuscle не менялся.
13CPUtests и compilePASS. Все ownedjobs вышли, UE не запускался.

```powershell
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-millard-sweep --input .cache/rlmuscle/bicep90-mask8050-02 --frames 10 --output .cache/rlmuscle/bicep90-millard-sweep10-NEXT --timeout-seconds 900
```

## Сопоставление масштабов ARAP и Millard — 2026-12-26

CPU-аудит `scripts/analyze_rlmuscle_material_scaling.py` завершён, exit0.
[Точные числа, SHA исходного снимка и проверки](../.cache/rlmuscle/material-scaling-01/scaling.json).
Новых FEM/GPU/UE-расчётов нет; настройки viewer и исходный checkout не менялись.
Проверены actual dispatch SVD, отсутствие V0 в его compliance, наличие V0
в Millard и нормировка нашего дополнительного Volume. У всех3938 исходных
тетраэдров положительный signed V0. Кривую Millard берём непосредственно
из frozen source, как штатный `_init_millard_curves`.

ARAP-SVD — пассивная упругость; Millard — активная часть, добавленная к ней.
Активный anisoARAP — третий отдельный компонент, который заменяется Millard.
Нельзя сравнивать `k_ARAP=1e6` с `k_Millard=1` как одинаковые единицы жёсткости.
Для положительного J формальные консервативные XPBD-энергии одной ячейки:

```text
E_ARAP = 0.5*kA*sum((principal_stretch_i-1)^2)
E_Millard = kM*scaleM*V0*sigma0*a*(1-mask)*(Psi_L(lambda_f)+offset)
E_Volume = 0.5*B*abs(V0)*(J-1)^2
```

В последней пробе kA=1e6 на ячейку, kM=scaleM=1, sigma0=300kPa, B=10MPa.
Millard kM — множитель активного напряжения, не целевое укорочение;
`contraction_factor` FE-ядром не читается. При a0 активная энергия отсутствует,
а у anisoARAP остаётся сопротивление отклонению длины волокна от1.
`mask=.89` оставляет11%активного напряжения, не делает участок пассивным
и не задаёт его упругость. В частности, ARAP пока одинаков для тела и концов.

Median V0 красных1971ячеек =1.630649969e-7m³. В SI-интерпретации энергии
формальная плотность ARAP sA=kA/V0=6.1325e12Pa; по красным ячейкам
диапазон9.9488e11..4.8605e14Pa. Это НЕ измеренный биологический модуль Юнга
и НЕ утверждение, что фактическая незавершённая итерация развивает такие
напряжения: это нормировка текущих численных весов. Чем мельче ячейка,
тем больше плотность при одинаковом kA.

На общей виртуальной деформации F=diag(lambda,lambda^-0.5,lambda^-0.5),
волокно вдоль первой оси, J=1, a1/m0:

| Пробное укорочение | abs(dE_ARAP/dlambda)/abs(dE_Millard/dlambda) | kA для формального баланса при kM1, median ячейка | sA=kA/V0 |
| --- | ---: | ---: | ---: |
| 1% | 308967 | 3.236595 | 19.8485MPa |
| 5% | 1603482 | 0.623643 | 3.8245MPa |
| 10% | 3490155 | 0.286520 | 1.7571MPa |

Это производные энергий по безразмерной общей деформации, НЕ узловые силы
в N, не измерение FEM residual, не найденное равновесие закреплённого бицепса.
1/5/10% — иллюстрации, не принятые физиологические цели изометрии. Контакты,
оба крепления, мягкие связи и неоднородное поле волокон здесь не участвуют.
Нельзя автоматически назначить обратное отношение новым kM и считать
полную мышцу исправленной. В конечных итерациях влияют также обусловленность,
пороговые пропуски ограничений и порядок контактов/проекций.

Сохранение объёма — каждого signed rest V0 с конечной compliance, НЕ cap.
При F=diag(lambda,1,1) отношение E_Volume/E_ARAP=B*V0/kA составляет
1.63065e-6 для median ячейки. Поэтому надпись10MPa сама по себе не означает,
что сопротивление изменению объёма доминирует над текущим ARAP. При J=1
Volume вообще не даёт производной ВДОЛЬ выбранной объёмосохраняющей траектории.
Предыдущие короткие24шаговые bulk-пробы с остаточным V~.930 не являются
доказательством невозможности сохранения объёма и не повторялись здесь.

Согласованная нормировка для отдельного следующего опыта: выбрать единую
плотность пассивной энергии sA[Pa] и задавать `kA_t=sA*abs(V0_t)`.
Millard оставить в форме `sigma0*kM*scaleM`, Volume — через B. В малых
деформациях у такой связки mu=sA/2, K_total=B+sA/3,
nu=B/(2B+sA); sA — НЕ сам модуль Юнга. Например sA1MPa/B10MPa/kM1 дали бы
mu.5MPa/nu.4762 и median kA.163065; это пример согласованных единиц,
НЕ анатомическая калибровка и НЕ выбранная новая настройка стенда.
Одинаковая плотность сохраняет суммарную энергию при разбиении ячейки,
в отличие от одинакового kA на каждую дочернюю ячейку.

Конечными разностями проверены обе производные на всех3деформациях;
независимо проверены касательные shear/bulk-модули и инвариантность энергии
при однородном разбиении на8ячеек с объёмной нормировкой. Все проверки прошли.
Перекос формальных коэффициентов установлен; его единственная причинная
роль в слабом видимом отклике, полное равновесие и корректная форма ещё
не доказаны. Основной live остаётся anisoARAP/K100.

## Millard с текущими привязками K100 — 2026-12-26

**ЗАВЕРШЕНО:** `bicep90-arap-volume-millard-soft1e2-01` PASSED646,250s/
exit0/children0, actual100macrosteps a0/a1. Native выбран Millard k1,
1080ATTACH K100,171hard/error0, ARAP1e6/volume10MPa; graphcheck полного
подшага a0/a1 по7массивам bit-exact. Контроль anisoK100 переиспользован.
CPU-review PASSED14,859s/children0; actual cleanmask иsoft-overlay90 PNG
просмотрены. Все4snapshots byteSHAexact, geometry/mask/fibers/bones/hardIDs/
targets/core совпали exact, оба варианта actual100step, soft IDs те же1080.

Изменение a0→a1 при100шагов, K100/маска/ARAP/Volume прежние:

| Метрика | anisoARAP | Millard k1 |
| --- | ---: | ---: |
| Красные1971tets: средняя длина волокна | −12,255% | −1,113% |
| Голубые753tets: средняя длина волокна | +11,791% | −1,848% |
| Красные1971tets: signed объём | −11,944% | −1,044% |

Локальные длины — rest-volume-weighted norm(F*f0), не длина всего брюшка.
С текущим k1 выраженного активного утолщения на поверхности не видно.
Меньший объёмный дефект сопровождается намного меньшим активным откликом;
это не признание Millard более точным/непригодным материалом. Результат
согласуется с ранее обнаруженным перекосом масштабов активной энергии и
ARAP, но не изолирует единственную причину. Следующий контроль масштабов
не выполнялся. Коэффициенты нельзя механически сравнивать по их числам;
у aniso приa0 остаётся пассивное восстановление длины, у FE Millard оно
отсутствует — полный пассивный материал различается.

Стабилизация не достигнута/не подтверждена: final Millard a1 maxpointdx
1,159864мм/maxlast5=2,719975мм, passive100 maxpointdx3,261018мм. Mean red
active V/V0=0,989409, passive0,999852. Не forceequilibrium/teacher.
RMS отклонения от технических offset-целей Millard passive2,898мм/
active4,439мм (анатомической точностью не является). Native поля конечны,
hard0; все owned jobs вышли.13CPUtests/compilePASS. UE не запускался,
mainviewer не переключали на Millard, нет новых cache/ML/source/engine edits.

- [Aniso слева / Millard справа, a0 сверху / a1 снизу](../.cache/rlmuscle/bicep90-millard-vs-aniso-soft100-01/review/volume-90.png).
- [Те же состояния с показом связей](../.cache/rlmuscle/bicep90-millard-vs-aniso-soft100-01/review/with-soft-links/volume-90.png).
- [Проверка одинаковых полей/шага/SHA](../.cache/rlmuscle/bicep90-millard-vs-aniso-soft100-01/review/paired-native-check.json).

Ниже — постановка; COMPLETE выше заменяет прежний RUNNING.

По запросу владельца — внешний вид с Millard на том же90°стенде и при K100.
Профиль `bicep90-arap-volume-millard-soft1e2`: сохранены8050mask/171hard/
1080softK100/ARAP-SVD1e6/volume10MPa/QS/контакты,100шагов a0/a1. Используются
прежние Millard k1/sigma0=300kPa/ownscale1. Владелец заранее уведомлён:
это проверка этой конкретной слабой конфигурации, не доказательство
непригодности закона Millard; усиливать k одновременно с заменой закона
в этой пробе не стали. AnisoK100100step контроль уже рассчитан и переиспользуется.

Новый solve `bicep90-arap-volume-millard-soft1e2-01`; сравнение
`bicep90-millard-vs-aniso-soft100-01` готовится после окончания.
Main live viewer по-прежнему aniso/K100; новый материал туда автоматически
не переносится. У aniso приa0 остаётся пассивное восстановление длины волокна,
а в этом FE Millard активная энергия приa0 выключена: одинаковый ARAP/volume
не означает полностью одинаковый пассивный материал.

## Дополнительное ослабление мягких привязок до K100 — 2026-12-26

**ЗАВЕРШЕНО:** `bicep90-arap-volume-aniso-soft1e2-01` PASSED579,875s/
exit0/children0,100macrosteps a0/a1;1080nativeATTACH K100/171hard error0.
Геометрия/маска/волокна/кости/цели и математика материала прежние. Старые
softOFF/K1e4 controls не пересчитывались; все6review snapshots SHAexact,
одинаковые static fields/actualstep100 проверены. CPU comparison review
PASSED27,656s/children0; actual cleanmask иsoft-overlay90 PNG просмотрены.

Изменение a0→a1 при одинаковых100шагов:

| Метрика | Без soft | K10000 | K100 |
| --- | ---: | ---: | ---: |
| Красные1971tets: средняя длина волокна | −15,082% | −3,503% | −12,255% |
| Голубые753tets: средняя длина волокна | +15,791% | +3,497% | +11,791% |
| Красные1971tets: signed объём | −15,971% | −3,623% | −11,944% |

Средняя длина — rest-volume-weighted norm(F*f0), не длина всего брюшка.
K100 позволяет гораздо большее сокращение, чем K1e4, но недостаток объёма
снова выражен. RMS отклонения свободных вершин от технических offset-целей
дляK100: passive2,887мм/active8,754мм (дляK1e4 —2,541/3,637мм; без связей
28,003/38,358мм). Это НЕ критерий анатомической точности.
Last macrostep motion K100 a0=1,07983мм/a1=0,46337мм; maxlast5 active1,09456мм.
Установившаяся геометрия/force equilibrium не подтверждены, jitter/volume
не объявлены исправленными; teacher/cache/ML не приняты.

Live defaultK100 проверен в `rlmuscle-soft1e2-hold-01`: GUI guard
PASSED65,875s/children0, actual12346rows min=max100. WM Space сохранил
MuJoCo time1,25s/qpos/qvel/activation/boneframe31 exact при FEM31→36;
P fullpauseACKstep38/resume, Space возобновилphysicaltime1,416s. Actual
screenshot просмотрен; все owned jobs вышли/lock свободен.13CPUtests/compilePASS.
Материал/маска live этим коэффициентом не заменялись. Это ещё100кратное
ослабление отK1e4 и10000кратное от исходногоK1e6.

- [Без связей / K10000 / K100, passive сверху / active снизу](../.cache/rlmuscle/bicep90-soft1e2-comparison100-01/review/volume-90.png).
- [Те же состояния с показом связей](../.cache/rlmuscle/bicep90-soft1e2-comparison100-01/review/with-soft-links/volume-90.png).
- [Exact fields/SHA и отклонения от целей](../.cache/rlmuscle/bicep90-soft1e2-comparison100-01/review/paired-native-check.json).

Ниже — постановка, COMPLETE выше заменяет прежний RUNNING.

Следующий запрос владельца: ещё два порядка вниз, **K100 вместо K10000**.
Main viewer default обновлён; прошлые значения доступны через явный
`--soft-bone-stiffness`. Isolated профиль `bicep90-arap-volume-aniso-soft1e2`
считает те же100шагов a0/a1 с прежними полями/материалом/креплениями/контактами.
Контроли softOFF иK1e4 берутся из уже рассчитанных exact100step состояний;
они не пересчитываются. Новый запуск `bicep90-arap-volume-aniso-soft1e2-01`,
сравнение `bicep90-soft1e2-comparison100-01`. До окончания не делать выводов
по неполному active состоянию или считать бюджет100 равновесием.

## Возвращение мягких привязок с K1e4 — 2026-12-26

**ЗАВЕРШЕНО:** native weak100 `bicep90-arap-volume-aniso-soft1e4-01`
PASSED588,343s/exit0/children0; paired CPU-review PASSED20,297s/children0.
Реальные поверхности без наложения и с отображением softlinks просмотрены.
Исходные rest/tets/bones/mask/fibers/hardIDs/targets совпали exact у всех4
состояний;171hard error0.1080actualATTACH rows K10000 проверены послеcoloring.
Контроль без связей — byte-identical actualstep100 прежнего400-02; его
новым расчётом/новым guardPASS не объявляем.

Изменение a0→a1 при одинаковых100шагов/условиях:

| Метрика | Без soft | Soft K1e4 |
| --- | ---: | ---: |
| Красные1971tets: средняя длина волокна | −15,082% | −3,503% |
| Голубые753tets: средняя длина волокна | +15,791% | +3,497% |
| Красные1971tets: объём | −15,971% | −3,623% |

RMS отклонения1080свободных вершин от тех же авторских offset-целей:
passive28,003→2,541мм; active38,358→3,637мм (softOFF→K1e4). Это ошибка
относительно технических целей, НЕ измерение анатомической достоверности.
Даже100кратное уменьшение K заметно подавляет деформацию. Внешне брюшко
сильнее удерживается около исходной привязанной конфигурации. Полное затухание
НЕ получено: weak a0 на100 maxstep3,28699мм, a1 .84005мм/maxlast5=1,22465мм.
Материал/teacher/устойчивая геометрия не приняты. Тест сравнивает конечный
бюджет100шагов, не установившееся равновесие. Damping ratio привязок прежний.

Main viewer actual test `rlmuscle-soft1e4-hold-01` PASSED71,203s/children0:
default K передан parent→child→worker; native12346soft rows min=max=10000,
не только значение HUD. WM Space/P проверены повторно: FEM25→28 при exact
timeMuJoCo1s/qpos/qvel/activation/boneframe25; P остановилstep30, послеSpace
physics time1,083s. Actual screenshot просмотрен, own preview закрыт/lock free.
13CPUtests/compilePASS. Live-материал/маска/геометрия не менялись, GS/Volume
из этого isolated контроля не переносились в live автоматически.

- [Без связей слева / K1e4 справа, passive сверху / active снизу](../.cache/rlmuscle/bicep90-soft1e4-vs-free100-01/review/volume-90.png).
- [Те же состояния с показом связей](../.cache/rlmuscle/bicep90-soft1e4-vs-free100-01/review/with-soft-links/volume-90.png).
- [Проверка одинаковых полей и отклонения от целей](../.cache/rlmuscle/bicep90-soft1e4-vs-free100-01/review/paired-native-check.json).

Ниже — описание постановки; COMPLETE выше заменяет прежний RUNNING.

По запросу владельца восстановлены те же мягкие связи, но **K=10000 вместо
1000000**. Для изолированного бицепса профиль `bicep90-arap-volume-aniso-soft1e4`:
1080ATTACH, те же171hard обоих концов, маска8050-02/материал/контакты прежние.
K проверяется в actual native rows после coloring. Расчёт по100шагов a0/a1;
контроль softOFF взят из реальных checkpoint-step100 прежнего400-02,
byte-identical копии с SHA/actualstep provenance, без повторного solve.

На этом этапе (до следующего ослабления доK100) viewer default был
`--soft-bone-stiffness 10000`, с передачей
через parent→child→worker и отображением вHUD. Старое значение доступно
через `--soft-bone-stiffness 1000000`, полное отключение —`--no-soft-bindings`.
Worker-библиотека при отсутствии override сохраняет авторский K1e6 для
исторических controls. Live-маска/материал этим изменением не менялись.

Статус/результат проверять по `bicep90-arap-volume-aniso-soft1e4-01/summary.json`;
парное сравнение готовится в `bicep90-soft1e4-vs-free100-01` после окончания.

## Проверка до 400 шагов — 2026-12-26

### Как эти шаги соотносятся с интерактивным демо

CPU source audit по вопросу владельца: в `rlmuscle_live.worker` один цикл
делает physics.advance(cfg.delta_t≈0,04166s) → передаёт pose/activation →
один driver.step_frame → публикует результат. При текущих defaults это
10substeps×100fine на одно обновление физической позы. HumanV2 subframe_bone
по умолчаниюFalse; presubframe_pintotarget по умолчанию0, bulk-reset свободных
точек не включён. Состояние FEM между циклами сохраняется, не инициализируется
из rest заново. Следующий цикл опять продвигает MuJoCo;100macro settling
на каждую неизменную позу демо НЕ делало.

UE tick отдельно обрабатывает управление/камеру и читает последний новый
пакет из StateStream. Один macrostep НЕ равен одному UE render tick;
несколько кадров UE могут показывать одинаковое вычисленное состояние.
Если входы неизменны, FEM продолжает накапливать шаги. В момент этого аудита
Space паузил весь worker; **это уже исправлено**: теперь Space удерживает
физическую позу/активации, FEM работает, P паузит всё. См. проверенное
[новое управление](rlmuscle-experiment.md). Isometric I — отдельное
физическое ограничение сустава. Результат100heldsteps поэтому
нельзя отождествлять со100внутренними fine-итерациями/100кадрами UE.
Также старый live использует Jacobi/исходную маску/softties и без нового
muscle-volume entry; свежие GS/маска8050/softOFF/volume-пробы ещё не перенесены
в mainviewer. Убедительное утолщение к100 — визуальное наблюдение владельца,
не универсальный критерий равновесия или доказанная скорость live.

**ЗАВЕРШЕНО:** `bicep90-arap-volume-aniso-no-soft-400-02`, оба состояния
действительно прошли400макрошагов. Native guard **PASSED2001,984s/children0**,
чистое время опытов1976,031s; CPU duration-review **PASSED11,718s/children0**.
Все12checkpoints/160progress records проверены: исходная геометрия/маска/
hard IDs точные, hard error0, native buffers конечны, soft_ids0. Шесть
снимков для сравнения10/100/400 скопированы byte-identical/SHA verified.
Actual close90/full-arm270 поверхности и trajectory PNG просмотрены.
Материал, контакты, число подшагов/fine iterations не менялись.

Ниже active относительно соответствующего passive **того же шага**:

| Макрошаг | Красные волокна | Голубые волокна | Красный объём |
| --- | ---: | ---: | ---: |
| 10 | −15,105% | +6,296% | −15,672% |
| 100 | −15,082% | +15,791% | −15,971% |
| 400 | −15,152% | +17,550% | −15,105% |

Это средние локальные norm(F*f0), взвешенные rest volume, а не длина
всего брюшка/сухожилия. На400 active red V/V0=0,847709; пассивно0,998535.
Дополнительное время существенно изменило положение/контур и растяжение
концов; большая потеря объёма осталась. Неровности полностью не ушли:
для тех же1287пар красных поверхностных граней median угла нормалей
10,822°→10,602°, P95=39,152°→36,685°, число углов>45°36→30 (10→400).
Некоторая мера фасетности уменьшилась, но исправлением поверхности
или физически приемлемым материалом это не считается.

**Равновесие НЕ подтверждено:** a1 на400 max point motion0,962732мм
за последний макрошаг, max за последние5шагов1,997959мм; a0 соответственно
0,101504/0,447456мм. Средние скаляры после~150..200 меняются мало, однако
некоторые вершины продолжают двигаться с повторяющимся рисунком метрик.
Это не FEM force residual и не доказательство точного периода.400шагов
не дали устойчивой геометрии, поэтому «всё было только из-за10шагов»
результат не подтверждает. Причина остаточного смятия/колебаний ещё не
изолирована. Кеш/ML/основной viewer не менялись; все owned jobs вышли.

- [Одинаковый ракурс:10/100/400 слева направо, passive/active сверху/снизу](../.cache/rlmuscle/bicep90-arap-volume-aniso-no-soft-400-02/duration-review-01/volume-90.png).
- [Вся рука, обратный ракурс](../.cache/rlmuscle/bicep90-arap-volume-aniso-no-soft-400-02/duration-review-01/arm-270.png).
- [Траектории: волокна, объём, движение вершин](../.cache/rlmuscle/bicep90-arap-volume-aniso-no-soft-400-02/duration-review-01/trajectory.png).
- [Точные метрики10/100/400 и финальные окна движения](../.cache/rlmuscle/bicep90-arap-volume-aniso-no-soft-400-02/duration-review-01/duration-comparison.json).

Ниже сохранена история подготовки; COMPLETE выше заменяет прежний RUNNING.

По запросу владельца запущен `bicep90-arap-volume-aniso-no-soft-400-02`:
**400 макрошагов на каждое из независимых состояний a0/a1**, оба из прежнего
seed mask8050-02, без смены маски/геометрии/волокон/материала/BC/контактов.
Подшагов10, fine100,171hard обоих концов,0мягких привязок, MGoff.
Сохраняются точки/solver arrays на шагах10/25/50/100/200/400 и траектория
метрик каждые5шагов. Само достижение400 не означает сходимость.

Первый400-01 остановлен нашим строгим assertion на a0step10 при сравнении
с независимым старым запуском: max расхождение красных точек0,013126мм,
всех0,533990мм/RMS0,016564мм, hard0. В нём пробовался граф из10fine sweeps;
он исключён из новой проверки. Это не доказанная причина расхождения и
не отказ материала. Во400-02 исходный граф ONE fine sweep; проверка
actual целого подшага a0/a1 по7массивам bit-exact. Отличия независимого
повтора от старого10step сохраняются вshort-control-check как диагностика.
Основное сравнение длительности использует10/100/400 **одного** нового прогона.

Владелец закрыл своё демо, монитор ресурсов прежний. Процесс на время работы
предотвращает idle sleep системы, разрешая гашение дисплея; power plan не
меняется. Статус расчёта проверять поsummary/progress/trajectory.jsonl.
Для CPU-review после окончания подготовлен вариант `bicep90-duration-review`.

Проверка скорости/нагрузки по вопросам владельца: текущие2,48s/макрошаг
совпадают с предыдущими49,74s/20шагов shortcontrol.800шагов вдвух состояниях
требуют около33минут. У раннего отдельного Jacobi/MuscleSim/fiber4 стенда
были другие схема/BC/материал; это не равная стоимость шага. RTX3060 во время
прогона: busy100%, power≈56W при лимите170W, memoryactivity1%, SM1995MHz,
temp53..55C. Busy не равно доле использованных вычислительных блоков/FLOPS,
memoryactivity не является измеренной долей пиковой пропускной способности.
Фактические162цвета содержат70..77ограничений/цвет, в среднем72,926;
последующий dispatch разделяет их ещё по типу. При default Warp block_dim256
такое ядро умещается в одном CUDA-блоке. Это структурная причина плохого
параллелизма, но не полноценный профиль времени ядер. Оптимизацию в текущую
проверку длительности не вмешивали, параметры физики не менялись.

## Цвета перехода, неровности и масштаб сил — 2026-12-26

По замечанию владельца исправлена только визуализация маски. Старый 3D-review
делал бинарный выбор цвета по mean(tendonmask)<0,5: расчётное поле при этом
оставалось плавным, но оранжевые зоны в изображении исчезали. Теперь 2D/3D
используют общий `tendon_mask_colors`: красный m0 → оранжевый переход →
бирюзовый m0,89; полностью жёсткие ячейки синие. Цвет берётся по среднему
четырёх исходных vertex-mask значений тетраэдра, как на прежнем графике;
после деформации область не переклассифицируется. Это дискретная окраска
треугольников по исходному полю, не изменение FEM. Палитра/поля сохранены
в `surface-mask-colors.npz`, переходные оттенки проверены.

CPU review `review-mask-02` **PASSED8,531s/children0**, реальные close90
и full-arm270 изображения просмотрены. Все4native snapshot скопированы
из прежних расчётов, никакого нового FEM/GPU/UE или сглаживания.

[Обновлённое сравнение с переходными зонами](../.cache/rlmuscle/bicep90-aniso-vs-millard-no-soft-01/review-mask-02/volume-90.png).

### Неровность поверхности

Новый CPU-only `scripts/analyze_rlmuscle_bicep_balance.py` анализирует exact
четыре состояния и общий seed. Для1971красных тетраэдров/1287одинаковых
пар соседних поверхностных граней: median угла нормалей seed5,844°,
aniso a0=6,162°, a1=10,821°; P95=31,928°→39,152°. Это мера фасетности/
изменения кривизны, не тест самоконтакта и не анатомический порог.
Геометрическая неровность при активации выросла; её подчёркивает flat shading.
В паре Millard/aniso не менялись сетка/кадровая камера/контакты/маска/крепления.

Aniso a1: median локального J красных элементов0,84684, P05=0,46637,
min principal stretch median0,77835. Сжатие сильно неоднородно; средний
объём красной области теряет15,673% относительно своего a0. В красных
элементах0→13инверсий, но счётчик не заменяет оценку поверхности. Эти
признаки совместимы с локальным смятием при сильном сокращении и плохом
сохранении объёма. Не изолирована единственная причина (настройки энергии,
переходы/BC/контакт или незавершённое решение). Отсутствие замеченных складок
в старом другом стенде не доказывает, что последние 10шагов испортила
одна конкретная настройка. Это не новое загрубление геометрии.

### Может ли текущий Millard быть слишком слаб относительно ARAP?

Да, проверка текущих коэффициентов сильно поддерживает эту гипотезу.
Формальная XPBD-энергия текущего SVD:
E_A=0,5*k_A*sum((sigma_i−1)^2), k_A=1e6.
Millard: E_M=k_M*V0*sigma0*a*(1−m)*(Psi_L+offset), k_M=1,
sigma0=300kPa, с дополнительным множителем V0. ARAP1e6 не является
калиброванным модулем Юнга в Pa; прямое сравнение его числа с300kPa некорректно.
Native dispatch TETARAPSVD действительно вызывает SVD-kernel; рядом автор
пишет, что эта модель сопротивляется изменению всех principal stretches
и чрезмерно усиливает сопротивление сокращению волокон.

Для сопоставления нормировок выполнен **иллюстративный CPU-тест энергий**:
одна типичная красная ячейка (median V0), f вдоль первой оси,
F=diag(lambda,lambda^(-1/2),lambda^(-1/2)), J=1. При lambda0,99:
abs(dE_M/dlambda)/abs(dE_A/dlambda)=3,2366e-6 (около1:309000).
Для исходного aniso по его actual C=0,5*(lambda−target)^2 и alpha
соответствующая E_N=0,125*k_N*(lambda−target)^4; при a1/m0/target0,4
abs(dE_N/dlambda)/abs(dE_A/dlambda)≈679. Все три производные проверены
независимыми конечными разностями в точках0,99/0,95/0,9.

Это сравнение **производных формальных энергий по общей виртуальной
деформации**, НЕ сила в Ньютонах/реакция кости/actual FEM force residual
или доказанное равновесие всей руки. В нём нет контактов и BC. Поэтому
оно показывает большой перекос масштабов, а не даёт готовый множитель
для безусловной настройки Millard. В упругом равновесии небольшая сила
дала бы небольшую деформацию, а не обязательное отсутствие сокращения.
Подтверждать причину нужно отдельным контролем k_M при неизменных
ARAP/volume/маске/BC и проверкой сходимости. Такой новый solve не запускали.

[CPU-аудит: состояния/SHA, неровности, формулы и численные проверки](../.cache/rlmuscle/bicep90-aniso-vs-millard-no-soft-01/mechanics-audit-01/audit.json).

## Возврат к anisoARAP без мягких привязок — 2026-12-26

По запросу владельца добавлен отдельный вариант
`bicep90-arap-volume-aniso-no-soft`: **ARAP-SVD + сохранение signed V0 +
исходный anisoARAP**. Профиль Millard сохранён как контроль.

Сохранены exact seed mask8050-02, rest/tets, направления волокон, кости,
маска, цели и 171 жёсткое крепление обоих концов. Мягких ATTACH-строк0,
пружин0, поза90°, квазистатический режим, MGoff,10подшагов×100fine,
coloredGS/накопление множителей внутри подшага и те же костные контакты.
ARAP k1e6 и native volume bulk10MPa/K=bulk/abs(V0)/damping0 прежние.
Восстановлен именно исходный anisoARAP k1e8, scalar contraction_ratio0,6,
fiber_stiffness_scale1. Активная цель s*=1−0,6*a*(1−m), а не Millard;
при a1 цель красного0,4, голубого m0,89 —0,934. Достижение цели не
гарантируется. Даже при a0 anisoARAP удерживает длину волокна около rest1;
в предыдущем FE Millard активная энергия при a0 отсутствовала. Поэтому
одинаковые ARAP/volume не означают полностью одинаковую пассивную механику.

Native `bicep90-arap-volume-aniso-no-soft-02` **PASSED73,016s/children0**:
по10шагов независимых a0/a1 из одного seed, actual3938ARAP+3938volume+
3938aniso,0ATTACH,171hard/error0; K*V0 и активные параметры проверены.
Replay полного подшага a0/a1 по7массивам bit-exact. Первый01 остановлен
ошибочным нашим assertion до опытов: ratio проверялся в c_restdir,
тогда как native kernel получает его scalar-аргументом. Во02 исправлена
проверка, авторский solver не менялся.

Сравнение с уже рассчитанным Millard-no-soft02: одинаковые source seed SHA,
rest/tets/кости/маска/волокна/hard IDs/targets/core/soft_ids проверены exact.
Ниже средние norm(F*f0), взвешенные по исходному объёму, и signed объём,
изменение a1 относительно соответствующего a0 после10шагов:

| Область/метрика | Millard | anisoARAP |
| --- | ---: | ---: |
| Красные1971tets: длина вдоль волокон | −0,988% | −15,105% |
| Голубые753tets: длина вдоль волокон | −4,787% | +6,298% |
| Красные1971tets: объём | −1,892% | −15,673% |
| Прежний core749: длина вдоль волокон | −0,839% | −16,493% |
| Прежний core749: объём | −1,449% | −17,269% |

Core активный signed V/V0=0,826957, сумма абсолютных объёмов/V0=0,827377:
потеря объёма не объясняется только отрицательными знаками инверсий.
На реальных поверхностях aniso даёт заметно более короткое брюшко и
растянутые концы, но поверхность неровная и объём сохранён плохо.
Это короткая проба, НЕ установившееся равновесие/принятый материал/teacher.
Наличие ограничения V−V0 не означает, что оно уже выполнено при конечной
compliance/конфликте ограничений/этом числе шагов. Причина остатка не изолирована.

CPU paired review **PASSED8,547s/children0**, actual close90/full-arm270 PNG
просмотрены, общая ортографическая камера/масштаб, кости opacity0,4,
без выравнивания/сглаживания/нового FEM. Compile/9CPUtests PASS. UE не запускался.

- [Millard слева / aniso справа; a0 сверху / a1 снизу](../.cache/rlmuscle/bicep90-aniso-vs-millard-no-soft-01/review/volume-90.png).
- [Вся рука, обратный ракурс](../.cache/rlmuscle/bicep90-aniso-vs-millard-no-soft-01/review/arm-270.png).
- [Парный аудит исходных массивов и метрики зон](../.cache/rlmuscle/bicep90-aniso-vs-millard-no-soft-01/paired-native-check.json).

```powershell
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-arap-volume-aniso-no-soft --input .cache/rlmuscle/bicep90-mask8050-02 --frames 10 --output .cache/rlmuscle/bicep90-arap-volume-aniso-no-soft-NEXT --timeout-seconds 300
```

## Временное отключение мягких привязок — 2026-12-26

По запросу владельца текущий отдельный стенд использует профиль
`bicep90-arap-volume-millard-no-soft`. Мягкие привязки брюшка полностью
отключены: `belly_attach.enable=False`, а не только нулевая жёсткость.
Исходный builder при enable=True оставляет строки ATTACH даже при K=0;
первая проверка `no-soft-01` остановилась на нашем assertion до опытов a0/a1.
Повторная проверка `no-soft-02` требует фактического отсутствия этих строк.

Сохранены 171 исходное жёсткое крепление обоих концов, маска **mask8050-02**,
поза 90°, ARAP-SVD k1e6, сохранение каждого signed V0 с bulk10MPa,
Millard k1/sigma0=300kPa и контакты с костями. Нижний конец не освобождали.
Старый профиль с мягкими привязками остаётся отдельным контролем;
основной интерактивный viewer не менялся. В новых снимках сохраняются
реальные `soft_ids`, поэтому пустой список не рисуется как 1080 связей.

```powershell
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-arap-volume-millard-no-soft --input .cache/rlmuscle/bicep90-mask8050-02 --frames 10 --output .cache/rlmuscle/bicep90-arap-volume-millard-no-soft-NEXT --timeout-seconds 300
```

Это короткая проба по 10 шагов a0/a1, без требования сходимости. Прежние
результаты с привязками использовали **mask89**, поэтому сравнение с ними
не изолирует влияние одних только мягких привязок.

`bicep90-arap-volume-millard-no-soft-02`: guard **PASSED77,187s**, exit0,
children0; native ATTACH rows0/soft_ids0/hard171. Проверка полного подшага
с CUDA replay a0/a1 по семи массивам — bit-exact. Оба состояния имеют
исходные hard IDs/targets, hard error0. CPU review **PASSED5,344s**, children0;
просмотрены реальные close/full-arm PNG. Кости opacity0,4, мягких линий нет.

В центральных прежних 749 тетраэдрах V/V0 пассивно0,999438, активно0,984958;
среднее растяжение волокон активно/пассивно0,991609. Для всей мышцы активно
V/V0=0,971921. На изображении заметно изменение положения и контура брюшка,
но выраженного выпячивания нет. Это не доказательство сходимости или
исправления поведения материала; 59 инверсий остаются диагностикой.
Предыдущая выбранная маска02 впервые использована в новом native расчёте.

- [Бицепс: a0 сверху, a1 снизу](../.cache/rlmuscle/bicep90-arap-volume-millard-no-soft-02/review/volume-90.png).
- [Вся рука с прозрачными костями](../.cache/rlmuscle/bicep90-arap-volume-millard-no-soft-02/review/arm-90.png).
- [Настройки и фактическое число привязок](../.cache/rlmuscle/bicep90-arap-volume-millard-no-soft-02/material-settings.json).

### Почему голубые участки укоротились

CPU-аудит тех же сохранённых a0/a1, без нового FEM/UE:
[blue-zone-audit.json](../.cache/rlmuscle/bicep90-arap-volume-millard-no-soft-02/blue-zone-audit.json).
Отобраны тетраэдры, все четыре вершины которых имеют m0,89 (753),
без жёстких синих концов. Объёмно-взвешенное среднее norm(F*f0)
снизилось относительно пассивного состояния на4,787%; верхние628 — на4,467%,
нижние125 — на6,219%. Это локальная метрика волокон, не длина всего
сухожилия и не процент уменьшения высоты на картинке. Положительные J
в обоих состояниях дают сходный знак изменения (вся голубая зона−4,799%).
Местами элементы растягиваются: распределение неоднородно.

В текущем native Millard acti=a*(1-tendonmask), поэтому m0,89 при a1
оставляет эффективную активацию0,11 (НЕ целевое укорочение11%). Маска
не задаёт отдельный пассивный сухожильный материал или его модуль:
ARAP-SVD k1e6 и закон сохранения V0 применяются ко всем тетраэдрам.
Голубая зона была размечена как кандидат на растяжимый участок, но
собственное активное напряжение в ней не выключено и отдельная
сухожильная упругость не калибровалась. Две фиксированные костные
опоры сами по себе не обеспечивают ожидаемого распределения деформации
между зонами в трёхмерной сетке с изгибом/поворотами/контактами.

Средний signed V/V0 голубых элементов меняется0,950836→0,816976,
число инверсий7→37. Это не нормальное принятие сухожильного поведения.
Ни остаточная активация, ни объёмные дефекты пока не изолированы как
единственная причина: всего10шагов, без стабилизации/force residual.
Для будущего пассивного контроля нужно отдельно занулить активный вклад
в выбранных голубых элементах с прежними171hard; простое повышение
vertex-mask до1 при перестроении рига включит дополнительную фиксацию
из-за порога m>0,9. Такой контроль в этой проверке НЕ запускался.

### Красное брюшко: форма и длина — разные наблюдения

Владелец отметил, что красная часть выглядит растянувшейся. Дополнительный
CPU-аудит тех же частиц `red-shape-audit.json`/`red-points-overlay.png`
не запускал FEM и не менял позу/масштаб/геометрию. Сопоставлены одинаковые
604 вершины m0 и фиксированные группы вершин на границах m0/перехода.
Размах красных вершин на одной оси кадра226,433→225,352мм; расстояние
между 3D-центрами верхней/нижней границ210,389→207,157мм. Локальная
объёмно-взвешенная метрика norm(F*f0) всех1971m0-тетраэдров меняется
0,998624→0,988761 (−0,988% относительно a0). Ни один из этих показателей
не является измеренной анатомической длиной всего брюшка.

Заметного общего удлинения эти меры не подтверждают; заметного сокращения
и выпячивания также нет. На наложении видны перемещение/переориентация и
перестройка контура. Часть красных элементов локально растягивается; среднее
сокращение не исключает этого. Пользовательское замечание о неверной форме
сохраняет силу. Причина слабого активного ответа всё ещё не изолирована;
остаточная активация голубых концов сама по себе её не объясняет.10шагов
не доказывают равновесия или противоположного направления активной силы.

[Точки: серые a0 / оранжевые a1, без подгонки](../.cache/rlmuscle/bicep90-arap-volume-millard-no-soft-02/red-points-overlay.png).

## Интерпретация stiffness: уточнение сравнения со свободным тестом

Проверены реальный `author-bicep-complete-02/config-a1.json`, dispatch и
инициализация scales в musclesim.py. В свободном опыте kMillard1e4 и
kARAP1e10; в последнем закреплённом ARAP+Volume+Millard — соответственно1
и1e6. ОБА уменьшены в1e4раз. Их числовое отношение1e-6 одинаковое.
Предыдущее выделение только Millard1vs1e4 было неполным объяснением отклика.

`fiber_stiffness_scale=1e4` в старом bicep.json относится к другим fiber
веткам. Millard читает СОБСТВЕННЫЙ `millard_stiffness_scale`, default1;
в проверенном конфиге отдельного override нет. В текущем MultiGridSim scale
также1. Не умножать старый kMillard1e4 ещё раз на fiber_stiffness_scale1e4.

В kernel: k_eff=kMillard*millard_stiffness_scale;
XPBD compliance за подшаг alphaM=1/(k_eff*V0*dt²).
ARAP-SVD: alphaA=1/(kARAP*dt²), отдельного множителя V0 здесь нет.
Сами constraints и градиенты имеют разные масштабы: у Millard
C=sqrt(2*sigma0*a_eff*(Psi+offset)), у ARAP C=norm(singular_values(F)-1).
Поэтому ни отношение1e-6, ни отношение compliances сами по себе не дают
отношения сил или деформаций.

В стандартной энергетической интерпретации XPBD вес активной энергии
E_M=k_eff*V0*sigma0*a_eff*(Psi+offset); для ARAP-SVD
E_A=.5*kARAP*sum((sigma_i-1)^2). sigma0=300000Pa — масштаб активного
напряжения, k_eff — дополнительный вес; peak активного напряжения формально
масштабируется k_eff, это не просто число итераций. kARAP не является
калиброванным модулем Юнга вPa, его нормировка другая и зависит от сетки.

При одинаковых геометрии/V0/sigma0 и сопоставимых неинвертированных ARAP
энергиях совместное масштабирование kM/kA сохраняет их относительные веса,
но меняет абсолютные compliances относительно массы/dt. В конечном расчёте
существенны также volume, граничные условия, шаги/подшаги, damping и
сброс/накопление множителей. Прежний свободный опыт Jacobi/reset с86proximal
pins/distalFREE и новый GS/accumulation с171both-end pins/1080softK1e6
не являются парным контролем изменения одного stiffness. Нельзя объяснять
разницу форм только kMillard или только этим номинальным отношением.

## Дополнительный контроль ARAP + Volume + Millard

По следующему запросу владельца добавлен `bicep90-arap-volume-millard`.
`bicep90-arap-volume-millard-01` PASSED96,531s/children0, solve65,166s.
Тот же seed90°/mask89/171hard/1080softK1e6/contacts,10шагов a0/a1,
coloredGS + накопление внутри подшага + настоящие stopped hard DOFs.
ARAP-SVD k1e6, native signed V0 preservation с bulk10MPa,
`K_tet=bulk/abs(V0)`, damping0; Millard stiffness1/sigma0=300kPa прежние.
Выбор bulk10MPa соответствует порядку lambda предыдущего SNH, но формы
энергий и shear-калибровка не эквивалентны. Это не биомеханическая калибровка.

В actual native table подтверждены3938ARAP-SVD,3938VOLUME,3938MILLARD,
1080ATTACH; SNH отсутствует. Объёмная жёсткость обновлена и в raw records,
и после цветовой перестановки проверено `K_tet*abs(V0)=bulk`.
Цветов163. Fine-only graph снова проверен на полном реальном подшаге при
a0/a1 по7полям — exact. Ничего не включено в default viewer.

Центральные749элементов, a1: V/V0=0,998898, средняя локальная abs(J-1)=0,010041,
J0,5796..1,2603,0инверсий. Fiber a1/passive=1,000559: сокращения центра
по этой метрике не получено (малое увеличение0,056%). Во всей мышце V/V0
0,996184 и58инверсий; средний объём не подтверждает качественную поверхность
у концов. Результат не принят; сходимость не проверялась.

По сравнению с прежним SNH+Millard на том же цикле: локальная средняя ошибка
центра снизилась2,05%→1,00%, но локальные сжатия остаются существенными,
а общий счётчик инверсий вырос36→58. Нельзя объявить объём/мышцу исправленными.

[Сопоставимые поверхности двух вариантов](../.cache/rlmuscle/bicep90-millard-passive-comparison-01/review/volume-90.png),
[числа](../.cache/rlmuscle/bicep90-millard-passive-comparison-01/review/comparison.json).
CPU review PASSED3,250s; surface90 фактически просмотрен. Копии старого
SNH-состояния byte-identical, с SHA/provenance; новый SNH не пересчитывался.
Камера/масштаб общие, shape edits отсутствуют. Compile/9CPUtests PASS.

Эта связка совпадает с классами компонентов свободного fiber4, но НЕ с его
всеми параметрами: там polar tetarap k1e10, volume с постоянным K1e10,
Millard k1e4 и отдельный scale из cfg, дистальный конец свободен.
Здесь SVD ARAP, V0-нормированный bulk, kMillard1, оба конца закреплены.
Переносить его23%сокращения или визуальный эффект в эту постановку нельзя.

```powershell
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-arap-volume-millard --input .cache/rlmuscle/bicep90-mask89-01 --frames 10 --output .cache/rlmuscle/bicep90-arap-volume-millard-NEXT --timeout-seconds 300
```

2026-12-26. Запрос владельца: разобрать длину/сокращение/активацию Millard
и попробовать SNH с прежними исправлениями. Новые испытания без UE.
Исходный checkout и материал основного viewer не менялись.

## Что действительно делает FE Millard

Проверены `constraint/builder.py:create_tet_fiber_millard_constraint`,
`solve_kernels.py:solve_tetfibermillard_kernel`, `_init_millard_curves` и dispatch.
Это конкретная реализация из4958a494a2b0, не вся модель Millard из OpenSim.

- Локальная относительная длина `lambda=norm(F*f0)`, f0 — нормированное среднее
  исходных направлений четырёх вершин. `F=Ds*inverse(Dm)` вычисляется из частиц.
  В исходной геометрии lambda1; нормированная кривая силы имеет максимум около1.
  Отдельная оптимальная длина брюшка в сантиметрах в этом FE-ядре не задаётся.
- Эффективная активация `a_eff=a*(1-tendonmask_tet)`.
- Активное напряжение следует `sigma0*a_eff*f_L(lambda)`, используется
  интеграл этой кривой: `C=sqrt(2*sigma0*a_eff*(Psi_L+offset))`.
  Жёсткость и масштаб Millard дополнительно входят в XPBD-compliance.
- Нет предписанного процента сокращения и цели `1-r*a`, как у anisoARAP.
  Длина получается в балансе активного материала, пассивной ткани и BC.
- `contraction_factor` сохраняется builder в restdir[1], но текущий FE Millard
  читает только restdir[0]=sigma0. Менять contraction_factor ради изменения
  сокращения в этой ветке бесполезно.
- Переданная кривая passive f_PE в ядре не используется. Force–velocity не
  используется. Отдельной модели податливого сухожилия в этом ядре нет.
  Диссипация XPBD не эквивалентна физиологической силе–скорости.
- При sigma0=300000Pa, a1, lambda1 чистое брюшко m0 даёт300kPa;
  m=.89 даёт33kPa, а не пассивную зону. Физическая активация не усиливалась.

[График исходной кривой и действия маски](../.cache/rlmuscle/bicep90-snh-comparison-01/review/millard-force-length.png).
CPU-проверка производной интеграла кривой против f_L прошла.

## Исправления и общий протокол

Каждый опыт стартует из того же `bicep90-mask89-01/a0.npz` с точной проверкой
rest/tets/171hard IDs и исходной маски. Поза90° задаётся через существующую
MuJoCo-регистрацию; физическое время MuJoCo не движется, активации прямые0/1.
Геометрия1251v/3938t,1080мягких костных связей K1e6, костные контакты прежние.
MG/межмышечные связи выключены. По10макрошагов на a0 и a1 из общего seed,
10подшагов ×100fine iterations. pprev=p и vel0 восстановлены одинаково.
Это короткий контроль, не поиск сходимости или силового равновесия.

Для SNH из исходника извлечена отдельная копия функции; единственная замена
в формуле: `C_D=norm(F)` вместо `norm(F)-sqrt(3)`, при прежнем
`C_H=J-(1+mu/lam)`. Исходник не редактируется; SHA и замена сохранены.
SNH mu=10000Pa, lambda=10000000Pa — диагностические параметры, не
анатомическая калибровка и не эквивалент прежнего числового ARAP k1e6.

Во ВСЕХ трёх новых профилях:

1. Native colored Gauss–Seidel с109цветами, без совместных записей в вершину
   внутри цвета; множители сохраняются между fine-итерациями и сбрасываются
   только в начале подшага.
2. После перестановки строк по цветам цели ATTACH загружаются через явную
   карту vertex→constraint. Проверено, что поля материала не перезаписываются.
3. Исходные171hard вершины отмечены stopped в fine-solver, то есть действительно
   имеют нулевую обратную массу в знаменателях ограничений. Членство и целевые
   координаты не менялись. В прежнем viewer они перезаписывались в цели после
   итерации; это отдельное изменение реализации BC, его нельзя скрывать.

Поэтому сравнение со старым Jacobi/reset-per-iteration viewer — НЕ однофакторный
тест материала. Новый ARAP-контроль использует те же GS/накопление/кинематику,
что и новый SNH: внутри этой тройки численный цикл одинаков.

## Проверки до расчёта

Каждый worker проверил исправленный SNH на свободных элементах1см и10см:
после100итераций J≈1, максимальное смещение около0,000008мм; проверка прошла.

Для ускорения захвачена ОДНА fine-итерация, без pre/post и без MuJoCo/обновления
коллайдеров. Проверено100fine-итераций + полный pre/post одного подшага
на реальной позе90°, с её seed и маской, для a0 и a1. Во всех трёх профилях
direct/captured совпали точно по pos/pprev/vel/c_L/dP/dPw/c_restvector.
Это проверка только текущей фиксированной постановки, не разрешение переносить
graph на другие позы или движение без нового контроля. Ранее проваленный120°
graph не используется. Источники частиц при review не менялись.

## Три завершённых профиля

| Каталог | Материал | Guard |
| --- | --- | --- |
| bicep90-snh-smoke-01 | SNH + прежний anisoARAP k1e8, ratio0.6 | PASSED50,844s, children0 |
| bicep90-snh-millard-01 | SNH + Millard stiffness1, sigma0=300kPa | PASSED48,750s, children0 |
| bicep90-arap-accumulated-01 | ARAP-SVD k1e6 + прежний anisoARAP | PASSED48,750s, children0 |

В Millard взята штатная builder-жёсткость1, не искусственно увеличенное10000
из свободного fiber4-стенда. Это ещё одно существенное различие с тем тестом.
Переносить его23%сокращения сюда нельзя.

Метрики одного и того же центрального набора749тетраэдров при a1:

| Профиль | V/V0 | Средняя локальная abs(J-1) | Fiber a1/passive | Инверсии центр / вся мышца |
| --- | ---: | ---: | ---: | ---: |
| ARAP + aniso, накопление | 0,969877 | 0,101979 | 0,969813 | 1 /81 |
| Исправленный SNH + aniso | 0,952381 | 0,530624 | 1,009611 | 47 /111 |
| Исправленный SNH + Millard | 0,998096 | 0,020542 | 0,998992 | 0 /36 |

Hard error0 во всех случаях. В пассивном центре J≈1; устойчивый покой
простого элемента воспроизводится. Но среднее V≈1 НЕ означает локальное
сохранение объёма: у активного SNH+Millard центральные J от0,289 до1,671,
хотя средний объём изменился всего на0,19%. У SNH+aniso локальные деформации
значительно хуже; на поверхности видна смятость. Эти результаты отвергаем
как готовый материал или teacher. Ни один профиль не принят для cache/ML.

Millard в этой калибровке даёт около0,1%изменения среднего stretch центра и
практически незаметное сокращение. Более спокойная поверхность не доказывает
правильного сокращения/выпячивания. Сильные K1e6 soft ties и физическая
калибровка активного/пассивного материала остаются отдельными вопросами.

## Кадры и повторение

- [Все три: a0 сверху, a1 снизу](../.cache/rlmuscle/bicep90-snh-comparison-01/review/volume-90.png).
- [Обратный ракурс](../.cache/rlmuscle/bicep90-snh-comparison-01/review/volume-270.png).
- [Общие метрики](../.cache/rlmuscle/bicep90-snh-comparison-01/review/comparison.json).
- [Происхождение всех снимков и SHA](../.cache/rlmuscle/bicep90-snh-comparison-01/review/provenance.json).

Совмещённый CPU review PASSED3,234s. Surface90 и график кривых фактически
просмотрены. Исходные снимки скопированы byte-identical; камера и масштаб общие.
Не выполнялись подгонка формы, скейл отдельных состояний или повторный FEM.
Проверки compile и9CPU volume/angle tests прошли. Собственных GPU/UE задач нет.

```powershell
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-snh --input .cache/rlmuscle/bicep90-mask89-01 --frames 10 --output .cache/rlmuscle/bicep90-snh-NEXT --timeout-seconds 300
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-snh-millard --input .cache/rlmuscle/bicep90-mask89-01 --frames 10 --output .cache/rlmuscle/bicep90-snh-millard-NEXT --timeout-seconds 300
.venv/Scripts/python.exe scripts/run_rlmuscle_experiment.py --case study --variant bicep90-arap-accumulated --input .cache/rlmuscle/bicep90-mask89-01 --frames 10 --output .cache/rlmuscle/bicep90-arap-accumulated-NEXT --timeout-seconds 300
```
