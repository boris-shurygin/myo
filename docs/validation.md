# Проверки проекта

## Контроль перед Git checkpoint — 2026-12-26

Профильные `tests/test_emil*.py` и `tests/test_rlmuscle*.py`:51passed22.21s,
CPU, pytestbasetemp внутриworkspace `.cache/pytest-git-checkpoint-01`.
ASTparse всех147новых/изменённыхPythonфайлов PASS. Git whitespacecheck
исходников PASS; patchfiles исключены, поскольку их обязательные context
строки содержат исходные tab/blank строки. Бинарные данные/thirdpartyassets/
`.cache/` не добавлялись; профильные GPU/UE проверки записаны ниже.

## Бицепс в полной руке — ЗАВЕРШЕНО, 2026-12-26

ExactoriginalID1251v/3938t/171hard→14463v/41607t/2117hard,8050mask/BIC-only
nativeVolume10MPa/softK100/ARP1e6/aniso1e8. Остальные cellmasks unchanged,
компоненты disjoint/FEMdensity совпадает; GS+within-substepL GLOBAL явно.
Native8steps PASSED65.719s/children0/transfer0/hard0. LiveGUI01 исометрия
24.391°, actuala.000437→1, jointdrift.0000159°, BICsurfaceRMS6.776mm,
но guardFAILED220.875s наOURcameraR expectation afterzoom; исправлено.
LiveGUI02 PASSED254.375s/children0, WMcamera/Space/P/physicalkeys/I/X/Z/4→1
PASS. Displayrole override иVertexColoroutput исправлены; prepare02
PASSED21.25s, previousVertexColorConnectedFalse→connectedTrue. Nativeпара
без новогоFEM воспроизведена correctedshader/light/front: replay02
PASSED23.359s/children0, sourceSHA/exactrender0cm/cameraWM; actual bothPNG
VIEWED. Replay01 CLIfailed beforeengine, corrected --test-replay validation.
17CPUtests/compilePASS/allownedjobsEXITED/lockFREE. cmddefaultnewprofile,
originalcontrol retained. Not realtime (5.8..6.5s/tissueupdate), notteacher/
volume or largeROM fix. [Состав, доказательства и команды](rlmuscle-biceps-full-arm.md).

## Возврат к anisoARAP и светлый показ — ЗАВЕРШЕНО, 2026-12-26

OwnerdeferredMillard, selected fixed90 ARAP1e6+Volume10MPa+aniso1e8ratio.6,
8050mask/softK100/171hard/100steps. Actualoldstates reused, noFEM/UE.
aniso-current-light-01/review-02 PASSED8,531s/children0: lightdefault
#f3f5f7/darktext/side-by-sidea0a1, samecamera perpair,40%opaque bones,
continuousmask; cleanandsoftoverlay. SavedSHAprovenance/metrics agree:
redfiber−12.254826%,redV−11.943671%,bluefiber+11.790653% (notwholelength).
Actual finalclean90 +priorarm270/link90 VIEWED; correctedclippedtitleanchor.
No volume/equilibrium/teacher acceptance; 9tests/compilePASS/alljobsEXITED.
Full-armlive staysaniso/K100, offlineVolume+mask notpromoted silently.
[Текущая ветка и изображения](rlmuscle-bicep-snh-millard.md).

## Millard32/64/128 до TOTAL100 — ЗАВЕРШЕНО, 2026-12-26

mid100-01 PASSED1148,375s/exit0/children0/peakGPU1428MiB. На каждыйk
10historical+90NEW=100total, всего270new. SAME8050/90deg/ARAP1e6/Volume10MPa/
171hard/1080softK100/QS/contacts/MGoff/sigma300kPa/scale1. Actual10checkpoint
7arrays restoredexact; fullsubstepgraph a0/a1 ATcheckpoint bitexact,
static/settings/seed/SHA checked. Passive100 reused actual MillardK1 olda0,
SHA/oldguard/settings verified, не новыйpassiveFEM. Finalredfiber
−4.785/−1.394/−.105%,redV−5.957/−6.436/−6.326%,hard0. Lastmaxdx8.505/
11.617/19.668mm; неgeometrystable/forceequilibrium/teacher.
Finalreview PASSED12,765s/children0,6SHAs/actualk100/CPUfiberJ/resumechecks;
durationreview PASSED23,328s/children0,12SHAs/10==resumeinput/samecamera/
native20reportpoints percase. Actual finalvolume90/arm270/durationvolume90/
trajectoryPNG VIEWED: folds/volumeproblem сохраняются, особенно128.
13tests/compilePASS/allownedjobsEXITED. No furtherFEM/UE/ML/source/engine/
live setting/Git changes; vieweraniso/K100 unchanged.
[Снимки, продолжение и ограничения](rlmuscle-bicep-snh-millard.md).

## Millard32/64/128,10шагов — ЗАВЕРШЕНО, 2026-12-26

mid10-01 PASSED156,547s/children0/peakGPU975MiB. SAME8050seed/90deg/
ARAP1e6/Volume10MPa/171hard/1080softK100/QS/contacts/MGoff/sigma300kPa/
scale1, onlynativek32/64/128. Perk otherrows exact +fullsubstepgraph a0/a1
7arrays bitexact. Passive10 reused SHA/settings/BC checked. Redfiber
−4.026/−1.003/−.410%,redV−5.415/−4.400/−7.338%;bluefiber+1.859/−3.873/
+43.883%; hard0. Midreview PASSED11,735s/children0,6SHAs/actualk/step10/
CPUredfiberJ verified. Paired16-128review PASSED14,875s/children0,old16
andnew3 byteSHAcopied, samecamera/staticfields; actualvolume90+arm270PNG
VIEWED.128 has visible distal folds/endzone deformation. Lastpointdx
8.504/9.498/18.584mm: NOT converged/teacher, no monotonicimprovement.
13tests/compilePASS/allownedjobsEXITED. Liveaniso/K100 unchanged, UEнет.
[Снимки и параметры](rlmuscle-bicep-snh-millard.md).

## Millard k2/4/8/16,10шагов — ЗАВЕРШЕНО, 2026-12-26

small10-01 PASSED198,891s/children0/peakGPU1004MiB,4independent a1 fromsame
8050seed. Nativek/unchangedotherrows, whole-substepgraph a0/a1 7arrays exact.
Commonpassive10 reused fromsweep10-02: SHA/seed/settings/timestep/BC/static
fields/oldguard checked, НЕ новый passiveFEM. Остальные параметры прежние.
Redfiber a1/a0-1 −2.516/−4.377/−6.259/−5.655%, redV−2.154/−3.835/−5.581/
−6.047%; harderror0. Reviewsmall10-review-01 PASSED13,843s/children0,
8SHAs+reuseSHA/actualk10/staticfields/CPUfiberJ PASS. Actualvolume90/arm270
PNG VIEWED: нет high-k катастрофическихfaces,16неровнее, volumeissueостаётся.
Последний maxstepdx1.939/4.593/3.407/3.309mm: неconverged/acceptedteacher.
13tests/compilePASS/allownedjobsEXITED. Liveaniso/K100 unchanged, UEнет.
[Снимки и параметры](rlmuscle-bicep-snh-millard.md).

## Пять kMillard при10шагах — ЗАВЕРШЕНО, 2026-12-26

`bicep90-millard-sweep10-02` PASSED253,875s/exit0/children0, peakGPU1348MiB.
k1e4/1e5/1e6/3.5e6/1e7, fixed90/8050mask/171hard/1080softK100/ARAP1e6/
Volume10MPa/QS прежние. Общий passive10once+5active10each SAMEseed;
никаких100шагов. Nativecoefficients/unchangedotherrows и whole-substep
graph a0/a1 exact дляКАЖДОГОk. ReviewPASSED18,063s/children0,10snapshotSHA/
samepassiveSHA/staticfields/actualk/step10/fiberJCPUcheckPASS. Actual
volume90/arm270PNG просмотрены: ВСЕ5 дают сильное смятие/вытянутые faces,
неприняты. Redinversions945..999, pointRMS64.9..74.0mm/harderror0;
signedvolume cancellation нельзя трактовать как физиологическое сокращение.
Начальная попытка01 failed OUR nestedcapture BEFOREcases/children0;
fixedretainedoriginalfine, frozenRLMcheckout unchanged.13tests/compilePASS.
Всеownedjobs exited, UE не запускался; live STILL aniso/K100, cache/MLнет.
[Снимки и полные результаты](rlmuscle-bicep-snh-millard.md).

## Нормировки ARAP/Millard — CPU-аудит, 2026-12-26

`analyze_rlmuscle_material_scaling.py --output .cache/rlmuscle/material-scaling-01`
exit0; SHA actual current Millard-soft100a1 и настроек записаны.3938restV0>0,
1971redtet; kA1e6 безV0 против Millardk1*V0*sigma300kPa. Для medianredV0
1.63065e-7m³ формальный sA6.1325e12Pa; abs(dEA/dlambda)/abs(dEM/dlambda)
при J1/укорочении1%=308967. Проверки конечных разностей3точки, shear/bulk
и volume-weighted subdivision PASS. Это энергии/нормировки, не Newtonforce/
native residual/изометрическое равновесие; причинность полного стенда
не доказана. Обоснована диагностическая нормировка kA_t=sA*abs(V0_t),
но новые настройки НЕ применялись. FEM/GPU/UE не запускались.
[Подробности и точные результаты](rlmuscle-bicep-snh-millard.md).

## Millard при мягких привязках K100 — ЗАВЕРШЕНО, 2026-12-26

[Параметры, снимки, ограничение вывода](rlmuscle-bicep-snh-millard.md).
Native Millard-soft1e2-01 PASSED646,250s/children0, actual100steps a0/a1,
kMillard1/sigma300kPa/1080ATTACH K100/171hard error0. Остальные поля/ARAP/
volume прежние; native active stiffness range1..1, граф полного подшага
по7массивам exact. AnisoK100100step контроль переиспользован/без resimulation.
Review PASSED14,859s/children0,4stateSHA иstaticfields exact; actual cleanmask
иsoft-overlay90 PNG просмотрены. Redfiber−1,113%/redvolume−1,044%, bluefiber
−1,848%; a1maxmotion1,159864мм/maxlast5=2,719975мм. Небольшой отклик приk1,
не общий приговор Millard и не equilibrium/teacher/качество объёма.13CPUtests/
compilePASS. All ownedjobs exit0/children0. UE/live model/source/engine,
cache/ML/публикация не изменялись.

## Ещё два порядка мягче: K100 — ЗАВЕРШЕНО, 2026-12-26

[Параметры, снимки и сравнение3вариантов](rlmuscle-bicep-snh-millard.md).
Native soft1e2-01 PASSED579,875s/children0,100steps a0/a1,1080ATTACH actualK100,
171hard/error0, exact поля geometry/mask/fibers/bones/targets. КонтролиsoftOFF
иK1e4 взяты из прежних100step snapshots; не пересчитаны.6review SHAexact.
CPU review PASSED27,656s/children0, actual cleanmask/soft-overlay90 PNG viewed.
Redfiber−12,255%/redvolume−11,944%,bluefiber+11,791% (a1 vs a0). Ни steady
geometry, ни forceequilibrium/teacher не объявлены достигнутыми.
Main defaultK100 propagated иПРОВЕРЕН вactual12346native rows min=max100:
GUI soft1e2-hold01 PASSED65,875s/children0, WM Space/P/clockresume PASS;
actual screenshot viewed.13CPUtests/compilePASS, все ownedjobs exit0/children0,
viewerlock свободен. Source/engine/live material/mask не менялись, cache/ML/
публикация не запускались.

## Возвращены мягкие привязки K1e4 — ЗАВЕРШЕНО, 2026-12-26

[Параметры/результаты/фотографии](rlmuscle-bicep-snh-millard.md).
Native isolated weak100 PASSED588,343s/children0,1080actualATTACH K10000,
171hard/error0,100steps a0/a1; geometry/mask/fibers/bones/targets exact.
КонтрольsoftOFF actual100checkpoints прежнего400-02 переиспользован SHAexact,
не пересчитан/без новогоguardclaim. Paired review PASSED20,297s/children0,
actual masked surfaces иsoft-overlay PNG просмотрены. Redfiber−15,082→−3,503%,
redvolume−15,971→−3,623% (softOFF→K1e4),bluefiber+15,791→+3,497%.
Колебания/потеря объёма не объявлены исправленными; не equilibrium/teacher.
Live defaultK10000 передан через3процесса иПРОВЕРЕН вactual12346rows,
min=max10000. GUI weak-hold01 PASSED71,203s/children0, WM Space/P/clockhold
иresume passed; actual screenshot просмотрен.13CPUtests/compilePASS.
У всех3ownedjobs exit0/children0, viewerlock свободен. Source/engine,
геометрия иliveматериал не менялись, cache/ML/publish не запускались.

## Движение удержано, ткани продолжают считать — 2026-12-26

[Управление и проверка](rlmuscle-experiment.md). Space теперь motion_paused,
P полная пауза; старый JSON paused сохраняет full-pause смысл. Нет остановки
по отсутствию клавиш. Отдельный boneframe counter не растёт во время удержания.
13CPUtests PASS (4новых: раздельные часы, initial/fullpause, resume без catchup,
повторная релаксация sourceframe). Actual guarded UE62,609s PASS/exit0/children0:
WM Space удержал MuJoCo time/qpos/qvel/activation exact при FEM27→31; P ACK
на32/новых шагов нет, P продолжил FEM с тем жеphysicaltime, Space возобновил
физику1,083→1,208s. Snapshotmeshreadback0cm/bonereadback0cm/activationerror0.
Actual screenshot просмотрен, own preview закрыт/lock свободен. Нет изменения
исходного RLMuscle solver, материала/геометрии/привязок или новых cache/ML.

## 400 шагов без мягких привязок — ЗАВЕРШЕНО, 2026-12-26

[Протокол/изображения/результаты](rlmuscle-bicep-snh-millard.md).
Native aniso-no-soft400-02 PASSED2001,984s/children0, оба a0/a1 actual400;
CPU duration-review PASSED11,718s/children0.12checkpoints/160records и6review
SHA проверены, finite/hard0/0soft, exact исходные rest/tets/mask/hardIDs.
Реальные close90/fullarm270/trajectory PNG просмотрены. Redfiber a1/a0
−15,105%→−15,152%, blue+6,296%→+17,550%, redvolume−15,672%→−15,105%
(10→400). На400 средние скаляры почти не меняются, но a1 maxmotionlaststep
0,962732мм/maxlast5=1,997959мм; a0 .101504/.447456мм. НЕ геометрическая
сходимость/не FEM force equilibrium/не accepted teacher. Некоторая фасетность
уменьшилась (P95 normals39,152→36,685°), дефект объёма/движение остались.
Гипотеза «только мало шагов» недостаточна. UE/cache/ML/mainviewer не менялись.

## Переходные цвета и CPU-аудит механики — 2026-12-26

[Новая палитра/проверки/пределы вывода](rlmuscle-bicep-snh-millard.md).
3D больше не отсекает цвета порогом m0,5: общая с2D continuous red-orange-teal
палитра по исходной маске, полностью hardcells синие. Render-only guard
review-mask02 PASSED8,531s/children0; close90/fullarm270 actual PNG просмотрены.
Четыре native snapshot переиспользованы без FEM/сглаживания/изменения геометрии.
CPU `analyze_rlmuscle_bicep_balance.py` PASS: same geometry/IDs, continuous
цвета проверены, finite differences трёх material derivatives в3точках PASS.
Красная поверхность aniso median adjacent-normal-angle6,162°→10,821°:
неровность геометрическая, причинная настройка не изолирована. Виртуальная
volume-preserving деформация1%: formal abs(dEM/dlambda)/abs(dEA/dlambda)
3,2366e-6, сильная поддержка гипотезы слишком слабого kMillard1 относительно
ARAP-SVD1e6; НЕ actual FEM force residual/силы вN/равновесие и НЕ рецепт k.
Новый GPU solve/UE/ML не запускался.

## ARAP + Volume + исходный anisoARAP, без мягких привязок — 2026-12-26

[Протокол/параметры/реальные изображения](rlmuscle-bicep-snh-millard.md).
Native aniso-no-soft02 guard PASSED73,016s/children0,10шагов a0/a1,
mask8050-02/171hard/error0/0ATTACH. ARAP1e6/volume10MPa прежние;
aniso1e8/ratio0,6/scale1 проверены в фактическом native состоянии.
Whole-substep graph a0/a1 по7массивам bit-exact; paired массивы геометрии,
маски/волокон/костей/hard IDs/целей/seedSHA совпали с Millard-no-soft02.
01 упал только на нашем неверном parameter assertion до опытов;
scalar ratio проверялся как c_restdir. Проверка исправлена, source неизменён.
CPU paired review PASSED8,547s/children0, close90 и wholearm270 просмотрены.
Pure-red fiber a1/a0−1:−15,105%, blue:+6,298%, redvolume:−15,673%.
Заметное сокращение есть, но объём/поверхность не приняты. Не сходимость.
9CPUtests/compilePASS, UE/main viewer не менялись, все owned jobs вышли.

## Временное отключение мягких привязок — 2026-12-26

[Текущий отдельный профиль и результаты](rlmuscle-bicep-snh-millard.md).
`bicep90-arap-volume-millard-no-soft-02`: native guard PASSED77,187s/children0,
по10шагов a0/a1 на точной выбранной mask8050-02. ATTACH rows0/soft_ids0;
171hard обоих концов/геометрия/цели сохранены. ARAP1e6/volume10MPa/Millardk1.
Первый01 остановлен нашим assertion: K0 при enable=True оставлял строки;
во02 явное enable=False и фактическое отсутствие строк проверены.
Graph full-substep a0/a1 по7массивам bit-exact. CPU review PASSED5,344s,
оба actual close/full-arm90 PNG просмотрены: костная opacity0,4, мягких линий0.
Core active/passive fiber0,991609; выраженного выпячивания пока нет.
Не сходимость/не accepted teacher; нет парного mask02 softON контроля.
Compile5scripts/9CPUtests PASS. UE/main viewer/source checkout не менялись.

## Выбранная mask02, кости и мягкие привязки — 2026-12-26

Владелец выбрал именно mask8050-02 по приложенному PNG; это заменяет наш03.
[Текущая маска, изображения и точное происхождение связей](rlmuscle-bicep-mask8050.md).
CPU renders показывают7534right-arm bonefaces с opacity0,4 и1080реальных
ATTACH K1e6 от вершины к сохранённой offset-цели. Точные пары вNPZ,1080линий,
171hard исключены. Selected mask/geometry SHA прежние, FEM/UE не запускались.
Actual softbindings/close/wholearm PNG просмотрены. 3D helper также проверен
на исторических snapshots: guard PASS8,547s/children0, arm90 просмотрен.
Generator default теперь rest, material-controls default02; compile/9testsPASS.

## Новая маска 80/50мм +20мм — 2026-12-26

[Определение длин, изображение и текущий профиль](rlmuscle-bicep-mask8050.md).
CPU-only `mask8050-03`: размеры в passive90° вдоль оси плеча; m0,89,
переход20мм к0, остальное красное.171hard/все geometry fields сохранены.
476red vertices вместо прежних242центральных;749benchmark IDs прежние.
Точный seed readback/rigid-transform invariance/zone bounds PASS;
изображение просмотрено. Material-controls default обновлён, старые команды
получили явный mask89 input. Новый FEM/UE ещё не запускался. Compile/9CPUtestsPASS.

## ARAP + Volume + Millard — 2026-12-26

[Дополнительный контроль и параметры](rlmuscle-bicep-snh-millard.md).
Native PASSED96,531s/children0;10шагов a0/a1, fixed90°, mask89, тот жеGS/BC.
ARAP1e6 + volume bulk10MPa + Millardk1. Actual constraints/K calibration
после coloring163 проверены; graph whole-substep a0/a1 по7полям exact.
Core V0,998898/localerr1,004%/0bad, но fiber a1/passive1,000559: заметного
сокращения нет. Всего58инверсий. Не принят teacher/исправление поверхности.
CPU paired review3,250s, actual surface90 просмотрен, SNH snapshots reusedSHA.
Compile/9CPUtestsPASS; UE/default viewer/source checkout не менялись.

## Исправленный SNH и Millard на бицепсе — 2026-12-26

[Исходные формулы, полный протокол, результаты и изображения](rlmuscle-bicep-snh-millard.md).
Три10шаговых профиля PASSED50,844/48,750/48,750s, children0; UE не запускался.
SNH balanced+GS accumulation rest fixtures PASS, real90deg a0/a1 fine graph
bit-exact с обычным whole-substep по7полям. Сохранены маска/геометрия/крепления;
hard вершины теперь stopped в fine-проекциях — отдельное изменение реализации BC.
SNH+aniso даёт смятость и47core инверсий, локальную ошибку объёма53,1%.
SNH+Millard среднее V0,9981, но локальная ошибка2,05%/J0,289..1,671 и слабое
сокращение0,1%; всего36инверсий. Не принят teacher/материал/сходимость.
ARAP-контроль с тем жеGS тоже имеет локальные дефекты. CPU review PASS3,234s,
surface90/curve PNG просмотрены; derivative curve check/compile/9CPUtests PASS.

## Объём бицепса при неизменной маске — 2026-12-26

[Протокол, результаты и подготовленный следующий контроль](rlmuscle-bicep-volume.md).
`bicep90-volume-01` PASSED109,703s/children0: объём OFF/1MPa/100MPa ×a0/a1,
по80шагов, одинаковый passive seed, угол90°, mask89, исходный активный закон.
V/V0 центра active0,834316/0,893933/0,894435; увеличение жёсткости в100раз
почти не помогает. Не сходимость и не принятое сохранение объёма.
CPU review PASSED3,484s, volume90 PNG просмотрен. 4CPU tests/compile PASSED.
Подготовлен split4-volume контроль, но `split-01` остановлен guard по
commit_reserve12,594s до результатов; собственные процессы вышли.
UE/исходный checkout/default viewer не менялись, защитные пороги сохранены.

## Расширение зон tendonmask=0,89 на 80 мм — 2026-12-26

[Протокол, изображения и результаты](rlmuscle-bicep-mask89.md).
Native `bicep90-mask89-01` PASSED73,453s/children0; UE не запускался.
Кости90°, исходные1251v/3938t/171hard, материал/привязки/контакты сохранены.
80шагов на активацию; сходимость не запрашивалась. Контроль с исходной маской
и новая маска стартовали из совершенно одинакового пассивного состояния.
CPU review-subsets PASSED2,188s, маски/поверхности/наложение точек просмотрены.
749общих центральных элементов: fiber a1/passive0,847635→0,834894,
volume0,846358→0,834509. 2267общих элементов будущего плато: fiber0,899365→1,008089.
Растяжение добавленных зон появилось, выраженное выпячивание не получено;
центральный объём продолжает уменьшаться. Это короткая проба, не равновесие.
Проверены неизменность pins/геометрии/костей, точность native-маски, общий
passive, реконструкция исходной fiber-метрики; scripts compile PASSED.

## Размеры и цветная геометрия областей бицепса

CPU-анализ bicep90-regions02: [изображения, размеры и анатомическое сравнение](rlmuscle-bicep-regions.md).
Native/FEM/UE не запускались, исходный NPZ SHA неизменен. Классифицированы
все3938тетраэдров. Наружные грани окрашены по владельцу, показан точный
плоский разрез; крупные виды концов в одинаковом масштабе. Оба PNG просмотрены.
Face/edge connectivity, наружная граница двух тетраэдров и аналитическая
площадь сечения PASSED; script compile PASSED.
ВерхA/ВерхB/Низ: размахи69,4/78,3/46,8mm; жёсткая часть19,9/32,0/20,8mm;
переход52,5/56,7/30,4mm. Это перекрывающиеся проекционные интервалы, не длины
анатомических сухожилий. Брюшко по маске272,3mm. Медицинское соответствие
границ маски не установлено, отдельный внутренний апоневроз не верифицирован.

## Кости90° + один бицепс, короткий расчёт и UE-вьювер

[Протокол, управление и кадры](rlmuscle-bicep90-stand.md).
Native bicep90-stand01 PASSED74,406s/children0;1251v/3938t/171hard.
Измеренный внутренний угол90,000000°, native q90,027998°;80шагов/активацию,
без запроса сходимости. Геометрия/волокна/mask/hard pins исходные. Hard/activation
errors0. Сохранились19/13инверсий passive/active, качество ткани не принято.
Из431тетраэдра высокой tendonmask380полностьюhard. Средний a1/passive
fiberstretch брюшка−14,04%, объём−14,06%: проблема выпячивания остаётся.

UE saved-state replay preview02 PASSED107,157s/children0, точные a0/.5/1 без
интерполяции/повторного FEM, native render readback0cm. Реальные PNG passive,
active, active-back просмотрены. WM-клавиши камеры/X/Z/B/Space/Esc проверены;
H скрывает маркеры. Preview01 отклонён из-за нашей ошибки центра replay,
исправлено без изменения native-частиц. Все owned UE завершены, lock свободен.
10CPU tests PASSED (5независимых тестов углов+5критерия), новые скрипты compile.
Команда пользовательского запуска: `.\view-bicep90.cmd`.

## 120°: все четыре варианта и наложение точек — 2026-12-20

suite04 COMPLETE: все4 по4000,0стабилизированных. Active MG off/on guard
PASSED/children0; автоматический полный review PASSED. GPU solver завершён.
Active BIC volume ratios0,887849/0,901909, fiber stretch0,893117/0,909786;
window10,020/22,872mm. Не равновесие и не принятый teacher.

По запросу владельца review пишет overlay-activation/mg/all в трёх
ортографических проекциях. Общие bones/rest/tets/hard IDs проверены,
использованы одинаковые индексы BIC surface, без fit/rescale/correction.
Сами точки/basis сохранены в NPZ, условия в JSON.
review-overlays-02 guard PASSED14,859s/children0; activation PNG просмотрен.
RMS passive-active7,928mm(noMG)/6,984mm(MG). Новый FEM не запускался.
Ссылки на изображения — в [протоколе](rlmuscle-held120-equilibrium.md).

## 120°: предел 4000 и просмотр сохранённых состояний — 2026-12-20

По запросу владельца новый предел — 4000 вместо 40000; текущая suite04.
suite03 остановлена по запросу на16233: guard PASSED, children0.
Повторно использованы настоящие checkpoint-step04000 пассивных MG off/on
из suite02/03. Проверены seed SHA, rest/tets/bones/hard IDs, конечность
координат и сохранение hard positions. Копии побайтные, SHA и исходные настройки
записаны; переносу не приписан новый успешный расчёт/guard.

CPU review-passive-4000 PASSED9,609s/children0: arm90, biceps90/270 просмотрены,
одинаковые камера/масштаб/свет. Два пассивных состояния НЕ сошлись:
window14,119/27,785mm при допуске0,02; BIC surface RMS между ними1,419mm.
Это сохранённые частицы, не UE screenshots/teacher. Active MG off/on идут
последовательно с новым пределом; проверять suite04/suite.json и guard.
См. [протокол и изображения](rlmuscle-held120-equilibrium.md).

## Восстановление удержания120° — 2026-12-20

suite02 STOPPED_BY_GUARD, mg0a0 last9800/checkpoint9500 verified SHA+finite.
Window10.3706мм, не сошёлся; native3923s, guardwall20173s. nvidia-smi timeout
с отрицательным remainingtime; Kernel-Power42 подтверждает System Idle sleep.
Старых процессов нет; это мониторный stop, не принятая/отклонённая геометрия.
Три остальных не считались. Возобновлена suite03: MG1a0/MG0a1/MG1a1 затем
MG0a0 с9500, те же физика/criterion/40000totalcap. MG1a0 at100 пока НЕ stable,
window27.1086мм/coarse157bad, actualpose120/activationerror0.
SYSTEM_REQUIRED на время очереди, display sleep допускается, планпитания
не меняется; guardlimits те же. Review не объявляет чистый speedup для
прерванной пары. Five convergence tests+compilepassed. Все результаты пока
промежуточные; актуальный статус в held120-suite-03/suite.json.

## Удержание120° с MG/без, активация0/1 — запущено 2026-12-20

Идёт `held120-suite-02`; это **ещё не завершённый результат**.
[Постановка, контрольные точки и команды](rlmuscle-held120-equilibrium.md).
Четыре SERIAL native профиля с общим seed02, фиксированными костями/активацией,
одинаковыми fine/материалом/креплениями/всеми3контактами. Limit40000macrosteps
на вариант, прежний GeometryStop100×3, движение ВСЕХ точек и BIC scalar spans.
Нет UE/heuristic advance/нового cache/ML. Force equilibrium не доказано.
Seed02 ordinary ramp PASSED73.329s/children0. Graph acceleration исключён:
контрольна120 разошёлся5.318мм, причина не установлена. Нельзя использовать
прошедшую только rest проверку для этого опыта. Upstream/engine не правились.
На шаге300первого mg0a0 motion5.40мм/window10.65мм, vel0/hard0, окна не пройдены.
389bad/BIC36 — диагностика, не причина остановки. Не сокращать cap без указания.
Проверять suite.json, progress.json, guard summary и liveness; по завершении
автоматический CPU review должен сформировать настоящие финальные сравнения.

## RLMuscle MG и настоящий ML Deformer — 2026-12-20

Подробности, команды и ограничения: [MG → кеш → ML](rlmuscle-multigrid-cache.md).
`mg-cache-off-02/on-01`: 90 одинаковых native шагов, fixed pose1,
активации0/.5/1, fine14463v/41607t, hard2117, softK1e6. Построен
проверенный affine restriction для frozen3102v/6729t cage; та же поправка
теперь ставится live worker при `--multigrid`. Fine geometry/material unchanged.
Медианы шага130.98/146.93мс; максимум инверсий3/1, последние1/0.
Не измерено время до одинакового допуска; ни ускорения, ни равновесия не заявляем.
Saved BIC front/back plots ACTUALLY viewed, без коррекции поверхности.

Native UE cache10733v/21378tri ×90frames импортирован после настоящего
FBX roundtrip (USD skeletal lacks SourceGeometryParts). Coordinates/weights/
triangles exact, imported IDs bijective, ML ground truth error≤0.004312мм.
`rlmuscle-cache-interop-12` PASSED56.532s/children0: реальный training sampler
1bone/1curve/10733v/90frames, bone input variation0, activation error4.77e-7,
delta error0.004314мм. Затем настоящий Train(true),200iterations, NeuralMorph
GLOBAL8+mean=9morph targets; saved IsTrained=True, NumCurves1/Vertices10733.
Checkpoint настоящих weights/.nmn/input/output сохранён. Диагностическое
обучение из переходного кеша, НЕ production teacher, не готовая ML-рука.
Ошибки НОВОГО импортёра (FName вместо CurveName struct, последний NextSample)
исправлены; прежний MuJoCo→Warp activation transfer не менялся.
Закрытие toolkit и отложенный quit устранили AV immediate shutdown.

`live-mujoco-mg-smoke-01` PASSED26.516s/children0,8real live steps, MG on,
all3contacts/2225springs, activation/bone error0, finite stream. Последний
35bad/minJ-5.346 — интеграция, не visible acceptance. Нового UE viewer не
запускали для этого smoke. 7 CPU tests passed (boundary + convergence),
5 scripts py_compile passed. Исходный RLM checkout и engine не менялись.

Повтор с чистого импорта `rlmuscle-cache-final-fbx-01` →
`rlmuscle-cache-final-01` PASSED54.188s/exit0/children0, без reuse ML.
SHA5checkpoint files verified; фактические optimizer inputs90×7 и outputs
90×32199 **точно** совпадают с native sampler, включая activation curve.
Все UE закрыты, viewer lock free. Финальный отчёт/команды в ссылке выше.

## Ориентация и видимая выпуклость — 2026-12-19

`bulge-shape-audit-01` CPU-only saved QS12300/dynamic40000. Best rigid
alignment belly14.764° без масштаба. Native projected width P05–P95
47.0107/51.4880мм, aligned dynamic47.0389мм. Mean radius относительно
собственной PCA-оси21.4050/21.8367мм (~2%); aligned shape RMS2.970мм,
локальные отличия остаются. Глобальный поворот усиливал видимую выпуклость.
Два actual native/aligned renders открыты. det1/orthogonality/все tet volumes
инвариантны под преобразованием; исходные частицы не менялись. Analysis-only
aligned copy не является новым физическим ригом/teacher. GPU/UE не запускали.
Подробности и команда в [разборе активаций](rlmuscle-activation-regression.md).

## Критерий остановки и40000cap — 2026-12-19

Новый diagnostic runner `rlmuscle_equilibrium.py`: все1251вершина авторского
fiber4, a1/Millard/проксимальные86pins/50substeps, MGoff. Не меняет upstream
или viewer. Каждые100шагов: maxstep≤.01мм, max excursion всей сотни состояний
≤.02мм, volume/fiber spans≤1e-4, maxspeed≤.1мм/с, harderror≤.0001мм;
3последовательных прохода, минимум500шагов, cap40000TOTAL. Это геометрический
допуск, force_equilibrium_verified=false.5CPU тестов PASSED, compile прошёл.

`author-bicep-quasi-converge-01` PASSED130.094с/children0, geometric stop12300
(8300новых+4000восстановленных). Source SHA/material/rest/tets/pins сверены.
Final axial ratio.765038 (−23.50%), V/V0.816856,9bad диагностически. Последнее
окно maxstep.007538мм/excursion.007462мм, scalarspans~2.2e-6, harderror0.
Convergence plot открыт. Teacher/анатомическая форма не приняты автоматически.
Парный `author-bicep-dynamic-converge-01` завершён541.375с/children0: остановка
по лимиту40000, критерий НЕ пройден (0успешных окон). Последнее: stepdx.118982мм,
windowexcursion2.610024мм, maxspeed8.26015мм/с. Axial.750461, V/V0.789665,
16bad диагностически. Это продолжающееся движение, не другое доказанное
статическое равновесие. Материал/pins/a1/criteria/MGoff одинаковые.
Сверены48300реальных computed rows/a1, hardpoints точны, оба finite/jobs0.
Paired final front/back native PNG и dynamic convergence plot открыты.
5CPU tests повторно passed. Все owned расчёты завершены, UE не запускали.

## Уточнение сходимости и physical tendon telemetry — 2026-12-19

Read-only saved trajectory audit: author dynamic400/QS400/QS4000 axial ratios
.750046/.913465/.770293. Ранее25%vs9% описывали равный бюджет400шагов,
а не подтверждённые равновесия. QS4000 уже даёт22.97%укорочения. Dynamic400
maxspeed5.918мм/с; QS vel0 навязано, FEM force residual не измерена.
Подробности и следующий reciprocal warm-start контроль в
[разборе активаций](rlmuscle-activation-regression.md).

CPU-only `isometric-equilibrium-audit-01`: при60° physical BIC tendon extension
11.016/6.648мм компенсирует fiber shortening, native path change<0.000025мм.
Это1DSeriesElastic, не валидация видимых тканей. В physical snapshot добавлены
длины пути/волокна/сухожилия, strain и1Dсиловая невязка. Все6каналов PASSED:
lengthsum error<1e-8м, force residual<1e-3Н; compile прошёл. GPU/UE не запускали.

## Активация до/после MuJoCo: одинаковые входы — 2026-12-19

[История изменений и методика A/B](rlmuscle-activation-regression.md).
Последний до-MuJoCo запуск201031 уже имел softK1e6,2225m2m и inter contact.
MuJoCo заменил источник позы и управление: X задаёт effort ceiling, а не
непосредственный a1. Материал/fibers/mass/hardpins/100fine×10substeps прежние.
Старый frame200 соответствует примерно93.75°, не200°.

`activation-regression-01` PASSED165.125с/children0, без UE.18состояний a0/1/
passive repeat при source40/fitted40 +2physical input controls. Direct BIC1
и actual physical activation~1 дают ТОЧНО одинаковое native per-tet поле,
maxerror0; поверхность совпадает RMS0.00438/0.01915мм. Передачи1→.08 НЕТ.
Наблюдавшиеся.08 были самой физической активацией при effort ceiling1.

Source40: bone-only/inter/closed a0→1 surface RMS7.8065/7.8040/7.8039мм,
active/passive volume89.6316/89.6338/89.6395%. Следовательно потеря объёма
воспроизводится без динамического управления MuJoCo. При выключенных soft
ATTACH RMS12.8034мм, volume85.5310%: сильнее деформация, хуже сохранение объёма.
Default не менялся. Fitted hinge44.1969° vs source40: boneRMS2.129мм/max3.645мм,
active BIC surfaceRMS0.118мм; реакция7.8038мм/volume89.6385% почти та же.
Все active BIC controls с soft ties имеют0inversions, harderror0. Это не
полная tissue acceptance и не доказательство сходимости за24QSsteps.
График native particles просмотрен, сохранены raw states; новых UE не запускали.
Compile3scripts и post-readback assertions поля/hard ошибок прошли.

## Контакт у локтя и сравнение активаций — 2026-12-19

Повторная жалоба владельца относится к реальному дефекту поверхности. Аудит
`live-elbow-audit-02/03` использует синхронные сохранённые state.bin/physics
пользовательской сессии `rlmuscle-20261219-215424`, последний угол123.344°.
Это близкая поза, не точное состояние кадра124.5° из сообщения. Три исходных
длинных кости замкнуты, boundary/nonmanifold edges0. У2117hard targets нет
проникновений глубже1мм в rest/user123/deep141; maxdepth соответственно
0.030/0.043/0.094мм. На1487видимых hard vertices ошибка следования1.49e-8м.
При этом13FREE surface vertices провалены:1humerus3.710мм и12radius до10.023мм.
Все13пропускает closest-normal sign объединённого скелета, отдельные замкнутые
кости определяют их правильно. Это ограничение выбранного примера контакта,
не доказательство неправильной авторской разметки креплений.

Новый отдельный contact adapter в Warp использует три исходных замкнутых кости,
native winding queries, hard invMass0, gap0.01мм; ни pins, ни rest geometry,
ни волокна/масса не изменены. `closed-bone-fixture-02` PASSED:64прохода с ранним
выходом устраняют free penetration>0.1мм, harderror0;16проходов оставляют одну
точку глубиной0.227мм. Исходный whole collider за10проходов эти13точек не исправляет.
Fixture01/02 одинаково проходят; первый FEM `live-elbow-closed-01` остановлен
из-за НАШЕГО Warp codegen (динамическая loop bool), до расчёта. Исправлен bool(False).

`live-elbow-closed-02` PASSED82.25с/children0: реальный native QS FEM,
170шагов плавного сгибания до123.344° +36удержания, a1. Free surface vertices
внутри костей глубже0.1мм0/maxdepth0, harderror0. Сохранены held-particles.npz.
408inverted/minJ−77.726 остаются диагностикой; визуальное качество/teacher не
приняты. Проверка вершин не доказывает отсутствия пересечений граней.

Активация реально подключена (исходный fixed60° probe ниже), но утолщение
страдает от потери объёма. Дополнительные same-state24step trials:
`live-activation-volume-01` scalarK1e10 a1fiber.89072/V.89323;
`live-activation-bulk-01` bulk1MPa a1fiber.89080/V.89355;
`live-activation-bulk-static-01` тот же bulk без damping a0fiber.99566/V.99504,
a.5 .94492/.96237, a1 .89725/.92975, displacementRMS7.279мм. NativeK проверен:
9.484e11…1.094e16, ни один biceps cell не попадает под native gradient cutoff.
Вывод об ошибке cutoff не подтверждён. Ни один материал не включён в default.

Добавлен I изометрический стенд: отключаемый joint equality в настоящем
MuJoCo держит текущий угол, X/Z или [/] задают BIC excitation, затем применяется
исходная delay/activation модель. Положение костей не перезаписывается.
CPU fixture60°/2с/a1: drift0.0000357°, reaction−14.278Nm.

`closed-bone-isometric-01` PASSED287.484с/children0. Использована одна живая
UE/FEM сессия; исходное автоматическое ожидание125° заменено командами того же
стенда на удержание фактически достигнутых121.117° (не изменение qpos).
30QSшагов расслабления и40напряжения: BIC~0→1, drift0.0000384°, displacement
RMS7.853мм/max14.331мм. Native procedural readback0см, physical probes
1.86544e-5см. Реальные клавиши I/X/Z/I проверены, также камера, arrows и4/1.
Открыты все4PNG: elbow-relaxed/active, biceps-relaxed/active. Разница формы
видна слабо; ожидаемый выраженный bulging не получен. У локтя остаются острые
выступы/складки даже при reported free depth0. Поэтому визуальное качество
не принято, исправление контакта не объявлено исправлением всей поверхности.
Сохранены surfaces+physics для обеих активаций без необходимости нового FEM.
Новый контакт увеличил solve до~420…780мс в этих кадрах (~1…2states/s), upload
~230мс, на паузе60FPS; это не realtime. Для следующей автоматической проверки
предусмотрено удержание достигнутого угла>=118°, а не точное достижение125°;
её конечный бюджет600с. Пользовательский запуск по-прежнему без таймера.
Lock свободен. Stream pytest1passed; py_compile/scoped whitespace прошли.

## Перенос существующего MyoArm по пропорциям — 2026-12-19

После уточнения владельца принят перенос исходного `data/myoarm/model.xml`,
а не генерация новых physical paths по RLMuscle footprints. Актуальная
[методика V3](rlmuscle-myoarm-transfer.md). V1/V2 оставлены отдельными controls;
источник неправильной проводки V1 — наше упрощение/новый цилиндр, проверенный
только22…94°. Source XML не изменён. V3 сохраняет490sites и43узла существующих
spatial paths, полное дерево ссылок и исходную контактную пару.

Масштабы плеча/предплечья/кисти1.080262528/1.192626843/1.006598184.
Ориентиры плечо/локоть/запястье совпадают с ошибкой<1e-6м; размер кисти
17.5036см. Формы костей и поза отдельных пальцев различаются; это не полный
персонализированный анатомический fit. Ось сустава явно подогнана под RLM;
одновременно совместить различные carrying angles одним поворотом нельзя.
Сохранены исходные массы; forearm+hand1.783386кг, инерции*s².

`myoarm-transfer-check-04` PASSED:291native poses15…160°, все шесть плеч имеют
правильные знаки, central-difference против native tendon Jacobian maxerror
1.16062e-10м. Source spatial graph структурно идентичен. Цели60/100/130/60
после9с каждая:60.00281/99.84668/126.58172/60.06511°. Upper joint range∞,
native actuators0. Тестовые40Nm без мышечной модели (ТОЛЬКО fixture): contact
ON ограничивает максимум155.908°, reaction−78.5868Nm; contact OFF333.096°.
Это доказывает native contact response, не анатомическую калибровку stiffness.
Обычная эвристика при цели160° достигает max142.620°/0contacts: в этой пробе
раньше ограничивают мышечная сила/пассивные свойства/fatigue, не contact.

`myoarm-transfer-live-01` PASSED45actual worker steps без UE, физические
активации/native collider/native guide errors0, конечные stream positions.
`myoarm-transfer-materials-01` PASSED: добавлен синий материал физических костей.
view01 с полным массивом58тыс.physical vertices остановлен диагностически;
для rigid bones применены два component transforms. view02 поймал ошибку
НАШЕГО нового пересчёта center: scene center уже в UE-axis order. Исправлен
перевод в source перед формулой поворота. Это не ошибка прежнего target frame
transport. Native04 проверил все физические точки на291позе:
rigid overlay maxerror1.30261e-5см.

`myoarm-transfer-view-03` PASSED127.734с, normal exit/children0. Реальные
WM camera A/W/Q/R, Up/Down +5°/−5°, X/Z effort,4/1 и pause. Native procedural
tissue/bone readback0см, actual world-transform physical probes5.7531e-6см.
Все4PNG открыты: physics-overlay/muscles около116°, physics-deep около138.6°,
muscles-deep141.21° при цели160°/aBIC.785. На большом сгибе есть небольшой
выступ ткани снизу локтя;499inverted остаются диагностикой, teacher не принят.
Режим4 показывает синие реальные MyoArm bones и original tendon paths через
ghost RLM anatomy. Движение при непрерывных Python uploads остаётся медленным:
~3–4renderFPS в просмотренных moving frames, >50на паузе, source~3–4states/s,
upload~250мс. Не заявлено real-time. Owned viewer закрыт, lock свободен.

Проверка жалобы на активации: пользовательский запуск1302states имел BIC
до.81835, last.48514/груз5кг, native activation error0. Отдельная causal
`live-activation-probe-02` PASSED50.75с/children0: фиксированные60°, один
seeded QS state,24шага на каждый a0/.5/1. Mean fiber stretch .99613/.94100/
.88872; V/V0 .99435/.94071/.88944. Приa1 RMS смещения7.853мм/max14.660мм.
Hard/native activation error0; passive repeat RMS.03887мм. Активация реально
меняет ткань, но теряется объём вместо ожидаемого bulging. Это finite-budget
response check, не равновесие/teacher и не причина искусственно усиливать a.
Probe01 имел нашу ошибку имени vel (v);02 исправлен, исходный solver не менялся.

Stream pytest1passed; py_compile изменённых скриптов и scoped diff whitespace
прошли. Старые unrelated Flesh patch whitespace не исправлялись.

## RLMuscle → отдельный мышечный MuJoCo-стенд — 2026-12-19

Владелец визуально принял текущую руку как основание следующего этапа и
попросил подогнать MuJoCo к RLMuscle. Реализован отдельный режим;
[параметры, допущения и воспроизведение](rlmuscle-mujoco-registration.md).
Старая модель MyoArm/Emil и обычный RLM viewer не заменены.

`mujoco-registration-01` измеряет42позы исходного stand. Один шарнир имеет
остаток до1.931732°/16.108964мм; поэтому не заявлено точное соответствие записи
и шарнира. `mujoco-arm-v1` использует source bone meshes без масштабирования,
подобранную ось/центр и q0..71.83555°. Геометрический PCA offset21.91522°,
display21.91522..93.75077°. Native paths из агрегированных source hard tendon
footprints; исходные individual FEM bindings неизменны. Our triceps cylinder
2см нужен для сохранения знака момента у двух головок; это не source collider.
В13позах проверены положительные плечи трёх сгибателей и отрицательные трёх
разгибателей. XML/OBJ/registration/model имеют SHA manifest; source hashes
сохранены отдельно. Ассеты не публикуются.

`mujoco-native-05` PASSED: actual MuJoCo compiled mesh world clouds против
передаваемых костей на13позах, maxerror6.9664e-8м; fixed bones exact.
Далее настоящее интегрирование1мс под силами6SeriesElasticMuscle, native
actuators0, без перезаписи q. Три цели .25/.8/.25 от диапазона после4с:
ошибки .15182/2.23803/.91682°. Внешний момент меняет q. Груз1кг+coact.2:
ошибка после6с−.10950°; release через.4с уменьшил суммарную активацию >100×.
Ранние native01/02 — промежуточные controls до slew/length recalibration;
актуальный05 включает сглаженную цель и balanced coactivation.

`live-mujoco-smoke-01` — первый быстрый transport control, затем02 с
перекалиброванной rest length/плавной целью PASSED60steps/2.5physical s:
реальные physical activations ->5tissue groups, transfer error0;
collider CPU transport0. На02 final physical angle61.2771°, target75°/
filtered62.3173°, BIC activation.02308. Это не присвоение q по кадру.
Inv135на60шаге остаётся диагностикой, не teacher gate.

`rlmuscle-mujoco-materials-01` PASSED: один headless UE prepare добавил
прозрачный M_Ghost; исходные материалы переиспользованы. `view-01` показал
настоящее окно/overlay, но OUR test harness упал на Windows PermissionError
при чтении атомарно заменяемого live JSON. Все owned дети закрылись;
bounded read_json retry добавлен. Это не ошибка решателя.

`rlmuscle-mujoco-view-02` PASSED69.046с, normal exit/children0. Actual WM
клавиши A/W/Q/R прошли, initial camera выбран вдоль оси локтя. Native mesh
readback0cm для тканей и движущихся костей. Mode4 показывает прозрачные
мышцы и физические tendon paths, mode1 восстанавливает непрозрачный материал.
Пауза/режимы проверены в одном сеансе. Actual physics-overlay.png и muscles.png
открыты и просмотрены: рука видимо сгибается, больших заломов на58.7° не видно;
внутренний счётчик118bad остаётся. Это не приёмка всех углов/контактов/teacher.
Около2.2states/s, solve423ms, отрисовка при движении~30..37FPS; на паузе60FPS.
Шесть силовых мышц считаются на CPU; Warp-деформация остаётся CUDA.
Физическое время замедлено относительно wall time, это явно видно в HUD.

Текущий код дополнительно сравнивает actual native Warp collider/guide mesh
и actual activation arrays с MuJoCo. Финальная `live-mujoco-smoke-03` PASSED:
20steps/25.703с/children0, все три actual native errors0. Физический угол
30.73364°/relative8.81842°, обе контактные системы и пружины сохранены.
py_compile7скриптов и stream pytest1passed; новый viewer для пользователя
не оставлен запущенным. Whitespace проверка затронутых документов прошла;
старые whitespace ошибки в unrelated Flesh patch не исправлялись.

## RLMuscle: совместные межмышечные коллизии и пружины — 2026-12-19

По запросу владельца проверен режим `--contacts both` на обновлённом стенде
с фиксированным плечом/позой пальцев, мягкими bone ties и m2m springs.
`live-stand-contacts-smoke-01` PASSED:45actual worker steps/sourceframe40,
настоящие InterMuscleCollider + AnimatedBoneMeshCollider, в обоих контактах
hardpin inverse mass0;12346soft ties/2225springs/2117hardpins сохранены.
Native fixed error0м/hand rigid3.3931e-8м/collider-source0м; payload finite.
Guard завершился normally/children0,25.69с. Последний шаг27inverted,
minJ-12.3441; численный счётчик диагностический, не доказано улучшение ткани.
Графический UE не запускался. Новый smoke variant переиспользует настоящий
live worker, не меняет исходный solver или default launcher.
Команда приведена в [эксперименте](rlmuscle-experiment.md).

## RLMuscle: межмышечные связи и движение локтя — 2026-12-19

Замеченные владельцем подъём плеча и сжатие пальцев происходили из полной
исходной анимации костей; тканевый решатель не управлял этими суставами.
Новый `ElbowStandSource` убирает движение humerus и переносит radius/кисть/
пальцы жёстко по относительному движению ulna. Исходная геометрия не правится,
ось локтя не переоценивается. `--source-motion` сохраняет старую запись.
Камера нового стенда имеет постоянный центр, чтобы движение предплечья
не создавало видимость подъёма неподвижного плеча.

`stand-links-fixture-01` PASSED: настоящее CUDA-ядро авторской m2m-пружины
уменьшает ошибку длины, сохраняет центр масс free/free и неподвижный hard
endpoint. Закрытый тетраэдральный bone-фильтр отклоняет пересекающий кость
отрезок и внутренние точки, принимает внешний отрезок. На фактических исходных
кадрах1/20/40/100/160/200 fixed error0, hand rigid error<=6.43e-8м.
В исходной записи humerus на200 смещался до29.8см, кисть была нежёсткой.

`live-stand-links-smoke-01` PASSED без UE: реальный live worker,45шагов до
sourceframe40,12346soft ATTACH K1e6,2117hard pins и2225межмышечных пружин
K1e4/radius1см. Из10725кандидатов57отклонены bone-фильтром; окончательные
пары не имеют общих концов, hard endpoints0. Из них130связей BIC/BRA.
Это наши proximity-пары, не полученная от автора анатомическая карта фасции.
Используется исходное XPBD-ядро в штатном fine-loop; исходные rest lengths
сохранены. Пружины не являются полноценной коллизией/самоконтактом.

Фактические native bone particles на40: fixed error0м, hand rigid
error3.3931e-8м, collider/source error0м. Shared-state payload finite.
Guard завершился normally/children0, elapsed99.95с с холодным запуском,
последний solve163.34мс. Инверсии не останавливают интерактивный просмотр:
на45шаге19bad/minJ-12.3441. Это проверка подключения, не приёмка качества
поверхности. Нового UE/графических кадров в этой итерации не запускали.
py_compile7скриптов PASSED; stream pytest1passed с workspace basetemp.

Запуск: `.\view-rlmuscle.cmd --quasistatic --bone-motion --contacts bone
--soft-bindings`. Новые связи включены для руки по умолчанию;
`--no-inter-muscle-links` отключает их для сравнения. Старый работающий
viewer требуется закрыть и запустить заново.

## RLMuscle: мягкие связи подключены к live viewer — 2026-12-19

Владелец заметил, что выданная команда запускала прежний static-fiber profile
с belly_attachK0. Это был пропуск переноса из проб в viewer. Теперь
`--bone-motion` включает мягкие muscle-body→bone ties по умолчанию;
`--soft-bindings`/`--no-soft-bindings` явно управляют профилем и проходят
через launcher→child→worker. Восстановлены авторские baselineK1e6/damping,
жёсткие2117сухожильных точек/волокна/масса не изменены. Это xyz-связи,
не radial springs и не межмышечные связи. HUD показывает on/off.

`.venv\Scripts\python.exe scripts/run_rlmuscle_experiment.py --case study
--variant live-soft-smoke --frames 3 --output .cache/rlmuscle/live-soft-smoke-01`
PASSED без UE: настоящий live worker, actual native ATTACH count12346/K1e6,
hard pins2117, actual sourceframe2/step3, конечные данные shared-state stream.
Guard завершился normally/children0. Это проверка подключения, не новый
графический тест глубокой позы. Старые графические режимы воспроизводить
с `--no-soft-bindings`; работающему viewer требуется перезапуск.
py_compile4скриптов PASSED; stream pytest1passed с workspace basetemp.

## RLMuscle: авторский USD и материал — результаты зафиксированы 2026-12-19

Проверен и исходный авторский **fiber4 Millard** на отдельном bicep.usd:
LFS SHA88655838...21508da совпал,1251v/3938tet. Оригинальные make_cfg/
freeze_tendon/settle, material TETARAP1e10+volume1e10+Millard1e4/sigma3e5,
50substeps,400steps; a0/.5/1, без изменения геометрии/новых brush.
`author-bicep-complete-02`: на actual step400/a1 **15inverted**,minJ−5.78805,
V/V0.790486, axialratio.750046; harderror0. Наa.5 18inverted.
`author-bicep-quasi-complete-01`: те же входы+QS, vel0, a.5/1 по8inverted,
a1minJ−5.57837/V.911615/drift.02785mm. a0/rest0bad у обоих.
Это другие настройки, чем прежний default-builder Millard-контроль.

`author-bicep-quasi-long-01`: a1,4000steps(10×),200000native substeps,
на4000 всё ещё8inverted/J−5.93394/V.819045/drift.00431mm.
Последние500активных шагов: всегда8bad, drift.00228..01273mm; vel0 не является
force-equilibrium gate. `author-bicep-audit-01`:7bad hard/free/1free5.79mm от
hard region, bad restquality.182..925. Нет whitelist/pin changes.
Бюджет/инерция не являются достаточным объяснением наблюдаемых дефектов.

Original helper после активных400шагов делает10шагов сa0 до экспорта:
сохранены отдельно настоящие active400 и relaxed410. Не перепутать labels
будущего cache. Это не helper старого live viewer и не причина его дефектов.
В этих **original-protocol diagnostic** пробах допущено выполнение через
transient inversion для проверки финального состояния; acceptance не ослаблен,
geometry_gate false/teacher false. Обычные full-arm пробы fail-fast сохранены.
Author-bicep01/complete01 имели ошибки сериализации нашей telemetry;02 и
quasi01 — завершённые валидные отчёты. Native source не редактировался:
проверка467файлов по ZIP CRC19декабря PASSED/source-integrity-2026-12-19.json.
`author-bicep-review-01`:4матplotlib-вида raw active400, dynamic-front/QS-back
просмотрены; есть макроскопическое сокращение, инверсии внутри/у закрепления
не исключаются гладким внешним видом. UE в этой проверке не запускался.

Дополнение той же даты: native `mg-rigid-fixture-01` FAILED rigid-invariance:
translation maxextra7.08761мм/9inverted, rotation+translation4.40664мм/10inverted.
Native coarse R(rest) отступает от baked до1.51324м/377inverted относительно
baked. Новый isolated affine-nullspace completion + согласованный coarse rest
в `mg-affine-fixture-01` PASSED30cycles/rest/translation/rotation:0fine/coarse
inverted/maxextra<0.0004мм/Rresterror0. Это наше расширение для rank-deficient
P, не shipped operator и не приемка FEM. `mg-affine-motion-01` FAILEDsource58,
J−0.002834,coarse0bad,P95guide15.356мм; старый matched noMG control отказал49.
Перенос/покой исправлены, требования ткани и следования не закрыты.

`radial-fixture-01` PASSED: native finite distance spring сохраняет10мм
радиус при касательном смещении и исправляет12→10мм. Новый material-Millard
radial-static01 применяет формулу статьи вместо xyz spring, сохраняя исходные
anchor face/UVW/K и hard0;150steps a0→1→0/0bad/minJ0.814005, финальный
drift0.00731мм. Сам по себе radial spring не передаёт касательное движение.
Оба эксперимента остаются отдельно от default viewer, cache/ML gated.
GitHub main19декабря по-прежнему SHA4958a494; ветка one-way отличается только
документацией, отдельного исправленного вычислительного кода там не найдено.

Подробная сверка «статья / исходный пример / наша адаптация» и команды:
[rlmuscle-author-reproduction.md](rlmuscle-author-reproduction.md).
Отдельно загружен публичный Human.usd из LFS закреплённого upstream commit;
SHA совпал с указателем. `author-usd-audit-02`: точная биекция всех14463вершин
и одинаковая связность всех41607тетраэдров/22компонентов. Дополнительные поля
сохранены отдельно; исходный GEO и пользовательский viewer не менялись.
У всех точек руки bone mask1/glue mask0. Endmask>.75 даёт1608точек;
при native target field на source20/40 уже2/4полностью hard отрицательных
ячеек (tricepsLongus/Medialis, supinator), все mixed-bone. Это диагностика
совместимости границ, не FEM и не анатомическая оценка источника.

Native `material-fixture-01`: SNH(mu1000/lam10000), свободный ненагруженный
тет1/10см,100итераций → J≈1.097. Однострочная поправка нормы из Macklin–Müller
в отдельном derived module не прошла повторный rest-gate при per-iter reset
(fixture02/03). `accumulation-fixture-01` с поправкой и накоплением L удержал
покой1см: J0.99999993/смещение0.00000644мм. Сжатый тест после100итераций J0.92257;
не принят как равновесие/rig. Исходный solver checkout не исправляется.

`material-millard-static-01`: native ARAP+volume41607+Millard41607, QS,
baseline all-softK1e6/hard0, noMG/noContact,100fine×10, старый Jacobi/reset:
150шагов a0→1→0,0inverted/minJ0.89014, a1 среднее сокращение≈1.87%,
объём≈0.9816; финальный drift0.00131мм/volume0.999889/vel0. Сокращение слабое;
это материал-контроль, не новый риг. `material-millard-motion-01` FAILED
sourceframe52,1inverted/minJ−0.01022. Воспроизведение статьи не заявляется.

`material-millard-xpbd-static-01` INVALID: наша интеграция colored-GS ошибочно
писала belly targets в старый непрерывный диапазон после color reorder.
В повторе02 исправлен scatter по actual c_type/c_pts; проверка неизменности
остальных material restvectors PASSED. GPU Graph vs uncaptured fine sweep
приa0.4: native maxparticleerror0/PASSED. Per-substep lambda reset, штатные
colored-GS kernels. Повтор02 остановлен монитором на31state (nvidia-smi timeout),
не geometry gate. Точная QS recovery изstate031/той же config PASSED;
recovery01 затем FAILEDstep38/a0.3,1inverted/minJ−0.017213. GS-контроль отклонён.

`material-millard-review-01` завершён,8PNG — matplotlib/Agg по native snapshots,
не UE. Сравнение a0/1 просмотрено: слабое различие формы соответствует метрикам.
UE/UBT не запускались. Native процессы завершены; cache/ML/новый viewer не принят.
`py_compile` скриптов PASSED; `pytest -q tests/test_rlmuscle_stream.py
--basetemp D:/myo/.cache/pytest/rlmuscle-author-01`:1passed. Первый pytest без
локального basetemp упёрся в sandbox AppData/Temp; это не ошибка тестируемого кода.

Продолжение: native rigid-invariance Multigrid fixture, без fine FEM/нагрузки;
результат смотреть в `.cache/rlmuscle/mg-rigid-fixture-01/summary.json` и
`result.json`. До проверки rest/переноса/поворота грубая сетка не принимается.

## RLMuscle: почему мышцы плохо следуют костям — 2026-12-13

Native target audit02 (без FEM) и независимая face-frame формула на1/2/4/8/11/20/40:
max target difference0,000277mm. В FEM harderror0. Нарушение переноса вращающегося
local offset не обнаружено. Matched QS/a0/no-contact/no-MG: `follow-free-01`
bodyK0/pins2117, `follow-soft-01` sourcebodyK1e6/pins2117,
`follow-baseline-boundary-01` sourcebodyK1e6/pinmask fallback0. Все прочие fine
параметры/геометрия/target одинаковы. Первый inverted source frame8/11/49.
На одном кадре8/общих12346вершинах P95guideerror6,598/2,712/2,906mm;
изменение soft K улучшает tracking, но качество не принято. Это guide-error,
не ошибка анатомии. Данные и команды: [contacts-and-mg](rlmuscle-contacts-and-mg.md).

Полностью bone-bound target field имеет4badcells на8/698на40, все mixed-bone;
это виртуальное поле, не FEM solution. Native snapshot/target анализ сохранён
вfollow-comparison-01.json; скрипт `scripts/analyze_rlmuscle_follow.py`.
Пробы `--case study --variant follow-target-audit`, `motion-free-pins`,
`motion-free-soft-pins`, `motion-free-soft-nopins` завершены нормально с
диагностической остановкой A/B/C при первой инверсии. UE не запускался,
нового viewer по непрошедшим состояниям нет. Базовые hardpins/stiffness
в пользовательском viewer сохранены. py_compile диагностических скриптов PASSED.

## Источник RLMuscle-привязок — 2026-12-13

Дополнительный source-attachment-audit01 обнаружил готовые `target_prim/uvw`
в cons GEO. Кадры1/40: prim/uvw постоянны, target_pos воспроизводится по
bone triangles с maxerror6,13e−8m. Native build-only audit02 PASSED:
`.venv\Scripts\python.exe scripts/run_rlmuscle_experiment.py --case study --variant binding-audit --output .cache/rlmuscle/source-attachment-audit-02`.
Авторский mesh-mode nearest-surface и сохранённые связи выбрали одинаковые
кости для всех14463вершин/2117hardpins. CP maxdifference0,03553mm, hard0,01556mm.
FEM не запускался. Нельзя путать автоматически пересчитанные штатным кодом
связи с разработанной нами новой разметкой; нельзя утверждать отсутствие
готовых исходных привязок. Анатомическая достоверность и исходная методика
разметки не установлены. Подробности в документе contacts-and-mg.

## Уточнение RLMuscle MG: постановка статьи и ранг переноса — 2026-12-13

После замечания владельца сверены первичная статья §III-D/IV-D1 и локальная
`docs/humanV2_cage_multigrid.md`. Ранее испытан упрощённый fiber-материал без
muscle SNH/volume с hard tendon pins/free belly, а не полная постановка статьи.
БезMG инверсии уже были; отказ нашегоMG не опровергает заявленное авторами
снижение инверсий. Время одного шага не является временем до одинаковой точности.
Пояснение: [rlmuscle-contacts-and-mg.md](rlmuscle-contacts-and-mg.md).

Read-only algebra audit сохранённого cage04:22/22rank-deficient P blocks,
273zero-support coarse columns, maxabs(RP−I)=1. Геометрический containment
100% не проверял эти условия и не означает готовность coarse solve. Команда:
`.venv\Scripts\python.exe scripts/analyze_rlmuscle_study.py`;
отчёт `.cache/rlmuscle/cage-rank-audit-01.json`. Это CPU-анализ операторов;
новые UE/FEM расчёты и правки solver/геометрии не запускались. Не выдавать
rank discrepancy за доказанную единственную причину всех инверсий.

## RLMuscle: контакты, квазистатика, кости, Multigrid — 2026-12-13

Фактические отчёты, команды и ограничения записаны в
[rlmuscle-contacts-and-mg.md](rlmuscle-contacts-and-mg.md).
`contact-fixture-01` PASSED на закрытых двухтетовых объёмах/кости, hard unchanged.
На руке выявлена необходимость отдельной contact inverse-mass маски2117pins;
после неё native contact pinInvM0/harderror0, материальные массы неизменны.
QS native velocities0, но inversion/convergence gates не пройдены. Native
inter-pins/both-pins отказали21приa0,4, bone-pins61приa1. Это терминальные
диагностические остановки при первой инверсии, не рабочие teacher.

Source bone audit01: relative shaft rotation до71,86° к reference, world
displacement0,713m; это не абсолютный угол локтя. Сами bone GEO не строго
жёсткие: max rigid-fit residual humerus4,53/ulna2,62/radius0,30mm.
Прямой QS motion-free отказал8, motion-bone-pins4. Held200steps0инверсий,
достиг критерия drift<0,01mm ×5 на исходных кадрах1/2; кадр3 не завершён.

Cage04 transfer PASSED3102verts/6729tets,100%fine containment/wrong-muscle0,
rest reconstruction2,403e−7m. Описаны Windows fTetWild/CPU-embedding адаптации
отсутствующего legacy module; original source не редактировался. HPBD mg01
инверсия49, sync01 на40, sync-rest01 на38даже приa0. Не включать MG по
умолчанию. Сводка и bad-cell audit: `.cache/rlmuscle/study-summary.json`.

UE `.cache/unreal/rlmuscle-contacts-motion-02` PASSED как подключение: реальные
клавиши, actualboneframe40, мышцы и кости native readback0cm на1/2/11/20/40,
пауза и Esc; children0. Просмотрен реальный motion40PNG:385инверсий, явные
артефакты тканей. Геометрия REJECTED, cache/ML не запускались. Не выдавать
успешный выход программы за приёмку тканей. Резерв6GiB не уменьшался.
Transport pose-header test1passed; py_compile новых/изменённых scripts PASSED.

## Живой RLMuscle → UE и диагностика dotnet — 2026-12-13

Финальная проверка текущего launcher: `rlmuscle-arm-final-01` PASSED,
`test-result.json.ok=true`, rest/partial/full captures, keyboard и native
mesh readback0cm. Повторный запуск `--prepare` во время этой пробы отклонён
workspace lock до создания второй output-папки/UE. Процессы после выхода0.
Финальная проба165шагов имеет до12инверсий/minJ−16,1446; переход наa0,4
тоже дал до2инверсий, а после расслабления остаётся переходный процесс.
Не объявлятьa<=0,4 безопасной областью по прежним отдельным held snapshots.
Это дополнительные данные о solver-поведении, не отказ моста/клавиатуры.

Запущен независимый `view-rlmuscle.cmd`: внешний исходный Warp CUDA solver
передаёт реальные вершины в UE ProceduralMeshComponent. Полный solve live03
завершился нормально; отдельная22-мышечная рука live04 тоже. Исходные ассеты
не редактировались, старые viewer сохранены. Подробные параметры и ограничения:
[rlmuscle-experiment.md](rlmuscle-experiment.md#живой-решатель--ue-проверенный-стенд-2026-12-13).

Фактические команды:

```powershell
.venv\Scripts\python.exe scripts/view_rlmuscle.py --prepare --output .cache/unreal/rlmuscle-prepare-01
# При запуске live03 arm-only ещё не был default; для повтора сейчас нужен --full-body.
.venv\Scripts\python.exe scripts/view_rlmuscle.py --test --output .cache/unreal/rlmuscle-live-03
.venv\Scripts\python.exe scripts/view_rlmuscle.py --test --arm-only --output .cache/unreal/rlmuscle-arm-live-04
.venv\Scripts\python.exe scripts/view_rlmuscle.py --output .cache/unreal/rlmuscle-arm-controls-01
.venv\Scripts\python.exe scripts/check_rlmuscle_controls.py --output .cache/unreal/rlmuscle-arm-controls-01 --solver
.venv\Scripts\python.exe -m pytest -q tests/test_rlmuscle_stream.py --basetemp .cache/pytest-rlmuscle-stream-final
```

Transport test:1passed. py_compile пяти новых Python файлов PASSED. В arm04
все22sections прочитаны обратно из UE: indices точны/maxvertexerror0cm.
Просмотрены реальные rest/full PNG, видна вся правая рука и изменение бицепса.
Клавиатура действительно проверена адресными WM_KEYDOWN/UP на owned HWND
изолированного desktop: A/W/Q/R; controls01 также X→actualactivation1,
Z→0, B изоляция, Space с неизменным pausedstep126, возобновление и Esc.
Обычный viewer без таймера нормально завершил оба процесса; summaryPASSED,
active_processes0. Это проверка подключения/управления, не приёмка тканей.

Подмодель:14463verts/41607tets/2117pins; whole components, shared nodes с
удалёнными тканями отсутствуют. Все исходные pointattrs и rest/tet/fiber/pin
соответствия проверены; density сохранена масштабированием totalmass.
Median solve полного тела659,35ms, руки152,11ms (~4,33×); mesh upload через
Python ~100–130ms, фактический solver4–6states/s, UE~25–30FPS. GPU/CPU мост
ещё требует оптимизации. Peakjob4,28/3,16GiB; systemVRAM1760/1597MiB.
Минимальный RAM/commit arm04:18,72/10,60GiB; резерв6GiB не уменьшался.
arm04 имеет до16инверсий/minJ−10,3190; последний screenshotfull9/minJ−1,9249.
Это не accepted teacher, MuJoCo/fat/skin не подключены, кости неподвижны.

Ранние отказы относятся к нашей интеграции: live01 неверный Python API
get_pawn; live02 numpy2 return_inverse сохранил shape и костные triangles
попали nested вместо flat; arm01 проверял float32 fibers против float64
JSON без приведения, maxdifference5e−10; arm02 гонка нормального STOP против
проверки child exit. Исправлены; не приписывать их ошибкам solver source.
arm03 завершился до отдельно запущенной проверки клавиш: A успел пройти,
W уже после выхода. arm04 проверяет клавиши до смены активаций, PASSED.
Первая pytest-проба не получила доступ к системному tmp; workspace basetemp
устранил это без изменения теста/порогов.

Dotnet popup воспроизведён отдельно: UBT ValidatePlatforms exit0xe0434352,
UnauthorizedAccessException на удалении AppData Trace-backup*.uba. В новом
launcher SDK helpers выключены `-Multiprocess -unattended`, согласно source
установленной UE. live03/arm04:0UBT/Turnkey launch messages, dotnet не запускался.
AppData/системные права/бинарники не изменялись. Лог в
`.cache/unreal/rlmuscle-dotnet-audit/stdout.log`. Основная Flesh-разработка
остаётся на паузе; источники/лицензия RLMuscle не переобъявлены разрешёнными
для распространения.

## Отдельный RLMuscle / Warp GPU эксперимент — 2026-12-13

По прямому запросу владельца скачаны и проверены закреплённые source/assets;
отдельное Python3.11 окружение, исходный solver не изменён. Подробные версии,
хеши, ограничения и команды: [rlmuscle-experiment.md](rlmuscle-experiment.md).
Существующие MyoArm/Emil/Flesh viewer не заменялись. UE/Houdini не запускались.

Фактические команды:

```powershell
.venv\Scripts\python.exe scripts/prepare_rlmuscle_assets.py
.venv\Scripts\python.exe scripts/run_rlmuscle_experiment.py --case baseline --frames 12 --output .cache/rlmuscle/baseline-01
.venv\Scripts\python.exe scripts/run_rlmuscle_experiment.py --case fiber --output .cache/rlmuscle/fiber-02
.venv\Scripts\python.exe scripts/run_rlmuscle_experiment.py --case audit --input .cache/rlmuscle/fiber-02 --output .cache/rlmuscle/fiber-audit-01 --cores 3
.venv\Scripts\python.exe scripts/run_rlmuscle_experiment.py --case render --input .cache/rlmuscle/fiber-02 --output .cache/rlmuscle/fiber-images-03 --cores 3
```

Архив humanV2 SHA256/PREPARE PASSED:403файла/8,185GB распаковано.
Исходные467файлов совпадают сsource ZIP. CUDA smoke PASSED наRTX3060,
Warp1.13.0. Baseline12frames завершился:157369вершин/468162тетраэдра,
199muscle IDs; warm solve≈172мс/frame. Нет fiber/fascia/self-contact;
`pinmask` отсутствует, поэтому0hard pins и157369мягких bone targets.
Все frames finite, но55..76инверсий; в сохранённых snapshots1/5/10/12
они относятся только кногам. Само завершение процесса не равно geometry pass.

Fiber02 завершён за173,75с, peakjob2,25GiB/peak systemVRAM931MiB.
Исходные параметры отдельного примера:21764tendon pins, неподвижные кости,
collision off, aniso_ARAP,5уровней напряжения ификсированное settle40frames.
Наa0/0,2/0,4 инверсий0; на0,6/0,8/1 соответственно3/6/9, все вбицепсе.
Приa1 minJ−3,52446, max displacement28,18мм, meanfiber stretch0,83914,
absolute-volume ratio0,83849. Никакого изменения формул/материалов ради
прохождения gate не делалось. Это не принятый teacher, равновесие по нашему
критерию не измерялось, глубокий сгиб ещё не проверялся.

Независимый audit01 всех сохранённых activation states PASSED как инструмент:
float64J иown boundary crossings пяти мышц.0strict transverse own crossings
не отменяет9внутренних инверсий; inter-muscle/coplanar/touching не проверены.
Реальные сравнения a0/1 спереди/сзади икадр правой руки изfiber-images03
просмотрены. Предыдущий render02 отклонён из-за нашей ошибки масштаба
subplot (matplotlib менял общий ndarray); исправлено копированиемextent,
simulation particles/USD/метрики не менялись.

Первый fiber01 прерван guard из-за timeout nvidia-smi, НЕ из-за FEM gate;
повтор02 выполнен последовательно. RAM/commit reserve6GiB не уменьшался.
Подготовлены исходный USD, частицы, конфигурации, логи иresource reports.
MuJoCo humanoid действительно загружается: nq71/nv56/24bodies и284muscle
paths; таблицы20joint/278muscle correspondences не доказывают общей анатомии.
Этот demo читает подготовленные bone frames, не liveMuJoCo.

## Авторские настройки Emil в ArtSource — 2026-12-13

По запросу владельца выполнен статический разбор исходной
`ArtSource/simRoot/Mio_muscle_setup.hip` из скачанного полного семпла.
Houdini/UE/решатель/установка ПО не запускались, наши assets не изменялись.
Подробности: [emil-artsource-audit.md](emil-artsource-audit.md).

```powershell
.venv\Scripts\python.exe scripts/audit_emil_artsource.py --output .cache/unreal/emil-artsource-audit-01/report.json
```

Разбор PASSED:3794cpio entries/827node definitions, все объявленные raw
parameters прочитаны. Подтверждены 13не-bypassed muscle-constraint-property
узлов, 20musclepaint/22fibergroom/22musclesolidify/11muscleproperties,
52embedded geometry payloads. Бицепс/брахиалис и трицепс имеют сохранённые
baked masks концов/сухожилий/креплений; цепочки прослежены от named selection.
Есть авторская костная preparation, bone/muscle collision flags, отдельные
tissue properties/solver и PDG. ZIP содержит три rest cache, не полный ряд
simulation output; info.txt указывает19.5.569. Хеши и параметры в отчёте.

Это опровергает общее «в полном Emil только поверхности»; наличие готовой
Chaos Flesh постановки или работоспособность авторского Vellum cook этим
не доказаны. Expressions/PDG/HDAs не вычислялись, rest .bgeo.sc не декодировались,
контактная геометрия и диапазон движения не принимались. Наш FEM остаётся
на паузе; native plugin/движок/прошлые viewer не менялись.

## Контакт замкнутых мышечных объёмов — 2026-12-13

### Пауза владельца: последний установленный механизм

BUILD41/Host fixture23/all363direction audit PASSED. DLL41 развёрнут,
SHA `0905b54233f5d604c9feba56d8e1b37c94136bfcd05a6fceba35d0c3aa11ca47`;
bone-field audit15 PASSED53,593с. `closed-solid-resume-01` проверил реальный
native restart:18806particles/5269hard, no-op0, испорченная hard точка отклонена
атомарно, source SHA неизменён, restored readback error0. Первый native entry
X/P **точно** совпал с исходным entry921 (maxdifference0). Это подтверждает
восстановление позиции на входе; не доказывает восстановление всех скрытых
состояний или битовую идентичность дальнейшей траектории: исходный разлёт
31,6м в resumed probe стал38,2м.

Снимки выявили последовательность: init minJ0,196508/0bad; после штатного
GS/rigid-collision этапа до нашего contact minJ−0,217494/2bad; после нашего
contact minJ−6822,395/23bad. Particle10184/g18 сдвинулся на3819,954см.
Native bounds остановил расчёт на `after surface projection`, **до floor**.
Таким образом unbounded contact correction установлена отдельно от upstream
инверсий; floor не является источником этого конкретного разлёта.

Геометрическая проверка actual after-GS input нашла пару
[7817,10179,10191,10184], invM[0,0,0,0,002464063]. Source point и2target nodes
hard, единственный free target имеет bary0,000002244984; effective denominator
1,24188e−14. Gap0,0314263см при требовании0,04см оставляет0,0085737см
(0,085737мм). Линейная mass-weighted projection предсказывает3819,062см,
что согласуется с фактическим скачком3819,954см. Это практически жёсткий
контакт с почти нулевой подвижностью и неограниченной конечной поправкой
нашего адаптера; правильное направление микрошагов не гарантировало допустимый
полный шаг. Артефакт: `closed-solid-resume-01/near-rigid-after-gs-probe.json`.
Исправления геометрии, контактной law или GS на основании этого результата
ещё НЕ применялись.

Следующий этап после разрешения владельца: ограничить/проверять нелинейный
конечный contact step и распознавать неподвижные несовместимые features,
сначала на точном after-GS fixture. Не повышать epsilon и не освобождать IDs
как скрытое исправление. Отдельно локализовать2upstream инверсии. Затем
reference/75/deep poses/activation и полный surface gate; fat/skin/cache/ML
остаются закрыты до приёмки мышц.

Последний UE job завершён, фоновых UE/UBT/cl/dotnet при паузе нет. Summary
resume01 имеет `engine_log_failure`, children0; native-solve.finishedfalse —
недоработка finalizer (пока учитывает editor_failed/stopped_by_guard, но не
engine_log_failure), а не живой расчёт. При продолжении исправить этот учёт.
Новые сборки и расчёты на паузе не запускать. Цель остаётся незавершённой.

BUILD40/Host fixture22 **PASSED**, включая byte-exact snapshots до/после
contact и floor, all363direction checks. DLL40 развёрнут,
SHA `578d2f5c4e5312701fe93763ca15d39c5bfc5dd2e608bc00619487ca7665b80f`;
bone-field audit14 PASSED52,75с. Контакт+floor16 replay на entry921
`contact-entry-floor-probe-01` не дал разлёта: maxcontactmove0,269809см,
maxfloormove0,272113см, finalminJ0,1999271, harderror0. GS/rigid-collision
промежуток в этом replay отсутствует; источник31,6м всё ещё не установлен.

Полный Volume16 solve03 остановлен guard **monitor_stall** (опрос6,453с),
children0,148,718с. Это не геометрический отказ; последняя complete heartbeat
320GS/minJ0,19657/0bad. Последние stage files до333 обычного размера/координат;
один file input-floor333 пуст, потому что процесс завершён во время записи.
Не трактовать неполный snapshot как нативные нулевые координаты или floor failure.

Для сокращения повторов готовится отдельный **diagnostic quasistatic restart**:
после штатной инициализации исходных rest constraints восстановить все X/P
из положительного entry921, обнулить velocity/acceleration в quasistatic режиме.
Запрещено менять rest/material/mass/attachments; весь input/owner/hard-boundary
проверяются до первой записи. Native API отклоняет несовпадающий hard boundary
в0,0005см. Python сначала проверит no-op и атомарный отказ на испорченной hard
точке, source SHA/solver params, затем сравнит actual restored readback.
**Эквивалентность следующего native entry обязана быть измерена**, не следует
из самого факта копирования позиций. Это не восстановление динамической ткани
с инерцией и не production cache. BUILD41 пока собирается; old viewers сохранены.

**Найден численный разлёт, предшествующий stall.** DLL39 trace-enabled
`closed-solid-volume16-solve-02` воспроизвёл прежнюю последовательность,
но быстрее: per-group search около62–70мс на6cores. Native init921 ещё
имеет max|position|<144см; init922 уже содержит скачок particle10184/g18
на **3156,466см** (координаты2321,014/1157,948/−1630,303см). X=P в обоих
entry; все значения конечны. J следующего entry: min−4,213315/max881,282,
1inverted. Последний завершённый Python heartbeat195/920GS был положительным.
Следовательно проверка раз в5substeps не успела остановить испорченное
внутреннее состояние до следующего native spatial search.

Stage log точно остановился на `init922 GIA begin`. Это устанавливает, куда
попала испорченная геометрия, **не устанавливает источник скачка**. Отдельный
native replay init921 `contact-entry-probe-01` вернулся за0,385085с;
contact-only maxmove0,269809см, fixederror0. Скачок31,6м не воспроизведён
одним contact-only шагом на начальном X=P этого substep. Нужно раздельно
снять предсказание после GS/rigid collision, контактный результат и floor.
Предположение о tiny-bary/near-rigid contact ещё не доказано; начальный
поиск hard-point→g18 на entry921 такого worst contact к10184 не нашёл.

Новый watchdog штатно завершил solve02 как `native_progress_stall`, children0;
ручной STOP_PROFILE не понадобился. Есть две точные native entry binaries
и committed particle heartbeat с реальным углом63,993882°/curves[0,0,0,0,0].
Публичный исходный меш и исходный rig asset не изменены. Это не отказ GPU.

Pending BUILD40 добавляет stage snapshots before/after contact и minimum-
volume projection, native1000см bounds check на каждом внутреннем шаге
(тот же предел уже был в Python boundary gate), а не clamp/ремонт геометрии.
Огромный iterate должен давать явный диагностический отказ до GIA. Добавлен
экспорт self-contact deltas для проверки влияния global multi-body GIA на self
отдельного объёма; это пока только дополнительная диагностика, не новая law.
Terminal native abort теперь финализируется при editor_failed/children0,
а не оставляется с finishedfalse. Build40 собирается, не развёрнут.

**Последний checkpoint этой итерации.** Volume16 solve01 не дошёл до первого
1000GS окна: после engine frame196 перестал продвигаться несколько минут,
один worker продолжал считать. Graceful native-stop не обработан; принадлежащий
пробе Job завершён через STOP_PROFILE, children0,977,907с. Это диагностический
manual guard stop, **не нехватка памяти и не доказанная новая инверсия**.
Файл STOP_PROFILE после завершения удалён. Сохранены thread-rip.json и
thread-stack.json: адреса активного worker лежат в Chaos.dll. Symbol lookup
без engine PDB даёт ближайшие exports с большими смещениями; их названия
**не устанавливают точную функцию**, GIA как причина пока не доказана.

Recovery01 PASSED без FEM:180raw/minJ0,193464/0inverted. Полная последняя
поверхность raw179: minJ0,196494, harderror0,000103см, **31own crossings**,
119inter elbow ROI pairs. Actual activation curves до первого1000GS не
записаны, в final audit они **null**, не восстановлены из позы. Угол reference
подтверждён всеми hard particles; такой early diagnostic не является teacher.

BUILD38 PASSED35,25с; Host fixture20 PASSED. Все363contact deltas совпали
с DLL37 **точно** (maxdifference0), полный finite-direction audit PASSED.
Search counter на2cores:2calls/349,871мс суммарно, последний174,482мс.
Host SHA `338b6892ddfe634f33772b2aa2402f4051ccb77c9bc2796e70619f5fc103c3e5`.
Он пока **не развёрнут** в sample: там DLL37. Отдельная bounded native
snapshot probe01 на последнем raw179 вернулась за0,338776с/6cores, fixederror0.
Следовательно последний опубликованный X=P кадр сам по себе stall не повторил.

Новый diagnostic watchdog останавливает native solve при отсутствии обновления
heartbeat/report120с после initial180с. Heartbeat теперь раз в5callbacks и
сохраняет две чередующиеся полные particle snapshots с hash, реальным углом
и реально прочитанными curves. Это сохраняет последний завершённый шаг до
принудительной остановки и не ослабляет RAM/commit reserve6GiB.

BUILD39 PASSED153,94с, peakjob4,370GiB/minfreeRAM18,508GiB. Перед contact Init
записываются две bounded X/P entry snapshots, новый replay API различает
текущий X и предсказанный P. Stage log помечает GIA / cloth-pairs / closest-solid
queries / projection. Нужно поймать точный вход долгого шага, а не вновь
проигрывать15мин от reference. Python probe поддерживает entry replay.
Host fixture21 RUNNING; до его проверки и binary audit новый FEM не запускать.
Rest-gap модель по-прежнему НЕ РЕАЛИЗОВАНА.

Обновление: Host fixture21 **PASSED**, включая отличающиеся X/P в аналитическом
контроле и byte-exact X/P native entry capture на всех18806particles.
Повторный all363finite-direction audit PASSED. DLL39 развёрнут в optional
sample plugin, SHA `c9dfa06cfcd70f5ef3fc2697ccc9c08a98d2b9da1a1fd78eeac74c417e570269`.
Bone-field audit13 PASSED55,109с; engine binaries не менялись.
Последний raw179 имеет31own crossings **только Geometry3**, в forearm group18
прежние25crossings в этой позе ушли. Это положительный локальный результат,
не приёмка плечевого пояса/глубоких поз. Geometry3 имеет752hard/1266particles
(178humerus+574clavicle), поэтому гипотеза «совсем нет origin pins» неверна.
Эти automatic pins всё ещё не анатомическая разметка.
Запущен отдельный actual-frame review последнего raw с фокусом Geometry3;
после него следующая проба — тот же Volume16 с entry capture/стадийным логом.

После освобождения ресурсов продолжена изолированная проверка контакта.
Основной sample остаётся на DLL34; Host BUILD36 не развёрнут в нём.
`rig-process-native-build-36` и Host fixture16 прошли сборку и малые
аналитические controls, но **не прошли геометрическую проверку направления**.
Это не принятая FEM-геометрия и не разрешение на кеш/ML.

На прежнем положительном snapshot baseline sample47 (minJ0,561758,
0own crossings) проверены **все** активные межмышечные поправки:
legacy cloth204, кандидат outward-volume-planes209. Конечная микропроба
двигает все4узла с фактическими InvM/bary, максимум0,0001см, и заново
измеряет signed distance до всего замкнутого объёма. Legacy притягивает
7внешних точек внутрь. Простая замена знака нормали устранила прежние7,
но создала **другие7** неверных направлений. У кандидата0inward face normals
недостаточно: нормаль выбранной грани не обязана совпадать с градиентом
расстояния до ближайшей поверхности. Все микропробы сохранили положительные
локальные J. Артефакты: `rig-process-native-fixture-16/closed-solid-direction-audit.json`
и `volume-solid-direction-audit.json`. Не объявлять sample или Flesh broken
на основании ошибки нашего cloth-as-solid адаптера.

Следующий отдельный Host-кандидат BUILD37 использует GeometryCore BVH+abs(FWN)
для ближайшей точки и знака всего физического объёма. Межмышечные контакты
обнаруживаются по всем boundary points и чужим расширенным AABB, включая
внутренние точки; cloth inter-pairs не задают эту выборку. Native cloth self
path сохраняется отдельно. Исходные rest meshes, кости и крепления не меняются.
**BUILD37 PASSED**142,69с (UBT139,98с), peakjob3,775GiB/minfreeRAM15,970GiB.
Host fixture17 **PASSED**, `native-checks.json.ok=true`.
Независимый `scripts.audit_emil_contact_directions --volume` проверил363
активных межмышечных поправки: **0outside-attracted/0inside-driven-deeper**,
minimum trialJ0,561722, harderror0. Это первая пройденная проверка ВСЕХ
направлений на этом real snapshot, а не только знаков нормалей выбранных граней.
Новый поиск нашёл более глубокое межмышечное проникновение (cached gap
violation0,332087см); после1contact-only pass cached violation0,004197см.
Это не complete contact/volume/equilibrium acceptance. Self-only контроль
сохранил native поведение; аналитический тест обеих winding orientations прошёл.

DLL37 развёрнут только в optional sample plugin, SHA256
`d29dd33eed6b27fce61a033beffa3f43149891a9f7115006933aec771cc3fce3`.
Engine DLLs не менялись. Bone-field audit12 запущен до нового FEM.
Новый `closed-solid-reference`/`ClosedSolidReference` использует прежний
BoneVisibleFasciaV2, без изменения тетры/креплений/материалов. Первый пока
неоптимизированный nearest-solid поиск выполняется на текущих predicted
particles. Поэтому batch временно уменьшен5x100→5x1GS для частого полного
readback и ресурсного монитора. Runtime теперь считает GS по фактически
прочитанным substeps×iterations, включая ramp, вместо константы500.
Бюджет/допуски равновесия не ослаблены; floor1pass, contact1pass, SORfalse.
Сходимость и скорость нового FEM пока не измерены.

Bone-field audit12 и scene `closed-solid-scene-01` **PASSED**.
`closed-solid-solve-01` **FAILED**35GS/cell8184/Geometry3/source69:
J−0,406694,1inverted. Все4вершины этой ячейки свободны. Actual floor1
после шага оставил13belowfloor. Это реальный ранний численный отказ,
не ресурсный stop и не проблема передачи угла: actual63,993882°,
harderror0,000109см. Сохранены exact failed particles и7raw samples.

Host fixture18 на этом точном отказе **FAILED** жёсткий допуск после8passes:
1pass minJ0,113342/5belowfloor,2passes0,151744/4,
8passes0,198796/2. Fixture19 продолжил **тот же изолированный native control**:
16passes0,19998489/0belowfloor,32passes0,19998977/0, harderror0;
`native-checks.json.ok=true`. Это не доказательство сходимости следующего FEM.
Выбор диагностического числа проходов теперь явный bounded env
`MYO_NATIVE_PROJECTION_PASSES`, по умолчанию прежние1,2,8.

Actual front/back whole/elbow frames `closed-solid-review-01` просмотрены.
Geometry3 подсвечена cyan у плечевого пояса; в общем силуэте отказ почти
незаметен. Усиленный final audit `--whole-surfaces` нашёл26own crossings
(1Geometry3+25Geometry18), тогда как прежний elbow-only sidecar показывал0.
Это уточнение **диагностического** отчёта: runtime held surface gate уже
проверял полные30boundaries. Все прежние elbow ROI counts не глобальные.
Тот же full-own audit baseline raw47 подтвердил0own crossings всех30мышц;
363direction checks fixture17 повторены с этим более строгим preflight:PASS.

`audit_emil_inter_anchor_clearance` проверил4981hard boundary points
неизменённого reference mesh:13внутри чужого мышечного объёма глубже0,001см,
максимум0,030266см; у9ближайшая target face полностью hard (до0,025502см).
Отчёт `closed-solid-solve-01/inter-anchor-clearance.json`. Это конфликт
нашего hard-boundary/contact авторинга; не менять bad IDs и не объявлять
анатомическую разметку известной. Он сам по себе не доказывает причину8184,
где все4узла free. Zero-InvM contact не имеет корректирующей степени свободы.

`ClosedSolidReferenceVolume16` меняет только floor passes1→16 против первого
closest-solid контроля. Scene01 PASSED; solve01 RUNNING6CPU/DLL37/5x1GS,
scheduling0. На445GS инверсий0/minJ0,196514, ещё нет1000GS окна сходимости;
допуск floor не принят. Нельзя считать это teacher. Добавлен отдельный лёгкий
`native-progress.json` между большими equilibrium windows; initial solve phase
исправлен до первого1000GS, точный early failure допускается в final audit
только с `failed_boundary.phase=solve` и exact native particles.

Pending BUILD38 source only: независимые read-only closest-volume queries
по30groups выполняются ParallelFor с детерминированным объединением прежнего
group/particle order; добавлены counters времени геометрического поиска.
Stable-order candidate пересортировывает actual refreshed pairs.
Эти изменения пока **НЕ СОБРАНЫ/НЕ РАЗВЁРНУТЫ**, текущий FEM остаётся DLL37.
Не компилировать параллельно с UE. Следующий native benchmark и all-direction
regression обязательны до применения оптимизации. Старые viewers сохранены.

Дополнительное сравнение `inter-anchor-clearance-source.json` проверяет не
только native tet boundary, но и ближайшую точку **своей исходной artist
поверхности** против исходной чужой поверхности. Все13точек остаются внутри
чужого оригинального объёма глубже0,001см. Значит это не впервые созданные
TetWild разрывы/overlap: исходная геометрия тоже имеет эти пересечения.
Жёсткая фиксация этих участков — наш авторинг. Различать source surface overlap,
выбор BC и пригодность контактного закона; это не доказывает broken Epic FEM.
Для9fully-hard local contacts нет свободного gradient node; новый inter
адаптер такие пары не проецирует. Их наличие само по себе не доказывает
причину8184 или наблюдаемой несходимости. Не освобождать эти13pins по списку.
Следующая возможная проверка — явная rest-gap модель интерфейсов, сохраняющая
начальные зазоры/overlap и препятствующая только дополнительному проникновению,
вместо искусственного раздвигания всех исходных поверхностей на0,04см.
Она пока НЕ РЕАЛИЗОВАНА и не является исправлением исходной анатомии.
Нужны отдельная проверка zero-force reference, направлений и глубоких поз;
не подменять ей или contact tolerance проверку surfaces/production acceptance.

Python compile checks PASSED. `pytest -q tests/test_emil_attachment_plan.py
tests/test_emil_surface_intersections.py --basetemp .cache/pytest-native-closed-solid-02`:
**7passed**0,29с. Новый контроль показывает реальное пересечение у плеча,
невидимое для8см elbow ROI. Физическая модель MuJoCo не менялась.

## Продолжение после освобождения ресурсов — 2026-12-12

Владелец разрешил продолжить. Начальный preflight: RAM22,621GiB,
commit15,929GiB, VRAM790MiB/55°C; UE/cl/dotnet отсутствовали. Резерв6GiB
и запрет одновременного UE/UBT сохранены. Предыдущий ресурсный blocker снят.

**BUILD32 PASSED**, `rig-process-native-build-32`:479,17с,
peakjob4,392GiB/minfreeRAM19,978GiB, children0. Portable SDK переиспользован,
UAC/системная установка не потребовались. Shared editor PCH2,575GB;
read-only sequential read с4MiB buffer занял24,85с (98,81MiB/s).
Сборка не прерывалась. Чтение PCH не является новой сборкой или изменением
исходников; причинную оценку ускорения этим одним замером не устанавливаем.

**Host native fixture10 PASSED**, фактический `native-checks.json.ok=true`.
Сохранённый GIA failure, все54325cells, native mesh projection:
1проход minJ0,19954955/1belowfloor;
2прохода0,19998483/0;
8проходов0,19998648/0. Fixed error0, maxmove0,058392см.
Совпадение с прежним NumPy control подтверждено этим native результатом,
но это **projection-only**, не сходимость контактного FEM и не teacher.
Native contact fixtures relaxation1/0,5 и closed-solid GIA direction тоже
прошли. `coupled-projection.json` сохраняет отдельные численные ответы.

DLL32 развёрнут только в отдельном sample plugin; SHA256
`f1b86de770779678485214efc83e229b85f8a16f07ea4d275db83d0efb1b1f78`,
BuildId55116800. Engine binaries и старые viewers не менялись.
`rig-process-bone-field-audit-09` запущен для проверки нового binary
fingerprint перед FEM. Мышечная геометрия/кеш/собственный ML ещё не приняты.

Bone-field audit09 **PASSED**. `wrist-contact-scene-02` заново сохранил
reference-only baseline на DLL32 с прежними5269pins, native GIA, contact
relaxation1, floor1pass. `wrist-contact-solve-02` намеренно остановлен после
23000GS без равновесия: drift0,11465см/1000GS. Это диагностическое завершение,
не исчерпание бюджета100000GS. Все48raw frames: minJ0,1999541,0инверсий.
Не утверждать, что floor никогда не работал, только по lambda0 в отдельных
1000GS checkpoints. В последних checkpoints floor не ограничивал движение.

`scripts.audit_emil_final_snapshot` добавляет **отдельный** аудит последней
несошедшейся held-позы. Обычный `native-quality-audit` при states0 не проверяет
поверхности последнего raw и не означает их чистоты. Новый sidecar не добавляет
такое состояние в accepted checkpoints: native-final-diagnostic.json явно
unconverged/geometryAcceptedfalse/MLfalse. Baseline sample47: minJ0,561758,
0инверсий, hard-anchor error0,000103см,0own crossings,129inter-muscle ROI pairs
против198rest. Counts не являются глубиной и не доказывают анатомическую приёмку.
Raw→rendered-boundary maxerror **0**.

Настоящие front/back whole/elbow кадры `rig-process-wrist-contact-review-01`
сняты на Codex desktop и просмотрены. Грубого разрыва в этой reference-позе
не видно, но сходимость не достигнута, глубокий сгиб не проверен.

`wrist-cut-contact-half`/`WristCutGIAReferenceHalf` меняет только contact
relaxation1→0,5, floor остаётся1pass. Prepare01 PASSED; solve01 на22000GS
всё ещё drift0,0727см/1000GS, cached-gap violation0,0526см. Запрошено
диагностическое завершение для разбора native contact на сохранённых частицах.
Job вышел нормально, children0,349,59с; native solve не принят.
Дополнительные floor passes пока не проверяют основную причину колебаний:
bulk reference J остаётся высоким, а контактные зазоры не сходятся.

В source подготовлены **pending BUILD33**: worst native contact pair с full
particle IDs/InvM/bary/normalFlip, contact-only SurfaceSnapshotFixture на
реальном raw snapshot (контакты обнаруживаются заново, это не чтение прежнего
runtime cached set), optional stable lexicographic contact order и несколько
проходов контактного блока. Используются публичные native Chaos GetDelta/Apply,
исходные assets не меняются. По умолчанию остаётся native order/1pass.
Сборка33 запущена **после** выхода half solve; новые пути ещё не проверены.
Прежде чем следующий full FEM, проверить эти контакты изолированно в Host
fixture11; не объявлять source patch исправлением дрожания. Native Faces у
всех30volumes имеют отрицательный signed boundary volume; это само по себе
не доказательство неверного знака отталкивания: native Init сначала выбирает
сторону по положению точки. Winding не менялся.

**BUILD33 PASSED**63,72с; Host fixtures11/12 **PASSED** (`ok=true`).
Contact-only переобнаружение746пар на baseline raw sample47:
максимальное нарушение до projection0,079988см;
после1прохода0,043332см,8проходов0,009238см,32проходов0,000626см.
Все hard points сохраняются точно. Stable lexicographic order даёт близкие
числа (32прохода0,000645см); его отдельная польза для FEM пока не доказана.
Поэтому следующий control меняет **только число contact passes1→32**, а не
одновременно порядок/relaxation/floor. Это именно контактные проходы,
не прежние8проходов volume floor; их не путать.

Half-control full raw audit:48samples/minJ0,601313/0bad. Последний raw:
minJ0,830428, harderror0,000103см,0own/133interpairs; равновесия нет.

DLL33 развёрнут: SHA256
`5007feb8ab6994e0c7cd13a91a465a92b5096f5b5bb5308a3657c385c0651128`.
Bone-field audit10 запущен перед новым FEM. Stage `wrist-cut-contact-block`,
case `WristCutGIAReferenceContact32` подключены в CLI/runtime; сцену ещё нужно
подготовить. Exact setting readback обязателен. Rest/tets/pins/материал/
nativeGIA/relaxation1/floor1 сохраняются. Это проверяемая наша интеграция
публичного Chaos contact API в Flesh evolution, не готовый Epic simulation rig.

Bone-field audit10 и block-scene01 **PASSED**. Полный reference FEM с32contact
passes/floor1 **FAILED1000GS**: native minJ−0,175383/3инверсии,
11belowfloor. Это реальный native failure, не падение движка; job вышел.
`audit_emil_final_snapshot` теперь предпочитает exact failed-particles.npy,
если gate сработал раньше следующей публикации USD. Snapshot-kind явно указан;
последний positive raw не может скрыть более позднюю native инверсию.
Exact failure audit совпал с native gate:3bad, harderror0,000109см.

Host fixture13 проверила **именно этот новый failure**, путь передан через
MYO_NATIVE_PROJECTION_SOURCE, под owned .cache/unreal/. Все старые fixture
тоже прошли. На этих54325cells floor1 даёт minJ0,19605/2belowfloor,
floor2 —0,19742/1, floor8 —0,1999118/0; harderror0.

Следующий control `wrist-cut-contact-block-volume` /
`WristCutGIAReferenceContact32Volume8`: от failed block32 отличается только
floor passes1→8. Prepare01 PASSED, solve01 запущен. Первые1000GS native
minJ0,2000086/0bad; cached gap violation0,05662см, равновесия ещё нет.
Сохраняются rest, тетры, anchors, material, order, GIA и коэффициент контакта.
Один удачный snapshot projection не выдаётся за принятый FEM.

**Найдена ошибка нашей регистрации solver hooks.** Block32/floor8 solve01
всё же FAILED2500GS:1native inversion/minJ−0,137703. При этом Floor Audit
показывал active0/lastpass1, противореча отрицательному committed X.
Installed source `PBDEvolution.cpp`: PostCollisionConstraintRules вызываются
через ActiveView.RangeFor(...,bUseSingleThreadedRange), где
`bUseSingleThreadedRange=!p.Chaos.PBDEvolution.UseNestedParallelFor`;
default CVar=true. `PBDActiveView.h` запускает отдельные ranges через
PhysicsParallelFor и **не объединяет** соседние active ranges. Мы добавили
contact и volume как2ranges, меняющих те же particles; append order не
обеспечивал последовательное выполнение. Это **наша ошибка интеграции**,
не доказанный дефект Epic. Предыдущие full-arm PBD+floor controls могли
содержать гонку, нельзя объяснять разницу между ними только настройками.
Host projection-only fixtures выполнялись последовательно и сохраняют силу;
старые noPBD/floor-only результаты этим автоматически не отменяются.

Runtime теперь до первого FEM задаёт
`p.Chaos.PBDEvolution.UseNestedParallelFor 0`, читает actual значение обратно
и прекращает запуск, если actual!=0. Параллельные particle/GS graph-color
операции остаются; последовательно выполняются shared-particle ranges.
Никакой новый DLL/asset не требовался. Повтор того же block32/floor8:
`rig-process-wrist-contact-block-volume-solve-02`, единственное изменение —
эта scheduling correction. Run подтвердил before1/actual0; на1000GS
minJ0,198503/0инверсий, cached gap violation0,002841см (в допуске0,005см),
flooractive4/8passes. Это ещё не equilibrium/teacher; расчёт продолжается.

**Scheduling fix необходим, но не решил всю задачу.** Serialized block32/
floor8 solve02 FAILED5000GS:1inversion/minJ−0,784877, с реально отработавшим
floor8 (lambda активны). Чистый baseline contact1/floor1 на том же scheduling0
(`wrist-contact-scene-03/solve-03`) без равновесия после22000GS,
drift0,24853см/1000GS. Запрошен diagnostic stop, job exited/children0.
Не объяснять оставшуюся нестабильность одной гонкой или выдавать её устранение
за принятую деформацию.

**Аудит наших radius-created fascia выявил прямые связи через кости.**
`scripts.audit_emil_fascia_clearance` читает11908source/target springs из
frozen WristCutBoundary. Вычисляет обе barycentric rest positions, пересечения
их прямого сегмента с original bone triangles и длину chord внутри solid;
оба endpoints должны быть снаружи, чтобы не смешать это с допустимым embedded
anchor. Маски/исходники этим аудитом не меняются. Всего56crossings длиннее
0,01см:22humerus/28ulna/6radius; из них со свободными nodes10/2/0.
Максимальные free-involved chords: humerus0,59856см (BRA↔TRImed),
ulna0,44140см (две forearm Geometry18/19). Геометрическая видимость не доказывает
анатомическую точность фасции; это проверка ограничения нашей прямой пружины.
Причина появления — наш общий SearchRadius1см без проверки кости между tissues.
Аналитический cube-control дал chords2/0/0см для crossing/miss/embedded-endpoint.

**BUILD34 и Host fixture14 PASSED.** Добавлен native installer guard,
запрещающий shared projection ranges при CVar!=0, независимо от Python.
Closed-tetra GIA fixture проверила обе ориентации всех граней: одинаковое
правильное outside gap+0,039999979см с GIA и inside−0,039999996см без неё;
boundary volumes+0,333333/−0,333333 подтверждают фактический reversal.
Отрицательный winding native Flesh **не является причиной этого sign failure**.
Грани не менялись. DLL34 SHA256
`1753f367a2a0c3c4a08168ddc2ee0f9532fea72b5fa72322328af9d23251d4c8`;
bone-field audit11 PASSED.

**BoneVisibleFasciaV2 prepare03 PASSED.** Отдельная small Dataflow revision
zeroes только56из11908K по правилу source chord>0,01см внутри bone и оба
endpoints outside. Rest/теты/faces/массa/материал/bone bindings/flags/индексы/
веса fascia/5activation groups проверены неизменными. Остальные K совпали
побитно с native source. Это наша корректировка авторинга, не Epic ground truth.
Manifest: muscles/bone-visible-fascia.json; старый frozen rig сохранён.

Prepare01 был отвергнут **до FEM**: scalar weight-property node зажимает
не только PaintWeightMap, но и такие values в[0,1], а исходные K60..64192.
Prepare02 не создал новые typed nodes на старом графе из-за Graph.fresh=false;
новая V2 revision сохранила типизированный multiplication исходного K на0/1
mask и проверила все значения. Не использовать отвергнутый первый Flesh asset.
`pytest tests/test_emil_attachment_plan.py tests/test_emil_surface_intersections.py
--basetemp .cache/pytest-native-fascia-clearance-01`: **6passed**,0,38с;
конкретная regression не удаляет valid embedded bone anchors по chord rule.

`rig-process-bone-visible-fascia-solve-01` RUNNING: case
BoneVisibleFasciaReference,6CPU/DLL34, scheduling0, nativePBD GIA contact1,
floor1, SORfalse, unchanged rest reference/allactivations0. Native acceptance,
deep flexion, fat/skin/cache/ownML по-прежнему pending.

**BoneVisibleFasciaReference solve01 FAILED3500GS**, native
minJ−0,164870/1bad; job terminal/children0. Отсутствие прямых связей сквозь
bone полезно для авторинга, но само по себе не исправило контактный solver.
Не называть эту revision готовой тканевой моделью.

**BUILD35/Host fixture15 PASSED как диагностические API, не tissue acceptance.**
Добавлена выдача реальных native contact deltas **до применения проекции**
на известном положительном baseline raw sample47: minJ0,561758,0own crossings.
Sample/source/topology совпали. В native GIA detector найдено9активных
inter-muscle пар с направлением внутрь целевого closed component.
`scripts.audit_emil_contact_directions` сделал отдельный finite geometric
check: двигаются все4узла с настоящими InvM/bary/delta, maxmicrostep0,0001см;
signed distance измеряется по всей закрытой target Geometry, не по одной
плоскости. В **7пар** внешняя точка двигается к внутренности target solid,
local trial J остаётся положительным. Примеры: Geometry17→21 (source92,
который часто инвертировался),22→24,27↔28. Для13→9 это происходит даже при
истинном расстоянии0,04375см, больше нашего целевого gap0,04см.
Это не вывод по уже разрушенной геометрии. Артефакты:
`rig-process-native-fixture-15/contact-directions.json` и
`closed-solid-direction-audit.json`.

Двусторонняя **cloth** repulsion с глобальной GIA на нескольких пересекающихся
closed volumes оказалась неподходящей нашей межмышечной contact adapter.
Простой closed-tetra test верно проверял один случай, но не гарантировал закон
контакта для всех30солидов. Это **наше применение API**, не доказательство
дефекта Neo-Hookean Flesh или исходных мышц. Контактный Hessian bug stock GS —
отдельная, ранее подтверждённая проблема; stock binary по-прежнему не исправлен.

Следующий шаг: отдельный native closed-volume inter-contact law с явным
VertexGeometry/ориентацией материальной границы; сохранить self-contact
отдельно и не менять source vertices/tets. Сначала проверить на **всех**
межмышечных deltas этого положительного snapshot, включая finite signed
distance (нельзя исправить только7ID). Если одной outward-plane нормали
недостаточно у concave/edge candidates, использовать настоящий closest-solid
distance/gradient, а не объявлять snapshot исправленным. Только затем full
FEM/reference → flexion/activation →fat/skin/cache/ownML. Новый закон пока
**не реализован**. Не запускать ещё один full FEM с тем же cloth adapter
в расчёте на иные stiffness/iterations. В sample остаётся DLL34; DLL35 пока
только в Host и не требует повторного SDF audit до следующего deploy.

## Возобновление мышечного стенда — 2026-12-12

После паузы UE/Python jobs из предыдущих запусков отсутствуют: проверены
реальные процессы, а не только оставшиеся `status:running` файлы.
`BoneFootprintsGuided/solve-01` остановился до120°; его нельзя считать пройденным.
Повторный native `rig-process-footprint-guided-solve-02` использует тот же
замороженный риг без повторного авторинга,10CPU и прежние пределы ресурсов.
При старте: freeRAM18,04GiB/freecommit18,01GiB, VRAM962MiB/34°C.

**Внешний контакт подтверждён actual native response.**
`rig-process-collider-probe-solve-02`: диагностическая сфера радиусом0,1см
центрирована на свободной граничной частице13000 неизменённого рига.
После1000GS фактическая native позиция находится на расстоянии
**0,100000698см** от центра сферы. Сохранены2raw samples, minJ0,98847,
0инверсий; rest/tet точно совпадают с fingerprinted input.
Это доказывает работу механизма внешних коллизий в данном запуске, но
не точность12костных hulls и не качество руки на сгибании. Сфера существует
только в отдельном `ColliderProbe`, production сцены не менялись.

Попытка восстановления прерванного `collider-probe-solve-01` не дала particles:
в оставшемся USD нет `tetVertexIndices` (recovery01, `StopIteration`).
Поэтому проба повторена и штатно завершена; старый неполный USD не используется.
Recovery теперь сохраняет указанную причину остановки вместо безусловного
сообщения «surface quality gate failed» для любой прерванной записи.

`BoneFootprintsGuided/solve-02` достиг равновесия на120° за9000GS,
fully-boundary minJ0,72032. Тем не менее native surface gate нашёл13strict
own-muscle crossings вBRA/Geometry25 и штатно остановил дальнейший план.
`rig-process-footprint-guided-bra-review-01`: настоящие front/back/elbow
кадры этой отдельной мышцы с костями просмотрены. Без инверсий не означает
без пересечений; candidate не допущен к teacher/ML.

Проверены11908fascia springs: связей внутри одной Geometry нет,2591 связывают
только hard particles. Остальные связывают разные мышцы, в том числе BRA с
BIC/TRImed и несколькими forearm-компонентами. Новый `FootprintSliding` меняет
только11908IsAnisotropic false→true: штатные signed normal gap springs вместо
удержания длины расстояния. Индексы, веса, K, реальные particles/tets, pins
и material проверены неизменными при authoring. Native solve пока проверяется.

`rig-process-collider-shapes-01/02` экспортировал реальные12simple hull meshes
без изменения source assets. Все element transforms единичные: гипотеза
потерянного масштаба ConvexElem не подтвердилась. Старый BoneFootprintsBones
дал побитово те же61raw samples, что NoBones, хотя free particle14219 в
конце находится внутри hull7 при ожидаемом120° transform. Работа sphere
контакта не доказывает правильную доставку/движение этих костных hulls;
следующий runtime report отдельно записывает actual collision components,
их primary solver и component world transforms.

**Найдена ошибка размещения костных коллайдеров в SIE.**
`FootprintSliding/solve-01` реально зарегистрировал3collision components в
правильном game solver. Но уже в исходной позе их world transforms равны
полным трансформациям humerus/ulna (например translation humerus
[−17,7867;1,7810;138,8222]см), хотя вершины proxy meshes уже заданы в общем
source frame и нужна **identity delta**. Получается повторное преобразование.
Предыдущая editor-проверка не была достаточной: она не подтверждала фактически
вычисленную позу при каждой смене animation position и не проверяла SIE.
Этот sliding solve штатно остановлен; его нельзя выдавать за контроль
правильных bone contacts.

Новый `FootprintCollidersV2` задаёт socket offset явно как inverse(reference
bone transform) через сохранённые relative properties компонента. Проверка
авторинга теперь проверяет именно эти данные. Перед первым FEM step и на
каждом held checkpoint runtime сравнивает4basis points реального collider
с evaluated bone delta; допуск0,002см. Ошибка останавливает расчёт.
При этом остаётся прежний замороженный guided rig и исходные isotropic fascia:
в этой пробе меняется только постановка коллайдеров. Авторинг prepare01
завершён; actual SIE/FEM проверяются отдельно, старые viewer не менялись.

Проверка подтвердила сброс offset при PIE construction даже после явного
сохранения component relative properties: `collider-offsets/solve-01`
отклонён **до FEM** с той же ошибкой. В prepare02/solve02 offset восстанавливается
в game world на кадре5 при выключенном solver. Native preflight и текущий
pose check прошли: максимум**0,00001899см**. Контроль старого level
`collider-offsets-regression-01` закономерно отклонён до solver start:
147,8513см для humerus и126,5345см для обеих forearm proxies.

С реально расположенными proxies `solve02` обнаружил initial-pose инверсии
двух разных ячеек28066/32999 (Geometry17/22), raw minJ−0,38684. Все8их
вершин лежат **вне оригинальных костей**, в0,020–0,599см от humerus,
но грубая выпуклая аппроксимация выталкивает их. Это overfill наших4hulls,
а не доказанный дефект исходной геометрии Emil.
`python3 -m scripts.audit_emil_collision_fit` измерил122ложно перекрытые
свободные частицы у humerus (maxdepth0,516см),6у ulna (0,117см),0у radius.
Разбиение16hulls сохранило36у humerus (0,282см),1у ulna (0,00734см).
Поэтому этот вариант не запущен вслепую в FEM. Следующий кандидат использует
штатный ComputeNavigableConvexDecomposition для humerus (minradius0,1см,
tolerance0,02см) с reference free points вне настоящей кости как защищённым
свободным пространством; forearm proxies остаются refined16.
Все варианты отдельные: rest tissues, физика MuJoCo и отображаемые кости
не перемещались. Кандидат сначала проходит повторный fit audit.

`collider-navigable` дал209humerus hulls; reference fit: **0**ложно перекрытых
свободных частиц у humerus вместо122. Forearm refined16:1частица у ulna,
depth0,00734см;0у radius. Две свободные частицы действительно внутри исходной
кости выделены отдельно от proxy overfill; их нельзя смешивать в статистике.
209hulls не переданы одной компоненте в native solver: в поставляемом коде
обход ConvexElems используетint8. Authoring guard отклонил первоначальную
прямую постановку; сохранённые hulls переупакованы в110+99, без изменения
их объединённой геометрии. Последующий fit audit сохранил те же числа.
Вместе с двумя forearm assets получилось4collision components/241hulls.

`rig-process-collider-fitted-scene-01` подготовил отдельный level со старым
guided tissue asset. `rig-process-collider-fitted-solve-01` прошёл actual
runtime collider preflight (<0,000019см) и reference equilibrium за4000GS:
fully-boundary minJ≈0,91025,0инверсий и0own-muscle crossings. Настоящие
front/back/elbow кадры `rig-process-fitted-reference-review-01` просмотрены.
Solve штатно остановлен после reference для сравнения стоимости proxies;
экспортированы17raw samples, все54325тетров проверены: minJ0,59281,
0инверсий. В запись попало начало следующего перехода; это не принятая75°поза.

Native merge с сохранением negative space сжал humerus209→118hulls;
с forearm16+16 всего150вместо241. Цель96не достигнута без нарушения
ограничений свободного пространства и не форсировалась. Отдельный fit audit
сохранил0ложных перекрытий у humerus,1у ulna (0,00734см),0у radius.
`rig-process-collider-merged-scene-01` использует прежний неизменённый
`BoneFootprintsGuided` tissue asset. `rig-process-collider-merged-solve-01`
прошёл runtime preflight и reference за4000GS, minsurfaceJ0,91018,
0own-muscle crossings, drift0,000499см/1000GS. Reference занял около169с
против330с у241hulls. Продолжается полный план сгибания/активаций; глубокие
позы, межмышечные контакты и teacher/ML ещё не приняты. Материал, крепления,
волокна, frozen rest/tets, MuJoCo и прежние viewer этой заменой не менялись.

Продолжение merged:75° сошлись за9000GS, drift0,000730см/1000GS,
fully-boundary minJ0,75362,0own-muscle crossings. Настоящие front/back whole
и elbow кадры `rig-process-merged-75-review-01` просмотрены: крупных разрывов
на этих ракурсах нет. Capture завершился за46,72с; peakjob2,709GiB,
minfreeRAM14,33GiB, VRAM1325MiB/53°C. Это ещё не визуальная приёмка глубоких поз.

Новый read-only `python3 -m scripts.audit_emil_native_bones <run>` проверяет
реальные свободные граничные точки относительно **исходных треугольников**
костей с обратным преобразованием текущей позы. Reference:0проникновений.
75°:5точек внутри humerus, максимум0,09935см (Geometry22);4глубже0,01см.
У ulna/radius0. Поэтому отсутствие proxy overfill не означает точное покрытие
истинной кости во всём движении; остаётся также ошибка недопокрытия.
Hard attachment и ненаблюдаемые interior points из этой конкретной метрики исключены.

`scripts.analyze_emil_process_native --inter-muscle` отдельно сравнивает elbow
ROI: исходный rest198strict crossing triangle pairs между мышцами, после
reference equilibrium196, на75°558. Максимальная ошибка реальных hard anchors
0,0001221см. Число пар не является глубиной/объёмом проникновения, но не позволяет
объявить межмышечный контакт решённым. Geometry/teacher/ML остаются gated.
`rig-process-sliding-merged-scene-01` подготовил отдельный
`FootprintSlidingMerged`: ранее проверенный control меняет только11908
fascia IsAnisotropic false→true; теперь с теми же150hulls и runtime offset fix.
Новый native solve этого control ещё не выполнен. Старый FootprintSliding со
сбитыми offsets не используется как его результат. Исходный baseline не менялся.

Проверки кода: `python3 -m pytest -q tests/test_emil_attachment_plan.py
tests/test_emil_surface_intersections.py --basetemp .cache/pytest-native-collider-follow-02`
—4passed; py_compile новых native collider/audit modules пройден.

**Merged отклонён на120°.** `rig-process-collider-merged-solve-01` сошёлся
за10000GS, но нашёл25BIC/Geometry24 и5BRA/Geometry25 own-surface crossings.
79raw samples: minJ−0,020805, максимум1одновременно инвертированный тетр.
Это **две разные ячейки**: BRA42184/frame56 transient; BIC38984/frames58–78
остаётся отрицательной до финала. Поэтому ранняя проверка только18828fully-
boundary ячеек недостаточна: финальная проверка всех54325по-прежнему обязательна.
120° actual front/back/elbow `rig-process-merged-120-review-01` просмотрены:
складки/сминание в локте есть, вариант не допускается к teacher/ML.
Elbow inter-muscle pairs выросли до2349 (сами числа не являются глубиной).

`FootprintSlidingMerged/solve-01` остановлен guard наmonitor_stall6,454s,
minfreeRAM16,585GiB, peakjob3,204GiB; FEM не завершён, USD не считается полным.
`solve-02` повторяет те же inputs на8CPU с прежними ресурсными ограничениями;
reference сошёлся за9000GS. Успех остальных поз пока не заявляется.
Новые запуски сохраняют implementation SHA256, проверяют fully-boundary J
также на ramp checkpoints и сохраняют точную failed-boundary.npy с реальной
позой/кривыми при отказе. Это не заменяет полный raw J audit.

**Исправление методики collision fit.** Треугольный display export из
AppendSimpleCollisionShapes имеет67/150невыпуклых/неплоских fans: отдельные
собственные вершины оказываются до1,64см вне пересечения их triangle planes.
Такие треугольники нельзя трактовать как halfspaces физического convex.
Прежние выводы о недопокрытии до0,98см по этой методике **не подтверждены**;
сами исходные bone winding measurements и native FEM кадры этим не отменяются.
`rig-process-collider-native-planes-02` read-only извлёк точные VertexData
через reflection и вызвал установленный public FConvexBuilder::Build(Default).
Сохранены150наборов planes, проверены размеры ABI/нормали/хеши headers.
Это planes **до последующего FConvex MergeFaces**, не чтение живого solver object.
Максимальная погрешность входных vertices относительно этих planes0,00375см.
Повторная reference-проверка по ним сохранила0false-overfill у humerus,
1у ulna (0,00734см),0у radius. Все source bone vertices/face centroids покрыты
в пределах0,002см. Поэтому большой deficit предыдущих triangle planes был
ошибкой аудита, не доказанной дырой в collider volume.

В120° реальные мышечные точки внутри radius на0,15–0,39см оказываются почти
на **внутренних cut planes** convex decomposition (phi порядка0,0001см).
Это гипотеза застревания у внутренних границ разбиения; ещё не доказанная
единственная причина и не основание объявлять применённым binary fix.
Готовится native C++ fixture настоящего FConvex constructor/PhiWithNormal и
публичный read-only getter всех Flesh dynamic particles. Плагин пока не собран:
нет MSVC/Windows SDK. Системная установка требует UAC; изучается переносимый
официальный toolchain в игнорируемом кеше. Установленные бинарники UE не менялись.

**Native диагностика теперь собрана.** Переносимый комплект:
`.cache/unreal/portable-toolchain/AutoSDK`, MSVC folder14.44.35207/exe14.44.35230,
Windows SDK10.0.26100.0 из Microsoft.Windows.SDK.CPP(.x64)10.0.26100.7175,
настоящий NETFXSDK4.6.2 из подписанного sdk_tools462.msi (административное
извлечение файлов в кеш, без установки SDK в систему). UAC не понадобился;
владелец отдельно разрешил подтверждение UAC при необходимости.
`toolchain-ready.json` и payload/signature receipts сохраняют provenance.
Каталог VisualStudio.vsman не совпал с channel SHA/size; он использован только
для поиска официальных HTTPS payload URLs, а не объявлен проверенным каталогом.
Каждый MSVC VSIX совпал с payload SHA256, OPC signatures и Microsoft chains
на дату подписания проверены. cl.exe/link.exe/rc.exe — Authenticode Valid.
SDK совпал с NuGet SHA512, `dotnet nuget verify --all` с доступом к CRL прошёл
с подписями Microsoft Author и NuGet Repository. Бинарники не коммитятся.

Сборка: `python3 scripts/build_emil_native.py --stage editor --visible --cores 4
--job-gib 8 --min-free-gib 6 --normal-priority --seconds 0 --output <new-dir>`.
`--visible` здесь разрешает ожидание без таймера; запускается CLI UBT, не окно UE.
Нужна только escalation **сборки** из-за глобального UBT Trace в AppData.
UE/графика по-прежнему запускаются обычным sandbox. Build07 распознал Windows SDK,
но требовал NETFXSDK; build08 дошёл до C++, build09 с нужными module dependencies
скомпилировал helper и остановился на delayimp.lib. Настоящий CRT.x64.Store.base
добавил эту библиотеку. **build11 прошёл**,6,61s, peakjob1,447GiB.
Прежний PCH повторно использован; полная первая компиляция достигала6,56GiB,
minfreeRAM16,88GiB, пределы не ослаблялись.

`scripts/check_emil_native.py` запускает отдельный HostProject в NullRHI.
`rig-process-native-fixture-01`: реальный FConvex cube phi[-1,1,0] прошёл;
150actual constructors/plane sets выгружены. **Установленный contact Hessian
неправилен**: first bary0,5/0 даёт Hzz250/0, производная нативного residual
1000,02289 при ожидаемом1000. Это уже проверка бинарника, не только исходника.
Ни Chaos DLL, ни предлагаемый source patch не менялись.
Fixture02 исправляет источник motion queries: все внутренние точки берутся
из настоящего raw sample, совпавшего с held boundary; нельзя подставлять rest
для ненаблюдаемого interior vertex. Planes/cube/Hessian fixture01 от этой ошибки
не зависят. Fixture02 прошёл с full native query inputs.

`scripts/deploy_emil_native.py` проверил engine BuildId55116800 и скопировал
только собственный optional plugin в полный sample. Manifest
`myo-rig-process/native-plugin.json`; EnabledByDefault=false, `.uproject` не менялся.
`--native-checks` включает его только для явно выбранного process-run.
Первый `rig-process-collider-full-readback-01` закономерно отклонён проверкой:
UFleshDynamicAsset.FindPositions всё ещё rest, отличается от фактической sphere
boundary на0,1000007см. Не использовать этот legacy collection как solver output.
Новый getter читает настоящие Evolution particles с фильтром ObjectsMap по
Flesh owner через public PhysicsThreadAccess, при выключенном synchronous solver.
Build12 прошёл. В `full-readback02/03` прямые Evolution particles уже совпадают
с raw USD **точно**, тогда как published procedural boundary на этом callback
ещё равна предыдущему кадру. Это не stale solver getter. `full-readback04`
прошёл с явной проверкой задержки0/1кадр: error к предыдущему snapshot0см;
после1000GS probe distance0,09999655см, live native sphere phi−0,00000346см.
Два raw samples: minJ0,98847,0инверсий. Теперь early gate проверяет все54325
тетра на каждом cache frame, convergence использует все18806частиц,
а held surface snapshots берутся из текущих native particles. Published
boundary обязана совпасть с текущим или **непосредственно предыдущим** native
snapshot в0,0005см; произвольная задержка/расхождение не допускается.

`rig-process-live-collision-03`: отдельная read-only SIE проба с удалённым
только в памяти Flesh rest collection — частицы тканей отсутствуют, FEM не
выполняется, level/source assets не сохраняются. Фактические150native convexes
проверены в исходной позе,75° и120°. На15зафиксированных реальных raw query
particles минимум phi по объединению совпадает с standalone native constructor
в0,000139/0,000103/0,000216см соответственно. Bone component transforms также
прошли. Это подтверждает движение collision geometry в этих точках, не качество
мышц. Дальние положительные phi отдельных hulls расходятся до0,84см;
происхождение этого расхождения пока не установлено, не выдавать его за
полное совпадение всех полей. Native constructor inputs ранее выгружались
через текстовое VertexData с ограниченной точностью.
При120° particle12095 находится на внутренней границе native convex union
(phi−0,0001325см), оставаясь внутри исходного radius на0,38784см;14329 —
phi−0,00000218см при source humerus depth0,17875см. Это воспроизведённый
эффект аппроксимации/внутренних границ, а не только предположение по кадру.
Следующий отдельный контроль заменяет разбиение кости единым native Chaos
level set из **оригинальных** bone triangles; его fit/sign/runtime/FEM ещё
нужно проверить. Frozen muscles/material/attachments не меняются.

Плагин расширен собственными `EmilBoneFieldsComponent/Actor`; это адаптер
официального `Chaos::FLevelSet` к штатному Flesh collision input, не другой
решатель и не engine DLL patch. Три поля строятся по исходным bone triangles
в локальном reference frame, затем получают evaluated bone delta. Исходные
surface meshes не меняются; отрицательное winding разворачивается только
на входе коллайдера. Плотность0,04см превысила явный12M-cell budget для
humerus (≈17,8M), поэтому audit01 отказал до построения поля. В отдельном
audit02 явно проверяется0,05см; автоматического загрубления нет.

Сборка13 штатно остановлена `job_commit_reserve` при параллельной загрузке
PCH. Сборки14/15 отказали OOM ещё внутри UBT; уменьшение affinity до1 само
по себе не исправляет установленный runtimeconfig с32GC heaps. Build16
использовал **копию** runtimeconfig внутри output: workstation GC,1heap,
лимит2GiB только для UBT. Установленный runtimeconfig не изменялся.
Build16 прошёл за33,53с, peakjob6,43GiB, minfreeRAM15,98GiB,2CPU,
общие8GiB/free6GiB/VRAM/temperature limits сохранены. Плагин развёрнут
с BuildId55116800; новый binary SHA записан в native-plugin.json.
`python3 -m pytest -q tests/test_emil_attachment_plan.py
tests/test_emil_surface_intersections.py --basetemp .cache/pytest-native-readback-01`:
4passed. Python launcher/native/readback modules py_compile прошли.

**Continuous bone fields прошли подготовку и runtime контроль.**
Плотный штатный mesh→FLevelSet constructor оказался непрактичным:
audit02 остановлен после>240с без завершения первой кости; audit03 со stack
dump подтвердил ожидание именно native call. В исходнике
`FillWithFastMarchingMethod` вызывается `Heap.Heapify` после **каждой** ячейки.
Не ждём этот алгоритм на миллионах ячеек и не уменьшаем плотность вслепую.
Новый подготовитель использует штатные GeometryCore BVH nearest-triangle и
fast winding для grid samples, затем публичный `Chaos::FLevelSet(Grid,Phi)`.
Flesh/LevelSet collision response остаётся native. Binary движка не менялся.
Build17 выявил несовпадение overload Grid.Center, исправленное в18.
Независимые40inside/outside probes на каждую кость в audit04 затем обнаружили
неверный знак FWN относительно нашей orientation convention; такой field
не попал в FEM. Build19 использует abs(winding)>0,5 для закрытой поверхности.

`rig-process-bone-field-audit-05` **passed**,54,42с/4CPU, peakjob2,283GiB,
minfreeRAM16,665GiB. Шаг явно0,05см, не изменён автоматически. Surface
max|phi|: humerus0,018650см, ulna0,024731см, radius0,015145см.
Во всех3полях0sign failures и0ложных free-particle overlaps глубже0,01см.
В120° native SDF видит глубину14371/14329 в humerus0,190379/0,178753см,
12095 в radius0,387846см: совпадает с исходными bone triangles, в отличие
от почти нулевых расстояний на внутренних convex seams. Field builder SHA
и source archive SHA фиксируются и проверяются до authoring scene.

`rig-process-bone-field-scene-01` сохранил отдельный
`L_NativeMusclesFootprintBoneFields`: те же frozen guided muscle asset,
pins, springs, fibers, material, animation; только bone collision representation
другая. `rig-process-live-bone-fields-01` без tissue particles проверил
реальные3native LevelSet shapes, а не только hidden mesh anchors. В reference,
75°/120° получили правильные evaluated bone transforms; на120° actual native
phi по9реальным raw queries совпало со standalone fields до0,00008861см.
Reference/75 queries сохранены, но отдельного standalone phi comparison для
них нет. Проба66,31с, peakjob3,212GiB/free15,707GiB, без FEM и без source saves.
`rig-process-bone-fields-solve-01` запущен с полным particle readback и8CPU;
FEM/surface/activation acceptance ещё не получена. Поля сами по себе не
подтверждают качество мышц; teacher/fat/skin/own ML остаются за этим gate.

Продолжение `bone-fields-solve-01`: reference4000GS,75°8000GS прошли,
all-tet minJ на75°0,913127,0own-muscle crossings. Проверка относительно
**оригинальных bone triangles**, а не SDF: на75° максимальное проникновение
free boundary в humerus0,001285см вместо прежних0,09935см; ulna/radius0.
Но при ramp к120° на фактических90,571278° обнаружена инверсия **32999**,
Geometry22/source93: vertices11743/11747/11756/11738, все free. Полный41-frame
raw minJ−0,140294,maximum inverted1. Эти4точки прижались к original humerus
(gaps от0,000125 до0,00134см); rest cell не вырожден: volume0,008829см³,
edges0,36..0,61см. Это не доказанная плохая rest тетраэдрализация.
`native-quality-audit`: hard anchor error0,0001221см; inter-muscle pairs
198rest→198reference→514на75°. Риг не принят, несмотря на лучшие bone contacts.

Свежие ORIGINAL artist weights этих4точек — приблизительно70..78%humerus,
22..30%ulna twists, тогда как automatic native BoneIndices у free точек
показывают100%humerus. Нельзя принять automatic weights за исходные и просто
превратить4bad vertices в hard pins. Original skin blending не определяет
анатомическую точку прикрепления. Вместе с тем аудит всех anchors выявил
пробел авторинга: Geometry21/source92 вообще без hard anchors;22/source93
имеет56только на ulna,23/source94 —63только на ulna, без explicit humeral
origins. Правильные5active footprints не означают, что остальные25мышц
уже имеют полный анатомический риг. Нужен отдельный проверяемый аудит
passive origins, не локальный pin whitelist по bad-cell IDs.

`rig-process-bone-fields-review-01`: настоящие75° и failed90,57° front/back
whole/elbow кадры из native boundary сохранены. Просмотрены isolatedGeometry22
75°front и failed90,57°front/back close frames. Снимки не превращают
unconverged failure в принятую позу. Peakjob2,708GiB/free15,569GiB,
VRAM3065MiB/51°C; графика была на Codex desktop.

Следующий отдельный control `FootprintBoneFieldsSliding` использует тот же
SDF, frozen rest/tets, pins, fibers, material; только ранее проверенные
11908fascia targets IsAnisotropic=true (normal gap, tangential sliding).
Сцена `bone-field-sliding-scene-01` подготовлена без нового tissue authoring;
`bone-fields-sliding-solve-01` с8CPU стартовал, reference4000GS passed,
all-tet minJ0,92694. Остальные позы пока не проверены.

Продолжение sliding:75° сошлись за9000GS, но Geometry22 получила10own-surface
crossings.34raw frames: minJ0,015089,0инверсий; hard error0,0001221см,
inter-muscle198rest→196reference→319на75°. Такой control также отклонён.
Не делать из положительных тетров вывод о целой поверхности.

`python3 -m scripts.audit_emil_passive_anchors` подтвердил отсутствие
**всех** humeral anchors у11forearm source components78/79/80/81/82/85/86/87/
92/93/94. При этом у исходной поверхности humerus найдены125tissue particles
в пределах0,4см. Source85 и92 вообще не имели прямых hard anchors.
Это evidence для нового авторинга, не anatomical ground truth и не вывод,
что любую скользящую по кости поверхность надо закреплять.

Отдельный `PassiveHumeralOrigins` задаёт явную authored гипотезу origins для
этих11source components. Выбор сохраняется целиком по component→bone и
расстоянию до **original bone triangles**, а не по4bad vertices или углу.
Graph использует frozen guided active asset, добавляет125humerus pins
(5136→5261). Не меняет125позиций, tets, mass/E/Poisson,11908isotropic fascia,
пять active group assignments или unselected bone bindings. Native weights
на4точках равны0,99999994, а не битово1; проверка допускает1e−6 при
строгом humerus name/index. Prepare01 остановился на неверном Output pin
у seed node, prepare02 на слишком строгом float equality; prepare03 прошёл.
Все7680fully-hard cells на15..160° положительны. Это кинематический preflight,
не FEM/анатомическая приёмка. `passive-origins-solve-01` сейчас проходит
полный native план; уже reference4000GS и75°8000GS без own crossings, а ramp
прошёл прежний90,57° failure с all-tet minJ≈0,70. Остальные проверки pending.

Продолжение `PassiveHumeralOrigins/solve01`: прежняя source93/cell32999
инверсия устранена, но при116,1628° первой инвертировалась BRA cell42184,
J−0,0460825.54raw frames; max1bad. У неё3hard vertices14185/14198/14178
на **одной** ulna и free14190. Все4точки вне humerus/ulna/radius; free point
в0,54см от ulna,1,17см от humerus. У14190 нет прямых11908fascia links.
Следовательно, эту отдельную ошибку нельзя объяснять прямым толчком bone
collider или непосредственной ошибкой длины fascia spring на этой точке.
Rest cell volume0,003406см³, edges0,24..0,43см; не вырожденная rest ячейка.
14190 не входила и в исходный proximity footprint (gap0,5101см при пороге0,4),
так что это не одна из6точек, освобождённых source-weight guide. Не закреплять
её постфактум по bad ID. На75° inter-muscle pairs442,0own crossings.

`PassiveOriginsSliding` сочетает тот же125-pin rig со сменой только11908
normal-gap fascia flags. Reference8000GS и75°9000GS прошли без own crossings,
но на120° та же BRA42184 инвертировалась, J−0,0661614. Rest/anchors/SDF
остались прежними. Один механизм скольжения не решил остаточную инверсию.
Новый отдельный `PassiveOriginsNoSOR` меняет только native use_sor=false
при том же normal-gap rig; prepare01 завершён. Solve01 reference7000GS
прошёл, minJ0,92773, но остановился на ramp к75° по **commit_reserve**.
Причина — ошибочно запущенная рядом C++-сборка20: freeRAM ещё14,1GiB, но
суммарный commit подошёл к резерву6GiB. Оба jobs завершены, active children0.
Это не геометрический отказ NoSOR и не проверенная75°поза. Больше не
совмещать UE с UBT/PCH: build launcher теперь отказывает при живом UnrealEditor,
не закрывая чужих приложений. Ресурсные пределы не ослаблены.

Для отделения численной проблемы от модели подготовлена отдельная C++
`ElasticTetAudit`: реальные rest/failed positions42184, штатный native
Neo-Hookean residual/Hessian, три fixed/однаfree, finite differences.
Build20 выявил неверный pointer/reference аргумент диапазона частиц;
исправлен в21. HostProject fixture pending. Работающий sample остаётся на
deployed BUILD19, его DLL не заменялась во время FEM. Даже идеальные
производные не являются гарантией J>0: установленная энергия
`PsiNeohookeanMM` полиномиальна по J, конечна при J=0 и J<0; явного
inversion barrier в ней нет. GSMaxDxRatio отбрасывает слишком большой
шаг, а не ограничивает его длину; его уменьшение может заморозить точки
и дать ложную сходимость. Этот обход не применяется.

**Elastic native fixture03 PASSED** после успешной сборки21. В HostProject
использованы настоящие positions42184 из rest, held75 и failed120.
Максимальные относительные расхождения Hessian/finite-difference residual
0,00015974/0,00027147/0,00053772 (до0,054%). Rest residual≈1e−7.
Это поддерживает корректность локальных elastic derivatives в данном случае,
не доказывает корректность всех остальных solver paths/анатомии и не создаёт
inversion barrier. Contact-Hessian fixture по-прежнему показывает известное
250/0вместо1000; установленный engine binary не исправлен.
Fixture peakjob1,946GiB/free16,901GiB. Host DLL21 **не развёрнут** в full sample,
который продолжает проверяться с19. `PassiveOriginsNoSOR/solve02` запущен
отдельно после завершения compiler/fixture jobs.

`rig-process-build-overlap-rejected-01` проверил реальный новый preflight при
живом UE: build завершился ожидаемым отказом за0,31с, не запустил UBT/компилятор
и не тронул работающий NoSOR solve. Это локальная защита от уже произошедшей
commit-reserve коллизии, не утверждение, что UE принципиально несовместим с UBT.

`FootprintSlidingMerged/solve-02` штатно остановлен как незавершённый diagnostic:
на75° после21000GS drift0,02048см, устойчивое равновесие не принято.
70raw samples, minJ0,30573,0инверсий. Это не доказательство сходимости или отказа
на полном100000GS budget. Следующее исследование — реальная collision geometry
и контакты; ткани/производственный кеш/ML по-прежнему не приняты.

**NoSOR solve02 тоже отклонён.** Отдельный запуск без компилятора прошёл
reference7000GS и75°16000GS, но на120° инвертировал BRA42184 (J−0,067378)
и forearm34718/Geometry23 (J−0,340816).78raw samples, максимум2bad одновременно.
Следовательно, отключение SOR не устраняет эту проблему.

`scripts.audit_emil_elastic_star` проверяет восемь incident тетров free14190
на реальном failed120 snapshot, удерживая остальные точки в их фактических
положениях. Алгебра сверена с native fixture03: residual error1,70e−6,
Hessian error2,39e−6. При ν0,49 локальный Newton step всего0,0000337см,
хотя42184 уже имеет отрицательный J. При ν0,499 шаг0,07723см, но J этой
ячейки в локальном прогнозе становится ещё отрицательнее. Это свидетельство
локального баланса упругих сил в инвертированной конфигурации, не доказательство
глобального равновесия. Слепая смена ν или числа итераций не обоснована.

**Новый отдельный control `PassiveOriginsMinVolume`.** Собственный plugin
BUILD24 собран и развёрнут после завершения всех UE jobs; SHA256 DLL
`ccc4a023ff2056dfd71a881a713d2dc1c4963b58df82bfee6915f2944110e631`,
BuildId55116800. Engine binaries не менялись. В Chaos evolution добавлено
одностороннее mass-weighted XPBD ограничение signed volume J≥0,2 для всех
54325тетров, нулевая compliance. Это наша численная защита, не штатный
параметр Flesh и не калиброванное анатомическое свойство. Исходная геометрия,
5261pins, normal-gap fascia, поля активации и SDF прежние. Никакой коррекции
готового render mesh нет. Native fixture05: rest и held75 не изменились;
реальный failed42184 восстановил J до0,200000804, free point сместилась
на0,074801см, все3hard точки остались точно на месте. Bone-field audit06
с новым DLL также прошёл. Полный FEM `minimum-volume-solve-01` пока идёт;
fixture не является приёмкой мышц или разрешением teacher/ML.

Этот control явно устанавливает `bDoThreadedAdvance=false`; установщик
ограничения проверяет это до доступа к evolution. Старые сцены имели native
default **true**, поэтому прежнее общее слово «синхронный» было неточным.
Новые отчёты сохраняют фактические threaded/SOR/substeps/iterations.
В новом запуске native particles и опубликованная boundary пока совпадают
в том же кадре. Отдельный `failed-pose-audit.json` у прежних isotropic/sliding
failures проверил все5261hard точки: max error к записанным116,1628°/120°
0,0001082/0,0001043см; к предыдущему углу ramp около0,852см. Следовательно,
прежние failure angles действительно соответствуют physics snapshot;
инверсии не были результатом неправильной подписи угла.

`minimum-volume-solve-01` остановлен явно после11000GS на120°: J floor
работает, но drift≈0,92см/1000GS не убывает. Это диагностическое завершение,
не исчерпание100000GS budget.91raw samples: minJ0,1999897,0инверсий;
последний unconverged120 snapshot содержит62own crossings BIC/Geometry24
и693inter-muscle pairs. На75° было0own и234inter-muscle против198вrest.
Положительный J не исправил поверхность. Последовательные последние raw
frames показывают крупные колебания вBIC, до0,75см, не только движение
одной ограниченной BRA точки. Риг по-прежнему отклонён.
`minimum-volume-review-01`: настоящие isolatedBRA120 front/back elbow
кадры просмотрены; крупного разрыва на них нет, но это не оценка всей руки.
Capture43,86с, peakjob2,718GiB/free17,678GiB, VRAM1981MiB/52°C.
Новый отдельный `PassiveOriginsMinVolumeNoSOR` меняет только SORtrue→false
относительно этого synchronous control; prepare01 прошёл, solve01 запущен.
Ни render smoothing, ни ослабление surface/J gates не применялись.

`minimum-volume-nosor-solve-01` остановлен явно на120°/25000GS:
drift0,1516см, устойчивое равновесие не получено;100000GS budget не исчерпан.
130raw samples, minJ0,1999898,0инверсий. Последний unconverged snapshot:
28own BIC +18own BRA crossings,755inter-muscle pairs. Отключение SOR
вместе с minimum volume само по себе ещё не дало принятой поверхности.
`minimum-volume-nosor-review-01`: настоящие isolatedBIC120 front/back close
кадры просмотрены. Видны узкий S-переход и широкий отогнутый distal flap;
они не объявляются приемлемой анатомией или равновесием.

Следующий `PassiveOriginsMinVolumeIsotropic` возвращает исходные11908
isotropic distance fascia flags вместо нашей normal-gap модификации.
Тот же frozen passive-origin rig,5261pins/rest/tets/материал/SDF/поля,
minimumJ0,2, synchronous advance, SORfalse. Prepare01 прошёл; solve01 запущен.
Это контроль влияния нашей смены режима fascia, не доказанное исправление.
Результат solve01: reference4000GS,75°21000GS,120°19000GS достигли равновесия,
но120° **отклонён**:24own BIC +67own BRA crossings.121raw samples,
minJ0,1999897,0инверсий; hard error0,0001221см. Inter-muscle pairs
198rest→198reference→438на75°→2302на120°. Это уже сошедшаяся деформация,
поэтому проблема поверхности не объясняется только недостатком выдержки
или включённым SOR. `minimum-volume-isotropic-review-01`: настоящие whole-arm
front/back elbow кадры просмотрены, distal overlap/fold виден. Capture37,44с,
peakjob2,714GiB/free17,314GiB, VRAM1891MiB/52°C. Риг не принят.
Native static fascia normals обновляются при Init каждого substep;
гипотеза о навсегда замороженных rest normals исходником не подтверждается.

Подготовлена отдельная `SurfaceContactFixture`: штатные Chaos spatial hash,
`FPBDCollisionSpringConstraints` и all-dynamic face-index submesh с реальными
InvM, проверка двух треугольников в свободном и rigid-face вариантах.
Она обходит путь GS contact Hessian, но **ещё не собрана и не запускалась**.
Источник нового adapter использует только compact surface particles:
cloth compatibility Init иначе обходил бы и interior FEM particles.
Добавлена отдельная неподвижная interior точка в fixture. Exported compatibility
overload нужен потому, что `FTriangleSubMesh::InitAllDynamic` отсутствует в
installed Chaos import library; private layouts/engine DLL не меняются.
InstallSurfaceContact подготовлен с synchronous/tick-off/owner checks,
но ещё не проверен. BUILD25 запущен после полного выхода review UE.
В работающем sample остаётся DLL24; поверхностный контакт этой пробой
в FEM не добавлялся. Никаких утверждений о результате новой пробы пока нет.
BUILD25 выявил неверный вызов `TSet.Emplace(I,J)`, исправлен на TVec2.
BUILD26 собран, но fixture06 **не прошёл**:3контакта найдены, зазор не достиг
0,04см, нарушено суммарное смещение. Причина в **нашем адаптере**: копия
InvM в packed `PAndInvM` не синхронизировалась с DynamicParticles.InvM.
В штатной evolution это делает pretransform stage, которого у private
compact surface array нет. Исправление явно копирует обе InvM. BUILD27
собран; fixture07 запущен. Это не новый дефект engine и не пройденный FEM.

**Native fixture07 PASSED.** По3native contact pairs в обоих вариантах,
minimum gap0,039999996/0,039999999см. Free sum-displacement error8,22e−8см;
rigid-face error0, interior movement0. Прежние elastic/minimum-volume/convex
fixtures тоже прошли; известный GS contact Hessian по-прежнему неверен,
новый adapter его не использует. BUILD27 развёрнут в optional sample plugin,
SHA256 `38473e19b0a2f1f1378975091c8ae92dcda616d337f587fb1dbde63d7c0cf237`.
Системная установка, UAC и изменение engine DLL не требуются.
Bone-field audit07 проверяет неизменность SDF после новой сборки.
Новый подготовленный `PassiveOriginsSurfaceContact` оставляет исходные
isotropic fascia, SORfalse и minimumJ0,2, добавляет штатный PBD contact
по boundary с толщиной0,02см на сторону и3-ring/rest-proximity exclusions.
Шаг ramp уменьшен2°→0,25° для дискретного контакта; это дополнительное
численное изменение, а не утверждение об изолированном влиянии одного флага.
Все54325тетры и own-surface gates сохраняются. Дополнительный held gate:
cached contact gap violation≤0,005см; он не заменяет полную surface проверку.
`surface-contact-scene-01` и bone-field audit07 прошли. Полный
`surface-contact-solve-01` **отклонён уже в reference**: на12500GS minJ−0,102376,
одна инверсия;25raw samples подтверждают её. К этому моменту~959cached contact
pairs, violation0,105см, drift0,84см/1000GS. Запрос диагностической остановки
был записан около12000GS, но actual отказ случился раньше обработки запроса;
не называть это просто ручным завершением. Minimum-volume Audit тоже нашёл
4ячейки ниже floor: один проход проекций при нескольких связанных активных
ограничениях не гарантирует выполнение всех одновременно. Gate сохранился.

Read-only `scripts.audit_emil_muscle_overlap` теперь измеряет **глубину**
входа vertices в чужую закрытую поверхность, а не только triangle-pair count.
`source-muscle-overlap-02.json`: в ORIGINAL artist surfaces найдено до
0,13310см (1,331мм) проникновения, в frozen native rest до0,12340см.
Original Geometry20 исключена как target из winding-аудита: после exact seam
welding найдены4boundary edges с одной incident face. Причина открытого
контура не установлена; winding внутри неё не интерпретируется.
Все30native rest boundaries прошли closure test.
Геометрия не менялась. Initial overlaps существовали до нашего FEM.

Следующая проверка контакта должна учитывать **пересекающиеся закрытые объёмы**.
Пройденная fixture07 проверяла два близких, но разделённых треугольника.
Без Global Intersection Analysis native cloth выбирает normal по текущей
стороне точки; точку внутри чужого solid он может отталкивать внутрь.
Исследовать штатную GIA на отдельной closed-tetra overlap fixture, прежде
чем снова считать полную руку. Это ещё не доказанная причина всех отказов.

GIA closed-tetra fixture подготовлена; точка входит через середину одной
грани, чтобы отделить знак отталкивания от конфликта нескольких граней.
BUILD28 остановлен и не используется для валидации: попытка подготовки29
попала на ещё работающий compiler и получила source-sharing violation.
До повторной сборки подтверждено завершение всего owned job (active children0).
Build helper получил exclusive byte-range lock на весь этап copy+UBT;
отдельная cross-process проба подтвердила отказ второму владельцу и освобождение
замка после выхода. BUILD30 выполняется последовательно. В sample остаётся27.

**BUILD30 и native fixture08 PASSED.** На двух пересекающихся закрытых тетрах
без GIA interior точка получает signed outside gap **−0,039999996см**,
с native Global Intersection Analysis **+0,039999979см**; hard error0.
Так подтверждён неверный для уже пересекающихся solids знак отталкивания
нашего control без GIA. Это не доказательство, что одной GIA достаточно
для полного рига. BUILD31 добавляет явный UseGIA argument к installer;
старые control сохраняют false, новый PassiveOriginsSurfaceContactGIA —true.
Сборка31 пока идёт; deployed sample по-прежнему27.
Продолжение: BUILD31 PASSED (260,79с), Host fixture09 PASSED, в том числе
closed-volume GIA direction test. DLL31 развёрнут; SHA256
`683cad0bbbe306e908ebdba2805de34c7802835e0d0a0cf87d8bf5f56a2062b3`.
Bone-field audit08 запущен. Интегрированная GIA-проверка руки ещё не прошла.
Bone-field audit08 PASSED; `surface-contact-gia-scene-01` PASSED, native
`surface-contact-gia-solve-01` запущен отдельно на8CPU с прежними ресурсными
пределами. Эта ветка отличается от noGIA только явным включением GIA;
подготовка сцены не является приёмкой FEM.
Read-only overlap depth дополнительно проверен на вложенных cubes:8inner
vertices на глубине ровно0,5см, обе поверхности closed. Это vertex-sampled
measurement: максимум — нижняя оценка проникновения, ноль не доказывает
отсутствие пересечений между поверхностями.

Сборка22 с двумя PCH даже без UE дошла до commit reserve и была остановлена.
Build helper теперь использует **MaxParallelActions=1**, помимо запрета
одновременного UE. Сборки23/24 прошли. UAC/системная установка SDK не нужны:
продолжает использоваться проверенный portable toolchain из ignored cache.

**GIA full-arm solve01 отклонён.** Reference4500GS, cell31997/Geometry21,
J−0,297722;9raw samples/1инверсия, cached gap violation0,1595см. До отказа
drift1,57см/1000GS. GIA direction fixture исправляет конкретный знак,
но не устанавливает сходимость всего coupled solve. Настоящие failed-reference
front/back elbow кадры `surface-contact-gia-review-01` просмотрены.
Public DeformableConstraintsComponent тоже просмотрен: он создаёт body-to-body
tet embeddings/glue, не даёт готового произвольного point-triangle contact API.

**Аудит оставшихся boundary conditions выявил пробел в нашем авторинге.**
Source85/Geometry16 и source92/Geometry21 имеют только по2humerus pins,
ни одного distal moving-frame pin. Их осевой размер около25см; последние
точки находятся на23,72/24,18см при расстоянии elbow→hand24,23см.
До настоящих radius/hand surfaces у distal точек минимум0,92..1,13см,
а median около1,4..3,0см: поиск bone footprint в0,4см такие концы не закрепит.
Это не основание объявлять их отсутствующие анатомические insertions найденными.
Для cropped stand нужен явно описанный wrist-cut boundary или более полный
источник соответствующих сухожилий; нельзя полагаться на один proximal origin.

`scripts.plan_emil_wrist_cut` фиксирует отдельное **граничное условие стенда**:
source85/92, последние0,5см вдоль elbow→wrist axis,3+5частиц, rigid distal frame
ulna_r (кисть/пальцы в этом1DOF стенде движутся с ней как единая группа).
Сохраняются reference offsets; к костям ничего не переносится. Это авторская
фиксация продолжения обрезанного участка, не анатомическая калибровка.
`wrist-cut-prepare-01` PASSED:8новыхpins,5261→5269, rest/tets/material/fascia/
active groups и unselected bindings проверены неизменными. Hard-cell15..160
прошли, minJ0,999864. Native `wrist-cut-solve-01` запущен с прежними isotropic
fascia, no surface contact, SORfalse, minimumJ0,2/один projection pass, DLL31.
Сначала проверяется эта upstream boundary правка, FEM/визуальная приёмка pending.

`wrist-cut-solve-01` остановлен **resource guard / monitor_stall9,625с**,
не геометрическим gate: reference4000GS прошёл,75° достигнуты, equilibrium
на75° ещё не получен (последний checkpoint2000GS). Peakjob3,361GiB,
minfreeRAM14,568GiB, VRAM2173MiB/51°C; active children после stop0.
`wrist-cut-recovery-01` успешно извлёк20raw samples без повторного FEM:
all54325tets minJ0,819426,0инверсий, frozen source exact. Это не завершённый план.
`wrist-cut-solve-02` повторяет те же inputs на6CPU с прежними ресурсными
пределами. CLI теперь после guard exit явно завершает native report и пишет
причину stop для recovery; stale `finished:false` больше не выдаётся за
идущий расчёт. Manual controls проверили завершение interrupted report
и сохранение более ранней solver error при последующем resource stop.

В repo C++ отдельно подготовлены multi-pass minimum-volume и mesh-level
projection fixture, а также contact relaxation argument. **Они ещё не собраны,
не развёрнуты и не действуют в текущем расчёте.** Не выдавать их за решение.

Продолжение `wrist-cut-solve-02`: завершился на6CPU без resource stop.
Reference4000GS,75° и120° достигли равновесия;120°16000GS, drift0,000292см,
но те же24BIC+67BRA own crossings. Новое distal условие не исправило
верхние мышцы само по себе. Дополнительный `WristCutGIAReference` проверяет
только reference с полными wrist boundaries +native GIA; prepare pending.

Read-only bone clearance probes выявили ещё одно ограничение: на нашем pure
hinge при120° vertex-sampled penetration между original humerus/forearm
до0,719см,142,4°0,765см; reference0,75°0,086см. В исходной animation при
120,38° тоже есть до0,229см, при15° около0,500см. Это не доказанная причина
всех tissue folds, но математический pass по длинам/углам недостаточен для
суставной геометрии. Source-swing plane axis отличается от stand на8,24°,
но имеет residual до6,90°; её замена, angular fit и ulna-local-Z не устранили
глубокие bone overlaps. **Ось/центр не менялись**. Артефакты:
`source-bone-hinge-overlap-01.json`, `source-animation-bone-overlap-01.json`,
`source-hinge-axis-candidates-01.json`. Измерения по vertices — нижняя оценка,
не объём пересечения и не анатомическая калибровка.

**WristCutGIAReference не дошёл до FEM.** Prepare
`rig-process-wrist-contact-scene-01` прошёл, но solve01 остановлен
`system_ram_reserve` через47,22с, frame0/states0. MinfreeRAM4,536GiB,
peakjob3,207GiB, children0. Это не pass/fail геометрии и не основание
повторять расчёт при занятой машине. После stop доступно около3,4GiB RAM
и1,7GiB commit; UE/UBT не запускались. Запрошено освобождение памяти,
резерв6GiB не уменьшался.

**Проверены исходное качество и совместимость hard pins с костями.**
`native-rest-quality-all-01.json`: все30volumes имеют minquality>=0,30037;
restquality ранее выворачивавшихся31997/32024/32999/42184 соответственно
0,6894/0,7797/0,7679/0,7956. Это не вырожденные исходные ячейки; качество
не доказывает корректность их последующих граничных условий.

`python3 -m scripts.audit_emil_anchor_clearance --output ...` проверяет
предписанные hard позиции на проникновение в **закрытые original bone
triangles**. Имена rigid groups и действующая hinge mapping сохранены;
исходные assets не меняются. Отдельно проверена closure всех3bone targets.
`anchor-bone-clearance-01.json` (активные группы24/25/27/28/29): reference,
75/120/142,4° —0входящих hard points. На160°11точек глубже0,01см в humerus,
до0,32181см (BIC13955), ещё2BRA origin точки входят в radius до0,11244см.
На15°5TRImed insertion points входят в humerus до0,26705см.
Hard-cell positiveJ gate не выявляет эту несовместимость: закреплённый
узел может сохранять объёмы соседних ячеек и одновременно оказаться внутри
другой кости. Решатель не может вытолкнуть жёстко заданную точку.
Это проблема крайних поз/авторинга стенда, **не объяснение отказа120°**.
Нельзя исправлять её произвольным снятием pin по bad ID или продолжать
обучение на таких позах. Ось/центр/крепления не менялись.

`anchor-bone-clearance-all-01.json` дополнительно охватывает все5269pins:
в reference есть7hard points в humerus глубже0,01см (max0,04723см) и1в ulna
(0,02624см). Эти reference точки движутся **с той же rigid group**, что и
кость: такое начальное заглубление может быть допустимым закреплением,
не объявлять его несовместимым динамическим ограничением без проверки.
На160° maxradius0,23492см у точки другой rigid group. В отчёте отдельно
выделены different-rigid-frame проникновения; это не результат работы
свободных FEM nodes. Depth sampled at vertices — нижняя оценка, не объём.

`python3 -m scripts.audit_emil_volume_projection
.cache/unreal/rig-process-surface-contact-gia-solve-01 --output ...`
проверил только алгебру minimum-volume на **сохранённом** failed snapshot:
1проход minJ0,199550/1ниже0,1999;2прохода0,199985/0;8проходов0,199986/0.
Fixed-point error0, maxmove0,05839см. Это независимый NumPy greedy coloring,
**не Chaos solve, не доказательство сходимости контакта и не принятый кеш**.
Нативные multi-pass API/mesh fixture и relaxation argument по-прежнему
подготовлены только в source; BUILD32 ещё не собран из-за ресурса памяти.

Регрессия `test_positive_hard_tet_volume_does_not_hide_attachment_entering_another_bone`
сохраняет positiveJ при жёстком повороте тетра и проверяет обнаружение входа
в отдельную закрытую кость; embedding в той же rigid frame учитывается
отдельно. Команда `.venv/Scripts/python.exe -m pytest -q
tests/test_emil_attachment_plan.py tests/test_emil_surface_intersections.py
--basetemp .cache/pytest-native-anchor-clearance-01`: **5passed**,0,63с.
`py_compile` двух новых offline-аудитов и native_checks прошёл. Полный suite
не повторялся: dynamics/timing/observation/reward/serialization не менялись.

Следующее продолжение: при свободных **RAM И commit >=6GiB** и отсутствии UE
собрать pending BUILD32 через `scripts/build_emil_native.py` (2CPU/1compiler
action, job8GiB), затем Host native fixture с mesh-level projection на
сохранённом GIA failure. Проверить `native-checks.json.ok`, не только exitcode
профайлера. До deploy проверить новый DLL SHA и отсутствие живого UE; после
deploy обновить SDF binary fingerprint отдельным bone-field audit. Ни одна
из этих операций пока не выполнена для32. Дальше повторить reference-only
WristCutGIA контроль; крайние15/160° не принимать без устранения описанных
несовместимых hard boundaries. Не перезапускать полный authoring/tetwild.

Продолжение без UE: исходники подключают `projection_passes` и `relaxation`
из scene manifest к нативным installers; для старых default1 вызывается
прежняя сигнатура, deployed DLL31 не требует новых аргументов. Для multi-pass
проверяется фактически возвращённый `projection_pass_limit`. C++ contact Audit
получил явные relaxation/GIA settings. Host fixture дополнена isolated
contact controls relaxation1/0,5 и сохраняет `coupled-projection.json` до
assert, чтобы не потерять численные результаты отказа. Всё это **pending
BUILD32**, не нативный pass.

Отдельная stage `wrist-cut-contact-multipass`/case `WristCutGIAReferenceMulti`
готовит только reference на тех же5269pins/rest/tets/материале/контакте:
единственная изменённая физическая настройка —8проходов volume floor вместо1.
Relaxation остаётся1; никакие отсутствующие слои/кеш/ML не подставляются.
Stage пока **не запускалась**, её новая карта/scene ещё не существуют.
Сначала собрать32 и пройти Host fixture/SDF audit, затем:

```powershell
.venv/Scripts/python.exe scripts/view_emil_process.py --author-stage wrist-cut-contact-multipass --native-checks --cores 2 --fps 30 --output .cache/unreal/rig-process-wrist-contact-multipass-scene-01
.venv/Scripts/python.exe scripts/view_emil_process.py --solve-muscles --native-checks --native-case WristCutGIAReferenceMulti --cores 6 --fps 30 --output .cache/unreal/rig-process-wrist-contact-multipass-solve-01
```

Проверены `py_compile`5изменённых Python scripts и CLI `--help`; реальная
native fixture/сцена ещё не проверены. Ресурсный preflight повторно показал
RAM6,652GiB, но commit только1,444GiB; живых UE/cl/dotnet нет. Условие
продолжения — наличие **обоих** резервов, не только освобождение working set.

**Продолжение заблокировано ресурсами.** В трёх последовательных goal turns
резерв commit оставался ниже6GiB. Последняя проверка: RAM6,754GiB,
commit1,571GiB; MK12 PID19524 занимает13,2GiB working set. Живых
UnrealEditor/cl/dotnet нет; последний guarded UE terminal/children0.
Подготовка source/CLI/offline-аудитов завершена, следующий значимый шаг —
реальная BUILD32/Host fixture, которой сейчас мешает внешний расход памяти.
Не добавлять непроверенные слои/кеш/ML ради обхода этой зависимости и не
ослаблять guard. После освобождения памяти возобновить с BUILD32 по командам
выше, не повторять исходный authoring. Goal переведён в blocked, не complete.

## Новый процесс: полный костный стенд и расчётные мышцы — 2026-12-06

**Новая итерация `BoneFootprints`:** read-only выгрузка настоящих поверхностей
костей (`rig-process-bone-surfaces-01`) позволила проверить выбранные нами
крепления. У прежней кисти Biceps/Insertion расстояние до лучевой кости
min/median/max **3,725/4,122/4,725 см**. Это наша ошибочная область выбора,
а не отсутствие подходящего участка в Emil: другая часть той же неизменённой
мышцы подходит к исходной лучевой кости на доли миллиметра.

`python3 -m scripts.plan_emil_bone_footprints` сохраняет явные назначения
мышца→кость и выбирает частицы не дальше0,4см от настоящих bone triangles.
Бицепс: начало у лопатки13точек, дистальное крепление у лучевой кости15точек,
median gap0,160см/max0,400см. BRA/TRI используют humerus/scapula→ulna.
Это воспроизводимый авторинг по близости, **не поставленная анатомическая
разметка и не доказательство анатомической точности**. Вершины не перемещались.
Конкурирующие близкие кости разрешаются по расстоянию;5proximal TRI-medial
точек, соседних в тетрах с insertion, освобождены для конечной ширины перехода.
`rig-process-bone-footprints-prepare-03` пересчитал native fiber fields и все5
activation groups; полностью hard tets проходят15–160°. Сетка, массы,
Young и fascia не изменены; Poisson0,49 сохранён.
`solve-01` прошёл reference/75°, но монитор остановил его на `monitor_stall`
(interval11,28s; freeRAM16,92GiB; peakjob3,191GiB). Ограничения не ослаблены:
`solve-02` с10CPU остановлен геометрическим gate на120°: raw minJ−0,33022,
maximum inverted2, всего3разных bad cell IDs40825/42184/42581, всеBRA.
Два отрицательных финальных тетра расположены у insertion; один transient
у proximal hard boundary восстановил знак. Это не готовый teacher.
`BoneFootprintsBones` на тех же inputs с12bone hulls дал тот же отказ;
реальное действие контактов ещё отдельно проверяется tiny-sphere probe,
одного наличия collider actors в level недостаточно для такого утверждения.
`BoneFootprintsGuided` сохраняет bone-proximity assignments, но освобождает
исходный artist-blended переход у origin (BRA68/TRImed43точки) и distal
сгибателей (BIC1/BRA6). Направления волокон пересчитаны, rest/material/fascia
не изменены. Olecranon insertion трицепсов остаётся явным выбором по bone
surface: одни skin weights не являются анатомической картой. FEM идёт отдельно.
На source75° из первого запуска отдельно
показан только бицепс с костями (`bone-footprints-biceps-review-01`), actual
front/back elbow PNG просмотрены: видны узкий ход к radius и отдельная широкая
поверхность на медиальной стороне. Крепление на больших углах ещё не принято.
`python3 -m pytest -q tests/test_emil_attachment_plan.py
tests/test_emil_contact_mask.py tests/test_emil_surface_intersections.py` —
5passed; новые авторинг/launcher/planner файлы прошли `py_compile`.
Первые две authoring-попытки отклонены **до** FEM: сначала преждевременно
выставленный конечный KinematicWeight сохранял старую кость32точек, затем
preflight обнаружил конфликт proximal/distal в одной hard ячейке. Оба gate
сработали; ошибочные варианты не использовались для расчёта или ML.

`rig-process-source-hinge-audit-01` read-only прочитал101raw pose исходного
`ANIM_Emil_liftWeights` (13,9667s). Основная SVDось угловых приращений отличается
от нашей на11,29°, но клип содержит сложное3Dдвижение: axes разбросаны до45,8°.
Наша ось совпадает с исходной **Z-axis humerus_r** в пределах0,000008°;
сZulna_r различие3,21°. Это не доказанная ошибка шарнира и не основание
перестраивать его по одной средней оси клипа. Кинематика стенда не изменена.

`rig-process-fat-source-01` подготовил отдельно только исходную правую Fat
surface:96887vertices/193774triangles, closed/1component. Сохранены исходная
детализация и3записанные shoulder cut planes; explicit simplification=False.
Native Fat solver и skin stage не запускались. Параллельная подготовка с2CPU
сохранила freeRAM13,91GiB/peakjob3,087GiB/52°C.

**Исправлена ошибка источника transition weights:** в новой сборке вызов
`source_guided_frontier` получил веса **автоматического bone binding**,
а не исходные artist skin weights мышц. Поэтому pure-ulna автоматические
привязки скрывали смешанную переходную область исходного Emil.
У трёх hard corners первой плохой ячейки22303 оригинальная moving fraction
составляет0,8813/0,8362/0,8212, а automatic map содержит толькоulna_r1,0.
Это ошибка нашей классификации перехода; сами source weights не являются
калиброванной анатомической картой прикреплений.

Свежий read-only export `rig-process-source-skin-weights-02` сохранил оригинальные
17885 source vertices/35650 faces с весами и87 named bones. Иерархии совпадают,
но сериализованный порядок части лицевых/пальцевых костей различается;
семейства движения сопоставляются **по именам**. Projected source weights
ищутся только внутри собственной исходной мышцы. План из245 освобождаемых
automatic pins сохраняет900 явных endpoint vertices всех5 активных мышц;
останется5462hard pins. Native `source-transition-prepare-01` подтвердил
только эту правку KinematicWeight,9253полностью hard tets проходят15–160°.
Rest geometry, материал, массы, fascia и BoneIndices/Weights не изменены.
`rig-process-source-transition-solve-01` сошёлся в reference/75°/120°:
4000/10000/13000GS, own-muscle surface crossings0. Ранее120° не проходил.
На переходе к142,4° осталась1инверсия (cell42488/Geometry25/Brachialis),
103raw samples,minJ−0,13017. У двух hard corners исходная moving fraction
0,94/0,90: они попали в нашу явную12%cap, которую предыдущий контроль
защищал от освобождения. Поэтому это ещё не принятый teacher.
`rig-process-source-transition-review-01`: настоящие кадры120° и диагностического
несошедшегося142,4°, front/back иwhole/elbow, просмотрены; cyan выделяет
идентичность Geometry24, а не активацию. Дистальная широкая часть бицепса
по-прежнему огибает предплечье; одно исправление automatic pins недостаточно.

Контроли, законченные перед этим: `FullBones` тоже дал2инверсии на120°;
`FullBulkSettled` продолжил исходную пробу после раннего отрицательногоJ
до равновесия11000GS. Две ячейки остались отрицательными (raw minJ−0,13438),
плюс67strict own-muscle crossing pairs вGeometry9/11/12/13. Это устойчивый
дефект конечной формы, а не только временный шаг перехода.
`LumpedMass` сошёлся на120° за16000GS:201raw samples,minJ0,11631,
0инверсий; но те же67own-muscle crossings остались. Он тоже отклонён.
Изменение масштаба масс/пружин убрало знаковую инверсию, не исправило поверхность.

**Предыдущий контроль `FullBulkSOR` тоже не принят:** reference,75°/a0,
75°/Biceps1,75°/a0 сошлись (4000/11000/9000/10000GS). На120° ранний gate
остановил расчёт:2инверсии,147raw samples,minJ−0,13437. Первая плохая ячейка
22303/Geometry9, reference centre[−41,345;−0,370;119,439]см:3hard corners
одной кости45 и1свободная. Это не конфликт двух жёстких костей внутри ячейки.
`analyze_emil_process_native` подтвердил actual pins <0,000123см.

На одинаковых75° настоящий native бицепс меняется от активации:
boundary RMS1,735см/max3,107см; principal longitudinal spread11,764→10,745см,
transverse1,781→1,877см/1,051→1,151см, объём325,895→327,463см³.
Крупные планы a0/a1 спереди и сзади просмотрены в
`rig-process-biceps-response-review-01`: брюшко действительно становится
короче/толще, **но у дистального участка видны пересечения с соседними тканями**.
В elbow ROI strict inter-muscle pairs198reference→589на75°/a0→792на75°/a1;
внутри каждой отдельной мышцы0. Поэтому одного теста own-muscle crossings мало.
Число пар не является глубиной проникновения или мерой анатомической ошибки.
Параллельный read-only replay с2CPU и native solve с12CPU сохранили
минимум свободнойRAM15,00GiB; viewer peak2,706GiB/VRAM1923MiB/53°C.

В поставляемом C++ найдено конкретное несоответствие контактного Hessian:
`ComputeCollisionWCDataSimplified` берёт `SingleWeights` первой стороны для
точки второй стороны, тогда как residual использует `SingleSecondWeights`.
Для triangle–point контакта должен использоваться вес точки1, а не первый
barycentric weight. Предложенная однострочная правка
`ue-5.8-flesh-contact-hessian.patch` прошла `git apply --check` против
установленного source tree. **Бинарник не изменён.** Исходник отдельной
native-fixture `integrations/unreal/native/MyoFleshNative` пока не собран:
UBT build05 остановился на отсутствии Win64 SDK10.0.19041.0.
Это source-level finding, а не выполненная native regression или доказательство,
что именно он объясняет все срывы контактов.

Новый `AirGap` использует штатный `CreateAirVolumeConstraint` вместо spring
collision:4823 связи, search1см/stiffness100000, min rest volume0,0005905см³.
Реальные тетры, точки, массы, material и pins неизменны. Ядро штрафует квадрат
отклонения от reference gap volume; несмотря на имя UnilateralVolume, оно
не является бесконечным барьером инверсий. `rig-process-air-gap-solve-01`
сошёлся в reference/75°/a1/a0, но остановился на120° с2инверсиями:
143raw samples,minJ−0,08260,pin error<0,000123см. Кадры a1 и несошедшегося
120° с двух сторон/двух дистанций реально просмотрены в
`rig-process-air-gap-review-01`: остаются сильные изгибы мышц предплечья
и огибание/пересечения в дистальном участке. Этот контроль отклонён.
Возврат к75°/a0 послеa1 обратим: max boundary error0,00434см (уFullBulkSOR
0,00707см); это проверка повторяемости состояния, не качества глубокого сгиба.
Production teacher/ML по-прежнему запрещены до геометрической приёмки.

`rig-process-lumped-mass-prepare-03` прошёл полную проверку массива Mass по
обычному распределениюρV/4 на четыре угла каждого тетраэдра: убрать измеренный
4×factor, а baked fascia K уменьшить тем же фактором. Все реальные вершины,
тетры, Young/Poisson и hard pins неизменны. Не называть полученные внутренние
величины массой конечности MuJoCo или анатомической SI-калибровкой.
Первые две authoring-попытки отклонены **до** FEM: PaintWeightMap зажимал значения
в[0,1], а FloatArrayNormalize давал пустой выход, и TypedSetter оставлял
исходный атрибут. ВV3 использованы native GetTyped → MakeFloatArray(.25) +
SumScalarField(Multiply) → SetTyped; сохранённые числа проверены целиком.
Native `LumpedMass` завершён с указанным выше отказом поверхности.
`FasciaSliding` подготовлен отдельно: только11908
IsAnisotropic false→true, остальные физические данные неизменны; FEM ещё не запущен.
`FullBones` проверяет native bone collision без spring contacts. В этих новых
контролях глубокие углы поставлены перед повторными contraction cycles,
чтобы не тратить расчёт на уже известный перед ними отказ120°.

**Актуальный результат native FEM:** первая полная мышечная сборка не принята.
`rig-process-muscle-solve-03` сохранил reference/75/120/142,4/160°; проба
остановлена после отказа surface gate. Raw USD восстановлен отдельным
NullRHI чтением без повторения FEM (`rig-process-muscle-recover-01`):
120 raw samples, max 72 inverted tets, min J −2,47805. Первые инверсии —
raw sample32, до конечной позы120°. На 120° есть 33 инверсии, на160° — 66;
native внутри-мышечных пересечений в локальном тесте соответственно217/401.
Attachment error при этом <0,000123 см. Значит исправления креплений
не решили свободную деформацию. Production teacher и ML не запускались.

Фактические native границы просмотрены в UE без нового расчёта:
`.cache/unreal/rig-process-muscle-review-01/`, reference/120/160° спереди/сзади.
У локтя остаются заломы. Первая серия дала9 из10 файлов; report ошибочно
не проверял наличие каждого PNG. Для следующих серий добавлены ожидание
реального файла, стартовый прогрев и более близкая камера. Первый кадр
старой серии серый из-за незавершённых шейдеров, последующие красные.
Наличие красивого общего силуэта не отменяет обнаруженные инверсии.

Изолированный бицепс использует **те же**1812 частиц/5291 тетраэдр и те же
274 endpoint pins; без fascia springs (`rig-process-biceps-solve-01`).
Reference сошёлся, на75° drift0,00713 см/1000GS не прошёл порог0,005 за50000GS.
116raw samples без инверсий, minJ0,92714. Это незавершённый контроль,
а не готовая мышца.

`rig-process-biceps-contact-solve-01`: native self-contact, радиус0,2 см,
NRingExcluded3, default SOR1,6 — разрушение уже в reference: 2378 инверсий,
max dx skips1023, minJ около−1,09e11. Нулевой радиус
(`rig-process-biceps-zero-solve-01`) не дал геометрической неустойчивости:
8raw samples, minJ0,999655,0инверсий; report завершился из-за краткого Windows
file-lock при записи JSON, а не из-за FEM. В writer добавлен ограниченный retry.
Без SOR (`rig-process-biceps-nosor-solve-01`) взрыва нет, но reference
осциллирует: drift0,08495см/1000GS после44000GS; остановлено через собственный
`native-stop.json`. 98raw samples,0инверсий,minJ0,07399. Одного отключения SOR мало.

Разбор исходного `TriangleMesh::PointClosestTriangleQuery` и исходной геометрии
выявил 79 reference-proximate query points; у78 ближайшая грань даёт negative
Phi ещё без деформации. Минимальный зазор0,09802 см при радиусе0,2см.
Все3150 native faces направлены внутрь, как ожидает этот код; переворота
нормалей здесь нет. Нельзя объявлять эти силы доказанным дефектом решателя:
радиус/исключения контактных пар не согласованы с тонкими исходными участками.

`scripts.emil_contact_mask` строит консервативную маску: free surface points
без reference-proximity запросов;1267 из1577 boundary vertices активны.
Тонкие исключённые регионы требуют отдельной настройки контактов.
`rig-process-biceps-masked-prepare-01` подтвердил native mask и неизменность
геометрии/тетров/масс/material/hard mask. `rig-process-biceps-masked-solve-01`
сошёлся в reference и75° (16000GS на75°). На120° не сошёлся за100000GS:
drift0,006945см/1000GS;273raw samples,minJ0,32735,0инверсий.
За последние20000GS тело сместилось до0,1294см (RMS0,07597см):
это не основание просто ослабить порог сходимости.
Проверка маски и прежних attachment regressions: **6 passed**,0,20с
(`pytest-native-authoring-03`).

Кинематические столкновители костей созданы из трёх исходных компонентов:
humerus/radius/ulna, по4 native convex hulls; геометрия отображаемых костей
не менялась. Проверка socket transforms на всём диапазоне дала ошибку
<0,000254см (`rig-process-biceps-bones-sor-prepare-01`). Это проверка
движения прокси, не точности контакта с их выпуклым приближением.
`rig-process-biceps-bones-solve-01`: masked contact,безSOR,те же материалы;
reference/75° сошлись,120° не сошёлся за100000GS (drift0,007008см),
273samples,minJ0,34062,0инверсий. Одни столкновители костей сходимость не исправили.
Возврат SOR1,6 ухудшил стоимость75° до67000GS; этот контроль остановлен
собственным `native-stop.json` после75°, не завершённый диапазон.

`rig-process-full-contact-solve-01`: все30 мышц, прежняя fascia,
Poisson0,49 вместо0,3, консервативная reference mask (8144 free queries),
native contact0,2см/500,безSOR,12 convex proxies. Reference сошёлся и прошёл
own-muscle surface gate. Первый шаг движения к75° привёл к массовому
численному срыву:18raw samples,max16300inverted,minJ−2,425e10.
Первый испорченный raw sample11 уже имеет2151инверсию во многих Geometry.
Эту сборку нельзя использовать для кеша/ML. Контроль с тем же frozen
материалом и креплениями без обоих видов контакта — `FullBulk` — запущен
отдельно. Он остановлен для оценки стоимости сходимости на13000GS/75°:
drift0,03278см/1000GS, равновесие не принято.43raw samples,minJ0,80539,
0инверсий; на последнем несошедшемся75° нет strict crossings внутри каждой
из30 мышц. Кадры спереди/сзади просмотрены в `rig-process-full-bulk-review-01`;
они показывают фактические частицы, без нового FEM. Верх плечевого пояса
в крупном плане частично обрезан; следующие серии разделены на полный вид
и отдельный локтевой крупный план. `FullBulkSOR` меняет только SOR и добавляет
проверку бицепса при фиксированных75° до глубокого сгиба; проба запущена
на всех12CPU под прежними8GiB/6GiB. При каждом checkpoint дополнительно
проверяются18828 полностью поверхностных тетраэдров; полный raw J audit
всё равно обязателен, остальные ячейки этой ранней проверкой не покрываются.

Дополнительный source-аудит: качество1812/5291 frozen biceps particles/tets
min0,3765,median0,7668; положительные rest volumes. Причины повторять
тетраэдрализацию из-за вырожденных исходных ячеек не найдено.
Установленный `SetFleshDefaultProperties` в этой сборке суммирует
`Density*Volume/4` каждого тетраэдра четыре раза (по спискам incident vertices).
В frozen бицепсе сумма Mass=1303788,8 при объёме325,9472см³ и Density1000,
т.е.4×Density×Volume. Это внутренние величины визуального Flesh-контроля,
не масса руки MuJoCo. Контактная и fascia stiffness умножаются на эти Mass;
поэтому один численный параметр stiffness без материала/единиц недостаточен.
Причинная роль этого масштаба в срыве пока не доказана; массы не исправлялись
скрытой правкой и в MuJoCo не переносились.

**Клавиатура проверена настоящими событиями окна:**
`python3 scripts/view_emil_process.py --keyboard-test --cores 4 --fps 30`,
output `rig-process-keyboard-01`.
WM_KEYDOWN/UP отправлены только HWND процесса из guarded job на Codex desktop.
A/W/Q меняют orbit/pitch/zoom, R возвращает245см/0°/5°; режим4 сохраняет камеру
и остановленное simulation_time0,22с. +/- меняют запрос груза на0,5кг;
Esc завершает игру. Настоящий HUD-кадр `keyboard-window.png` просмотрен.
Пиковые job commit2,678GiB/VRAM1538MiB, минимум свободнойRAM17,74GiB.

`rig-process-game-axes-01`: finite live viewer после добавления реальных
геометрических маркеров осей, кадр `stage1-4-window.png` просмотрен.
Оси вычислены из actual MuJoCo hinge и собственного Emil hinge; отражение
angular axis проверено через finite-difference реального движения кисти.
Жёсткое совмещение по elbow/shoulder/wrist plane оставляет10,302° между
осями: при разных исходных моделях нельзя называть этот overlay точной
анатомической регистрацией. Это видимое/измеримое ограничение, не изменение
физического q или новая позная подгонка. Пик job2,723GiB/VRAM1525MiB/51°C.
`pytest-native-authoring-05`:5passed,4deselected,0,74с (контактная маска,
attachment regressions, actual physics debug/axis contract).

Проверка кадров отклонила V1 костей: исходный `skm_emil_skeleton` полного
ML Deformer Sample не содержит геометрии предплечья и плечевого пояса.
Это подтверждено кадром самого исходника, без нашего выделения:
`.cache/unreal/rig-source-bones-probe-01/`. Численные bone transforms были
корректны, но не доказывали полноту отображаемой геометрии.

15 оригинальных файлов Flesh-урока перенесены в отдельный sample-проект:
104469629 байт, все SHA256 совпадают с исходным provenance. Готовые Flesh,
кеши и ML старого стенда не переносились. V2 костей содержит 25 целых частей,
11724 вершины / 23348 треугольников, все 87 костей; исключён двусторонний торс.
Native reference/kinematics: `rig-process-right-bones-v2-02`, 15–160°,
ошибка <0,009°. Локальные reference translations сохранены до 3,2e−8 см.
Девять суставов tutorial/full sample совпадают в пределах 0,00012 см.

Подготовка игрового стенда: `rig-process-prepare-04`. Запуск
`python3 scripts/view_emil_process.py --test --cores 4 --fps 30 --output
.cache/unreal/rig-process-game-03` завершился успешно: 640 физических пакетов,
max angle error 0,01132°, 6 кадров без HUD и 6 кадров окна с HUD. Просмотрены
реальные кадры сгиба/разгиба и MuJoCo overlay: предплечье и плечевой пояс есть,
кость остаётся соединённой. Проверена фикстура WASD/QE/reset, а не доставка
клавиш ОС. Режимы Fat/Skin честно помечены pending. Цвет путей использует
явную карту muscle→tendon ID и реальные physical activations.

Пиковые значения игрового теста: job commit 2,603 GiB, VRAM 1660 MiB,
GPU 53°C, минимум свободной RAM 16,35 GiB. Ограничения 8/6 GiB сохранены.
Снимки временно снижают FPS; этот тест не является замером производительности
полного мышечного стенда.

Исходные мышцы: `rig-process-muscle-source-01`, 30 целых поверхностей,
17885 вершин / 35650 треугольников; без упрощения/пересчёта skin weights.
Два изолированных треугольника source90/91 исключены из объёмного расчёта.
`rig-process-muscle-volume-01`: native TetWild defaults, 18806 частиц,
54325 тетраэдров, 30 отдельных Geometry. Frozen checkpoint сохранён;
ради кадров повторная тетраэдрализация не нужна.

Автоматический bone binding 0,8 см создал конфликтующие жёсткие области.
Первая явная сборка отклонена hard-pin sweep: 35 полностью закреплённых
ячеек пересекали две жёсткие группы локтя, в пяти passive Geometry.
В V2 освобождены 102 автоматические mixed/transition pins; пяти активным
мышцам явно заданы origin/insertion, брюшки свободны. Проверены все пары
bone/weight, 5707 hard pins, полный hard-pin sweep 15–160° прошёл.
`rig-process-muscle-attachments-03`. Это только совместимость заданных
креплений, не приёмка FEM или анатомической разметки.

`rig-process-muscle-active-01`: native fiber field и 5 независимых
MuscleActivation (бицепс, brachialis, три головки трицепса); rest particles,
тетры, массы, stiffness и hard mask не изменены добавлением активаций.
`rig-process-muscle-scene-01`: собственная конечная native probe-сцена.
Следующий gate — реальный расчёт и кадры, включая глубокий сгиб и независимое
сокращение при фиксированном угле. Production dataset/ML пока запрещены.

Проверка Python после добавления явной muscle→tendon карты:
`python3 -m pytest -q --maxfail=1 --tb=short --basetemp
D:/myo/.cache/pytest-rig-process-01`: **249 passed, 3 skipped**, 6 warnings,
92,95 с. Первый запуск с системной temporary directory дал permission errors;
повтор с workspace basetemp прошёл. Изменений уравнений физики нет.

## Требования стендов и начало процесса со скелета — 2026-12-06

Зафиксированы в [инструкции](unreal-muscle-rig-workflow.md): обязательная
клавиатурная камера (A/D обход, W/S наклон, Q/E масштаб, R сброс), мышь
дополнительно; режимы 1 мышцы/кости, 2 подкожный слой, 3 кожа, 4 прозрачная
визуальная анатомия с наложением костей MuJoCo, его мышечных путей и активаций.
Это требования, не заявление об их реализации в текущих viewer.

Продолжена первая стадия процесса без Flesh, ML, графики и изменения физики:

- `emil-process-source-audit-02`: native UE NullRHI прочитал source refs;
  visible bones =87, body =91, driver =69. Body/bones используют SK_Emil;
  driver — SK_Emil_Driver и суффикс `_drv`. Для body/bones девять общих
  right-arm pivots совпали с max difference 0,000399938 см. Явное сопоставление
  пяти основных driver-имён даёт max position difference 0,000049323 см.
  В исходном UE registry нет Flesh/Dataflow asset; готовые отдельные мышечные
  поверхности в этом реестре не найдены, есть muscle cinematic Geometry Cache.
  ArtSource simulation rig не проверялся.
- `emil-process-skeleton-check-03`: оригинальный костный меш и отдельная
  последовательность `/Game/MyoArmRigProcess/Skeleton/A_RightElbow` прошли
  native проверку 15/75/120/142,4/160°, exit0. Изменяется только локальный
  поворот ulna_r; остальные локальные reference tracks сохраняются.
- `emil-process-right-bones-01`: выбраны 21 целый source-компонент, чьи
  положительные skin weights принадлежат поддереву clavicle_r; неоднозначных
  компонентов 0. Производный SK_RightArmBones: 7897 вершин, 15710 треугольников,
  все87 reference bones. Локальные reference позиции совпадают точно;
  проверены родители, вращения и масштабы. Native сгибание выделенного меша
  прошло; это не подтверждает анатомическую корректность поверхностей сустава.
- Воспроизводимая команда
  `python3 scripts/view_emil_full_sample.py --process-stage right-bones --cores 4 --fps 30 --output .cache/unreal/emil-process-right-bones-reuse-01`:
  completed / exit0, SHA-256 исходника и производного asset совпали с checkpoint,
  `reused_verified_derivative=True`, повторной нарезки/пересборки меша не было.
  Все87 bones, 5 поз, max angle error 0,008524°, max fixed elbow displacement
  0,000050980 см, погрешность длины предплечья на уровне double roundoff.
  Peak job 2,283 GiB, min free RAM 16,90 GiB; после проверки процессов 0.

Первая source-проба ожидала twist bones и на driver остановилась; аудит
исправлен, чтобы явно фиксировать отсутствующие имена и проверять `_drv`
соответствия. Первая попытка skeletal check использовала недоступный атрибут
AnimSequence.skeleton; исправлено на editor property. Затем native проверки
прошли. Старые viewer и anatomy assets не менялись. py_compile и diff --check
выполнены для новых модулей/документов. Следующая приёмка — визуальные кости
и совмещение MuJoCo; сквозной процесс до Flesh/ML ещё не принят.

## Уточнение результата работы: воспроизводимый мышечный риг — 2026-12-06

Владелец уточнил, что нужен процесс получения ригов мышечного тела, а не
готовая ML-модель руки. Зафиксирована полная цепочка: исходные данные и
авторинг креплений/волокон/контактов → тканевый решатель с активацией →
проверенная деформация → синхронный кеш поз/активаций и геометрии → обучение
собственного ML Deformer → работа от MuJoCo. Первый участок — правая рука;
слои проверяются от скелета до кожи. Достаточна квазистатика. Проверка готовой
skin-сети не подтверждает сквозной процесс; его приёмка остаётся открытой.
Обновлены AGENTS.md, roadmap и инструкции по ригу/семплу. Изменена только
документация, решатель и обучение в этом уточнении не запускались.

## Исправление последовательности стенда — 2026-12-06

Владелец уточнил порядок: **скелет → мышцы → подкожный жир → кожа**.
Предыдущая попытка начала с доступной готовой skin ML-модели и тем самым
обошла проверку нижележащих слоёв. Это ошибка выбора этапа, а не завершение
мышечного стенда. Skin-only viewer и его реальные проверки ниже сохраняются
как побочный эксперимент. Следующий этап — исходный скелет правой руки,
суставные центры, ось сгибания и перенос физического угла MuJoCo; далее мышцы
с креплениями и активацией, затем жир и кожа. Обновлены AGENTS.md и инструкции.
В этом уточнении изменена только документация; UE и симуляции не запускались.

## Полный Emil: отдельная правая рука, ML и MuJoCo — 2026-12-06

Создан отдельный `view-emil-full-sample.cmd` / `/Game/MyoFullSample/ArmBench/`.
Старый viewer не менялся. Исходные body mesh, skin weights, LBS graph и обученная
модель сохранены; 6 основных source assets совпали SHA-256 с VaultCache.
Right-arm mask меняет видимость в клоне материала, не топологию. Source root
quaternion уже identity. Рабочий класс asset с именем `MLD_NMMl_flesh_upperBody`
— **NearestNeighborModel**, а не NeuralMorphModel. 91 кость исходного body,
15 входных костей модели, 0 кривых. Muscle layer полного sample — записанный
Geometry Cache; интерактивные muscles/fat и независимая активация не реализованы.
MuJoCo передаёт угол, реальные активации остаются в телеметрии; визуальных сил
в физику нет. Стенд использует нашу 1-DOF последовательность с исходными
reference transforms и поворотом ulna_r; это не весь исходный Control Rig.

Проверки:

- `python3 scripts/view_emil_full_sample.py --testing --cores 4 --fps 30 --output .cache/unreal/full-sample-game-02`:
  физическая проба 30 с / 898 пакетов, 30,004–141,135°, max angle error
  0,012014°, около 30 FPS, peak job 3,285 GiB. Тогда source ML-компонент ещё
  не восстанавливался после загрузки карты: это проверка физического движения,
  **не** доказательство ML. Исправлена проверка ожидаемого имени карты в guard.
- `python3 scripts/view_emil_full_sample.py --testing --output .cache/unreal/full-sample-game-04`:
  completed / exit0 / target_map_loaded=True, native NearestNeighborModelInstance
  привязан к исходному body; 1395 пакетов за 30 с, 30,005–141,135°,
  max error **0,012382°**. Команды 30→120→145→75°, груз 0→2→0 кг;
  сохранены 5 игровых кадров. 12 CPU / normal / cap60, последнее окно
  49,40 FPS / 20,24 мс, включая диагностические HighResShot; peak job 3,377 GiB,
  min free RAM 15,17 GiB, VRAM 2303 MiB, max GPU40%, 53 °C.
- `python3 scripts/view_emil_full_sample.py --pose-probe --cores 4 --fps 30 --output .cache/unreal/full-sample-pose-probe-01`:
  completed / exit0; 16 настоящих GPU-кадров при 75 / 120 / 142,4 / 160°,
  два ракурса, ML1/0. Это явно **renderer_pose_fixture_no_physics**, а не
  искусственно зафиксированный физический сустав. Фактические углы:
  74,993052 / 119,999875 / 142,391551 / 160,007676°.
  При held pose и отключённом TAA пары отличаются на 14583–26628 пикселей
  с max RGB delta>6, mean absolute RGB delta 0,427–0,799. Модель действительно
  меняет изображение. Peak job 3,052 GiB.
- Повтор `.cache/unreal/full-sample-pose-probe-02` после улучшения света
  обратного ракурса: все 16 кадров / exit0, peak job 3,068 GiB, min free RAM
  15,48 GiB, max VRAM2316 MiB / 53 °C. Просмотрены 142,4° спереди и 160°
  с двух сторон. Видимого разрыва поверхности не обнаружено; острый залом
  внутри локтя остаётся. Качество 160° не принято, область обучающего ROM
  относительно нашей hinge-траектории ещё не установлена.

- Финальная повторная сборка:
  `python3 scripts/view_emil_full_sample.py --prepare --cores 4 --fps 30 --output .cache/unreal/full-sample-prepare-03`:
  все 5 этапов / completed / exit0, штатное закрытие через quit_editor,
  peak job 4,017 GiB. Две ранние prepare-пробы сохранили assets, но ожидали
  закрытия: игровая команда quit не закрывала редактор; исправлено на
  публичный SystemLibrary.quit_editor.
- Финальный viewer после улучшения камеры/света:
  `python3 scripts/view_emil_full_sample.py --testing --output .cache/unreal/full-sample-game-05`:
  completed / exit0 / target_map_loaded=True / 1393 пакета, max angle error
  0,012382°, peak job 3,387 GiB, min free RAM 15,14 GiB, VRAM2302 MiB / 51 °C.
  Измерено 59,93 FPS в обычном двухсекундном окне и 49,38 FPS в последнем
  окне с диагностическим кадром; GPU кратковременно до95%. Сохранены 5 кадров.
  При завершении active_processes_after_stop=0, проверочные движки и MuJoCo
  больше не работают. Повторный SHA-256 исходных 6 assets совпал с VaultCache.

Важные исправления диагностики: OverrideAnimationData сам не заменил ранее
инициализированный SingleNode asset — нужна явная set_animation_asset.
Python AddComponentByClass не сохранил ML-компонент в карте: runtime теперь
создаёт его при отсутствии и проверяет binding. Редакторский `ensure_model`
делает то же самое. Слабые ML0/1 различия из `editor-06/verified-images`
получены **без компонента** и не считаются доказательством ML; авторитетны
только две завершённые игровые pose-probe выше. Automation screenshot
асинхронный: нельзя менять позу до появления готового PNG. Игровая проба
удерживает кадр до сохранения файла.

Длительные editor-05/editor-06 остановлены guard при 7,20/7,33 GiB job commit.
Full Main в editor-04 также не прошёл лимит job/commit; сообщение D3D12
OutOfVideoMemory не доказывает нехватку VRAM (локальное использование было
около 1,6 GiB). Лимиты не повышались. Рабочие игровые пробы укладываются
в 3,1–3,4 GiB. Первые bootstrap-попытки game-01/game-03 выявили относительный
output path, отсутствие UnrealEditorSubsystem в игре и недоступность editor
property deformer_asset: используются абсолютные пути, явный world object
и публичный get_deformer_asset. Launcher проверяет не только exit0 UE,
но и итоговый report, чтобы ошибка Python не выглядела успешным запуском.

Houdini/Adonis/Flesh simulation/новое ML training не запускались. Прошли
py_compile новых модулей и diff --check. Физические законы не менялись;
проверялись настоящий MuJoCo child, нативные позы, GPU-кадры и расход ресурсов.
Подробности и управление: [emil-full-sample.md](emil-full-sample.md).

## Полный Emil: получение и NullRHI audit — 2026-12-06

Владелец поручил дождаться загрузки и самостоятельно попробовать стенд руки
с MuJoCo, не запуская Houdini/Adonis. Launcher: скачивание OK 08:55 UTC,
копирование проекта завершено 09:01 UTC; 382 исходных файла / 41 356 775 114
байт, единственное принятое различие копии — добавленный ProjectID в ini.
Первую UE-попытку остановили до инициализации: файл uproject появился раньше
завершения копирования. Дальнейший запуск проверяет полноту входных файлов.

`python3 .cache/unreal/full-sample-run.py data/epic/MLDeformerSample/MLDeformerSample.uproject --output .cache/unreal/full-sample-audit-02 --audit .cache/unreal/full-sample-audit.py`
завершился с кодом 0, 360 Game assets, 66 с, peak job 1,81 GiB,
min free RAM 16,27 GiB. Registry tags основного flesh NMM: trained=True,
15 bones, **0 curves**, 129 morphs; независимую активацию они не обеспечивают.
Нативные кеши не загружались, симуляция/обучение не запускались.

Графическая сессия готовится отдельно. Ранний старт не прошёл из-за записи
shader transfer в недоступную C:-папку; рабочая папка явно задана в workspace.
Следующий bootstrap остановлен после обнаружения повторного ExecCmds;
в launcher оставлена одна команда с Python-очередью. Эти попытки не являются
свидетельством поломки геометрии семпла.

## Исследование жалоб на полный Emil sample — 2026-12-06

Пока владелец скачивает проект, проверены сообщения Epic Forums о сильных
ML-искажениях в UE5.6/5.7, руководство Kosuke Iwasaki (root bone + retraining)
и комментарий Matt Stoneham о необходимости обновить sample. Скриншот
вторичной ошибки 5.7 скачан и прочитан; read-only исходники установленного
5.8 связывают `Skeletal Mesh asset needs to be reimported` с отсутствием
SourceGeometryParts в MeshDescription. Это не установленная причина исходных
искажений. Подробные ссылки и границы доказательств —
[emil-full-sample.md](emil-full-sample.md#сообщения-о-сломанном-семпле--поиск-2026-12-06).

В публичном changelog обновление 17 июня 2026 без описания. Исправление для
5.8 не подтверждено; запуска скачиваемого sample ещё не было. UE/assets
не менялись; симуляции и обучение не запускались.

## Получение полного ML Deformer Sample — 2026-12-06

Владелец выбрал исходный полный Emil sample и его готовые модели внутри UE.
Позднее уточнил: проверки Houdini и Adonis пока не планировать; при
неприемлемом качестве сначала обсудить результат. Протокол —
[emil-full-sample.md](emil-full-sample.md).

- Read-only инвентаризация установленных Epic manifests: UE 5.8.4, полного
  MLDeformerSample нет в просмотренных проектных каталогах/VaultCache.
  Локальный `FabLibrary/listings_v1.db`, `mode=ro`: 0 library entries.
- Публичные GET к Fab listing и `asset-formats/unreal-engine`: HTTP 200;
  **MLDeformerSample_5.8**, Windows/Mac, ready. Ответы сохранены локально
  в `.cache/unreal/emil-full-*.json`; данные аккаунта не читались.
- По `shutil.disk_usage` при проверке свободно около 157 GiB на C: и
  545 GiB на D:. Издательский размер пакета в публичном ответе не указан.
- Процесс проверки находится на `CodexSandboxDesktop`; пользовательские
  мышь/фокус не переключались. UE, симуляция и training не запускались.
- Подтверждено опубликованное автором наличие Houdini-исходника симуляции
  в ArtSource.zip начиная с семпла 5.3. Фактический состав версии 5.8
  ещё не проверен: владелец получил запрос скачать проект через Launcher.

Это подготовка проверки, не успешный запуск или приёмка геометрии семпла.

## Итог нативных проверок V5 — 2026-12-06

**Геометрия глубокого сгибания ещё не принята.** Исправлены крепления и
перенос; оставшееся смятие включает реальные самопересечения native Fat.
Production teacher и ML не запускались; прежний user viewer сохранён.

- `PaintedBicepsDeep`: все 6 состояний reference/0 →75/0→142,4/0→160/0→160/1→160/0
  сошлись, **4000/8000/14000/11000/73000/64000 GS**. Те же три окна
  <0,005 см, Neo-Hookean/nu=0,49, SOR 1,6, native 5×200. Все **285 raw samples ×
  74869 тетраэдров** без инверсий, min J **0,217597**.
- Аудит всех размеченных концов: max error **0,000066 см**, исходные offset
  сохранены. На одной позе 160° активация меняет native геометрию, объём
  бицепса отклоняется от rest менее 0,42%. Возврат Fat после расслабления
  отличается до 0,512 см — это ограничение текущей постановки.
- `muscles-own-volume-v2` учитывает native sparse GPU indexing. Все 121/22988
  исправленных rows принадлежат своей Geometry; source rest сохранён до
  **0,00002144 см**. Native D3D11/SM5: мышцы 160°/activation1/yaw90 против
  независимой CPU-поверхности — **0 пикселей** разницы силуэта, IoU 1,
  max RGB difference 1; stock shader — 143 пикселя. Исправлен reference-component
  lifecycle; пустой reference первого сравнения отклонён. Цветные кадры Fat,
  Skin и мышц сняты до/во время/после активации.
- Direct native Geometry Cache writer/ML sampler проверен для Fat 96887,
  Muscles V2 17885 и Skin 11141 imported IDs: max ошибки **0,000429912 /
  0,000430643 / 0,000423713 см**, precision 0,0005 см, 3 диагностических кадра.
  Обработаны unused source vertex у мышц и неподвижные mask-zero shoulder
  vertices кожи. Все source meshes, rest/tets и native recordings сохранены.
  CPU LOD read выполняется в NullRHI; D3D11 converter assertion отклонён.
- `python3 -m scripts.analyze_emil_surface_intersections` для Deep + его renderer:
  native Fat crossings по шести позам **0/0/245/537/299/522**,
  render crossings **0/0/935/2205/1396/2242**. Это локальные строгие пересечения
  несоседних triangles около локтя; не все возможные типы контактов.
  Они уже есть в физической границе, не только в shader output.
- `PaintedContact` и `PaintedFatContact` отклонены на инициализации:
  массовые excessive-dx skips >16000/>14000 до первого записанного состояния.
  Второй вариант native-выделяет 7213 Fat collision initiators, все физические
  массивы совпадают с baseline. Оба собственных editor-процесса остановлены;
  незавершённые reports сохранены вместе с отдельными `trial-abort.json`.
  Не являются проверенным способом исправления контактов.
- Финальный компактный suite из восьми модулей (предыдущие 7 +
  `test_emil_surface_intersections.py`): **13 passed, 0,32 с**,
  `OPENBLAS_NUM_THREADS=1`, `--basetemp D:/myo/.cache/pytest-emil-v5-contact-final`.
  Полный suite **241 passed, 3 skipped** ниже запускался до новых регрессий.

Подробности: [emil-inversions.md](emil-inversions.md),
[emil-surface-tears.md](emil-surface-tears.md). Следующая задача — contact
constraints/initialization с проверкой исходной позы, затем повторный native
deep-flexion gate. Положительные J и работающий кеш не заменяют этот этап.

## Пересборка физических креплений Emil — 2026-12-05, в работе

Новая диагностическая ветка `TutorialAlignedV3/AttachmentsV5/VectorFrontier`
сохраняет геометрию, материал и 16769 исходных связей `passive-bound`.
238 hard corners на границах разных костей заменены co-located native
zero-rest bone targets с сохранённой костью и локальным смещением.
5988 остальных hard pins сохранены. Подробнее —
[emil-inversions.md](emil-inversions.md).

- Native перенос authored skin weights Emil был проверен до FEM и отклонён:
  43 полностью закреплённые инверсии на 160°, min J −0,8600.
- `hard_pin_sweep` новой коллекции: 9337 полностью жёстких ячеек,
  каждый целый угол 15–160°, **0 инверсий**, min J 0,999633.
  Свободные ячейки этим тестом не проверяются.
- Native Flesh 75 / 142,4 / 160° завершён в одной NullRHI-сессии на
  CodexSandboxDesktop под прежним guard: **496,67 с**, **5000 / 8000 / 5000 GS**.
  Инверсии всего / Fat: **3/0, 91/1, 110/9**, полностью жёстких **0/0/0**.
  На 160° min J Fat **−0,239335**, медианная ошибка finite targets локтевой
  границы **0,2539 см**, p95 **0,5972 см**, max всех targets **1,1683 см**.
  Геометрия отклонена; диагностический кеш сохранён без подмены viewer.
- `emil_tutorial_attachment_rebuild.py`: actions `record`, `finalize`,
  `scripts.analyze_emil_inversions`: `attachments-v5/vector-frontier`.
  Экспорт rest/tets побитово совпал с native `.uasset`.
- `emil_tutorial_inversion_trace.py` с case `attachments-v5/vector-frontier`:
  **236 raw samples**, все ячейки во всех кадрах; максимум одновременно
  **117 / 13 Fat**, всего 299 разных вывернутых ячеек по траектории.
- Выполнен отдельный native-контроль `Bulk049`: меняется только поле Poisson ratio
  реальных тканей 0,3 → 0,49. Все остальные проверенные физические массивы,
  включая stiffness исходных и новых связей, сохранены. Этот параметр также
  уменьшает shear modulus при неизменном Young stiffness. Численная проба,
  не калибровка и не принятый вариант. **656,76 с**, по **9000 GS** на позу;
  инверсии всего / Fat: **6/0, 11/0, 13/0**, min J Fat на 160° **0,360020**.
  Во всех **326** raw samples инверсий Fat **0**, min J **0,063986**.
- Проверена `SourceGuided`: 841 co-located vector target по смешанным весам
  Emil, 5385 retained hard pins; материал как в Bulk049, anchor K от исходного
  nu=0,3. Все координаты и тетраэдры сохранены, парные bone/weight проверены.
  Native-проба завершена за **682,01 с**: **6/0, 5/0, 6/0** инверсий.
- `SourceGuidedRest`: тот же asset, но reference-first 63,993862° → 75 →
  142,4 → 160°. **759,99 с**, **0/0, 0/0, 0/0, 1/0**. Во всех 375 raw samples
  Fat положителен; мышечных инверсий одновременно до 4. Резкий старт имел
  отдельный эффект: шесть инверсий на 75° исчезли при тех же физических массивах.
- `SourceGuidedNeo`: только native `UseGSNeohookean=True`, тот же nu=0,49.
  **357,48 с**, **0/0, 0/0, 1/0, 0/0**. На 142,4° min J −0,008116; положительная
  конечная поза 160° не считается принятием траектории. Во всех 375 raw samples
  максимум 4 мышечные инверсии, Fat 0, min J Fat 0,268823.
- `SourceGuidedNeo03`: возврат nu к 0,3 при тех же 841 целях; **275,57 с**,
  **0/0, 0/0, 59/5, 77/9**. Подтверждена существенная роль bulk compliance.
  Следующая проба `SourceGuidedFree` освобождает 841 точку смешанного skinning,
  сохраняет 5385 чисто жёстких pins и исходные физические массивы. У неё нет
  добавленных guide springs/маркеров; это проверка нашего граничного условия.
- `SourceGuidedFree` завершена за **289,03 с**, **0/0, 0/0, 20/6, 24/7**.
  Во всех **305** raw samples максимум всего 27 и Fat 26 (разные кадры),
  min J Fat −0,300247. Удаление skinning goals помогает мышцам, но не
  исправляет объём целиком. Новый отдельный `SourceGuidedFree049` меняет
  только nu до 0,49 при этой карте. Проба завершена за **503,53 с**,
  **4000 / 10000 / 22000 / 11000 GS**. Все четыре конечные позы без инверсий.
  Проверены все 74869 ячеек во всех **535 raw samples**: **0 инверсий**,
  min J всего **0,256730**, Fat **0,449062**. Приёмка мест крепления и
  GPU-поверхности ещё нужна: Geometry16/21 потеряли все 5/4 прямых pins,
  сохранив fascia связи. Production cache и ML не запускались.
- Renderer-only rigid test: 576064 Fat vertices, правильные Fat-only bindings.
  Базис только от нормали при повороте 0,7 rad вокруг Z даёт max error
  **0,49928 см**; полный базис грани — **0,00002015 см**. Rest error
  **0,00002013 см**. Нового FEM и изменения частиц нет.
- CPU-кандидат engine patch проверен `git apply --check` из корня установленного
  UE5.8, exit 0. Не применён и не собран. Частный GPU DG с полной формулой
  прошёл все четыре SM5 kernels в `20261205T213056372099Z-editor` и независимый
  контроль Fat на 160°: **0 пикселей** разницы силуэта, max RGB difference **1**
  при white unlit / AA off. Штатный перенос на тех же частицах: **1503 пикселя**.
  Body boundary error **0,0000078642 см**, bone position error **0**, actual angle
  **160,0000498°**. Сняты три стороны Fat, Skin и мышцы с костями. Исправлен
  live pose seek диагностического replay; ранние кадры с reference bones
  отклонены и заменены. Нативный FEM от этого не менялся.
- `python3 -m pytest -q --basetemp D:/myo/.cache/pytest-emil-attachments-v5-20261205`
  (`python3` — alias `.venv/Scripts/python.exe`, `OPENBLAS_NUM_THREADS=1`):
  **241 passed, 3 skipped, 6 прежних warnings, 150,82 с**.
  Добавлена проверка выбора пограничных hard pins без удаления однокостных
  креплений и без захвата полностью свободной ячейки.
- После новых регрессий: `test_emil_surface_embedding.py`,
  `test_emil_attachment_plan.py`, `test_emil_inversions.py`,
  `test_emil_native_cache.py`, `test_emil_surface_bindings.py`:
  **9 passed, 0,53 с** (`--basetemp D:/myo/.cache/pytest-emil-attachments-v5-resume`).
  Без явного basetemp два tmp_path setup завершились отказом доступа к системному
  Temp; повтор в workspace прошёл. После расширения базиса две проверки embedding повторены:
  **2 passed, 0,25 с**. Полный suite выше запускался до добавления этих проверок.

Дополнительная проверка `PaintedAttachments049` явно закрепляет размеченные
173 Origin и 125 Insertion бицепса, возвращает 9 humerus pins двух малых мышц
и освобождает брюшко бицепса. Исходные tissue points, тетраэдры, материал и
16769 fascia springs сохранены; новых пружин/маркеров нет.

- Native passive Flesh: **604,18 с**, reference → 75 → 142,4 → 160°,
  **4000 / 12000 / 29000 / 15000 GS**, прежний критерий <0,005 см × 3 окна.
  Все **665 raw samples × 74869 тетраэдров**: **0 инверсий**;
  min J всего **0,249836**, Fat **0,462982**. Максимальная ошибка следования
  концов заданным bone transforms **0,000066 см**. Расстояние между центрами
  концов 35,19 → 28,54 см, не измерение длины мышечного волокна.
- Native GPU replay пассивной карты: 140244 граничных угла, max particle error
  **0,00001538 см**, bone position error **0**, actual angle **160,0000498°**.
  Сохранены Fat с двух сторон, Skin и мышцы с костями; большая старая складка
  устранена, локальная складка у локтя остаётся для проверки активации.
- `PaintedBicepsActive`: physical arrays те же, native fiber field (500),
  activation v2 / ratio 0,5, одна Geometry24, curve override включён.
  Native USD подтверждает **1764** активные точки бицепса / **24155** неактивных.
  Reference и 75°/0 сошлись; 75°/1 **не сошлось за 50000 GS**:
  Fat drift **0,012396 см / 1000 GS** вместо <0,005 см. Проба отклонена,
  raw USD и отчёт сохранены без финализации teacher. Контроль
  `PaintedBicepsSOR19` меняет только OmegaSOR 1,6 → 1,9. Первая попытка
  остановлена guard `job_commit_reserve` до первого кадра; повтор — в свежем
  NullRHI, без повышения лимитов. Он отклонён: уже в reference / activation0
  drift **0,848117 см / 1000 GS** на 9000 GS.
- `PaintedBicepsBatch`: SOR1,6, native 5×200, бюджет150000 с прежними тремя
  окнами по 1000 GS / <0,005 см. Reference / 75°/0 / 75°/1 сошлись за
  **4000 / 8000 / 78000 GS**, последняя drift **0,004498 см**. Проба прервана
  аварией отдельного Geometry Cache import/decode в том же редакторе.
  Исходный report не переименован в успешный. Независимый `audit-aborted-batch.py`
  проверил **170 сохранённых raw samples**: все 74869 тетраэдров без инверсий,
  min J всего **0,556271**, Fat **0,910674**. Три принятых состояния сопоставлены
  с boundary; 75°/0 и 75°/1 совпали точно, reference — до 0,000610 см.
  Финализации teacher нет. Последующий `PaintedBicepsDeep` завершён в отдельном
  NullRHI; результат приведён в начале документа. Во время FEM импортёрные/
  экспортёрные пробы в процессе не выполнять.
- Аудит поверхности мышц: **121 / 22988** render vertices привязаны к соседней
  Geometry, из них **6 / 2730** у бицепса. Их private GPU-binding исправлен
  по собственной объёмной компоненте; source mesh и физика не изменены.
  Rest max error **0,00002144 см**. Все четыре SM5 kernels новой
  `DG_MuscleSurfaceV5` скомпилированы. Первый shader отклонён на сравнении;
  итоговый V2 и его независимый контроль приведены выше.
- Регрессия `test_emil_muscle_bindings.py`: **1 passed, 0,30 с**. Внешняя
  вершина собственной мышцы не должна следовать соседнему объёму при
  перекрывающихся rest volumes. Она сохраняет точную исходную позицию.
- Исправленные surface positions записаны через public
  `FGeometryCacheConstantTopologyWriter` и прочитаны штатным ML ground-truth
  sampler, без ML editor/обучения. Три кадра, все **96887** исходных точек,
  **576329** render vertices; imported IDs сохранены, пропусков **0**,
  max mapped error **0,000021325 см**, native precision 0,00002 см.
  Прототип проверен в отдельной сессии `20261205T225829595518Z-editor`.
  Новый общий wrapper и все роли проверены после FEM; результат выше. Причины
  отказа штатного USD import пути — в [emil-surface-tears.md](emil-surface-tears.md).
- Последний компактный suite с `test_emil_cache_correspondence.py` и шестью
  предыдущими модулями: **11 passed, 0,51 с**,
  `--basetemp D:/myo/.cache/pytest-emil-v5-correspondence`.

Прежний интерактивный viewer не менялся. Пассивные объёмы и активация новой
карты прошли тест J; качество поверхности пока не принято.
Production cache и ML не начинались.

## Дебаг физических инверсий Emil — 2026-12-05

Подробный разбор, ID ячеек и воспроизведение — в
[emil-inversions.md](emil-inversions.md). Повторно использованы существующие
native USD; дополнительно выполнены три отдельные NullRHI-пробы под прежним
guard на CodexSandboxDesktop. MuJoCo, production cache и ML не запускались.

Проверены реальные атрибуты `.uasset`: до их использования все rest points
и тетраэдры побитово сопоставлены с экспортом native USD. Это чтение файла,
не памяти процесса. Аудитор не решает FEM.

- 69 полностью закреплённых ячеек пересекают границу движения плеча и
  предплечья. Чистый перенос hard targets даёт 8 / 32 / 34 инверсии на
  75 / 130 / 160°, в точности как native Flesh. Ошибка положения закреплённых
  точек не более 0,0001074 см. Несовместимость граничных условий подтверждена.
- В существующем контроле исходными 87 tracks также найдены полностью
  закреплённые инверсии: 2 в стабильном t=0 и 59 в несошедшемся t=2,6.
  Последний кадр остаётся диагностикой, а не обучающей меткой.
- Временная замена 64 pins на finite bone targets создала дистанционные
  пружины с rest radius 0,089–0,771 см. На 160° медианная ошибка длины
  0,0105 см, но положения 0,5555 см и направления 86,1°. Все 64 BoneIndices
  сохранились. Это выявленная ошибка нашей интерпретации режима привязки.
- Десять Fat-ячеек изначально имеют положительный объём и mean-ratio quality
  0,498–0,882, все их вершины свободные. Их мышечные spring sources не
  инвертированы. У вершин восьми из десяти наблюдается переход через плоскость
  связанного треугольника. В raw USD три ячейки впервые меняют знак J уже
  после остановки костей. В выбранной corotated/GS-модели нет жёсткого
  барьера J>0; сходимость по перемещению не проверяет допустимость объёма.

| Контроль | 75°: всего / Fat | 142,4°: всего / Fat | 160°: всего / Fat |
| --- | ---: | ---: | ---: |
| Прежние конечные 64 крепления | 2 / 0 | 105 / 1 | 126 / 10 |
| NoDynamicSprings | 2 / 0 | 105 / 1 | 126 / 10 |
| FatSliding | 2 / 0 | 115 / 13 | 121 / 7 |
| NoSOR | 2 / 0 | 105 / 1 | 126 / 10 |

NoDynamicSprings занял 468,53 с; все массивы native points/tets/faces
побитово совпали с baseline. Отдельные контакты и до опыта были выключены;
общий флаг dynamic springs не означал их включение. FatSliding — 687,29 с,
изменены и проверены только 4880 IsAnisotropic flags, результат отвергнут.
NoSOR — 701,63 с, 8000/13000/11000 GS до стабильности. Итоговые десять
Fat-ячеек те же; min J на 160° −0,2481 против −0,2479. Риг по-прежнему
не принят. Следующая правка касается физических креплений и положительности
объёма, а не визуальных surface bindings.

Новые инструменты: `scripts/analyze_emil_inversions.py`,
`emil_tutorial_inversion_probe.py`, `emil_tutorial_inversion_trace.py`.

```powershell
python3 -m pytest -q tests/test_emil_inversions.py tests/test_emil_surface_bindings.py tests/test_emil_native_cache.py --basetemp D:/myo/.cache/pytest-emil-inversions-complete-20261205
```

**4 passed, 0,39 с**; AST четырёх файлов проверен. Тесты защищают конкретные
ошибки: точное движение костей не гарантирует допустимый объём, а расстояние
до треугольника не удерживает его сторону. Native-пробы выше являются
отдельной проверкой настоящего решателя.

## Причины «разрывов» Fat и контроль рендера — 2026-12-05

Разбор и повторяемые команды: [emil-surface-tears.md](emil-surface-tears.md).
Использованы уже записанные частицы `attachments-bound`; новых FEM-проб,
production cache и обучения нет.

Подтверждены две разные ошибки рендера:

1. В штатном DG не подключён `BlendMask`, его default равен нулю. Поэтому
   пересчитанные нормали не применяются к уже деформированной поверхности.
   Принудительный вес 1 в отдельной копии DG убрал большую чёрную область у
   локтя при неизменных позициях. Отключение теней не помогло; unlit-контроль
   показывает наличие поверхности в этой области.
2. Optional GUID-фильтр при создании surface bindings не работал: строковый
   `Geometry.Guid` отсутствует. **133 858 из 576 064 вершин Fat (23,24%)**
   ссылались на тетраэдры мышц. Явный TransformSelection в отдельной
   `FatBindingsV4` сократил их число до **0**. Обе сборки реконструируют rest pose
   с max ошибкой 0,00002013 см; совпадение исходной позы не проверяет верную ткань.

Проверен весь render LOD0: 193 774 треугольника, 96 887 уникальных позиций,
после сварки совпадающих координат 0 открытых и 0 неманифолдных рёбер.
У совпадающих вершин полностью совпадают Parents/Weights/Offsets.
Разошедшиеся импортированные швы как причина проверенного дефекта исключены.

Прямой cached GPU-контроль `FatBindingsV4` при 160°: **140 244 corners**, max
отличие от сохранённой native границы **0,0004344 см**. Число частиц, тетраэдров
и физических PositionTargets не изменилось. Все четыре SM5 kernels
`DG_FatGeometricNormals` успешно скомпилированы, проверены три ракурса.
Большая чёрная «дыра» исчезла; физическая складка и мелкие дефекты остаются.

Механическое качество ещё не принято: в тех же данных **10 инверсий Fat**
при 160°, min J −0,2479. Новые правильные bindings связывают с этими ячейками
145 render vertices / 106 render triangles. Отдельно у расчётной границы
обнаружены 6 неманифолдных рёбер уже в rest. Исходники переноса offset также
остаются отдельной проблемой, а не доказанной причиной большой чёрной области.

Исправления — `emil_tutorial_fat_binding_probe.py` и новый explicit selection
в `emil_tutorial_aligned.py`. Анализ без UE —
`scripts/analyze_emil_surface_bindings.py`. Регрессии:

```powershell
python3 -m pytest -q tests/test_emil_surface_bindings.py tests/test_emil_native_cache.py --basetemp D:/myo/.cache/pytest-emil-surface-tears-20261205
```

**2 passed, 0,41 с**. Это проверки считывания/атрибуции данных; визуальный
вывод основан на отдельных native GPU-контролях выше.

## Новая итерация Emil по уроку Epic — 2026-12-05

Владелец возобновил работу. Подготовлена отдельная `TutorialAlignedV3`;
старые InteractiveV1/viewer, исходная анатомия и обученные модели не заменяются.
Скрипт: `integrations/unreal/scripts/emil_tutorial_aligned.py`.

Восстановлены замороженные учебные объёмы: мышцы **18 706 частиц / 53 899
тетраэдров / 30 Geometry-групп**, Fat **7 213 / 20 970**. Итоговый native
аудит пассивной сборки: **25 919 частиц / 74 869 тетраэдров / 31 группа /
16 769 PositionTargets / 6 226 кинематически закреплённых частиц**.
Нет повторного упрощения до 240/100 треугольников, объединения 25 мышц
в одну группу и ускоренных overrides TetWild. Сохранены исходные
кинематические крепления radius 0,8 и межмышечные связи stiffness 10/radius 1.
Fat–мышцы: только вершины Fat, stiffness 10/radius 0,5. Решатель возвращён
к **5 подшагам × 20 итерациям**, GS/quasistatic/gravity off.

По ранее проверенному экспорту 181 native RAW-поз исходной
`ANIM_Emil_liftWeights` измерен геометрический угол humerus–ulna–hand:
**12,665–130,142°**. Это диапазон исходного клипа, а не физический предел.
Поэтому 135–160° проверяются отдельно как расширение учебной постановки;
фиксированный шарнир стенда пока сохранён и не объявляется исходной анимацией.

Команды через одну guarded editor-сессию на `CodexSandboxDesktop`:

```powershell
.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_aligned.py --args-file .cache/unreal/aligned-passive-prepare.json --timeout 600
.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_aligned.py --args-file .cache/unreal/aligned-passive-record.json --timeout 300
```

В JSON передаются `action=prepare/record`, `mode=passive`. Подготовка прошла
за 122,969 с, protected hashes совпали. Начата небольшая диагностическая
запись самого Flesh: 75/130/135/142,4/160°, активации нулевые, переходы
не более 2° за кадр. Это проба геометрии, не массовый обучающий кеш.
Сходимость не является допуском качества: затем проверяются signed volumes
относительно **реальных rest points** в USD, закрепления и несколько ракурсов.
Массовый кеш/ML до принятия геометрии запрещены.

Исправлен технический адаптер выбора native-снимков: учебные 5×20 требуют
10 кадров на 1000 GS-проходов, прежние 5×100 — двух. История сходимости
теперь использует фактическую частоту проверок; по умолчанию прежний
5×100 по-прежнему проверяется строго, 5×20 задаётся явно новым стендом.
Manifest берёт фактические render mesh из актора, а не пути InteractiveV1.

Первая проба `passive` **отклонена** после независимой проверки движения:
кости меняли угол, а частицы оставались почти в rest pose. Поэтому отсутствие
инверсий в её первоначальном отчёте не подтверждает качество глубокого сгиба.
Причина в новом адаптере: frozen `TransformSource` требует имя меша
`SK_RightBones`, а дубликат назывался `SK_RightDriver`. Код UE
`UDeformableTetrahedralComponent::NewDeformableData` сопоставляет skeleton name,
GUID **и mesh name**; одного `FleshAsset.SkeletalMesh` недостаточно.
Результат сохранён с `native_drive_valid=False`, `accepted=False`, quality gate
закрыт. Выбран новый отдельный каталог `passive-bound`, а не перезапись пробы.

Исправление сохраняет исходное имя `SK_RightBones` на приватном carrier при
прежнем скелете и метаданных кривых. Добавлена проверка фактического native
`IsSkeletalMeshAnimationCompatible` до PIE и при инициализации записи.
Метод не отражён в Python: вызывается его публичный C++ export через уже
проверенный мост только для UE5.8.4 CL58902052. Дополнительно аудит USD
проверяет реальное смещение частиц между углами и отвергает неподвижные ткани.
Корректный carrier прошёл native-проверку, carrier с именем `SK_RightDriver`
дал False. Для C++ override вторичного интерфейса нужен настоящий
interface pointer из `UObjectBaseUtility::GetInterfaceAddress`; вызов с
адресом начала UObject давал некорректные False даже на совместимых входах.
В окончательном адаптере нет ручных смещений памяти.
Повторная проба `passive-bound` завершена после положительного и отрицательного
контроля. На 75° измеряется реальная сходимость деформированных тканей
(дрейф после 2000/3000/4000 GS: 0,05548/0,002896/0,002054 см).
Окончательные результаты глубоких углов приведены ниже; качество не принято.

Проверка Python, одновременно с первой нативной пробой:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
Set-Alias -Name python3 -Value (Resolve-Path '.venv/Scripts/python.exe').Path
python3 -m pytest -q --basetemp D:/myo/.cache/pytest-emil-aligned-20261205
```

**236 passed, 3 skipped, 6 прежних warnings, 293,43 с**. Это проверка
регрессий Python; она не подтверждает подключение или качество Flesh.

После добавления регрессии `tests/test_emil_native_cache.py` полный запуск
с `--basetemp D:/myo/.cache/pytest-emil-aligned-bound-20261205` прошёл:
**237 passed, 3 skipped, 6 прежних warnings, 172,15 с**. Новый тест отвергает
5×20-снимки без native-подтверждения драйвера и сохраняет чтение прежних
проверенных 5×100-отчётов. Запуск одиночного теста без явного `--basetemp`
сначала упёрся в недоступный sandbox-каталог системного Temp; полный запуск
выше использовал разрешённый каталог проекта.

В `passive-bound` первое равновесие 75° достигнуто за 5000 GS-проходов,
130° — за 7000. Независимое сравнение 140 244 native face corners на 75°
с неподвижной исходной границей: max displacement **4,78491 см**, RMS
**1,39938 см**, 71 879 corners изменились более чем на 0,01 см.
Само движение подтверждено. Завершённый аудит **не подтвердил приемлемую геометрию**.

### Результаты прямого Flesh после возврата учебных параметров

`passive-bound/dataset/report.json`: пять состояний сошлись, **707,13 с**,
5×20, GS/quasistatic, нулевая активация. USD выбран по совпадению с реальными
140 244 face corners и трём проверкам дрейфа, а не только по номеру кадра.
Плечо и центр локтя неподвижны, ошибка якорей не более 0,000055 см.
Все исходные signed rest volumes положительны. Инверсии возникают после деформации:

| Угол | Инверсии всего | Из них Fat | Полностью закреплённые |
| --- | ---: | ---: | ---: |
| 75° | 12 | 0 | 8 |
| 130° | 139 | 6 | 32 |
| 135° | 140 | 5 | 34 |
| 142,4° | 138 | 2 | 32 |
| 160° | 158 | 10 | 34 |

Объединение по пяти позам — 207 тетраэдров, 38 из них полностью закреплены.
Итерации решателя не могут развернуть ячейку, все четыре вершины которой
заданы кинематикой. Это объясняет часть дефектов, но не все свободные инверсии.
На подробном Fat по-прежнему видны защемление и рваный край у локтя.
Сохранённые Geometry Cache Muscles/Fat содержат шесть диагностических кадров;
они **не приняты** для ML и не заменяют viewer. Первый editor после длительной
работы остановлен guard по `job_commit_reserve`, peak 7,390 ГиБ. Обе GC и manifest
успели сохраниться; их размеры и SHA256 проверены после остановки. FEM не повторяли.

Локальные артефакты этой итерации находятся в
`data/epic/emil/tutorial-right/tutorial-aligned-v3/` (ignored). Для `passive-bound`:
`tet-volume-audit.json`, `cache.json`, `images/native-160-*.png`,
`images/boundary-two-sided-160-180.png`, `images/source-160-*.png`.
Расчётная граница отображается из неизменённых native positions. Материал
диагностической границы двухсторонний: первоначальный односторонний показ
скрывал часть граней и не годился для оценки «дыр».

### Контроль исходной анимацией

`emil_tutorial_source_control.py` воспроизводит все **87 локальных bone tracks**
оригинального `ANIM_Emil_liftWeights` в t=0 и t=2,6 с, с нулевой активацией.
Native RAW/COMPRESSED preflight: max translation error 0,000091707 см,
quaternion 0,0000026972, scale 0,0000011921. Это отдельный контроль с движением
плеча и кисти; он не подменяет фиксированный физический стенд.

На 65,058° состояние сошлось за 17 000 GS; на 130,142° исчерпан бюджет
30 000 GS, последний дрейф **0,3970 см / 1000 GS** при допуске 0,005 см.
Вся проба заняла **1016,95 с**, `ok=False`. Последняя несошедшаяся граница
сохранена только для диагностики и сопоставлена с raw USD с нулевой ошибкой:
268 инверсий, из них 8 Fat. В первом принятом состоянии — 2/0.
`source-bound/failed-geometry-diagnostic.json` помечен как diagnostic only;
несошедшаяся поза не объявлена равновесием или обучающей меткой.

Скалярный угол недостаточен для совпадения поз: около 130° наш шарнир
отличается от исходного клипа на **21,218° по локальной ориентации ulna**
и примерно **99,056° по кисти**. Однако сбой сохраняется и при исходных tracks.
Это ещё не проверка полного неизменённого примера Epic: остаются выделение
правой руки, закрытие поверхностей, заново созданные привязки и UE5.8.4;
кроме того, здесь удерживаются пассивные позы до строгой сходимости вместо
непрерывного проигрывания учебного клипа.

### Отдельная проба локальных креплений

`emil_tutorial_attachment_probe.py`: только **64 вершины** семи мышечных объёмов,
участвующих в 38 полностью закреплённых инверсиях, переведены с жёсткого
закрепления на native bone PositionTargets stiffness 10 000/radius 0,8.
Остальные **6162 исходных hard pins** сохранены. Геометрия, тетраэдры, Fat
и их материалы не изменены. Это **новая диагностическая адаптация**, а не
обязательный параметр урока. Она не принимается автоматически в рабочий риг.

Появилось 64 служебных target particles: 25 983 частицы / 74 869 тетраэдров /
31 Geometry / 16 833 PositionTargets. Native mask audit подтвердил все 64 замены.
Первая подготовка обнаружила 62/64 и была остановлена до FEM: кавычки вокруг
FString `VertexIndicies` делали первый и последний ID недействительными.
Исправлена передача списка без кавычек; радиус оставлен 0,8. Селекция защищена
fingerprint исходного Flesh; случайная или устаревшая маска не должна применяться.

| Угол | Инверсии всего | Из них Fat | Полностью закреплённые |
| --- | ---: | ---: | ---: |
| 75° | 2 | 0 | 0 |
| 142,4° | 105 | 1 | 0 |
| 160° | 126 | 10 | 0 |

Три состояния сошлись за 5000/8000/5000 GS; последнее достигнуто через
441,42 с. Затем callback записи снят и solver заморожен для GPU-проверки;
полный `finished_wall_s=641,71` включает ожидание кадров, а не только FEM.
Ослабление действительно убрало полностью закреплённые инверсии, **но не
устранило дефект Fat**. Для 63 видимых из 64 заменённых вершин отличие от
положения прежнего hard pin на 160°: median 0,553 см, max 1,356 см.
Это сравнение двух расчётов, не анатомическая оценка расстояния до сухожилия.
Изменение не принимается как готовое исправление креплений.

До завершения записи сняты прямые GPU-кадры stock `DG_FleshDeformer`
на 160° спереди/сзади/сбоку. На боковом кадре сохраняется большой разрыв,
тогда как неизменённая расчётная граница почти замкнута, хотя имеет вмятину
и локальные дефекты. Сравнение:
`attachments-bound/images/gpu-fat-160-90-review.png` и
`attachments-bound/images/boundary-160-90.png`. Свет направлен от камеры;
первая задняя съёмка без перестановки света была тёмной и для вывода не использована.

### Перенос поверхности остаётся отдельной неисправностью

Известный CPU-кандидат `ue-5.8-flesh-surface-offset.patch` **не применён**:
`GetEmbeddedPosition` вычисляет RotatedOffset, но использует `Pos -= Offset`.
Дополнительно в исходниках установленного GPU-пути найдено:
генератор записывает `Offset = EmbeddedPos - Pos`, а `DIFleshDeformer.ush`
прибавляет повернутый Offset. При rest pose эти знаки алгебраически не
восстанавливают исходную точку. Native snapshot Fat содержит **576 064 bindings**;
в проверенной выборке offsets ненулевые, до примерно 0,83 см.

Пробный контроль: процессное сопоставление shader directory на ignored-копию,
минус rotated offset и условие `any`, копия DG в `GpuOffsetControl`, native
компиляция Optimus/SM5 прошла. Исходные shader/DG на диске не изменены.
На сохранённых частицах, без FEM, удалось сопоставить 140 244 corners с
принятым native состоянием с max отличием **0,0004344 см**.
**Кадр не улучшился.** Поэтому эффективность этой подмены/патча не доказана;
`gpu-offset-control/gpu-corrected-160-90.png` — название эксперимента,
а не подтверждение исправления. Не подключать его к viewer или обучению.
Следующая проверка должна подтвердить фактически исполняемый shader и
восстановление исходной поверхности при единичной деформации, затем повторить
сравнение на тех же частицах. Большая детализация сама по себе этого не решает.

В конце служебный editor остановлен guard по **общему `commit_reserve`**,
следующий запуск также отклонён preflight. Проверка ресурсов: NBA2K26
10,87 ГиБ private, commit headroom 6 190 219 264 байт (ниже резерва 6 ГиБ).
Игру не закрывали, лимиты не повышали. Все native расчёты и их USD к этому
моменту сохранены; массовый кеш/ML не запускались.

Повторный запуск регрессии после завершения изменений:
`python3 -m pytest -q tests/test_emil_native_cache.py --basetemp D:/myo/.cache/pytest-native-cache-final-20261205`
— **1 passed, 0,07 с**. AST проверен для восьми затронутых UE-скриптов.
Для следующей записи добавлен `quality_review_hold` после всех сошедшихся поз:
это позволяет снять GPU-кадры без повторного FEM и без reentrant callback.
`action=finish_review` завершает запись перед `finalize`. В текущей пробе тот же
контрольный hold выполнен отдельной служебной командой.

**Итог итерации:** наши грубые прокси, объединение мышц, изменённые радиусы и
неверный skeletal carrier исправлены/исключены из новой сборки. Но native
геометрия на глубоких углах пока не принята. Дальше разбирать свободные
инверсии и перенос поверхности, сохраняя исходные подробные объёмы.
Активационная проба biceps подготовлена в коде, но её расчёт, production cache,
ML и замена пользовательского viewer остаются за проверкой пассивной геометрии.

## Сохранение выводов и согласованный следующий этап — 2026-11-29

По прямому указанию владельца исследование остановлено на фиксации выводов.
В этом этапе изменены только документация и локальная запись состояния;
исправления рига, новые расчёты UE/Flesh, кеширование и обучение не запускались.
Служебной сессии editor при проверке нет; пользовательский viewer не затронут.

Следующий шаг, **только после нового указания владельца**: исправить наши
изменения и приблизить постановку к уроку Epic, сохранив правую руку.
Первое последующее испытание — сам Flesh на больших углах сгибания;
массовые кеши/ML откладываются до подтверждения качества. Подробная
последовательность сохранена в начале
[инструкции агенту](unreal-muscle-rig-workflow.md).

Зафиксированы как разные виды свидетельств:

- установленные изменения реализации: грубые прокси, отдельная кинематика,
  объединение 25 пассивных мышц, параметры TetWild, радиус связей Fat–мышцы,
  эвристическая разметка волокон;
- подтверждённые дефекты: инверсии до переноса поверхности/ML и 8 полностью
  закреплённых инвертированных тетраэдров;
- неустановленная полная причинность: эти 8 элементов не объясняют все
  инверсии Fat/свободных мышечных элементов. Патч surface offset остаётся
  неприменённым кандидатом, не доказанным исправлением всех артефактов.

## Сверка текущего стенда с уроком Epic — 2026-11-29

Повторно прочитан официальный
[урок Emil5.6](https://dev.epicgames.com/community/learning/tutorials/RZwB/unreal-engine-chaos-flesh-muscle-simulation-tutorial-5-6)
и сопоставлены исходники первичной учебной и InteractiveV1 сборок.
UE не запускался: пользовательский viewer имеет приоритет.
Это статический аудит реализации и сохранённых native-отчётов.

Совпадают: квазистатика/GS/gravity off; кинематические костные крепления
radius0,8; muscle density/stiffness1000/100000; Fat100/10000;
межмышечная пружина stiffness10/radius1. GlobalFiberLengthRatioAtMaxActivation0,5
совпадает со штатным значением, а не является усилением относительно default.
Решатель InteractiveV1 использует5×100 вместо приведённых в уроке5×20.
UE5.8.4 отличается от показанной5.6, но урок прямо допускает5.6 или новее;
доказательств, что версия сама вызвала инверсии, нет.

Существенные изменения InteractiveV1:

- собственная фиксированная1-DOF кинематика и диапазон15–160° вместо
  `ANIM_Emil_liftWeights`; контрольного сравнения больших углов на неизменённой
  исходной постановке пока нет;
- 30 исходных мышечных компонент/35650 triangles уменьшены до3700 triangles:
  по240 активным и100 пассивным. Мышечные тетры пересозданы;
- 5 активных компонент раздельны,25 пассивных объединены в одну Geometry;
  ранняя учебная правая мышечная сборка имела30 Geometry,18706 particles,
  53899 tets; интерактивные мышцы —6 Geometry,2585 particles,6144 tets;
- MaxIterations5, IdealEdgeLengthRel0,1, EpsRel0,003, coarsenTrue вместо
  defaults установленного TetWild-узла80/0,05/0,001/False. Это параметры
  генерации/улучшения сетки, не GS-итерации решателя;
- FatSim600 triangles вместо примерно4000 в нашей первичной учебной сборке;
  сам downsample предусмотрен уроком, число600 — наше;
- Fat–muscle spring radius1 вместо0,5 в разделе6 и первичной сборке;
- source paint origins/insertions заменён проекционными12%-caps/boxes
  для пяти активных мышц. При alpha0 глубокий сгиб тоже даёт инверсии,
  поэтому эта разметка не может быть единственной причиной дефектов.

Дополнительное подтверждение структурного изменения: в установленном
`ChaosFleshSetVertexTrianglePositionTargetBindingNode.cpp` фильтр требует
`ComponentIndex[PointIndex] != ComponentIndex[TriangleVertex]`, где массив
получен из `GetGeometryGroupIndexArray`. Из-за объединения25 пассивных
мышц в одну Geometry фасциальные пружины между ними больше не создаются.
Это установлено по исходнику и сохранённому native count7 Geometry
(1 passive+5 active+1 Fat), а не выведено только из числа пружин.

Рекомендованное продолжение: сначала контрольный вариант с исходной
анимацией, раздельными мышечными Geometry и первичной детализацией;
затем отдельно новая кинематика и диагностика конкретных конфликтующих
креплений. Повторный массовый кеш/ML до проверки этих форм не запускать.

## Подробный Fat, физический режим и изменяемый груз — 2026-11-29

Headless физика и полный Python-набор проверены:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m pytest -q --basetemp D:/myo/.cache/pytest-emil-physics-full-20261129
```

**236 passed,3 skipped,6 прежних warnings,154,53s**. Новые проверки:
изменение/снятие груза без сброса q/qvel/времени/мышечных состояний;
обновлённые массы/inertia; удержание75° при0,5/1/3kg с возрастающими силами;
реальный read-only `MjvScene` и жёсткий масштаб1:1 для диагностического вида.
При1kg reference elbow inertia0,1790294kg·m²; при0kg0,0653638,
при3kg0,4063607. Масса предплечья1,33889kg, всей кисти0,444496kg.

```powershell
.venv/Scripts/python.exe scripts/view_emil_interactive.py --test --test-captures --fps 30
```

Изолированный игровой запуск `20261129T160704334876Z-tutorial-interactive`
завершился штатно за84,906s: девять физических этапов, четыре вида на каждом,
native ML0/1 и renderer-only activation0/1 с возвратом реального пакета.
Режим4 создал35 геометрий из34 compiled meshes и сферы,31 нативный tendon
capsule; ошибка component world location0cm. Проверена смена1→3→0kg:
при3kg угол74,954°, при0kg76,937° после трёх секунд команды75°.
`native_game_validated`, `rendered_gpu_effect_proven` и
`rendered_gpu_activation_response_proven` равныTrue. Это scripted physics
команды и нативные изображения; отдельная проверка клавиш выполнена ниже.
Пик commit группы3,637GiB, VRAM1697MiB, GPU53°C, свободная RAM≥16,439GiB.
Эта QA-проба с тяжёлыми readbacks/снимками не измеряет обычный FPS viewer.

В обычном viewer отдельный Windows-прогон
`20261129T163742180968Z-tutorial-interactive` проверил настоящий UE input
через `WM_KEYDOWN/UP` только своему HWND на Codex desktop, без мыши,
переключения desktop или изменения фокуса пользовательских приложений.
Прошли4→physics, основной+/− и NumPad+/−, цикл1/2/3/4, изменение массы
на паузе с точным сохранением q/qvel/времени/мышечных состояний и выходEsc.
`interactive-key-validation.json`: ok=True,10 подтверждённых действий.
Нормальный выход user,53,063s от запуска, около59FPS/p95 18,55ms в режиме4
при лимите60,1280×720. Пик commit3,607GiB, свободная RAM≥15,970GiB.
GPU/VRAM — общие показатели устройства, включают другие приложения.

Первый игровой проход остановился при чтении монитором и атомарном
обновлении `emil.json`: Windows WinError5/PermissionError. Сохранено
атомарное обновление с ограниченным повтором при кратко открытом reader.
Повторный проход выше прошёл; такая же публикация добавлена в dataset report.

Native V2 построен отдельно под `InteractiveV2`: Fat7213particles/20970tets,
всего9798particles/27114tets,7groups. Параметры мышц, материалов и связей
сохранены, render mesh/skin weights не менялись. Повторные bindings Fat:
327680 render vertices внутри тетраэдров,248649 с surface projection,
0 orphan. Frozen source SHA сохранены. Построение и аудит397,047s.

Три пробы75°/activation0,142,4°/flexor0,1,160°/activation0 сошлись.
RAW USD содержит75 нативных samples; выбраны три равновесия с точными
terminal holds, без правок массивов частиц. Stock Geometry Cache Muscles
и Fat содержат4 кадра0..3. Fat-файл15000292bytes, SHA256
`960b16918423130b7e3148245cfdd67d262379ad124c249572c39c9261918db5`.
Проверены прямой и обратный ракурсы глубоких сгибов. **Проба отклонена:**
на160° сзади остаются щель, резкий залом и заострённое смятие контура локтя.
Первоначальная оценка как небольшого остаточного дефекта была ошибочной;
пользователь указал на это. Прямой native cache не использует ML. Снимки:
`data/epic/emil/tutorial-right/interactive-v2/probe/images/`.
Ранние142°-кадры имеют устаревшую позу костей редактора;160° снят после
включения `set_update_animation_in_editor` и соответствует позе тканей.

Полный пересчёт70 состояний в `InteractiveV2/L_RightRefinedDataset`
остановлен после визуального отклонения,1 принятое состояние и частичный
RAW сохранены как cancelled; их нельзя использовать для обучения.
Новые ML-модели не обучались. Native USD-аудит подробного объёма:
на75°0 инверсий,142,4°84 всего/23 Fat,160°88 всего/21 Fat. Знаковые объёмы
вычислены из неизменённых native positions/tet indices; весь объём75°
имеет положительную ориентацию. Отчёт `probe/tet-volume-audit.json`.
В раннем source LBS160° сравнении поверх Fat оставались мышцы из кеша
Flesh: выступающие мышцы нельзя приписывать дефекту исходного Fat.
Контроль с изолированным Fat на142,4°/160° имеет значительно более ровный
контур; сильные щель и залом появляются в native GC после Flesh/переноса.
Небольшие складки/неравномерные normals у source LBS тоже видны.
Одна детализация проблему не решила. Ни рабочую
InteractiveV1-модель, ни установленный Flesh evaluator эта проба не заменяла.

Дополнительная проверка плавного подвода к позам не исправила инверсии.
В `RampedProbe` с тем же coupled volume переход75→142,4° разбит на34 шага;
монитор остановил UE при системном commit reserve<6GiB. Пик группы4,978GiB,
свободная физическая RAM≥14,271GiB; это отдельные показатели. Эта запись
не закончена и не используется как результат.

Свежий **NullRHI** editor с теми же ограничениями завершил отдельный
`HeadlessRampedProbe`: тот же native CPU Flesh5×100, шаг подвода≤2°,
три сошедшихся состояния. Контрольные59424 face corners на75° побитово
совпали с графическим прогоном (max distance0cm). Это сравнение одной позы
того же CPU solver, не общее доказательство backend equivalence.
На142,4° получилось96 инверсий всего/41 Fat, на160°105/45; значит,
плавный подвод не устранил дефект. Обе пробы отклонены для ML.
Новый native GC Muscles/Fat сохранён для диагностики; частицы не правились.
Кадр160° сзади снова показывает неприемлемый залом, улучшением не принят.
Контрольные isolated Fat PNG на142,4°/160° и native GC142,4° сняты при
одинаковых камере и позе костей, без мешей мышц. Папка `images/` находится
рядом с отчётом завершённой headless-пробы.
Отчёты — `interactive-v2/headless-ramped-probe/`, реализация аудита —
`integrations/unreal/scripts/emil_tutorial_refined_audit.py`.

Отдельный `IncompressibleFatProbe` изменил только сохранённый Fat
`Incompressibility`0,3→0,475 (UI0,6→0,95). Native Dataflow-статистика
подтвердила9798 значений: min0,3/max0,475/sum4201,674805; сетка, кости,
stiffness, массы и bindings сохранены. Три состояния сошлись за433,646s.
На142,4°64 инверсии всего/9 Fat, на160°72/11. Это улучшение численного
показателя относительно плавной пробы с прежним материалом, не принятая
визуальная коррекция. Новые ML-модели не обучались.

Native аудит `KinematicWeight` на198 углах87 инвертировавшихся тетраэдров
выявил **8 полностью закреплённых инвертированных элементов** при142,4°
и160°. Их четыре вершины имеют weight1; дополнительные GS-итерации не
могут переместить эти фиксированные вершины. Статистика сохранена в
`incompressible-fat-probe/tet-volume-audit.json`, проверенные значения —
в `inverted-corner-pin-mask.json`. Независимый offline контроль неизменного
мышечного префикса старого native V1 USD подтвердил те же8 элементов
на135°/160°:1 Passive,1 TricepsLong,6 TricepsMedial. На75° их инверсий0.
Это конкретный дефект костных закреплений, но он не объясняет все остальные
инверсии свободных элементов и Fat. Вариант с native position targets
вместо широких жёстких креплений пока не реализован и не проверен.

По просьбе пользователя служебный editor закрыт, файлы текущего viewer
проверены; на время пользовательского просмотра дополнительные UE-прогоны
не запускаются. Рабочий viewer остаётся на прежних ML-моделях; новые4/+/-
проверены и доступны. Экспериментальные Fat-кеши не подменяли рабочие модели.

## Глубокий сгиб: аудит Flesh, переноса поверхности и ML — 2026-11-29

Пользователь показал существенные дефекты Fat при фактическом угле142,4°.
Они воспроизведены напрямую из нативного Geometry Cache при160°/activation0,
без ML. Отдельная проба живого Flesh при142,4°/activation0,1 также дала
пересечения; исходный LBS на той же позе показал цельную поверхность Fat.
Обычные показатели сходимости не проверяли отсутствие инверсий/пересечений.

Проверены сохранённые 55 нативных учебных targets трёх Global-моделей:

```powershell
.venv/Scripts/python.exe scripts/audit_emil_ml_fit.py
```

CPU Torch2.15.0, один поток; SHA входов, outputs и trained state сверены с
checkpoint. RMS ошибки **pre-skinning deltas**: Muscles0,00972021cm,
Fat0,01292163cm, Skin0,00957622cm; локальные максимумы0,54850/0,52288/0,29341cm.
Это сравнение на учебных кадрах, не доказательство обобщения или геометрической
точности. Оптимизатор не запускался. Отчёт: `.cache/unreal/deep-flex-diagnostic/ml-fit.json`.

Из неизменённого `Cache/USDTraining/native-equilibria.usdc` через pxr в
инициализированном UE прочитаны 3494 позиции и8218 tet-индексов. При75°/activation0
знаковых инверсий нет; при135° отрицательный ориентированный объём имеют
53 элемента (из них6 Fat), при160° —64 (из них5 Fat). При15° —6 в мышцах,
0 в Fat. Исходная ориентация/геометрия проверялась относительно положительных
элементов кадра75°, это не сравнение с экспортированным rest volume.

Служебные пробы выполнены на отдельном Codex desktop. Прямое копирование карты
через `duplicate_asset` с последующим LoadMap вызвало UE `World Memory Leaks`
fatal; повторная сессия использовала отдельный завершённый SaveMap-запрос.
Это не остановка по памяти. Контакт на прежней сетке не исправил сцену:
in-component/stiffness5000/radius0,2cm дал недопустимые координаты уже при64°;
inter-geometry/stiffness100/radius0,1cm/SORoff сошёлся при64°/105°, но разошёлся
при142,4°. Эти варианты не перенесены в рабочий viewer.
Завершённые пробы находятся в
`data/epic/emil/tutorial-right/interactive/deep-flex-diagnostic/`;
снимки/служебные скрипты — `.cache/unreal/deep-flex-diagnostic/`.

В исходниках UE5.8.4 CL58902052 `FleshDeformerImpl::GetEmbeddedPosition`
вычисляет `RotatedOffset`, но применяет `Pos -= Offset`. Этот evaluator
используется CPU-экспортом Geometry Cache. Подготовлен
[патч-кандидат](../integrations/unreal/patches/README.md), **не применённый
к установленной DLL и пока без нативной проверки исправленного экспорта**.
HLSL-путь также требует отдельной проверки согласованности. Обучать новую
модель на прежних ошибочных targets для устранения этой ошибки не требуется.

Перечитан [урок Epic, раздел6](https://dev.epicgames.com/community/learning/tutorials/RZwB/unreal-engine-chaos-flesh-muscle-simulation-tutorial-5-6):
там прямо предусмотрено уменьшение расчётного Fat static mesh. Наши4000/600
треугольников не являются указанными в тексте урока нормативами. В InteractiveV1
до600 уменьшен только расчётный прокси; подробная отображаемая поверхность
содержит193774 треугольника. Достаточность600 не была подтверждена сравнением
качества по разрешению. Подробный прежний Fat volume7213/20970 пока не
подключён к исправленному интерактивному стенду. Рабочие кеши/ML не заменены.
Патч проверен через `git apply --check`, применение и обратный `--check --reverse`
на workspace-копии исходника UE. AST нового Python-аудита и `git diff --check`
прошли; C++ не компилировался. После остановки собственной PIE служебный
редактор53336 закрыт штатно; оставшихся UE-процессов не обнаружено.

Дополнительный анализ тех же USD-массивов без запуска UE:
`.cache/unreal/deep-flex-diagnostic/inversion-locations.json` содержит центры
инвертированных элементов и расстояния до фактического центра локтя.
При135° у brachialis15 инверсий в1,89–2,69cm от локтя, у бицепса5 в3,39–4,46cm;
при160° — соответственно14 в1,73–2,57cm и3 в3,92–4,48cm. Fat-инверсии
находятся в5,64–8,72cm и4,02–8,65cm. Это локализация в рассчитанных частицах,
не доказательство конкретной ошибки закрепления: влияние сетки, кинематики
и связей ещё не изолировано контролируемым сравнением.

Поиск по `RotatedOffset`, `FleshDeformerImpl::GetEmbeddedPosition` и
`CollectionTetrahedralBindingsFacade` в публичных источниках Epic не выявил
идентифицированного сообщения/тикета именно о неиспользуемом повёрнутом offset.
В [обсуждении урока5.5](https://forums.unrealengine.com/t/tutorial-chaos-flesh-muscle-simulation-tutorial-5-5/2219525)
Yushan Han19.03.2025 подтвердил **другую** ошибку `GenerateSurfaceBindings`:
выбор неоптимальных поверхностных треугольников, исправленный для5.6.
Этот ответ не является подтверждением нашего подозрения для5.8.4. Отсутствие
найденного публичного тикета не доказывает отсутствие внутренних сообщений Epic.

## Инструкция повторной сборки рига — 2026-11-29

Сохранена [инструкция агенту](unreal-muscle-rig-workflow.md) по исходному
ригу, Flesh, активациям, кешу, ML и MuJoCo. В `AGENTS.md` добавлено правило
читать её перед новой сборкой; исторический handoff связан с актуальным путём.
Проверены локальные ссылки трёх документов, парность fenced blocks,
Python-пример через `ast.parse`, шесть PowerShell-примеров через
`System.Management.Automation.Language.Parser` без исполнения и
`git diff --check`. Ошибок нет. Изменения документационные: UE, запись FEM
и обучение для этой задачи не запускались; результаты предыдущей сборки
остаются в разделах ниже.

## Итоговая Python suite интерактивного стенда — 2026-11-29

После завершения нативных проверок, при закрытых UE/viewer, выполнена полная
suite. Перед запуском подтверждено, что `D:/myo/.cache/pytest-interactive-final-20261129`
ещё не существует и находится внутри workspace `.cache`; внешний Temp не использовался.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m pytest -q --basetemp D:/myo/.cache/pytest-interactive-final-20261129
```

**233 passed, 3 skipped, 6 warnings in68,13s**, exit0. Предупреждения прежние:
SB3 о нормализации Box action space и Gymnasium о бесконечных границах
наблюдений. Новые тесты для этого прогона не добавлялись. Этот запуск
подтверждает Python suite; отдельные нативные UE-проверки и измерения
производительности приведены в своих разделах.

## InteractiveV1: обычный просмотр 60 FPS и без лимита — 2026-11-29

После нативной проверки семи сценариев отдельно запущен обычный ручной
viewer без полного QA-чтения 87 костей и без снимков:

```powershell
.venv/Scripts/python.exe scripts/view_emil_interactive.py --fps 60
.venv/Scripts/python.exe scripts/view_emil_interactive.py --fps 0
```

Windows, UE5.8.4, D3D11, 1280×720, 12 логических CPU, прежний guard8GiB/
reserve7,2GiB/freeRAM+commit6GiB/VRAM8192MiB/GPU75°C. Оба запуска выполнены
на изолированном Codex desktop. Обычный режим получал настоящие пакеты
MuJoCo и сохранял native readback позы/активаций; тяжёлые проверки всех
костей и диагностические α-копии не выполнялись.

| Лимит | FPS, последнее окно2s | p95 кадра | CPU job, среднее | GPU устройства, среднее |
| --- | ---: | ---: | ---: | ---: |
| 60 | 59,71 | 16,91ms | 19,42% | 38,68% |
| 0, без лимита | 247,94 | 4,75ms | 38,04% | 48,20% |

CPU/GPU усреднены за последние 30–5 секунд до закрытия: 31/30 внешних
замеров. CPU относится ко всей группе демо и нормирован на весь процессор;
GPU относится ко всему устройству. Это не измерение отдельных стадий
GPU/CPU и не доказательство определённого аппаратного bottleneck.
Пиковый commit job3,443/3,460GiB; минимум свободной RAM17,89/17,78GiB;
VRAM за весь запуск до1522/1442MiB, температура до52/58°C.

Профили `20261129T075015767062Z-tutorial-interactive` и
`20261129T075321738086Z-tutorial-interactive`, сводка
`.cache/unreal/interactive-performance-summary.json`. Оба завершились
`exit0`, `active_processes_after_stop0`, без fatal и с `viewer_ready=True`.
Замер закрыт `WM_CLOSE` только в проверенном окне собственного PID на
Codex desktop; мышь/клавиатура и фокус пользователя не использовались.
Таймер выхода в пользовательский viewer не добавлен: `Esc` или крестик окна.

Сохранённые 33 кадра функционального теста просмотрены отдельно: реальный
сгиб141,13°, три слоя и видимый отклик на активацию при том же угле.
В Fat на глубоком сгибе остаются локальные пересечения у локтя;
кожа имеет складку, кисть показана костями за пределом исходной поверхности.
Эти ограничения качества не скрываются результатом численных проверок.

## Интерактивный Emil: MuJoCo и три ML-поверхности в отдельном viewer — 2026-11-29

**Нативная совместная проверка прошла** на UE 5.8.4 CL58902052, Win64,
CodexSandboxDesktop, при лимите30FPS. MuJoCo свободно рассчитывает сустав,
скорость, задержанные мышечные команды, активации и упругие сухожилия.
Визуальная граница передаёт фактический угол и три явно агрегированные
активации в полный87-костный риг и отдельные native ML-компоненты
Muscles/Fat/Skin. Runtime Flesh и проигрывание тканевого кеша выключены.

Фактические команды:

```powershell
.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_live_visual.py --args-file .cache/unreal/requests/interactive-viewer-prepare.json --timeout 120
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-quit-editor.py --args-file .cache/unreal/requests/interactive-viewer-prepare.json --timeout 30
.venv/Scripts/python.exe scripts/view_emil_interactive.py --test --test-captures --fps 30
```

Private `InteractiveV1/L_RightInteractiveViewerV1` и `interactive.json`
подготовлены за2,390s. Все три сохранённые модели прошли проверку Global32,
точного порядка `ulna_r` и трёх кривых,33 morph targets. Служебный editor
закрыт отдельным последующим callback: exit0, children0, fatal markers нет.
Успешный игровой профиль —
`.cache/unreal/profiles/20261129T074717284688Z-tutorial-interactive`:
**exit0, children0,71,843s**, `native_game_validated=true`.

| Физический этап | Запрошенная цель | Фактический угол MuJoCo на снимке |
|---|---:|---:|
| Удержание | 40° | 40,0983° |
| Подъём | 110° | 108,4872° |
| Глубокий сгиб,3s | 145° | **141,1337°** |
| Опускание | 35° | 35,8481° |
| Слабое усилие0,35 | 70° | 70,0126° |
| Отпускание | 70°, усилие0 | 17,1674° |
| Коактивация0,16 | 70° | 66,7116° |

Глубокий сгиб требует настоящего угла145±5°, иначе тест завершается ошибкой.
Полученные141,1337° удовлетворяют этому отдельному критерию, но не означают
точного достижения145° за3s. `qpos`, скорость и активации физики не
перезаписывались для снимков. После приостановки транспорта дочитывается
уже отправленный шаг; проверяемый renderer readback связан с точным
`input_sequence`, включая задержку нативной оценки на кадр.

На всех четырёх SMC проверены фактические локальные TRS **всех87 костей**,
неподвижные плечо/локоть и три настоящих `get_curve_value`. Максимумы
на физических и диагностических снимках: ошибка угла0,000065154°,
креплений0,000054988cm, локальных позиций0,000091707cm,
нормализованного quaternion0,000002705, scale0,000001556,
кривых0,000000005575. Прежние допуски1e-4cm/1e-5quat/1e-5scale сохранены.
Все три native ML instance совместимы, post-initialized, имеют NetworkInstance
и зарегистрированный LOD0 morph buffer.

Получены **33 PNG1280×720**: семь физических состояний × три слоя,
шесть ML0/1 сравнений и шесть снимков отклика на активацию. Для сравнений
HUD выключен, камера и физический снимок удерживаются. Host-проверка
реальных PNG считает пиксели с max RGB difference >6; минимум50 пикселей.

| Поверхность | Изменившиеся пиксели ML0/1 | Изменившиеся пиксели α0/α1 при одном угле |
|---|---:|---:|
| Muscles | 5479 | 10077 |
| Fat | 2609 | 6597 |
| Skin | 2582 | 5071 |

Вторая колонка проверяет видимый ML-эффект; третья отдельно исключает
объяснение только средней обученной формой. Для третьей используется
**отдельный renderer-only fixture**: копия остановленного физического
снимка с изменением только активаций, покой0 против BIClong/BICshort/BRA1,
TRI0. Его внешний schema — `myo.emil_renderer_fixture.v1`; он никогда не
отправляется в MuJoCo и не объявляется настоящей физической телеметрией.
Угол и все87 поз остаются теми же. После шести кадров восстановлен
неизменённый реальный пакет и подтверждён нативный physical readback.
В итоговом `emil.json` обе host-проверенные flags —
`rendered_gpu_effect_proven=true` и `rendered_gpu_activation_response_proven=true`;
отдельный раздел — `renderer_activation_fixture`.

Исправлена подтверждённая ошибка runtime lifecycle: `AddComponentByClass`
помечает компонент как UserConstructionScript; последующий
`set_editor_property` вызывал PostEditChange/RerunConstructionScripts и
удалял только что созданные SMC. Отсюда ownerNone, numBones0 и отсутствие
SingleNode. Runtime tags и VisibilityBasedAnimTickOption теперь присваиваются
напрямую без редакторского PostEdit. Настоящие owner, asset и87 костей
проверены в `live-visual-initialization.json`; счётчик не подменён метаданными.
Три прежние попытки остановлены guard по явной ошибке до кадров; ещё одна
выявила законный `None` в верхнем physical limit. UI теперь получает
отдельный диапазон команд15–160° из учебного покрытия. Это ограничение выбора
цели в интерфейсе, не новый физический стоп: V2 `[15°, null]` сохранён,
фактический угол не обрезается. За пределом0–180° рендер явно завершается
ошибкой; вне учебных15–160° сообщает об экстраполяции.

После игры SHA/size **12 файлов manifest**, **14 защищённых исходных файлов**
и **трёх Geometry Cache** совпали. Последняя проверка записана в
`source-files-validation.json` успешного профиля. Поверхности, прежние модели,
Skeleton, физика и записанные частицы не изменены.
Пиковый job3,483GiB, свободно не менее17,827GiB, VRAM1862MiB, GPU≤53°C;
фатальных сообщений нет. Это конечная QA-проба с проверками87 костей и
снимками; её FPS и GPU peak не являются обычной производительностью viewer.
Обычная проба60FPS и финальный полный pytest записываются отдельно.

Просмотрены реальные кадры удержания, глубокого сгиба и α0/α1: мышцы
подробные, поверхности гладкие, прежней манжеты вокруг предплечья нет.
При глубоком сгибе в Fat остаются небольшое красное пересечение у внутреннего
локтевого сгиба и складка кожи. Это качество прототипа, не анатомическая
валидация. Исходные кожа/Fat заканчиваются у запястья; кисть показана костями.
Клавиатура/мышь здесь не автоматизировались: тест подавал явные команды
через тот же bridge; H/camera input проверены кодом, реальное ручное управление
не объявляется пройденной OS-проверкой.

## Интерактивный Emil: три обученные Global-модели — 2026-11-29

Три независимые native Neural Morph-модели `InteractiveV1/ML/MLD_{Muscles,Fat,Skin}V1`
обучены на 55 настоящих кадрах 0–54 своих Geometry Cache. Каждая использует
**Global32, два скрытых слоя по 128 нейронов, 20000 итераций CUDA RTX 3060**.
Входы: локальное вращение `ulna_r` (шесть чисел) и три независимые кривые
`BicepsActivation`, `BrachialisActivation`, `TricepsActivation` — всего 9 чисел.
Полный исходный риг остаётся из 87 костей; Local bone masks не используются.
Это модели квазистатических нативных деформаций, не динамики мягких тканей.

| Модель | Native base vertices | Trained bones / curves | Native morph targets | Фактическое время |
|---|---:|---:|---:|---|
| Muscles | 17885 | 1 / 3 | 33 | Полный native Train: 189,828 с |
| Skin | 11141 | 1 / 3 | 33 | Полный native Train: 137,219 с |
| Fat | 96887 | 1 / 3 | 33 | Лог CUDA optimizer: 04:08; отдельный CPU export: 14,281 с |

В каждом сохранённом `.uasset` прочитаны `MLDeformer.IsTrained=True`,
`MLDeformer.MorphModel.NumMorphTargets=33`, `MLDeformer.Trained.NumBones=1`,
`MLDeformer.Trained.NumCurves=3` и соответствующий `NumBaseMeshVertices` из
таблицы. 33 включает среднюю форму и 32 обученных morph targets.
Штатный `FMLDeformerEditorToolkit::Train(true)` выполнил sampling, вызов
установленного Epic PyTorch trainer и генерацию native morph buffers.
Свежий context каждый раз проверял на 18 float32 битовое равенство штатной
list-передачи и bounded memoryview-передачи в native TArray.

Фактически выполненные запросы включали:

```powershell
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-validate.json --timeout 180
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-prepare-muscles.json --timeout 600
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-train-muscles.json --timeout 3600
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-prepare-skin.json --timeout 600
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-train-skin.json --timeout 3600
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-fat-batch16.json --timeout 180
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-native-prepare-fat.json --timeout 600
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-train-fat.json --timeout 5400
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-native-training-action.py --args-file .cache/unreal/interactive-native-training-resume-fat-cpu.json --timeout 1800
```

Fat потребовал отдельного разбора памяти. Подготовка в процессе после двух
моделей остановлена guard при peak job 7,449 GiB; первый fresh Train с прежним
batch 128 — на первой итерации, peak 7,227821 GiB, до checkpoint. Повторять
20000 итераций с теми же условиями не стали. Только у собственного ещё
необученного Fat изменён штатный `batch_size` с 128 на 16, с отдельным журналом
before/after SHA. Скрытые 128 нейронов, Global32, входы и 20000 итераций
сохранены. Официальный batch 16 optimizer завершил все 20000 итераций, last
average loss 0,00251; этот loss не является доказательством качества рендера.

После optimizer сохранены state, deltas, inputs/outputs и официальный `.nmn`
с SHA каждого файла. Затем native export превысил прежний резерв:
peak job 7,258366 GiB, `job_commit_reserve`, children 0, fatal markers нет.
Повторное обучение не запускалось. В свежем EMPTY editor выполнен только
**CPU export resume** по точному завершённому checkpoint, без optimizer state
и без CUDA optimizer: 14,281 с, peak job 7,077843 GiB. Полученный официальный
`.nmn` побайтово совпал с checkpoint; обученные веса и массив deltas не
изменились. Сохранённая training provenance по-прежнему указывает
`NVIDIA GeForce RTX 3060`, batch 16. Общие пределы job 8 GiB, soft reserve 7,2 GiB,
свободных RAM/commit 6 GiB, VRAM 8 GiB и GPU 75°C не ослаблялись.

Checkpoint directories под `data/epic/emil/tutorial-right/ml-checkpoints`:
Muscles — `20261129T070906Z`, Skin — `20261129T071402Z`, Fat — `20261129T072837Z`.
Итоговые native журналы — `ml-training-MLD_{Muscles,Skin,Fat}V1.json`;
неудачная batch 128 и завершённая batch 16 с прерванным export сохранены отдельно.
Сводка: `interactive/ml-trained-summary.json`.

Настройки материалов и default deformer изменены только на трёх собственных
render meshes. До и после подготовки совпали SHA полного native geometry
snapshot: позиции, веса, topology, UV, normals и 87 reference bones.
Повторное использование допускает только точные import/render before/after
SHA, не произвольную новую версию. Для Skin отдельно исправлено отсутствие
package UMetaData после duplicate: скопированы шесть точных tags исходной V2,
после полной повторной проверки геометрии; source V2 не изменён.
После всех обучений проверены SHA/size **14 защищённых файлов** предыдущей
стадии, включая исходные поверхности, Skeleton, прежние модели и RAW USD;
все совпали. Три Geometry Cache также сохранили свои SHA.

Каждый toolkit закрыт отдельно; следующий здоровый Slate callback подтвердил
живую Entry-карту без PIE. Последний Fat export: PID 38064,
`20261129T073409402296Z-editor`, CodexSandboxDesktop. Последующая совместная
игровая проверка MuJoCo+три модели прошла; её отдельные результаты приведены
выше. Обучение само по себе не подтверждает анатомическую точность.

## Интерактивный Emil: 54 нативных состояния и три Geometry Cache — 2026-11-29

В UE 5.8.4 на CodexSandboxDesktop завершена запись **54 состояний**:
углы15/45/75/105/135/160° и девять сочетаний трёх активаций при каждом угле.
Настоящий квазистатический Flesh 5×100 GS сошёлся во всех состояниях за
6000–10000 итераций; вся запись заняла **1049,755s**. Три последовательных
окна по 1000 итераций должны иметь max drift строго менее0,005cm.
Максимальная ошибка фактического угла — 0,00005664°, неподвижных креплений —
0,00005499cm. Позы и активации задаёт учебная анимация; MuJoCo в этой записи
не участвует.

Фактически выполненные запросы записи, финализации и завершившихся экспортов:

```powershell
.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_interactive_dataset.py --args-file .cache/unreal/interactive-record.json --timeout 900
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-fast-finalize.py --timeout 900
.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_interactive_cache.py --args-file .cache/unreal/interactive-cache-export-Fat-args.json --timeout 900
.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_interactive_cache.py --args-file .cache/unreal/interactive-cache-export-Skin-args.json --timeout 900
```

Запрос записи запускает асинхронный расчёт; завершение проверено по настоящему
`dataset/report.json`, а не по возврату команды. Служебный fast-finalize wrapper
проверяет сохранённые SHA перед загрузкой собственной карты и вызывает
`emil_tutorial_interactive_cache.finalize()`; это не пользовательский launcher.

Из **858 native USD samples** выбраны все54 равновесия. Сравниваются все22242
угла процедурной границы через настоящие `faceVertexIndices`, не число3494
общих частиц. Во всех54 случаях max boundary mismatch равен **0cm**;
совпавшая запись отстаёт от номинальной отметки callback ровно на один sample.
Три окна проверены повторно по RAW samples `i−6/i−4/i−2/i`; их максимальный
дрейф — **0,004404913cm**, не RMS. Допуск согласования независимых публикаций
boundary/USD составляет0,01cm и не заменяет строгий предел сходимости0,005cm.
Все выбранные полные массивы частиц и остальные animated attributes
скопированы без изменения значений.

Первый медленный read-only selector остановлен после483,58s, PID24616;
производного USD тогда ещё не было. Записанный Flesh не пересчитывался.
Полные float64-сравнения всех углов переведены на NumPy, с Math.dist fallback
вблизи строгих порогов. Проверены эталонные нормы и соседние float-значения
порогов; нативный USD fixture прошёл за1,532s. Повторная полная финализация
с загрузкой карты заняла **9,194s** и дала точные совпадения выше.

Производный USD содержит **57 samples**: 54 выбранных состояния и три точных
повтора последнего. Это минимальное число для штатного float32 interval count;
`MaxNumFrames55` даёт55 кадров, соответствующих54 состояниям и одному hold
в учебной анимации. Авторские массивы повторов идентичны исходному sample.

| Отдельный native Geometry Cache | Кадры / tracks | Размер `.uasset`, bytes |
|---|---|---:|
| Muscles | 0–54 / 1 | 25860598 |
| Fat | 0–54 / 1 | 211221412 |
| Skin | 0–54 / 1 | 25982171 |

Для каждого прочитаны реальные start/end/duration: **55 кадров**,1,79999995s
при30FPS. Штатный `ChaosDeformable.CreateGeometryCache` работает в собственной
карте `InteractiveV1/Datasets/<Role>/L_<Role>Training`, только с одной ненулевой
surface SMC и сохранёнными native Flesh bindings. Прежние кеши не заменялись.

Первый экспорт Fat остановлен guard на PID51536 при peak job7,3018GiB.
Muscles уже был сохранён. После свежего EMPTY editor PID43532 отдельная Fat
карта загружена напрямую, без удержания всех поверхностей; выполнены штатные
GC и `FMemory::Trim(true)`. Измеренный baseline — **3,426GiB**. Экспорт Fat
прошёл за **35,041s**, Skin — за **8,182s**. Итоговый peak job — **6,134220GiB**,
freeRAM≥15,60093GiB, commit headroom≥7,75558GiB. Guard остался прежним:
job8GiB / резерв RAM и commit6GiB / VRAM8GiB / GPU75°C. Геометрия, число кадров,
штатный codec и условия сходимости для повторной попытки не уменьшались.

После всех попыток RAW74028379B, native CC13929499B, исходная dataset-карта
и завершённый отчёт сохранили SHA из контрольной точки до остановки selector.
RAW SHA256: `1c3cfbf78b3a525cf11415bb7826e37d7aa4ee0399598e8824ae6bc0e31af8c4`.
Хеши исходных поверхностей, Skeleton и прежних моделей также сохранены.
Полные доказательства: `.cache/unreal/interactive-cache-native-result.json`
и `data/epic/emil/tutorial-right/interactive/cache.json`; рабочий профиль
`20261129T070150843434Z-editor`.

Это проверка нативных учебных данных и кешей. Обучение трёх новых Global-моделей
и совместный интерактивный игровой рендер MuJoCo ещё не подтверждены;
квазистатические labels не доказывают инерцию тканей или анатомическую точность.

## Интерактивный Emil: три импорта и точные кривые — 2026-11-29

В работающем UE 5.8.4 CL58902052, PID 24616 на изолированном desktop,
проверены три новые поверхности под `/Game/Generated/EmilTutorialRight/InteractiveV1`.
Muscles/Fat экспортированы штатным ASCII FBX exporter; общий control point
восстановлен только при точном совпадении координат и полного набора весов
костей. Skin — отдельная копия ранее проверенного `SK_RightSkinImportedV2`.
Каждый новый ассет сохранил исходный Skeleton из 87 костей, одну настоящую
`SourceGeometryPart` и получил три собственные кривые: `BicepsActivation`,
`BrachialisActivation`, `TricepsActivation`.

| Новый mesh | FBX control points до/после | Native imported points | Native render vertex map |
|---|---:|---:|---:|
| `SK_RightMusclesImportedV1` | 22988 → 17885 | 17885 | 30059 → 17885 |
| `SK_RightFatImportedV1` | 576064 → 96887 | 96887 | 576329 → 96887 |
| `SK_RightSkinImportedV1` | копия V2 | 11141 | 64650 → 11141 |

Карты получены из настоящего `LOD0.MeshToImportVertexMap`, полностью прочитаны,
не содержат отрицательных индексов и покрывают все imported points. Для большой
Fat-карты ограничение чтения native FString увеличено с 1 до 8 млн символов только
для двух точных новых Fat model/audit packages; остальные вызовы сохранили
прежний предел. Значения карты не записывались и не синтезировались.

Двунаправленная проверка координат и весов дала max error 0 для всех трёх
поверхностей; проверены все треугольники, winding и UV по углам. Max UV error
Fat — 2,98023e-8, остальные 0; допуски geometry 1e-4 см / UV 2e-6 не менялись.
Для Fat первая строгая проверка normals выявила 136 неединичных угловых
нормалей raw MeshDescription, min length 1,85254e-7. Штатный exporter берёт
нормали из построенного `FSkeletalMeshLODModel.GetNonClothVertices().TangentZ`,
а importer выполняет `FVector3f::Normalize`. Поэтому отдельно проверены
**все 581322 угловые нормали** против неизменённых native FBX arrays после
штатного преобразования осей/Normalize: max component error 1,19209e-7 при
допуске 1e-5. При SquareSum≤1e-8 штатный Normalize оставляет вектор неизменным;
в экспортированном массиве таких векторов нет. Это явное преобразование
атрибута освещения, не правка анатомических координат или пропуск проверки.
SHA/size исходных поверхностей, Skeleton и прежних обученных моделей не изменились.

Фактически выполненные native запросы включали:

```powershell
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-ml-action.py --args-file .cache/unreal/interactive-ml-import-muscles.json --timeout 180
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-fat-finish-trim.py --timeout 180
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-ml-action.py --args-file .cache/unreal/interactive-ml-import-skin.json --timeout 180
.venv/Scripts/python.exe scripts/unreal_session.py --script .cache/unreal/interactive-curve-compression-fix.py --timeout 180
```

Последний запрос исправляет обнаруженный отказ полной записи: штатное прежнее
сжатие возвращало 0,5009784698 вместо заданной 0,5, что отклонила строгая проверка.
Только два новых Training/Benchmark клипа переведены на собственный
`CCS_InteractiveUniformV1` со штатным `AnimCurveCompressionCodec_UniformIndexable`.
Для этих точных clips выполнены public Wait/ClearAllCachedCookedPlatformData/
Cache/Wait, затем native RAW и COMPRESSED readback до запуска FEM.
**Все 55 Training frames × 3 кривые и 4 Benchmark frames × 3 кривые совпали с планом
точно: max error 0**, включая 0,5; предел 1e-5 не ослаблялся. Все 87 сжатых костей
совпали с `A_RightElbowAngle`: translation/scale 0, max unit-quaternion error
1,59098e-8 для Training и 7,42166e-8 для Benchmark. Прежний предел roundtrip
RAW/COMPRESSED позиции 1e-4 см отделён от точности кривых; измерено 9,17066e-5 см.
Отчёты: `data/epic/emil/tutorial-right/interactive/ml-{muscles,fat,skin}-import.json`
и `animation-{training,benchmark}-preflight.json` в той же директории.

Отдельная синтетическая USD fixture выполнена настоящим PXR внутри UE:
36 authored samples, выбраны11/23/35, два animated attributes сохранены точно,
исходный USD неизменен, повторное использование сверило hash, ложная
сходимость отклонена. Результат `fixture_only=True`; это проверка селектора,
не готовый Geometry Cache и не новая симуляция тканей.
Артефакты: `.cache/unreal/interactive-usd-native-fixture-1795933498581378400`.
Полная запись 54 сошедшихся состояний, экспорт трёх Geometry Cache, обучение
трёх Global32 моделей и их проверка в новом интерактивном viewer ещё не завершены.

## Интерактивный Emil: нативный Flesh на облегчённой сетке — 2026-11-29

Созданы отдельные производные ассеты `InteractiveV1`: исходная иерархия из
87 костей, неподвижные плечо и ось локтя, изменение только локального вращения
`ulna_r`; угол передаётся в градусы и время клипа только на границе рендера.
Подробные поверхности сохранены. Уменьшены только симуляционные прокси:
3494 частицы, 8218 тетраэдров, 7 групп, 5 активируемых мышц, 883 закреплённые
частицы. Сварка швов и закрытие отверстий относятся только к прокси.

Фактически выполнены через работающий UE 5.8.4 на изолированном рабочем столе:

```powershell
.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_interactive_assets.py --args-file .cache/unreal/interactive-scene.json --timeout 900
.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_interactive_dataset.py --args-file .cache/unreal/interactive-benchmark.json --timeout 900
```

Нативный квазистатический решатель: 5 подшагов по 100 GS-итераций,
активации из анимационных кривых. При одинаковом угле 75° выполнены покой,
активация бицепса/брахиалиса 1, расслабление. Все три состояния сошлись за
8000 итераций каждое: три последовательных окна по 1000 итераций с
максимальным дрейфом менее 0,005 см. Полная проверка заняла 76,92 с;
последние интервалы по 500 итераций — около 1,16–1,23 с.
RMS изменения нативной границы при активации — 0,64353 см, максимум —
3,10482 см; RMS остатка после расслабления — 0,000512 см.
Отчёт: `data/epic/emil/tutorial-right/interactive/benchmark/report.json`.

Первая проверка ошибочно сравнила число углов треугольников с числом частиц;
исправлена проверка представления: процедурная граница содержит 22242 угла,
а расчётная сетка — 3494 общих узла. Повторная нативная проверка прошла.
Эти числа подтверждают работу передачи активаций и сходимость данного
решателя, но не анатомическую точность, инерцию тканей или готовность
совмещённого интерактивного вьювера. Обучение трёх новых ML-моделей и
проверка их игрового рендера ещё не завершены.

## Интерактивный MuJoCo: физический процесс и обмен — 2026-11-29

Добавлены `myo.emil_interactive` и `emil_interactive_bridge.py`: отдельный
headless MuJoCo-процесс принимает угол, усилие и коактивацию, а UE получает
последнее готовое состояние без ожидания в игровом потоке. Физика использует
`configs/d1_unreal_demo.json` и причинную эвристику; горизонт эпизода явно
увеличен до 24 часов. Автоматических сбросов позы и прямых записей `qpos/qvel`
при управлении нет. Рендер не передаёт деформации обратно в MuJoCo.

Проверены реальные свободные движения: цель110° удерживается около109,99°;
коактивация0,16 меняет установившийся угол до110,03°. При отпускании новая
команда возбуждения становится нулевой, но задержанное возбуждение и
активация сохраняются: transport delay40ms и activation/deactivation
15/50ms действуют раздельно. Рука свободно опускается до17,17°, затем
восстанавливает цель55° до54,99°. Защитная эвристика сохраняет обычный путь
задержки и мышечной динамики. Это проверка данного сценария, не доказательство
успешной обученной policy или физиологической точности.

Два новых поведенческих теста проверяют движение/коактивацию/отпускание и
настоящий subprocess: неблокирующий старт, завершение уже отправленного шага
при паузе, отсутствие накопленных шагов после возобновления, явный reset и
чистый выход. Телеметрия `myo.character_state.v2` сохраняет раздельно команды,
задержанное возбуждение, активацию, силу, деформацию сухожилия и capacity.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_emil_interactive.py tests/test_emil_live.py --basetemp .cache/pytest-interactive-20261129b
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m pytest -q --basetemp .cache/pytest-interactive-full-20261129
```

Результаты: **5 passed in12,22s** и **233 passed,3 skipped,6 warnings
in103,79s**. Окружение: Windows, Python3.12.13, MuJoCo3.17.0. Для полной suite
установлен объявленный extra `.[dev,train]`, включая отсутствовавший
`stable-baselines3 2.9.2`; прежние26 collection errors устранены. Новая
интерактивная эвристика SB3 не использует, обучение policy здесь не проводилось.
Предупреждения относятся к прежним SB3/Gymnasium Box-проверкам. Компиляция
обоих новых модулей через `py_compile` также прошла.

**Новая нативная визуальная интеграция ещё не проверена:** фиксированный
правый шарнир, новые Flesh simulation proxies, перенос шести активаций и
совместная работа MuJoCo с мышцами/подкожным слоем/кожей требуют отдельных
UE-проверок. Успех headless-тестов не означает готовности всего интерактивного
стенда; результаты предыдущего viewer ниже относятся к прежней сборке.

## EmilTutorialRight: отдельный viewer и производительность — 2026-11-29 MSK

Готов отдельный **uncooked UE `-game` viewer** с native Flesh cache и
обученными Neural Morph-моделями V2 skin. Команды из корня Windows-проекта:

```powershell
.\view-emil-demo.cmd --ml-skin
.\view-emil-demo-curves.cmd --ml-skin
```

Движение и статическое напряжение, три слоя1/2/3, camera/Space/Esc реализованы;
обычный запуск не имеет таймера выхода. Все служебные проверки выполнялись
на CodexSandboxDesktop без пользовательского ввода. MuJoCo к этой чистой
сборке не подключён; FEM quasistatic, активен один бицепс. Остальные мышцы
пассивные. Это не подтверждение анатомической точности или полного D1.

Native команды `scripts/view_emil_demo.py --mode <lift|curves> --ml-skin
--test --test-captures --fps <30|60>` прошли для всех четырёх сочетаний:

| Режим / лимит | UTC-профиль | Max boundary error, cm | Max bone quaternion error |
|---|---|---:|---:|
| lift30 | 20261128T215834438544Z-tutorial-game-lift | 0,00030917 | 2,7041e-6 |
| lift60 | 20261128T220009698910Z-tutorial-game-lift | 0,00046933 | 2,7041e-6 |
| curves30 | 20261128T220130081985Z-tutorial-game-curves | 0,00001706 | 1,5067e-8 |
| curves60 | 20261128T220256492179Z-tutorial-game-curves | 0,00001706 | 1,5067e-8 |

Каждый: viewer_ready/native_game_validated/ok=True,4 состояния с повтором
цикла,12 PNG,87 костей, natural clocks/forced_pose_alignment=False.
Native registered weights109/115 finite, mean1, compatible/postinit/valid
transforms=True. Skin/Bones BicepsActivation совпали точно на четырёх
curve-состояниях. Все четыре процесса: **exit0 / owned children0**;
peak job3,28–3,42GiB. Root просмотрел native peak muscles/skin обоих режимов:
напряжение меняет форму, прежних pepper-разрывов не видно. Default camera
сдвинута для общего диапазона движения; пользовательская орбита сохраняется.

Обычный benchmark, **без test/captures/debug mesh/diagnostic ABI**:
`scripts/view_emil_demo.py --ml-skin --fps 60 --benchmark-seconds 20`.
Профиль `20261128T220943127395Z-tutorial-game-lift`, duration20s послеready,
три слоя по≈6,7s; берётся последнее двухсекундное окно каждого слоя.

| Слой | FPS | p95 frame, ms | CPU job, % всей машины | GPU, % | VRAM, MiB |
|---|---:|---:|---:|---:|---:|
| Мышцы | 59,893 | 17,676 | 18,90 | 39 | 1632 |
| Подкожный | 59,881 | 17,340 | 20,50 | 34 | 1726 |
| Кожа | 59,898 | 17,389 | 20,59 | 38 | 1664 |

FPS/frame window — **time.perf_counter / QueryPerformanceCounter**,
resolution1e-7s. Ранее time.monotonic/GetTickCount64 имел resolution15,625ms
и ложный p95≈31ms; временные отметки performance исправлены, часы
анимации/кеша/длительности не менялись. Resource values — свежие snapshot
guard, не средние за всё окно. Peak job3,176GiB,freeRAM>=15,783GiB,
GPU<=53°C; native exit0/children0. Лимит60FPS не измеряет hardware ceiling;
`--fps 0` доступен отдельно. Guard8GiB/freeRAM+commit6GiB/VRAM8GiB/GPU75°C
не ослаблялся. После запусков manifests/source/golden hashes совпали.

Синтаксис visual scripts проверен **embedded UE Python3.11 compileall**,
`git diff --check` прошёл (только прежние CRLF warnings). Обязательный
`.venv/Scripts/python.exe -m pytest -q` выполнен: **26 collection errors**,
нет optional train dependency `stable_baselines3`; общая suite не пройдена.
Renderer/live subset `test_emil_bench_rig.py test_unreal_geometry.py
test_unreal_muscles.py test_emil_live.py` — **7 passed in6,42s**.
Первый subset запуск получил3 temp PermissionError; повтор использовал
новый проверенный workspace `--basetemp` под `.cache/` и прошёл.

**Закрытие training editor проверено нативно:** профиль
`20261128T221251539534Z-editor`, PID36336, CodexSandboxDesktop.
Открыт только сохранённый CurvesV1 toolkit (11,937s), action
`close_native_editors` закрыл1 принадлежащий проекту editor (0,079s).
Следующий отдельный здоровый Slate callback подтвердил живой world и
закрытый toolkit; QUIT выполнен ещё одним запросом. **Exit0 / children0 /
fatal markers нет**, peak job5,865GiB,freeRAM>=14,349GiB. PoseV2/CurvesV1,
исходная Skin и Skeleton сохранили все четыре SHA/size. Подготовки,
обучения и сохранения не было. Это подтверждает обход прежнего AV при
выходе с незакрытым ML training toolkit. До QUIT нужно дать отдельному
Slate callback завершить закрытие. Все служебные UE закрыты.

## EmilTutorialRight: 11 сошедшихся состояний активации — 2026-11-28

**Отдельный uncooked `-game` Lift30 прошёл:** профиль
`20261128T215834438544Z-tutorial-game-lift`,56,53s с запуском UE,
viewer_ready/native_game_validated/ok=True. Четыре состояния
forward/peak/return/restarted,12 native PNG, все три слоя. Native ML:
compatible/post_initialized/valid_transforms=True,109 finite weights/mean1.
Все87bone transforms проверены без принудительного выравнивания:
max translation6,647×10⁻⁵ cm, unit quaternion2,704×10⁻⁶.
Max published native boundary error **0,0003092 cm**, tol0,01cm.
CacheMode Play прочитан нативно; исходные source/derived fingerprints
сохранены. Native exit0,owned children0; peak job3,281GiB,
freeRAM>=15,79GiB,VRAM<=1750MiB,GPU<=52°C. Снимки peak muscles/skin
просмотрены: реальная согнутая правая рука, форма бицепса и кожа без прежних
pepper-разрывов. Lift60 `20261128T220009698910Z-tutorial-game-lift` тоже
завершён с ok/native_game_validated=True; итоговые сводные метрики проверяются.

До этого три старта обнаружили различия `-game`: snake aliases у struct
UPROPERTY заменены точными CPP names; EditOnly ECacheMode нельзя Pythonize,
обычный просмотр проверяет IsRecording=False+immutable Play map, тест читает
точный mode через PropertyPath. CVar SimulationMesh0 очищает debug sections;
только тест включает его1 при невидимом mesh. Native source подтверждает:
UpdateFromSimulation копирует published FleshBuffer.Dynamic Vertex в
DynamicCollection, RenderProceduralMesh читает эти позиции/face indices.
Проверка использует настоящий output, не подставленные USD значения.
Обычный просмотр оставляет debug mesh0. FPS тяжёлого теста с captures и
Python-проверкой всех вершин не является замером скорости обычного viewer;
отдельный steady benchmark ещё предстоит.

**Native V2 curve ML render проверен.** Команда
`.venv/Scripts/python.exe scripts/view_emil_tutorial.py --stage curves --play-cache --ml-skin --test --test-captures --test-timeout 600`
прошла в `213835327527Z-editor/tutorial-curves-1795902376854444200`:
finished=True/ok=True,4 состояния rising/peak/released/restarted-peak,
16 native PNG. Boundary error <=**1,5267×10⁻⁵ cm**, все held drifts **0**.
Нативная сеть совместима, post-initialized, имеет115 finite weights.
До/после диагностического Tick во всех ON состояниях веса **побитово
совпадают**: обычный running inference уже работает. Peak RMS весов0,721643,
max2,74657, mean morph=1. Только остановленный OFF capture оставлял старые
веса (componentWeight0/meanMorph1); test-only `evaluate_held_pose` вызывает
официальный `UMLDeformerModelInstance::Tick(0, component weight)` и
`MarkRenderDynamicDataDirty`, подтверждая115 точных нулей перед OFF PNG.
Это не новая реализация inference и не запуск FEM.

Просмотрены peak ON/OFF, released, muscles и fat. На V2 кадрах не видны
прежние pepper-разрывы швов. Peak ON/OFF отличается5439pixels>8/maxRGB206;
peak/released при одной позе костей —5325pixels>8; restarted peak ON/OFF —
5440pixels>8. Это подтверждает изменение рендеримой формы, не ошибку
геометрии в cm или анатомическую точность. Первый stale-OFF прогон
`tutorial-curves-1795902205270461900` failed и в подтверждение не включён.
Проверка отдельного `-game` viewer на этом этапе ещё не выполнена.

Обе private standalone карты подготовлены нативно: curves **11,281 s**,
lift **2,859 s**, FEM выключен и `PrimaryComponentTick.bStartWithTickEnabled=False`
сохранён до BeginPlay. Lift использует собственный6s/181sample/87bone clip,
официальный full-precision ACL high-fidelity codec с error0. Перед
компрессией очищаются только собственные cached cooked data публичным
`UAnimSequence::ClearAllCachedCookedPlatformData`; исходный клип не меняется.
Authored source RAW → собственный COMP: max translation9,17066×10⁻⁵ cm,
normalized quaternion2,69715×10⁻⁶, scale1,37×10⁻⁶, curve0; исходные пороги
1e-4cm/1e-5quat не ослаблялись. В manifest сохраняются исходные RAW poses.
Source RAW и source COMP дают разные результаты оценки; по всем87bones
разница до0,2582quat/1,371cm, её нельзя списывать на небольшой codec noise.
Соответствие standalone клипа native тканевому кешу проверяется отдельно.

Штатный `QUIT_EDITOR` после обучения дал **native access violation / code3**,
а не guard stop: peak7,049GiB<7,2. Стек: FMLDeformerEditorModel::ClearWorld
→ UWorld::EditorDestroyActor → GetWorldSettings, уже после EnginePreExit
при разрушении training toolkit. Все owned процессы завершились.
Нельзя помечать этот прежний выход чистым. Для следующих сессий перед QUIT нужно
закрыть только принадлежащие проекту ML asset editors, освободить их
подготовленные pointer contexts и дать Slate обработать закрытие.
`-game` не создаёт training toolkit. Четыре его проверки прошли;
проверка корректного закрытия training toolkit описана в новом разделе выше.

Native import `SK_RightSkinImportedV2` проверен командой action
`verify_skin_fbx_v2` за **2,344 s**: 11 141 исходная и импортированная точка,
22 108 треугольников, 87 костей, max position/weight error **0**, UV error
2,98×10⁻⁸, normal component error 1,97×10⁻⁵. Один SourceGeometryPart,
native imported count 11 141, все 11 141 ID присутствуют в render→import map.
Source Skin/Skeleton и ImportedV1 fingerprints неизменны. Первоначальный
ложный отказ strict check вызван нулевым кэшем нового audit ML asset:
PreSave обновляет только vertex map; публичный `UpdateNumBaseMeshVertices`
инициализирует число по настоящему LOD0.MaxImportVertex. Повторная проверка
исправила provenance/tag существующего V2 без повторного импорта геометрии.

Action `prepare_pose_v2` прошёл за **21,516 s**: собственные surface bindings
и private map, native Geometry Cache **91 кадр 0..90 / 3 s / 1 track**,
18 bone inputs, 11 141 base vertices, 20k iterations/CUDA подготовлены.
Метаданные `BicepsActivation` скопированы на новый SkinV2 до обучения,
без изменения исходного Skeleton. Исходный USD не пересчитывался;
protected source/cache/model hashes совпали.

Полный native PoseV2 training **завершён и сохранён** за **211,000 s**
в свежем сеансе `20261128T212747730550Z-editor`: Local6, 20 000 iterations,
CUDA RTX3060, 18 bones / 0 curves / 11 141 vertices / 91 samples,
bone masks=False. Нативные сохранённые tags: IsTrained=True,
109 morph targets. Asset 43 191 845 байт, SHA256
`ba66532c625596a7b433babe8f762f88952cb5528d009aec9dafecea1bd49207`.
Checkpoint `20261128T212928Z` полностью сохранён до native export;
official Python result=0. Последний лог optimizer19901: avg loss0,00648;
это training loss. Read-only CPU-реконструкция Epic Local checkpoint
для samples0/45/90 дала RMS fit error0,19528/0,01195/0,01382 cm;
это не native render, independent validation или backend equivalence.

Native curve Geometry Cache V1 экспортирован в private Curves map за
**3,844 s**: 11 кадров0..10,1track,duration10/30s. Затем
`prepare_curves_v2` прошёл за **15,328 s**: собственные V2 skin bindings,
native GC11frames и отдельная модель `MLD_RightSkinCurvesV1` с
91+11=102 samples,18bones+1curve. Все protected source/pose/model hashes
сохранены. `prepare_native_training` прошёл за **1,109 s**: actual native
IsCompatible=True, curve name BicepsActivation,102frames/11141vertices,
resampling=True и stock callback проверены.

Curve optimizer **выполнил все20 000 iterations**, avg loss **0,00650**;
checkpoint `20261128T213439Z` сохранён полностью, официальный `.nmn`
создан и успешно прочитан UE; native postprocess начал115morphs.
Guard остановил процесс по job_commit_reserve при peak **7,258 GiB**,
после checkpoint и до сохранения конечного ассета. Свежая изолированная
сессия `20261128T213835327527Z-editor`, PID15636, повторила float-transfer
и preflight, затем action `train_native` с `resume_checkpoint` прошёл за
**2,875 s**, **optimizer_rerun=False**. Native asset сохранён: IsTrained=True,
115morphs/18bones/1curve/11141vertices,45 396 988 байт, SHA256
`d7fc32a5f76936cae54bd4fe4253b5719e1f3eeb6b7cf3aeb5ab57f6ce343bb7`.
Новая проверка жизни UE в `unreal_session.py` вернула guard-причину сразу.

Read-only CPU-реконструкция curve checkpoint проверяет actual sampler
order: pose rows0,2,..20,22..101 совпали с отдельным pose dataset;
curve rows1,3,..21 имеют исходные0→1→0 и точно одинаковые bone inputs.
Skin response RMS0,80636 cm против native labels0,81115 cm; RMS error
разницы0,01049 cm. Predicted release≈0, native target release0,00415 cm.
Это fit на обучающих данных, не проверка GPU, произвольных новых поз или
анатомической точности. Самpler чередует доступные клипы по frame index;
предположение о последовательных91+11 rows для диагностики неверно.

Первый запуск PoseV2 из накопившего FEM/import сеанса остановлен guard
на первой итерации: peak job commit **7,205 GiB**, резерв 7,2 GiB при
лимите 8 GiB; available RAM оставалась >14 GiB, GPU <=53 °C. Кеши,
подготовленные ассеты и preflight сохранены; checkpoint оптимизатора ещё
не был создан. Ограничения не увеличивались. Служебный UE перезапущен
как `20261128T212747730550Z-editor`, PID60072, тот же CodexSandboxDesktop;
background_realtime=true. Повторные float-transfer/preflight прошли;
с 21:29:34 UTC выполнен успешный новый полный20k проход. В `unreal_session.py`
добавлена проверка жизни исходного UE во время ожидания ответа, чтобы
остановка guard не оставляла клиента ждать до двухчасового timeout.

Нативная запись `194617212941Z-editor/tutorial-curves-1795895490238017300`
завершилась **finished=true, ok=true**. GS 5×100, quasistatic, gravity off;
11 состояний `BicepsActivation` 0→0,2→…→1→…→0 при неподвижных 87 костях.
На состояние потребовалось 4 000–25 000 GS sweeps. Каждое принято после
трёх последовательных окон по 1 000 sweeps с max drift <0,005 cm.
Разница исходного покоя и полной активации по 140 244 углам границы:
RMS **0,68012444 cm**, max **3,106616 cm**; финального и начального покоя:
RMS **0,00275123 cm**. Дрейф translation/rotation/scale всех костей — 0.
Это численная проверка реакции и сходимости, не анатомическая валидация.

Команда:
`.venv/Scripts/python.exe scripts/unreal_session.py --script integrations/unreal/scripts/emil_tutorial_curve_cache.py --args-file .cache/unreal/finalize-curves-request.json --timeout 600`
прошла за **179,219 s**. В native USD **481** непрерывный sample с шагом
1/30 s, 25 919 частиц, 301 560 503 байт; SHA256
`9934f44a5037406e7a8f96a3031db891eaad9a3754b15487f40cf43b3f46cc29`.
Selector подтвердил 11 хронологических activation blocks, совпадение с
принятыми поверхностями <0,01 cm и три собственных стабильных native окна
<0,005 cm у каждого выбранного состояния. Это проверяет и непрерывность
записи после диагностической паузы редактора.

Производный training USD: 11 выбранных состояний и два точных terminal holds,
13 samples, 8 564 552 байт, SHA256
`1e7ccf2b483fd648f47a25ff21ea4b522418fc2ab94373c73ece69c7608710a9`.
Все выбранные массивы particles/activation/velocities/extent/transforms
побитово совпали с native source; исходные pose-cache/loop/Geometry Cache
fingerprints не изменились. Native Geometry Cache и ML с curve input
на этом этапе ещё не экспортированы/обучены.

## EmilTutorialRight: слои и нативный кеш — 2026-11-28

**ML по позе сохранён, GPU-деформация подтверждена отдельной проверкой.** Повтор20k завершился
с loss0,00666. Ограниченная передача float32 прошла без MemoryError, UE загрузил
официальный `.nmn` и построил109morph targets; затем guard остановил postprocess
при peakjob7,377GiB (резерв7,2GiB). Checkpoint уже был полностью сохранён.
Свежий изолированный сеанс `20261128T194426835812Z-editor` возобновил native export
за **6,938s без optimizer**: asset113343503B, IsTrained=True,18bones,
64550basevertices,109morphs. Все source/cache/config/map hashes совпали.
Bone masks инициализированы в editor state, но фактически выключены:
`bEnableBoneMasks=False` — штатный default установленного NeuralMorphModel.

Рендер-проверка `194617212941Z-editor/tutorial-skin-1795895236761803700`
завершилась ok=true по cache boundary/clock/pause и native setup:
compatible/post_initialized/registeredweights/networkinstance. На трёх позах
получены12nativePNG; Fat после исправления shader usage действительно жёлтый.
Однако on/offSkin различается лишь162–204pixels>8 поRGB: **это ещё не подтверждает
применение ML к вершинам**. Чтение actual native weights через публичный
FExternalMorphSetWeights показало109finite values, meanweight1, RMS0,7753,
max3,1446; inference на CPU работает. GT NumActiveMorphTargets=0 не является
ошибкой: движок пересчитывает счётчик на копии render data.
По checkpoint ожидаются заметные поправки (RMS3,166cm на2,9667s).
Отдельный plain actor с той же кожей и позой3s подтвердил CPU weights
RMS1,00745/max5,5532/mean1. При паузе игрового мира штатный
`UMLDeformerModelInstance::Tick(0,weight)` на этом отдельном actor и
`MarkRenderDynamicDataDirty` дали правильные веса1/0 и две различающиеся
поверхности:17389pixels>8, maxRGB227. Просмотрены
`shadow-generic-on-v2.png` / `shadow-generic-off-v2.png`; это реальная
поправка формы, не только цвет. Ранний первый shadow-снимок с перекрытым
переключением веса исключён из доказательства. Пиксельная разница не
называется ошибкой геометрии в cm или оценкой анатомической точности.

Во время проверки весь private game world был приостановлен: у recorder
`PrimaryActorTick.tick_even_when_paused=False`, FRAME114/SETTLE8 одинаковы
до/после паузы; затем запись продолжена. Настройка isolated editor CDO
`bThrottleCPUWhenNotForeground` переключена True→False native setter без
SaveConfig/OS focus. Штатный automation Epic использует такое же поведение.
Дополнительный generic graph нужен в текущем проверенном пути: вариант
без него в этой проверке не показал ML-поправку.

Отдельно обнаружено дублирование ML-вершин: Native FBX64550controlpoints
содержит ровно11141уникальную позицию. У дубликатов совпадают skin weights,
но предсказания расходятся до0,0457cm на2,9667s; проверяется связь с видимыми
тёмными точками. Подготовлен новый ASCII FBX export исходной кожи для
восстановления общих индексов при точном сохранении polygon-corner normals,
UV, цветов и87bone-cluster matrices. Импорт/обучение V2 ещё не проверены.

Раздел8 записывается отдельно в `Curves/L_RightCurveDatasetV1`, без замены
golden pose cache. Native подготовка importedSkin binding прошла за13,406s;
GS5×100 задан до PIE,87bone transforms неподвижны. Первые состояния0 и0,2
сошлись за4000/20000GS соответственно; для0,2 финальный drift0,003515cm
за1000GS, три стабильных окна. Весь11-state dataset пока не завершён.
Actual profiling: boundary conversion≈0,23s, полный native callback interval≈9s;
основную стоимость составляет работа движка, а не чтение поверхности.

Первый программный запуск ML без мыши выполнил **все20 000 итераций**, но **не создал
пригодную ML-модель**. Сессия `20261128T185108011700Z-editor`, Train19:06:19UTC;
18 входных костей из15 взвешенных костей кожи и предков, полный скелет87 сохранён.
Native sampler:18bones/0curves/64550vertices/90frames, Local6 morphs/bone,
CUDA RTX3060, финальный средний normalized training loss0,00666. Это train-loss,
не метрика на независимой проверке и не доказательство качества рендера.
После обучения штатный `mldeformer/morph_helpers.py:45` вызвал `numpy().tolist()`
для большой матрицы и получил **MemoryError**. Guard остановил процесс:
job_commit_reserve, peak8,076GiB; min available RAM14,18GiB, GPU<=63°C.
`.nmn` и завершённый native ML asset не сохранены. Единственный FMemory::Trim(true)
запрос остался в очереди: обучение не обслуживало Slate callback. Ограничения
ресурсов не ослаблялись; статус журнала `ml-training.json` исправлен на failed.
Перед повтором требуется ограниченная по памяти передача float32 и контрольная
копия до этапа экспорта. Обучение в20k само по себе не считается готовностью модели.

Исправленный повтор начат **19:30:04 UTC**, сессия
`20261128T192853859806Z-editor`, PID58112, фактический desktop снова
`CodexSandboxDesktop-9152c8c183952bf6d04d66572987ac32`. Прямая передача NumPy
оказалась несовместима с `numpy.float32` в UE; использован `memoryview(float32)`,
итератор которого выдаёт по одному обычному float без большого списка.
Маленькая фактическая проверка обоих native буферов:18floats, побитовое совпадение
и SHA256 `6b99bdaee5ddf5e61afb8cd2b05464d084b2b43f2aaaa3db4d7101298dd39845`.
Проверены scalar FString getter/free и настоящий stock UFUNCTION callback:
`/NeuralMorphModel/Python/init_unreal_PY.NeuralMorphPythonTrainingModel` входит
в исправленный export hook. Конкурирующий project UClass удалён; hook делегирует
загрузку установленным модулям Epic и переживает их reload. Файлы движка не менялись.
Сохранение state_dict, входов/нормализации/масок/достоверных deltas и официального
`.nmn` добавлено перед native export. До окончания прогона готовность asset
по-прежнему не заявляется. Job8GiB и остальные ограничения сохранены.

Изоляция окон по просьбе владельца: UE PID35076 / сессия
`20261128T185108011700Z-editor` запущен обычной инструментальной командой Codex,
без `require_escalated`. Проверка `GetThreadDesktop(GetCurrentThreadId())`
из game thread UE вернула `CodexSandboxDesktop-9152c8c183952bf6d04d66572987ac32`.
SwitchDesktop не вызывался. Нативный screenshot1280×720 успешно сохранён в
`.cache/unreal/isolated-source.png` (**153050B**) и просмотрен; foreground и мышь
пользователя не использовались. Лимиты ресурсов сохранены. Маркер редактора теперь
записывает desktop для последующих сессий.

Проверка curve-driven FEM `tutorial-curves-1795891250351621100` из сеанса
`20261128T182828091312Z-editor` **не завершена**: редактор штатно закрыт, reportcancelled=true.
Покой сошёлся за40 кадров, max drift10frames1,54e−5cm; при активации1,0 суставы
оставались неподвижными, остаточное движение убывало (0,196cm@60 →0,0439cm@170).
Сходимость напряжённого состояния и возврат после расслабления пока не доказаны.
Это остаточная нелинейная сходимость; по исходникам GS quasistatic общие множители
dt² elastic/spring residual/Hessian сокращаются, поэтому OverrideFPS30 не является
исправлением медленной сходимости. Его назначение — воспроизводимый clock.

После новых изменений повторный native cache test
`tutorial-skin-1795891187307019400`: **ok=true**, сравнение строго с кадром,
соответствующим времени скелета, без поиска подходящего соседнего кадра.
Ошибки совпадают с предыдущей проверкой (max1,55e−5cm, clock1,44e−6s, drift0).

Дополнение по ML: открытие ML-редактора на `SK_RightSkinV1` подтвердило native
`Ensure HasSourceGeometryParts()`. Сессия `20261128T180859733933Z-editor` остановлена
guard по `commit_reserve`; сохранённый Flesh/USD не пострадал. Штатный FBX roundtrip
создал **отдельный** `SK_RightSkinImportedV1`: 87 костей/иерархия сохранены,
max ошибка local reference matrix1,33e−6, координат/весов0, UV2,98e−8;
все22 108 треугольников и winding проверены. Исходные ассеты не переписаны.
Для нового порядка imported-вершин пересозданы только Skin bindings и Geometry Cache
из прежнего USD; повторного FEM-расчёта не было. `Flesh_CoupledImportedSkinMLV1`
не имеет orphan-вершин. Native Geometry Cache0…89 сохранён явно:
`BP_TutorialRightLayers_C_0_uasset.uasset`, **36 769 045 B**. Одна только native-команда
в unattended-сеансе оставляла cache в памяти; добавлен обязательный save_loaded_asset.

ML-редактор на импортированной коже открывается без ошибки SourceGeometryParts.
Для ML созданы отдельный материал с morph usage и штатный deformer graph,
training_device задан полным native именем **NVIDIA GeForce RTX 3060**.
На раннем этапе прямой Python-команды Train не нашли, а console SET оказался
запрещён в редакторе. Для штатной панели Bones подготовили Ctrl+V JSON
`DataId=InputBones` со списком87костей. Впоследствии этот путь заменили
версионным native bridge: обучение действительно запускалось без мыши,
как описано выше. Ожидание доступа к мыши больше не актуально; наличие
asset/пакетов/данных само по себе не считается обученной ML-моделью.

Раздел8: `emil_tutorial_curves.prepare()` выполнен нативно за1,625s.
Созданы `SK_RightCurveCarrierV1`, `A_RightCurveSamplingV1`, `Flesh_CoupledCurvesV1`.
Кривая `BicepsActivation` имеет ключи(0,0)/(5/30,1)/(10/30,0),30fps,10интервалов.
Все87 reference bone tracks проверены в трёх временах; исходные bones/skeleton/stock clip
сохранили SHA256. Native имя мышцы извлечено из коллекции:
MuscleActivation.GeometryGroupIndex24 → Geometry.TransformIndex111 →
`SK_RightMusclesClosed_SplitMesh25_Tet24`. Кривая сопоставлена этому имени,
`Flesh.skeletal_mesh=SK_RightBones` сохранён. Генератор не переписывает stock clip.
Подготовка ассетов **не подтверждает отклик решателя**. На этом этапе stage curves
ещё не запускали; результат последующей незавершённой проверки описан выше.

Правые Fat/Skin подготовлены из исходного Emil. Изменение геометрии — только
записанные три плечевых среза с закрытием границы. Fat render: 96 887 вершин,
193 774 треугольника; отдельный FatSim: 2 052/4 104, одна замкнутая компонента.
TetWild построил 7 213 узлов / 20 970 тетраэдров жирового слоя. Native coupling:
density100/stiffness10000, пружины10/radius0,5; skin/fat bindings только к fat GUID.
У кожи сохранены веса 10 597 исходных вершин и все 87 костей; проверены UV 64
внутренних треугольников. Непривязанных render-вершин нет. Подготовка заняла 125 s.

```powershell
.venv/Scripts/python.exe scripts/view_emil_tutorial.py --stage skin --record-cache
.venv/Scripts/python.exe scripts/view_emil_tutorial.py --stage skin --play-cache --test --test-captures
```

Сессия `20261128T180859733933Z-editor`, запись
`tutorial-skin-1795889638089833800`: конечные координаты **140 244** углов native-границы,
исходная анимация0–3 s, затем7 callback для завершения threaded advance.
Фактический USD содержит **97** состояний, raw time0,033333…3,233334 s, **62 100 031 B**.
Состояния после первых91 — удержание конечной позы. SHA256
`93e972624f398e23650bafce4289d800cba7af3b2421b50a914451789bfc0b9e`.
Предыдущая проба `tutorial-skin-1795889363937574000` с89 USD-состояниями отклонена:
ранний Stop не дожидался асинхронного писателя. Теперь launcher проверяет реальные
USD sample count и покрытие интервала, а не только число Python callback.

Проверка воспроизведения `tutorial-skin-1795889911247740500`: **ok=true**.
Три реальные cached-позы:1,0 /2,033333 /3,0 s. Максимальное отличие native-границы
от USD **0,00001550 cm**, максимальное рассогласование часов скелета и кеша
**0,00000144 s**, дрейф на паузе **0** во всех трёх позах. Скелет перед сравнением
не подгонялся к кешу. Во время playback constitutive constraints, активация,
кинематика и пружины выключены: остаётся native output/GPU upload1×1.
В движущихся частях измерено примерно26–29 FPS при cap30; общая пропускная способность
теста ниже из-за чтения USD и остановок для снимков. Некоторые снимки быстрых
переключений слоёв оказались устаревшими кадрами viewport; добавлено ожидание пяти
кадров и invalidate перед захватом, повторная визуальная проверка ещё требуется.

Отдельный USDLoop: первые91 записи плюс обратные89…0, **181** состояние,
**118 104 642 B**, исходный USD для ML не меняется. Геометрия обратного участка
копируется из реального расчёта; это воспроизведение по времени, не новая симуляция.
Шов и клавиши переключения слоёв ещё проверяются.

Native Geometry Cache успешно экспортирован командой UE5.8
`ChaosDeformable.CreateGeometryCache`: только Skin, кадры0…89, один track,
duration2,966667 s. Старое имя из комментария заголовка
`FChaosDeformableCommands.CreateGeometryCache` в этой сборке не зарегистрировано.
ML Deformer ещё не обучен. Зависимости: все21 native pin, pip check чисто,
UE verifier0pending;16 157 RECORD-хешей/4,88GB проверены, импорты Torch2.5.1+cu124,
NumPy1.26.4/SciPy1.11.4 прошли, CUDA доступна. Реальная MeshToImportVertexMap кожи:
64 550 render-вершин →11 141 исходная вершина. Проверка SourceGeometryParts и
обучения в ML Deformer Editor остаётся отдельным этапом.

## Правая рука по уроку Epic: новая сборка — 2026-11-28

По указанию владельца старый fixed bench заменён новой сборкой
[EmilTutorialRight](emil-tutorial-right.md): исходная анимация Emil,
общая тетрасборка мышц и связи по уроку, сразу только правая рука.

Команда завершённой проверки:

```powershell
.venv/Scripts/python.exe scripts/view_emil_tutorial.py --stage passive --test --test-captures
```

UE **5.8.4 CL58902052**, сессия `20261128T173737518294Z-editor`,
`tutorial-passive-1795887491685433200`: **ok=true**. Время оригинальной
анимации 0–3 s действительно менялось в экземпляре анимации; сохранены
положения hand_r и native-граница, просмотрены контрольные PNG.
В массиве границы **97 080** углов треугольников, координаты конечны.
RMS смещения между началом и конечной установившейся позой **21,98944 cm**;
это движение всей руки, не измерение активного сокращения бицепса.
Конечная поза сошлась после **90** дополнительных кадров:
max drift за 10 кадров **0,00003293 cm**, три последовательных проверки
ниже 0,005 cm. Примерная пропускная способность всей проверки, включая
снимки, **0,65 native-кадра/s**; это не производительность кеша или ML.

Native-аудит сохранённой коллекции штатными Dataflow-узлами:
**18 706** частиц, **53 899** тетраэдров, **30** геометрий,
**6 226** kinematic / **12 480** свободных частиц,
**11 889** position targets. Материал density1000/stiffness100000;
bone binding kinematic/radius0,8; межмышечные пружины stiffness10/radius1.
GS corotated **5×20**, quasistatic, gravity off, native переменный timestep
и threaded advance; floor включён, модель выше z100cm.
Протоколы: `data/epic/emil/tutorial-right/*-audit.json` (ignored).

Стадия fibers подготовлена: та же топология/связи и **одна** eligible muscle.
PaintWeightMap на исходной поверхности: 220 origin / 134 insertion вершин
бицепса. Порядок **17 885** native source-вершин проверен float-ID экспортом;
все **2 292** исходные вершины бицепса сопоставлены. Точки кистевых штампов
сохранены в коде, без skin-weight thresholds. Анатомическая точность разметки
не подтверждена. Активный граф использует native defaults ratio0,5/threshold0,75;
геометрический отклик проверен отдельным прогоном:

```powershell
.venv/Scripts/python.exe scripts/view_emil_tutorial.py --stage fibers --test --test-captures
```

Сессия `20261128T174344531092Z-editor`,
`tutorial-fibers-1795888151648784700`: **ok=true**, 0–3 s, конечная поза
сошлась за **60** дополнительных кадров, max drift **0,00006488 cm** за 10 кадров.
На одинаковых исходных позах различие active/passive растёт к сгибанию:
RMS на 2 s **0,11182 cm**, на 3 s **0,43470 cm**, max **2,79633 cm**.
При сравнении **обеих сошедшихся конечных поз** RMS **0,44814 cm**,
max **2,88507 cm**. Это различие всей native-границы, включая передачу через
пружины; оно не равно измерению длины/толщины одного бицепса. Контрольные PNG
просмотрены. Результат доказывает геометрический отклик на native length activation;
анатомическая точность требует отдельной оценки.

Отбракованные предварительные пробы:

- `tutorial-passive-1795886739916024600`: несовпадение API
  PlayerController.get_pawn; исправлено на get_controlled_pawn.
- `tutorial-passive-1795886753405615100`: время сохранялось в AnimationData,
  но текущий SingleNodeInstance оставался на0; проба отклонена.
  Перед override теперь вызывается set_position; добавлена проверка фактического времени.
- `tutorial-passive-1795886995611440200`: не был своевременно запущен внешний
  capture watcher, проба прекратилась по deadline; успех не заявляется.
- Первые 32 source components содержали90/91 по3вершины/1треугольнику:
  TetWild не мог создать для них объём. Они явно исключены, остались30закрытых
  поверхностей; остальные исходные координаты сохранены.
- Полная диагностическая выгрузка отдельных геометрий в сессии
  `20261128T170451296729Z-editor` остановлена guard с причиной `commit_reserve`.
  Исправлена избыточная цепочка копий: результаты собираются в одну строковую
  manifest-attribute. Компактный аудит двух коллекций занял **0,891 s**.

В проект добавлены обязательные для урока MLDeformerFramework/NeuralMorphModel.
Первый запуск `20261128T174344531092Z-editor` дошёл до установки PyTorch;
встроенная загрузка2,5GB оставалась0bytes, поэтому остановлен только
подтверждённый дочерний pip PID60056. UE продолжил запуск. Зависимости
подготавливаются отдельно с проверкой хешей из native merged_requirements;
пока это не подтверждение работоспособного обучения ML Deformer.

## Повторная проверка активации и аудит Flesh/Emil — 2026-11-28

Владелец освободил память; графические проверки возобновлены под прежним
монитором. Все пять объёмов подготовлены и подключены в UE 5.8.4.
Перечитаны первичные материалы Epic; отличия реализации от урока и порядок
дальнейшей проверки записаны в [emil-bench.md](emil-bench.md).

Сессия `20261128T165628739697Z-editor`,
`bench-activation-1795885087790749700`: конечная проба при 90° завершена,
**ok=false**. Native geometry RMS при активации: Biceps/Brachialis/
TricepsLateral/TricepsLong **0 cm**; TricepsMedial **0,128734 cm**, после
отпускания **0,0000464 cm**. Изометрический joint drift **0 cm**.
Curve carriers показывали 0,8502935 при команде 0,85.
Это подтверждает отдельный геометрический отклик medial, но не всей сборки.

Диагностическая изоляция удалением четырёх игровых Flesh-акторов дала
аварию UE `Array index out of bounds: 4174 into an array of size 3638`.
Ей предшествовала ошибка диагностического Python-кода по отсутствующему
`BrachialisCurveDriver`; общая проба не пройдена. Редактор перезапущен.
Сохранённая карта не была изменена этим удалением.

Сессия `20261128T170451296729Z-editor`: одиночный Biceps начат через изменение
состава редакторской сцены до PIE; остановлен до завершения, успех не заявляется.
Проба отдельных решателей `bench-activation-1795885765723742500` использовала
исходные **63,993862°**, хотя исторические имена файлов содержат `090`,
и 1×20 вместо 5×20. У первых четырёх мышц снова нулевой отклик;
проба остановлена, **исправлением не является**. Этот вариант не принят.

Штатными узлами Dataflow сохранены диагностические копии коллекций:
`GetCollectionAttributeDataTyped` → `GetArrayElement` → преобразование
значения в строку → `SetCollectionAttributeDataTyped` → `FleshAssetTerminal`.
Из сохранённых copies прочитаны только маркеры `BENCH_EXPORT_*`.
У всех пяти подтверждены собственные имена Bench<Role> и коэффициент
FiberLengthRatioAtMaxActivation **0,7**; первый FiberDirection ненулевой.
Это не проверка всего поля волокон, числа свободных частиц или механики.
Скрипт: `.cache/unreal/bench/export-native-diagnostics.py`, копии ignored.

Возврат PIE → editor проверен отдельно до carriers:
`.cache/unreal/bench/editor-lifecycle.json`, 12 компонентов, все 90°,
deformer=None. После добавления carriers повтор ещё требуется.
Живой MuJoCo → новый native-стенд и итоговое визуальное качество не проверены.

## Фиксированный стенд правой руки — 2026-11-28

Реализация/команды/ограничения: [emil-bench.md](emil-bench.md).
Созданы отдельная карта `/Game/Generated/EmilArmBench/L_ArmBench`, клип
`A_RightElbowAngles` и неизменённые отдельные поверхности правого бицепса,
brachialis, трёх головок трицепса и остальных мышц. Клиповое время 0,02 s/°
— параметр позы, не timestep MuJoCo.

Сессия `20261128T154859918179Z-editor`, UE 5.8.4 CL58902052:
`emil_bench_job.py`, setup — **2,797 s**. При 20/55/90/130° положение
clavicle_r/humerus_r/ulna_r менялось на **0 cm**; максимальная ошибка фактического
угла **0,007862°**. Сохранились 87 костей и исходные локальные масштабы;
единственный изменяемый локальный bone track — ulna_r.
Протокол `.cache/unreal/bench/rig-validation.json`; кадр `rig-090.png` просмотрен.

`prepare_flesh`, Biceps: **9,187 s**. Используется native TetWild, костная
привязка по ближайшей поверхности, native fiber field/active strain и собственная
surface binding. Один FleshActor и один подключённый body. Solver квазистатический
GS corotated, 5×20, SOR 1,6, step 1/30 s, gravity off. Подготовка и проверка
других четырёх native-мышц пока не выполнены.

Пассивный native-прогон `bench-passive-1795881247596050000`, REPORT ok=true:

| Угол | Кадров установления | Max сдвиг за 10 кадров, cm |
| --- | ---: | ---: |
| reference 63,993862° | 40 | 0,000003471 |
| 55° | 220 | 0,004551797 |
| 90° | 180 | 0 |
| 130° | 40 | 0 |

Условие стенда: три последовательных проверки max displacement <0,005 cm
за 10 кадров, максимум 300 кадров на позу. Это **другой критерий**, чем
исторический порог 0,001 cm в старом rebuild; их нельзя смешивать. Во всех
четырёх состояниях 9096 углов треугольников boundary, все координаты конечны;
максимальное отличие от reference составило 0,839 / 2,405 / 2,857 cm.
Получены native OptimusDeformerInstance и ненулевое изменение вычисленной
ткани; все активации в этом прогоне равны нулю. Итоговая средняя частота
около **6,06 FPS**. Это не подтверждение удобства realtime всех пяти мышц.

Ограничение визуального протокола: PrintWindow при перекрытии редактора
возвращал устаревший кадр; изображения passive-090/passive-130 получились
пустыми и не подтверждают качество деформации. После этого захват изменён:
собственное окно кратко выводится поверх других, снимаются реальные pixels,
z-order возвращается. Кадр такого захвата прочитан, но полный пассивный набор
пока не переснят. Скриншот владельца показал выступ под локтем в редакторе.

Проверена конкретная причина рассогласования preview: Bones и остальные
обычные компоненты имели angle parameter 90°, BicepsDriver/Biceps — 63,9939°.
После исправления все восемь компонентов имеют 90° и deformer None в editor
preview. Применение свойства mesh_deformer через set_editor_property сбрасывало
состояние Blueprint-компонентов; используется отражённый UFUNCTION через
`call_method("SetMeshDeformer", ...)`, поскольку Python-имя set_mesh_deformer
перекрыто bool-свойством. Автоматический возврат согласованного editor preview
после End Play написан, но повторный lifecycle-прогон ещё не выполнен.

Без UE выполнен настоящий stdio-прогон `LiveBridge` → `myo.emil_live`:
**284 пакета, 899 control steps, 6,782 s**, фазы isometric/curl,
углы **55,177197–131,942362°**, активация бицепса **~0–0,85**, child exit 0.
Протокол `.cache/unreal/bench/mujoco-stdio-smoke/report.json`.
Это проверка реального MuJoCo-процесса/транспорта и чистого адаптера;
полный MuJoCo → UE → Flesh этим не подтверждён.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_emil_bench_rig.py tests/test_emil_live.py tests/test_telemetry.py tests/test_muscle.py tests/test_env.py --basetemp .cache/pytest-emil-bench-final
```

**26 passed in 7,31 s**. Новые проверки защищают фиксированные суставы с
twist-потомком и передачу activation вместо excitation/delayed excitation/force.
Ранее тот же набор до второго нового теста: 25 passed in 13,63 s.
Физическая модель не менялась. Код новых bench-модулей компилируется Python;
это не замена исполнения методов UE.

Продолжение остановил ресурсный монитор: сессия завершена по **commit_reserve**
после 900,453 s, peak job commit 4,585 GiB, свободная RAM минимум 9,994 GiB,
fatal log lines нет. Повтор `20261128T160534366293Z-editor` отклонён preflight
ещё до запуска движка: commit headroom ~5,139 GiB при резерве 6 GiB.
NBA2K26 PID12512 занимала ~11,18 GiB private memory. Лимиты не снижались,
чужие процессы не завершались. Ожидают UE-проверки: восстановление editor после
Play, оставшиеся native-объёмы, изометрическая активация/отпускание и полный
live-мост с проверкой фактических curves/угла.

## Видимое окно и только правая рука Emil — 2026-11-28

Исправлена ошибка доступности окна: предыдущий редактор был создан на
`CodexSandboxDesktop-...`, поэтому файловые команды успешно меняли сцену,
но пользователь её не видел. Это ограничивает прежнее утверждение «редактор
оставлен открытым»: оно не подтверждало видимость на пользовательском desktop.
Скрытая сессия сохранена/закрыта; новый запуск проверен на desktop **Default**.

Добавлен `view-emil-source.cmd`. `review_emil_source.py` автоматически запускает
редактор через прежний монитор при отсутствии живой сессии, проверяет наличие
окна на текущем desktop, восстанавливает окно. Ошибки дочернего клиента больше
не скрываются. Проверка marker с PID=0 вернула exit 2 за <0,01 s вместо ожидания
60 s; клиент из sandbox при живом окне на Default сразу сообщает о другом desktop.
Холодный запуск и повторное использование окна проверены; модель просмотрена.

По следующему указанию владельца оставлена **правая** рука. Сессия
`20261128T152950708087Z-editor`, PID 21708, desktop Default; `FleshActor=0`,
`DeformableSolverActor=0`, mesh deformer `None`. Меш корпуса и левой руки
заменён целыми компонентами исходной правой руки, без плоских разрезов,
масштабирования/перестройки мышц. Сохранены лопатка/ключица, дельта, мышцы
плеча/предплечья и кости кисти. Веса соответствуют правым `*_r` костям;
полная иерархия из 87 костей нужна для исходной анимации.

Сохранённые assets прочитаны обратно и сравнены с выбранными исходными
компонентами (`emil_source_review.py`, action audit, kind bones/muscles/biceps):

| Поверхность | Вершины | Треугольники | Максимальная разность весов / UV / цветов |
| --- | ---: | ---: | --- |
| Кости правой руки | 11724 | 23348 | 0 / 0 / 0 |
| Мышцы правой руки | 17891 | 35652 | 0 / 0 / 0 |
| Правый бицепс | 2292 | 4580 | 0 / 0 / 0 |

Координаты совпали при точности ключей 1e-5 cm, треугольники совпали. Нормали
костей/сборки мышц совпали; у отдельного бицепса максимум 2,98e-8 по компоненте.
Шесть совпадающих позиций отдельных фрагментов не потеряны: для мышц сравнение
также проверило кратность вершин и списки весов при одной позиции.
У геометрии костей X от −57,18429 до −1,54525 cm, у мышц от −52,56660 до
−7,82853 cm: на противоположной стороне исходника геометрии нет.
Кости используют только clavicle_r/hand_r/humerus_r/ulna_r; мягкие ткани
сохраняют исходные небольшие влияния позвоночника/таза — эти веса не обнулялись.

Снимки неподвижных поз `lift` при 4 s и 2 s просмотрены:
`.cache/unreal/source-review/right-arm-static-04.png`, `right-arm-static-02.png`.
Плечо и кисть помещаются в кадр при разгибании и сгибании, корпус/вторая рука
отсутствуют. Начало source playback остаётся штатной анимацией, без MuJoCo/Flesh.
Измерение контактного кандидата левой руки **не** перенесено на правую.
Provenance/выбор компонент: `data/epic/emil/rebuild/source-right-arm.json`.

Убран вызов `EditorSetViewportRealtime(True)`, который в UE 5.8.4 удаляет
несуществующий realtime override и вызывает ensure. Обновление отображения
при проигрывании запрашивается через `editor_invalidate_viewports()`.
Таким образом, изменение поз компонентов сопровождается перерисовкой viewport.

## Исходный Emil без Flesh — 2026-11-28

По указанию владельца расчёты Flesh приостановлены. Подготовлена независимая
карта `/Game/Generated/EmilArm_v2/L_EmilSourceReview`: исходные
`SKM_skeleton_upper_body`, `SKM_Emil_upperBodyMuscles` и изолированная исходная
компонента бицепса 59. В проверенной сцене **0 FleshActor, 0 DeformableSolverActor**,
mesh deformer у всех трёх компонентов — `None`. MuJoCo и старый кеш не запускаются.

В уже открытом редакторе выполнены команды
`scripts/review_emil_source.py --clip reference/lift --time ... --azimuth ... --capture ...`
через `.venv/Scripts/python.exe`. Полный протокол и команды —
[emil-rebuild.md](emil-rebuild.md). Снимки/JSON локальны:
`.cache/unreal/source-review/`; успешная сессия редактора:
`20261128T151258638748Z-editor`, UE 5.8.4 CL58902052.

Дополнительный `emil_source_review.py`, REQUEST `{"action":"audit"}`, прочитал
**сохранённый** `SK_BicepsSource` обратно через Geometry Script и сравнил с
компонентой исходного меша. 2302/2302 вершины, 4600/4600 треугольников,
совпадают координаты с точностью 1e-5 cm и состав треугольников; максимальные
разности весов, UV, нормалей и vertex colors — **0**. Результат:
`data/epic/emil/rebuild/saved-source-audit.json`. Все 87 костей сохранены.

Просмотрены reference в четырёх ракурсах и `ANIM_Emil_liftWeights`:

| Время исходной анимации, s | Сгиб по осям плечо–локоть–кисть, ° | Зазор контрольного кандидата до того же треугольника кости, mm |
| --- | ---: | ---: |
| reference | 53,346 | 0,578 |
| 0 | 53,473 | 1,658 |
| 2 | 90,563 | 1,717 |
| 4 | 16,153 | 2,598 |
| 6 | 84,312 | 1,724 |
| 9 | 85,416 | 1,725 |
| 12 | 113,237 | 1,948 |

Это один геометрический кандидат контакта, **не размеченное анатомическое
прикрепление** и не расстояние всей поверхности до кости. Треугольник меша
кости имеет вес `ulna_l`; это имя rig, а не доказательство идентификации
лучевой/локтевой костной поверхности. Положение кандидата при skinning
изолированного и полного исходных мешей отличается менее чем на 4e-6 cm.
Материал исходной мышцы не содержит подключённого World Position Offset.

В исходной поверхности уже есть широкий дистальный лист, выступающий относительно
костей; при штатном skinning он складывается, видны пёстрые треугольники.
Таким образом, эти особенности воспроизводятся без Flesh и переноса MuJoCo.
Это не разрешение считать исходник анатомически правильным. Прежняя разметка
крепления по нижним 8% Z исключала найденный близкий к кости участок:
её нельзя автоматически переносить на новую сборку.

Исправлены две ошибки контрольного инструмента: повторный `OverrideAnimationData`
не менял существующий single-node instance, поэтому прежние первые пакетные
подписи поз были недостоверны; для статических проб теперь instance создаётся
заново. Пакет выше выполнен повторно, углы действительно различаются.
Для непрерывного просмотра Slate callback сэмплирует **исходную** анимацию и
обновляет обычный skinning: подтверждено изменение времени 2,25 → 8,677 s,
одинаковое время у костей и обеих мышечных моделей. Это не физическая симуляция.

Обычный захват окна оказался зависим от перекрывающих приложений. Теперь при
недоступном foreground используется PrintWindow; просмотрены реальные кадры UE.
Снимки прежнего native-probe, захватившие IDE, не являются проверкой геометрии.

Сессия `20261128T150032750718Z-editor` завершена **монитором**, причина
`job_commit_reserve`, peak job commit 5,514 GiB при лимите 6 GiB; это не crash
решателя и не успешная полная проверка. Сцена исходников перезапущена отдельно
под тем же монитором, с job 8 GiB и резервом RAM/commit 6 GiB. В измеренной
точке source-only job private bytes 3,37 GiB, GPU 28%, VRAM 2678 MiB, 50 °C;
редактор оставлен открытым. Нагрузку Flesh эти числа не характеризуют.

Проверка синтаксиса `ast.parse` — **9 файлов OK** (source review/playback,
editor session/job, клиент, захват окна и профайлер).
`.venv/Scripts/python.exe scripts/profile_unreal.py --stage selftest`:
**passed**, 0,328 s, `20261128T151823834277Z-selftest`; проверены ограничения
памяти, наследование affinity и завершение дочернего дерева при закрытии Job.
Новые тесты физики не запускались: её код в этом шаге не менялся.

## Emil: изоляция дистального участка бицепса — 2026-11-22

Повторные замечания владельца о манжете, смятии и дрожании остаются открытыми.
Прошедшие проверки сокращения FEM-брюшка, выбранных концевых креплений и
точности кеша не подтверждают анатомическую правильность всей поверхности.
Контекст для продолжения: [emil-handoff.md](emil-handoff.md).

`prepare-emil --emil-step review-cuff`, `20261122T170007940423Z-prepare-emil`:
exit 0, 26,016 s. Созданы отдельные диагностические mesh/Flesh/map без изменения
основных assets. Первая графическая проба при 10 FPS не завершила все состояния
за 90 s (`20261122T170300884175Z-render-emil`); это не успешная полная проверка.

Повтор `render-emil --emil-step review-cuff --cores all --normal-priority
--seconds 90 --fps 60 --width 1280 --height 720`,
`20261122T170454670306Z-render-emil`: **completed**, exit 0, 39,11 s,
10 сравнительных кадров Flesh Amount=1/0. При 55/90/132° и двух изометрических
состояниях изолирована исходная компонента 59. Широкий дистальный лист есть
в исходной поверхности, а Flesh дополнительно складывает его у локтя.
Контроль с выключенной деформацией не доказывает правильность исходных весов.

`prepare-emil --emil-step review-owned`, `20261122T170620809139Z-prepare-emil`:
exit 0, 18,00 s. В диагностическом графе привязка ограничена GUID объёмов
бицепса. **Последующий рендер не выполнен**, исправление этим не подтверждено.
Подозрение на привязку к чужим объёмам остаётся гипотезой.

Перед сохранением работы в Git повторно выполнено:

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_emil_live.py tests/test_unreal_live.py tests/test_native_flesh_input.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py tests/test_muscle.py tests/test_myoarm_geometry.py tests/test_telemetry.py tests/test_env.py --basetemp .cache/pytest-emil-handoff-20261122
```

**41 passed in 10,16 s**. Полный `.venv/Scripts/python.exe -m pytest -q
--basetemp .cache/pytest-emil-handoff-full-20261122` снова остановился при сборке:
**5 errors in 12,22 s**, отсутствует optional `stable_baselines3` в
`test_body_predictor`, `test_detached_vertical`, `test_pretrained_vertical`,
`test_shared_vertical`, `test_supervised_actuator`. Новые зависимости не
устанавливались. Разбор AST всех изменённых Python-файлов и `git diff --check`
прошли. Эти проверки не подтверждают устранение визуальных дефектов.

При публикации обнаружены новые коммиты `origin/main` до `f03f336`.
Они объединены с десктопным снимком `0808e10`; в конфликтах
`docs/validation.md` и `tests/README.md` сохранены обе группы добавленных
записей. После объединения тот же выбранный набор повторён с
`--basetemp .cache/pytest-emil-handoff-merged-20261122`: **41 passed in 9,00 s**.
Полный training-набор после объединения не запускался; описанные выше пять
ошибок сбора относятся к окружению и состоянию до объединения.

## Emil: таймаут первого состояния живого MuJoCo — 2026-11-22

Пользовательский запуск `20261122T162024532935Z-render-emil` имел
`emil_live=true`, `emil_step=tour`: это живой режим, а не `emil-cache`.
Он завершился ошибкой первого ответа через пять секунд. `live-mujoco.log`
пуст, `live-mujoco-state.jsonl` не создан: первый пакет ещё не был выдан.
Точная причина задержки инициализации этим логом не установлена.

Исправлено: первый ответ допускает 30 s, дальнейшие ответы на шаг — прежние
5 s. Flesh не запускает тяжёлый расчёт до получения первого физического
пакета. Во время ожидания HUD показывает запуск MuJoCo; сообщение ошибки
различает initialization/step response и содержит путь к журналу.
Внутренний `queue.Empty` больше не включается в traceback ожидающего канала.

Конкретная регрессия проверена в `test_emil_live.py`: ответ после 6 s
инициализации принимается, но зависание следующего шага всё ещё ограничено.
`pytest -q tests/test_emil_live.py --basetemp .cache/pytest-emil-startup-20261122`
— **3 passed in 6,01 s**. Настоящий guarded UE/MuJoCo smoke без графики:
`20261122T162533940743Z-simulate-emil`, `--emil-step bridge-smoke --emil-live`,
exit code 0, первый пакет получен. Это проверка старта канала, не повторная
проверка полного живого FEM-цикла. Для просмотра готовой записи остаётся
`.\view-arm.cmd -View emil-cache`, без дочернего процесса MuJoCo.

## Emil: сокращение бицепса и запись тканей — 2026-11-22

Повторное замечание владельца о растяжении в конце сгибания подтверждено
измерением фиксированных материальных полос нативной границы. В исходной
пробе `20261122T110155830439Z-render-emil` длина средней линии при 55 → 132°
менялась 21,170 → 21,342 cm; между 112 и 125° увеличивалась на 0,587 cm.
Проверки только сигнала активации и жёстких концевых креплений эту ошибку
не обнаруживали. Новая проверка: `scripts/audit_emil_belly.py <profile> --check`.
Она требует все шесть поз и проверяет сокращение минимум на 5% и отсутствие
позднего удлинения более 0,05 cm. Это геометрический индикатор демонстрации,
не измеренная анатомическая длина мышечного волокна.

Введён отдельный коэффициент предпочтительной деформации `FleshBicepsFiberDrive`,
вычисляемый из текущих series-elastic fiber lengths BIClong/BICshort относительно
расслабленной исходной позы Emil 53,346°. Исходные активации сохраняются отдельно;
этот коэффициент не называется физической активацией MuJoCo. Брюшко выделено
в активный FEM-объём, два концевых участка — пассивные. Разделение плоскостями
является упрощённым визуальным разбиением, не калиброванной моделью сухожилий.
Одних этих изменений оказалось недостаточно: промежуточные пробы всё ещё
показывали позднее удлинение. В первой подготовке составного объёма также
найден и исправлен ошибочный выбор пересекающихся origin/insertion.

Определяющее исправление — система координат. В исходниках установленного
UE 5.8.4 `InitializeSimulationBodies` преобразует частицы через
`GetInitialPointsTransform`, тогда как `InitializeMuscleActivation` передаёт
`FiberDirectionMatrix` из rest collection без соответствующего поворота.
Рука была повёрнута общим presentation transform. Теперь актор Flesh имеет
единичный transform, камера и свет используют обратное presentation-преобразование.
Это оставляет расчётные частицы и направления волокон в общей системе анатомии.
Также удалён обратный tick prerequisite дочерних skeletal components к Flesh,
который вместе с порядком pose → solver → Flesh создавал цикл обновления.

После исправления, графический прогон
`.cache/unreal/profiles/20261122T115200531522Z-render-emil`:

| Локоть | Средняя линия брюшка, cm | Максимальный RMS-радиус полос, cm |
| --- | ---: | ---: |
| 55,28° | 21,208 | 2,871 |
| 89,73° | 19,879 | 3,013 |
| 112,58° | 18,639 | 3,142 |
| 124,55° | 17,963 | 3,211 |
| 130,36° | 17,678 | 3,248 |
| 131,90° | 17,597 | 3,259 |

`audit_emil_belly.py ... --check` завершился успешно: **сокращение 17,03%**,
позднего удлинения нет. Объём 335,278 → 338,223 cm³ (+0,88%). Кадры 55/90/132°
просмотрены. Решатель этой пробы: quasistatic GS NeoHookean, 4×25, SOR 1,3.
MuJoCo и его временные шаги не менялись.

Проба `audit-stability`, `20261122T115352079040Z-render-emil`, измеряла остаточное
движение через четыре кадра после 60 кадров удержания. Максимумы: расслабление
0,0143 cm, изометрия 0,0151 cm, сильный сгиб 0,1006 cm (Fat). Она **не прошла**
строгую проверку 0,01 cm; полной сходимости живого решателя не заявляем.
Для просмотра проверяется отдельное воспроизведение записанных тканей без
повторного FEM-расчёта, включая паузу и промежуточные времена.

Нативная короткая запись/чтение Chaos Flesh USD проверена в разных процессах:
`20261122T113824580082Z-render-emil` и следующий `cache-probe-play`.
В двух сравнениях CPU-границы RMS и максимум ошибки **0 cm**. Это проверка
хранилища; сама по себе она не подтверждает обновление GPU-поверхностей.
Пользовательский проигрыватель использует нативный CacheMode.Play и обычный
Flesh output/GPU upload, с отключёнными FEM-ограничениями. Статический reader
нужен только для диагностики, поскольку SetRestState сам GPU-буферы не обновляет.

Таймер убран: `view-arm.cmd` по умолчанию передаёт `Seconds=0`. Проверка
`20261122T110446327431Z-render-emil`: окно работало **130,859 s**, выполнены
девять проверок управления, выход по Esc, exit code 0. Ограничение времени
для обычных фоновых нагрузочных проб остаётся 120 s.

Python: `pytest -q tests/test_emil_live.py tests/test_unreal_live.py
tests/test_native_flesh_input.py --basetemp .cache/pytest-emil-native-20261122` —
**7 passed in 6,86 s**. В существующий сценарий добавлена проверка: на позднем
подъёме активация может падать, а физическое волокно продолжает укорачиваться;
при одинаковой позе изометрия также меняет отдельный коэффициент деформации.
Полный `pytest -q --basetemp .cache/pytest-emil-final-20261122` остановился
при сборке пяти модулей из-за отсутствующего optional `stable_baselines3`.
Стек обучения не устанавливался.

### Полный кэш и пользовательский вьювер

Завершённый bake: `20261122T121451411205Z-render-emil`, exit code 0,
900 отсчётов × 20 ms = 18 s. Собственно запись/расчёт **337,313 s**,
полный процесс **369,625 s**. Native USD — **234 052 527 bytes**;
файл, эталонные позиции и манифест находятся в ignored данных.
Максимальный Job commit 2,775 GiB, минимум свободной RAM 14,735 GiB,
GPU максимум 52 °C. Использовался временный system/display execution request.
Предыдущая попытка `20261122T115902867163Z-render-emil` прервана монитором:
после длинной паузы системы вызов `nvidia-smi` завершился TimeoutExpired.
До паузы RAM > 15 GiB, GPU ≤ 52 °C; нехватка памяти/перегрев этим логом
не подтверждаются. Добавлены предотвращение автоматического сна на время
длинного видимого запуска и сохранение USD через каждые 100 отсчётов.

Полная проверка отдельного native CacheMode.Play/GPU-процесса:
`20261122T122113779775Z-render-emil`, **37,547 s**, exit code 0.
Проверены 61 362 граничные вершины и 19 кадров, три слоя, движение,
изометрия при тех же костях и пауза. Максимальная ошибка воспроизведения
относительно сохранённого FEM-расчёта **0,00001585 cm**; движение частиц
между сравнениями на паузе **0 cm**. На коже при изометрии изменились
2644 пикселя ROI с RGB-разницей > 6. PNG мышц/костей, подкожного слоя и кожи
при сильном сгибании просмотрены; срез плеча и отдельные пересечения слоёв
остаются демонстрационными.

```powershell
.\.venv\Scripts\python.exe scripts/validate_emil.py .cache/unreal/profiles/20261122T122113779775Z-render-emil
.\.venv\Scripts\python.exe scripts/audit_emil_attachments.py .cache/unreal/profiles/20261122T122113779775Z-render-emil --check
.\.venv\Scripts\python.exe scripts/audit_emil_belly.py .cache/unreal/profiles/20261122T122113779775Z-render-emil --check
```

Все три проверки успешны. В записанном движении брюшко укорачивается
21,076 → 17,595 cm (**16,52%**); позднего удлинения нет. Это запись
плавного движения, в отличие от отдельной пробы с удержанием каждой позы.
Все 42 области креплений непусты; максимальный RMS ошибки **0,001002 cm**,
максимум отдельного узла **0,001030 cm**. Бицепс отвечает на изометрию:
RMS его границы 0,294 cm при практически одинаковых костях.

`cache-interpolation`, `20261122T122239894651Z-simulate-emil`, проверил
настоящий USD reader в 10,000 / 10,020 / 10,010 s. Средняя позиция совпадает
с интерполяцией соседних отсчётов с RMS **0,00000413 cm**, максимум
**0,00001538 cm**. Следовательно, изображение между отсчётами 50 Hz
не ограничено ступенчатым обновлением 50 раз в секунду.

Два запуска реальной команды `.\view-arm.cmd -View emil-cache`:
`20261122T122401050976Z-render-emil` и `20261122T122848889944Z-render-emil`.
Оба завершились по Esc с exit code 0, без оставшихся процессов.
Второй работал **60,188 s**: проверены девять действий, два перезапуска цикла,
сохранность USD-файла при чтении и новый контроль его размера/mtime.
Стационарные 2-секундные окна дают примерно **200–212 FPS**, последний отчёт
**211,81 FPS / 4,72 ms** при 1280×720. CPU дерева UE около 34,4% от всей
машины, GPU платы около 38%, VRAM около 1160 MiB, GPU около 54 °C в последней
выборке. Это измеренный режим кэша, не производительность живого FEM.
Первичная загрузка native cache manager заняла 10,24 ms; повторные старты
циклов — 36,76 / 32,24 ms. Мгновенной загрузки и отсутствия любых кадровых
задержек при первом переключении материалов не заявляем.

Рекомендуемая команда просмотра — `-View emil-cache`. Старый `-View emil`
сохраняет живую физику/FEM; новая пауза останавливает также его решатель.
Кэшированный просмотр устраняет повторную численную релаксацию тканей;
он не объявляется исправлением сходимости живого решателя во всех позах.
Финальная расширенная компактная Python-проверка:
`pytest -q tests/test_emil_live.py tests/test_unreal_live.py
tests/test_native_flesh_input.py tests/test_dynamics_timestep.py
tests/test_muscle.py tests/test_telemetry.py
--basetemp .cache/pytest-emil-physics-20261122` — **25 passed in 10,69 s**.

### Уточнение временного шага Flesh — 2026-11-22

По вопросу владельца проверены исходники установленной UE 5.8.4:
`FDeformableSolver::AdvanceDt` делит входной `DeltaTime` на подшаги,
но вызываемый `Update` при `FixTimeStep=True` передаёт в
`Evolution->AdvanceOneTimeStep` именно `Property.TimeStepSize` без деления.
Параметр напрямую приходит из `SolverTiming.TimeStepSize`.
Следовательно, в текущей сцене 2×15 с `TimeStepSize=1/30` каждый подшаг
получает **33,33 ms**, а не 16,67 ms; два вызова дают 66,67 ms номинального
времени Evolution на обновление. Прежнее описание «фиксированный шаг 1/30 s»
следует понимать как значение этого параметра, не интервал всего обновления.
Включён `DoQuasistatics`: это не динамическая модель инерции тканей.
Недостаточная сходимость при изменении позы даёт численное отставание;
изменение только `TimeStepSize` не создаёт дополнительных промежуточных поз.
MuJoCo отдельно использует `physics_dt=0.001`, `frame_skip=20`.
Проверка read-only; настройки сцены и движок в этот раз не изменялись.

## Emil: крепления, активация и производительность — 2026-11-22

Проверены замечания владельца о слабом сокращении и отставании сухожилий.
В исходной схеме концы мышц предплечья не имели явных концевых привязок,
а поиск костной поверхности использовал меш со скрытой кистью. Кроме того,
костная привязка могла менять веса уже выбранных концов активных мышц.
При проверке четырёх объёмов до исправления максимальный RMS расхождения
концевой области с движением скелета составил **1,021 cm**, максимум — **2,080 cm**.

Исправлено: явные концы для 16 объёмов предплечья и пяти активных мышц,
одна кость-владелец на вершину источника весов, исключение концевых областей
из последующей костной привязки, полный костный источник с кистью и пальцами.
Для брюшка активных мышц радиус жёсткой привязки уменьшен 0,8 → 0,25 cm.
У `Forearm_44` TetWild удалял тонкий дистальный участок, оставляя пустую
концевую выборку: для этого объёма уменьшены edge length/envelope и отключено
coarsening. Добавлен порядок обновления skeletal components → solver → Flesh.
GS NeoHookean повышен с **1×10** до **2 substeps × 15 iterations** после
обнаруженного смятия предплечья в промежуточном графическом кадре.

Итоговый графический прогон:
`.cache/unreal/profiles/20261122T093612562254Z-render-emil`.
Все **42 концевые области 21 мышцы** непусты; максимальный RMS ошибки
**0,00000905 cm**, максимум отдельного узла **0,00001070 cm** на проверенных
кадрах, включая движение. Это численная проверка жёстких привязок,
не оценка анатомической точности. Проверены 11 кадров с тремя слоями.
При 55 → 132° расстояние между центрами концевых областей бицепса
меняется **34,80 → 31,10 cm**. Это хорда между креплениями, не длина волокна MuJoCo.
RMS изменения нативной поверхности бицепса при неподвижных костях — **0,660 cm**;
на коже изменились **11 729** пикселей ROI с разницей RGB > 6.

Отдельный реальный MuJoCo-опыт `--emil-step audit-biceps --emil-live`
в `.cache/unreal/profiles/20261122T093416804200Z-simulate-emil` возбуждал только
`BIClong/BICshort`: activation 0,85, BRA и трицепсы < 1e-30.
При тех же костях RMS ответа нативного объёма бицепса **0,636 cm**.
Следовательно, ответ не сводится к пассивному давлению активной BRA.
Проверены сохранённые физические пакеты и AnimCurve. Прямой численный readback
внутреннего массива activation решателя этим скриптом не выполняется.
В обычном подъёме эвристика действительно даёт только примерно 0,12–0,15,
при удержании 132° — 0,075; эти числа для картинки не усиливаются.

Проверки нативной границы:

```powershell
.\.venv\Scripts\python.exe scripts/audit_emil_attachments.py .cache/unreal/profiles/20261122T093612562254Z-render-emil --check
.\.venv\Scripts\python.exe scripts/validate_emil.py .cache/unreal/profiles/20261122T093612562254Z-render-emil
```

Оба скрипта завершились успешно. Прежний прогон `20261122T091456223427Z-simulate-emil`
не проходит новый `--check`; промежуточная версия выявила пустой конец
`Forearm_44`, поэтому совпадением только имеющихся концов результат не подменяется.
Полный графический прогон 2×15: **99,203 s**, peak Job commit **2,948 GiB**,
свободно RAM не меньше **17,366 GiB**, VRAM максимум **1297 MiB**, GPU **51 °C**,
ошибок движка и оставшихся процессов нет. Смятие на подъёме уменьшилось,
но отдельные складки/пересечения остаются. Форма брюшка и видимых сухожильных
участков требует калибровки; тест концов не доказывает качество всего объёма.

### FPS и доступные ресурсы

По следующему прямому указанию владельца пользовательский `view-arm.cmd -View emil`
получил **все 12 логических CPU, Normal priority, `t.MaxFPS=0`, VSync off**.
Ограниченные профили остаются явными параметрами `profile_unreal.py`; защита
памяти, температуры, времени и остановка своего дерева процессов сохранены.
В HUD добавлены FPS, среднее время кадра за две секунды, загрузка дерева UE,
общая загрузка GPU и занятая VRAM; `F4` переключает штатный `stat unit`.
FPS проверен по фактическому wall clock и отдельно через UE HealthSnapshot.

У пользовательского вьювера отключены построение скрытой отладочной
ProceduralMesh-границы и экспорт её десятков тысяч вершин. Нативная симуляция
и GPU `DG_FleshDeformer` работают дальше. В `audit` CPU-граница сохраняется.
Частота MuJoCo-запросов в окне ограничена реальным временем: физический шаг
остаётся 20 ms, не больше трёх шагов за отображаемый кадр; при слишком медленном
Flesh воспроизведение замедляется, а при высоком FPS не ускоряется бесконтрольно.

Измерены одинаковые стенды при 90°, activation сгибателей 0,85, 1280×720,
без FPS cap, по 12 секунд после прогрева. Сводка получена
`scripts/summarize_emil_performance.py`; соответствующие `performance-validation.json`
лежат в папках запусков.

| Режим | FPS UE | Game thread | Render thread | CPU дерева UE, весь CPU | GPU платы |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flesh 2×15, 3 потока | 5,13 | 190,71 ms | 6,32 ms | 21,5% | 16,5% |
| Flesh 2×15, все 12 | 11,31 | 83,20 ms | 4,05 ms | 68,0% | 20,3% |
| Диагностика без решателя Flesh, все 12 | 276,09 | 1,77 ms | 3,58 ms | 24,9% | 54,7% |

Папки соответственно: `20261122T094619676226Z-render-emil`,
`20261122T094719936307Z-render-emil`, `20261122T094830490805Z-render-emil`.
Все завершены штатно с нулём оставшихся процессов; Normal priority (32) и
affinity проверены у UE и дочернего MuJoCo. В полной симуляции на всех CPU:
peak Job commit **3,009 GiB**, VRAM в измерительном окне ≤ **1498 MiB**, GPU ≤ **50 °C**.
Строка без Flesh — диагностическое сравнение, не режим пользовательского демо.

В данном пути нативный GS NeoHookean считает на CPU, `DG_FleshDeformer` переносит
результаты на поверхности на GPU. Результат сравнения указывает на CPU-решатель
как основное ограничение. UE HealthSnapshot также сообщает GPU elapsed time,
но этот интервал может включать простой GPU при ожидании CPU; его нельзя считать
временем активной работы GPU или складывать с CPU time. Поэтому он проверен
отдельно по загрузке платы и опыту без решателя. Описание разделения расчётных
тетраэдров и видимой поверхности: [Epic Quickstart](https://dev.epicgames.com/documentation/unreal-engine/chaos-flesh-quickstart).

Реальная команда `.\view-arm.cmd -View emil -Seconds 90` проверена после изменений:
`20261122T094942211268Z-render-emil`, штатное закрытие через своё окно за
**71,672 s**, оставшихся процессов **0**. UE и дочерний Python имели Normal
priority **32** и affinity **4095** (все 12 потоков). Успешны девять действий
`scripts/check_emil_controls_win32.py`, включая `F4`, паузу/продолжение, все
слои и камеру; ненулевой FPS опубликован в JSON и визуально проверен в PNG.
В конце измерительного окна — **10,4 FPS**. Peak Job commit **2,983 GiB**,
свободно RAM ≥ **17,180 GiB**, VRAM ≤ **1383 MiB**, GPU ≤ **47 °C**.
За 52,01 s записанного wall clock физические часы прошли 30,18 s с учётом паузы;
вьювер перешёл во второй цикл (1559 control steps), не застыл после первого.
Это ещё не воспроизведение в реальном времени при текущей стоимости Flesh.

Повторный selftest монитора `20261122T095210275595Z-selftest` — **passed**:
affinity/priority наследуются, выделение сверх Job limit отвергается,
закрытие Job handle завершает своё дерево. После изменений производительности
выбранный Python-набор повторён: **10 passed in 8,66 s**
(`--basetemp=.cache/pytest-emil-performance-final`). `compileall` изменённых
модулей и PowerShell parser для `scripts/viewer.ps1` завершились успешно.

Изменения Python проверены выбранным набором: **10 passed in 8,25 s**:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_emil_live.py tests/test_native_flesh_input.py tests/test_unreal_live.py tests/test_render_normals.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-emil-attachments-final
```

## Emil: живой MuJoCo и три слоя Chaos Flesh — 2026-11-22

По прямому выбору владельца подготовлено [демо Emil](emil-arm-demo.md).
Источник — публичный архив официального урока Epic, SHA-256
`bb812c477773ff438c0f33ca3c1974036b1347c2dc18c73102f05cf937dd7d91`,
127 454 664 байта. `scripts/prepare_emil_source.py` проверил архив и записал
происхождение/SHA-256 15 ресурсов в ignored `data/epic/emil/provenance.json`.
Сторонние и производные анатомические assets в Git не добавлены.

Собраны 25 мышечных объёмов: три части дельты, бицепс, BRA, coracobrachialis,
три части трицепса и 16 компонент предплечья. Вместе с подкожным слоем —
8 511 узлов / 20 288 тетраэдров по журналам TetWild. Пять мышечных объёмов
активны; две физические головки бицепса передаются в один связный объём Emil.
Дельты, coracobrachialis и предплечье пассивны. Видимые мышцы, жир и кожа
имеют 18 767 / 1 938 / 9 646 render vertices в окончательных привязках;
`Vertices orphaned: 0` для всех трёх мешей.

Native GS NeoHookean, quasistatics, 1 substep × 10 iterations, фиксированный
шаг Flesh 1/30 s, без gravity/floor. Кости движутся по углу MuJoCo, независимо
поступают пять activation curves. У MuJoCo сохранены исходные SI-единицы,
моторные задержки, динамика активации и независимые упругие сухожилия;
пакеты — `myo.character_state.v2`. В обратную сторону передаются только запросы
следующих трёх управляющих шагов по 20 ms; силы тканей в физику не возвращаются.

Выполнены подготовка `geometry`, `surfaces`, `volumes`, `polish`, `assemble`,
`scene` через `scripts/profile_unreal.py` и экспорт
`scripts/export_emil_motion.py`. Сначала проверен записанный эталонный цикл,
затем подключён настоящий дочерний MuJoCo-процесс. Основные итоговые команды:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_emil_source.py
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage simulate-emil --emil-live --emil-step tour --seconds 120 --fps 20
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-emil --emil-live --emil-step tour --cores 3 --seconds 120 --fps 20 --width 1280 --height 720
.\.venv\Scripts\python.exe scripts/validate_emil.py .cache/unreal/profiles/20261122T080436558141Z-simulate-emil
.\.venv\Scripts\python.exe scripts/validate_emil.py .cache/unreal/profiles/20261122T080640342082Z-render-emil
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-emil --emil-live --emil-step tour --cores 3 --visible --seconds 90 --fps 20 --width 1280 --height 720
.\.venv\Scripts\python.exe scripts/check_emil_controls_win32.py .cache/unreal/profiles/20261122T081112690740Z-render-emil
```

Версии: UE 5.8.4 CL58902052, Python 3.12.13, MuJoCo 3.17.0, NumPy 2.5.4.
Для независимого сравнения PNG установлен Pillow 13.0.0; дополнительная
зависимость закреплена в `requirements-unreal-tools.txt` и не нужна вьюверу.

| Итоговый прогон | Время | Пик Job commit | Минимум свободной RAM | VRAM всей системы | GPU temp |
| --- | ---: | ---: | ---: | ---: | ---: |
| `080436558141Z`, live NullRHI, 2 логических CPU | 68,187 s | 1,834 GiB | 17,590 GiB | 1906 MiB | 52 °C |
| `080640342082Z`, live DX11, 3 CPU, 1280×720 | 51,204 s | 2,879 GiB | 17,394 GiB | 2580 MiB | 52 °C |
| `081112690740Z`, видимое окно и ввод, 3 CPU | 26,860 s | 2,768 GiB | 17,285 GiB | 2554 MiB | 51 °C |

Все три завершены с exit 0, без fatal/ensure, после остановки активных процессов
в Job — 0. Переход 2 → 3 CPU выполнен после измерения первого уровня.
Остальные пороги сохранены: Job 6 GiB, Below Normal, резерв RAM/commit 6 GiB,
VRAM ≤8192 MiB, GPU <75 °C, пауза монитора ≤5 s. Максимальный интервал итоговых
измерений <0,83 s. Дочерний MuJoCo виден в тех же samples с affinity 3/7.
Значения GPU относятся ко всей системе. Один ранний подготовительный запуск
был остановлен при длительной паузе монитора; повторная подготовка завершилась.

Независимая проверка живого графического прогона:

- 282 состояния из отдельного MuJoCo-процесса; каждый сохранённый source packet
  совпал с его журналом. Данные не читаются из записанного эпизода.
- Девять PNG: расслабление и напряжение в трёх слоях, отпускание, большой сгиб
  и возврат. Перед сменой слоя/позы в пробе ожидается фактическое сохранение PNG:
  один `HighResShot` выполняется позже вызова команды.
- Угол при статической пробе 90°; размах измеренного угла между её состояниями
  0°. Бицепс 0 → 0,85 → 0. Реальное свободное движение примерно 55–132°.
- По 50 118 фактическим граничным вершинам Flesh: RMS активного отклика
  0,2380 cm, максимум 1,6743 cm. После отпускания RMS остатка 0,0672 cm;
  после возврата из сгиба — 0,1840 cm, максимум 2,6050 cm. Это измерения всей
  границы тканей, включая невидимый запас объёма у среза, не радиус бицепса.
  Полное восстановление исходной формы к концу короткой пробы не заявляется.
- На коже при том же угле изменились 12 699 пикселей выше порога 6 RGB units
  в области руки без HUD; mean absolute RGB difference 0,7421. Сопоставлялись
  реальные UE PNG, изображения не редактировались.
- В настоящем окне отправлены клавиши только в HWND процесса, принадлежащего
  ограниченному Job: `2`, `3`, `1`, `Space` дважды, `A`, `W`, `R`.
  Подтверждены видимость слоёв, остановка времени на паузе, продолжение,
  вращение, приближение и сброс камеры. Затем окно штатно закрыто.
  Правая кнопка/колесо не автоматизировались.

Финально выполнена сама пользовательская команда
`.\view-arm.cmd -View emil -Seconds 60`. Повторная проверка клавиш в окне
`20261122T082131461033Z-render-emil` завершила вьювер штатно за 29,328 s:
exit 0, fatal/ensure нет, процессов после остановки 0. По умолчанию команда
использует живой MuJoCo и проверенный лимит 3 CPU.

При подготовке исправлены: отсутствие подходящего материала для skeletal mesh
и MeshDeformer; отложенная компиляция ComputeGraph в `-game`; смена сохранённого
AnimationData без смены активного single-node asset; несовместимая длительность
с сетками 50/30 Hz; срез торса, нормали, лишняя геометрия кисти и расположение
камеры. Текущая параметризация `A_ElbowAngles` содержит только жёсткие позы
костей, а ткань рассчитывается живым Flesh. Упакованного `.exe`, живых мышечных
приводов дельт/предплечья, анатомической точности и завершённого D1 здесь нет.

Проверки Python и скриптов:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q tests/test_emil_live.py tests/test_delay.py tests/test_muscle.py tests/test_fatigue.py tests/test_env.py tests/test_dynamics_timestep.py tests/test_native_flesh_input.py tests/test_unreal_live.py tests/test_telemetry.py tests/test_render_normals.py tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-emil-final
```

Полный запуск остановился при collection: 5 ошибок импорта optional
`stable_baselines3` в обучающих тестах. Стек обучения для визуального демо
не устанавливался. Выбранные проверки: **49 passed in 20,80 s**.
Новый компактный сценарий проверяет запаздывание команды в статическом стенде,
активацию/расслабление, явный переход к новому свободному эпизоду и настоящий
эвристический подъём. `compileall`, разбор PowerShell-вьювера и `git diff --check`
пройдены; анатомическая точность этим не подтверждается.

## Настоящий анатомический Chaos Flesh — 2026-11-21

Продолжение согласованного [нативного пути](native-flesh-arm.md). Владелец
разрешил сначала UE без графики, затем21 ноября — UE с графикой. Все процессы
UE запущены через `scripts/profile_unreal.py`: два логических CPU, Below Normal,
Job Object6 GiB, резерв RAM/commit6 GiB, VRAM≤8192 MiB, GPU<75 °C,
остановка при паузе монитора>5 s. Пороги не ослаблялись. Использованы UE5.8.4
CL58902052, Python3.12 проекта и встроенный Python3.11.8 UE. Обучение не запускалось.

Создан **нативный анатомический объём короткой головки бицепса**, а не таблица
откликов и не ручная формула формы. Исходник BodyParts3D `FJ1512.obj`, SHA-256
`2173b7cce29f11036907b80e068e9bd6c16f22359d6e7994af9684454b99b4d5`;
атрибуция и условия сохранены во входе. Из зарегистрированной поверхности
оставлена наибольшая связная компонента:911 вершин/1842 грани, отброшены21/22.
PCA-преобразование жёсткое, с сохранением масштаба и обратными индексами.
Исходные анатомические файлы не менялись; все производные assets остаются ignored.

Выполнены команды:

```powershell
.\.venv\Scripts\python.exe scripts/export_native_biceps.py
.\.venv\Scripts\python.exe scripts/export_native_motion.py
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-native-muscle --native-rig --seconds 90 --fps 30
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage simulate-native-muscle --native-rig --seconds 110
.\view-arm.cmd -View native
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-native-muscle --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-native-muscle --seconds 90 --fps 30
.\.venv\Scripts\python.exe scripts/validate_native_flesh.py .cache/unreal/profiles/20261121T132317938369Z-simulate-native-muscle
.\.venv\Scripts\python.exe scripts/validate_native_flesh.py .cache/unreal/profiles/20261121T132729606058Z-render-native-muscle
.\.venv\Scripts\python.exe scripts/validate_native_flesh.py .cache/unreal/profiles/20261121T133053560063Z-render-native-muscle
.\.venv\Scripts\python.exe scripts/validate_native_flesh.py .cache/unreal/profiles/20261121T133408081726Z-render-native-muscle
.\.venv\Scripts\python.exe -m pytest -q tests/test_native_flesh_input.py tests/test_unreal_live.py tests/test_telemetry.py tests/test_render_normals.py tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-native-flesh-final
```

**22 passed in4.67 s**; до дополнения проверки поз костей —22 passed in5.55 s.
`compileall` новых native-скриптов, profiler, общих UE helpers и PowerShell-parser
для `viewer.ps1` прошли; `git diff --check` без ошибок whitespace. Полный pytest
не повторялся: известная ошибка collection из-за отсутствующего optional
stable-baselines3 описана в предыдущем отчёте. Моки Flesh не использовались.

Запись `motion.json` содержит801 снимок V2 за16 s **свободной** MuJoCo с обычным
`env.step`, эвристикой и совместным напряжением. Угол83.452…131.331°,
последний90.194°. Крепление и активация воспроизводятся по этой записи;
геометрия ткани заново вычисляется Flesh. Это не live-получатель управления
суставом из UE. Временной шаг native-решателя1/60 s,2 substeps,15 iterations,
GS Neo-Hookean, без gravity/floor и без обратных сил в MuJoCo.

Успешные контрольные прогоны в `.cache/unreal/profiles/`:

| Каталог | Результат | Время всего | Peak job commit | Min free RAM | Max VRAM / GPU °C |
| --- | --- | ---: | ---: | ---: | ---: |
| `20261121T132253967081Z-prepare-native-muscle` | Native rig,225 узлов/564 тетраэдра |19.609 s|1.591 GiB|16.667 GiB|1189 MiB /50|
| `20261121T132317938369Z-simulate-native-muscle` | NullRHI, полный цикл креплений |71.406 s|1.507 GiB|16.528 GiB|1189 MiB /50|
| `20261121T132526174081Z-render-native-muscle` | DX11, отдельное окно960×540,5 кадров |72.828 s|2.204 GiB|16.399 GiB|1592 MiB /52|
| `20261121T132647586142Z-prepare-native-muscle` | Уплотнение до719 узлов/2557 тетраэдров |22.063 s|1.598 GiB|16.655 GiB|1191 MiB /50|
| `20261121T132729606058Z-render-native-muscle` | Уплотнённый native-объём, полный цикл/5 кадров |111.125 s|2.218 GiB|16.348 GiB|1601 MiB /52|
| `20261121T133408081726Z-render-native-muscle` | Фиксированные концы,0/0.8/0,4 кадра DX11 offscreen |56.688 s|2.152 GiB|16.513 GiB|1530 MiB /52|

У этих прогонов exit0, `completed`, после остановки0 процессов, нет fatal/ensure.
На уплотнённом прогоне реальных shader workers0; средняя общая загрузка GPU10.28%,
максимум33%, температура≤52 °C. Время цикла выросло при увеличении числа
тетраэдров; высокий FPS и работа всей руки при этом бюджете CPU не доказаны.
Запас GPU сам по себе не ускоряет CPU-решатель Flesh.

На уплотнённой сетке нативная видимая граница содержит2928 углов/976 треугольников.
205 углов проксимального и170 дистального крепления распознаны по сохранённой
геометрии. Верхнее крепление неподвижно. Независимая проверка сопоставила
дистальные вершины с жёсткими позами radius из MuJoCo: max error0.01516 cm
(0.152 mm), включая compressed bone animation. При сгибе129.969° RMS смещения
границы3.3500 cm; при coactivation131.331° —3.4007 cm. Это смещение включает
движение крепления, поэтому не является амплитудой активного сокращения.

Объём по ориентированной нативной границе:76.39166 cm³ в начале,
76.42488 cm³ при сгибе,76.43661 cm³ при coactivation,76.40990 cm³ после возврата.
Размах около0.059% вместо ранее найденных≈19% у ручного surface proxy. Проверка
не доказывает отсутствия самопересечений или инверсий внутренних тетраэдров.
Curve совпадает с исходной активацией с допуском0.002, а исходные excitation,
delayed excitation, activation, tendon force/strain/length, Lf и capacity
не смешиваются и сохраняются в полном `native.json`. В этом свободном эпизоде
активация короткой головки около0.0775 при сгибе и0.1146 при coactivation:
это не демонстрация максимального напряжения при130°.

Неудачные подготовительные пробы сохранены и не выданы за успех:
IsoStuffing дал0 тетраэдров; чтение procedural mesh до первого tick дало пустую
секцию; анонимное имя muscle не совпало с именем анатомической geometry;
в ранней пробе15 iterations возврат0.1953 cm не уложился в10% от активного
RMS1.6224 cm. У движущегося рига найдены несовместимые reference poses служебного
скелета/меша и поворот объёма на90°. Исправлены reference pose и явные bone tracks;
ошибка50 Hz/30 Hz при создании animation устранена общей частотой150 Hz и bracket.
Один прогон с ensure при resampling отклонён, несмотря на сохранённые assets.

Изображение пока показывает одну головку бицепса и пять костей. Кадрирование
сначала включало неинициализированные procedural bounds и делало руку слишком
маленькой; оно заменено границами костей. Ракурс дополнительно повёрнут со стороны
мышцы. Показывается граница тетраэдрального объёма; подробный surface deformer,
остальные мышцы, уточнённые прикрепления, контакты тканей, подкожный слой и кожа
не завершены. Следующая сборка нескольких мышц должна отдельно подтвердить
независимость каналов; успешная проверка одного объёма этого не устанавливает.

После смены ракурса просмотрены initial/131° coactivation кадры из
`20261121T133053560063Z-render-native-muscle`; весь цикл и независимая сверка
прошли. Peak job2.221 GiB, min free RAM16.262 GiB, VRAM1612 MiB, GPU≤52 °C,
после остановки0 процессов. При большом сгибе видна проблема схемы крепления:
выбранные средние вершины брюшка поперечно смещаются в canonical XY примерно
с(-0.22,-0.03) до(1.69,2.84) cm. Привязка конца к кости численно верна,
но крупный rigid cap и отсутствие контакта с humerus не обеспечивают нужную
анатомическую траекторию брюшка. Это ограничение стенда, не подтверждённый
характерный вид напряжённого бицепса. Уточнение концевых областей/сухожильного
пути и контакта с костями требуется до приёмки всей руки.

Повторная изометрическая проба после отключения стартового autoplay и добавления
4 s на установление нулевого входа прошла независимо от движущегося рига:
`20261121T133408081726Z-render-native-muscle`, NativeBiceps_v1,225/564 узлов/тетраэдров.
При источнике a=0.8 фактическая curve0.8003914, RMS отклика1.49926 cm,
max2.80965 cm, дрейф230 закреплённых углов0. После снятия активации RMS0.010340 cm
(0.1034 mm), max0.019532 cm, то есть0.69% от активного RMS. Объём76.41884→76.68195→
76.41849 cm³. Сохранены и просмотрены relaxed/active/released кадры; независимый
validator прошёл. Это отвечает на проверку разных активаций при одной позе90°;
сочетание130° с максимальной активацией ещё не принято. В раннем сравнении
нулевую форму замеряли после уже начавшегося autoplay; такой baseline был неверен.

## Большой сгиб: продолжение без UE — 2026-11-15

Пользователь выбрал **«Пока проверяй без UE»**. В этом продолжении UE, OpenGL,
фоновая компиляция шейдеров и отдельное игровое окно не запускались.
Подготовлены CPU-проекции реальных мешей и более плотная проверка геометрии.

Выполнено:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_unreal_flexion.py
.\.venv\Scripts\python.exe scripts/audit_flexion_geometry.py
.\.venv\Scripts\python.exe scripts/preview_flexion_cpu.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_unreal_live.py tests/test_telemetry.py tests/test_render_normals.py tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-flexion-attachment
.\.venv\Scripts\python.exe -m compileall -q scripts/inspect_unreal_flexion.py scripts/audit_flexion_geometry.py scripts/preview_flexion_cpu.py src/myo/unreal_surface.py
```

**21 passed in6.09 s**. Дополнена существующая регрессия большого сгиба:
осевой перенос не изменяет вершины дистальной зоны pose blend. Она защищает
от найденного при проверке дефекта: без маски у длинной головки при125°/a=1
площадь маленького треугольника204 уменьшалась до0.77% от нейтральной поверхности
той же позы. Теперь осевой перенос исключён из зоны крепления и плавно включается
на брюшке. Ранее опубликованные ниже числа14.303→10.188 cm относятся к версии
без этой дополнительной маски; текущие значения14.303→10.957 cm.

Файл `.cache/unreal/flexion-cpu/audit.json`: **168 состояний**, углы90…145°
с шагом1°, a=0/0.5/1, по6 поверхностей; итоговый прогон2.56 s. Координаты и
нормали конечны, нормали используемых вершин единичные. В выбранных состояниях
нет треугольников с площадью≤1e-12 cm². Максимальное смещение концов от
нейтральной поверхности той же позы2.22e-16 cm; изменение положения вершины
между соседними углами не превышает0.0911 cm на1°. Производная осевого
переноса положительна на вершинах: минимум0.5514 в sweep и0.2671 для границ
всего поддерживаемого диапазона Lf/ref0.45…1.5. Это не проверка самопересечений
или контактов с костями/другими мышцами после pose blend.

Остаётся сильное локальное уменьшение площади у BRA: минимум4.51% от нейтральной
поверхности той же позы,130°/a=0, треугольник761. Осевого переноса у BRA нет;
это отдельное ограничение текущего радиального переноса и pose blend.
Полноценная проверка прикреплений и пересечений остаётся необходимой.

Оценка объёма по ориентированным граням не постоянна. При130° между a=0 и a=1:
длинная головка112.217→133.371 cm³ (**+18.85%**), короткая **+14.78%**.
Максимальный рост в sweep — **+19.16%** у длинной головки при145°.
Это подтверждённое ограничение визуального приближения, не принятая биомеханика
и не физический объём при возможных самопересечениях. Кости, физические силы
и исходные Lf не менялись ради изображения.

Просмотрены `.cache/unreal/flexion-cpu/cpu-grid.png` (90/110/130° ×0/0.5/1)
и `cpu-130-comparison.png` (a=0; a=1; a=1 без осевого переноса). При высокой
активации видны более выпуклое брюшко и сокращение его продольной области.
Масштаб, камера и материальный цвет мышц постоянны. CPU-проектор использует
исходные кости MyoArm, те же BodyParts3D surfaces, позы и функцию деформации;
совпадение geometry fingerprint проверяется. PNG создаётся штатным Windows
System.Drawing, два CPU/Below Normal, без установки новых пакетов.
Освещение по граням и приблизительное перекрытие полигонов не воспроизводят
материалы UE; это проверка силуэта, не игрового FPS и не качества UE-рендера.
Новая форма в UE пока не проверена. Подробности — в [flexion-inspection.md](flexion-inspection.md).

## Большой сгиб бицепса — геометрия проверена, UE ожидает ресурсов, 2026-11-15

Добавлена [диагностическая матрица](flexion-inspection.md):90/110/130° ×
активация сгибателей0/0.5/1, отдельный случай130°/a=1 без осевого переноса.
Это фиксированные позы с внешним зажимом и инициализацией статического равновесия
мышц. Они не доказывают свободное достижение этих углов эвристикой, динамику
защиты или прохождение моторной задержки. Обычный live-host продолжает применять
возбуждения через env.step без зажима и записи в q/qvel.

Найден дефект renderer: толщина зависела от Lf, но осевое укорочение брюшка
не переносилось на поверхность; короткая головка почти целиком следовала humerus.
Для обеих головок добавлен плавный неравномерный осевой перенос с сохранением
концов. Нижняя граница отображаемого Lf/ref изменена0.65→0.45, чтобы убрать
прежнее насыщение при130°/a=1 (фактическое отношение длинной головки0.616).
Это визуальные приближения, физический закон и сигналы не менялись.
Нормали пересчитываются после деформации; учитывается изменение состояния мышцы
при неподвижных костях. Проверка обнаружила взаимное гашение нормалей малых
двусторонних исходных фрагментов; исправлен fallback к прилегающей грани.

Выполнено:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_unreal_flexion.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_unreal_live.py tests/test_telemetry.py tests/test_render_normals.py tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-flexion-normals
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view live --inspect-flexion --seconds 85 --fps 20 --width 960 --height 540 --capture-frame
.\.venv\Scripts\python.exe -m compileall -q src/myo/unreal_surface.py src/myo/unreal_live.py scripts/inspect_unreal_flexion.py scripts/profile_unreal.py integrations/unreal/scripts/live_arm_runtime.py
```

**21 passed in3.23 s**. Сохранились контрольные fixtures45/90°, разделение
активационных каналов и отсутствие записи деформера в MuJoCo. Добавленный сценарий
130°/a=1 проверяет сокращение расстояния между материальными отметками внутри
брюшка, неизменность концов, единичные нормали используемых вершин и отсутствие
прежнего насыщения. Compileall, PowerShell parser и git diff --check прошли.

Для длинной головки при130°/a=1 расстояние между отметками u≈0.3/0.7:
**14.303→10.188 cm** при включении осевого переноса. Это внутренние отметки
одной поверхности, не измерение длины брюшка человека. RMS-радиус её середины
при130° возрастает **1.874→2.126 cm** между a=0 и a=1. Форма короткой головки
также меняется; все десять случаев имеют конечные координаты/нормали.
Отдельная CPU-проба при130°/a=1:30 пересчётов шести поверхностей, в среднем
4.38 ms на весь набор. Это стоимость NumPy-деформера без UE/reflection/render,
не измерение частоты кадров вьювера.

UE-проба `.cache/unreal/profiles/20261115T140408077136Z-viewer` отказалась
стартовать с `Preflight refused launch: system_ram_reserve`, samples0.
Свободно около2.8 GiB RAM и2.4 GiB commit при резерве6 GiB; MK12 занимает
около16.8 GiB private. UE не запускался, пороги не снижались, сторонние процессы
не завершались. Запрошено освобождение ресурсов. **Новая форма, её освещение,
пересечения с предплечьем и частота обновлений после изменений ещё не проверены
в UE.** Ранее принятые кадры следующего раздела относятся к прежнему деформеру.

## Живая рука с эвристикой — 2026-11-15

Проверено первое [мышечное UE-демо](live-arm-demo.md): реальная MyoArm в MuJoCo,
эвристика, V2-снимки по loopback UDP, движущиеся костные меши и шесть поверхностей
BodyParts3D. Поверхности меняются по независимо интерполируемому измеренному
равновесному отклику Flesh и приближению толщины по Lf. Это не живой объёмный
решатель анатомических мышц, не skin view и не завершение D1.

Среда: Windows, RTX3060 12 GiB, i5-12400F, RAM31.82 GiB; UE **5.8.4 CL58902052**,
проектный Python3.12 / MuJoCo3.17 / NumPy2.5.4, встроенный Python UE3.11.8 /
NumPy2.3.5 в `.cache/unreal/python311`. Исходники и пакеты движка не менялись.
Один Windows Job Object охватывает MuJoCo host, UE и shader workers: affinity2,
Below Normal, hard commit6 GiB; резерв RAM/commit6 GiB, VRAM8192 MiB, GPU75°C.
Пороги не снижались. Все приведённые ниже опыты завершились без оставшихся процессов.

Выполненные команды, последовательно (из `D:\myo`):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup-unreal-python.ps1
.\.venv\Scripts\python.exe -m myo.unreal_live --export
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage bake-arm --seconds 75
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-arm --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view live --seconds 75 --fps 20 --verify-reload --capture-frame
.\.venv\Scripts\python.exe scripts/validate_live_arm.py .cache/unreal/profiles/20261115T122412391422Z-viewer
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view live --visible --seconds 75 --fps 20 --width 960 --height 540 --capture-frame
.\.venv\Scripts\python.exe scripts/validate_live_arm.py .cache/unreal/profiles/20261115T122846295054Z-viewer
.\view-arm.cmd -View live -Seconds 75
.\.venv\Scripts\python.exe scripts/validate_live_arm.py .cache/unreal/profiles/20261115T123131681454Z-viewer
.\.venv\Scripts\python.exe -m pytest -q tests/test_unreal_live.py tests/test_telemetry.py tests/test_render_normals.py tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-live-complete
.\.venv\Scripts\python.exe -m pytest -q --basetemp=.cache/pytest-live-full
```

Каталоги измерений находятся в `.cache/unreal/profiles/`, дата префикса `20261115T`.

| Опыт | Результат | Время, s | Пик общего commit, GiB | VRAM, MiB | GPU, °C |
| --- | --- | ---: | ---: | ---: | ---: |
| `121136239299Z-bake-arm` | native Flesh atlas измерен, exit0 | 38.16 | 2.040 | 3275 | 65 |
| `122253553483Z-prepare-arm` | итоговая сцена/материал сохранены, exit0 | 14.69 | 1.542 | 2982 | 49 |
| `122412391422Z-viewer` | cap20, 640×360, reload и полный протокол | 75 | 2.560 | 3413 | 48 |
| `122846295054Z-viewer` | видимое окно960×540, полный протокол и шесть кадров; ложный отказ отчёта, см. ниже | 75.28 | 2.471 | 3429 | 51 |
| `123131681454Z-viewer` | итоговая команда `view-arm.cmd`, 960×540, exit0 | 75.28 | 2.431 | 3396 | 52 |

Для atlas: сетка активаций0/0.2/0.4/0.6/0.8/1, независимые контрольные0.5/0.7,
возврат к0. Измерялись реальные native-вершины одного объёма при GS Neo-Hookean,
2 substeps ×5 iterations, шаг1/60 s. Максимальная абсолютная ошибка интерполяции
радиального коэффициента на контрольных точках **4.20114e-5**; дрейф креплений0,
максимальное смещение при a=1 **0.127007 cm**, после расслабления **1.517e-6 cm**.
Таблица сохраняет SHA-256 исходного Flesh asset и номер сборки. Это не доказательство
анатомической точности или полной динамики мягких тканей.

В опыте `122412391422Z` UE применил1037 снимков, обновления **18.40 Hz**, среднее
время обновления22.34 ms (пик111.74 ms, включая загрузку/reload). Native `Open`
на кадре200 перезагрузил карту: `camera_resets=1`, MuJoCo продолжил эпизод.
Сверка241 измерений с JSONL по sequence: ошибка активаций **0**, положения костей
**1.428e-5 cm**, направлений осей **9.695e-7**. Фактический угол16.99…109.87°.
Все фазы Hold/Raise/Lower/Coactivation/Release/Recover присутствуют. Независимые
активационные смещения бицепса/трицепса ненулевые; тихий трицепс не получает
активационную деформацию сгибателя. Изменение толщины от Lf проверяется отдельно
от этого остаточного смещения.

В видимом опыте `122846295054Z` сохранены кадры после выдержки фаз, включая
подъём при110° и совместное напряжение; поверхности и подписи просмотрены.
845 обновлений, **16.05 Hz**, среднее29.02 ms; системный CPU в среднем23.15%,
пик49.52%, минимально свободно16.02 GiB RAM. Сверка217 измерений: активации **0**,
позиции костей **3.420e-5 cm**, оси **3.019e-6**; фактический угол16.99…109.86°.
Монитор ошибочно вернул `target_not_loaded`: у видимого `UnrealEditor.exe`
`console.log` пуст, хотя отдельный `engine.log` содержит загрузку карты.
Исправлен fallback чтения `engine.log`; этот опыт не переименован задним числом
в успешный отчёт. Повторная проверка итогового launcher приведена ниже.

Итоговый запуск `view-arm.cmd -View live -Seconds 75`, опыт `123131681454Z`:
**exit0**, `stopped_at_time_budget`, карта найдена через `engine.log`, fatal/ensure
отсутствуют, после остановки процессов0. UE применил947 снимков, **17.31 Hz**,
среднее обновление29.66 ms, пик80.01 ms. Системный CPU в среднем25.93%, пик56.13%;
минимально свободно16.03 GiB RAM. Сверка238 измерений прошла, ошибки активаций0,
позиции3.420e-5 cm, осей3.019e-6. Все шесть фаз выполнены. Это измерения частоты
обновления состояния, а не обещание стабильного render FPS или CPU/GPU equivalence.
Compileall новых Python-файлов, PowerShell parser `viewer.ps1` и
`setup-unreal-python.ps1`, `git diff --check` прошли. Генерируемые при запуске
добавления UE к DefaultInput.ini убраны после завершения проб.

Выбранные поведенческие проверки: **20 passed in4.70 s**. Проверяются сохранение
fixtures45/90°, независимость каналов, изменение формы при одинаковой позе без
записи в MuJoCo, обычный motor delay совместного напряжения и контракт телеметрии.
Полный pytest: **5 errors during collection in16.18 s**, отсутствует optional
`stable_baselines3` в body_predictor, detached_vertical, pretrained_vertical,
shared_vertical, supervised_actuator. Эти модули не заявляются прошедшими;
для эвристического демо обучение и SB3 не требуются.

Обнаруженные и исправленные регрессии: выход материала `RGB` молча не соединялся
с общим векторным выходом — теперь используется пустое имя и проверка соединения;
уничтоженная при Home Python-обёртка вызывает TypeError даже в `is_valid` —
теперь renderer заново находит акторы и продолжает принимать снимки. Перенос
вершин ускорен NumPy, материал получает единый MuscleTint; нормали обновляются
при изменении ориентации, без массива цветов на каждую вершину.

Неудачная ветка шести параллельных native Flesh-драйверов давала совпадающие
деформации при разных активациях, включая отдельные synthetic-пробы бицепса и
трицепса. Разделение assets/graphs/curves не устранило эффект; причина не установлена.
Этот путь не принят и не описывается как работающая независимая Flesh-симуляция.
Итоговое демо использует измеренную таблицу одного проверенного объёма, независимо
для каждой мышцы, плюс явно названное приближение толщины по Lf.

Ранние пробы `111738398181Z-viewer`/`111748309578Z-baseline` отклонены до запуска
UE из-за недостатка commit-резерва при работающей NBA2K26. После подтверждения
пользователя игра закрыта, ресурсы восстановлены и проверки продолжены. Лимиты
не менялись, сторонние процессы скриптами не завершались.

## Flesh: сохранение, активация и расслабление — 2026-11-15

На UE **5.8.4 CL 58902052** устранён прежний `ensure` версии GeometryCollection.
Причина проверена по установленным исходникам: Radial без типизированного входа
копировал Version 9 из `FManagedArrayCollection` в Flesh; сериализация ожидала 10.
Теперь пассивный граф получает пустой `FleshAsset`, активный — результат
`SkeletalMeshToCollection` с `bImportTransformOnly=True`. Движок не патчился,
ensure не подавлялся. Сохранённый пассивный asset загружен новым процессом;
extent `[3, 3, 10] cm` совпал. Используется новый `/Game/Generated/FleshProbe_v2`;
старый невалидный specimen v1 не переиспользуется.

Создан **отдельный технический объём**, полый, длиной 12 cm: 232 simulation nodes,
384 surface faces / 1152 render corners. Закреплены кольца индексов 0–15 и 80–95,
вычислены волокна и activation data, curve `ProbeActivation`. Это не анатомическая
мышца; поверхности BodyParts3D руки по-прежнему статические.

Первая проверка в XPBD корректно завершилась `activation_failed`: кривая достигала
0.8, но RMS смещения был 0. В установленной ветке native solver muscle constraints
создаются только при Gauss–Seidel. Включены GS и GS Neo-Hookean, два substeps,
пять iterations, фиксированный шаг 1/60 s; гравитация и пол выключены.
Отдельно исправлена сохраняемая связь solver/component: недостаточно назначить
только `PrimarySolverComponent`, нужен также список `ConnectedObjects`.
Финальный тест проверяет эту связь после загрузки и не добавляет её в PIE.

Выполненные команды, последовательно, из корня репозитория:

```powershell
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-flesh --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage verify-flesh --seconds 45
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-activation --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-activation --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-activation --activation-autoplay --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view activation --seconds 45 --fps 20 --capture-frame
.\view-arm.cmd -View activation -Seconds 30
.\.venv\Scripts\python.exe -m compileall -q scripts/profile_unreal.py integrations/unreal/scripts
git diff --check
```

| Опыт | Время, s | Peak job commit, GiB | Общая VRAM max, MiB | GPU max, °C | Результат |
| --- | ---: | ---: | ---: | ---: | --- |
| Сохранение пассивного Flesh, `101618308036Z-prepare-flesh` | 63.38 | 1.55 | 1943 | 52 | exit0 |
| Повторная загрузка, `101738792680Z-verify-flesh` | 14.70 | 1.52 | 1565 | 50 | exit0, размеры совпали |
| Финальная подготовка, `104016249281Z-prepare-activation` | 15.69 | 1.56 | 1600 | 50 | exit0, свежий отчёт, assets сохранены |
| Выдержка 0/0.8/0, `103726750826Z-render-activation` | 55.70 | 3.59 | 2089 | 52 | exit0, деформация и возврат |
| Сохранённый native cycle, `104055787263Z-render-activation` | 47.25 | 3.52 | 2150 | 51 | exit0, сохранённая связь solver проверена |
| Native `-game`, три кадра, `104259417261Z-viewer` | 45.22 | 2.26 | 2342 | 52 | stopped_at_time_budget, карта загружена |
| Повторная загрузка со свежим отчётом, `104348294521Z-verify-flesh` | 15.55 | 1.53 | 1964 | 48 | exit0, размеры совпали |
| Видимый вьювер через CMD, `104441742456Z-viewer` | 30.47 | 2.07 | 2248 | 52 | stopped_at_time_budget, карта загружена |

Каталоги начинаются с `20261115T` в `.cache/unreal/profiles/`.
Во всех перечисленных опытах пороги ресурсов не сработали, fatal/ensure нет,
после остановки осталось 0 процессов Job Object. Сохранены прежние два логических
CPU, Below Normal и hard commit 6 GiB. Рендер: DX11, 640×360, cap10;
native viewer: cap20. Минимум свободной RAM в финальном autoplay — 14.26 GiB,
в `-game` — 14.10 GiB. Это измерение ресурсов всей машины, не отдельный GPU/Flesh
frame profiler. Установление анатомической точности и зависимости от FPS не проводилось.

Контрольная выдержка состояний, координаты в локальных UE cm:

| Состояние | Фактическая curve | RMS от relaxed, cm | Максимум, cm | Смещение креплений, cm |
| --- | ---: | ---: | ---: | ---: |
| relaxed | 0 | 0 | 0 | 0 |
| active | 0.800000012 | 0.06120825 | 0.10202725 | 0 |
| released | 0 | 0.00000314 | 0.00000795 | 0 |

В финальном autoplay RMS active/released = 0.06120883 / 0.00000672 cm;
крепления неподвижны. Во всех состояниях неизменны число вершин и transform
объекта, координаты конечны. Проверяются реальные вершины native Flesh mesh,
цвет материала постоянный. Три кадра и vertex JSON сохранены для каждого режима.
Кадры relaxed/active и все три native `-game` кадра просмотрены: геометрия меняется,
после расслабления возвращается; отдельный скрытый SkeletalCube не виден.
Двусторонний материал исправил видимость диагностического native mesh;
привязки подробной наружной анатомической поверхности пока нет.

Добавлены стадии profiler и `-View activation`. Подготовка Flesh теперь требует
свежий отчёт в каталоге конкретного опыта и exit0: один лишь timeout не считается
успешным импортом. PowerShell parser `scripts/viewer.ps1`, compileall и
`git diff --check` успешны. Автоматически расширенный UE `DefaultInput.ini`
возвращён к исходным настройкам вьювера после завершения всех запусков.
MuJoCo, мышечный закон, телеметрия и обучение не менялись; полный training pytest
не запускался. Генерируемые assets и результаты не добавляются в Git.
Команды и устройство образца — в [flesh-activation.md](flesh-activation.md).
Следующая задача — одна активная анатомическая мышца, затем риг/мост и кожа;
готовность полного D1 не заявляется.

## Объединение Linux-исследований и десктопной ветви — 2026-11-14

Перед публикацией main сохранён код и отчёты Linux-исследований, затем
объединены опубликованные изменения Unreal и план ASE из `origin/main`
(`7d838d4`). Конфликты README и двух журналов разрешены с сохранением
обоих направлений; устаревшее утверждение об отсутствии UE-проекта заменено
на фактический статус десктопа. Новых запусков обучения не было.

На объединённом дереве выполнено вне sandbox, чтобы проверить и localhost UDP:

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

**223 passed,1 skipped,6 warnings in100,35 s**.
Лог:`runs/main_publish_2026_11_14_pytest.log`.
Пропущен тест поверхностей BodyParts3D: на ноутбуке нет подготовленного
`data/bodyparts3d/manifest.json`. Причина отдельно подтверждена командой
`python3 -m pytest -q -rs tests/test_unreal_muscles.py` из той же venv.
Нормали и экспорт костей проверены; это не запуск UE/Flesh или GUI на Linux.

`git diff --cached --check` пройден. У документального SVG убраны только
концевые пробелы; до/после сравнены разобранные XML-элементы, геометрия и текст.
В публикацию не включены generated weights/rollouts/assets и личный
`Untitled.ipynb`; его содержимое проверено на неизменность по SHA.
Выводы серии сохранены отдельным разделом
[отчёта о накопительной экономизации](arm-accumulated-economy.md#выводы-для-следующих-опытов--2026-11-14).

## Накопительная экономизация — 2026-11-13

Протокол до запуска: [arm-accumulated-economy.md](arm-accumulated-economy.md).
Новый schema `myo.arm_accumulated_economy.v1` явно сохраняет task+effort reward;
старый source-pinned weakening adapter не редактировался. Родительские веса,
короткая история, задержки, активация и независимая series elasticity прежние.

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_economy_curriculum.py
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused: **2 passed in3,46 s**, `runs/arm_economy_curriculum_tests.log`.
Полный sandbox-запуск: **220 passed,1 failed,6 warnings in112,52 s**,
`runs/arm_economy_curriculum_pytest.log`. Единственный сбой — запрет localhost
UDP-сокета. Отдельный разрешённый запуск той же неизменённой UDP-проверки:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,37 s**. Все221 различных проверок пройдены суммарно в двух
запусках; единого полного221-passed запуска вне sandbox не было.
Проверяются fixed-reference gate, full/tail затраты, неизменная физика при тех
же командах, точный новый reward, настоящий PPO update, перенос nominal,
сохранение RMSprop и отказ при подмене сохранённого reward.

Обучение выполнено командами из [протокола](arm-accumulated-economy.md):
`train_arm_economy_curriculum.py --out runs/arm_economy_curriculum_10ms/main`,
затем `train_arm_economy_continuous_control.py --reference
runs/arm_economy_curriculum_10ms/main --out runs/arm_economy_curriculum_10ms/continuous`.
Оба запуска завершены;nice19/ionice idle,CPU12–13,Torch/BLAS1,четыре
последовательные DummyVecEnv и один evaluation process. Initial перенесена
с прежнего controller;веса/RMSprop сохранены,все метрики свежих трёх native
оценок совпали с исходными. Первые два отчёта continuous control точно совпали
с первым циклом короткого контроля;дальше продолжались last weights/RMSprop.

Фактически по22528 PPO transitions/1760 SGD в каждой из трёх ветвей,
ещё704 принятых auxiliary SGD у intervention. Всего67584 transitions,
5280 PPO SGD,704 auxiliary SGD,без KL-обрезаний. Цепочка11 принятых шагов
проверена по parent path/SHA;сохранённый source checkpoint не менялся.
Все snapshots executed source совпали с текущими файлами. Сводка и проверяющий
script:`runs/arm_economy_curriculum_10ms/study_summary.json` и `summarizer_source.py`.

Локально3/3 на75°:mean(a²)−15,07%,RMSE0,226→0,471° в fixed допуске.
Exploratory secondary выбран до transfer по не худшему RMSE каждого старта:
−14,34%,0,224°. Control best=initial;continuous last дороже исходного на8,75%.
Аудит actual deterministic traces показал,что у primary потеря позиционной
награды в19,47 раза выше выигрыша effort. Сам по себе этот расчёт не проверяет
арифметику GAE и не устанавливает причинное объяснение всех PPO gradients.

`finalize_arm_economy_curriculum.py --root runs/arm_economy_curriculum_10ms/main
--continuous runs/arm_economy_curriculum_10ms/continuous --precision-matched
--out runs/arm_economy_curriculum_10ms/transfer`:все группы завершены.
Primary/secondary pilot19/20 и18/20 против20/20,known test9/11 и7/11 против10/11.
Новые60/90°6/6 у обоих. Удержание75°20 с:1/1 у обоих,comparative gate пройден;
экономия14,91%/14,15%,RMSE0,6086°/0,3683° против0,4759°.
Physical failures0. Полные36 train/validation после отказа retention не выполнялись.
Control baseline pilot/known-test воспроизведены точно;continuous best имеет
те же bytes/metadata,поэтому его transfer отчёты явно reused от control.

`probe_arm_economy_perturbations.py --transfer
runs/arm_economy_curriculum_10ms/transfer/summary.json --out
runs/arm_economy_curriculum_10ms/perturbations`:16 свежих native эпизодов,
по8 на55/75/95/125°,±1 Н на100 мс с2,5 с,эпизод6 с. Исходные8 pulse rows
переиспользованы по SHA. На75° оба2/2,включая сравнительные ограничения;
Primary8/8 абсолютных pass,но gate не пройден на125° по точности.
Secondary6/8,оба провала125°. Physical failures0. Проверены actual force
steps,prehistory и реакция native qvel;нет rescue torque/reset.

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_economy_curriculum_10ms/main/weakening/cycle_10_ppo_1.zip \
  --mass .5 --tilt 30 --initial-angle 75 --target 75 --seconds .05
```

Пять физических шагов,failure=false (`runs/arm_economy_curriculum_demo_smoke.log`);
это проверка загрузки,не новая оценка качества. GUI не открывался.
`py_compile` новых modules/runners/tests и `git diff --check` прошли.
Все jobs завершены;default исходный,после transfer веса/параметры не менялись.

## Ослабление команд — 2026-11-13

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_weakening.py
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused после исправления KL-проверки: **2 passed in5,93 s**;
после добавления moment-aware regression: **3 passed in7,83 s**.
Первый полный sandbox-запуск: **217 passed,1 failed,6 warnings in148,04 s**.
Итоговый после нового loss: **218 passed,1 failed,6 warnings in176,86 s**.
Единственный сбой — запрет локального UDP-сокета. Отдельный разрешённый запуск:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,40 s**. Все219 различных проверок пройдены суммарно:
218 в итоговом sandbox-запуске, неизменённый UDP-тест отдельно вне sandbox.
Единого полного219-passed запуска вне sandbox не было.
Логи: `runs/arm_weakening_tests_checked.log`, `runs/arm_weakening_pytest.log`,
`runs/arm_weakening_objective_tests.log`, `runs/arm_weakening_objective_pytest.log`.

Проверяются causal gate синтетических labels, сохранение `g@mu`, настоящее
уменьшение nominal-команды через веса, отсутствие обновления critic на auxiliary
шаге, точная likelihood независимой Beta, исходная физика, PPO update,
strict roundtrip и полный откат weights/RMSprop при KL-отказе.
Парная regression-проверка нового loss подтверждает меньший RMS сдвига
активного момента-прокси при сохраняющемся уменьшении команд.
Первый focused-запуск1 passed/1 failed выявил потерю малой положительной
Beta KL в float32; проверка перенесена в float64. Лог сохранён отдельно.

Initial20-case оценка `runs/arm_weakening_10ms/checked/initial.zip` полностью
совпала с baseline по всем метрикам; deterministic-команды исходной policy
при переносе сохранены. Один preflight до обучения остановился на сравнении
tuple-условий со списками из JSON. Исправлено нормализацией pilot в JSON-форму;
0 PPO transitions/0 auxiliary updates, `pilot/aborted.json`. Дополнительная
парная native-диагностика показала побитовое совпадение действий/наблюдений
на семи завершённых условиях до остановки; это не новая полная assessment.

Завершён [matched pilot ослабления](arm-weakening.md):16x Beta в обеих ветвях,
task-only PPO против auxiliary weakening+PPO. Actual бюджет20480 PPO transitions,
1600 PPO SGD,159 auxiliary attempts, включая3 попытки начавшейся неоценённой
фазы; это не полностью выполненные четыре цикла каждой intervention.
Coarse остановлен ради меньшего auxiliary LR; fine/moment — после двух циклов
без принятого улучшения. Все checkpoints/статусы/снимки source в ignored
`runs/arm_weakening_10ms/`, сводка `study_summary.json`.

Frozen auxiliary+backtracking candidate: pilot20/20, mean(a²)−1,9497%,
tail coactivation−0,9451%, RMSE0,79560→0,80137°. Дополнительные native оценки:
6/6 local,35/36 train+validation,10/11 known test,3/3 удержания по20 с;
physical failures0. Строгий retention **не пройден** на удержании30°:
RMSE0,374735→0,737691° при допустимом ухудшении0,25°. Все прежние pass
по абсолютным task-порогам сохранены, но кандидат не заменяет исходное демо.

Отдельный `scripts/evaluate_arm_weakening_perturbations.py` проверил original
и candidate на55/75/95/125°,±1 Н касательной силы на COM payload на100 мс
с2,5 с в6-с эпизодах. Оба8/8,physical failures0,comparative gate пройден.
Проверены десять force steps, одинаковая prehistory пары±pulse и различие
реальной qvel после pulse. Это проверка небольших возмущений, не общая
гарантия устойчивости. Отчёт `perturbations/summary.json`.

После добавления schema dispatch в viewer:

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_weakening.py \
  tests/test_arm_timing.py tests/test_arm_relaxation.py tests/test_arm_correlated_relaxation.py
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_weakening_10ms/backtracking/fraction_0.5.zip \
  --mass .5 --tilt 30 --initial-angle 20 --target 75 --seconds .05
```

Итоговый focused по указанным четырём файлам: **10 passed in7,62 s**
(`runs/arm_weakening_final_focused.log`).
Headless demo: пять native steps,0,05 с, failure=false; это проверка загрузки,
не оценка motor skill (`runs/arm_weakening_demo_smoke.log`). GUI не открывался.
Старые pinned-модули и демонстрационный checkpoint не менялись.
`py_compile` новых modules/runners, loader dispatch и `git diff --check` прошли.
Python3.12.16,Torch2.15.0+cpu,MuJoCo3.17.0,SB3 2.9.2,NumPy2.5.4,
Gymnasium1.4.0; `checked/environment.json`. Обучение/оценки ограничены CPU12–13,
nice19/ionice idle,Torch/BLAS1,одним evaluation worker.

## Коррелированный остаток исследования — 2026-11-12

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_correlated_relaxation.py
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused: **2 passed in7,71 s**. Полный sandbox-запуск: **215 passed,
1 failed,6 warnings in143,29 s**. Единственный сбой — запрет localhost UDP.
Отдельный разрешённый запуск вне sandbox:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,35 s**. Все216 разных проверок пройдены в двух запусках;
единого полного запуска216 passed вне sandbox не было. Логи:
`runs/arm_correlated_10ms_tests.log`, `runs/arm_correlated_10ms_pytest.log`.
Результат отдельного UDP-теста сохранён в выводе инструмента.

Новые проверки: точная joint log-probability с якобианом sigmoid, положительная
полноразмерная ковариация, равные одномерные маргиналы диагонального контроля,
подавление момента-прокси корреляцией, конечные градиенты, перенос nominal,
неизменная физика при одинаковых командах, PPO update, strict roundtrip.
Это не проверка успеха моторного обучения.

Native-пробы выполнены двумя запусками [описанного исследования](arm-correlated-exploration.md):
grid9 на75° и три проверочных положения; затем узкий вариант0,05/0,001
на55/65/75/85/95/125°, с диагональным контролем. По64 команды каждого
распределения, полный native snapshot, первая команда10 мс и общее
продолжение90 мс. Reward на10 baseline-шагах каждого состояния совпала
с исходным wrapper и efficiency-добавками до1e−12. Общий probe gate
не пройден на125°; локальный PPO-пилот разрешён отдельно с сохранением
высоких углов в retention gate. Native GUI не открывался.

`.venv/bin/python3 -m py_compile src/myo/arm_correlated_relaxation.py
scripts/probe_arm_correlated.py scripts/train_arm_correlated.py
scripts/train_arm_relaxation.py` и `git diff --check` прошли.
Python3.12.16,Torch2.15.0+cpu,MuJoCo3.17.0,SB3 2.9.2,NumPy2.5.4,
Gymnasium1.4.0; `runs/arm_correlated_10ms/environment.json`.

`scripts/audit_arm_correlated_gradients.py --checkpoint
runs/arm_correlated_10ms/low_lr_rounds/continuous/initial.zip --out
runs/arm_correlated_10ms/gradient_audit_checked` собрал1024 transitions без
optimizer updates. Проверено побитовое равенство всех весов и buffers до/после.
Reconstructed gradient diagnostic не доказывает корректность reward attribution
или успех обучения; метод и пределы интерпретации — в отчёте.

PPO-пилот завершён: по16384 transitions, восемь полных20-case оценок;
все candidates20/20, physical failures0.933/990 SGD, по6 KL-остановок
из16 rollout на ветвь. Выбранные pilot candidates формально дешевле исходной
лишь на0,000417%/0,001627%; коактивация не уменьшилась. Практического
успеха нет. После завершения учебных блоков отдельная стадия extended checks
остановлена в начале повторной оценки original; незаконченные результаты
не используются. Для изменённых candidates test/long-hold проверки не заявляются.
Итог сохранён из полных pilot artifacts, `status=complete,success=false`,
`low_lr_rounds/finalizer_source.py`; демонстрационная policy исходная.

Actual parent→initial проверка: `policy.pth` побитово одинаковы, совпали
все40 тензорных записей RMSprop, изменён назначенный LR. Initial двух
ветвей и их первый4096-step блок побитово одинаковы по weights/RMSprop;
первый блок совпал и по всем20-case метрикам. Исходный checkpoint не менялся.
Данные: `runs/arm_correlated_10ms/low_lr_rounds/{summary.json,table.json}`;
логи `runs/arm_correlated_10ms_low_lr_rounds.log`. Отдельный preflight LR1e−5
остановлен после4096 transitions/4 SGD из-за KL7,7…39,9;
его результат не смешан с новым matched запуском1e−7.

После полного pytest менялись только runners/отчёты, не физика, reward,
distribution module или tests. Финальный `py_compile` включает также
`scripts/audit_arm_correlated_gradients.py`. Повторный `git diff --check` прошёл.

## Согласованное расслабление в PPO — 2026-11-12

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_relaxation.py tests/test_arm_efficiency.py
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused: **4 passed in5,79 s**. Полный sandbox-запуск: **213 passed,
1 failed,6 warnings in127,86 s**. Единственный сбой — прежний запрет
localhost UDP-сокета. После разрешённого запуска этого теста вне sandbox:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,27 s**. Итого все214 различных проверок пройдены
в двух запусках; единого полного запуска214 passed вне sandbox не было.
Логи: `runs/arm_relaxation_10ms_focused.log`,
`runs/arm_relaxation_10ms_pytest.log`; результат отдельного UDP-теста
зафиксирован в выводе инструмента.

Проверены точные likelihood совместной/факторизованной смесей, одинаковые
маргиналы и разная корреляция, конечные градиенты actor и энтропии,
перенос nominal-команд, PPO update, strict roundtrip и идентичность
физических результатов при одинаковых командах. Проверка энтропии
не устанавливает малую дисперсию её Monte Carlo оценки.

Физическая диагностика:

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/probe_arm_relaxation.py \
  --out runs/arm_relaxation_10ms/probe
```

Четыре состояния55/75/95/125°,16 native branches по200 мс; все80
контрольных шагов совпали с независимым продолжением исходной среды
с точностью1e−10 по углу/скорости/активациям/натяжениям/capacity.
Расслабление0,25 через100 мс снижает квадрат активации на30–31,5%,
разница угла<0,025°. Это проверка локальных направлений, не выученный навык.
Запущен matched PPO по [протоколу](arm-coordinated-relaxation.md).

`.venv/bin/python3 -m py_compile src/myo/arm_relaxation.py
scripts/probe_arm_relaxation.py scripts/train_arm_relaxation.py
scripts/demo_arm_preacher.py` и `git diff --check` выполнены успешно.
После полного pytest исправлен только диагностический callback нового runner:
pressure читается перед шестью новыми каналами, добавлены progress logs.
Физика, reward, распределение и serialization после pytest не менялись.

Окружение: Python3.12.16, Torch2.15.0+cpu, MuJoCo3.17.0,
SB3 2.9.2, NumPy2.5.4, Gymnasium1.4.0. Ресурсы и версии также сохранены
в `runs/arm_relaxation_10ms/environment.json`. Native GUI не открывался.

Matched PPO завершён нормально: по65536 transitions, independent5120 SGD,
joint5093(одна KL-остановка из64 rollout). Initial обеих ветвей совпали
побитово по `policy.pth` и `policy.optimizer.pth`. Все40 тензорных записей
RMSprop совпали с исходным parent; LR назначен1e−5 вместо1e−4.
Обе initial20-case оценки совпали с baseline по всем метрикам.
Новой допустимой policy нет: best=initial. Итоговые baseline checks:
6/6 дополнительных test,35/36 прежних train/validation,10/11 известного test,
3/3 удержаний по20 с; все assessment failures0. Эти unchanged-best результаты
не являются достижением нового обучения. Основной запуск2126,96 с,
`status=complete`, `success=false`; лог `runs/arm_relaxation_10ms_comparison.log`.

Дополнительная физическая диагностика:

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/audit_arm_relaxation.py \
  --root runs/arm_relaxation_10ms/comparison \
  --out runs/arm_relaxation_10ms/action_audit_final
```

Выполнена из одного и того же native snapshot; по64 одношаговых samples
каждой initial policy и контрольная mean-проба, горизонт100 мс.
Настоящая reward-формула сверена на10 контрольных шагах с wrapper до1e−12.
Без остаточного шума: mean(a²)−1,523%, максимальная разница угла0,00191°,
скорости0,0713°/с; return delta`+9.65e-5`. Joint со случайным остатком:
8/64 экономных проб с положительной разницей return; independent3/64.
Это короткий conditional return без critic bootstrap, **не PPO advantage**.
Средние return deltas отрицательные из-за скорости; детали в отчёте.
Лог `runs/arm_relaxation_10ms_action_audit_final.log`, traces и summary
в одноимённом каталоге. Это не обучение и не новое качество controller.

Новый checkpoint schema проверен в общем demo loader:

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_relaxation_10ms/comparison/joint/best.zip \
  --mass .5 --tilt 30 --initial-angle 75 --target 75 --seconds .03
```

Три10-мс шага, failure=false. Это headless plumbing; выбранные веса исходные,
дополнительное исследование выключено, GUI не проверялся. Лог:
`runs/arm_relaxation_10ms_demo_smoke.log`. Все обучающие/оценочные jobs завершены.

## Устойчивое экономичное удержание 10/10 мс — 2026-11-12

```bash
nice -n 19 taskset -c 12-13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_efficiency.py
nice -n 19 ionice -c 3 taskset -c 12-13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused: **2 passed in 5,45 s**. Физика/наблюдения совпадают с исходным
10/10-мс стендом при тех же командах, стоимость считается по фактической активации;
новый checkpoint загружается с optimizer, gate отвергает jitter/замедление.
Полный запуск: **211 passed,1 failed,6 warnings in224,40 s**. Единственный
сбой — `PermissionError` при localhost UDP в sandbox, не изменение reward.
Этот тест повторён с разрешённым локальным сокетом:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

Отдельный повторный запуск: **1 passed in0,44 s**,
лог `runs/arm_efficiency_10ms_udp_pytest.log`. Все212 проверок пройдены
суммарно в полном sandbox-запуске и повторе единственного socket-теста;
единого полного запуска212 passed вне sandbox не выполняли.
Логи остальных проверок: `runs/arm_efficiency_10ms_pytest.log` и focused output.
Обучение выполняется по [заранее записанному протоколу](arm-efficiency-10ms.md),
лог `runs/arm_efficiency_10ms_aligned.log`. До обновления policy исходная сеть
прошла20/20 локальных/retention условий; это baseline, не результат экономизации.

После фиксации initial двух ветвей проверены SHA вложенных `policy.pth` и
`policy.optimizer.pth`: Control и Effort совпадают побитово. Первые32768
Control повторили все численные нетайминговые поля CSV Stability (32 rollout),
не являются независимым seed. Execution identity исходного и сохранённого
Stability best совпала; это основание переиспользовать их итоговые replay.

Проверен вход нового contract в demo (только plumbing, не новый навык):

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_efficiency_10ms/aligned/stability/best.zip \
  --mass 0.5 --tilt 30 --initial-angle 75 --target 75 --seconds 0.03
```

Три10-мс шага, failure=false; настоящий GLFW viewer не открывался.

Основной опыт завершил163840 новых transitions и12800 SGD без KL-остановок:
Stability32768,Control/Effort по65536. Все assessment physical failures0.
Новые допустимые best не найдены,выбраны initial; результаты last и критерии
приведены в отчёте. Control/Effort last:15/20;2,620°;mean(a²)0,07021 и
17/20;2,663°;0,06056. Это не успешная экономизация.

После завершения оптимизации и полного итогового replay исходной policy
остановлены только повторы одинаковых best. Выполнен:

```bash
nice -n 19 ionice -c 3 taskset -c 12-13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/finalize_arm_efficiency.py \
  --out runs/arm_efficiency_10ms/aligned
.venv/bin/python3 runs/arm_efficiency_10ms/aligned/summarize.py
```

Finalizer проверил одинаковые weights,execution contracts и побитово
равные pilot physical traces. `summary.json`:status=complete,success=false;
`finalization.json` фиксирует reuse. Неизменившаяся policy:6/6 дополнительных
движений,35/36 прежних train+validation,3/3 удержаний по20 с,10/11 известного
test. Лог —`runs/arm_efficiency_10ms_finalization.log`.

С тем же resource-префиксом выполнены одноразовые диагностические источники:

```bash
.venv/bin/python3 runs/arm_efficiency_10ms/aligned/probe_activation_bias.py
.venv/bin/python3 runs/arm_efficiency_10ms/aligned/probe_concentration.py
```

В первой пробе фиксирован вход policy,20 с команд с10-мс периодом,
активационный фильтр сверяется с нативными1-мс подшагами:
max error2,22e−16. Шум дал положительное смещение средней активации,
снижение разброса его уменьшило. Вторая проба —одна closed-loop траектория
75°,seed0,4 с,без обучения/смены weights:Beta×4 дала RMSE1,250° и RMS
скорости8,975°/s;Beta×16 —0,593° и2,612°/s. Это диагностика механизма,
не новая выученная policy или проверка обобщения. Источники/NPZ/JSON с SHA
сохранены в ignored каталоге. Логи рядом: `*_activation_bias.log`,
`*_concentration.log`. Все workers закрыты.

После исключения повторных replay в runner выполнен синтаксический контроль:

```bash
.venv/bin/python3 -m py_compile src/myo/arm_efficiency.py \
  scripts/train_arm_efficiency.py scripts/finalize_arm_efficiency.py \
  scripts/demo_arm_preacher.py
```

Ошибок нет. Изменение только организации отчётов/кэша не выдается за
повторное полное обучение: текущий результат получен сохранённым исходником
runner в каталоге опыта. Модуль reward/физические исходники после испытаний
и начала обучения не менялись; новые checkpoints продолжают strict-load.

## Аудит усилий и коактивации — 2026-11-12

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_tension_diagnostics.py
```

**2 passed in0,16 s**. Проверены порядок усреднения коактивации,реальные
знаки/плечи моментов и нулевая механическая мощность при статическом усилии.
Pinned dynamics/timing/reward/observations/checkpoints не редактировались.
Полный pytest сегодня не повторялся;это новые read-only диагностические скрипты.

С CPU12–13,nice19,ionice idle,Torch/BLAS1 выполнены:

```bash
.venv/bin/python3 scripts/audit_arm_tension.py \
  --out runs/arm_effort_curriculum/tension_audit --workers 2
.venv/bin/python3 scripts/audit_effort_gradients.py \
  --out runs/arm_effort_curriculum/tension_audit/gradient_analysis.json
.venv/bin/python3 runs/arm_effort_curriculum/tension_audit/derive_analysis.py
```

Полные resource-префиксы и методика —[в отчёте](arm-tension-audit.md).
282 эпизода,64000 решений,8 контроллеров/режимов:старые5 policy+heuristic
на18 train/27 validation,новая policy+heuristic на6 отдельных пробах.
Основной replay завершён за478,98 с,все jobs закрыты;training не запускался.
Все старые pass/failure,RMSE иmean(a²) совпали с историческими оценками
(RMSE delta<1e−9°,cost delta<1e−12). Новый15°/30-с probe подтверждает
сильную коактивацию и падение capacity proxy BIClong до0,778 при0,5 кг.
Сравнение75° отдельно исключает влияние нижней пассивной пружины.

Первые1024 matched учебных перехода восстановлены точно по физике;
logp в оригинальном batch4 совпал точно,value max error1,91e−6.
Batch1024 даёт logp roundoff до1,526e−4;в начальном surrogate ratio1
вычислен с одинаковым ядром. Проверка неизменности всех policy tensors
и optimizer_steps прошла:градиенты измерены без обновления весов.
Reward delta соответствует`-.01*mean(a²)` с ошибкой≤1,71e−17.
Нормы actor-gradient:task6,625,effort credit1,409,entropy regularizer0,173
в этом начальном full-batch diagnostic;это не весь реальный PPO-run.
АртефактыJSON/NPZ и snapshots источников остаются локальными ignored.

## Поэтапный PPO при10/10 мс — 2026-11-11

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_curriculum.py tests/test_arm_timing.py
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Результаты: **5 passed in3,04 s**; **207 passed,6 warnings in109,26 s**.
Полная регрессия выполнена с разрешённым локальным UDP-сокетом.
Проверено сохранение весов/моментов RMSprop между заданиями,изменение LR
в schedule и optimizer,strict reload и следующий реальный PPO-update.
Это проверка механизма продолжения,а не освоения заданий.
Запущен `scripts/train_arm_curriculum.py --out runs/arm_timing/curriculum_10ms`
с теми же ограничениями CPU/потоков;[протокол и результаты](arm-curriculum-10ms.md).

После добавления явного resume и защиты от ложного плато при улучшении полного
train gate повторён полный набор: **208 passed,6 warnings in91,85 s**;
лог `runs/arm_curriculum_pytest.log`. Первое обучение завершено:
локально9/9 train,6/6 validation;расширенный набор27/27 train,8/9 validation.
Запущено продолжение той же стадии с меньшим LR:

```bash
.venv/bin/python3 scripts/train_arm_curriculum.py \
  --out runs/arm_timing/curriculum_10ms_refine \
  --resume runs/arm_timing/curriculum_10ms/angle_range/best.zip \
  --learning-rate 0.00003
```

Полная команда использует те же nice/ionice/taskset/BLAS ограничения выше.
Решение о продолжении принято по validation,без чтения промежуточных test-оценок.

Обучение завершено,программа остановлена перед массами/ориентациями:

| Лучшие веса | Train | Validation | Test |
| --- | --- | --- | --- |
| Local precision,131072 | 9/9;1,373° | 6/6;0,945° | 6/6;1,084° |
| Angle range,229376 | 27/27;0,916° | 8/9;1,001° | 10/11;1,524° |

Здесь средние tail RMSE последней секунды,physical failures0. Условия0,5 кг,
плечо30°,capacity1,4 с. Прежние6 validation-условий проходят все проверки
расширения/уточнения. Уточнение3e−5 выполнило65536 переходов/5120 updates
без KL-stop,но best остался входным parent;last val8/9;2,309°.
Первый запуск360448 фактических переходов,вместе с уточнением425984;
счётчик выбранной линии229376. Провалыval/test относятся к неизученной
промежуточной цели25°,проверка меньшего LR их не устранила.

Проверен строгий loader нового best через headless-demo:

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_timing/curriculum_10ms/angle_range/best.zip \
  --mass 0.5 --tilt 30 --initial-angle 20 --target 75 --seconds 4
```

Результат4 с,failure=false,full RMSE14,040539° с учётом начальной ошибки55°.
Для того же перехода итоговый test:tail RMSE0,184843°,
установление1,09 с,перелёт0,193873°. GUI не проверялось.
Вес/ориентация и reward экономии не расширялись. Логи и checkpoint остаются
локальными ignored;[подробный отчёт](arm-curriculum-10ms.md).

## Прямой PPO с новым таймингом руки — 2026-11-11

С CPU12–15,nice19,ionice idle и одним Torch/BLAS-потоком выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_timing.py
.venv/bin/python3 -m pytest -q
```

Timing-проверки: **3 passed in3,59 s**,повтор после уточнения общей нормировки
**3 passed in3,68 s**. Полная регрессия: **205 passed,6 warnings in120,35 s**,
включая UDP-тесты вне socket sandbox;лог `runs/arm_timing_pytest.log`.
Проверены10-мс транспорт,отдельная активация15/50 мс,lossless pending FIFO,
native replay,реальный fresh PPO-update,пустой начальный optimizer и строгий
тайминг checkpoint. Эти проверки не означают освоение motor task.

Запущено самостоятельное обучение с прежними4×128 SiLU/RMSprop/LR1e−5,
без переноса weights/optimizer,предиктора и иерархии:

```bash
.venv/bin/python3 scripts/train_arm_timing.py --out runs/arm_timing/fresh_10ms
```

Новые задержка/период10/10 мс;physics1 мс,остальная механика прежняя.
После262144 transitions и20480 RMSprop updates остановка по validation-плато,
не по cap1048576. Все256 rollouts выполнили по80 updates;KL-остановок0.
Последние веса:train0/18;19,561°,validation0/27;17,785°,известный test0/8;17,432°,
physical failures0. Best остался initial:0/18;18,851°,0/27;17,128°,0/8;16,801°.
Повторные train/validation оценки после reload точно совпали с кривой.
Полезная policy не получена;не объявляем снижение задержки причиной неуспеха:
прежний успешный checkpoint имел длительную предысторию обучения.
Демо-loader распознаёт новый отдельный контракт;GUI пока не проверялось.
[Полный протокол](arm-timing-10ms.md).

После добавления нового demo-loader:
`.venv/bin/python3 -m pytest -q tests/test_demo.py` — **16 passed in1,19 s**.
Реальные headless-запуски (с тем же resource-prefix):

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_timing/fresh_10ms/last.zip --mass 1 --tilt 120 --initial-angle 125 --target 125 --seconds 4
.venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_exploration/stall_audited_continuation/best.zip --mass 2 --tilt 120 --initial-angle 135 --target 135 --seconds 4
```

Оба корректно загрузились и завершили4 с без physical failure. Новый10-мс
checkpoint:400 решений,full RMSE19,3759°;старый40/20-мс:200 решений,
full RMSE4,7133°. Это проверка runtime-совместимости,не matched-сравнение
обучения:цели/массы разные,а full RMSE включает холодный переходный процесс
и не равна tail-метрике основных таблиц. Новая GUI-сессия не открывалась.
Учебные и оценочные workers закрыты после завершения прогона.

## Верхняя нейросеть над frozen lower — 2026-11-11

С прежним префиксом CPU12–15,nice19,ionice idle,Torch/BLAS1 выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_neural_upper.py
.venv/bin/python3 scripts/train_arm_neural_upper.py --lower runs/arm_hierarchy/inverse_cold_grid/best.zip --out runs/arm_hierarchy/neural_upper --warm-updates 2000 --ppo-steps 32768
.venv/bin/python3 scripts/demo_arm_hierarchy.py --motion test_lower
```

Тесты upper: **2 passed in3,79 s**. Проверяют маскирование ответа эвристики,
тот же physical replay через frozen lower,досчёт двух flush-интервалов,
отсутствие lower weight updates при настоящем PPO-step,self-contained
checkpoint без исходного lower-file и renderer-adapter через оба wrappers.
Первый training запуск остановился до warmup:timing guard обнаружил,что
последние два интервала больше не содержат новых заданий. После исключения
их из imitation pairs выполнен полный запуск2000 warm updates +32768 PPO.

Best —imitation1500. Вся neural hierarchy:train11/11;mean RMSE угла1,030°,
validation5/5;1,021°,известный test3/3;1,043°,physical failures0. Lower frozen.
Upper PPO:validation0/5 после16384,3/5 после32768 против5/5 у warmup;
не улучшил best. Выбранный critic ещё начальный и не нужен для исполнения;
EV обученной PPO-ветви нельзя приписывать выбранному imitation-checkpoint.
Условия прежние:120–135°,1 kg,наклон120°,capacity1,6 s.
Headless default-демо с обоими neural policies:302 steps,failure=false,
test_lower RMSE1,3751°. Новое GUI-окно не открывалось.

Первая полная регрессия нового этапа:201 passed,1 failed. Причина —добавленный
renderer-тест читал загруженный env до обязательного `reset`;исправлен setup
теста,реальные physics/policy не менялись. Повтор двух upper checks успешен;
итоговый полный запуск: **202 passed,6 warnings in115,15 s**,включая localhost
UDP вне socket sandbox. Лог: `runs/arm_hierarchy/pytest_final.log`.
Подробный отчёт —[arm-neural-upper.md](arm-neural-upper.md).

График нижнего этапа построен Matplotlib3.10.7/NumPy2.5.4 в изолированном
временном uv-окружении;зависимости проектной `.venv` не менялись:

```bash
UV_CACHE_DIR=/tmp/myo-plot-cache MPLCONFIGDIR=/tmp/myo-mpl \
uv run --no-project --python .venv/bin/python3 \
  --with matplotlib==3.10.7 --with 'numpy<3' python3 scripts/plot_arm_hierarchy.py
```

SVG сохранён в `docs/images/arm-hierarchy-trajectories.svg`,PNG-preview
просмотрен локально;это график численных rollouts,не проверка GLFW-окна.

## Иерархия ускорений руки — 2026-11-11

Команды ниже выполнены локально с префиксом `nice -n19 ionice -c3 taskset -c12-15`,
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`; тяжёлые jobs последовательно.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_hierarchy.py
.venv/bin/python3 scripts/train_arm_hierarchy.py --out runs/arm_hierarchy/feasibility --heuristic
.venv/bin/python3 scripts/train_arm_hierarchy.py --out runs/arm_hierarchy/ppo_lr1e5 --steps 65536
.venv/bin/python3 scripts/train_arm_hierarchy.py --out runs/arm_hierarchy/ppo_stall_lr1e5 --steps 65536 --broaden
```

**5 passed in3,49 s**: производные и развороты траекторий, очередь ускорений
40–60 ms/досчёт конца, точное native-воспроизведение одинаковых excitations,
отсутствие текущей и прошлых позиционных целей, реальный PPO-update/strict
roundtrip и перенос actor при фиксированной старой цели без нового goal-входа.
Это проверка механизма,не результата обучения.

Heuristic allocator:12/13,physical failures0,mean RMSE угла2,117°,ускорения
0,8123 rad/s². Обе fresh-PPO ветви завершены по65536 transitions,gate не
пройден. Без расширения best=last:train0/7,val0/3,test0/3;с расширением
best=initial,также0/7,0/3,0/3. Полная таблица,правила отбора и дальнейший
опыт с переносом —[arm-acceleration-hierarchy.md](arm-acceleration-hierarchy.md).

Python3.12.16,Torch2.15.0+cpu,MuJoCo3.17.0,Gymnasium1.4.0,SB3 2.9.2.
Исходная git-база4c77d52,новые модули локальные. Physics/policy источники,
проверяемые прежними checkpoint,не изменялись. Изначальный запуск SubprocVecEnv
в sandbox остановился при bind локального IPC-сокета; оба выполненных
four-worker запуска разрешены вне socket sandbox с прежними CPU-ограничениями.

Дальнейшие jobs выполнены последовательно:

```bash
.venv/bin/python3 scripts/train_arm_hierarchy.py --out runs/arm_hierarchy/fixed_goal_actor_lr1e5 --steps 65536 --initial-actor runs/arm_exploration/stall_audited_continuation/best.zip
.venv/bin/python3 scripts/pretrain_arm_inverse.py --out runs/arm_hierarchy/inverse_relabelled --updates 3000
.venv/bin/python3 scripts/pretrain_arm_inverse.py --out runs/arm_hierarchy/inverse_augmented --updates 3000 --augment-from runs/arm_hierarchy/inverse_relabelled/best.zip
.venv/bin/python3 scripts/pretrain_arm_inverse.py --out runs/arm_hierarchy/inverse_counterfactual --updates 1500 --augment-from runs/arm_hierarchy/inverse_relabelled/best.zip --native-selection
.venv/bin/python3 scripts/pretrain_arm_inverse.py --out runs/arm_hierarchy/inverse_cold_grid --updates 3000 --native-selection --cold-grid
```

PPO с переносом:0/7 train,0/3 val,0/3 test,validation RMSE4,908°.
Суммарно три PPO-ветви196608 transitions;это не успешный PPO-lower.
Первый inverse:6/7,3/3,2/3. Два добавочных раунда завершились по stop
после1000 updates без улучшения своего selection,best=initial.

**Итог inverse_cold_grid:**3298 train examples/11 episodes,1500 validation/5
episodes,Adam1e−3,3000 updates,best2000 по native validation.
Train11/11;mean RMSE1,075°,расширенный validation5/5;1,122°,известный
test3/3;1,136°,physical failures0. Эти результаты получены без PPO-обучения
нижнего actor в финальной ветви. Нейросеть верхнего уровня пока не обучена.
Условия:1 kg,наклон120°,локальная зона120–135°,capacity1 в reset,6 s.
Известный test после анализа провала134° не является новым независимым holdout.

После всех изменений выполнен единый полный запуск с localhost UDP вне
socket sandbox и прежними ограничениями ресурсов:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/diagnose_arm_hierarchy.py runs/arm_hierarchy/inverse_cold_grid/best.zip --out runs/arm_hierarchy/inverse_cold_grid/diagnosis.json
.venv/bin/python3 scripts/demo_arm_hierarchy.py --motion test_lower
```

**200 passed,6 warnings in95,14 s**. Лог: `runs/arm_hierarchy/pytest.log`.
Новые8 behavioral checks включают renderer-only reference без изменения
native command/physics и selection,который предпочитает выполнение движения
низкой teacher-MSE. Предупреждения —существующие Gymnasium Box-bound warnings.
Обнуление acceleration-input итоговой policy:validation RMSE0,990→9,056°.
Headless demo:302 steps,failure=false,RMSE1,4006° на test_lower. Новое
GLFW-окно не открывалось;проверены headless-путь и renderer-adapter без GUI.
В этой ранней проверке default ещё был `inverse_cold_grid/best.zip` с
эвристическим upper;текущий default —обе neural policies,см.раздел выше.

## Подготовка curriculum экономии усилий — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_arm_exploration.py tests/test_arm_reward_curriculum.py
```

**6 passed in26,00 s**. Проверены прежние физические/likelihood/roundtrip
инварианты и защита effort-selection от дешёвого провала цели или превышения
допустимой ошибки. Используется прежний `position_efficiency` wrapper;
runner задаёт коэффициенты явно и сохраняет их с новым training snapshot.
Изменённые веса награды не допускают переноса старой plateau-reference.
Исходный успешный checkpoint и pinned physical/reward modules не изменены.
Протокол —[arm-effort-curriculum.md](arm-effort-curriculum.md).

Полный запуск выполнен с теми же CPU/priority/BLAS ограничениями вне socket
sandbox,чтобы включить локальный UDP-loopback:

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

**192 passed,6 warnings in95,50 s**. Это единый полный запуск,UDP не исключён.
Warnings —существующие Gymnasium observation-space предупреждения.

Четыре последовательных training jobs завершены:weight0/0,1 при LR1e−5,
по65536 transitions;weight0/0,1 при LR3e−6,по32768. Всего196608 transitions.
Best всех четырёх остался initial:новой policy,сохранившей все18 train и27
validation pass со снижением затрат,нет. Last меньшего LR со штрафом
дешевле last контроля на4,398% по равновзвешенному mean(a²) train/validation,
но оба проходят16/18 и25/27. Это не успех экономизации и не доказанное плато.
Полные таблицы/выбор —в журнале опыта,данные —
`runs/arm_effort_curriculum/comparison.json`.

Начальные policy/optimizer serialized payloads первого matched-опыта
побитово совпали с parent;первые1024 исходных учебных перехода совпали
по физике/командам/mean/logp. Разница reward равна ожидаемому штрафу;
max absolute error1,70e−17. Для выбранных best проверены checkpoint SHA,
совпадение policy payloads и физического/input/detector contract с parent
после удаления только reward mode/коэффициентов. Старый test8/8;0,670°
переиспользован только для неизменившегося parent,не для новых last.

Отдельно с тем же resource-prefix:

```bash
.venv/bin/python3 scripts/diagnose_arm_effort.py
```

Выполнены15 native replay(5 policy×3 удержания),по200 шагов,без physical
failures. Диагностика разделила position/speed fractions:для Control LR1e−5
Hold135°,tilt150°,2 кг position fraction1,0,speed fraction0,333,RMS скорости
7,665°/s против0,779°/s у parent. Для Activation0.1 LR1e−5 Hold135°,tilt120°
ошибка5,363° при RMS скорости0,254°/s. Нельзя считать эти разные провалы
одной лишь нехваткой активации или одним лишь дрожанием.
Артефакт —`failure_diagnostics.json`,включая per-step forces/activation/commands.
Наблюдаемое несовпадение position-only reward и speed-критерия pass
зафиксировано как направление следующей проверки,не как установленная
единственная причина неуспеха PPO. Все свои training/diagnostic/test jobs
завершены с exit0;новых работающих процессов обучения не оставлено.

## Продолжение PPO с журналом эпизодов — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_exploration.py
```

Результат: **4 passed in15,95 s**. Новый реальный PPO-сценарий с двумя worker
и двумя rollout проверил512 записанных переходов и два завершённых эпизода,
пересекающих update. Веса с включённым и выключенным audit побитово совпали;
сырые advantages сопоставлены с исходными time/worker после SB3 flatten.
Проверены полный train+validation gate,прежний detector/контракт/roundtrip.
Это проверка диагностического кода,а не успеха дальнейшего обучения.
Изменены runner и отдельный read-only audit;физические модули,наблюдения,
награда,action mapping и `arm_exploration.py` остаются прежними.

Дополнительный запуск с тем же resource-prefix:

```bash
.venv/bin/python3 -m pytest -q \
  --deselect=tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/report_arm_exploration.py \
  --roots runs/arm_exploration/stall_audited_continuation \
  --output runs/arm_exploration/audited_comparison.json
.venv/bin/python3 runs/arm_exploration/analyze_audited_continuation.py
```

Тесты: **191 passed,1 deselected,6 warnings in80,04 s**. Исключён только
ранее проверенный вне sandbox UDP-loopback тест:создание socket здесь запрещено.
Это не заявление о новом полном запуске192 passed.

Продолжение с неизменными физикой/PPO/LR/reward завершилось после114688
переходов,6825 optimizer steps,1247,1 s по`train_and_validation_stage_passed`.
Отдельный deterministic assessment подтвердил **18/18 train;0,800°**,
**27/27 validation;1,027°**,**8/8 test;0,670°**,failures0 во всех наборах.
Все policy tensors/contract/timestep best и last совпали. Runner/audit
source snapshots совпали с SHA в metadata. В журнале572 завершённых
учебных эпизода;script анализа использует исходные traces,не повторный
frozen-policy replay. Test оценивался после выбора checkpoint и остаётся
известным набором прошлых опытов,а не новым независимым holdout.
Подробные результаты и ограничения —в журнале опыта;новые weights и данные
остаются ignored в`runs/arm_exploration/`.

Headless demo отдельно запущен с новым best,`--mass 2 --tilt 120
--initial-angle 135 --target 135 --seconds 4 --output
runs/arm_exploration/stall_audited_continuation/demo_135_tilt120.jsonl`:
200 native v2 telemetry строк,4,0 s,failure false,full RMSE4,713°.
Этот full RMSE включает начальный переходный процесс;tail RMSE2,442°
получен отдельно в assessment,их не смешиваем. Viewer/GLFW не запускался.
Полный gzip-аудит прочитан до конца:114688 переходов;runner/audit/exploration
source snapshots совпали также с текущими файлами. Все свои training,
assessment,analysis,test и demo jobs завершены с exit0.

## Причинное исследование при застое — 2026-11-10

Протокол: [arm-stagnation-exploration.md](arm-stagnation-exploration.md).

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_exploration.py \
    tests/test_arm_reward_curriculum.py tests/test_arm_workload.py
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Целевой запуск: **8 passed in7,06 s**. Полный: **189 passed,1 failed in67,44 s**;
единственная ошибка —sandbox запрещает создание UDP socket в
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
Этот же тест отдельно повторён с тем же resource-prefix вне sandbox:
**1 passed in0,18 s**. Это не единый полный запуск190 passed.
Проверены detector/reset,неизменность native transitions/reward,перенос функций
и RMSprop,равенство PPO forward/evaluate_actions log probabilities при pressure1,
рост variance без сдвига mean,конечные градиенты,реальное PPO-обновление и strict
checkpoint roundtrip с сохранением optimizer state. Эти проверки не устанавливают
качество движения;парное обучение/assessment выполняются отдельно.

Парный пилот завершён:по65536 переходов. Off train13/18,val14/27;7,500°,test4/8;
7,799°;stall train14/18,val17/27;4,891°,test6/8;2,714°. Все deterministic,
failures0. Best=last в обеих ветвях;при assessment проверено равенство всех
policy tensors/contract/timestep,результаты last повторно использованы.
SGD5044/4995 (target-KL активен),время475,92/482,45 с. Контракты исходной
физики/reward не менялись. Внешний read-only `/proc` probe подтвердил CPU12–15,
nice19 всех6 собственных процессов и summed RSS2,133 GiB между оценками.

```bash
# Каждая команда с тем же nice/ionice/taskset/OMP/BLAS-prefix выше.
.venv/bin/python3 scripts/train_arm_exploration.py --mode off --root runs/arm_exploration/off
.venv/bin/python3 scripts/train_arm_exploration.py --mode stall --root runs/arm_exploration/stall
.venv/bin/python3 scripts/report_arm_exploration.py --roots runs/arm_exploration/off runs/arm_exploration/stall
```

В standalone head probe100000 samples из сохранённых screenshot-alpha/beta
при pressure1 доли>95% у TRIlong/TRIlat/TRImed43,03/2,06/17,46%;средние сохранены.
Это проверка распределения,не движение. После добавления resume/adaptive stop
в runner целевые проверки повторены:**2 passed in4,88 s**,в том числе перенос
уже156-channel модели без потери tensors/counters. AST4 новыхPython-файлов passed.
Строгий policy module после пилота не изменялся;исходный runner сохранён
в каждом root,а продолжение использует новый runner snapshot.

Завершены ещё две фазы stall:131072(23/27;2,408°,stop`budget_cap`) и32768
(25/27;1,192°,stop`validation_stage_passed`). Initial каждого совпал с last
parent. Вторая фаза использовала`--steps0 --adaptive-stop` и перенесённый
reference/counter;она остановилась по gate,а не по плато. Source module
policy/physics не менялся. Итог от общего parent:229376 новых переходов.

```bash
# Все команды с тем же resource-prefix,последовательно.
.venv/bin/python3 scripts/report_arm_exploration.py \
  --roots runs/arm_exploration/stall_continuation runs/arm_exploration/stall_until_plateau \
  --output runs/arm_exploration/continuation_comparison.json
.venv/bin/python3 runs/arm_exploration/diagnose_final.py
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_exploration/stall_until_plateau/best.zip \
  --mass 2 --tilt 135 --initial-angle 125 --target 125 --seconds 4
.venv/bin/python3 scripts/demo_arm_preacher.py --seconds .2
```

Все exit0. Final train16/18;1,291°,validation25/27;1,192°,отдельная
проверка6/8;2,666°,physical failures0. Полный18/18 train-gate не пройден,
экономизация не начиналась. Best/last tensors/contract/timestep совпадают
в обеих фазах;assessment last переиспользован. Пробные14 frozen-policy
прогонов(mean / base samples / broad samples) не участвовали в отборе;
все passfalse по строгому критерию,failures0. На130° broad samples уменьшили
tail error11,29→2,38…3,69°,но settled fraction лишь0,235…0,510.
На135° broad error6,24…6,83° против7,01° mean. Это иллюстрация остаточных
режимов,не новый статистический benchmark.

Новый demo checkpoint прошёл4-секундный headless запуск125→125°,mass2,tilt135:
failurefalse,full RMSE3,011°(включает переходный процесс). Старый default controller
загружен и прошёл0,2-секундный smoke безfailure;это не проверка точности движения.
Native GLFW/view/input здесь не запускались. Demo поддерживает строгие
exploration/reward loaders и явные initial/target;старые defaults сохранены.

После добавления переноса plateau-состояния целевые тесты:**3 passed in5,88 s**;
проверка защищает accumulated reference от подмены любым малым новым best.
После прогонов runner дополнен сохранением block counter до выхода по gate
и восстановлением счётчика старых gate-summary по history:это исправление
остановки будущих продолжений,не изменение выполненных policy/rollouts.
Финальный повтор целевого файла:**3 passed in4,99 s**. AST5 новых/изменённых
Python-файлов passed;для всех4 roots подтверждены завершённый status,SHA best
checkpoint,неизменный exploration source и соответствие runner snapshot его
записанному SHA. `git diff --check` без ошибок. Все собственные training,
assessment,probe и headless sessions завершились exit0;обучения в фоне не оставлено.

## Выходная Beta-head на проблемных состояниях — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/problem_poses/inspect_output_head.py
```

Exit 0. Три screenshot-состояния воспроизведены; конечные углы совпали с
manifest с допуском1e−8°. Прочитаны raw logits,alpha,beta,mean,STD и производные
среднего по logits;по100000 Beta samples/состояние с seed0. Выход
`Linear(128,12)→Softplus+0.05→Beta`,deterministic mean;скрытые функции SiLU.
У трёх разгибателей при q142,48° alpha22,023/12,229/24,274,
beta5,193/19,166/10,974:floor0,05 не достигнут. P(u>0,95) соответственно
0,0064332/4,9446e−18/5,4959e−7 при фиксированном состоянии.
Хвосты добавлены отдельным проходом по сохранённым параметрам без повторной
симуляции:96-node Gauss–Legendre, независимая сверка192 nodes для всех36
интегралов (18 мышечных распределений×2 порога),max relative difference
8,01e−13,exit0. Script затем дополнен этим же расчётом для повторяемости.
Исходные данные —ignored `runs/problem_poses/output_head.json`.
Это диагностика выходов,не история нахождения действий во время PPO.
Код policy/физики и веса не изменялись;новое обучение/pytest не запускались.

## Эвристика из идентичных проваленных состояний — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/problem_poses/same_state_heuristic.py
```

Exit 0. Три learned-прогона воспроизведены до 4 с, затем команды заменены
эвристикой на 2 с без вмешательства в физическое состояние/задержки. Изменён
только горизонт truncation 4→6 с при reset; на 4 с углы, скорости, активации,
силы, плечи сил, относительные длины волокон и capacity совпали с исходными
кадрами с абсолютным допуском 1e−10. Первое попадание в ±1° от исходной цели
через 0,64/0,70/0,94 с; конечные углы 124,973/119,971/29,923°, failures 0/3.
Это времена пересечения полосы, не критерий времени установления.

В отдельной диагностике копии мышц каждой исходной позы интегрированы 300 мс
при фиксированной общей длине с неизменной первой командой сети/эвристики.
Это не native-движение руки и не прогноз движущегося сустава. SHA исходных
q/qvel/observation/полных muscle state vectors до и после проб совпал.
При 142,48° net muscle torque сети/эвристики −6,543/−9,585 Н·м; при 20,52°
+7,466/+8,645 Н·м. В последней позе эвристика запрашивает BRA 42,23% вместо
29,92% сети, при немного меньших командах бицепсу. Native endpoint-моменты
антагонистов на исходных кадрах: 0,047/0,037/0,124 Н·м по модулю.
Данные и код остаются в ignored `runs/problem_poses/`; таблицы в галерее.
Обучение и код физики/контроллеров не менялись, pytest заново не запускался.

## Силы и механические рычаги на проблемных снимках — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/problem_poses/inspect_forces.py
```

Exit 0. Повторены три пары четырёхсекундных прогонов: конечные углы
совпали с manifest снимков с точностью 1e−8°, активации — с абсолютным
допуском 1e−10. На каждом шаге сохранены шесть сил сухожилий, плечи сил,
моменты, активации, bias/constraint/passive-limit и состояние контакта.
Артефакт — ignored `runs/problem_poses/muscle_forces.json`; таблицы добавлены
в галерею. При цели 125° TRIlong сети даёт 555,92 Н × 4,61 мм = 2,57 Н·м,
эвристики — 330,48 Н × 8,72 мм = 2,88 Н·м: сравнение активаций разных поз
не отражает сравнение моментов. В старом E8 при цели 30° подтверждена
поддержка пассивного ограничителя 1,224 Н·м в ошибочной позе 20,52°.
Код симуляции, policy и условия не менялись; новых обучений не проводилось.

## Скриншоты проблемных положений — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env MUJOCO_GL=egl \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/problem_poses/capture.py
```

Exit0. Сохранены и визуально просмотрены7 PNG1440×1080:три пары policy/heuristic
и дополнительный кадр контактных оболочек. Снимки на4-й секунде реальных
deterministic-прогонов с2 кг. Два примера —selected final position-only,
третий —E8 (это явно подписано). Наклон/условия/камера совпадают внутри пары;
camera fit уточнён для целевой/провальной позы на private render model/data.
Первый общий-ROM render тоже завершился exit0,затем заменён более читаемым fit.

Пары q policy/heuristic:target125°,tilt135° —142,476/125,015°;
130→120°,tilt120° —142,437/120,010°;
target30°,tilt45° —20,519/29,988° (E8).
Для каждого кадра SHA integration-state MuJoCo,полных muscle states,
observations и telemetry до/после рендера совпал. Это не тест GLFW-окна/ввода.
Core physics/viewer не изменялись;новые pytest для получения снимков не нужны.
PNG headers/dimensions,завершение manifest и source SHA проверены отдельным
stdlib-скриптом. Полные условия/идентичности policy —в `runs/problem_poses/manifest.json`,
галерея —`runs/problem_poses/README.md`. Все снимки и их source остаются в ignored runs/.

## Завершение поэтапной награды и активации эвристики — 2026-11-10

После paired65536-transition пилотов position-only продолжена adaptive-фазой
из last. Initial validation побитово равна parent last; stopping initial-check
не считается учебным прогрессом. После229376 переходов/17549 SGD фаза
завершилась exit0 по`validation_plateau_two_blocks`,best/last13/27;7,97351°.
Все training/evaluation выполнялись последовательно,nice19,CPU12–15,
ionice idle,Torch/BLAS1. При освобождении evaluation-пула проверены6 собственных
процессов и summed RSS2,131 GiB между проверками;affinity/nice сохранены.

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/evaluate_arm_reward_curriculum.py \
  --roots runs/arm_reward_curriculum/native runs/arm_reward_curriculum/position_only \
    runs/arm_reward_curriculum/position_continuation --workers 2 --include-test
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/arm_reward_curriculum/contact_escape_source.py
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/audit_arm_reward_rollout.py \
  --controllers runs/arm_reward_curriculum/native/best.zip \
    runs/arm_reward_curriculum/position_only/best.zip \
    runs/arm_reward_curriculum/position_continuation/best.zip \
  --output runs/arm_reward_curriculum/reward_rollout_1p5kg.json --angle 125 --tilt 135 --mass 1.5
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/probe_arm_heuristic_activation.py
```

Все exit0. Train/test native10/18 и2/8;position-only pilot10/18 и2/8;
после продолжения13/18 и4/8. Test не использовался для выбора checkpoint
или продолжительности обучения;physical failures0. Схемы/контракты checkpoint
проверены loader,outputs сохранены в ignored roots. Экономизация не запускалась.
Escape-проба:три одинаковых состояния на2 с подтверждены SHA256;из142,45°
эвристика пересекла125° через0,68 с,full extensors —через0,52 с,learned не вышла.
Моментные значения относятся к endpoint,не среднему по20-ms интервалу.
Проба эвристики прошла52/52 известных провальных условий сетей;выходы
возбуждения и активации не смешивались. Максимальный sampled-пик бицепса59,67%,
трицепса≈100%;tail-max30,30% и64,35% соответственно.
Попытка построить необязательную Matplotlib-фигуру завершилась
`ModuleNotFoundError`:библиотеки нет в venv. Зависимости не устанавливались,
результаты представлены таблицами/JSON. Новых регрессионных прогонов после
изменения только runner/диагностик не добавляли;проверки reward/serialization ниже.
Финальные AST-проверки7 изменённых/новых Python-файлов прошли;для всех3
выбранных policy подтверждены SHA checkpoint,pinned workload/reward source
и сохранённого runner snapshot. `git diff --check` без ошибок.

## Поэтапная награда руки — 2026-11-09

План: [arm-reward-curriculum.md](arm-reward-curriculum.md).

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_reward_curriculum.py tests/test_arm_workload.py
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Первая команда:6 passed in5,00 s. Полный запуск:187 passed,1 failed in67,88 s;
единственный failure — запрет создания UDP-сокета sandbox в
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
Повтор только этого теста вне sandbox:1 passed in0,19 s. Это два запуска,
не единый прогон188 passed. `git diff --check` без ошибок.
Pinned SHA `arm_workload.py` совпал с контрактом родителя E10.
Новые контракт/loader/reward не делают старые checkpoint совместимыми молча.
Training-результаты записываются отдельно после фактического завершения.

## Разбор провалов по ориентации руки — 2026-11-09

Локальной `.venv/bin/python3` выполнена агрегация сохранённых `best_validation`
и `best_test` E8/E10:144 строки на модель,12 на каждый наклон. Проверены размеры
групп и48/48 pass при0,75 kg у обеих моделей. Статические моменты восстановлены
из `runs/arm_workload_audit/audit.json` через `C+A*cos(tilt)+B*sin(tilt)`;
assert остатка<1e−12 Nm выполнен для всех использованных поз. Exit0;
сводка `runs/arm_workload/angle_analysis.json`,описание E13 в журнале.
Новых симуляций/обучения не было. Менялись только документы; pytest не запускался.

Для E14 той же `.venv/bin/python3` прочитаны tail-активации E8/E10 и временные
ряды `hold_joint/preload_probe_2kg.json`; exit0. Числа в таблице — средние
трёх сгибателей/трёх разгибателей, не силы и не проценты запаса момента.

Для E15 stdlib-скриптом `.venv/bin/python3` сверены сохранённые reward terms,
суммы tail-наград и аналитический пример position/velocity; exit0. Assert
подтвердил более высокую tail-награду heuristic и разность excitation-cost
меньше1e−5 до multiplier. Использована формула с `1-exp(-1)` из
`arm_precision.py`. Результат:`runs/arm_workload/reward_balance_analysis.json`.
Физика,награда и policy не изменялись; новых training/evaluation прогонов нет.

## Ограничение фонового обучения на ноутбуке — 2026-11-09

По просьбе владельца оставлен один основной опыт `hold_joint`. Для его дерева
из 10 процессов проверены affinity CPU 12–15 и nice 19; существующие потоки
обработаны через `/proc/PID/task`, I/O приоритет установлен `ionice -c 3`.
Использованы `os.sched_setaffinity`, `os.setpriority`, затем проверены значения
через `/proc`, `ps` и `os.sched_getaffinity`. Другие пользовательские процессы
не изменялись.

Вспомогательный `fatigue_refine` завершён SIGTERM вместе с дочерними процессами
после сохранённой validation на 16384 новых шагах; exit 143 ожидаем для этой
остановки. Основной процесс продолжает работу, физика/learning rate не менялись.
`free -m`: available RAM 2179 → 5493 MiB; swap остаётся занят, принудительной
очистки не было. Повторный `ps` подтвердил отсутствие вспомогательных Python
процессов. Новых training/test/GUI запусков для этой настройки не потребовалось.

## Разные нагрузки/ориентации и затраты — 2026-11-09

План/журнал: [arm-load-orientation-efficiency.md](arm-load-orientation-efficiency.md).

Последовательные проверки после ограничения нагрузки:

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/probe_arm_workload_exploration.py \
  --controller runs/arm_workload/hold_joint/best.zip \
  --output runs/arm_workload/hold_joint/exploration_probe.json
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/evaluate_arm_efficiency.py \
  --roots runs/arm_workload/fatigue_control runs/arm_workload/fatigue_03 --workers 2
```

Обе exit0. Основное обучение временно SIGSTOP и возобновлено через SIGCONT
в`finally` без reset/RNG restart; snapshot пробы — SHA`f347eef47e27…`,
best после393216 дополнительных transitions. Детерминированная probe-wrapper
побитово воспроизвела6 сохранённых validation-строк. Всего24 эпизода:
deterministic2/6,stochastic0/18; physical failures0. В худших двух положениях
sampled-команды не исправили~18° ошибку; в остальных выросла RMS скорости.
Шум/mean — частичное отличие, а не установленная причина всего провала.

Baseline E8 завершилась по`validation_plateau_two_blocks`:458752 дополнительных
transitions,35735 SGD,best2,240°;56/72,last2,498°;50/72,failures0.
Проба`probe_arm_workload_preload.py --angle 125 --tilt 135 --mass 2`
на этом best: learned cold/equilibrium17,907°/17,912°,
heuristic0,01389°/0,01550°. Reset-preload сохранилq/qvel/time и дал
статический баланс−9,271183 Nm приaext0,442807; learned сразу снижаетu до0,3007.
Это диагностические reset-условия, не помощь policy во время обучения.

Перед E10 повторено`python3 -m pytest -q tests/test_arm_workload.py` в проектной
venv с nice19/CPU12–15/одним BLAS потоком: **4 passed in3,74 s**.
Runner E10 с`--hold-targets 30 60 90 120 135 --hold-start-offsets 0 10`
создал9 учебных пар/324 комбинации, initial validation72 побитово равна best
родителя E8. Новая training-фаза ещё не является успешной motor policy;
actual runner source/spec/parent SHA сохранены в её root.

E10 затем завершилась exit0 по`validation_plateau_two_blocks`:131072 новых
transitions/10240 SGD,best65536 —2,098°;57/72,last2,214°;55/72,
failures0. Проверки не меняли PPO,наград,наблюдений или исходной механики.

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/probe_arm_workload_coverage.py \
  --controllers runs/arm_workload/hold_joint/best.zip \
  runs/arm_workload/hold_joint_corrective/best.zip \
  --output runs/arm_workload/coverage_probe.json --workers 2
```

Exit0.12 predefined **train**-условий:hold120/135°×tilt120/150°×0,5/1/2 kg,
capacity1,4 s. Принадлежность каждой ячейки training-spec проверена.
E8/E10:5/12;7,118° и6/12;6,843°. Native heuristic:12/12;0,01298°.
Physical failures0. Провал есть на самих учебных условиях,а не только между
углами validation. После двух плато совместное обучение остановлено;
вся последующая evaluation использует уже выбранные frozen snapshots.

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/evaluate_arm_workload.py \
  --roots runs/arm_workload/hold_joint runs/arm_workload/hold_joint_corrective \
  --kind hold_joint --workers 4
```

Exit0. Отдельный заранее определённый test72 —holds30/60/90/120°,
6 промежуточных tilt,массы0,75/1,5/2 kg,capacity1. Обе selection frozen до test;
strict replay best/last побитово равен сохранённой validation у обеих моделей.
E8 initial/best/last:5,634°;25/72 /2,650°;54/72 /2,878°;51/72.
E10 initial/best/last:2,650°;54/72 /2,518°;52/72 /2,640°;53/72.
Все432 test-эпизода без physical failure. Выбор checkpoint по test не менялся.
При более низкой средней ошибке E10 best прошла меньше удержаний,чем E8 best;
универсальное управление разными грузами/ориентациями не получено.

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_workload/fatigue_03/matched_efficiency.zip \
  --mass 2 --tilt 30 --seconds 16 --scripted \
  --output runs/arm_workload/fatigue_03/demo_2kg.jsonl
```

Exit0,failure false,full-transition RMSE20,596° с изменениями целей.
Телеметрия проверена:800 последовательных v2-кадров,один episode,
simulation time0,02→16,00 s. Это headless-проверка загрузчика/непрерывности,
а не новая оценка GUI и не ошибка установившегося удержания.
`scripts/report_arm_workload.py --plot` с доступным локальным Matplotlib
завершился exit0; сводка/PNG/SVG обновлены после финальных evaluation.
Фигура из собственных агрегированных метрик сохранена как
`docs/images/arm-workload-validation.svg`; геометрия/веса/rollouts в неё не включены.
`py_compile` пяти изменённых training/evaluation/probe scripts и`git diff --check`
завершились exit0. Физика,шаги,добавленные155 входов и checkpoint-source hash
`arm_workload.py` за это продолжение не менялись; новых зависимостей не установлено.

Efficiency: выбор обеих моделей frozen до test, одинаковые selector/parent/
PPO/budget/validation; strict replay совпал у обеих. Test control2,008°;25/33,
cost1,831°;26/33; mean active fraction−4,26%,mean a²−19,30%.
Четыре20-s holds обе4/4:0,636/0,709°,active fraction−1,06%.
Maximum per-muscle capacity loss0,062207→0,047442,но mean net-loss всех мышц
снизилась только на1,25%,а coactivation выросла.10%-gate active fraction
не достигнут. Полные числа/ограничения сравнения — в журнале E7.

Исходное состояние сохранено коммитом `8ea11f9`. Старые physics/observations/
policy contracts не менялись; новая среда/155-channel checkpoint отдельные.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_workload.py
taskset -c 12 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/audit_arm_workload.py
```

Targeted: **4 passed in2,76 s**. Проверены точные native transitions при30/210°,
1/2 kg, периодичность+360°, сохранение dynamics при новой cost и перенос
старой функции/RMSprop в155 inputs с нулевыми новыми колонками, strict reload.
Full suite: **185 passed,1 failed,6 warnings in190,44 s** при параллельном
аудите/пробных процессах. Единственный failed — sandbox запрещает UDP socket.
Повтор вне sandbox: **1 passed in1,14 s**. Все186 проверок выполнены;
это не один полный186-pass запуск. Пакеты не менялись.

Аудит exit0: масса подвижной руки без груза1,783386 kg; humerus1,99757 kg
закреплён. Из672 статических условий2 недостижимы для разгибателей:
135°,2,5 kg,capacity0,7,tilt120/150°. На изученных≤125° и≤2 kg статический
запас есть. Исходная mean tail RMSE шести20-s удержаний1,878°,
zero-extensor intervention18,688°. Это отключение команд без переобучения
сгибателей, не доказательство обязательной коактивации.

Smoke:

```bash
taskset -c 0,2,4,6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/train_arm_workload.py --stage mass \
  --root runs/arm_workload_smoke --fixed-steps 1024 --check-steps 1024 --minimum-steps 32768
```

Exit0,4 среды×256,1024 transitions,80 SGD. Это plumbing, не успешный контроллер.
Initial validation27 условий7,819692°;10/27, after7,901573°;10/27, failures0.
Первые66k-опыты используют параллельную evaluation; smoke был с serial evaluation.
Гиперпараметры, hashes parent/runner, версии, reset/sampling schedule и spec
сохраняются в metadata. Actual runner source архивируется в каталоге опыта.
Веса/rollouts в ignored `runs/arm_workload*`.

Выполнены:

```bash
taskset -c 0,2,4,6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/train_arm_workload.py --stage mass \
  --root runs/arm_workload/mass --minimum-steps 65536
taskset -c 8,10,12,14 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/train_arm_workload.py --stage fixed \
  --root runs/arm_workload/fixed_control --fixed-steps 65536
```

Обе initial validation равны smoke:7,819692°;10/27. Mass завершён после98304
по success gate:1,963°;25/27. Fixed-control65536:best6,891°;10/27.
На одинаковых65536 mass1,965°;22/27 против fixed last7,094°;9/27.
После freeze strict replay best/last обеих веток совпал побитово;
test33 при0,75/1,5/2,5 kg:mass2,658°;26/33, fixed best9,631°;8/33.
Четыре20-s удержания приcapacity0,85 не пройдены (mass6,624°;0/4).
Команда final evaluation:

```bash
taskset -c 8,10,12,14 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/evaluate_arm_workload.py \
  --roots runs/arm_workload/fixed_control runs/arm_workload/mass --kind mass --long
```

Отдельная ветка `mass_capacity` обучена сcapacity0,7/1,0, прежними массами/
заданиями/reward. После163840 новых transitions validation при0,85:
**0,973°;25/27;failures0**,12800 SGD, `validation_stage_passed`.
Ближние ориентации `hold_near`:147456 новых transitions,1,187°;11/12,
failures0; success gate. Полный круг продолжается. Первоначальный процесс
`hold_circle` завершился внешним SIGTERM/143; причина неизвестна. Последний
checkpoint131072 новых transitions строго загружен в `hold_circle_resume`;
weights/moments перенесены, среды/RNG перезапущены явно.

Диагностика худшего125°/tilt135° на промежуточном circle checkpoint65536:
`scripts/probe_arm_workload_preload.py`, exit0. Cold/preloaded learned дают
17,68667°/17,68670°, heuristic0,00899°/0,00687°. Проверены неизменностьq/qvel/
time при reset-preload и статический баланс−6,007326 Nm. Это диагностическое
начальное состояние, не изменение runtime-динамики или помощь обучению.

Offscreen `MUJOCO_GL=egl`: фактически отрисованы и просмотрены PNG при
tilt30/120/210/300°,75° elbow,1 kg после1 s heuristic. Камера охватывает
кости/груз/мышцы и сохраняет отдельные цветовые шкалы; изображения в ignored
`runs/arm_workload/render_review/`. Это проверка визуализации ориентаций,
не проверка новой PPO-policy или клавиатурного GUI.
Headless CLI `scripts/demo_arm_preacher.py --controller runs/arm_workload/mass/best.zip --mass 2 --tilt 30 --seconds 16 --scripted`:
exit0,16 s без failures/reset, telemetry800 кадров. Full-transition RMSE21,548°
включает четыре смены цели и не заменяет tail-метрики.
Текущая сводка:
`.venv/bin/python3 scripts/report_arm_workload.py`.

Продолжение E4 final evaluation выполнено с`--roots runs/arm_workload/mass_capacity
--kind mass --long --workers 1`: exit0,strict validation replay best/last
совпал с training evaluation четырёх workers. Общий fresh mass-test:
1,782°;26/33;failures0. Четыре20-s удержания приcapacity0,85:
**0,860°;4/4**,full-episode RMSE0,343/0,638/1,921/1,205°,
установление0,56/0,66/0,40/0,30 s. Максимальная фактическая потеря capacity
0,05673 у BICshort; physiological calibration этим не подтверждена.

Тот же scripted CLI демо с`--controller runs/arm_workload/mass_capacity/best.zip`
и`--mass 2 --tilt 30 --seconds 16 --scripted` завершился exit0 без failure.
Телеметрия`mass_capacity/demo_2kg.jsonl`:800 кадров, единственный episode0,
время0,02→16,00 s, последнее положение46,24° при цели45°.
Full-transition RMSE20,495° включает смены цели и не является ошибкой удержания.
Нового GUI smoke для этой policy не запускали.

Полный круг E5 вышел на плато: первая фаза131072 сохранённых transitions,
продолжение196608;best2,062°;20/24. Уточнение только LR3e−5→1e−5 из этого
best,32768 transitions/2560 SGD,241,35 s:1,866°;22/24;failures0.
Прошёл practical validation-gate, но125°/tilt135° остаётся с17,356° ошибки.
Не смешивать этот критерий с успешностью каждого угла.

E6: обе парные ветки2×512 завершены после65536. Initial policy/optimizer/
pytorch tensor archives совпали побайтово. Control4987 SGD,1526,86 s;
activation²-cost5066 SGD,1505,67 s. Efficiency-best со штрафом остался initial;
снижение затрат без потери accuracy/pass не установлено. Tracking-best
1,673°;25/27,mean a²0,030824 (initial0,030475);last2,315°;22/27.
Код runner при E6 архивирован до более поздней смены efficiency-selection.

```bash
taskset -c 1,3,5,7 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/audit_arm_workload.py --effort-reference
```

Exit0: native heuristic на validation27 даёт0,232°;27/27,a²0,009137,
active fraction0,060359; на20-s holds0,00479°;4/4,a²0,010383,
active fraction0,057652. Это reference, не доказанный optimum.

Postprocessing compile/diff checks прошли. Для evaluator проверено совпадение
полного uncompressed ZIP+sidecar содержимого best/last E4 иinitial/energy-best E6
(исключены только ZIP timestamps и внешняя SHA). Новая версия переиспользует
evaluation только для таких идентичных архивов и одинакового списка условий;
файловая SHA/metadata и strict replay результата по-прежнему проверяются.
Reporter больше не импортирует training/Torch ради чтения JSON. Кривые
группируются по точному validation-набору; по осиX — lifetime transitions,
чтобы последовательные curriculum-фазы не выглядели запуском с одного parent.

## Интерактивное PPO-демо руки — 2026-11-09

[Запуск и клавиши](arm-interactive-demo.md). Launcher `scripts/demo_arm.sh`
выбирает tested Python и прежний лучший none-controller
`runs/arm_continuation/best.zip`; физика/observations/reward/веса не менялись.
В этом позиционном viewer trigger фиксирован1, release/trigger keys выключены;
generic viewer в остальных режимах сохраняет их. Ручные цели не перезаписываются
автоматическим сценарием, если явно не указан `--scripted`.

```bash
.venv/bin/python3 -m pytest -q tests/test_demo.py tests/test_vertical_viewer.py
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  bash scripts/demo_arm.sh --seconds 3
.venv/bin/python3 -m py_compile src/myo/demo.py scripts/demo_arm_preacher.py
bash -n scripts/demo_arm.sh
git diff --check
```

Targeted: **18 passed in0,86 s**. Старый keyboard-сценарий расширен fixed-trigger
вариантом; регрессия ожидания native cleanup вертикального viewer дополнена
рукой. Проверяются сохранение реальной физики при GUI-edits и блокирование
`0` только в fixed-trigger режиме. Новых dynamics/schema тестов не добавлялось.
Full suite: **181 passed,1 failed,6 warnings in63,70 s**. Единственный failed —
создание UDP-сокета, запрещённое sandbox. Повтор этого теста вне sandbox:
**1 passed in0,14 s**. Все182 проверки выполнены, это не один182-pass запуск.
Compile, shell syntax и diff-check: exit0.

На реальном X11 desktop `:1` проверены окно, отрисовка и программное закрытие
через3 simulated seconds. Из sandbox X11 недоступен; GUI smoke выполнялся
вне sandbox. Первый запуск выявил зависание после public passive-handle close;
его тестовый процесс завершён и заменён исправленным запуском. Исправление:
как в `VerticalViewer`, собственный render-thread вокруг pinned MuJoCo3.17
`_launch_internal`, ожидание `join()` до освобождения model/data и завершения
GLFW. **Повторный GUI smoke exit0**, без зависания и physical failure.

Отдельный inline прогон через настоящий `DemoViewer.poll()` с очередью
клавиш↑/↓ и фиксированным trigger выполнил75→20→105→45° по200 шагов.
Команды`0/-/=` не изменили trigger1. Во всех800 шагах запрошенная цель
оставалась ручной, **16 s без reset/failure**, с родной динамикой задержки
и series elasticity. Tail RMSE: **0,527/1,496/2,745/0,101°**.
Результат — ignored `runs/interactive_arm_demo/controls.json`.

Через `MUJOCO_GL=egl`, существующие временные PIL dependencies
(`PYTHONPATH=/tmp/myo-supervised-plot-deps`) и `myo.demo.render_frame`
сняты реальные конечные позы каждого участка,1280×960:
`runs/interactive_arm_demo/goal_{75,20,105,45}.png`. Кадры75° и105° просмотрены:
кости, отдельные объёмы брюшек/сухожилий, нагрузка1 kg, числовые сигналы,
цветовые шкалы и правильная fixed-trigger подсказка видны, текст не перекрывается.
Это процедурное изображение, не UE/Flesh/skin. Физические клавиатурные события
на X11 не инжектировались: управление проверено на callback-очереди и real env.

## PPO с absent/old20/new60 признаками — 2026-11-09

Протокол: [arm-anticipation-ppo.md](arm-anticipation-ppo.md).
Новый policy/extractor и strict loader вынесены в отдельный модуль;
source-pinned `arm_precision.py`, `arm_learning.py`, `arm_anticipation.py`
и физика не менялись. Демо научилось строго загружать новый тип policy.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_feature_comparison.py
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 -m py_compile src/myo/arm_feature_comparison.py \
  scripts/compare_arm_anticipation_ppo.py scripts/report_arm_anticipation_ppo.py \
  scripts/demo_arm_preacher.py
git diff --check
```

Новый regression: **3 passed in3,38 s**, проверены сохранение mean/value и
RMSprop moments при подключении предиктора, неизменность frozen-весов при
изменении private-весов после PPO, roundtrip и запрет подмены frozen encoder.
Полный suite: **179 passed,1 failed,6 warnings in60,02 s**.
Единственный failed — создание UDP-сокета в sandbox: `PermissionError`.
Этот тест повторён отдельно вне sandbox: **1 passed in0,23 s**.
Таким образом, выполнены все180 проверок; это не один полный180-pass запуск.
Compile/diff — exit0.

Завершены три headless CPU-ветки на ядрах0/2/4 с одним Torch/BLAS потоком,
общим родителем212992, LR3e−5, по65536 новых переходов.
Все три начальные validation совпали точно: **1,3147004645660703°;9/9**.
Test не использовался для выбора; все initial/best/last hashes совместно
зафиксированы в `frozen_selection.json` до открытия test.

Фактические train-команды (exit0):

```bash
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_anticipation_ppo.py train --kind none
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_anticipation_ppo.py train --kind old20
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_anticipation_ppo.py train --kind new60
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_anticipation_ppo.py evaluate
```

Всего196608 новых переходов; `fixed_equal_budget`, не плато.
Trainable parameters172941 во всех ветках; frozen parameters55700/55700/73748.
SGD5000/4996/5043, у каждой2/64 KL-stop; wall с validation792,98/809,80/811,83 s.
Best validation: none1,148°;9/9, old20 1,196°;9/9, new60 initial1,315°;9/9.
Last validation:1,148°;9/9,1,202°;8/9,1,632°;8/9.
Строгие загрузки и точный replay best/last validation прошли, frozen digest
неизменен. Вся none validation-история и SGD точно воспроизвели прежний
none_3e5 запуск. Общие начальные trainable weights и полные RMSprop states
трёх веток дополнительно сравнены по именам параметров: равны.

Best test: none**2,264°;8/11**, old20**2,125°;9/11**, new60**1,940°;10/11**,
но последний — initial с нулевым readout предиктора, а не выученная польза.
Last test: **2,264°;8/11 /2,144°;8/11 /2,709°;7/11**.
Все без physical failures. New60-last не прошёл удержания120/130/15°
и подъём60→125°, то есть4/5 движений; none/old20-best проходят5/5.
Прежний демо-controller не заменён, GUI не открывался.

Артефакты/веса/rollouts в ignored `runs/arm_anticipation_ppo/`.

После выбора выполнены (exit0):

```bash
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_anticipation_ppo.py --plot
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_anticipation_ppo/new60/last.zip --seconds 16 --scripted \
  --output runs/arm_anticipation_ppo/new60/demo.jsonl
```

Прежние временные matplotlib dependencies; пакеты проекта не менялись.
График просмотрен; после уточнения легенды new60-best как initial/zero readout
функция `plot` отдельно выполнена повторно, без повторного расчёта диагностики.
На5400 train-only наблюдениях new60-last h→mean меняет excitation в среднем
на0,00050; validation1,632°;8/9→1,791°;8/9, h→zero1,856°;7/9.
Old20-best mean-ablation1,196→1,286° при сохранённых9/9.
Замороженные признаки используются с небольшим эффектом, но это не означает
превосходства над исходным parent или none-контролем.

Все три selected-best исполнили16 s с75→20→105→45° без reset/failure.
Настоящий CLI new60-last также исполнил16 s без failure;800 кадров v2,
один run/episode, sequence0…799, шаг20 ms, physics1 ms и время непрерывны.
Tail ошибки0,601/1,081/3,391/0,948°; full RMSE20,900° включает переходы.
Финальный inline-аудит `evaluation_audit.json`: общие initial trainable
weights/full optimizer states, все selection hashes,65536 переходов на ветку,
побитовое совпадение **всей** none validation/SGD истории с прошлым запуском,
непрерывность demo — passed. GUI не проверялся.

## Увеличенный бюджет прямого предиктора60 ms — 2026-11-09

Протокол до запуска: [arm-anticipation60-continuation.md](arm-anticipation60-continuation.md).
Core-модули физики, наблюдений, reward и checkpoint schema не менялись.
Новый runner использует прежний save/load с provenance продолжения.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_anticipation_resume.py tests/test_arm_anticipation.py
.venv/bin/python3 -m py_compile scripts/continue_arm_anticipation.py scripts/compare_anticipation_budgets.py
git diff --check
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/continue_arm_anticipation.py
```

Тесты: **5 passed in2,04 s**, включая конкретную регрессию resume:
исходный и восстановленный Torch RNG, minibatch draws, полные RMSprop moments
и веса после следующего update совпали точно. Compile/diff: exit0.
Полный suite заново не запускался: формат/core не менялись, предыдущий полный
прогон176 проверок описан ниже.

Запущено продолжение150000→максимум450000, LR1e−4. Данные/normalization/sampling
те же; референс progress восстановлен из прежней validation-истории.
Завершено с exit0: **300000 дополнительных updates**, общий номер450000,
best**448000**. Продолжение с validation574,43 s CPU.
Остановка `maximum_updates`, не плато: последнее значимое улучшение448000.
Train balanced MSE на фиксированных8192 окнах0,023055→0,005690,
full validation balanced MSE0,027753→0,009601, уменьшение65,4%.

После фиксации hash и строгого replay validation выполнены:

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_anticipation.py \
  --root runs/arm_anticipation60_extended --diagnostics --plot
.venv/bin/python3 scripts/compare_anticipation_budgets.py
```

Обе команды exit0, график просмотрен. Использованы прежние временные
matplotlib dependencies, пакеты проекта не менялись.
Test на тех же28710 окнах: угол**0,1559→0,1009°**, скорость**3,441→2,229°/s**;
старый×3 по-прежнему0,1800°/3,999°/s. Повторный direct150k точно воспроизвёл
все старые test-метрики, включая отдельные источники и20 каналов.

В22 новых deterministic policy-эпизодах на неизменённых11 TEST_CASES и
двух прежних controllers: none q/v0,2080°/5,597°/s→**0,0910°/3,081°/s**,
frozen0,1827°/5,708°/s→**0,0699°/2,752°/s**. Identities controllers и
persistence-метрики совпали точно с исходным опытом.
В16 парах команд ошибка контраста q/v0,1137°/9,072°/s→0,0666°/6,353°/s;
старый×3 всё ещё точнее по эффекту скорости3,367°/s.
Нативные исходы/33 входа/команды32 ветвей совпали с исходными записями побитово.

Финальный inline-аудит сохранён в `evaluation_audit.json`: initial parameters
и полный RMSprop state/paramgroups совпали с родителем; mean/STD совпали
с train-only пересчётом; selected hash, минимум/replay validation и
parent/dataset hashes проверены. Optimizer step counters совпали:
initial150000, best448000, last450000. Нормировки, данные и LR не менялись.
Проверенные версии: torch2.15.0+cpu, stable-baselines3 2.9.2,
MuJoCo3.17.0, NumPy2.5.4.

Артефакты ignored: `runs/arm_anticipation60_extended/`.
Новые test/probe/counterfactual labels не использовались в train или выборе best.
PPO с новым encoder не обучался, demo controllers не изменены.

## Прямой предиктор ощущений60 ms — 2026-11-09

Протокол: [arm-anticipation60.md](arm-anticipation60.md).
Новые standalone predictor/trainer/report; core физики и PPO не менялись.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_anticipation.py
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 -m py_compile src/myo/arm_anticipation.py src/myo/train_arm_anticipation.py scripts/report_arm_anticipation.py
git diff --check
```

Новые тесты: **4 passed in2,04 s**. Полный pytest в песочнице:
**175 passed,1 failed,6 warnings in45,64 s**. Единственный failure —
`PermissionError` создания localhost UDP-сокета в старом telemetry-тесте.
Повтор именно этого теста вне сетевой песочницы: **1 passed in0,20 s**.
Таким образом выполнены все176 проверок; полный suite целиком вне песочницы
не перезапускался. Compile/diff: exit0.

Обучение запущено локально, без новых зависимостей:

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m myo.train_arm_anticipation
```

Данные124200 переходов/621 эпизод дали66726 train-окон,27522 validation-окон.
Label60 —фактический третий следующий кадр, inputs33 только из текущего
состояния и двух FIFO-команд; новая команда подаётся в голову после encoder.
Проверены непрерывность физических каналов/FIFO и3 valid-перехода каждого окна.
Нормировки получены только из train; старые dataset/checkpoints не меняются.
Завершено с exit0: **150000 updates**, best150000, **335,22 s** CPU с validation.
Train/validation balanced MSE на последнем шаге0,02306/0,02775;
validation снизилась с1,55547. Остановка `maximum_updates`, не плато.
Выбранный hash сохранён до test, строгий reload и replay validation совпали.
Test28710 окон: direct q60/v60 **0,1559°/3,441°/s**, прежний one-step×3
**0,1800°/3,999°/s**, persistence2,1650°/20,994°/s.
Активации хуже прежнего ×3: RMSE0,00855–0,00956 против0,00132–0,00417.
Поканальные значения и отношение ошибки к изменениям20/60 ms сохранены в отчёте.

После фиксации best:

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_anticipation.py --diagnostics --plot
```

Exit0, график просмотрен. Использованы прежние временные matplotlib dependencies;
пакеты проекта не менялись. В16 native-состояниях из8 test hold/ramp-эпизодов
выполнены32 ветви с разными текущими командами. Переигранный префикс дал
побитовое совпадение33 входов; input не конструировался из future labels.
Ошибка контраста положения0,1137° против0,2051° у старого ×3; скорости
9,072 против3,367°/s. RMS реального эффекта0,1852°/26,028°/s.
Знак скорости верен во всех16 пробах у обеих моделей; это не проверка всего Jacobian.

Дополнительно собраны22 новых deterministic policy-эпизода без обучения:
11 TEST_CASES у none212992 и frozen_3e5 196608, по2178 forecast-окон.
На none direct q/v0,2080°/5,597°/s против ×3 0,1248°/3,127°/s;
на frozen —0,1827°/5,708°/s против0,0906°/1,947°/s.
Польза нового представления для текущего управления не подтверждена.
Новые probe/counterfactual labels в train не переносились; PPO не запускался.
Финальный inline-аудит (`evaluation_audit.json`) подтвердил побитовое совпадение
mean/STD с пересчётом только train delta60, неизменность выбранного hash и
исходного dataset, минимум validation у best и одинаковые state_dict best/last.

Версии: Python3.12, torch2.15.0+cpu, stable-baselines3 2.9.2, MuJoCo3.17.0,
NumPy2.5.4. Все веса/labels/графики ignored в `runs/arm_anticipation60/`;
прежние checkpoints, core dynamics/observations/reward и demo не менялись.

## Frozen-предиктор и меньший LR — 2026-11-08

Протокол до запуска: [arm-predictor-lower-lr.md](arm-predictor-lower-lr.md).
Четыре продолжения по65536 новых переходов: none/frozen и LR1e−4/3e−5.
Внутри пары один родитель, между парами родители разного уровня обучения.
Core-модули физики/наблюдений/награды/сериализации не менялись.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_predictor_lr.py tests/test_arm_continuation.py tests/test_arm_conditioning.py
.venv/bin/python3 -m py_compile scripts/compare_arm_predictor_lr.py scripts/report_arm_predictor_lr.py
git diff --check
```

**5 passed in4,24 s**. Новый параметризованный тест проверяет сохранение weights
и RMSprop moments при смене LR, schedule/paramgroups, строгую загрузку обоих
форматов и сохранение нового LR при следующем update. В первом запуске два
новых случая выявили отсутствие `set_env` в самом тесте после reload;
после подключения возвращённой среды повторный запуск прошёл полностью.
Compile и diff: exit0. Полный pytest не запускался.

Четыре train-команды из протокола запущены локально на CPU2/4/6/8 с одним
вычислительным потоком каждая. Frozen_3e5 перенесена с медленного CPU8 на CPU0
через `taskset -apc 0 741356` без перезапуска процесса. Бюджет и выбор best не зависят от test.
Все четыре процесса завершились с exit0 и `fixed_equal_budget`: по65536
переходов, всего262144. Стартовые weights/buffers/RMSprop moments внутри
каждой пары побитово одинаковы, кроме LR в paramgroups; physics/predictor
identities совпадают. Это проверено отдельным inline-аудитом initial archives.
На каждом validation-check predictor/head/normalization/gain оставались
побитово неизменными; исходные архивы не менялись.
Проверенные версии: torch2.15.0+cpu, stable-baselines3 2.9.2,
MuJoCo3.17.0, NumPy2.5.4; обучение CPU, по одному потоку.

После завершения обучения выполнены:

```bash
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_predictor_lr.py evaluate
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_predictor_lr.py --plot --diagnostics
```

Обе команды exit0. До test сохранены hashes initial/best/last всех четырёх веток.
Строгие loaders проверили conditioning identity и LR; replay best/last validation
совпал с записанным, rank best совпал с минимумом истории. Тестирование не меняло
выбор моделей. График просмотрен; использованы прежние временные matplotlib
dependencies, пакеты проекта не менялись.

| Ветка | Best validation, °;pass | Best test, °;pass | Last test, °;pass | Новых SGD |
| --- | --- | --- | --- | ---: |
| none_1e4 | 1,315;9/9 | 1,940;10/11 | 3,603;4/11 | 752 |
| none_3e5 | 1,148;9/9 | 2,264;8/11 | 2,264;8/11 | 5000 |
| frozen_1e4 | 4,351;6/9 | 4,483;5/11 | 4,118;3/11 | 3862 |
| frozen_3e5 | 1,635;7/9 | 3,492;5/11 | 3,492;5/11 | 5120 |

Физических failures0. Ниже80 SGD на rollout получили63/64,2/64,25/64,0/64
циклов соответственно. Все пять test-перемещений прошли у обеих none,
три из пяти —у обеих frozen. У none_3e5 потеряны удержания30/130°;
набор провалов frozen общий:15/30/120/130° и движения105→25°,60→125°.
Сравнение относится к одному seed и знакомому test; разные родители не
изолируют причинную пользу предиктора. Frozen_3e5 улучшался на последней
проверке, поэтому бюджетная остановка не объявляется плато.

Для всех четырёх best выполнена следующая команда с соответствующим trial
(CPU0/2/4/6, каждый с OMP/OPENBLAS/MKL=1):

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_predictor_lr/frozen_3e5/best.zip --seconds 16 \
  --output runs/arm_predictor_lr/frozen_3e5/demo_best.jsonl
```

Все четыре exit0, failure false. По800 v2-кадров, один episode, непрерывные
sequence/время20 ms без reset; команды75/20/105/45° по4 s.
Tail RMSE этих четырёх участков у frozen_3e5:0,219/0,309/2,102/2,019°;
у none_3e5:0,081/1,137/2,133/1,482°. GUI не запускался.

Feature-аудит использовал5400 общих исторических train-состояний. У frozen_3e5
h1→mean меняет возбуждения в среднем на0,02613, validation1,635→1,870°,
pass остаётся7/9; h1→zero —1,896°;7/9. Случайная перестановка векторов меняет
возбуждения на0,03737, exact joint KL2,440. Это влияние, но не доказательство
сильной полезности предобучения. Веса и buffers после вмешательств не менялись.
Проверены также два stochastic streams на четырёх фиксированных заданиях:
у frozen_3e5 mean20→75°0,219° против samples1,849/3,388°; зависимости успешного
подъёма исключительно от sampling на этих пробах нет.

Артефакты остаются ignored в `runs/arm_predictor_lr/`. Прежний demo checkpoint
не заменён, код физики/награды и serialized contracts не менялись.

## Продолжение руки с LR0,0001 — 2026-11-08

Протокол и результаты: [arm-low-lr-continuation.md](arm-low-lr-continuation.md).
Core-модули физики, наблюдений, награды и сериализации не менялись.
Полный pytest в этом продолжении не запускался; выполнены два новых behavioral
теста и проверки реального обучения, загрузки и исполнения.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_continuation.py
.venv/bin/python3 -m py_compile scripts/continue_arm_precision.py scripts/report_arm_continuation.py
git diff --check
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/continue_arm_precision.py
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_continuation.py --measure-probes --plot
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_continuation/best.zip --seconds 16 \
  --output runs/arm_continuation/demo_best.jsonl
```

Тесты: **2 passed in2,95 s**. Они проверяют сохранение RNG/физического
эпизода/весов/счётчика optimizer при stochastic-validation и отсутствие ложного
прогресса от специализации на одной цели. Compile и diff: exit0.
Для рисунка использованы ранее установленные временные matplotlib dependencies;
зависимости проекта не менялись. Рисунок просмотрен.

Обучение завершено с exit0, `validation_all_cases_passed`: родитель163840 →
best212992, **49152 новых перехода,1410 SGD**,432,75 s с промежуточными проверками.
Validation **4,233°;3/9 →1,315°;9/9**, equal-goal RMSE4,489→1,552°.
Test после фиксации выбора: **4,002°;4/11 →1,940°;10/11**, failures0.
Все пять test-перемещений прошли; единственный провал —15→15°,5,668°.
Ни один прежний pass не потерян. Это успешная остановка для просмотра,
не свидетельство плато или полного D1.

Отдельной парной проверкой из одного checkpoint установлено точное совпадение
одного `learn(2048)` и двух `learn(1024)` при `reset_num_timesteps=False`:
все tensors policy, RMSprop state/paramgroups, Torch/NumPy RNG и native observation
совпали, счётчик8131. Результат — `runs/arm_continuation/loop_equivalence.json`.
Начальные tensors и полный optimizer state совпали с родителем; исходный архив
не изменён. Строгие reload/replay прошли; best/balanced_best/last имеют одинаковые
обученные параметры. Пробы использовали изолированный RNG и не выбирали модель.
Четыре задания проб пересекаются с историческим test; независимым новым набором
он не является.

Непрерывное headless-демо16 s прошло без failure и reset:800 v2-кадров,20 ms,
цели75/20/105/45° по4 s. Последняя секунда каждого участка имеет RMSE
0,527/1,496/2,744/0,100°; полная RMSE с переходами21,60°.
GUI не запускался. Артефакты остаются ignored в `runs/arm_continuation/`.

## Проверка гипотез о плохом обучении руки — 2026-11-08

Протокол и поэтапные выводы: [arm-hypotheses.md](arm-hypotheses.md).
Core-модули динамики/observations/reward/serialization не менялись. Новый полный
pytest не запускался: добавлены диагностические scripts и runner существующего
PPO; проверены реальные переходы, updates и строгие reload ниже.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_hypotheses.py gradient
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_hypotheses.py concentration
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_hypotheses.py critic
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_exploration_duration.py
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_exploration_duration.py --concentration-multiplier .2 --output runs/arm_hypotheses/exploration_wide.json
```

Все exit0. Gradient31,96 s:5 свежих1024-step rollout/update,80/12/4/17/1
реальных SGD для initial none/none best/gain0,25/raw frozen/vertical best.
Захвачены pre-clip norms actor/critic, необъяснённых обучаемых gradients нет,
веса копий действительно менялись, исходные checkpoints не перезаписывались.
В проверенных updates critic не доминирует>90% нормы; у gain0,25 median share10,3%.

Concentration55,92 s:36 полных4-s эпизодов двух arm policy,3 задания,
k4/16/64,2 streams. Условное среднее Beta сохранено на каждом шаге,
model tensors неизменны. На frozen20→75° сужениеk16 вернуло ошибку≈51,7°;
на опускании и другом подъёме точность, напротив, выросла.

Critic137,44 s:32 независимых12-s stochastic-продолжения4 состояний,
без failures. MC labels без bootstrap; V в начале20→75° ниже12-s MC
примерно на0,49/0,55. Положительный остаток return после12 s≤0,0241.
Дополнительно original native env и deepcopy после stochastic-prefix проверены
на12 одинаковых последовательных действиях: observations/rewards/dones,
q/qvel, активации, delayed excitation, fiber lengths/capacity совпали точно.
Это независимый value-audit, а не доказательство причинного ущерба от critic.

Исследование:12 native+12 wider эпизодов initial-policy, задержки/упругость
сохранены. При исходном шуме20/100/200-ms holds ни одна из4 последовательностей
не подняла руку выше старта. k0,2 с100/200-ms holds иногда дал21–24°, но ни одного
достижения75°. При20-ms draw исходные trajectories совпали с прежним аудитом.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/resume_arm_budget_check.py
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_update_drift.py
```

Оба exit0. Неизменённое продолжение:32768 дополнительных transitions,
153 SGD,232,85 s обучения/validation. Родительские model tensors, полный RMSprop
state, PPO scalars и contract совпали с continuation initial побитово; RNG/среда
перезапущены seed0, это не bitwise resume исторического процесса. Best139264
выбран до test:validation6,448°;4/9, test8,618°;3/11. Подъём20→75° достиг
RMSE0,166°, но ряд верхних целей ухудшился; исходный test7,334°;2/11.
Last test6,775°;2/11 не выбран заново.32/32 новых rollout с KL early stop.
Best/last/initial строго загружены, initial private/optimizer count сохранены,
native best-validation воспроизведена, parent SHA не изменился.

Update drift:3 отдельных настоящих1024-step updates, исходные weights не
перезаписаны. Whole-rollout exact KL после принятого первого шага none139264
**0,08633**, при guard0,045; это допускается штатной SB3-проверкой без rollback.
Для none131072 после12 принятых steps0,06822, gain0,25 после4 steps0,05815.
Сценарии rollout содержали только цели15/35°, query-grid включал все27 train-пар.
Snapshot none139264 с проверенным SHA сохранён только в ignored runs.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/resume_arm_budget_check.py --root runs/arm_hypotheses/lr_1e4_none --learning-rate .0001
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/resume_arm_budget_check.py --root runs/arm_hypotheses/order_none --case-order round_robin
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_update_drift.py --model none_low_lr --output runs/arm_hypotheses/update_drift_lr.json
```

Все exit0. Раздельные контроли LR/порядка заданий завершены из одного none131072:
оба32768 новых transitions,1997/681 SGD,328,91/320,76 s обучения с validation.
Сохранены initial tensors и полный RMSprop moments; scalars/groups отличаются
только заданным LR, у order — только последовательность27 тех же пар.
KL-stop11/32 у LR против29/32 у order и32/32 у неизменённого продолжения.
LR best163840:validation4,233°;3/9,test4,002°;4/11. Order best139264:
validation5,940°;2/9,test5,122°;3/11;last7,871°;2/11. Каждый best выбран
и frozen до собственного test; native validation точно воспроизведена,
parent SHA и strict reload проверены. Новый default не выбирали по test.

Matched low-LR update: exact KL1-го шага0,00458 вместо0,04436 при прежнем LR;
после80 принятых steps0,00564 на rollout и0,02384 на query-grid.
Уменьшился разовый policy drift; гарантии сохранения всех целей нет.

```bash
env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_arm_hypotheses.py
.venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_hypotheses/lr_1e4_none/best.zip --seconds 16 --output runs/arm_hypotheses/lr_1e4_none/demo_best.jsonl
.venv/bin/python3 -m py_compile scripts/check_arm_hypotheses.py scripts/check_arm_exploration_duration.py scripts/check_arm_update_drift.py scripts/resume_arm_budget_check.py scripts/plot_arm_hypotheses.py
git diff --check
```

Все exit0. График `runs/arm_hypotheses/hypotheses.png` осмотрен, SVG рядом.
Headless LR-demo16 s без failure:full RMSE22,641°, tail по75/20/105/45°
3,300/0,345/3,243/1,978°.800 последовательных v2-кадров, один episode,
20-ms timestep без reset; final minimum capacity proxy0,9648. Отдельные test
всё ещё не освоены, release не обучен; GUI не открывался. Все новые weights,
snapshots, rollout и графики остались в ignored runs; Untitled.ipynb не менялся.

## Диагностика переноса PPO со стенда на руку — 2026-11-08

Отчёт: [arm-learning-bottlenecks.md](arm-learning-bottlenecks.md).
Физика, reward, наблюдения, checkpoint contracts и веса не менялись;
новые файлы — только read-only diagnostics и документация. Новое обучение
и дополнительный полный pytest не запускались; прежний результат168 passed
из раздела ниже относится к предыдущему изменению.

```bash
.venv/bin/python3 scripts/audit_arm_learning_bottlenecks.py
.venv/bin/python3 scripts/audit_arm_execution_gap.py
.venv/bin/python3 scripts/audit_arm_vertical_transfer.py
.venv/bin/python3 scripts/audit_arm_learning_bottlenecks.py --output runs/arm_bottlenecks/audit_verified.json
env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/audit_arm_execution_gap.py --plot-only
.venv/bin/python3 -m py_compile scripts/audit_arm_learning_bottlenecks.py scripts/audit_arm_execution_gap.py scripts/audit_arm_vertical_transfer.py
git diff --check
```

Все exit0. Первый audit86,08 s, повтор90,03 s; результаты45 исполнений,
24 ветвей/контролей,63 целевых проб и5 initial vertical эпизодов совпали точно.
Добавленные assert проверяют trigger1/нулевой excess cost, общий q/v в1 s
у21 native/импульсной ветви и telescoping identity приλ1. Совместно с двумя
остальными audits —82 полных arm эпизода,35 vertical и3 коротких arm прохода40 ms,
без failures; повтор первого набора учитывается отдельно. Строгие загрузки,
неизменность model tensors и SHA checkpoints проверены. Все генерации в ignored
`runs/arm_bottlenecks/`; `Untitled.ipynb` не изменён.

Frozen gain0,25 best20→75°: mean tail RMSE53,00°, stochastic14,08–16,26°
в4 диагностических seeds; это разные samples, не новые обучения. Native mean
останавливается около22°;200-ms усиление сгибателей на0,1 после1 s переводит
к84,33° и RMSE9,33°. Из6 стартов20–30° при цели75° итог≈22°, из35/45°≈84,36°.
На других заданиях stochastic также может быть хуже deterministic, успешной
универсальной policy не заявляем. Вертикальные successful checkpoints тоже
имеют mean/sample разрыв, чаще с лучшим mean исполнением на проверенных задачах.

У vertical reset балансирует нагрузку с residual force<1e−8 N; у arm03-start
остаток без constraints−3,02/−5,20/−3,40 Nm на20/75/125°. Новая команда не влияет
на падение в первые40 ms. В offline реконструкции5 реальных последовательностей
закон активации15/50 ms+FIFO40 ms совпал с native activation до6,2e−16;
симметричный15/15-ms фильтр применён только к записи, механика руки не менялась.
У18 парных импульсов Δreturn и ΔGAE положительны; это замороженный critic-probe
на изменённых траекториях, не повтор исторических on-policy advantages.
График `execution_gap.png` осмотрен; SVG сохранён рядом. GUI не открывался.

## Чтение h и глубина после concat — 2026-11-08

Протокол: [arm-predictor-readout-and-depth.md](arm-predictor-readout-and-depth.md).

```bash
.venv/bin/python3 scripts/audit_arm_scale_equivalence.py
.venv/bin/python3 scripts/audit_arm_scale_equivalence.py --output runs/arm_conditioning/scale_equivalence_moments.json
.venv/bin/python3 -m pytest -q tests/test_arm_depth.py tests/test_arm_conditioning.py
taskset -c 8,9 .venv/bin/python3 -m pytest -q
.venv/bin/python3 -m py_compile src/myo/arm_depth.py src/myo/train_arm_depth.py src/myo/train_arm_conditioning.py scripts/report_arm_depth.py scripts/demo_arm_preacher.py scripts/audit_arm_scale_equivalence.py
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_depth train
```

Scale audit exit0: на5400 состояниях `h*0,25` и соответствующий блок weights*4
сохранили prediction20, action parameters12 и V **с max abs difference0,0**.
Проверены initial/best gain1 и gain0,25; сохранённые веса не менялись.
Это проверка функциональной эквивалентности, не успешности обучения readout.
Дополнительный moments audit exit0: RMS вклада h=2,401, centered RMS1,806;
private0,486/0,199. После gain0,25 initial centered ratio≈2,3 вместо≈9,1.
Данные относятся к общему5400-state batch, не к каждому распределению новых PPO.

Целевые: **2 passed,2,76 s**. Полный набор с прежним локальным UDP-тестом:
**168 passed,6 прежних warnings,91,96 s**. Защищены включение новых слоёв в
optimizer, реальные изменения новых actor/critic weights после PPO-update,
неизменность predictor, совпадение общих исходных weights/RNG с двухслойной
веткой, восстановление RMSprop и отказ при несовместимой depth identity.
Compile exit0. Новый PPO завершил **131072 перехода,3662 optimizer steps,
106/128 KL-stop,1350,08 s**, stop maximum_transitions. С контролем совпали
все общие исходные tensors, Torch RNG, predictor/PPO/physical identities.
Изменились только post-concat слои и их depth identity; дополнительных
обучаемых параметров66048, всего PPO238989.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_depth evaluate
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_depth/best.zip --seconds 16 --output runs/arm_depth/demo_best.jsonl
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_depth.py --plot --audit-features
```

Все exit0. Best98304: validation28,066°;1/9 (105→105°), test **33,856°;1/11**
(15→15°). Last test30,865°;2/11 (15→15°,120→120°). Оба test без failures;
best selection зафиксирован до test, predictor encoder/head/normalization frozen
проверены побитово, native validation воспроизведён. Нового best по test нет.
Контроль2×128:10,400°;2/11; увеличение глубины при прежнем PPO не улучшило результат.
Непрерывное демо16 s без failure:full RMSE55,552°,capacity proxy0,9791,
800 последовательных v2-кадров без reset. Проверены timestamps/sequence;
полезного непрерывного движения пока нет. Feature audit на прежних5400 состояниях:
mean-|Δu|0,03103/0,04108 для mean/shuffle h, веса не менялись.
График `runs/arm_depth/depth.png` осмотрен; `.svg`, JSON-таблицы и traces
сохранены рядом. GUI/другие seeds/backends не проверялись.

## Learning rate и масштаб h1 MyoArm — 2026-11-08

Протокол: [arm-ppo-conditioning.md](arm-ppo-conditioning.md).
Старые core-модули с закреплёнными hashes и checkpoints не переписаны.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_conditioning.py
taskset -c 8,9 .venv/bin/python3 -m pytest -q
.venv/bin/python3 -m py_compile src/myo/arm_conditioning.py src/myo/train_arm_conditioning.py scripts/demo_arm_preacher.py
.venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_conditioning/gain_025/initial.zip --seconds 0.2
```

Целевой: **1 passed,2,13 s**. Полный набор, с разрешённым прежним локальным
UDP-тестом: **167 passed,6 прежних warnings,125,73 s** одновременно с тремя
новыми PPO на отдельных CPU. Проверены одинаковые trainable weights,
тождественность gain1 исходной policy, точное применение gain0,25, заморозка
предиктора после PPO-update, сохранение/загрузка масштаба и отказ при расхождении
gain с metadata. Compile exit0. Начальный headless demo0,2 s без failure;
это проверка загрузки/исполнения, не качества управления.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_conditioning train --trial lr_1e4
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_conditioning train --trial lr_3e5
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_conditioning train --trial gain_025
```

Обучение завершено: lr1e−4 **131072 перехода,10227 optimizer steps,1640,1 s**,
1/128 KL-stop; lr3e−5 **65536,5120,965,8 s**,0/64 KL-stop, stop validation
plateau по прежнему критерию; gain0,25 **131072,5829,1624,3 s**,85/128 KL-stop.
Остальные остановлены по бюджету, не по сходимости. Запуски выполнялись
одновременно на отдельных CPU; wall-clock не является чистым CPU-бенчмарком.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_conditioning evaluate
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_conditioning/lr_1e4/best.zip --seconds 16 --output runs/arm_conditioning/lr_1e4/demo_best.jsonl
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_conditioning/lr_3e5/best.zip --seconds 16 --output runs/arm_conditioning/lr_3e5/demo_best.jsonl
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_conditioning/gain_025/best.zip --seconds 16 --output runs/arm_conditioning/gain_025/demo_best.jsonl
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_conditioning.py --plot --audit-features
```

Все exit0. Selections зафиксированы до test, native validation воспроизведён,
проверены strict loading и frozen encoder/head/mean/std, исходные trainable weights
и Torch RNG. Test best: lr1e−4 **32,547°;0/11**, lr3e−5 **56,944°;1/11**
(только15→15°), gain0,25 **10,400°;2/11** (75→20°,25→105°).
Последний вариант улучшил исходный frozen29,643°;0/11, но не baseline без h1
7,334°;2/11. Все непрерывные демо16 s без failure, по800 v2-кадров без reset,
последовательные timestamps/sequence; ошибки52,453/55,944/50,430° соответственно.
Хорошего непрерывного управления пока нет. График `conditioning.png` осмотрен;
JSON-проверки, таблицы по параметрам/сценариям и проверки использования/масштабов
ветвей сохранены в ignored `runs/arm_conditioning/`. Нового test-бенчмарка,
проверки других seeds, GPU или GUI этот опыт не устанавливает.

## Использование признаков предиктора руки — 2026-11-08

```bash
.venv/bin/python3 -m py_compile scripts/audit_arm_predictor_features.py
.venv/bin/python3 scripts/audit_arm_predictor_features.py
```

Оба exit0. Без обучения: 5400 одинаковых состояний, best/last и none-control;
mean/shuffle/zero подмены только h1, raw-входы сохранены. Проверены совпадение
ручной композиции actor/critic с production policy, нулевая реакция none-control,
неизменность weights/buffers/hash. Native validation воспроизведён с atol1e−5°.
54 headless-эпизода (10800 переходов),0 physical failures: best original/mean/zero
11,503/43,359/19,821° и3/0/1 pass; last13,849/9,152/12,131° и0/3/0 pass.
Полный отчёт — [arm-balanced-predictor.md](arm-balanced-predictor.md#проверка-использования-признаков--2026-11-08),
числа/идентичности/результаты по сценариям — ignored
`runs/arm_preacher_balanced/feature_use_audit.json`.
Признаки используются, польза зависит от checkpoint. Test, selection, физика,
reward и checkpoint contracts не менялись; полный pytest для этого отдельного
диагностического скрипта не повторялся.

## Расширенный набор предиктора руки — 2026-11-08

Протокол: [arm-balanced-predictor.md](arm-balanced-predictor.md).
Добавлены независимые capacity/амплитуды, feedback-пробы удержания/движения,
быстрые возмущения и causal sampling по состояниям. Исходные physical/observation/
reward/checkpoint модули и старые weights не менялись.

```bash
taskset -c 4 .venv/bin/python3 -m pytest -q tests/test_arm_balanced.py
taskset -c 6,7 .venv/bin/python3 -m pytest -q
taskset -c 2,4,8 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_balanced collect --workers 3
.venv/bin/python3 -m py_compile src/myo/arm_balanced.py src/myo/train_arm_balanced.py scripts/report_arm_balanced.py
```

Целевые: **2 passed,1,83 s**; полный pytest вне sandbox для прежнего локального
UDP-теста: **166 passed,6 прежних warnings,52,58 s**. Проверены реальное
удержание 80° без фиксации сустава, полное произведение capacity/предела возбуждения
и повышение веса редких средних положений без удаления распространённых.
Compile: exit0. Сбор завершён: **621 эпизод,124200 переходов,0 failures**,
67400/27800/29000 train/validation/test,285,08 s wall-clock на 3 локальных workers.
Data audit подтвердил конечность массивов и побитовую непрерывность физических
состояний/FIFO внутри эпизода; изменение внешней цели не считается reset.
Train30–120°:39,54% вместо 10,56%; middle/slow6939 кадров вместо 59,
максимальная непрерывная последовательность 3,64 s вместо 0,08 s.

```bash
taskset -c 6,7 .venv/bin/python3 -m myo.train_arm_balanced predictor --threads 2
taskset -c 4 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_balanced.py
taskset -c 4 .venv/bin/python3 -m myo.train_arm_balanced train
```

Predictor exit0: **78000 дополнительных updates**, best66000, stop validation
plateau,143,58 s wall-clock. Новый общий test q20/v20:0,0541°/2,746°/s
против старых 0,2148°/7,499°/s на тех же эпизодах. На новых policy-test прогонах:
**0,0748°/3,452°/s** против **0,2891°/10,390°/s**; q60 **0,2124°** против 0,9416°.
Прежний motor-test не ухудшился: q20 0,0459° против 0,0488°.

Initial predictor совпадает с прежним best побитово; mean/STD сохранены.
Новый PPO initial содержит точно selected encoder/head/normalization.
Private weights, initial Torch RNG, PPO settings и task contract совпали с
прежними none/frozen. Проверки exit0, `initialization_audit.json`:passed.
PPO завершён: **131072 перехода,1122,50 s wall-clock,4107 actual optimizer steps**,
stop maximum_transitions, не convergence. Best122880: validation11,503°;3/9,
все три прохода для цели 75°. Test best **29,643°;0/11**; last **21,430°;1/11**.
Test не использован для изменения selection. Улучшения управления против старого
baseline не получено; выявлен перевес цели 75° в validation-критерии.

```bash
taskset -c 4 .venv/bin/python3 -m myo.train_arm_balanced evaluate
taskset -c 2 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_preacher_balanced/frozen/best.zip --seconds 16 --output runs/arm_preacher_balanced/demo_best.jsonl
taskset -c 6 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_preacher_balanced/frozen/last.zip --seconds 16 --output runs/arm_preacher_balanced/demo_last.jsonl
taskset -c 4 .venv/bin/python3 scripts/probe_balanced_arm_policy.py
taskset -c 6 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_balanced.py
```

Все команды exit0. `evaluation_audit.json`:passed —3 strict loads, точное
воспроизведение selected validation, правильный ранг, frozen predictor weights
и нормировка совпадают побитово от initial до last; настройки/инициализация
совпали с предыдущими запусками. На 5400 новых stochastic-состояниях выбранного
контроллера новый/старый предикторы: q20 **0,0844/0,3685°**, v20 **3,186/12,578°/s**,
q60 **0,2420/1,2028°**;0 failures, эти данные не дообучают предиктор.

Headless demo best/last:16 s, без termination/reset, full RMSE51,753/37,937°,
final min capacity proxy0,9605/0,9704. Проверены по 800 v2 кадров, непрерывные
20-ms timestamps и один episode. Release/protection и интерактивный GUI не проверялись.
Графики comparison/movement сгенерированы и просмотрены. После полного pytest
семантика core-модулей не менялась; добавлены только отчёты/диагностические scripts
и уточнён комментарий к pending-команде в новом sampler.

## Покрытие motor-пробами состояний PPO руки — 2026-11-07

Отчёт: [arm-predictor-movement-coverage.md](arm-predictor-movement-coverage.md).
Повторного обучения нет. Физика, наблюдения, награда, serialization и веса
не менялись; новый скрипт только собирает и анализирует диагностические траектории.

```bash
taskset -c 4 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/compare_arm_movement_coverage.py
taskset -c 4 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/compare_arm_movement_coverage.py --reuse
.venv/bin/python3 -m py_compile scripts/compare_arm_movement_coverage.py
```

Сбор/анализ exit0. Исходный motor-train 12800 кадров; новые stochastic-срезы
initial/none-best/frozen-best по 27 TRAIN_CASES, по 5400 кадров, по 0 failures.
Это новые прогоны, не сохранённые исторические rollout обучения PPO.
Строгие loader сверили source/config/checkpoint identities; `--reuse` проверил
совпадение выбранных checkpoint с записанными identities.

Motor train: ниже 30°81,62%, в 30–120°10,56%; средняя область с |v|≤5°/s:
59 кадров, максимальная последовательность 80 ms, ни одной≥500 ms.
PPO none/frozen: в 30–120°57,74/57,26%; median |Δu| за 20 ms 0,05807/0,05778
против 0,00163 в motor train. Подтверждена связка initial capacity/limit в исходных
эпизодах: (1,.06),(0.8,.12),(1,.24),(0.8,.4), по 16 train-эпизодов.

Предиктор неизменен. Motor-test q20/v20 повторены: 0,04877°/3,536°/s;
новые PPO none/frozen: 0,3061/0,3262° и 10,403/10,957°/s. Ошибка остаётся выше
внутри общей области 30–120°, поэтому разница углов объясняет сдвиг не полностью.
Сгенерированы и просмотрены distributions/trajectories; полный JSON и npz в
ignored `runs/arm_preacher/movement_coverage/`. Pytest не повторялся: core-код
со времени полного 164-passed прогона не менялся.

Дополнительные локальные Python-проверки: exit0. Сверены все 27 case и config
identities, 16200 конечных допустимых переходов, побитовая непрерывность соседних
кадров внутри эпизода, по5346 окон горизонта3 без переходов через reset,
совпадение motor-test метрик с исходным training.json с допуском1e−5,
конечность массивов и относительные ссылки документации. `git diff --check`: exit0.

## Возобновление обучения MyoArm на скамье Скотта — 2026-11-07

Протокол: [arm-preacher-training.md](arm-preacher-training.md).
Фактические команды:

```bash
taskset -c 6 .venv/bin/python3 -m pytest -q tests/test_arm_precision.py
taskset -c 6,7 .venv/bin/python3 -m pytest -q
taskset -c 2 .venv/bin/python3 -m myo.train_arm_precision collect
taskset -c 6,8 .venv/bin/python3 -m myo.train_arm_precision predictor --threads 2
taskset -c 4 .venv/bin/python3 -m myo.train_arm_precision train --trial none
```

Целевые: **3 passed, 2,32 s**. Полный pytest вне sandbox для прежнего UDP-теста:
**164 passed, 6 прежних warnings, 54,70 s**. Native-переходы нового wrapper побитово
совпадают с исходной средой; моторная очередь сжимается без потери порядка.
Проверены причинность предиктора, split по эпизодам, frozen weights, embedded
identity и следующий одинаковый RMSprop-step после загрузки.

Feasibility: 8 нативных проходов эвристики по 4 s, без физической помощи.
20→75 и 75→20: steady RMSE 0,415/0,437°;90→135:0,371°.
90→150 остановился на 141,722° с contact peak 16,306 N; не объявлен достижимым.
`heuristic_feasibility.json` и его числа приведены в протоколе.

Collection exit0: **112 эпизодов,22400 переходов,0 failures**,64/24/24 эпизода
по train/validation/test;12800/4800/4800 переходов. Сбор 168,56 s wall-clock
вместе с параллельными тестами/обучением, не изолированный performance benchmark.
Predictor завершён: **27500 updates**, stop по заданному validation plateau,
best 21500,70,41 s wall-clock. Held-out test: q20/q60 RMSE **0,04877/0,22094°**,
v20/v60 **3,536/5,705°/s**. Persistence: q20/q60 **0,9844/2,9315°**,
v20/v60 **10,363/24,861°/s**. Train-данные не используют эвристику или цели.
Запущена frozen-ветвь:

```bash
taskset -c 2 .venv/bin/python3 -m myo.train_arm_precision train --trial frozen
```

Initial private weights и начальное состояние Torch RNG совпали у none/frozen;
предиктор не переобучается по их PPO-rollout. Обе PPO-ветви завершены по бюджету
**131072 перехода**, не по плато: none 1404,61 s, frozen 1398,06 s wall-clock
(частично параллельные процессы). Actual optimizer steps 6074/5729.

```bash
taskset -c 4 .venv/bin/python3 -m myo.train_arm_precision evaluate
taskset -c 2 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_preacher/none/best.zip --seconds 16 --output runs/arm_preacher/demo_none.jsonl
taskset -c 6 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_preacher/frozen/best.zip --seconds 16 --output runs/arm_preacher/demo_frozen.jsonl
taskset -c 4 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_preacher.py
.venv/bin/python3 -m py_compile scripts/demo_arm_preacher.py scripts/report_arm_preacher.py
```

Все перечисленные прогоны exit0. Best выбран по validation до открытия test:
none 131072, frozen 90112. Validation **8,374°;2/9** против **29,408°;1/9**;
test best **7,334°;2/11** против **28,085°;1/11**; test last 7,334°;2/11
против 27,845°;1/11. Знакомые опорные пары выделены в отчёте; без них новые
test-пары: **7,368°;2/9** против **27,659°;0/9**. Успех none —75→20° и 25→105°;
frozen прошёл только знакомое 15→15°. Независимая эвристика прошла 9/9 validation,
средний tail RMSE 0,215°, не используется как teacher.

`evaluation_audit.json`: **passed**, 6 строгих загрузок initial/best/last,
побитово неизменные predictor encoder/head/normalization у обеих ветвей,
точное воспроизведение selected validation и проверка его ранга.
16-s demo headless: full RMSE 34,832/56,263°, без termination, final min capacity
proxy 0,9702/0,9768. По 800 v2-пакетов, sequence 0…799, один episode, непрерывные
20-ms timestamps. Это не проверка release/protection и не успешная приёмка D1.

Графики comparison/movement сгенерированы и просмотрены. EGL offscreen через
существующий `myo.demo.render_frame`: none 35→95°, конец 97,45°, кадр
`runs/arm_preacher/none_validation_pose.png` просмотрен; интерактивный GUI
не запускался. После полного pytest менялись только helper scripts/документация;
код динамики/награды/наблюдений/сериализации с того момента не менялся.

## Сглаживание поверхностей и конфликт освещения UE — 2026-11-08

После просмотра крупного плана исправлено плоское освещение каждого треугольника.
`myo.render_normals` рассчитывает угловое взвешивание нормалей в совпадающих
позициях STL/OBJ, включая раздельные вершины triangle soup. Порог перегиба — 75°;
противоположные стороны тонких поверхностей не усредняются. В UE передаются
собственные corner normals, автоматический пересчёт нормалей выключен.
Новые локальные StaticMesh имеют суффикс `angle75_v1`, чтобы не переиспользовать
старые assets с плоскими нормалями. Пересохранены 32 костных и 24 мышечных меша,
восемь статических уровней. Исходные позиции и треугольники не менялись;
размеры и число треугольников каждого импортированного mesh проверены повторно.
Это улучшение освещения, не повышение анатомической детализации и не Flesh.

У key/fill DirectionalLight назначены ForwardShadingPriority 1/0.
Это устраняет причину предупреждения о двух конкурирующих источниках;
экранные сообщения не отключались. Назначение параметра — в
[документации Epic](https://dev.epicgames.com/documentation/en-us/unreal-engine/BlueprintAPI/Rendering/Lighting/SetForwardShadingPriority).
Повторная загрузка сцены подтверждает разные приоритеты и единственный максимум.

Выполнено из корня репозитория:

```powershell
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-bones --seconds 120
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --view muscles --seconds 120 --fps 20 --capture-frame
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view muscles --seconds 45 --fps 20 --capture-frame
.\.venv\Scripts\python.exe -m pytest -q tests/test_render_normals.py tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-ue-smooth-final
.\.venv\Scripts\python.exe -m compileall -q src/myo/render_normals.py integrations/unreal/scripts
git diff --check
```

| Опыт | Время, s | Peak job commit, GiB | Общая VRAM max, MiB | GPU max, °C | Результат |
| --- | ---: | ---: | ---: | ---: | --- |
| NullRHI, сглаженные меши и уровни | 25.13 | 1.91 | 1045 | 50 | exit0 |
| Повторная загрузка, кадр и PIE | 42.16 | 3.58 | 1551 | 51 | exit0, light priorities=[1,0] |
| Отдельный `-game`, кадр после прогрева | 45.45 | 2.09 | 1383 | 51 | stopped_at_time_budget |

В графических опытах сохранены DX11, 640×360, cap20 FPS, два логических CPU
и hard job commit 6 GiB. Во всех трёх опытах ресурсные пороги не срабатывали,
fatal/ensure нет, после остановки 0 процессов Job Object.
Проба PIE повторно проверяет 32 кости, шесть мышц, камеру, невидимый навигатор
и неизменность объектов сцены при перемещении камеры.

Кадр до изменения — `.cache/unreal/profiles/20261108T141311856960Z-render-bones/frame.png`,
после — `20261108T145021350205Z-render-bones/frame.png`, тот же исходный ракурс.
Оба просмотрены: сглаживание особенно заметно на лопатке и длинных костях;
силуэт остаётся упрощённым. Кадр самого `-game` также просмотрен:
`20261108T145208360544Z-viewer/frame.png`.
NullRHI-отчёт: `20261108T144942742294Z-prepare-bones`.

Выбранные проверки: **13 passed**; compileall и `git diff --check` успешны.
Новая регрессия проверяет шов между раздельными STL-треугольниками,
сохранение резких/обратных граней и отсутствие изменения геометрии.
Код физики, телеметрии и контроллера не менялся; полный training-набор не запускался.
Более подробные поверхности в этом шаге не загружались: проверенный текущий
[официальный каталог BodyParts3D](https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/)
содержит OBJ99; уточнение геометрии и активная мышечная деформация остаются отдельной работой.

## Первые поверхности мышц BodyParts3D в UE — 2026-11-08

По запросу продолжить мышечную визуализацию получены 10 открытых OBJ из официального
BodyParts3D 4.0 IS-A OBJ 99: шесть различных мышечных головок/областей и четыре
опорные кости. Каталоги подтверждают соответствие FMA/element IDs каждому из
`BIClong`, `BICshort`, `BRA`, `TRIlong`, `TRIlat`, `TRImed`.
Пакет, лицензия CC BY 4.0, атрибуция, старые комментарии лицензии внутри OBJ,
методика и ограничения записаны в [bodyparts3d.md](bodyparts3d.md), per-file SHA-256 —
в `integrations/unreal/bodyparts3d-source.json`. Исходники/производные assets игнорируются Git.
Из архива 142903898 bytes через HTTP Range передано 1009926 bytes;
весь архив не скачивался. Два каталога скачаны отдельно. Повторная подготовка
локального набора проверила все hashes и IDs без сетевой загрузки.

После объединения только точных дубликатов вершин швов у шести мышц:
0 открытых рёбер, 0 nonmanifold-рёбер, 0 вырожденных треугольников;
всего 10054 треугольника. Это не проверка самопересечений или tet-качества.
Первичная similarity ICP-подгонка source-костей к MyoArm даёт средние расстояния
между вершинами 5.29 mm (humerus), 5.35 mm (radius), 3.87 mm (ulna).
Остаточные ошибки и attachment-маски требуют ручной работы; анатомическая точность
не заявляется. Сохранены 24 позных StaticMesh и четыре уровня `L_Muscles_*`.
Цвет материала постоянный. Здесь нет активной деформации, Flesh, сухожильных
объёмов, кожи или изменения физики; временное смешивание у локтя зависит только от позы.

Фактически выполнено из корня:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_bodyparts3d.py
.\.venv\Scripts\python.exe -m myo.unreal_muscles
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-bones --seconds 120
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --view muscles --seconds 120 --fps 20 --capture-frame
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view muscles --pose 120 --seconds 45 --fps 20 --capture-frame
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view muscles --pose 15 --seconds 45 --fps 20 --capture-frame
.\.venv\Scripts\python.exe -m pytest -q tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-camera-muscles-final
```

| Опыт | Время, s | Peak job commit, GiB | Общая VRAM max, MiB | GPU max, °C | Результат |
| --- | ---: | ---: | ---: | ---: | --- |
| NullRHI, кости +24 muscle meshes | 34.05 | 1.80 | 1260 | 52 | exit0 |
| Мышцы 90°, editor capture + PIE | 49.33 | 3.78 | 1670 | 51 | exit0, 32 костных +6 мышечных объектов |
| Мышцы 120°, отдельный `-game` | 45.38 | 2.21 | 1624 | 52 | кадр после прогрева, time budget |
| Мышцы 15°, отдельный `-game` | 45.41 | 2.20 | 1475 | 51 | кадр после прогрева, time budget |

Кадры 15/90/120° просмотрены: кости, груз и мышечные поверхности видны;
это первичная проверка размещения, не подтверждение прикреплений и скольжения.
45° пока проверены только экспортом/импортом, без отдельного просмотра кадра.
В PIE-мышечной сцене проверены один невидимый навигатор, прикреплённая камера,
её перемещение/поворот и неизменность трансформов костей, мышц и груза.
Во всех четырёх опытах после остановки 0 процессов в Job Object, fatal/ensure нет,
ресурсные пороги не срабатывали. Viewer-пробы завершены по времени, а не exit0.

Отчёты в `.cache/unreal/profiles/`:
`20261108T141157235012Z-prepare-bones`, `20261108T141311856960Z-render-bones`,
`20261108T141424311959Z-viewer`, `20261108T141608662461Z-viewer`; кадры — `frame.png`.
Выбранные geometry-тесты: **12 passed**. Compileall, PowerShell parser и
`git diff --check` успешны. Полный training-набор не запускался; код динамики не менялся.

Запуск для пользователя: `.\view-arm.cmd -View muscles`; камера и ограничения
нагрузки те же, что у вида костей. Подготовка активного сокращения остаётся следующим этапом.

## Управление камерой UE и лишний шар — 2026-11-08

Клавиши раньше двигали штатный DefaultPawn с шарообразным мешем, пока CameraActor
оставался неподвижным. Теперь камера прикреплена к явно размещённому навигатору
с отключёнными мешем и коллизиями. Отдельный GameMode не создаёт дополнительный
pawn. Мышь и WASD управляют камерой, Q/E или Ctrl/Space задают высоту;
Home перезагружает статическую сцену для возврата исходного вида, Esc закрывает окно.
Груз у кисти сохранён; это другой объект. Физика и мышцы MuJoCo не менялись.

Команды: `profile_unreal.py --stage prepare-bones --seconds 120`, затем
`--stage render-bones --seconds 120 --fps 20 --capture-frame` и
`--stage viewer --visible --seconds 60 --fps 20 --capture-frame` через `.venv\Scripts\python.exe`.
NullRHI-импорт `20261108T140135629411Z-prepare-bones`: exit0 за15.45 s.
PIE-проба `20261108T140347493252Z-render-bones`: exit0 за41.31 s;
один pawn,0 render-мешей у навигатора, камера прикреплена к нему.
Вызваны штатные callbacks перемещения и поворота: камера сдвинулась на16.42 cm
и повернулась на53.44°, трансформы33 объектов костей/груза не изменились.
Это проверка реакции камеры, не измерение скорости мыши.

Видимый `-game` `20261108T140511929411Z-viewer`: окну собственного PID адресованы
Win32-сообщения W/E/Right/Home/Esc (без глобального ввода клавиатуры).
Home подтверждён повторным LoadMap той же сцены, Esc — штатным exit0.
Кадр просмотрен: кости и груз видны. Пик job commit2.24 GiB, общая VRAM1493 MiB,
GPU52°C; после остановки0 процессов, fatal/ensure нет. Само движение от W/E
по этому кадру не оценивается; его callbacks проверены отдельно в PIE.
Ручная оценка удобства управления мышью остаётся за пользователем.
Запуск: `.\view-arm.cmd`, ограничения нагрузки и120 s по умолчанию сохранены.

## Отдельный UE-вьювер и исправление пустой сцены — 2026-11-08

Добавлены `view-arm.cmd` и `scripts/viewer.ps1`: запуск установленного UE5.8.4
с `-game`, без редакторских панелей. Параметры: `-Pose 15|45|90|120`,
`-Seconds 15..120` (по умолчанию90° и120 s). Это запуск через движок,
не упакованный автономный executable. Статические кости и груз уже видны;
live-телеметрия, управление, мышцы Flesh и кожа здесь пока не реализованы.

Причина отсутствия костей найдена: GeometryScript создавал StaticMesh в памяти,
но `.uasset` не сохранялись. Сохранение только карты оставляло потерянные ссылки
в следующем процессе. Теперь каждый меш явно сохраняется, проверяется файл;
при повторной загрузке проверяется весь ожидаемый набор из32 костей.
**Прежние результаты PrepareBones и профили «костей» ниже подтверждали создание
мешей в памяти/загрузку карты, но не сохранённую геометрию и не её изображение.**

Камера теперь автоматически назначается Player0 и охватывает скелет с грузом.
Два DirectionalLight переведены в Movable, экспозиция фиксирована; запекание
света для этих сцен не требуется. Проба Play проверяет выбранный CameraActor.
В диагностике сохранён отдельный кадр редактора и кадр `-game` после120 кадров
прогрева. Оба изображения позы90° просмотрены: видны кости руки, лопатка и груз.
Проверка остальных трёх поз по изображениям остаётся открытой.

Фактически выполнено последовательно, с прежними ограничениями ресурсов:

```powershell
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-bones --seconds 120
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --seconds 120 --fps 20 --capture-frame
.\view-arm.cmd -Seconds 60
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --seconds 45 --fps 20 --capture-frame
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage selftest
.\.venv\Scripts\python.exe -m compileall -q scripts/profile_unreal.py scripts/unreal_profile_win32.py integrations/unreal/scripts
.\.venv\Scripts\python.exe -m pytest -q tests/test_myoarm_geometry.py tests/test_unreal_geometry.py --basetemp=.cache/pytest-viewer-final
```

| Опыт | Фактическое время, s | Peak job commit, GiB | Общая VRAM max, MiB | GPU max, °C | Результат |
| --- | ---: | ---: | ---: | ---: | --- |
| Импорт с сохранением32 мешей | 19.52 | 1.89 | — | — | exit0, все32 файла существуют |
| Повторная загрузка, кадр, Play camera | 45.34 | 3.57 | 1606 | 51 | exit0,32 костных компонента, missing=[] |
| Видимое окно через `view-arm.cmd` | 60.73 | 2.10 | 1287 | 51 | `-game`, целевая карта, окно MYO Arm Viewer |
| Кадр самого `-game` после прогрева | 45.45 | 2.12 | 1684 | 51 | frame.png просмотрен, кости видны |

В двух viewer-опытах монитор завершил дерево по времени: `stopped_at_time_budget`,
это не штатный exit0. После каждого опыта осталось0 процессов Job Object,
ресурсные пороги не сработали; fatal/ensure в итоговых графических логах нет.
Измерения GPU/VRAM относятся ко всей системе, включая другие приложения.
Камера и ресурсы проверены, но отзывчивость рабочего стола самим пользователем
в этих конкретных опытах отдельно не подтверждена.

Отчёты: `.cache/unreal/profiles/20261108T123933331461Z-prepare-bones`,
`20261108T124447021747Z-render-bones`, `20261108T124556620989Z-viewer`,
`20261108T124720834746Z-viewer`; в последнем лежит `frame.png` режима `-game`.
Selftest `20261108T124807853993Z-selftest`: **passed**, включая наследование
affinity, лимит памяти, завершение дерева и kill-on-close.
В мониторе устранена гонка чтения метаданных уже завершающегося процесса:
ошибка отдельного PID сохраняется в `process_query_errors`, общая нативная
статистика Job Object продолжает контролироваться. Порог commit дополнительно
учитывает peak job commit, а не только сумму доступных private bytes.

В ходе исправления были неуспешные промежуточные пробы: запрет записи shader
working directory вне workspace (путь перенесён в `.cache/unreal/ShaderWorking`),
ensure от редакторского realtime override (вызов удалён), ранний кадр до загрузки
материалов и ошибка `__file__` в отложенном Python callback (путь вычисляется заранее).
Они не засчитываются как успешная визуальная проверка.
Итог: **11 passed** в выбранных geometry-тестах, compileall и PowerShell parser
для обоих launcher-скриптов и `git diff --check` успешны. Физика/контроллер не менялись;
полный набор с optional training-зависимостями не перезапускался.

## Подготовка видимого просмотра — 2026-11-08

По запросу о доступной картинке проверено наличие четырёх `L_Bones_*.umap`.
Скриншотов в `Saved/Myo` пока нет; визуальная приёмка остаётся открытой.
В ограниченный profiler добавлен `--visible`: используется `UnrealEditor.exe`
и отключается offscreen, сохраняются Job Object, DX11 и временной бюджет.
Проверены compileall, `profile_unreal.py --help`, построение команды с существующим
editor executable и правильной картой первым аргументом после проекта,
`git diff --check`: exit0. Движок при этих проверках **не запускался**;
работающий видимый интерфейс не заявляется. Команда просмотра — в
[инструкции профилирования](unreal-load-profiling.md#просмотр-сцены).

## Ограниченное профилирование Windows/UE — 2026-11-08

После сообщения о системном зависании добавлены `scripts/profile_unreal.py`
и Windows helper `scripts/unreal_profile_win32.py`. Новые зависимости не
устанавливались. CPU по реестру: **i5-12400F**, физическая RAM по Win32 —
**31.82 GiB**. GPU и движок те же: RTX 3060 12 GiB, UE 5.8.4 CL 58902052.
Методика, параметры и ограничения — в [unreal-load-profiling.md](unreal-load-profiling.md).

Дерево UE получает **affinity mask 0x3**, Below Normal priority и hard limit
**6 GiB committed memory** через Windows Job Object до возобновления процесса.
Монитор останавливает его по времени, при свободной RAM/commit менее6 GiB,
VRAM более8192 MiB, GPU ≥75°C, задержке отсчёта более5 s или private bytes
дерева более90% hard limit. VRAM, температура и CPU системы — общие показатели,
не изолированная стоимость UE. Сами бюджеты — инженерные настройки опыта.

Фактически выполнено последовательно, каждый следующий графический опыт
запускался после анализа предыдущего:

```powershell
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage selftest
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage baseline --seconds 15
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage probe --seconds 45
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-entry --seconds 45
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-entry --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --seconds 90 --fps 20
```

| Опыт | Время окна/фактическое, s | Пик commit дерева, GiB | Минимум свободной RAM, GiB | Пик общей VRAM, MiB | GPU max, °C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Фон без UE | 15 /15.52 | — | 17.89 | 901 | 51 |
| NullRHI Probe | 45 /38.94 | 1.50 | 16.21 | 902 | 51 |
| Пустая Entry | 45 /45.38 | 3.01 | 15.17 | 1260 | 52 |
| Та же Entry | 90 /90.64 | 3.43 | 15.39 | 1278 | 52 |
| Кости `L_Bones_90`, исправленный запуск | 90 /90.59 | 3.47 | 17.96 | 1347 | 52 |
| Те же кости, cap20 FPS | 90 /90.63 | 3.36 | 17.99 | 1374 | 52 |

Графика: **DX11, offscreen, запрошено640×360, cap10 и затем20 FPS**, два логических CPU.
Ограничения FPS подтверждены строками `t.MaxFPS = "10"` / `"20"`, а настройка shader
compiler — `Using 1 local workers`. Активных ShaderCompileWorker в отсчётах
не обнаружено; кэш уже прогрет. Нагрузку массовой/холодной компиляции это
**не проверяет**. Между графическими пробами изменялись длительность и затем
карта, затем только cap FPS. DX12, cap30 FPS и большее разрешение в этих опытах не запускались.

NullRHI-проба закончилась самостоятельно с exit0. Графические процессы были
намеренно завершены внешним монитором по временному бюджету; это
`stopped_at_time_budget`, а не штатный exit0 редактора. Во всех пяти
графических запусках редактор инициализировался; после остановки в каждом
Job Object осталось **0 активных процессов**. Пороги ресурсов не сработали,
максимальный интервал монитора во всех опытах ≤**0.829 s**.
В костной пробе с cap10 FPS общий CPU: среднее **14.18%**, пик **44%**;
общий GPU: среднее **18.35%**, пик **30%**. Это не измерение frame time.
После подтверждения пользователем отзывчивости выполнена ступень cap20 FPS:
общий CPU — среднее9.28%, пик52.78%; GPU — среднее6.58%, пик22%.
Фоновая нагрузка всей системы между опытами различается; эти числа не доказывают
снижение стоимости рендера при увеличении cap. Окно заняло90.625 s,
получено113 отсчётов, ресурсные пороги не сработали, загруженная карта проверена,
после остановки0 процессов. Cap в консоли не является измерением достигнутого FPS.

Первая попытка `render-bones` фактически загрузила `Entry`: UE читает как
карту только первый аргумент после `.uproject`. Лог обнаружил ошибку,
результат **не засчитан** как профиль костей. Сохранённый отчёт помечен
`target_not_loaded` с прежним статусом в `status_before_map_review`.
Порядок аргументов исправлен также в ручном `unreal.ps1 -Action Open`.
Повторная костная проба подтверждена строкой `MAP LOAD FILE` с полным путём
`Content/Generated/Bones_v1/L_Bones_90.umap`; `target_map_loaded=true`.
Это проверка загрузки карты, не визуальная приёмка позы или screenshot.

Итоговый selftest повторён: **passed**, проверены наследование affinity,
завершение дерева процессов, отказ512 MiB выделения при128 MiB лимите и
завершение дочернего процесса при закрытии job handle **без** явного terminate.
Первый selftest предполагал ровно два процесса и обнаружил дополнительные
Windows/venv launcher processes; проверка исправлена на наблюдение конкретного
дочернего PID. Это не требует ослабления ограничений дерева.

Сырые отчёты в игнорируемом `.cache/unreal/profiles/`:
`20261108T115341358817Z-baseline`, `20261108T115411961152Z-probe`,
`20261108T115648312183Z-render-entry`, `20261108T115830150788Z-render-entry`,
`20261108T120243186698Z-render-bones`, `20261108T120848952109Z-render-bones`
(последний — cap20 FPS); финальный guard selftest:
`20261108T120528628585Z-selftest`. Неправильная карта сохранена отдельно в
`20261108T120029670375Z-render-bones` и не входит в успешную строку таблицы.
Каждый отсчёт JSONL сбрасывается на диск до следующего опроса.

Compileall двух новых Python-скриптов, PowerShell parser для изменённого
launcher и `git diff --check`: exit0. Физика/контроллер/телеметрия не менялись;
pytest динамики не повторялся. Массовая компиляция, видимый GUI, screenshot,
DX12 и активный Flesh остаются отдельными проверками. Объективные показатели
этих коротких запусков не устанавливают причину прежнего системного зависания.

## Начало UE-визуализации на Windows — 2026-11-08

Исходный checkout: `aaced208ce1fcd6200a7fa052a2651f0d60b76ce`.
Установлен UE **5.8.4, CL 58902052**, RTX 3060 **12288 MiB**, драйвер **610.88**;
Windows registry build **26200.9711**, DisplayVersion **25H2**.
WMI в sandbox недоступен; сведения о GPU получены через `nvidia-smi`,
версия UE — из установленного `Engine/Build/Build.version`.

Созданы `scripts/setup-windows.ps1`, начальный `MyoD1.uproject`, editor-скрипты
и экспортёр `myo.unreal_geometry`. Собственный C++-модуль пока не создавался:
Visual Studio C++/Windows SDK не обнаружены в проверенных стандартных местах
и реестре. В проект добавлен `.vsconfig`; его компиляция не проверялась.

Фактически выполнены из `D:\myo`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup-windows.ps1
.\.venv\Scripts\python.exe scripts/prepare_myoarm.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/unreal.ps1 -Action Probe
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/unreal.ps1 -Action PrepareBones
.\.venv\Scripts\python.exe -m pytest -q tests/test_myoarm_geometry.py tests/test_unreal_geometry.py --basetemp=.cache/pytest-unreal-final
.\.venv\Scripts\python.exe -m myo rollout --config configs/d1_myoarm.json --controller heuristic --seconds 1 --output runs/windows_ue_smoke.jsonl
```

- Bootstrap повторно завершился успешно: **Python 3.12.13, MuJoCo 3.17.0,
  NumPy 2.5.4, Gymnasium 1.4.0**, `pip check` без ошибок.
- Импорт MyoArm: **39 файлов** проверены по закреплённым hashes;
  исходники и производные оставлены в игнорируемом `data/myoarm`.
- `Probe`: exit0; доступны отражённые Flesh/Dataflow types, три поставляемых
  engine assets и создание Flesh terminal node. Первоначальный запуск с Zen
  не мог записать security config/подключиться к локальному сервису;
  launcher переключён на файловый DDC. USD dependencies пишут предупреждения
  о загрузке плагинов; USD-import этим прогоном не проверялся.
- `PrepareBones`: финальный прогон **exit0**, **32 meshes**, четыре уровня
  15/45/90/120°. Для каждого Static Mesh проверены bounds с допуском
  0.001 cm и точное число треугольников. Для STL без UV добавлена диагностическая
  UV0. Неманифолдные участки сначала теряли грани в DynamicMesh; финальная
  сборка использует независимые render-треугольники, сохраняя исходную геометрию.
- Геометрические проверки: **11 passed in 7.64 s**. Новый сценарий читает
  экспортированный JSON и сравнивает все мировые вершины во всех четырёх позах
  с MuJoCo; учитывает отражение Y, масштаб, quaternion и mesh-to-body offsets.
- Headless heuristic: **1 s**, **0 physical failures**, RMSE угла
  **3.105371°**, wall time **0.781887 s**. Это только smoke test Windows-расчёта,
  не доказательство успешной policy или эквивалентности Linux/Windows.

Полный `pytest -q --basetemp=.cache/pytest-full` предпринимался, но **не прошёл
сбор тестов**: сначала отсутствовал `torch`, после установки CPU PyTorch
`2.15.0+cpu` — `stable_baselines3` (5 collection errors). Установка оставшихся
optional train dependencies не выполнилась: автоматическая проверка разрешения
вернула **HTTP 403**, не вынеся решения о безопасности действия. Наличие
успешных 11 проверок выше не объявляется успешным полным pytest.
Обучение не запускалось. Windows bootstrap по умолчанию остаётся base/dev.

Отдельная проба пассивного Flesh-объёма получила ненулевую коллекцию
(в engine log — 232 nodes) с половинными размерами **3×3×10 cm**.
Повторная загрузка сохранённого asset вызвала
`ensure(Version == GetLatestVersionNumber())` в `GeometryCollection.cpp:1491`;
редактор вернул exit1. Существование `.uasset` не считается успехом.
Этот эксперимент теперь выделен в `-Action FleshProbe`; его итоговый launcher
дополнительно сохраняет exit code редактора в JSON, не подменяя его Python-флагом.
Активное сокращение, curve override и корректность Flesh solver **не доказаны**.

Графический запуск `-Action Capture` предпринят до добавления опции
`-EnableRendering`. Он запускал D3D12-редактор для четырёх offscreen-кадров;
лог показывает **9 local workers for shader compilation**. В начале процесса
было 32.6 GB RAM суммарно, около 11.3 GB свободно. Итогового отчёта и PNG нет.
Пользователь сообщил о полном зависании компьютера; причина не установлена,
связь с CPU/RAM/GPU нагрузкой остаётся предположением. После возобновления
процессов Unreal/ShaderCompileWorker/Zen не обнаружено.

После сообщения о зависании UE **не запускался**. В launcher добавлен
`-corelimit=2`, а `Open`/`Capture` требуют `-EnableRendering`; FPS ограничен 30.
Семантика core limit сверена с локальными `GenericPlatformMisc.cpp` и
`ShaderCompiler.cpp`: при двух сообщаемых ядрах выбирается один shader worker.
Это ещё не проверка реальной нагрузки с новыми настройками и не ограничение
RAM/VRAM. Из конфигурации удалена автоматически добавленная секция Android
File Server; этот ненужный плагин явно отключён.

После последних правок проверены синтаксис обоих PowerShell-скриптов,
геометрические тесты выше и `git diff --check`. Видимые позы, screenshot runner,
сборка C++, standalone, live UDP и деформация тканей остаются непроверенными.
Подробные команды и текущий объём: [MyoD1](../integrations/unreal/MyoD1/README.md).

## План параллельной работы десктоп/ноутбук — 2026-11-07

Добавлен [план Unreal-демо скамьи Скотта](desktop-unreal-preacher-plan.md).
Проверены текущие MyoArm importer, telemetry v2 и поведение CLI; учтены
отсутствующие UE rig exporter, Windows bootstrap и непрерывный headless bridge.
Flesh curve override и surface binding сверены с официальными документацией
и tutorial Epic; источники стоят возле соответствующих пунктов плана.
Там же отделены существующие возможности Python от будущих desktop-проверок.

Изменена только документация. Проверены относительные Markdown-ссылки,
`git diff --check` и `git diff --cached --check`: exit0.
Новые обучения, установка UE, импорт анатомических assets, Flesh-симуляции
и Windows-команды в этой работе не выполнялись; pytest не повторялся.

## Фиксация кода и результатов перед публикацией — 2026-11-07

Перед общим коммитом MyoArm, вертикальных стендов и исследовательских отчётов
повторно выполнены:

```bash
taskset -c 6,7 .venv/bin/python3 -m pytest -q
.venv/bin/python3 -m compileall -q src/myo scripts
git diff --check
git diff --cached --check
```

Полный pytest вне sandbox для существующего UDP-теста: **161 passed,
6 прежних warnings, 36,50 s**. Compileall и проверка whitespace: exit0.
Проверка относительных Markdown-ссылок в README и docs локальным Python:
отсутствующих файлов нет. Результаты опытов сохранены в отчётах и карте
экспериментов; новых обучений при фиксации не запускали.
Сгенерированные данные и новые weights остаются в ignored `runs/`;
ранее разрешённый tracked demo checkpoint не изменён. Лог MuJoCo и Jupyter
checkpoint-кэш игнорируются, несвязанный `Untitled.ipynb` оставлен локально.

## Сопоставление PPO с предиктором и без — 2026-11-07

Новых обучений и физических оценок не запускали. Существующие `summary.json`
из `shared_vertical` (3), `detached_vertical/online`, `pretrained_vertical` (3)
и `vertical_precision/combined` проверены локальным `.venv/bin/python3`:
assert одинаковых physical contract, observation_names, reward, train/validation/
test cases, seed0 и steps131072; все8 имеют status=complete. Проверка exit0.
Из сохранённых test-score пересчитаны относительные изменения RMSE:
fixed pretrained против strict independent **−61,4017%**, против исторического
precision PPO **−10,7812%**. Эти сравнения отличаются архитектурой/затратами,
а историческое — также KL-контролем; это не новые изолированные абляции.
Полная таблица и ограничения добавлены в
[pretrained-predictor-ppo.md](pretrained-predictor-ppo.md#сравнение-с-ppo-без-предиктора).
Изменена только документация; `git diff --check` exit0. Pytest не повторялся.

## PPO с отдельно предобученным h1 — 2026-11-07

Протокол: [pretrained-predictor-ppo.md](pretrained-predictor-ppo.md).
Проверены перенос только predictor weights/train-нормировки в новую policy,
одинаковая private-инициализация трёх ветвей, frozen/online поведение и runtime
без внешнего `.pt`. В policy сохранены оба RMSprop states; одинаковый следующий
шаг после загрузки даёт побитово те же веса, подмена predictor identity отвергается.

```bash
.venv/bin/python3 -m pytest -q tests/test_pretrained_vertical.py
taskset -c 6,7 .venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_pretrained_vertical prepare
taskset -c 2 .venv/bin/python3 -m myo.train_pretrained_vertical train --trial random_frozen
taskset -c 3 .venv/bin/python3 -m myo.train_pretrained_vertical train --trial pretrained_frozen
taskset -c 4 .venv/bin/python3 -m myo.train_pretrained_vertical train --trial pretrained_online
```

Целевой тест: **1 passed, 1,88 s**. Полный pytest вне sandbox для прежнего
UDP-теста: **161 passed, 6 прежних warnings, 44,43 s**. Prepare exit0.
Три обучения завершены, все exit0: по131072 PPO-перехода, seed0. Затем:

```bash
taskset -c 6 .venv/bin/python3 scripts/evaluate_pretrained_vertical.py
taskset -c 2 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/pretrained_vertical/random_frozen/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/pretrained_vertical/random_frozen/critic_audit.json
taskset -c 4 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/pretrained_vertical/pretrained_frozen/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/pretrained_vertical/pretrained_frozen/critic_audit.json
taskset -c 8 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/pretrained_vertical/pretrained_online/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/pretrained_vertical/pretrained_online/critic_audit.json
taskset -c 10 .venv/bin/python3 scripts/demo_shared_vertical.py \
  --controller runs/pretrained_vertical/pretrained_frozen/best.zip --seconds 12
taskset -c 6 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_pretrained_vertical.py
```

Evaluator exit0, `evaluation_audit.json`: **passed**,9 strict loads,
33 точных native test-replay. У pretrained-пары совпали initial weights и
первая rollout; у всех одинаковы private weights. Оба frozen predictor/head
побитово неизменны, все delta-нормировки сохранены. Best выбран до test.
Контроль повторил всю validation-кривую, первую rollout и test C12 frozen.

Best test random/frozen/online: **3/11;8,320 mm /10/11;3,187 mm /1/11;19,871 mm**,
0 physical failures. Last: **3/11;9,354 /5/11;4,303 /1/11;19,871 mm**.
Frozen best106496: все4 test-движения установились0,689–1,402 s,
максимальный перелёт2,450 mm. Hold+70 mm не прошёл (RMSE8,661 mm).
Online на широком motor test ухудшил v20 с2,530 до60,923 mm/s, но на одинаковых
старых управляющих validation улучшил7,526→3,767 mm/s: специализация/забывание,
не глобальное ухудшение predictor. Guard всех PPO-принятых шагов≤.03;
двухфазный online KL до.031958 (выше.03 дважды), predictor-only до.005182.

MC-аудиты exit0: одинаковые12 состояний,6 stochastic продолжений по16 s,
gamma .99, reward×.1, без bootstrap. RMSE V к MC mean: **.31458 /.42424 /.80431**,
bias **−.00598 /−.15820 /+.20146**, EV **.1681 /.3678 /.2227**,0 failures.
Source-состояния SHA256 `48d616b9263e4ac4ab677d0d435ddce10b284b3230a2462b9861d50d1050596e`.
Это малая диагностика, различия critic сами по себе не объясняют policy.

Headless demo exit0:12 s,0 failures, full RMSE18,003 mm с переходами целей.
В повторном последовательном12-s replay без reset последние секунды участков
+60/−60/0 mm дали RMSE **4,304 /1,176 /1,830 mm**, сохранены `demo_trace.json`
и `demo_evaluation.json`. GUI в этой сессии не открывалась.
Reporter exit0, экспортированы `comparison.png/svg` и `movement.png/svg`;
оба PNG просмотрены, подписи/кривые читаемы. `py_compile` новых модулей,
evaluator/reporter и изменённых demo/critic-loader прошёл; `git diff --check`
exit0. Checkpoints и metadata подтверждены ignored через `git check-ignore`.

## Отдельный предиктор на разнообразных моторных пробах — 2026-11-07

Протокол: [body-predictor-pretraining.md](body-predictor-pretraining.md).
Сохранены сеть 8→4×128 SiLU→6 (51462 параметра), текущие 8 входов и RMSprop.
Actor/critic не обучаются. Полная механика 4 без изменений; фиксированные
whole-episode splits, нормировка по полным train-переходам.

Фактические команды:

```bash
.venv/bin/python3 -m pytest -q tests/test_body_predictor.py
taskset -c 2,3 .venv/bin/python3 -m pytest -q
taskset -c 0 .venv/bin/python3 -m myo.train_body_predictor collect
taskset -c 2,3 .venv/bin/python3 -m myo.train_body_predictor train
```

Целевые: **3 passed, 2,07 s**. Полный pytest вне sandbox для существующего
UDP-теста: **160 passed, 6 прежних warnings, 41,90 s**. Проверены native labels,
границы эпизодов, детерминизм/плавность команд, исходная инициализация сети,
замороженная train-нормировка, экспорт без изменения private heads,
causal FIFO и побитово одинаковый следующий RMSprop update после загрузки.

Collection exit0: **56 эпизодов, 33600 полных переходов, 0 physical failures**.
Train/validation/test: **32/12/12** эпизодов, **19200/7200/7200** переходов.
Положение −0,19446…+0,15031 m, скорость −1,5363…+1,0015 m/s на 20-ms кадрах.
Median корреляции команд внутри train-эпизодов independent/reciprocal/common/
multisine: **−0,0123 / −0,8263 / +0,9596 / +0,0672**. Сигналы заранее
генерируются, реакции на положение, силовой поддержки и изменения массы нет.
Train-данные зафиксированы и повторяются; test до выбора не оценивался.
Обучение и итоговый аудит завершены. После фиксации выбора выполнены:

```bash
taskset -c 2,3 .venv/bin/python3 -m myo.train_body_predictor evaluate
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_body_predictor.py
```

Все exit0. Обучение **50000 updates**, **6,4 млн** предъявлений с повторами,
**100,5 s** CPU/2 torch threads. Best **44500** по всей six-channel validation
MSE **0,005118**; train на нём **0,004489**. Лимит 50000 наступил раньше
plateau-stop: прошло 5500 updates после последнего значимого улучшения,
patience6000. После 10000 validation MSE была 0,02122; плато на том бюджете нет.

Новый test best q RMSE **0,0409/0,1848/0,4146 mm**, v RMSE
**2,530/4,557/4,951 mm/s** через 20/60/120 ms. Прежний parallel actor-best
на тех же 7200 началах через 20 ms: **0,9998 mm /101,160 mm/s**.
Одношаговые ошибки относительно RMS изменения q/v **1,04% /8,94%**.
На старой fixed-policy validation v60 **37,23→10,07 mm/s**.
Last чуть точнее по q/v, но хуже по совокупной test MSE: **0,006174**
против best **0,005224**, поэтому после test выбор не менялся.

На **12** новых общих native-пробах 60 ms replay источников точный,
Jacobian relative error best **61,04%**, parallel actor-best **30,12%**;
cosine best **0,9905**, проекция на native **1,5704**. При лучшем прогнозе
величина реакции на вмешательство остаётся неточной. Pending/0 и activation
в train коррелируют **0,9895/0,9910**; причинная роль этой связи не установлена.

`final_audit.json` — passed:3 строгих загрузки, train-нормировки точные,
whole-episode окна 20/40/60/120 ms без reset-переходов, best/plateau критерий
пересчитан. `learning_and_forecast` и `motor_examples` экспортированы PNG/SVG,
PNG просмотрены. `py_compile` новых модулей и `git diff --check` прошли.
Веса/данные остались ignored; новое PPO и GUI не запускались.

## Раздельное обучение признаков предиктора и PPO — 2026-11-07

Протокол: [detached-predictor-ppo.md](detached-predictor-ppo.md).
Новые independent-private actor/critic ветви используют detached h1 предиктора;
PPO и predictor имеют раздельные RMSprop. Предиктор обновляется после PPO,
его собственный вклад в сдвиг policy KL измеряется отдельно и не ограничен
PPO-guard. Физика/награда/13 наблюдений сохранены.

Фактические проверки:

```bash
.venv/bin/python3 -m pytest -q tests/test_detached_vertical.py
taskset -c 0,1 .venv/bin/python3 -m pytest -q
```

Целевые: **3 passed, 2,52 s**. Полный набор вне sandbox для существующего
локального UDP-теста: **157 passed, 6 прежних warnings, 40,40 s**.
Проверены stop_gradient и отсутствие чужих optimizer-параметров, causal FIFO,
неизменность actor/critic параметров при predictor-update при ненулевом policy
KL, frozen-контроль, заморозка train-нормировки и побитово одинаковый следующий
шаг обоих RMSprop после строгой загрузки. Source/metadata хранят новый контракт.

Подготовлена копия прежних 1800 predictor-validation transitions с проверкой SHA;
их не используют в optimizer/normalizer/выборе best. Завершены свежие matched
frozen/online по 131072 transitions, seed0; всего 262144 перехода.

```bash
taskset -c 0 .venv/bin/python3 -m myo.train_detached_vertical prepare
taskset -c 2 .venv/bin/python3 -m myo.train_detached_vertical train --trial frozen
taskset -c 3 .venv/bin/python3 -m myo.train_detached_vertical train --trial online
```

Оба обучения exit 0, остановка по бюджету. Начальные веса и первые 1024
observations/actions/labels/valid mask совпали по SHA. Frozen h1 и обе train-only
нормировки проверены после обучения. Params обеих ветвей 187531, из них
predictor 51462. Best frozen/online: **90112 / 114688**; test selections
зафиксированы до test, модели и гиперпараметры по test не менялись.

Итоговые фактические команды:

```bash
taskset -c 2 .venv/bin/python3 scripts/evaluate_detached_vertical.py
taskset -c 3 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/detached_vertical/frozen/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/detached_vertical/frozen/critic_audit.json
taskset -c 4 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/detached_vertical/online/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/detached_vertical/online/critic_audit.json
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_detached_vertical.py
taskset -c 0 .venv/bin/python3 scripts/demo_shared_vertical.py \
  --controller runs/detached_vertical/online/best.zip --seconds 12
```

Все exit 0. Best test: **8,320 mm; 3/11 / 4,531 mm; 8/11**. Last test:
**9,354 mm; 3/11 / 6,438 mm; 5/11**. У online все четыре движения достигают
устойчивого допуска5 mm/0,03 m/s за0,471–1,209 s, перелёт максимум2,788 mm.
Три провала best относятся к удержаниям −30/+70/−35 mm. Best/last test
без physical failure. Все22 best-траектории повторены native побитово
на границах управления, измерены физические samples1 ms. Строгая загрузка
initial/best/last обеих ветвей воспроизвела selection/validation; дополнительно
сравнены frozen h1 initial/last. Предикторная validation и normalizer сохранены.

Online q RMSE на fixed validation **0,244/1,511 mm** через20/60 ms; на
собственной **0,243/1,505 mm**. Скорость на собственной validation хуже
persistence: **18,89/37,17** против **8,61/22,95 mm/s**. Native-Jacobian
на тех же шести почти установившихся пробах: relative RMSE **16,14%**,
cosine **0,9932**. Точность всех каналов или всего пространства не заявляется.
Read-only замена h1 средним дала KL actor **0,00119 / 0,05355**; веса не менялись.

Принято PPO updates **2715 / 3196**, отвергнуто **103 / 102**, без принятого
update остались **30 / 24** из128 rollout. Предиктор online: **10240** updates.
PPO-guard соблюдён; predictor-only KL mean/max **0,001614 / 0,010002**,
суммарный KL обеих фаз максимум **0,030883**, выше0,03 один раз.
Ограничение0,03 не распространяется на отдельную supervised-фазу.

Critic MC: **144** stochastic-продолжения16 s без срыва; 12 общих snapshots,
по6 повторов, одинаковый SHA состояний и seed917. RMSE **0,315 / 0,465**,
bias **−0,006 / −0,400**, EV **0,168 / 0,192**. Обучение признаков не улучшило
critic на этой малой выборке собственных returns. Headless-демо12 s без срыва,
whole-run RMSE **16,621 mm**, включая смены целей. GUI не проверялся.
PNG просмотрен, SVG экспортирован; `py_compile` изменённых модулей и `git diff --check` прошли.
Сырые отчёты, нормировки и веса остались ignored в `runs/detached_vertical/`.

## Общий кодировщик: первое сравнение — 2026-11-07

Полный протокол и результаты: [shared-encoder-ppo.md](shared-encoder-ppo.md).
Три новые ветви с нуля: independent, shared, shared_prediction; масса 1 kg,
механика 4, прежние 33 задания и log-reward. У всех одинаковый точный
post-update KL-guard, включая critic/auxiliary-вклад; отменённый update
восстанавливает параметры и RMSprop state. Прежняя физика и checkpoints не менялись.

Фактические команды (три обучения параллельно):

```bash
.venv/bin/python3 -m pytest -q tests/test_shared_vertical.py
taskset -c 0,1 .venv/bin/python3 -m pytest -q
taskset -c 0 .venv/bin/python3 -m myo.train_shared_vertical prepare
taskset -c 2 .venv/bin/python3 -m myo.train_shared_vertical train --trial independent
taskset -c 3 .venv/bin/python3 -m myo.train_shared_vertical train --trial shared
taskset -c 4 .venv/bin/python3 -m myo.train_shared_vertical train --trial shared_prediction
```

Целевые проверки: **3 passed, 2,20 s**. Полный pytest вне sandbox для
существующего loopback UDP-теста: **154 passed, 6 прежних warnings, 35,16 s**.
Проверены три gradient-пути в encoder, строгие нули воздействия команды
до 40 ms, terminal-observation labels до reset, замороженная train-нормировка,
точный rollback weights/optimizer и следующий RMSprop update после загрузки.

Первоначальная проверка подсказала не пропускать pending/1 и предыдущую команду
в predictor-кодировщик: иначе на втором предсказанном шаге появляется путь
действия раньше transport delay. До запусков протокол уточнён: общий encoder
видит 6 физических каналов, pending/previous/goal добавляются в actor/critic
heads, predictor получает только действующее pending/0. Проверки первых двух
нулевых и третьего ненулевого производных прошли; неверная версия не обучалась.

Подготовлены 1800 фиксированных validation-переходов прежней precision policy,
в optimizer/normalization не поступают. Общие ветви имеют одинаковые начальные
тензоры и SHA первого rollout observations/actions/labels/valid mask. Новый
independent имеет побитово те же начальные веса, что старый precision baseline.
Trainable params: independent **103301**, shared/shared_prediction **119947**
(включая predictor-head, не обучаемую у контроля shared).
Завершены **393216 transitions**, по 131072 на ветку. Best steps:
independent/shared/shared_prediction **131072 / 114688 / 131072**.
Test после фиксации трёх selections: **8,257 / 6,813 / 10,093 mm**, pass
**5/11 / 5/11 / 3/11**. Все четыре test-движения у всех трёх без перелёта,
но не входят устойчиво в допуск из-за недохода. Вспомогательная ошибка
предиктора с весом 0,05 не улучшила управление. Прежний precision best
на том же test точнее; сравнение со старым опытом меняет также KL-guard.

Итоговые фактические команды:

```bash
taskset -c 2 .venv/bin/python3 scripts/evaluate_shared_vertical.py
taskset -c 3 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/shared_vertical/independent/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/shared_vertical/independent/critic_audit.json
taskset -c 4 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/shared_vertical/shared/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/shared_vertical/shared/critic_audit.json
taskset -c 5 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/shared_vertical/shared_prediction/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/shared_vertical/shared_prediction/critic_audit.json
taskset -c 6 .venv/bin/python3 scripts/audit_vertical_precision_mass.py \
  --controller runs/shared_vertical/independent/best.zip --masses .5 1 1.5 \
  --output runs/shared_vertical/independent/mass_audit.json
taskset -c 1 .venv/bin/python3 scripts/audit_vertical_precision_mass.py \
  --controller runs/shared_vertical/shared/best.zip --masses .5 1 1.5 \
  --output runs/shared_vertical/shared/mass_audit.json
taskset -c 2 .venv/bin/python3 scripts/audit_vertical_precision_mass.py \
  --controller runs/shared_vertical/shared_prediction/best.zip --masses .5 1 1.5 \
  --output runs/shared_vertical/shared_prediction/mass_audit.json
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_shared_vertical.py
taskset -c 0 .venv/bin/python3 scripts/demo_shared_vertical.py --seconds 12
```

Все exit 0. Evaluator: **9** строгих загрузок, **33** побитово совпавших
native test replay. Нормировки обоих shared-вариантов совпали; суммы
accepted/rejected по всем 384 rollout совпали со счётчиками. На всех
accepted updates KL≤0,03. Полностью без принятого update остались
**37 / 4 / 1** rollout соответственно — ограничение текущего guard,
который не делает backtracking на меньший шаг. Новых параметров после
просмотра test не подбирали.

Critic: по 12 одинаковым state snapshots × 6 stochastic-продолжений
16 s, всего **216** эпизодов без падений. SHA входных состояний у всех
ветвей одинаков. RMSE по средним MC **0,521 / 0,523 / 0,483**; у auxiliary
mean bias снизился до −0,014, но существенные state-dependent ошибки остались.

Предиктор auxiliary: position RMSE **0,149/0,821 mm** на 20/60 ms,
velocity RMSE **25,40 mm/s** на 60 ms. На шести почти установившихся
validation-пробах Jacobian relative RMSE **0,0784**, cosine **0,9976**;
это другие состояния/распределение, чем у прежнего standalone predictor.

Массы 0,5/1/1,5 kg: по 33 эпизода на ветку, всего **99**, без падений.
Все три mass-аудита при 1 kg точно повторили сохранённые test control-samples.
Auxiliary pass на 0,5/1,5 kg лишь 2/11 и 1/11 — переноса не освоил.
Headless demo auxiliary best: **12 s**, без падения, whole-run RMSE
**19,832 mm** со сменами целей; GUI не проверялся. PNG/SVG экспортированы,
PNG просмотрен. `py_compile` новых/изменённых модулей и `git diff --check`
прошли. Сырые артефакты — ignored `runs/shared_vertical/`.

## Карта истории экспериментов — 2026-11-07

Документальная пауза по решению владельца; новых обучений/rollout нет.
Создана [карта опытов](experiment-history.md): 3 исторические группы V0,
13 контроллерных и 5 predictor-групп MyoArm, 10 predictor- и 10
контроллерных/диагностических групп вертикального стенда. Есть указатель
по механике, заданиям, reward/loss, входам/памяти, архитектуре и оптимизации.
Общий кодировщик actor/critic/predictor отмечен как ещё не реализованный шаг;
соседний `bnn` и замена backprop в ближайший scope не включены.
Ссылки на обзор добавлены в README и общую методику экспериментов.

Фактическая проверка inline Python через `.venv/bin/python3`: **59** локальных
ссылок/якорей без пропусков, 38 уникальных последовательных M/D/P/C-обозначений
плюс 3 V0-группы. Свежие position-RMSE, pass по массам и RMSE критика сверены
с сохранёнными `runs/vertical_budget`, `vertical_precision` JSON. Проверка
процессов `ps -eo pid,args` с фильтром по project train/continue runners
не обнаружила активных обучений. `git diff --check` — exit 0.
Изменены только Markdown-документы; pytest повторно не запускался.

## Независимая оценка критика — 2026-11-07

```bash
taskset -c 2 .venv/bin/python3 scripts/audit_vertical_precision_critic.py
.venv/bin/python3 -m py_compile scripts/audit_vertical_precision_critic.py
git diff --check
```

Все exit 0. Только frozen precision best, масса 1 kg, без обучения/отбора.
12 реальных состояний (начала/200 ms четырёх движений и четыре hold),
по шесть stochastic Beta-продолжений 16 s: 72 траектории, 57 600 transitions,
ни одного physical failure. Наблюдения после восстановления snapshot
совпали побитово. MC-return использует training reward ×0,1 и gamma=0,99,
без критика в targets и без bootstrap. Положительный непосчитанный хвост
после 16 s ограничен сверху 0,00323. Учебный timeout 4 s не прерывает
фиксированную цель, что соответствует TimeLimit-bootstrap алгоритма.

RMSE critic против средних MC **0,455**, среднее смещение **−0,409**,
EV **0,190** на выбранных 12 состояниях. Средние returns 8,067–8,834;
SE среднего по шести повторам около 0,04–0,08. Все 12 оценок занижены.
Есть пример неверного ранжирования: подъём −30→+60 на 200 ms vs hold 0.
Не доказано, что именно critic причинно объясняет провалы actor.

Логи последних 32 training rollout: медиана EV **0,263**, отрицательных
**5/32**. SB3 считает их по pre-update values и GAE/TD(lambda)-targets,
а не по независимой истинной доходности сохранённого best. Value loss
не следует интерпретировать как ошибку прогноза одиночной награды.

Отчёт: [vertical-critic-audit.md](vertical-critic-audit.md).
JSON: `runs/vertical_precision/critic_audit.json`. Динамика, reward,
serialization и веса не менялись; полный pytest для диагностического
скрипта повторно не запускался.

## Масса груза и пик верхней активации — 2026-11-07

```bash
taskset -c 2 .venv/bin/python3 scripts/audit_vertical_precision_mass.py
.venv/bin/python3 -m py_compile scripts/audit_vertical_precision_mass.py
git diff --check
```

Все exit 0. Только замороженный precision best (4×128 SiLU RMSprop),
строгая загрузка при train-массе 1 kg; дальнейшее изменение `mass_kg`
между эпизодами явно записано как evaluation-only distribution shift.
Массы 0,5/1/1,5/2/3/5 kg, по 11 эпизодов 4 s, всего 66 прогонов.
Начальный баланс сил под каждую массу: ошибка <1,5e−8 N; в ходе эпизода
масса/физика/активация не корректировались. Пики записаны с шагом 1 ms;
исходные 2200 control-отсчётов при 1 kg совпали побитово с сохранённым test.
Новых unit-тестов/обучений не добавляли: динамика, reward и loader не менялись.

При 1 kg верхняя activation достигает **33,37%** (подъём −30→+60 mm,
60 ms), excitation-команда **39,18%**. Допустимый диапазон обоих [0,1].
На 1 kg pass=9/11 и RMSE=3,572 mm. На всех пяти других массах pass=0/11,
без физического выхода из workspace; средние RMSE последней секунды
**20,48 / 23,79 / 49,74 / 93,73 / 151,57 mm** соответственно.
На hold 0 смещение +30,62 mm при 0,5 kg и −33,63 mm при 1,5 kg.
Большие peaks у тяжёлых масс включают заранее заданную reset-активацию,
а не освоенную компенсацию policy. Сохранённые веса не насыщают верхнюю
активацию в этих сценариях, но не удерживают требуемую высоту при новой массе.

Полный отчёт и ограничения: [vertical-mass-ppo.md](vertical-mass-ppo.md).
JSON: `runs/vertical_precision/mass_audit.json`; checkpoint SHA сохранён.

## Перелёт и торможение вертикального PPO — 2026-11-07

Команда:

```bash
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/audit_vertical_precision_motion.py
```

Exit 0. Read-only повтор четырёх движений для старого/new best: восемь
траекторий по 4 s, физический шаг 1 ms. Инструментация оборачивает исходный
`mujoco.mj_step`, не меняя его вызов или физику; все 1600 границ control-шагов
совпали с сохранёнными t/q/v побитово. Обучение/selection не выполнялись.
Результаты: `runs/vertical_precision/combined/motion_audit.json`, PNG/SVG
`motion_comparison`; PNG просмотрен. `py_compile` скрипта и `git diff --check` прошли.

У старого best два перелёта вниз: **6,02/9,59 mm**, у нового все четыре
движения без пересечения цели на сетке 1 ms. Но установление подъёмов
замедлилось **0,445→1,001 s** и **0,409→0,695 s**. У новой модели при движении
вниз есть ранние небольшие реверсы до цели, поэтому отсутствие перелёта
не равно плавному монотонному торможению. Метрики и графики — в
[vertical-precision-ppo.md](vertical-precision-ppo.md#движение-перелёт-и-торможение).
Здесь установление означает пребывание в допусках ≤5 mm / ≤0,03 m/s на всех
оставшихся подшагах до конца 4 s; на более длительное время вывод не переносится.

## Более плотные задания и логарифмическая награда — 2026-11-07

Новый опыт только 4×128 SiLU RMSprop, variant 4. Вместо 9 — 33 train-сценария;
вместо экспоненты — log1p(abs(error)/5 mm), согласованный со старой кривой
при 0/80 mm. Остальные слагаемые, multiplier=0,1 и физика сохранены.
Полный протокол: [vertical-precision-ppo.md](vertical-precision-ppo.md).

Фактически выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_precision.py tests/test_vertical_architecture.py
taskset -c 0,1 .venv/bin/python3 -m pytest -q
taskset -c 2 .venv/bin/python3 -m myo.train_vertical_architecture \
  --trial combined --protocol precision --output-root runs/vertical_precision --defer-test
```

Целевые проверки: **8 passed, 2,83 s**. Полный pytest внутри sandbox:
150 passed и один PermissionError в существующем loopback UDP-тесте.
Повтор полной команды вне sandbox: **151 passed, 6 прежних warnings, 42,58 s**.
Проверено точное совпадение физических переходов и прочих reward-компонентов,
цикл 33 заданий, сохранение/загрузка нужной архитектуры и rejection неверной
reward identity. Начальные веса совпадают с предыдущим combined побитово.
Для ошибки 5 mm потеря position reward выросла с 0,003314 до 0,131451.

Обучение завершено: **131 072 transitions, 4063 optimizer steps, 295,7 s**
с validation. Best выбран на 114 688 шагах: validation **1,861 mm, 9/9**;
last **3,278 mm, 7/9**. Дальнейшие фактические команды:

```bash
taskset -c 2 .venv/bin/python3 scripts/evaluate_vertical_precision.py
taskset -c 1 .venv/bin/python3 -m myo.vertical_precision \
  --controller runs/vertical_precision/combined/best.zip --seconds 12
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_vertical_precision.py
```

Все exit 0. Test-сравнение с прежним combined/best: старые пять сценариев
**2,518→3,079 mm, 4/5→5/5**; расширенные одиннадцать
**2,868→3,572 mm, 9/11→9/11**. У новой модели не проходят удержания ±70 mm;
физических срывов у обеих нет. Смещение −30 mm остаётся **−4,952 mm**,
почти на пороге прохода. Убедительного улучшения точности нет.

Оценка подтвердила четыре строгие загрузки checkpoint, побитовое совпадение
начальных весов со старым опытом, воспроизводимый выбор по validation и
**11 точных native-повторов** best test. Headless demo: **12 s**, без срыва,
whole-run RMSE **14,342 mm** со сменами целей. График сохранён и просмотрен;
GUI не проверялся. Веса, JSON и график находятся в игнорируемом
`runs/vertical_precision/combined/`. `py_compile` новых модулей/скриптов и
`git diff --check` прошли. Новых обучений после просмотра test не запускали.

## Диагностика смещения равновесия — 2026-11-07

Read-only проверка сохранённого Muon, без переобучения и изменений физики.
Inline Python через `.venv/bin/python3` с affinity `taskset -c 0`:
`VerticalMuscles.reset(q)` и 200 native steps с постоянным исходным excitation
для q=−60/−30/0/+30/+60 mm; затем `load_policy` и по 200 deterministic
`model.predict`/`VerticalControlEnv.step` для девяти hold-целей от −60 до +60 mm
с шагом 15 mm. Для цели −30 mm отдельно проверены старты −40 и −20 mm.
Новые исходные состояния задавались только через штатный reset; ни один
переход или сила не корректировались. Результаты:
`runs/vertical_architecture/equilibrium_diagnostic.json`.

Постоянная сбалансированная команда удержала все пять высот; максимальный
дрейф менее 1e−8 mm за 4 s, численная погрешность. Muon при −30/0/+30 mm
даёт равновесия **−35,211 / −0,188 / +34,337 mm**. Два дополнительных старта
для цели −30 mm сходятся к **−35,211 mm**, конечные скорости порядка 1e−10 m/s.
При смещённом равновесии верхняя/нижняя силы **20,215 / 10,405 N**,
разность **9,81 N** равна mg. Это установившееся смещение, не недостаток силы
или продолжающийся переход. На промежуточных hold-целях ошибки больше, чем
на train-hold −60/0/+60 mm. Проверка не устанавливает причинную роль редкой
сетки целей: это гипотеза для отдельной абляции. Validation-hold только на 0
не проверяет постоянное удержание других высот. Потеря сырой position reward
при ошибке 5 mm **0,003314**, но это не доказательство, что effort делает
такое смещение оптимальным. Новые обучения не запускались.

Повтор отчётного скрипта exit 0; таблица равновесий добавлена в
[vertical-architecture-ppo.md](vertical-architecture-ppo.md).

## Архитектура и optimizers собственного PPO — 2026-11-07

Опыт начат 2026-11-06, завершён 2026-11-07. Отдельные таблицы для активации,
глубины, optimizer и их комбинации, кривые и ограничения:
[vertical-architecture-ppo.md](vertical-architecture-ppo.md).
Это нативный PPO-позиционер на механике 4, не MuscleMimic imitation:
50 Hz control, 1 kHz физика, независимое упругое сухожилие, FIFO 40 ms,
activation dynamics 15/50 ms. Награда, входы и Beta-команды не менялись.

Фактические команды обучения (первые шесть выполнялись параллельно):

```bash
taskset -c 0 .venv/bin/python3 -m pytest -q tests/test_vertical_architecture.py
taskset -c 2 .venv/bin/python3 -m myo.train_vertical_architecture --trial control --steps 131072 --eval-every 8192 --defer-test
taskset -c 3 .venv/bin/python3 -m myo.train_vertical_architecture --trial silu --steps 131072 --eval-every 8192 --defer-test
taskset -c 4 .venv/bin/python3 -m myo.train_vertical_architecture --trial deep --steps 131072 --eval-every 8192 --defer-test
taskset -c 5 .venv/bin/python3 -m myo.train_vertical_architecture --trial radam --steps 131072 --eval-every 8192 --defer-test
taskset -c 6 .venv/bin/python3 -m myo.train_vertical_architecture --trial rmsprop --steps 131072 --eval-every 8192 --defer-test
taskset -c 7 .venv/bin/python3 -m myo.train_vertical_architecture --trial muon --steps 131072 --eval-every 8192 --defer-test
taskset -c 2 .venv/bin/python3 scripts/train_vertical_combined.py
taskset -c 0,1 .venv/bin/python3 -m pytest -q
taskset -c 0 .venv/bin/python3 scripts/benchmark_vertical_native_optimizers.py
taskset -c 0 .venv/bin/python3 scripts/evaluate_vertical_architecture.py --include-combined
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_architecture.py
taskset -c 1 .venv/bin/python3 -m myo.vertical_control --controller runs/vertical_architecture/muon/best.zip --seconds 12 --targets .06 -.06 0 --hold-seconds 4
.venv/bin/python3 -m py_compile src/myo/optimizer_muon.py src/myo/train_vertical_architecture.py scripts/train_vertical_combined.py scripts/evaluate_vertical_architecture.py scripts/report_vertical_architecture.py scripts/benchmark_vertical_native_optimizers.py tests/test_vertical_architecture.py
git diff --check
```

Все команды exit 0. Targeted pytest: **6 passed**, **2,50 s**.
Полный pytest с разрешённым существующим loopback UDP: **149 passed**,
шесть прежних предупреждений, **60,59 s**. В этой серии нового sandbox-failure
нет: полный набор сразу запущен вне sandbox по ранее установленному ограничению
локального UDP. Для всех шести конфигураций проверены PPO update, перенос
архитектуры и optimizer moments, а также совпадение следующего обновления после
загрузки при одинаковых градиентах/LR. Последнее защищает смешанный Muon/Adam
от потери связи внутренних optimizer с восстановленными группами и состояниями.

Шесть однофакторных опытов и одна комбинация: **131 072 transitions на опыт**,
**917 504 всего**, seed=0, с нуля. Сравниваются 2×128 Tanh Adam; SiLU;
4×128 Tanh; RAdam; RMSprop; PyTorch Muon+Adam fallback. Одинаковые исходные
weights всех пяти неглубоких сетей подтверждены SHA256. У deep и combined
тоже одинаковые исходные weights, но SiLU меняет вычисление активаций.
Контроль содержит **37 253**, глубокие сети — **103 301** параметр.
Общие PPO параметры/версии/physical contract совпадают; LayerNorm не добавлен.

Для каждого опыта выполнено ровно 128 rollout по 1024 transitions, без остановки
по плато. Validation каждые 8192. Из-за target KL=0,03 реальное число minibatch
optimizer updates различается; оно сохранено отдельно, не подменяется числом
эпох SB3. LR=0,0003 общий, отдельного подбора под optimizer здесь не было.
Комбинация 4×128 SiLU RMSprop выбрана только после завершения независимых
SiLU/deep/RMSprop и их выигрыша по validation над контролем. Основания выбора
сохранены до обучения в `combination_protocol.json`. Все семь выборов best
зафиксированы до первых test-прогонов в `frozen_selection.json`.

| Опыт | Best validation steady, mm; pass | Test best steady, mm; pass | Test full, mm | Test last steady, mm; pass |
| --- | --- | --- | ---: | --- |
| control | 3.71; 4/5 | 3.99; 4/5 | 8.50 | 3.99; 4/5 |
| silu | 2.10; 5/5 | 4.27; 3/5 | 8.58 | 8.82; 1/5 |
| deep | 3.13; 5/5 | 2.92; 4/5 | 7.54 | 2.65; 4/5 |
| radam | 10.88; 1/5 | 8.61; 2/5 | 12.51 | 8.61; 2/5 |
| rmsprop | 2.45; 5/5 | 5.18; 4/5 | 10.05 | 7.24; 2/5 |
| muon | 1.81; 5/5 | 2.44; 4/5 | 7.76 | 2.44; 4/5 |
| combined | 1.94; 5/5 | 2.52; 4/5 | 7.95 | 5.06; 3/5 |

Steady — средняя RMSE последней секунды по пяти сценариям; full — вся
четырёхсекундная траектория. Приёмка: |position error|≤5 mm и |velocity|≤0,03 m/s
не менее 90% последней секунды, без physical failure. У всех best test-моделей
в этом опыте физические срывы отсутствовали. Полные траектории и покейсные
результаты сохранены; средние не подменяют строгую приёмку. Ни одна модель
не прошла 5/5 test. Единственная проблема Muon/deep/combined — hold −30 mm
со смещением **5,21 / 5,39 / 5,32 mm** соответственно. У SiLU/RMSprop меньше
ошибка удержаний, но хуже перенос на новые цели движения. Вмешательства
в состояние физики или учительских возбуждений не было.

Muon best совпал с последним checkpoint: фиксированный бюджет не доказывает
плато. SiLU/RMSprop/combined ухудшились после лучших checkpoints. Увеличение
глубины одновременно увеличивает ёмкость; опыт не отделяет этот эффект от
глубины при одинаковом числе параметров. Все результаты — один seed и один LR.

Независимый аудит: **21** строгая загрузка initial/best/last, **35** точных native
replay test-траекторий по записанным возбуждениям, повтор validation и проверка
best selection. Проверены равенство native q/v/time, physical/action/source
contracts и optimizer step counters. Test выполнен для best и last после
окончания отбора. Отчёт: `runs/vertical_architecture/independent_evaluation.json`.

Отдельный kernel benchmark: 10 прогревочных steps и 30 чередующихся замеров
на одном CPU thread, одинаковые начальные параметры и синтетические gradients;
без forward/backprop, clipping и физики. Median optimizer.step:
Adam **0,799 ms**, RAdam **1,251 ms**, RMSprop **0,563 ms**, Muon **71,693 ms**.
Muon использует PyTorch bfloat16 NS; это не проверенная численная копия Optax.
Дополнительный inline Python с `torch.utils.benchmark.Timer(...).blocked_autorange`
на том же CPU измерил `128×128 @ transpose`: float32 **0,121 ms**, bfloat16
**1,008 ms**, отношение **8,31**. PyTorch сообщает capability AVX2. Этот замер
включён также в скрипт для воспроизведения. Это вклад dtype/backend, не доказанное
ускорение полного Muon при замене NS на float32: такой controller не обучался.
Wall time обучения не является чистым kernel benchmark: опыты работали
параллельно и имели разное число optimizer steps из-за target KL.

Headless demo Muon через публичный CLI закончил **12 s** без physical failure;
общая RMSE **14,25 mm** включает переходы между +60/−60/0 mm и не равна
steady RMSE. Результат сохранён в `headless_demo.json`. Новое GUI не проверялось.
PNG/SVG экспортированы и просмотрены. Веса и rollout остаются в ignored
`runs/vertical_architecture`; production defaults и прежние checkpoints не менялись.

## Adam против Muon на MuscleMimic — 2026-11-06

Протокол, таблицы, test checkpoint comparison и графики:
[vertical-mimic-optimizers.md](vertical-mimic-optimizers.md).
Меняется только optimizer на механике 4: Adam (upstream AdamW с decay=0,
eps=1e−5) вместо Muon. Сохраняются LR=0,0004, сеть 4×256, seed=0, reward,
нормализация, GAE, native-физика, 128 сред, 20 шагов, 32 minibatch и одна эпоха.
128 PPO-итераций = 327 680 transitions = 4096 optimizer steps.
Побитово проверены одинаковые исходные params/run_stats; initial validation,
общие training settings, physical contract и версии библиотек совпадают.

Фактические команды:

```bash
taskset -c 0,1 .venv/bin/python3 -m pytest -q tests/test_vertical_mimic.py
.venv/bin/python3 -m myo.train_vertical_mimic --variant 4 --optimizer adam --output-dir runs/vertical_mimic_adam/variant_4 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --seed 0 --cpu-threads 2
taskset -c 4,5 .venv/bin/python3 -m pytest -q
taskset -c 4,5 .venv/bin/python3 scripts/evaluate_vertical_mimic.py --root runs/vertical_mimic_adam --variants 4 --checkpoint-progress
.venv/bin/python3 scripts/benchmark_vertical_mimic_optimizers.py
taskset -c 0,1 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_mimic_optimizers.py
.venv/bin/python3 -m py_compile src/myo/train_vertical_mimic.py scripts/benchmark_vertical_mimic_optimizers.py scripts/report_vertical_mimic_optimizers.py tests/test_vertical_mimic.py
git diff --check
```

Targeted pytest: **5 passed**, 11,11 s. Полный pytest: **143 passed**,
шесть прежних warnings, 56,14 s. Первый полный запуск внутри sandbox:
142 passed и один failure из-за запрета существующего loopback UDP-сокета;
повтор вне sandbox прошёл. Проверяется перенос обоих разных optimizer states,
а для Muon — совместимость с точно закреплённым прежним trainer hash.
Неизвестные hash и несовместимые physical/source/weight contracts не разрешаются.

Обучение Adam завершилось за **393.74 s**. Лучший validation
checkpoint — iteration 48, q RMSE **30,91 mm**; last 128 — **48,67 mm**.
Test best: **29,78 mm**, **0,0639 m/s**, completion **5/5**, strict **0/5**.
Для прежнего Muon при том же бюджете: best/last validation **18,16 mm**,
test **20,62 mm**, **0,0522 m/s**, completion **5/5**, strict **0/5**.
Adam точнее в отложенном статическом hold (13,92 против 22,80 mm),
Muon — на четырёх moving clips. Один seed и один LR не доказывают
превосходства optimizer в общем случае.

По вопросу пользователя после обучения дополнительно оценены initial и last
на test: **94,24 → 53,79 mm**; validation-best 48 даёт **29,78 mm**.
Таким образом, есть обучение относительно старта и деградация после лучшего
checkpoint. Это post-hoc диагностика трёх checkpoints, не test-based selection.
Команда исполняла `load_checkpoint` и `evaluate_mimic(..., TEST_MOTIONS)`
для initial/last; затем тот же путь повторён через `--checkpoint-progress`.
Отчёты `initial_test.json`, `last_test.json`, `test_progress.json`
сохранены рядом с основным `test.json`.

Независимый аудит: **3** строгих загрузки,
**5** точных native replay; test-метрики повторились.
Проверены best selection по validation, direct actions, delivered excitation,
activation и native q/v без подмены механики.

Одинаковый готовый batch (2560 transitions), одна архитектура/инициализация,
шесть чередующихся замеров каждого optimizer после отдельной JAX-компиляции:
медиана полного PPO-update Muon **2.2897 s**,
Adam **0.1961 s**, отношение **11.68**.
Из замера исключены сбор опыта и validation; это полный loss/backprop/update,
не отдельный optimizer kernel. Параллельный native-аудит работал на других
CPU cores; частоты/тепловой режим не фиксировались. Отношение wall time старого
и нового обучения не является чистой оценкой optimizer: старые четыре варианта
обучались одновременно. Все сырые времена сохранены в `update_benchmark.json`.

Веса/траектории/PNG/SVG остаются в ignored `runs/vertical_mimic_adam`.
Windows/GPU и новое GUI не проверялись; изменение касается headless PPO-опыта.

## Перенос MuscleMimic на вертикальный стенд — 2026-11-06

Протокол, различия с исходной конфигурацией, таблицы и графики —
[vertical-musclemimic.md](vertical-musclemimic.md).
Исполняются оригинальные JAX `networks.py`, `optimizer.py`, `loss.py` и
`rollout_buffer.py` из commit `47b653db2bce25de834360d2ee6b2dd88142bd78`.
Публичные исходники и LICENSE подготовлены в игнорируемом
`data/musclemimic_methodology`, checksums закреплены в
`configs/vertical_mimic_sources.json`. Чужих weights, моделей и motion capture нет.

Фактические команды (четыре variant-команды выполнялись параллельно):

```bash
uv pip install --python .venv/bin/python3 'jax==0.7.2' 'flax==0.12.0' 'optax==0.2.6' 'distrax==0.1.7'
taskset -c 0,1 .venv/bin/python3 -m pytest -q
taskset -c 2,3 .venv/bin/python3 -u -m myo.train_vertical_mimic --variant 1 --output-dir runs/vertical_mimic/variant_1 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --cpu-threads 2
taskset -c 4,5 .venv/bin/python3 -u -m myo.train_vertical_mimic --variant 2 --output-dir runs/vertical_mimic/variant_2 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --cpu-threads 2
taskset -c 6,7 .venv/bin/python3 -u -m myo.train_vertical_mimic --variant 3 --output-dir runs/vertical_mimic/variant_3 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --cpu-threads 2
taskset -c 8,9 .venv/bin/python3 -u -m myo.train_vertical_mimic --variant 4 --output-dir runs/vertical_mimic/variant_4 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --cpu-threads 2
taskset -c 0,1 .venv/bin/python3 -u scripts/evaluate_vertical_mimic.py --variants 1 --output runs/vertical_mimic/independent_1.json
taskset -c 2,3 .venv/bin/python3 -u scripts/evaluate_vertical_mimic.py --variants 2 --output runs/vertical_mimic/independent_2.json
taskset -c 4,5 .venv/bin/python3 -u scripts/evaluate_vertical_mimic.py --variants 3 --output runs/vertical_mimic/independent_3.json
taskset -c 0,1 .venv/bin/python3 -u scripts/evaluate_vertical_mimic.py --variants 4 --output runs/vertical_mimic/independent_4.json
taskset -c 0,1 .venv/bin/python3 scripts/demo_vertical_mimic.py --controller runs/vertical_mimic/variant_1/best.msgpack
taskset -c 2,3 .venv/bin/python3 scripts/demo_vertical_mimic.py --controller runs/vertical_mimic/variant_4/best.msgpack
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_mimic.py
git diff --check
```

Все финальные команды exit 0. Полный pytest вне sandbox для существующего
loopback UDP-теста: **142 passed**, шесть предупреждений Gymnasium/SB3,
**95,13 s**. В первом sandbox-прогоне UDP-сокет был запрещён: 140 passed и один
такой failure до добавления reward-parity регрессии. Вне sandbox набор прошёл.
Проверены reference-reset без teacher activation, preview и конец клипа,
прямой Gaussian→excitation mapping, native transport 40 ms, границы GAE,
PPO-update, shape двух actions, сериализация и строгая загрузка checkpoint.
Отдельная регрессия исполняет арифметику исходного `MimicReward` через AST:
покомпонентное xyz-среднее, включая нулевые координаты, совпадает с адаптером.

Основной опыт: **327 680 transitions на вариант**, суммарно **1 310 720**,
seed=0, CPU, четыре скрытых слоя 256 вместо 1024 у закреплённого source-config.
Полный source-размер доступен через CLI; замер с 32 средами дал 136,65/140,90 s
на первые два updates у 4×1024 против 2,93/2,74 s после компиляции у 4×256.
Опубликованный 16-слойный checkpoint, Warp, 8192 среды и миллиардный бюджет
не воспроизведены. Четыре основные policy обучены с нуля; чужих возбуждений,
predictor и градиента через физику нет. Частота controller 100 Hz, physics 1 kHz.

Итоговые test mean position RMSE: **11,58 / 10,75 / 18,97 / 20,62 mm**.
Все четыре модели закончили **5/5** клипов по исходному широкому порогу 25 cm,
но строгую приёмку (полный клип, q RMSE ≤10 mm и v RMSE ≤0,05 m/s)
прошли только **2/5, 2/5, 1/5, 0/5**. Новое статическое удержание +20 mm
не прошло ни у одной. При stochastic actions строгих успехов 0/5 у всех;
демо использует средние выходы policy. Это частично выученное слежение,
не подтверждение произвольного управления ускорением или готового D1.
Выполнимость высокой точности на механике 1 отдельно показывает диагностический
reference-контроллер: **5/5**, mean q RMSE **0,40 mm**. Он не обучает PPO.

Четыре независимых отчёта сведены в `runs/vertical_mimic/independent_evaluation.json`
с hashes частей: **12** строгих загрузок initial/best/last и **20** точных native
replay по записанным excitations, включая delivered/activation, q/v и время.
Повторены test-метрики и проверен отбор best исключительно по validation.
Main-trial summaries/versions/source snapshots — в `runs/vertical_mimic`;
checkpoints и данные остаются ignored. Прямого количественного сравнения с
прежней acceleration-задачей как однофакторной абляцией нет.

Предварительные сбои scalar shape и NumPy JSON-типов исправлены и покрыты
регрессиями. Отдельный pilot с квадратом нормы вместо xyz mean остановлен
до test: 46/27/26/13 полных updates, **286 720** завершённых transitions,
архив `runs/vertical_mimic_site_mean_pilot`; в итоговые веса он не переносился.
Его стоимость, начальные smoke/benchmarks не входят в основной бюджет выше.

Headless demo: оба закончились без физического срыва за **6,20 s**;
q RMSE первого test-клипа **9,15 mm** у варианта 1 и **20,43 mm** у варианта 4.
PNG/SVG сравнений сохранены в `runs/vertical_mimic`. Новое GUI и Windows/GPU
в этом опыте не проверены. Протокол работает локально без cloud tracking.

## Задания ускорения через 40 ms — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_scheduled.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/run_vertical_scheduled.py > runs/vertical_scheduled_ppo.log 2>&1
.venv/bin/python3 scripts/evaluate_vertical_scheduled.py > runs/vertical_scheduled_ppo_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_scheduled.py
.venv/bin/python3 scripts/demo_vertical_scheduled.py --controller runs/vertical_scheduled_ppo/variant_4/best.zip > runs/vertical_scheduled_ppo_demo.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_scheduled.py src/myo/train_vertical_scheduled.py scripts/run_vertical_scheduled.py scripts/evaluate_vertical_scheduled.py scripts/report_vertical_scheduled.py scripts/demo_vertical_scheduled.py tests/test_vertical_scheduled.py
git diff --check
git check-ignore runs/vertical_scheduled_ppo/summary.json runs/vertical_scheduled_ppo/variant_4/best.zip
```

Финальные команды exit 0. Первые три проверки — 3 passed, 4,98 s;
после регрессии отбора — **4 passed**, **3,85 s**. Финальный полный набор
вне sandbox для существующего loopback UDP-теста — **138 passed**, шесть
предупреждений Gymnasium/SB3, **40,71 s**. Проверены отдельная issued/due FIFO,
оценка задания на правильном интервале, отсутствие невыданного будущего во
входе, native-моторная задержка/активация, опустошение очереди перед truncation,
неуспех goal-blind удержания, PPO-update и несовместимость со старым task.

Сеть теперь получает прямые ускорения, без цели положения и PD-эталона:
команда из t относится к среднему ускорению t+40…t+60 ms, reward вычисляется
в t+60 ms. Во входе три уже выданных задания на текущий интервал и через
20/40 ms; итого **7/9/13/15** признаков. Цель не вычисляется из будущего
симулированного состояния. Reward: Gaussian ошибки среднего ускорения с
масштабом 0,5 m/s², исходные малые effort/change и failure; бонуса за
нулевую скорость нет. Физика, груз 1 kg и активации прежние.

Семь фиксированных train-профилей, пять validation и пять test, без перебора
сидов. Знакочередующиеся команды A=0,5…1 m/s² с базовой лобой 100–200 ms,
два сбалансированных цикла и два шага для завершения последних заданий.
Профиль успешен при RMSE≤0,25 m/s² и ≥80% интервалов в допуске 0,35 m/s²,
без физического падения. Все переходы команд входят в метрику. Максимальный
бюджет 131072 на механику, остановка также по плато/повторной готовности.

В первоначальном запуске выявлен дефект отбора: один нулевой успех с RMSE
0,414 скрывал улучшение движений до RMSE 0,399 без порогового успеха.
Отбор/остановка исправлены: failures, полная готовность, mean RMSE,
passed только при равенстве. Критерий изменён до test обученных PPO. Первый запуск
прерван SIGINT, exit 130; **376832** выполненных шагов и точные исходники
сохранены в `runs/vertical_scheduled_threshold_selection/`, PPO test не вычислялся.
Ветки 1/4 повторены. У веток 2/3 passed всегда оставался нулём, поэтому
порядок и момент остановки не изменились; их **196608** шагов переиспользованы
с исходными metadata и hash trainer из архива, без переписывания происхождения.

Итоговые четыре trial содержат **401408** переходов среды, из них **204800**
выполнены в финальном запуске. С учётом первого запуска — **581632** реально
выполненных обучающих перехода. Wall time финального запуска **460,97 s**;
CPU, до четырёх процессов по одному torch-потоку, seed 0. Все четыре остановлены
по плато. Best: **32768/73728/24576/81920**, всего шагов в trial:
**73728/122880/73728/131072**. Не менялись сеть 128×128 Tanh, Beta-excitations
и исходные hyperparameters PPO; предиктора и teacher actions нет.

Test PPO: **0/5, 0/5, 0/5, 1/5**, mean acceleration RMSE
**0,671 / 0,697 / 1,027 / 0,436 m/s²**, физических падений нет.
Успешных ненулевых test-профилей **0/16**; прошёл только нулевой профиль полной
механики. При этом её коэффициент cov(actual,due)/var(due) **0,674** —
частичная реакция на команды есть, но точное исполнение не освоено.
Постоянное удержание даёт **1/5** во всех механиках, ошибки
**0,537/0,541/0,551/0,548 m/s²**. Простая силовая инверсия:
**5/5, 5/5, 1/5, 1/5**, **0,083/0,123/0,322/0,379 m/s²**.
Это диагностические baseline, не обучающие метки; инверсия не моделирует
точно будущие активацию/compliance и не устанавливает оптимум механик 3/4.

Силовые baseline на test-сценариях предварительно проверялись для оценки
выполнимости. `summary.json`: status `complete`, выбор всех четырёх best
зафиксирован до вычисления test обученных PPO.
`independent_evaluation.json`: status `passed`, **12** строгих initial/best/last
загрузок, повторены отбор, initial/last validation, train/validation/test,
native replay и исходные источники переиспользованных веток. **20** test-траекторий
проверены независимо по выданным/действующим заданиям, Δv/Δt, длительности
и точному совпадению native q/v/time. Общие префиксы повторного/первого запуска
совпали точно по physical validation/PPO logs/rollout audits:
**65536/122880/73728/114688** шагов. В rollout audit нет команд вне [0,1].

Headless demo полной механики прошло весь test-профиль **1,44 s**, без падения,
RMSE **0,412 m/s²**, без автоматического повторного reset. Новый GUI не запускался.
Два графика PNG/SVG экспортированы и просмотрены. Протокол и таблицы — в
[vertical-scheduled-ppo.md](vertical-scheduled-ppo.md). Старые физика, predictor
и checkpoints не менялись; новая задача не является чистой абляцией одного
тайминга относительно прежнего PD-опыта. Один seed ограничивает выводы.
Сгенерированные веса и отчёты остаются ignored; внешних сервисов/новых assets нет.

## PPO с наградой за ускорения — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_acceleration.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_vertical_acceleration --variant 4 --objective position --max-steps 8192 --min-steps 8192 --output-dir runs/vertical_acceleration_control_preflight > runs/vertical_acceleration_control_preflight.log 2>&1
.venv/bin/python3 scripts/run_vertical_acceleration.py > runs/vertical_acceleration_ppo.log 2>&1
.venv/bin/python3 scripts/evaluate_vertical_acceleration.py > runs/vertical_acceleration_ppo_evaluation.log 2>&1
.venv/bin/python3 scripts/audit_vertical_acceleration_reward.py > runs/vertical_acceleration_reward_audit.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_acceleration.py
.venv/bin/python3 scripts/demo_vertical_acceleration.py --controller runs/vertical_acceleration_ppo/variant_4/best.zip --seconds 12 > runs/vertical_acceleration_ppo_demo.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_acceleration.py src/myo/train_vertical_acceleration.py scripts/run_vertical_acceleration.py scripts/evaluate_vertical_acceleration.py scripts/audit_vertical_acceleration_reward.py scripts/report_vertical_acceleration.py scripts/demo_vertical_acceleration.py tests/test_vertical_acceleration.py
git diff --check
git check-ignore runs/vertical_acceleration_ppo/summary.json runs/vertical_acceleration_ppo/variant_4/best.zip
```

Команды exit 0. Новые регрессии — **3 passed**, **1,90 s**. Полный набор
вне sandbox (существующий loopback UDP-тест) — **134 passed**, четыре прежних
предупреждения Gymnasium/SB3, **34,23 s**. Проверены знак и среднее ускорение,
PD-эталон из состояния до перехода, неизменный native-переход, сохранение
транспортной задержки и постепенной активации, PPO-update и отказ переносить
checkpoint в среду с позиционной наградой. Новая награда заменяет только
позиционное слагаемое; скорость, effort, изменение команды и failure сохранены.

Эталон `a_ref = 28*(target-q_before)-9*v_before`, реальное ускорение
`(v_after-v_before)/elapsed_time`, масштаб 2,24 m/s². PD-часть heuristic без
preview служит инженерным заданием ускорения. Сеть получает прежние состояние
и цель положения. Модели динамики, градиента через физику и regression loss нет:
actor/critic обучаются настоящим PPO/GAE. Обновление reward не делает действие
мгновенным; первые 40 ms у механик 3/4 по-прежнему независимы от новой команды.

Четыре policy с нуля, seed 0, actor/critic 128×128 Tanh и исходные hyperparameters.
До обучения тензоры каждой точно совпали с исходным initial checkpoint.
Дополнительный контрольный запуск **8192 шагов** с позиционной наградой точно
повторил первый блок исходной механики 4: физические метрики, PPO losses и
восемь rollout audits. Контрольные результаты взяты из `runs/vertical_ppo/`,
его hash закреплён. Результаты дообучения из sweep сюда не подмешаны.

Основная серия — **475136 переходов среды по 20 ms**, **475,68 s** wall time,
четыре локальных процесса по одному torch-потоку. Механики 1/2/3 дошли до
предела **131072**; их плато не установлено. Полная механика 4 остановилась
после **81920** по шести проверкам без существенного улучшения. Best на шагах
**131072 / 131072 / 122880 / 32768**, все выбраны по position-validation
до открытия test, не по ошибке ускорения.

Test: по **1/5** успехов у всех четырёх; mean last-second RMSE
**9,315 / 19,485 / 22,891 / 16,467 mm**. Исходный position-PPO:
**5/5, 5/5, 2/5, 3/5**, **0,359 / 2,887 / 6,256 / 4,213 mm**.
Новая схема хуже в этом запуске; это не утверждение о невозможности PPO
обучаться по ускорению вообще. Выбранные модели прошли test без физических
падений, но точное управление не освоили. Непрерывный headless-загрузчик полной
механики прошёл 12 s с +80/−80/0 mm без reset/падения; полный RMSE с переходами
**34,794 mm**. GUI этого нового загрузчика не запускался.

`summary.json`: status `complete`. `independent_evaluation.json`: status
`passed`, **20** строгих загрузок новых/контрольных checkpoint. Повторены
initial/best/last, initial weights, выбор best, last validation,
validation/test/switches обеих схем, источник и контрольный префикс.
В rollout audit нет команд за [0,1].

`reward_audit.json`: status `passed`. Команды **40** детерминированных test-эпизодов
перепроиграны в native-среде с новой наградой, время/q/v совпали точно.
Выполнены ещё **40** test-эпизодов со стохастическими действиями, fixed seed 0,
без обучения и физических падений. Полный acceleration RMSE у новых моделей
меньше, но steady acceleration RMSE хуже. Средняя новая raw-награда при
детерминированных командах выше у исходных policy, при stochastic seed 0 —
у новых. Например, механика 4: deterministic **0,9787 → 0,9321**,
stochastic **0,6480 → 0,7379**. Последние обучающие распределения заметно
сузились, средняя нижняя команда приблизилась к нулю. Это основание проверить
влияние шума на поиск, а не доказательство единственной причины неудачи.
Один seed и разные посещаемые состояния ограничивают вывод.

Два графика PNG/SVG экспортированы и просмотрены. Формулы, таблицы и разбор —
в [vertical-acceleration-ppo.md](vertical-acceleration-ppo.md). Источники прежней
физики, predictor и policy не менялись; веса/журналы остаются ignored.

## Однофакторный подбор PPO на вертикальном стенде — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_sweep.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/run_vertical_sweep.py > runs/vertical_ppo_sweep.log 2>&1
.venv/bin/python3 scripts/evaluate_vertical_sweep.py > runs/vertical_ppo_sweep_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_sweep.py --output docs/vertical-ppo-sweep.md
.venv/bin/python3 scripts/demo_vertical_sweep.py --controller runs/vertical_ppo_sweep/variant_4/control/best.zip --seconds 12 > runs/vertical_ppo_sweep_demo.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_sweep_env.py src/myo/train_vertical_sweep.py scripts/run_vertical_sweep.py scripts/evaluate_vertical_sweep.py scripts/report_vertical_sweep.py scripts/demo_vertical_sweep.py tests/test_vertical_sweep.py
git diff --check
git check-ignore runs/vertical_ppo_sweep/summary.json runs/vertical_ppo_sweep/variant_4/control/best.zip
```

Команды exit 0. Три новые регрессии — **3 passed**, 2,03 s; полный набор
вне sandbox для существующего loopback UDP-теста — **131 passed**, четыре
предупреждения Gymnasium/SB3, **31,61 s**. Проверяются независимость reward
от физического перехода, отсутствие мутации общего reward, сохранение весов
и моментов Adam при смене параметров, действительная смена buffer gamma/lambda,
размера rollout и schedules, фактические updates и строгий перенос checkpoint.
В матрице каждое изменение относится ровно к одному фактору.

Завершены **48 ветвей**: 16 режимов, включая продолженный контроль, × механики
2/3/4. По **32768 новых переходов среды по 20 ms**; всего **1 572 864**,
**109 198** шагов Adam, wall time оркестратора **2066,48 s**. Факторы проходят
последовательно; три независимые механики выполняются до трёх локальных
процессов, каждый с одним torch-потоком. Исходная механика и predictor не
менялись. Во всех ветвях своей механики один best-родитель, его Adam и seed 0,
свежий reset и одинаковое начало цикла девяти train-задач. Ранней остановки нет.
Это локальные продолжения, не сравнение с нуля и не комбинация улучшений.
При изменении gamma/GAE/reward critic адаптируется из исходного режима.

Лучшие по validation изменения — ширина позиционной награды 20 mm для механик
2/3 и clipping 0,1 для механики 4. Их test RMSE последней секунды —
**1,231 / 3,741 / 2,855 mm**, у продолженного контроля —
**2,075 / 4,535 / 4,473 mm**. Число успешных test-случаев этих ветвей и
контроля одинаково: **5/5, 3/5, 3/5**. Некоторые другие настройки полной
механики дают 4/5 test; ни одна не дала всех 5/5 validation и test.
У механик 3/4 оставшиеся непройденные test-цели выбранных ветвей — ±30 mm,
ошибки 5,36–5,92 mm при допуске 5 mm. Все выбранные checkpoint прошли
validation/test без физических падений. Best механик 2/3 найден на конце
бюджета, поэтому плато для них не установлено. Один seed и фиксированный
набор задач не устанавливают статистический оптимум гиперпараметров.

`runs/vertical_ppo_sweep/summary.json`: status `complete`. Выбор всех весов
зафиксирован **до первого test**. Независимый отчёт
`independent_evaluation.json`: status `passed`, строго загружены **96**
best/last checkpoint и три исходных родителя. Повторены validation для обоих
снимков, test/switches для best, выбор best из истории, параметры PPO/буфера,
счётчики переходов/Adam и hash весов. В сохранённом аудите нет команд за [0,1].
Для сравнения exploration STD сохранены одинаковые причинные probe-наблюдения
родительской policy. Контроль механик 2/3 точно повторил значения history/audit
последовательного preflight; архив `vertical_ppo_sweep_sequential_preflight`
в итоговые 48 ветвей не включён.

Новый загрузчик расширенного контракта прошёл headless 12 s полной механики
с целями +80/−80/0 mm без reset и падения; RMSE с переходами **17,971 mm**.
Это другая метрика, чем установившаяся ошибка таблиц. В этом опыте новый GUI
не запускался. Три графика PNG/SVG экспортированы и просмотрены; десять
таблиц, протокол, actual updates, best/last и ограничения — в
[vertical-ppo-sweep.md](vertical-ppo-sweep.md). Все веса/журналы остаются ignored;
исходные checkpoint сохранены. Новых assets, облачных запусков и сервисов нет.

## Прямой PPO на вертикальном стенде — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_control.py
.venv/bin/python3 -m myo.train_vertical_ppo > runs/vertical_ppo.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/evaluate_vertical_ppo.py > runs/vertical_ppo_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_vertical_ppo.py
.venv/bin/python3 -m myo.vertical_control --controller runs/vertical_ppo/variant_4/best.zip --seconds 12 > runs/vertical_ppo_demo.log 2>&1
.venv/bin/python3 -X faulthandler -m myo.vertical_control --controller runs/vertical_ppo/variant_4/best.zip --view --seconds 0.3 > runs/vertical_ppo_viewer.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_control.py src/myo/train_vertical_ppo.py scripts/evaluate_vertical_ppo.py scripts/plot_vertical_ppo.py tests/test_vertical_control.py
git diff --check
```

Рабочие команды exit 0. Три новых регрессии — **3 passed**, 4,39 s;
финальный полный набор вне sandbox (нужен существующему UDP-тесту) —
**128 passed**, четыре предупреждения Gymnasium/SB3, **36,17 s**.
Проверяются точное совпадение native-переходов с обёрткой, независимая
задержка/активация, смена цели без reset, отказ считать удержание без цели
или раннее падение успехом, PPO-update, сериализация отчёта и перенос
checkpoint с отказом при другой механике. Ошибки пустых reset options и
float32 в JSON были исправлены на подготовке до рабочего обучения.

Исходная физика вертикального стенда и предиктора не менялась. Четыре policy
с нуля: actor/critic 128×128 Tanh, прямые Beta-excitations, PPO по награде
за положение/скорость и малым затратам. Предиктора и размеченных действий
эвристики нет. Seed 0, локальный CPU, один torch-поток. Девять фиксированных
train-эпизодов по 4 s, пять validation и пять test, отдельная проверка
смены команд. Все параметры и reward сохранены в metadata и
[vertical-ppo.md](vertical-ppo.md).

Завершено **311 296** переходов за **706,69 s**, status `complete` в
`runs/vertical_ppo/summary.json`. Механики 1/2: 32768/65536 шагов,
остановка после повторных 5/5 validation. Механики 3/4: 98304/114688,
остановка по плато, лучшие validation 3/5 и 4/5.

У выбранных моделей test пройден **5/5, 5/5, 2/5, 3/5**, средний RMSE
последней секунды **0,359 / 2,887 / 6,256 / 4,213 mm**. Это средние
по случаям, не замена требования прохождения каждого случая. Падений у
выбранных моделей на validation/test нет. Известные train-случаи:
**9/9, 9/9, 8/9, 6/9**. Полное освоение delayed-вариантов не установлено.

Независимая оценка `independent_evaluation.json`, status `passed`:
загружены **12** initial/best/last checkpoint, проверены hash/контракты,
выбор весов по падениям/успехам/ошибке, повторены validation/test/switches.
В PPO buffers не было команд вне [0,1]. Все четыре непрерывных 12-секундных
прогона через учебный time limit дошли до конца без падения. При увеличении
постоянного удержания validation с 4 до 12 s результаты 5/5, 5/5, 3/5, 4/5
и ошибки практически не меняются: у delayed-policy устойчивое смещение,
не только недостаточное время достижения. Снимки движения и learning curves
PNG/SVG экспортированы и просмотрены.

Headless CLI полной механики прошёл 12 s с целями +80/−80/0 mm, без
падения, полная position RMSE с переходами **17,906 mm**. Это другая метрика,
чем установившаяся ошибка в таблице выше. Реальный GUI открыт/закрыт за
0,3 s, без segmentation fault, exit 0. Внутри sandbox X11 не открывался;
повтор вне sandbox успешен. После проверки API надписи исправлен enum
`mjGRID_TOPCENTER` на `mjGRID_TOP`. Для уже обученных весов явно проверено
единственное отличие исходника и выполнена совместимость metadata:
`overlay_compatibility.json`, исходник/metadata до правки сохранены,
фактический training source hash не потерян, веса всех 12 файлов неизменны.
После этого повторены строгие загрузки/метрики и полный набор тестов.

Первый незавершённый подготовительный запуск находится отдельно в
`runs/vertical_ppo_setup_incomplete/` и в результаты не включён.
Новых assets и внешних сервисов нет, generated weights остаются ignored.

## Исходный предиктор: бюджет ×10 и меньшие lr — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_tuning.py
.venv/bin/python3 scripts/train_vertical_budget.py > runs/vertical_budget.log 2>&1
.venv/bin/python3 scripts/evaluate_vertical_tuning.py --run runs/vertical_budget > runs/vertical_budget_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_vertical_budget.py
.venv/bin/python3 -m py_compile scripts/train_vertical_budget.py scripts/plot_vertical_budget.py
git diff --check
```

Команды exit 0. Regression контракта/диапазона/задержки — **4 passed**, 1,63 s.
Полный набор повторно не запускался: изменены только скрипты оркестрации,
графиков и документация; runtime физики, наблюдений, сети и сериализации
сохранён. Последний полный набор — **125 passed** при коротком подборе параметров.

Все четыре исходные механики, данные и split сохранены, без истории.
Tanh 128×128, линейный выход, переход 20 ms, BPTT 60 ms. Бюджет каждой
стадии увеличен 1000/2000 → **10 000/20 000 updates**. Проверены lr
0,001 / 0,0003 / 0,0001 / 0,00003. Обучение с начала, те же seed и minibatch;
не заявляется возобновление старого optimizer. **32 checkpoint**, суммарно
**480 000 updates**, **1036,65 s** CPU с двумя torch-потоками. Артефакты —
`runs/vertical_budget/summary.json`, status `complete`.

По validation выбрана пара **0,001 / 0,0003**. Общий итоговый score
**0,86834** против **0,86934** длинного контроля с lr 0,001 — преимущество
меньшего lr всего **0,114%**. Относительно короткого контроля score улучшился
**1,08144 → 0,86834**, на **19,70%**. При неизменном новом родителе BPTT
score за первые 2000 updates **0,94014**, за все 20 000 — **0,86834**.
Лучшие BPTT updates выбранной пары: **0 / 0 / 15500 / 0**; ноль означает
сохранение подготовки, все запланированные updates выполнены.

После фиксации выбора test velocity RMSE на 60 ms —
**0,488 / 0,606 / 0,522 / 0,630 mm/s** против короткого Tanh/linear контроля
**0,695 / 0,854 / 5,999 / 2,795 mm/s**. На 20 ms —
**0,240 / 0,553 / 0,260 / 0,375 mm/s**. Основная часть улучшения получена
и при прежнем lr, за счёт бюджета. Модель остаётся предиктором, не actor.

Независимая проверка `independent_evaluation.json`, status `passed`:
строго загружены **32 checkpoint**, повторены train/validation/test,
train-only нормировки, все решения выбора. Проверен native replay и
Jacobian всех **16** итоговых кандидатов на шести состояниях каждой механики;
до 40 ms производная по новой команде у задержанных вариантов строго нулевая.
У полной механики относительная ошибка Jacobian на 60 ms **0,5247** —
лучше прежних **0,6034**, но всё ещё велика для вывода о пригодности к actor.

Первые 1000 updates всех **16** одношаговых ветвей точно совпали с прежними
журналами: `budget_comparison.json`. Четыре графика PNG/SVG экспортированы
и просмотрены. При lr 0,0001 best механики 3 на последнем BPTT update;
плато не установлено. У механик 2/4 дальнейший BPTT ухудшает validation,
несмотря на снижение train loss. Методика, таблицы и ограничения —
[vertical-budget.md](vertical-budget.md).

## Исходный предиктор: подбор learning rate и активаций — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_tuning.py
.venv/bin/python3 -m myo.train_vertical_tuning > runs/vertical_tuning.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/evaluate_vertical_tuning.py > runs/vertical_tuning_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_vertical_tuning.py
.venv/bin/python3 -m py_compile src/myo/train_vertical_tuning.py scripts/evaluate_vertical_tuning.py scripts/plot_vertical_tuning.py tests/test_vertical_tuning.py
git diff --check
```

Все команды exit 0. Новые случаи **4 passed**; полный набор вне sandbox:
**125 passed**, два прежних предупреждения Gymnasium/SB3, 24,01 s.
Проверены одинаковые линейные начальные веса между активациями, нулевая
производная по новой команде до 40 ms и ненулевая после, сохранение диапазона
и единичной производной Tanh-головы в нуле, перенос и несовместимость checkpoint.

Восстановлены исходные входы минимального стенда без истории: q/v, длины
волокон, активации в механике 4 и дошедшая команда. Четыре прежние механики,
данные и физика не менялись. Нейронный шаг 20 ms; основные горизонты 20/60 ms,
BPTT на трёх переходах. 120/400 ms — дополнительные проверки, не критерий выбора.

Последовательно проверены пять lr каждой стадии, три скрытые активации
и три выходные головы при выбранной скрытой активации. **72 checkpoint**,
199,29 s CPU с двумя torch-потоками, один seed. `runs/vertical_tuning/summary.json`,
status `complete`. По общему validation выбраны lr **0,001 / 0,001**,
**SiLU / Tanh с train-диапазоном**. Test рассчитан после фиксации выбора.
Меньшие lr при этом бюджете общего выигрыша не дали; оптимальность верхней
границы проверенной сетки не установлена.

Независимая проверка — `independent_evaluation.json`, status `passed`:
72 checkpoint, train-only нормировки и выходные границы, все сохранённые
ошибки и решения выбора повторены. Native replay на шести состояниях
каждой механики совпал побитово; измерены Jacobian 36 кандидатов, у задержанных
вариантов влияние текущей команды до 40 ms строго нулевое. Графики PNG/SVG
экспортированы и просмотрены.

У SiLU-linear test velocity RMSE на 60 ms по четырём механикам —
**0,337 / 4,981 / 5,972 / 1,418 mm/s**, у нового Tanh-linear контроля —
**0,695 / 0,854 / 5,999 / 2,795 mm/s**. Общего улучшения нет. Обычный
выход Tanh ограничивает 13–38% отдельных train-каналов полной механики;
масштабированный вариант представляет все train-значения, но не улучшает
test устойчиво. Формальный общий validation winner не рекомендуется
автоматически вместо всех исходных моделей.

У нового Tanh-контроля механик 3/4 выбран update 0 BPTT, несмотря на
уменьшение полной train loss при дальнейших updates. Прежние checkpoints,
обученные с BPTT 120 ms, на test остаются точнее новых в задержанных
механиках. Это не изоляция только горизонта: отличаются также порядок
minibatch и критерий выбора. Сравнение параметров выполнено, но оно не
установило достаточность короткого горизонта или пригодность для actor.
Методика, таблицы, validation-разбор и ограничения — в [vertical-tuning.md](vertical-tuning.md).

## Аудит параметров обучения предиктора — 2026-11-06

```bash
.venv/bin/python3 scripts/audit_tissue_training.py > runs/tissue_training_audit.log 2>&1
.venv/bin/python3 -m py_compile scripts/audit_tissue_training.py
git diff --check
```

Команды exit 0. Результат `runs/tissue_sampling/training_audit.json`, status
`passed`. На копиях выбранных warm-up весов точно воспроизведены норма
градиента и validation score первого исходного BPTT-update всех **12 ветвей**.
Проверены пять learning rate: 0,001 / 0,0003 / 0,0001 / 0,00003 / 0,00001.
Исходные веса, датасет и код обучения не менялись; новых trained checkpoints
нет. Unit-тесты не добавлялись и полный набор повторно не запускался:
изменены только диагностический скрипт и документация, последняя проверка
runtime — 121 passed в следующем разделе.

В полной механике на 1 ms первый update при lr 0,001 повышает loss на всей
train-выборке **0,06210 → 7,38660**, validation score **0,49518 → 2,72564**.
Норма градиента **3,73**, clipping до 10 не действует. С той же начальной
точки и minibatch при lr 0,00003: **0,05045 / 0,48330**. Это локальная
диагностика размера шага, не утверждение об оптимальном постоянном lr.

Измерены вклады групп каналов в loss, насыщение скрытых Tanh на собственной
развёртке, входная коррелированность и native one-step validation на всех
фазах команды. У полной модели 1 ms в первом/втором Tanh насыщено
**16,21% / 5,56%**, у 20 ms — **1,37% / 0,51%**. Доля активаций в общей
validation loss у 20/1 ms — около 44%, но они не входят в критерий выбора.
Выборка warm-up соответствует 53,33 / 13,33 / 2,67 эквивалентным проходам
по окнам при 20/5/1 ms. Все эти наблюдения требуют раздельных проверок причин.
Параметры, таблицы и приоритеты — в [tissue-training-review.md](tissue-training-review.md).

## Частота ощущений 20/5/1 ms при командах раз в 20 ms — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_tissue_sampling.py
.venv/bin/python3 -m myo.train_tissue_sampling > runs/tissue_sampling.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/evaluate_tissue_sampling.py > runs/tissue_sampling_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_tissue_sampling.py
.venv/bin/python3 -m py_compile src/myo/train_tissue_sampling.py scripts/evaluate_tissue_sampling.py scripts/plot_tissue_sampling.py tests/test_tissue_sampling.py
git diff --check
```

Две новые проверки: **2 passed**. После исправления выборки фаз warm-up полный
набор вне sandbox: **121 passed**, два прежних предупреждения Gymnasium/SB3,
31,03 s. Первый полный запуск внутри sandbox: 120 passed и один отказ из-за
запрета loopback UDP-сокета; тот же тест отдельно вне sandbox также passed.
Остальные перечисленные команды exit 0. Окружение — Python 3.12.16.

Повторно собраны физические подшаги всех четырёх механик. Команды эвристики
сохраняют период 20 ms, физика — 1 ms, транспорт — 40 ms при его наличии.
Проверены совпадение с исходным движением, причинная история/reset, все фазы
коротких переходов, неизменная очередь и градиент через собственные прогнозы.
Ни глобальная скорость, ни истинные будущие ощущения не подставляются в сеть.

Основной запуск — `runs/tissue_sampling/summary.json`, status `complete`,
**431,31 s** CPU, два torch-потока. Получены 12 прямых моделей на 20 ms
и 12 моделей развёртки до 60 ms; независимый скрипт строго проверил **32
checkpoints**, train-only нормировки, validation/test ошибки, выбор best и
критерий остановки. `independent_evaluation.json`, status `passed`.
Короткий первый запуск прерван из-за выборки warm-up только в фазе границы
команды; основной запуск использует все фазы, черновые числа исключены.

В полной механике прямой test RMSE длины волокна на 20 ms с историей через
20/5/1 ms — **0,05047 / 0,07574 / 0,10776 mm**. После собственной развёртки
и BPTT ошибка волокна на 60 ms — **0,07381 / 0,08235 / 0,22637 mm**.
Уплотнение сырых кадров не дало общего улучшения. Однако причинная оценка
текущей скорости пути по длинам стала точнее: RMSE
**1,24913 / 0,26296 / 0,000867 mm/s**. Native-скорость использовалась только
как эталон этой отдельной диагностики. Значит, более частые измерения
содержат полезную информацию, которую выбранная MLP не использовала для
общего улучшения прогноза.

В шести native-пробах полной механики ошибка производной местных скоростей
40–60 ms по новой команде относительно нулевого отклика —
**0,88399 / 0,72419 / 0,47147**. Короткий переход улучшил эту метрику
при ухудшении траекторий; ни то ни другое не является доказательством
пригодности для обучения actor. Один seed, одинаковый бюджет обновлений,
разная стоимость графа и число параметров первого слоя; достигнутый предел
точности не установлен. Графики PNG/SVG экспортированы и просмотрены.
Полная методика, все четыре механики, сухожилия, baselines и ограничения —
в [tissue-sampling.md](tissue-sampling.md). Контроллер не обучался.

## Качество, плато и размер локального предиктора — 2026-11-05

```bash
.venv/bin/python3 -m pytest -q tests/test_tissue_capacity.py
.venv/bin/python3 -m myo.train_tissue_capacity > runs/tissue_capacity.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/audit_tissue_quality.py > runs/tissue_quality_audit.log 2>&1
.venv/bin/python3 scripts/evaluate_tissue_capacity.py > runs/tissue_capacity_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_tissue_capacity.py
.venv/bin/python3 -m py_compile src/myo/train_tissue_capacity.py scripts/audit_tissue_quality.py scripts/evaluate_tissue_capacity.py scripts/plot_tissue_capacity.py tests/test_tissue_capacity.py
git diff --check
```

Новый regression: **1 passed**, все добавленные скрытые слои получают градиент,
сохраняются/восстанавливаются точно; несовместимая архитектура отвергается.
Полный набор в sandbox: **118 passed, 1 failed**, два прежних предупреждения
Gymnasium/SB3. Единственный отказ — запрет создания loopback UDP-сокета;
тот же тест отдельно вне sandbox: **1 passed**. Остальные команды exit 0.

Исходные 12 небольших моделей проверены против удержания длин и постоянных
местных скоростей, затем на native-изменении команд: шесть snapshot на каждую
из четырёх механик, ±0,005 первой команды, шесть шагов по 20 ms. Replay
состояний совпал до float32. `runs/tissue_predictor/quality_audit.json`,
status `complete`. Прогнозы через 120 ms лучше простых baseline, но влияние
команд существенно менее точно: в полной механике у исходной `derivative_loss`
Jacobian RMSE составляет 1,1645 ошибки нулевого Jacobian.

Завершены 12 новых моделей: четыре механики × 128×128 / 512×512 /
512×512×256, фиксированная ветвь `derivative_loss`. 1000 one-step, до 6000
BPTT; остановка при 1600 обновлениях без значимого улучшения validation ≥1%,
не ранее update 2000. Все завершились этим критерием, 612,33 s суммарно
на CPU, одновременно шли проверки/аудит. Small остановки: 3800/3600/3000/4400;
это не предел точности и не прежний фиксированный бюджет.

Независимо проверены **36 checkpoints**, train-only нормировки, все сохранённые
pooled/test ошибки и stop criterion. Small до update 2000 побитово совпала
с прежней ветвью во всех четырёх механиках; native-эталоны совпали точно.
`runs/tissue_capacity/independent_evaluation.json`, status `passed`.

В полной механике deep против продолженной small: test RMSE местных скоростей
на 120 ms 0,10539 → 0,08998; относительная ошибка native Jacobian
0,9891 → 0,7667, но base test MSE 0,034337 → 0,050473.
Все результаты одного seed; общий достаточный размер сети не установлен.
Никакая policy не обучалась. Графики PNG/SVG просмотрены, методика и полные
таблицы — в [tissue-quality-and-capacity.md](tissue-quality-and-capacity.md).

## Локальные ощущения тканей и их производные — 2026-11-05

```bash
.venv/bin/python3 -m pytest -q tests/test_tissue_predictor.py
.venv/bin/python3 -m myo.train_tissue_predictor > runs/tissue_predictor.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/evaluate_tissue_predictor.py
.venv/bin/python3 -m py_compile src/myo/train_tissue_predictor.py scripts/evaluate_tissue_predictor.py tests/test_tissue_predictor.py
git diff --check
```

Новые проверки **3 passed**. Полный набор в sandbox: **117 passed, 1 failed**,
два прежних предупреждения Gymnasium/SB3. Единственный отказ — запрещённое
создание loopback UDP-сокета; тот же тест отдельно вне sandbox: **1 passed**.
Другие команды exit 0. Проверены независимые волокно/сухожилие, исключение
глобальной скорости, причинные производные/reset по эпизодам, их согласованность
с собственными прогнозами, сдвиг истории с градиентом, точная задержка
и контракт сохранения. Проверка структурного градиента сделана вне насыщения
Tanh, а не на почти постоянных нормировках четырёхшагового fixture.

Обучены 12 ветвей (четыре механики × три условия), 1000 one-step
и 2000 BPTT обновлений; 179,92 s с подготовкой сенсоров и оценками, status
`complete`. Исходная физика и прежние checkpoints не менялись.
Глобальные q/qvel используются только в старом источнике данных; граница
`native_to_tissues` преобразует геометрию в местные относительные длины,
qvel не использует. Новая сеть и loss не получают глобальные координаты.

Независимо загружены **24 checkpoints**, сверены train-only нормировка,
общие масштабы ошибок и точное воспроизведение всех pooled/test метрик.
Прежняя 60 ms модель оценена в тех же локальных каналах без подстановки
будущих истинных ощущений. `runs/tissue_predictor/independent_evaluation.json`,
status `passed`.

Для механики 4 test base MSE: только относительные длины/активации 0,024355,
также производные на входе 0,037697, также ошибка производных 0,038079.
На 120 ms последняя ветвь улучшила ускорение волокон (0,03839 → 0,01724 m/s²),
но ухудшила скорость (1,248 → 2,373 mm/s) и длину (0,1119 → 0,1977 mm).
Это компромисс метрик одного бюджетного запуска, не успешный контроллер
и не установленная точность его будущих градиентов. Полный отчёт —
[tissue-predictor.md](tissue-predictor.md).

## Явная история вертикального предиктора: 60 ms — 2026-11-05

```bash
.venv/bin/python3 -m myo.train_vertical_history --history-steps 3 --output-dir runs/vertical_sensory_history_60ms > runs/vertical_sensory_history_60ms.log 2>&1
.venv/bin/python3 -m pytest -q tests/test_vertical_history.py
git diff --check
```

Обучение завершено, exit 0, status `complete`, 89,23 s, восемь ветвей.
Проверки истории: **2 passed**, включая причинное заполнение трёх кадров,
сдвиг собственных прогнозов с градиентом, задержку и checkpoint contract.
Код физики/наблюдений/обучения и прежние checkpoints не менялись;
применён существующий параметр `--history-steps 3`.
Все четыре контрольных BPTT checkpoint побитово совпали с исходными;
SHA256 эпизодов совпали с опытом 200 ms.
Повторный аудит через `load_history`, `fit_normalization`, `normalized_errors`
строго загрузил 16 checkpoints, проверил train-only нормировку и точно
воспроизвёл все сохранённые нормированные ошибки. Результат:
`runs/vertical_sensory_history_60ms/artifact_check.json`, status `passed`.

В механике 4: test MSE 0,021743 против 0,032666 при 200 ms и 0,040623
без истории; RMSE скорости на 20/60/120/400 ms:
0,333/0,703/0,876/1,334 mm/s. На 20 ms точнее окно 200 ms,
на 400 ms — исходная модель без истории. Во всех механиках test MSE
короткого окна ниже длинного; в 1–3 отсутствие истории всё ещё лучше.
Полные таблицы и команда — в [vertical-sensory-history.md](vertical-sensory-history.md).

## Фиксированный рекуррентный резервуар вертикального предиктора — 2026-11-05

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_reservoir.py
.venv/bin/python3 -m myo.train_vertical_reservoir > runs/vertical_reservoir.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/audit_vertical_reservoir.py
.venv/bin/python3 -m py_compile src/myo/train_vertical_reservoir.py tests/test_vertical_reservoir.py
git diff --check
```

Новые проверки: **3 passed**. Полный набор в sandbox: **114 passed, 1 failed**,
два прежних предупреждения Gymnasium/SB3. Единственный отказ — создание локального
UDP-сокета, `PermissionError: Operation not permitted`; тест отдельно вне
sandbox: **1 passed**. Остальные команды exit 0. Проверены границы/reset эпизодов,
причинная подготовка памяти, обновление по собственному прогнозу с градиентом,
радиус 0,8, фиксированность матриц при optimizer step, транспортная задержка,
точная загрузка обоих readout и отказ при несовместимой конфигурации памяти.

Обучены 8 ветвей: четыре механики × MLP/linear readout, по 1000 one-step
и 2000 BPTT обновлений. `runs/vertical_reservoir/summary.json`, status `complete`,
190,59 s с оценками и подготовкой памяти; рядом выполнялись тесты.
Физика, исходный trainer и предыдущие checkpoints не менялись.
Фиксированный резервуар: 256 нейронов, радиус 0,8, плотности 0,1, seed 0.
Сверены SHA256 исходных данных и строго загружены прежние baseline модели.

Независимый аудит: **16 checkpoints**, совпали с исходной инициализацией
`W_res/W_in`, train-only normalization и все сохранённые нормированные ошибки.
В полной механике test MSE: baseline 0,040623; явная история 0,032666;
reservoir + MLP 0,072564; reservoir + linear 0,451688. В механиках 1–3
резервуар также хуже по test loss. Бюджетный опыт, один seed; сходимость,
точность градиентов по native-динамике и успешный actor не установлены.
Полные результаты и отличия от статьи — в [vertical-reservoir.md](vertical-reservoir.md).

## История ощущений вертикального предиктора — 2026-11-05

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_history.py
.venv/bin/python3 -m myo.train_vertical_history > runs/vertical_sensory_history.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 -m py_compile src/myo/train_vertical_history.py tests/test_vertical_history.py
git diff --check
```

Новые проверки истории: **2 passed**. Полный набор в sandbox: **111 passed,
1 failed**, два прежних предупреждения Gymnasium/SB3. Единственный сбой —
`PermissionError: Operation not permitted` при создании loopback UDP-сокета;
тот же тест отдельно вне sandbox: **1 passed**. Остальные команды exit 0.
Проверены причинная история внутри эпизода и её reset, сдвиг собственных
прогнозов с градиентом, сохранение задержки 40 ms, общие масштабы loss,
точная загрузка и отказ при несовместимой длине истории/схеме.

Обучены 8 ветвей для четырёх механик: текущие ощущения / также 200 ms
истории, 1000 one-step + 2000 BPTT обновлений на ветвь. Выполненный запуск
`runs/vertical_sensory_history/summary.json`, status `complete`, 104,27 s.
Данные не пересобирались, модель физики и исходный trainer не менялись.
Все выбранные контрольные BPTT веса побитово совпали с исходным опытом.
Внешний повторный аудит через `load_history`, `fit_normalization` и
`normalized_errors` проверил **16 checkpoints**, train-only нормировку
и точное воспроизведение всех сохранённых нормированных ошибок;
также совпали все 8 one-step/BPTT контрольных checkpoints с исходными.
Результат аудита — `runs/vertical_sensory_history/artifact_check.json`.

Результат смешанный: в механике 4 одношаговая test RMSE скорости
0,506 → 0,263 mm/s, но на 120 ms — 1,107 → 1,302,
на 400 ms — 1,005 → 1,969 mm/s. Шестишаговая нормированная test loss
0,040623 → 0,032666. В механиках 1–3 test-ошибки хуже.
Это один seed с прежним бюджетом, не доказательство общей пользы/бесполезности
истории и не успешный обученный контроллер. Полные таблицы и методика —
[vertical-sensory-history.md](vertical-sensory-history.md).

## Поканальный аудит нормированного loss вертикального предиктора — 2026-11-05

```bash
.venv/bin/python3 scripts/audit_vertical_loss.py --run runs/vertical_predictor
.venv/bin/python3 -m py_compile scripts/audit_vertical_loss.py
git diff --check
```

Оценка без optimizer и без изменения весов, exit 0. Строго загружены четыре
выбранных BPTT checkpoints, использованы сохранённые train-only delta scales.
Собраны все окна H=6, stride=1: train 2370, validation/test по 1185.
Проверено совпадение среднего поканальных MSE с точной формулой training loss
с допуском `1e-6 * max(1, loss)`; float64 использован только для агрегации отчёта.
Дополнительно сохранён пересчёт по прежним 231 test-окну, H=20, stride=5.

Результаты в `runs/vertical_predictor/normalized_errors.json` и таблицах
[vertical-predictor.md](vertical-predictor.md). Общие loss train/validation/test:
вариант 1 — 0,001421/0,309415/0,019265;
вариант 2 — 0,014465/1,061662/0,026558;
вариант 3 — 0,016117/0,937185/0,024247;
вариант 4 — 0,017745/0,480095/0,040623.
На test варианта 4 доли loss: скорость 44,96%, две активации 48,20%, положение
и две длины вместе 6,84%. Значительный разрыв validation/test установлен,
его причина здесь не исследовалась. Физика, модель и обучение не менялись.

## Цилиндры мышц и сухожилий вертикального стенда — 2026-11-05

Полноразмерные пути заменены декорациями: на каждую тягу отдельные цилиндры
волокна и сухожилия, независимые длины, радиусы по постоянному объёму,
палитры активации/нагрузки локтевого демо, легенды и две панели телеметрии.
Физический файл `vertical_muscles.py` и алгоритм предиктора не менялись.
Описание геометрии и численной точности — в [vertical-predictor.md](vertical-predictor.md).

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_viewer.py tests/test_vertical_visualization.py tests/test_vertical_muscles.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -X faulthandler -m myo.vertical_muscles --variant 4 --view
.venv/bin/python3 -m py_compile src/myo/vertical_visualization.py src/myo/vertical_viewer.py tests/test_vertical_visualization.py tests/test_vertical_viewer.py
git diff --check
```

Целевые тесты: **5 passed in 2.81 s**; полный pytest с разрешённым loopback
UDP: **110 passed, 2 warnings in 45.35 s**, exit 0. Предупреждения SB3 прежние.
Новая проверка использует два разных равновесия мышцы/сухожилия при одном
положении груза: граница тканей и радиусы должны меняться. Дополнительно
проверены постоянство `r²L`, фактические размеры MuJoCo-цилиндров, фиксированные
палитры и постоянство длины/радиуса нерастяжимого сухожилия варианта 1.
Сохранились проверки неизменности физики и ожидания GUI-потока при закрытии.

Через `MUJOCO_GL=egl` и `myo.vertical_visualization.render_frame()` построены
шесть PNG: варианты 1/4, шаги 25/100/150. Просмотрены кадры 4/25, 4/150 и
1/100; изменена подсветка renderer для читаемых цветов. Итоговые кадры
сохранены в `runs/vertical_tissue_qa/`. Первый PNG-export без PYTHONPATH
не нашёл PIL; повтор использовал уже имеющиеся plotting-зависимости в
`/tmp/myo-supervised-plot-deps`, установки зависимостей не было.

```bash
PYTHONPATH=/tmp/myo-supervised-plot-deps MUJOCO_GL=egl .venv/bin/python3 - <<'PY'
from pathlib import Path
from PIL import Image
from myo.vertical_muscles import VerticalConfig, VerticalMuscles, heuristic
from myo.vertical_visualization import render_frame
out = Path('runs/vertical_tissue_qa')
out.mkdir(exist_ok=True)
for variant in (1, 4):
    env = VerticalMuscles(VerticalConfig(variant=variant))
    env.reset()
    for step in range(151):
        if step in (25, 100, 150):
            Image.fromarray(render_frame(env)).save(out / f'variant_{variant}_step_{step}.png')
        env.step(heuristic(env, 'steps'))
PY
```

В реальном GUI с локальным дисплеем проверены варианты 1–4 по 0,4 s и
вариант 4 на полные 12 s: все exit 0. Полный прогон сохранил прежние 600 шагов
и диапазон −0,04858581656431187…+0,05662575469207157 m. Результаты —
`runs/vertical_tissue_qa/gui_checks.json`.

Все восемь прежних checkpoints строго загрузились с текущими contracts;
переобучения не было. В `precision.json` подтверждены float32 и test-ошибки
положения варианта 4: 0,0117/0,1105/0,3204 mm на 20/120/400 ms. Соседний
интервал float32 около 0,1 m равен `7,45e-9 m`; это численная разрешающая
способность, а не обещание такой точности прогноза.

## Закрытие GUI вертикального стенда — 2026-11-05

Воспроизведён сообщённый пользователем segfault после завершения симуляции:

```bash
.venv/bin/python3 -X faulthandler -m myo.vertical_muscles --variant 4 --view --seconds 0.2
```

До исправления: **exit 139**. Faulthandler показал одновременные
`glfw.terminate` в основном потоке и `_launch_internal` / `simulate.destroy`
в GUI-потоке MuJoCo. `Handle.close()` только отправляет запрос на завершение;
публичный `launch_passive` создаёт daemon-поток и не предоставляет join.

`VerticalViewer` теперь владеет недетаченным GUI-потоком, отправляет запрос
закрытия и дожидается его `join()` до выхода Python. Сохранён штатный GUI
MuJoCo через внутренний launch target версии 3.17. Отдельные model/data
предотвращают перенос GUI-правок в физику; камера/копирование/цвета меняются
под viewer lock. Произвольной задержки после close нет.

На локальном `DISPLAY=:1` вне ограничений sandbox выполнены десять отдельных
коротких запусков по 0,2 s и обычный запуск без `--seconds` на 12 s:
**все exit 0**. Полный запуск дал прежние 600 шагов и диапазон
−0,04858581656431187…+0,05662575469207157 m. В отдельном процессе также
проверены запрос закрытия перед cleanup и исключение из эвристики — exit 0.
Лог: `runs/vertical_viewer_shutdown_check.json`.

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_viewer.py tests/test_vertical_muscles.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_vertical_predictor \
  --output-dir runs/vertical_predictor --seconds 8 \
  --one-step-updates 1000 --bptt-updates 2000 \
  > runs/vertical_predictor.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/plot_vertical_predictor.py --run runs/vertical_predictor
.venv/bin/python3 -m py_compile src/myo/vertical_viewer.py src/myo/vertical_muscles.py tests/test_vertical_viewer.py
git diff --check
```

Целевые тесты: **4 passed in 1.87 s**; полный pytest с разрешённым loopback
UDP: **109 passed, 2 warnings in 36.01 s**, exit 0. Предупреждения SB3 прежние.
Новая регрессия удерживает освобождение GUI в потоке и проверяет, что close
не возвращается раньше завершения cleanup; также имитирует GUI-изменение
положения и проверяет неизменность физического состояния.

Поскольку GUI entry point находился в хешируемом файле стенда, прежний набор
сохранён в `runs/vertical_predictor_before_viewer_fix/` вместе с восстановленным
и проверенным по hash исходником. Набор пересоздан в исходной папке за 68,88 s.
Физический и эвристический код до `main()` совпал точно; во всех четырёх
вариантах совпали состояния, действия, телеметрия, все tensors обоих checkpoints,
normalization и test/native-метрики. Новые checkpoints строго загружаются
с актуальными contracts. Проверка — `final_artifact_check.json`; графики
перестроены, exit 0. Прежние metadata вручную не подменялись.

## Минимальный вертикальный стенд, четыре предиктора — 2026-11-05

Реализован отдельный MuJoCo-стенд с двумя мышцами и грузом 1 kg; подробности,
параметры и ограничения — в [vertical-predictor.md](vertical-predictor.md).

```bash
.venv/bin/python3 -m myo.vertical_muscles --variant 4 --seconds 8
.venv/bin/python3 -m pytest -q tests/test_vertical_muscles.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_vertical_predictor \
  --output-dir runs/vertical_predictor --seconds 8 \
  --one-step-updates 1000 --bptt-updates 2000 \
  > runs/vertical_predictor.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/plot_vertical_predictor.py --run runs/vertical_predictor
.venv/bin/python3 -m py_compile src/myo/vertical_muscles.py src/myo/train_vertical_predictor.py scripts/plot_vertical_predictor.py tests/test_vertical_muscles.py
git diff --check
```

Headless-прогон варианта 4: 400 управляющих шагов, диапазон
−0,04415…+0,05663 m, exit 0. Целевые тесты: **3 passed in 1.36 s**;
полный pytest с разрешённым loopback UDP: **108 passed, 2 warnings in 31.01 s**,
exit 0. Предупреждения SB3 прежние. Обучение и построение графиков завершены,
exit 0. PNG траекторий и сравнения просмотрены. При первом запуске GUI
не проверялся; позднее его реальное закрытие исправлено и проверено выше.

На вариант: 12 эпизодов по 8 s, разделение целыми эпизодами 6/3/3,
96000 физических шагов. MLP `128×128`, 1000 one-step + 2000 BPTT обновлений;
последний этап начинается с выбранного validation one-step checkpoint.
Всего запуск занял 53,85 s на CPU. Никакая управляющая policy не обучалась.

Test BPTT, RMSE положения на 400 ms по вариантам 1–4:
**0,417/0,349/0,331/0,320 mm**; скорости:
**0,000965/0,000933/0,000885/0,001005 m/s**. Cosine native/model Jacobian скорости
на 60–120 ms: **0,990/0,992/0,995/0,938**. Шесть native-проб на вариант и
2880 физических шагов на каждый проверяемый checkpoint; при задержке влияние
до 40 ms нулевое. У варианта 4 ошибка Jacobian 0,157 против нулевого baseline
0,453 — величина чувствительности ещё заметно неточна.

В `final_artifact_check.json` отдельно подтверждены актуальные contracts,
загрузка обоих этапов, раздельные выборки, train-only normalization,
совпадение ручной развёртки с rollout и точная мгновенная активация там,
где она задана. Max-расхождение autograd с центральной разностью самой сети
в float64, epsilon `1e-5`: `2,58e-8/1,74e-8/1,63e-8/4,38e-9`.
Это не проверка анатомической достоверности и не готовый контроллер.

## Шаг 5/1 ms и история дошедших команд — 2026-11-05

Реализован опыт с неизменным физическим шагом 1 ms, задержкой 40 ms и
горизонтом BPTT 120 ms. Методика — в [dynamics-timestep.md](dynamics-timestep.md).
Позднее остановлен владельцем в пользу вертикального стенда: обучение всех
ветвей дошло до 2000, но оценка второй selection последней ветви прервана.
Статус артефактов — `stopped_by_user`, не полностью завершённый опыт.

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_timestep.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_timestep \
  --reference runs/d1_dynamics_sensors \
  --output-dir runs/d1_dynamics_timestep \
  --updates 2000 --batch-size 16 --check-every 200 \
  > runs/d1_dynamics_timestep.log 2>&1
.venv/bin/python3 -m py_compile src/myo/dynamics_command_history.py src/myo/train_dynamics_timestep.py tests/test_dynamics_timestep.py scripts/plot_dynamics_timestep.py
git diff --check
```

Целевые проверки: **4 passed in 1.60 s**; полный pytest с разрешённым
loopback UDP: **105 passed, 2 warnings in 24.55 s**, exit 0.
Предупреждения SB3 прежние. Проверены реальные очереди на 5/1 ms, отсутствие
влияния до 40 ms, точный сдвиг истории дошедших команд, отсутствие будущих
данных, сохранение/проверка шага checkpoint и общие временные метрики.

Переиграны 72 эпизода, 216000 физических шагов. Все 20 физических каналов
на исходной сетке 20 ms совпали с прежними **точно**. Native-проверка меняет
возбуждение на одинаковые 20 ms во всех вариантах: 36 состояний,
51840 физических шагов; максимальное отличие эталонных Jacobian от прежнего
опыта `3,11e-14`, влияние до 40 ms нулевое.

## Скорость волокон и сила сухожилий на входе — 2026-11-05

Добавлены 12 входных признаков большой сети, без изменения физики и loss.
Методика и результаты — в [dynamics-sensors.md](dynamics-sensors.md).

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_sensors.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_sensors \
  --reference runs/d1_dynamics_acceleration \
  --output-dir runs/d1_dynamics_sensors \
  > runs/d1_dynamics_sensors.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/evaluate_dynamics_prediction.py \
  --run runs/d1_dynamics_sensors \
  --reference-run runs/d1_dynamics_acceleration \
  --run-label 'with sensors' --reference-label 'without sensors' \
  --comparison-title 'Wide predictor: fiber-velocity and tendon-force inputs' \
  --acceleration --plot > runs/d1_dynamics_sensors_evaluation.log 2>&1
.venv/bin/python3 -m py_compile src/myo/dynamics_sensors.py src/myo/train_dynamics_sensors.py scripts/evaluate_dynamics_prediction.py tests/test_dynamics_sensors.py
git diff --check
```

Первый полный pytest выявил нестабильность нового тестового примера:
случайная ненормированная сеть насыщала Tanh на силе в N, и проверяемый
градиент исчезал. Исправлена только фикстура: задана нормировка силы и
детерминированные ненасыщенные веса. Рабочие модель и trainer не менялись.
После исправления целевые проверки: **2 passed in 2.63 s**; полный pytest
с разрешённым loopback UDP: **101 passed, 2 warnings in 29.25 s**, exit 0.
Предупреждения SB3 прежние. Обучение и независимая оценка — exit 0.

Сеть `38→1024→1024→512→20`, 1624596 параметров, 2000 обновлений;
оба критерия validation выбрали одинаковый update 1900. Старые состояния,
действия, разделение эпизодов и общая normalization совпали точно;
новые статистики используют только train. Физический контракт неизменен.
Сила на 216 native-показаниях: RMSE 0,00141 N, max 0,00566 N.
36 native-проб, 2808 управляющих шагов; эталонные Jacobian совпали точно.
Hashes, совместимость и метрики проверены в `final_artifact_check.json`.

Test RMSE скорости на 120 ms: 0,40916→0,38375 rad/s, локального ускорения:
10,21920→9,99344 rad/s². На 400 ms ускорение хуже: 10,30039→10,48575.
Совокупная ошибка Jacobian скорости выросла 0,772→0,854; ускорения снизилась
37,746→35,380, но cosine последнего около 0,10. Это небольшой выигрыш части
прогнозов, не доказательство пригодности предиктора для обучения управления.
Новый actor не обучался, демо не переключалось.

## Ускорение вместо скорости в loss предиктора — 2026-11-05

Выполнен контролируемый опыт на той же большой MLP и исходной физике.
Описание цели, эквивалентности one-step и результатов —
в [dynamics-acceleration.md](dynamics-acceleration.md).

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_prediction.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_acceleration \
  --reference runs/d1_dynamics_prediction_wide \
  --output-dir runs/d1_dynamics_acceleration \
  > runs/d1_dynamics_acceleration.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/evaluate_dynamics_prediction.py \
  --run runs/d1_dynamics_acceleration \
  --reference-run runs/d1_dynamics_prediction_wide \
  --run-label 'acceleration loss' --reference-label 'velocity loss' \
  --comparison-title 'Wide dynamics model: velocity loss vs interval acceleration loss' \
  --acceleration --plot > runs/d1_dynamics_acceleration_evaluation.log 2>&1
.venv/bin/python3 -m py_compile src/myo/train_dynamics_acceleration.py scripts/evaluate_dynamics_prediction.py tests/test_dynamics_prediction.py
git diff --check
```

Целевая проверка: **4 passed in 1.27 s**. Добавлена регрессия: нормированные
одношаговые ошибки ускорения/скорости имеют одинаковые значения и градиенты,
но многошаговая ошибка локального ускорения не штрафует постоянный сдвиг
скорости на каждом шаге. Полный pytest с разрешённым loopback UDP:
**99 passed, 2 warnings in 26.12 s**, exit 0; предупреждения SB3 прежние.
Обучение и независимая оценка завершены, exit 0.

Один новый запуск BPTT: 2000 обновлений, та же архитектура 1612308 параметров,
инициализация, данные и normalization. One-step checkpoint переиспользован,
поскольку замена его loss математически тождественна. Критерии validation
по ускорению и по скорости выбрали одинаковые веса на update 1600. Нового
сбора эпизодов нет. 36 native-проб добавили 2808 управляющих шагов;
native Jacobian точно совпал с предыдущим опытом, исходники физики не менялись.

RMSE ускорения в интервалах 0–20/100–120/380–400 ms:
10.397/10.219/10.300 rad/s² против 10.006/10.154/10.412 у прежнего BPTT.
RMSE скорости в концах этих интервалов .20794/.40916/.43273 rad/s против
.20012/.33813/.36360. Устойчивого выигрыша по ускорению нет, скорость хуже.
Совокупная RMSE Jacobian скорости уменьшилась 1.121→.772; Jacobian ускорения
60.915→37.746, но cosine последнего только .111, знак значимых элементов
совпадает примерно в 60%. Эти производные недостаточно точны для доверенного
обучения actor. Готовый контроллер, польза переноса признаков и верхний уровень
в этом опыте не проверялись.

## Большой предиктор `1024×1024×512` — 2026-11-05

Повторён предыдущий опыт с большой MLP, без изменения физики, данных и бюджета.
Полная методика и результаты — в [dynamics-prediction.md](dynamics-prediction.md).

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_prediction.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_wide \
  --dataset runs/d1_dynamics_prediction \
  --output-dir runs/d1_dynamics_prediction_wide \
  --hidden-layers 1024 1024 512 \
  > runs/d1_dynamics_prediction_wide.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/evaluate_dynamics_prediction.py \
  --run runs/d1_dynamics_prediction_wide \
  --reference-run runs/d1_dynamics_prediction --plot \
  > runs/d1_dynamics_prediction_wide_evaluation.log 2>&1
.venv/bin/python3 -m py_compile src/myo/train_dynamics_wide.py scripts/evaluate_dynamics_prediction.py tests/test_dynamics_prediction.py
git diff --check
```

Целевая проверка: **3 passed in 1.25 s**. Добавлена регрессия сохранения всех
трёх скрытых слоёв и точного восстановления выходов, отказа при несовпадении
базовой реализации и сохранения загрузки прежних малых checkpoints.
Полный pytest с разрешённым loopback UDP: **98 passed, 2 warnings in 23.98 s**,
exit 0, предупреждения SB3 прежние. Обучение и независимая оценка — exit 0.

Данные и native snapshots скопированы побайтно; train/validation/test те же
36/18/18 эпизодов. Обе ветви имеют по 1612308 параметров и 2000 обновлений.
Выбор по validation дал updates 1900/1800. Повтор 36 native-проб выполнил
2808 управляющих шагов; эталонные Jacobian совпали с первым опытом **точно**.
Одинаковая normalization и неизменная физика проверены отдельно, старые
checkpoints по-прежнему загружаются с исходными hashes.

RMSE test-скорости one-step на 20/120/400 ms: .20421/.40269/.40907 rad/s;
BPTT .20012/.33813/.36360. Большая BPTT лучше малой по этим значениям,
но совокупная RMSE Jacobian выросла .563→1.121, cosine упал .534→.277.
Особенно неверен первый отклик на 60 ms: противоположное направление в 11/18
состояний с заметным влиянием. На 120 ms направления улучшились: 3/28 таких
ошибок против 8/28 у малой BPTT; общий вывод не означает ухудшения всех горизонтов.

Дополнительная численная проверка фиксированной большой сети в float64
(шесть test-состояний, epsilon `1e-5`, без optimizer): RMSE autograd против
центральной разности `2.94e-8`/`1.27e-8`. Она подтверждает корректность
производных сети, но не точность модели физики. Результаты этой проверки
и hashes находятся в `autograd_check.json`/`final_artifact_check.json`.
Польза переноса признаков и успешное обучение actor через такую модель
не проверялись; большой предиктор не является новым контроллером демо.

## Одношаговая динамика и BPTT — 2026-11-05

Реализован и завершён отдельный опыт action-conditioned dynamics; методика,
состав состояния и ограничения — в [dynamics-prediction.md](dynamics-prediction.md).
Исходная физика не менялась, fingerprint по-прежнему
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Предиктор не подменяет физику и не подключён к actor или обычному демо.

Выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_prediction.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_prediction \
  --output-dir runs/d1_dynamics_prediction \
  > runs/d1_dynamics_prediction.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/evaluate_dynamics_prediction.py --plot \
  > runs/d1_dynamics_prediction_evaluation.log 2>&1
.venv/bin/python3 -m py_compile src/myo/dynamics_prediction.py src/myo/train_dynamics_prediction.py scripts/evaluate_dynamics_prediction.py tests/test_dynamics_prediction.py
git diff --check
```

Новые проверки: **2 passed in 1.24 s**. Проверены окна без пересечения reset,
независимость normalization от validation, отсутствие градиента до истечения
40 ms и его наличие после задержки при BPTT, потеря связи с ранним действием
при detach, точное восстановление checkpoint и отказ при несовместимом timestep.
Первый полный pytest в sandbox: 96 passed, 1 failed из-за запрета открыть
loopback UDP socket в существующем тесте. Повтор с разрешённым локальным
сокетом: **97 passed, 2 warnings in 28.12 s**, exit 0; предупреждения SB3 прежние.

Обучение и независимая оценка завершились с exit 0. 72 эпизода, 10800 физических
управляющих шагов, 0 срывов; 36 native-проб добавили 2808 шагов. По 2000
обновлений двух одинаково инициализированных MLP; в BPTT шесть применений модели
на обновление. Один seed, train/validation/test = 36/18/18 целых эпизодов.
RMSE test-скорости на 20/120/400 ms: one-step .22310/.42647/.42629 rad/s,
BPTT .23128/.41117/.43728; baseline постоянной скорости
.33978/1.31665/1.48426. BPTT не дал устойчивого преимущества по всем горизонтам.

Native-аудит показал недостаточную точность производных: после задержки знак
значимых производных совпадает лишь в 75.14/76.30%, общий cosine .516/.534.
На 120 ms у BPTT противоположное направление вектора производных в 8 из 28
состояний с заметным откликом. Нулевой отклик первых 40 ms заложен архитектурой,
а не выучен. Ошибки резко возрастают на переходах в нижнюю область движения.
Это первый ограниченный опыт, не доказательство сходимости, полезности переноса
признаков, готового нижнего уровня или надёжного градиента для actor.

## Ускорения на исходной задержанной/упругой механике — 2026-11-04

По новому решению владельца вместо окна rigid-actor реализовано и запущено
обучение на исходном `PreacherCurlEnv`. Сохранены 40 ms моторной задержки,
15/50 ms активации/деактивации, отдельное упругое сухожилие, fatigue proxy,
контакт, геометрия, масса и шаги времени. Веса rigid-опыта не переносятся.
Методика численного отклика и ограничение локального приближения — в
[разборе](controller-learning-review.md#ускорения-на-исходной-задержаннойупругой-механике--2026-11-04).

Выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_delayed_acceleration.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_delayed_acceleration \
  --output-dir runs/d1_delayed_acceleration \
  > runs/d1_delayed_acceleration.log 2>&1
```

Две новые проверки: **2 passed in 3.56 s**. Для холодного старта и после
200 ms управляющей истории проверены совпадение отклика с независимо
клонированной полной средой, нулевое влияние новой команды в первые 40 ms,
ненулевой Jacobian после задержки, соответствие градиента loss независимой
численной разности и неизменность исходных наблюдений/мышечных состояний.
Полный pytest: **93 passed, 2 warnings in 24.96 s**, exit 0; разрешён локальный
сокет для прежнего UDP loopback-теста, предупреждения SB3 прежние.

Первый запуск принудительно остановлен после второго измерения, 600 обновлений:
лучшая оценка 7.32058 против начальной 14.86343, **0/6**. На проверке первой/
второй линеаризации RMSE приближения составила 2.865/1.515 rad/s², максимальный
уход команд .208/.270. Финальный live-счётчик физических шагов прерванного
процесса не получен; его нельзя считать завершённым запуском. Численные
datasets и checkpoints сохранены; избыточные `.pkl` с полным `MjData` удалены.
Исходники первого опыта скопированы в его каталог как `v1_*.py`.

После замены snapshots на `mjSTATE_INTEGRATION` + мышцы/очереди/историю
выполнено **3 passed in 7.43 s**, включая независимое воспроизведение в
контактной позе 142°. Один pickle-снимок уменьшился примерно с 26 MB до
15694 bytes; новый Jacobian измеряется на той же исходной физике.
Повтор полного pytest после исправления: **94 passed, 2 warnings in 35.55 s**,
exit 0. Для продолжения добавлен контроль ухода команд после каждой эпохи
и фиксированные ранние/поздние учебные отсчёты вместо хранения соседних кадров.

```bash
.venv/bin/python3 -m myo.train_delayed_acceleration \
  --initial runs/d1_delayed_acceleration/best.zip --rounds 8 \
  --output-dir runs/d1_delayed_acceleration_local \
  > runs/d1_delayed_acceleration_local.log 2>&1
```

В продолжении исправлено ещё одно конкретное нарушение: на неизменном наборе
round2 после minibatch-обновления RMSE локальной модели выросла
.89324→1.07721 rad/s². После четырёх проверок/670 суммарных обновлений оно
остановлено. В финальной версии каждый шаг использует полный набор, beta1=0
и backtracking с проверкой уменьшения полной loss и ухода команд ≤.03.
Веса и состояние Adam при неудачной пробе восстанавливаются. Для неодинаковой
плотности кадров добавлены веса представляемого физического времени.
Исходники промежуточной версии сохранены как `v2_*.py` в её каталоге.

```bash
.venv/bin/python3 -m pytest -q tests/test_delayed_acceleration.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_delayed_acceleration \
  --initial runs/d1_delayed_acceleration_local/last.zip --rounds 8 \
  --output-dir runs/d1_delayed_acceleration_descent \
  > runs/d1_delayed_acceleration_descent.log 2>&1
.venv/bin/python3 scripts/evaluate_delayed_acceleration.py \
  > runs/d1_delayed_acceleration_descent_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 runs/d1_delayed_acceleration_descent/plot_report.py
.venv/bin/python3 -m py_compile src/myo/delayed_acceleration.py src/myo/train_delayed_acceleration.py scripts/evaluate_delayed_acceleration.py tests/test_delayed_acceleration.py
git diff --check
```

Финальные проверки: **4 passed in 4.28 s**, включая регрессию уменьшения
полной loss в пределах измеренной окрестности.
Полный pytest: **95 passed, 2 warnings in 27.65 s**, exit 0. Компиляция и
`git diff --check` — exit 0. Для PNG/SVG используется ранее установленный
во временный `/tmp` Matplotlib, без изменения среды обучения.

Финальное обучение завершено exit 0, `experiment_budget_exhausted`,
**700.38 s / 8 раундов**. Исходный счётчик 670, 310 новых принятых обновлений,
best/last на 980: score **3.636899**, **3/6**; двух подтверждений 6/6 нет.
У всех 310 принятых шагов loss на своём неизменном наборе уменьшается,
максимальный уход .0296816. Финальная RMSE точной teacher-validation
.40756 rad/s², native-error на учебных probe .42507 rad/s², ошибка самого
линейного приближения .049324 rad/s².

Сбор — **12000 физических управляющих шагов** (648 учебных состояний за
все сборы, из них 144 используются в одном раунде, плюс 60 отдельных
проверочных состояний). Численные отклики — **99288 native-шагов управления**,
включая teacher-продолжения, измерение Jacobian и точные проверки;
13 оценок во время обучения — **15600 физических управляющих шагов**.
Это разные счётчики, не количество PPO samples. Сборы полные, без физических
аварий. Исходные векторы наблюдений — 773, future-меток в них нет.

Независимая проверка best после обучения: **14400 физических управляющих
шагов**, без обновлений или teacher-помощи actor. Из 20°/21° на 4 s — 3/6;
fresh-конечные углы 30.43–30.59°, capacity=.8 — 23.25–23.27°.
На 20 s — также 3/6: fresh 27.45–28.10°, capacity=.8 22.34–22.35°.
Эвристика на 20 s — 6/6, 29.994°, RMSE около .006°. Отчёт:
`runs/d1_delayed_acceleration_descent/independent_evaluation.json`.

Inline native-аудит двух terminal-состояний при trigger=1: **400 шагов
политики + 180 шагов копий**, без обучения. При capacity=.8 и угле 23.255°
RMSE будущего ускорения .71764 rad/s²; все производные по сгибателям
отрицательны, по разгибателям положительны. Полезный градиент после задержки
существует и в этом неудачном состоянии. Первые 40 ms имеют нулевой Jacobian.
Отчёт `terminal_credit_audit.json` хранит команды, ускорения и производные.

Финальный inline-аудит всех восьми datasets подтвердил непересечение episode
IDs с validation, средние временные веса 1, нулевой Jacobian первых 40 ms,
обычную строгую загрузку best/last, неизменность critic/нормализатора и ZIP.
Основной dynamics SHA-256:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Kernel SHA-256:
`a9715668d76bb51d47f20a432c7058796f7e1859a8fb8c4e5d62f4306466176a`;
runner SHA-256:
`14d80ab31fd507e690e302b88903685863f6c7979bcab174b85c6f19f11510f3`.
Best/last ZIP SHA-256:
`dbe82cff2937cbb018222fd71ae667096ebb51d20eaee757681a2db9717f3a37`.
Полные хеши — в `final_artifact_check.json` того же каталога.

Графики — `comparison.png`/`.svg`. Веса и данные остаются игнорируемыми;
в основном demo и механике изменения не вводились. GUI-прогон этой сети
не выполнялся. Ненулевой корректный градиент и положительные результаты
fresh-случаев не означают освоения всех условий, других целей или защиты.

На момент запуска никакого успешного нового motor policy не заявлялось.
Фактические результаты сохраняются в `runs/d1_delayed_acceleration/summary.json`
и оценках по раундам. Физический fingerprint и старые checkpoints сохранены;
новые веса используют исходную физику и обычный v2 runtime-контракт.

## Два supervised-опыта: команды и ускорения — 2026-11-04

Реализован и выполнен `myo.supervised_actuator`: два одинаковых исходных
actor на диагностической `instant_rigid` механике. Без задержки, с мгновенной
активацией и нерастяжимым сухожилием; основной привод D1 не менялся. Различие
ветвей — MSE мышечных команд либо MSE мгновенного физического ускорения от
этих команд относительно ответа эвристики в том же состоянии. Во втором
случае градиент проходит через силы и механический ответ, без мышечного
MSE, критика, PPO/GAE или backprop через время. Детали и ограничения — в
[разборе обучения](controller-learning-review.md#обучение-по-командам-и-ускорениям-эвристики--2026-11-04).

Выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_supervised_actuator.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.supervised_actuator \
  --output-dir runs/d1_supervised_actuator \
  > runs/d1_supervised_actuator.log 2>&1
.venv/bin/python3 scripts/evaluate_supervised_actuator.py \
  > runs/d1_supervised_actuator_evaluation.log 2>&1
.venv/bin/python3 -m pip install --no-cache-dir --target /tmp/myo-supervised-plot-deps matplotlib==3.10.7
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/plot_supervised_actuator.py
.venv/bin/python3 -m py_compile src/myo/supervised_actuator.py tests/test_supervised_actuator.py scripts/evaluate_supervised_actuator.py scripts/plot_supervised_actuator.py
git diff --check
```

Новые проверки: **2 passed in 1.59 s** — совпадение ускорения с независимым
расчётом сил/MuJoCo и градиента с центральной разностью при 30° и 142°.
На первом запуске обнаружено отсутствие `data.qM` в установленном MuJoCo;
до обучения исправлено на постоянную инерцию фиксированной 1-DOF модели
`model.dof_M0[0]`. Полный pytest после исправления: **91 passed, 2 warnings
in 37.13 s**, exit 0. Для прежнего UDP loopback-теста разрешён локальный
сокет; предупреждения SB3 прежние. Компиляция и `git diff --check` — exit 0.
Matplotlib 3.10.7 установлен только в `/tmp` для PNG/SVG, среда проекта не
изменялась. Первая попытка загрузки пакета не разрешила DNS в sandbox;
повтор с разрешённой сетью завершился успешно. Это только построение графика,
не другая среда обучения или физики.

Перед обучением inline Python собрал **1200 физических отсчётов** эвристики
и проверил метки ускорения. Диапазон −.2480…4.3633 rad/s², RMS .43138 rad/s²;
максимальное расхождение Torch-предсказания с MuJoCo **5.89e−6 rad/s²**.
Все эти состояния без активных ограничений; ограниченная поза отдельно
проверена тестом. Артефакт: `runs/d1_supervised_target_probe.npz`.

Основное обучение: exit 0, `both_stage_ready`, **330.30 s**. Задача 20→30°,
1 kg, trigger=.3/.6/1 × capacity=1/.8, фиксированный seed=0. Сбор:
1200 teacher-train + 1200 teacher-validation с началом 21° + по 1200
состояний двух собственных actor = **4800 физических управляющих шагов**.
Во втором раунде одинаковые 3600 учебных отсчётов переданы обеим ветвям.
Проверочные эпизоды целиком отделены от обоих учебных наборов.

После первого раунда 200 эпох обе ветви проходили 0/6. Во втором обе достигли
двух последовательных проверок 6/6 и остановлены. Лучшие checkpoints:

| Ветка | Обновлений Adam | RMSE команд на validation | RMSE ускорения на validation | Score 4 s |
| --- | ---: | ---: | ---: | ---: |
| `actions` | 5480 | .004106 | .79998 rad/s² | 1.71219 |
| `accelerations` | 4900 | .085872 | .38512 rad/s² | 1.31542 |

**Обновления оптимизатора не являются физическими шагами**; это явно указано
в metadata. Дополнительно в процессе отбора выполнены 33 полные оценки ×
6 эпизодов, **39600 физических управляющих шагов**, без физических аварий.

После обучения замороженные лучшие actor независимо перепроверены на 4 s
из 20°, 4 s из 21° и 20 s из 20°. Обе ветви проходят короткие условия 6/6.
На 20 s `actions` проходит **0/6**, конечные углы 24.70–26.87°, tail RMSE
3.09–5.15°; `accelerations` — **6/6**, 27.87–28.54°, tail RMSE 1.46–2.09°.
Эвристика на 20 s — 6/6, RMSE около .001°. Всего эта отдельная проверка:
**22800 физических управляющих шагов**, без обновления весов и без
эвристической помощи actor. Малая проверочная ошибка не равна качеству
управления. Ветка ускорений допускает большую совместную активацию
антагонистов; это не подтверждение экономичности или биологических синергий.

Inline-проверка артефактов подтвердила точное совпадение начальных
`policy.state_dict()` обеих ветвей с источником; неизменность критика и
нормализатора у best/last; непересечение episode IDs validation со всеми
учебными наборами; строгую загрузку всех best/last. Обычный `load_controller`
обе новые физики отвергает. ZIP-хеши после проверки не изменились.
Основной dynamics SHA-256 до/после:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Исходник supervised runner, сохранённый в fingerprint:
`63c4f933a0633fcc1047b2a03335b3f18f29a0517a5948e6f6c837bdabb33b80`.

Отчёты и графики: `runs/d1_supervised_actuator/summary.json`,
`independent_evaluation.json`, `final_artifact_check.json`, `comparison.png`
и `comparison.svg`. Лучшие веса — `actions/best.zip` и
`accelerations/best.zip` с `.zip.metadata.json` в том же каталоге.
Данные/веса остаются игнорируемыми. Визуальный GUI-прогон в этом опыте
не выполнялся. Другие ступени, release и исходная задержанная/упругая
механика этими результатами не проверены; основной demo controller сохранён.

Дополнительный inline Python разбор без физических шагов и без обучения:
оба `best.zip` применены к прежнему `validation.npz`, через
`acceleration_tensor` вычислены ошибки и разложены по мышечным каналам.
Сумма вкладов совпала с точным ответом ядра с ошибкой <1e−4 rad/s².
На последней секунде teacher-эпизодов у `actions` ошибка разгибателей
около .00333 даёт −.743 rad/s², сгибателей +.259 rad/s²; суммарное смещение
−.484 rad/s², RMS .491 rad/s². У `accelerations` смещение −.0536 rad/s²,
RMS .0575 rad/s². Сохранены SHA исходных данных и checkpoint,
чувствительности и параметры Beta в
`runs/d1_supervised_actuator/loss_geometry_audit.json`. Это разбор ошибки
на одинаковых teacher-состояниях, не измерение постоянного ускорения в
замкнутом удержании и не новая проверка 20 s. Исходники физики/обучения и
веса не менялись; pytest повторно не запускался. `git diff --check` — exit 0.

## Абляция задержки, активации и сухожилия — 2026-11-04

По явному согласованию с владельцем добавлена отдельная диагностическая
физика `myo.actuator_ablation`: команда сразу равна активации, транспортная
очередь пуста, натянутое сухожилие нерастяжимо. Сохраняются геометрия MyoArm,
мышечные force–length/force–velocity, демпфирование, capacity law, контакт,
масса, timestep, reward, PPO/GAE, размер сети, начальные веса и нормализатор.
Неактивные каналы очереди явно обозначены и заполнены нулями; всего 773 входа.
Основные файлы физики/контроллера и предыдущие checkpoints не изменены.

Выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_actuator_ablation.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_actuator_ablation --mode instant_rigid \
  --output-dir runs/d1_actuator_instant_rigid \
  > runs/d1_actuator_instant_rigid.log 2>&1
.venv/bin/python3 -m myo.train_actuator_ablation --mode full --max-rollouts 2 \
  --output-dir runs/d1_actuator_full_check \
  > runs/d1_actuator_full_check.log 2>&1
.venv/bin/python3 scripts/compare_actuator_ablation.py
.venv/bin/python3 -m myo.train_actuator_ablation --mode instant_rigid \
  --resume runs/d1_actuator_instant_rigid/best.zip \
  --output-dir runs/d1_actuator_instant_rigid_continued \
  > runs/d1_actuator_instant_rigid_continued.log 2>&1
.venv/bin/python3 scripts/compare_actuator_ablation.py \
  --simple runs/d1_actuator_instant_rigid_continued \
  --output runs/d1_actuator_ablation_continued_comparison.json
.venv/bin/python3 -m py_compile src/myo/actuator_ablation.py src/myo/train_actuator_ablation.py tests/test_actuator_ablation.py scripts/compare_actuator_ablation.py
git diff --check
```

Три новых поведенческих проверки: **3 passed in 2.12 s**. Полный pytest
в sandbox: **88 passed, 1 failed** из-за запрета открыть UDP socket в прежнем
loopback-тесте. Повтор той же команды с доступом к локальному сокету:
**89 passed, 2 warnings in 19.95 s**, exit 0. Предупреждения SB3 прежние.
Компиляция и `git diff --check` — exit 0.

Физическая выполнимость отдельно проверена inline Python через
`evaluate_movement`: zero/heuristic × full/instant_rigid, **24 полных эпизода /
4800 управляющих шагов**. Эвристика прошла 6/6 в обеих физических моделях,
конечные углы около 29.99°/29.97°; zero — 0/6, около 17.17°/17.26°.
Отчёт `runs/d1_actuator_ablation_feasibility.json`. Ни подготовки учебного
старта, ни мышечных меток эти прогоны не предоставляли.

Контроль полного привода: exit 0, **2944 новых учебных шага**, первый блок
сравнения. Inline-проверка всех сохранённых массивов двух rollout и
`policy.state_dict()` после PPO установила совпадение с прежним первым блоком
`runs/d1_movement_curriculum` без численного расхождения. Отчёт
`runs/d1_actuator_full_equivalence.json`. Таким образом, новый runner не изменил
траектории и обновление полной контрольной модели на проверенном блоке.

Первый упрощённый запуск: exit 0, **47104 учебных шага**, остановка
`stage_budget_exhausted`. Лучший checkpoint на шаге 35328: score **8.74464**,
конечные углы **20.78–21.95°**, 0/6 успешных условий. У полного контроля
при том же бюджете лучший score **9.68471**, углы **19.59–21.44°**, также 0/6.
В реальных учебных пробах упрощённой модели максимум **144.68°**,
самое долгое попадание в допуски угла/скорости **.14 s**; у полной .12 s.
Отчёт равных первых бюджетов — `runs/d1_actuator_ablation_comparison.json`.
При исчерпании бюджета ещё не было шести блоков плато, поэтому выполнено
продолжение из лучших весов. Оно завершилось exit 0 по `stage_plateau` после
**17664 новых учебных шагов**: шесть блоков не улучшили score 8.74464.
Первый процесс занял 366.87 s, продолжение 137.06 s; вместе около 8 min 24 s.
Всего **64768 фактических учебных шагов** упрощённой модели, как у полного
предыдущего опыта с продолжением. Конечный счётчик ветки 52992: восстановлен
лучший checkpoint 35328, а не последний 47104.

За оба упрощённых запуска в допуск угла/скорости попали **58 отсчётов**, максимум
подряд по-прежнему .14 s; максимальный угол 144.87°. Ни одного физического
termination, успешных детерминированных условий 0/6. Продолжение полного
контроля также не улучшило его лучший результат. Это отрицательный результат
гипотезы «одного устранения этих трёх процессов достаточно для освоения
удержания»: ранний прогресс быстрее, но полезный навык не получен. Он не
доказывает, что задержки/упругость не влияют или GAE является единственной
причиной. Награда за позу и инерция тела сохраняют временную задачу и при
мгновенной активации. Отчёт второй ветки —
`runs/d1_actuator_ablation_continued_comparison.json`.

В новых NPZ сохраняются отдельные конечные наблюдения эпизодов. Независимая
inline-проверка первого rollout восстановила все семь timeout-bootstrap из
исходной сети и этих наблюдений: максимальная ошибка buffer reward
`2.234e-9`, конечный rollout value совпал точно. Оба экспериментальных initial
checkpoints загружаются через `load_ablation_controller` и отвергаются обычным
`load_controller` из-за отдельного physical fingerprint. Отчёт
`runs/d1_actuator_ablation_bootstrap_check.json`.

Финальная проверка четырёх экспериментальных checkpoints (лучшие обеих
упрощённых веток, последний block 6 и полный контрольный block 1) подтвердила
загрузку с правильной физикой и отказ обычного runtime. SHA всех 44 новых
упрощённых rollout совпали с отчётами; initial policy и нормализатор точно
совпадают с необученным источником. Запись —
`runs/d1_actuator_ablation_final_check.json`. Новые веса/данные остаются в
игнорируемом `runs/`, текущий demo controller не заменён.

Базовый физический SHA остаётся
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Упрощённая физика имеет отдельный fingerprint, включая actuator source и
точное описание режима. Это один фиксированный seed и пакет из трёх
упрощений; результат не разделяет их вклады и не устанавливает анатомическую
достоверность или готовность нового демо. Программа —
[movement-curriculum.md](movement-curriculum.md#диагностическое-сравнение-приводов--2026-11-04).

## Разбор фактического поэтапного обучения — 2026-11-03

После запроса владельца разобраны исходные сохранённые буферы и checkpoints,
без `model.learn`, optimizer updates или новых весов. Выполнены:

```bash
.venv/bin/python3 scripts/audit_movement_training.py \
  > runs/d1_movement_training_audit.log 2>&1
.venv/bin/python3 scripts/audit_movement_replay.py \
  > runs/d1_movement_replay_audit.log 2>&1
.venv/bin/python3 -m py_compile scripts/audit_movement_training.py scripts/audit_movement_replay.py
git diff --check
```

Команды завершились с кодом 0. Первый скрипт прочитал **44 настоящих rollout /
64768 учебных шагов**, измерил фазовые награды/advantage, изменение log-prob
после 22 блоков, веса/латенты/разброс восьми checkpoints на общем наборе
состояний. Пересчёт GAE в float64 на всех буферах: максимальная ошибка
`1.093e-6` в учебном масштабе, в пределах float32. Сверены returns, флаги
границ эпизодов, timeout и конечный rollout bootstrap. Отдельные terminal
observations auto-reset не записаны, поэтому этот аудит не пересчитывает
внутренние timeout-bootstrap независимо от сохранённых buffer rewards.
Нормализованный знак advantage иллюстрируется 64 новыми перестановками
minibatches; исторические PPO-перестановки не восстановлены. Второй запуск
этого скрипта после уточнения float64-пересчёта не делал физических шагов.

Второй скрипт выполнил **2272 новых физических управляющих шага**:
400 шагов полного replay двух эпизодов, 672 шага повторения их префиксов
и 1200 шагов двенадцати двухсекундных продолжений. Сеть заморожена.
Все 400 исходных наблюдений совпали без численного расхождения; награды
согласованы до `2e-6`. Источник — настоящий rollout до обновления block 13;
восстановленные old log-prob отличаются максимум на `1.431e-5`.
Шесть ветвей каждого состояния имеют одинаковый hash начального наблюдения
и проверенные префиксы. Импульсы проходят через обычные мышечные команды,
задержку, активацию и сухожилия, без подмены torque или payload.

Из 25.47°/+35.19°/s средняя команда сети даёт перелёт к 143.57° за 2 s.
Ослабление сгибателей на .05 в течение 200 ms даёт через .5 s 30.97°/+4.16°/s,
но после возврата сети рука снова разгоняется. Из 29.91°/+1.50°/s средняя
команда сети опускает руку к 19.43°, тогда как эвристика удерживает 30.01°.
Накопленный GAE в рассмотренных ветвях предпочитает физические улучшения;
одношаговый TD иногда имеет противоположный знак. Продолжения детерминированы,
а V относится к стохастической policy: это физические сравнения, не точный Q.
Ограниченные 2-секундные возвраты не включают последующие последствия.

Отчёты с source hashes: `runs/d1_movement_training_audit.json` и
`runs/d1_movement_replay_audit.json`. Чтение/проверки исходных ZIP, сохранённых
нормализаторов и physical fingerprint подтвердили неизменность исходных
артефактов. Подробная интерпретация и границы выводов —
[controller-learning-review.md](controller-learning-review.md#поэтапное-движение-фактические-данные).
Полный pytest не повторялся: в этом разборе изменены только диагностические
скрипты и документация, core dynamics/reward/observations/serialization прежние.

## Поэтапное обучение движения — 2026-11-03

Реализованы фиксированные ступени `myo.movement_curriculum` и runner
`myo.train_movement`: переход после двух полных успешных проверок, сохранение
лучшего результата, остановка по плато/бюджету, фактические rollout и строгая
проверка совместимости продолжения. Физика, direct-Beta action mapping,
формула reward и PPO/GAE не менялись. Программа и результаты —
[movement-curriculum.md](movement-curriculum.md).

Выполнены команды:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_movement --output-dir runs/d1_movement_curriculum \
  > runs/d1_movement_curriculum.log 2>&1
.venv/bin/python3 -m myo.train_movement \
  --resume runs/d1_movement_curriculum/stage_0_best.zip \
  --output-dir runs/d1_movement_curriculum_continued \
  > runs/d1_movement_curriculum_continued.log 2>&1
.venv/bin/python3 -m py_compile src/myo/movement_curriculum.py src/myo/train_movement.py tests/test_movement_curriculum.py tests/test_train_movement.py
git diff --check
```

Первый pytest в sandbox упёрся в `PermissionError` существующего теста loopback
UDP. Повтор полного pytest вне ограничения sandbox: **86 passed, 2 warnings
in 15.56 s**, exit 0. Это включает три проверки новых сценариев/runner:
холодное причинное начало, непрерывность физики при смене команды, отказ gates
при пассивной опоре/пролёте/неполном окне и совместимость resume. Два прежних
предупреждения SB3 относятся к нормализованному Box. Компиляция и
`git diff --check` также завершились с кодом 0.

Первый учебный процесс: exit 0, **47104 шага / 32 rollout / 457.89 s**,
`stage_budget_exhausted`. Лучшая оценка первого этапа улучшилась с 14.86343
до 9.68471 на шаге 41216, но успешных условий оставалось 0/6. На конце бюджета
были только три блока без значимого улучшения, поэтому выполнено продолжение
из лучших весов. Оно завершилось exit 0, **17664 новых шага / 12 rollout /
173.80 s**, `stage_plateau`: шесть блоков не улучшили исходную лучшую оценку.
Суммарно выполнено **64768** учебных шагов; конечный счётчик ветки — 58880,
поскольку продолжение восстановило block 14, а не последний block 16.
Этапы 1–5 не запускались. Успешной новой модели для демо нет.

В лучшей проверке без шума конечные углы 19.59–21.44° вместо цели 30°.
Отдельным вызовом `evaluate_movement` из inline Python проверены zero и
`baseline_action`: по шесть полных 4-секундных эпизодов, **2400 физических
управляющих шагов суммарно**, без optimizer и подготовки учебных стартов.
Эвристика прошла 6/6 (конечный угол около 29.99°), zero 0/6 (17.17°).
Отчёт `runs/d1_movement_curriculum_feasibility.json`.

Два разбора NPZ настоящего обучения, без новых симуляций, подтвердили посещение
углов выше пассивной поддержки и большие перелёты. Первый запуск: максимум
144.987°, выше 25° на 4.908% шагов; продолжение: максимум 145.037°, выше 25°
на 7.841%. В допуски угла ±3° и скорости ≤5°/s попали 32 и 13 отсчётов
соответственно. Самые длинные непрерывные серии — 0.12 s и 0.06 s; границы
эпизодов учтены. Отчёты `runs/d1_movement_curriculum_discovery.json` и
`runs/d1_movement_curriculum_continued_discovery.json`. Это обнаруженные краткие
состояния, а не успешное удержание и не доказательство конкретной причины плато.

Независимый пересчёт первого сохранённого rollout подтвердил GAE и returns
с максимальными расхождениями `6.48e-8` и `6.41e-8`; все массивы конечны.
Конечный bootstrap проверен по сохранённому наблюдению и исходной сети.
Ограничение: отдельные terminal observations при auto-reset не записаны,
поэтому внутренние timeout-bootstrap нельзя независимо пересчитать только
из NPZ. EV в отчётах относится к bootstrapped targets и сама по себе не
устанавливает верное ранжирование действий.

Финальная проверка через `load_controller` и `PPO.load` загрузила лучшие
checkpoints обоих запусков и последний block 6 продолжения. Совпали ZIP SHA,
счётчики, curriculum descriptor и fingerprints исходников runner, политики,
наблюдений и физики. Запись —
`runs/d1_movement_curriculum_final_artifact_check.json`; новых физических шагов
или обновлений весов эта проверка не делала. Физический SHA остался прежним:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Новые веса и учебные данные сохранены только в игнорируемом `runs/`.

## Копии actor: одно ограниченное обновление GAE/MC — 2026-11-03

После согласия пользователя на короткий опыт выполнены:

```bash
.venv/bin/python3 scripts/audit_mc_actor_update.py
.venv/bin/python3 -m py_compile scripts/audit_mc_actor_update.py
git diff --check
```

Все команды завершились с кодом 0. Основной запуск занял 62.81 s:
3 учебных и 12 проверочных 10-секундных эпизодов, **7500 управляющих шагов**.
Условия — исходное упражнение 20→75°, 1 kg, trigger/capacity=1; small block 3
выбран до сбора данных. Учебные seeds 0/1/2, проверочные 10/11/12 плюс
детерминированный прогон исходной и двух изменённых копий.

В памяти выполнены реальные actor-only optimizer steps, critic заморожен.
GAE(.95) и `MC_return - V_old` используют одинаковые свежие данные, исходные
веса/Adam и порядок minibatches. В обеих ветках **16 обновлений из 24**:
KL early stop перед 17-м. Это не завершённая эпоха и не длительное обучение.
Косинус градиентов .819; знак нормализованного advantage различается на 29.3%
отсчётов. Средний проверочный scaled discounted return: исходная −1.71105,
GAE −1.70787, MC −1.71454. Удержаний цели нет; deterministic около 15°.

Ограничения: конец 10 s объявлен настоящим терминальным концом диагностического
задания, с `V_terminal=0`, а исходный critic обучался с timeout-bootstrap.
Свежие данные содержат лишь микроподъёмы 1.19–2.72° у упора, не полноценное
полезное движение. Сохранены minibatch-нормировка и старый импульс Adam;
clipping применяется только к actor. Три проверочных seed не устанавливают
превосходство метода или способность обучиться на успешных подъёмах.

Отчёт `runs/d1_mc_actor_update_audit.json`, свежие данные в соседнем NPZ.
Повторным независимым пересчётом проверены все 1500 MC-return/advantage,
число проверочных эпизодов, SHA скрипта, исходных ZIP/metadata и физики.
Физический SHA прежний:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Исходные веса, critic и буферы неизменны; новые weight-файлы не сохранялись.
Полный pytest не перезапускался: core dynamics/reward/serialization не менялись.
Разбор опыта и источники по будущей иерархии —
[controller-learning-review.md](controller-learning-review.md).

## Нагрузка и обнаружение полезных действий — 2026-11-03

Выполнена дополнительная диагностика без обучения, шагов optimizer, изменения
physics/reward, конфигураций и checkpoints. Подробный разбор и ограничения —
[controller-learning-review.md](controller-learning-review.md).

Фактические команды:

```bash
.venv/bin/python3 scripts/audit_rest_reward.py
.venv/bin/python3 scripts/audit_excitation_barrier.py
.venv/bin/python3 scripts/audit_exploration_effort.py
.venv/bin/python3 -m py_compile scripts/audit_rest_reward.py scripts/audit_excitation_barrier.py scripts/audit_exploration_effort.py
git diff --check
```

Первый процесс остановлен Ctrl-C, **exit 130**, после сохранения двух полных
наборов zero/heuristic. Его первоначальный default включал ещё два контроллера;
ни один дополнительный NN-эпизод не выполнен. В окончательном скрипте default
содержит только zero/heuristic, повторных физических прогонов не было.
Оба набора завершили по 18 упражнений / 14700 шагов: **29400 шагов суммарно**.
Суммы проверены по сохранённым NPZ; использована компактная награда на каждом
шаге, не исходные tracking-компоненты базовой среды. Средняя raw-награда по
времени −1.66033 у zero и +0.31963 у heuristic; последняя лучше во всех 18
парных эпизодах также по конечному дисконтированному возврату с gamma=0.99.

Импульсный аудит завершился успешно: **54 импульса + 11 контролей**, каждый
с 1 s пассивной подготовки и 2 s наблюдения; **9750 управляющих шагов**,
124.6 s wall time. Все 65 проб прошли полностью без физических/численных
срывов. Внутри каждой массы совпадают хеши начального состояния, мышц, очереди
и истории. Массы 0.25/1/2 kg задавались при reset отдельных диагностических
эпизодов. Для 1 kg команда сгибателям 0.3 на 500 ms дала максимум 81.68° при
нулевых разгибателях и 17.94° при команде разгибателям 0.1. Даже импульс 0.1
на 20 ms дал небольшое улучшение угла и фактической награды относительно покоя.
Эти примеры не устанавливают вероятность случайного открытия или навык удержания.

Аудит усилий использовал только пять сохранённых frozen-probes, без новой
физики. На каждом рассмотрено 2300 отсчётов после первых 0.5 s и при цели >15°.
Сверены хеши NPZ/checkpoints и порядок наблюдений; восстановленные средние
policy совпали с записанными до `9.84e-7`. Строгие пороги одновременных команд
не объявляются необходимыми условиями движения; команды, активации и полное
натяжение сухожилия анализируются раздельно.

Отчёты: `runs/d1_rest_reward_audit.json` (и два NPZ),
`runs/d1_excitation_barrier_audit.json`, `runs/d1_exploration_effort_audit.json`.
Компиляция трёх скриптов и `git diff --check` — код 0. Подтверждены прежний
физический SHA `bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`
и SHA всех initial/four-block checkpoints обеих сетей. Полный pytest не
перезапускался: изменения касаются диагностических скриптов и документации.

## GAE и случайно найденные улучшения — 2026-11-03

Продолжена диагностика без обучения, изменения reward/физики и шагов optimizer.
Успешно выполнены:

```bash
.venv/bin/python3 scripts/audit_training_records.py --replay-first
.venv/bin/python3 scripts/audit_gae_targets.py
.venv/bin/python3 scripts/audit_exploration_discovery.py
.venv/bin/python3 -m py_compile scripts/audit_training_records.py scripts/audit_gae_targets.py scripts/audit_exploration_discovery.py
.venv/bin/python3 -m pytest -q tests/test_compact_protocol.py::test_fixed_protocol_cycles_conditions_and_preserves_physics_across_commands
git diff --check
```

Отчёты: `runs/d1_training_records_audit.json`, `runs/d1_gae_target_audit.json`,
`runs/d1_exploration_discovery_audit.json`; пошаговые массивы сохранены рядом
в NPZ. Компиляция трёх скриптов и `git diff --check` — код 0. Полный pytest
повторно не запускался: проверены диагностические скрипты с замороженными весами.
Существующий тест соответствия команд и награды — **1 passed in 2.23 s**.
Итоговая проверка SHA подтвердила неизменность физики и всех 10 checkpoints;
хеши двух скриптов с записанным `script_sha256` совпадают с их отчётами.

Из пересекающихся Monitor-буферов checkpoints восстановлены **144 исходные
суммарные награды завершённых эпизодов для каждой архитектуры**: 117600 шагов
и ещё 160 шагов незавершённого эпизода дают 117760. Это подлинные агрегаты
обучения, но не пошаговые траектории. Первый сбор отдельно воспроизведён из
initial-checkpoint: по 1472 шага, **2944 суммарно**, без `model.learn`;
все сохранённые статистики первого rollout совпали. Реконструкция не выдаётся
за найденную запись исходной траектории и не восстанавливает поздние обновления.

Проверка реального SB3 collector на шести синтетических переходах подтвердила
обработку termination, truncation и границы buffer: максимальная ошибка GAE
`7.90e-8`. В каждом реконструированном первом rollout независимо проверены
1471 внутренних равенства GAE, максимальная ошибка `3.32e-8`. Единственная
поправка к награде для timeout находится на шаге 1449. Последнее равенство
буфера отдельно не проверено: `last_value` реконструкции не сохранялся;
этот путь покрыт синтетической проверкой collector.
На тех же ранее сохранённых контрфактических траекториях сравнили
lambda 0.9/0.95/0.99/1.0. При горизонте 2 s первые три значения сохраняют
неверный знак сравнения во всех шести парах; lambda=1 совпадает с направлением
реальной награды в 6/6. При 0.5 s даже lambda=1 ошибается в 5/6 из-за конечного
bootstrap. Это пересчёт оценок, **не результат обучения с новой lambda**;
равенство GAE(1) возврату с bootstrap является алгебраическим тождеством.

Исследование случайных действий повторно использовало четыре набора
initial/final из предыдущей диагностики и собрало только шесть промежуточных
checkpoints: **14700 новых физических шагов**, один seed, по три номинальных
упражнения. В сумме проверены 24500 шагов десяти замороженных policy.
В 23000 отсчётах после исключения первых 0.5 s reset и цели 15° нет положительной
raw-награды или устойчивого удержания 0.3 s. При этом менее отрицательная
награда и частичный прогресс встречаются: small block 3 при неизменной цели
125° поднимается **14.873→21.686° за 0.26 s**, raw-награда меняется
**−3.825→−3.476**; превышение 20° длится 0.1 s. В финальном small есть подъём
14.641→21.027° за 0.42 s, но он тоже не закрепляется в управляемом движении.

В окне последнего подъёма средняя raw-GAE положительна (+0.04425), а после
центрирования по всему диагностическому набору отрицательна (−0.9372).
Это **не фактическая нормировка PPO minibatch**. Вероятности тех же сохранённых
действий по разным checkpoints меняются в обе стороны: окно block 3 становится
менее вероятным в block 4, собственное полезное окно block 4 — более вероятным.
Следовательно, утверждение «все найденные улучшения подавляются» не подтверждено.
Сравнение вероятностей на фиксированных наблюдениях не доказывает, что именно
эти действия встретились при обучении или вызвали конкретное обновление весов.
Подробная интерпретация — [controller-learning-review.md](controller-learning-review.md).

## Диагностика без продолжения обучения — 2026-11-03

По просьбе владельца обучение не возобновлялось: выполнены чтение checkpoints,
замеры представлений и короткие физические пробы с замороженными весами.
Ни `model.learn`, ни шаги optimizer не вызывались; физика, reward и смысл
прямых возбуждений сохранены. Разбор и сопоставление с MuscleMimic —
[controller-learning-review.md](controller-learning-review.md).

Успешно выполнены:

```bash
.venv/bin/python3 scripts/audit_policy_representations.py
.venv/bin/python3 scripts/audit_policy_behavior.py --output runs/d1_architecture_behavior_audit.json
.venv/bin/python3 scripts/audit_critic_signal.py
.venv/bin/python3 scripts/audit_critic_counterfactual.py --output runs/d1_critic_counterfactual_audit.json
.venv/bin/python3 scripts/audit_stochastic_counterfactual.py --output runs/d1_critic_stochastic_counterfactual_audit.json
.venv/bin/python3 -m py_compile scripts/audit_policy_representations.py scripts/audit_policy_behavior.py scripts/audit_critic_signal.py scripts/audit_critic_counterfactual.py scripts/audit_stochastic_counterfactual.py
git diff --check
```

Компиляция пяти скриптов и проверка пробелов завершились с кодом 0. Отчёты
представлений и критика: `runs/d1_architecture_weight_audit.json` и
`runs/d1_critic_signal_audit.json`; остальные указаны в командах. Это
диагностика поведения, не новый запуск pytest или свидетельство успешного демо.
Финальная проверка также подтвердила неизменность физического SHA и всех
10 ZIP (initial + четыре блока каждой архитектуры). Контрольные суммы отчётов
сохранены в `runs/d1_learning_review_manifest.json`.

- Обе последние policy теряют статические цели 20°/45°/75°/120°, в том числе
  после 2 s реального удержания эвристикой. В 23 коротких пробах выявлена
  поддержка руки нижним ограничением при продолжающемся возбуждении мышц;
  причина короткого провала не в утомлении. При цели 75° small создаёт около
  −8.72 Nm мышечного момента, wide — −1.02 Nm, то есть разгибает руку.
  Переключение на эвристику из точно той же истории возвращает угол к
  71.33°/71.66° за 2 s без reset и изменения нагрузки.
- Веса меняются; расширение сети само по себе не устранило поведенческую
  ловушку. Общая explained variance критика относительно GAE-целей около
  0.98 скрывает показатели подъёма/опускания: **0.051/−0.790** у small и
  **−0.052/−0.603** у wide. Отрицательная explained variance при малом
  разбросе целей сама по себе не доказывает причину провала.
- Выполнены 22 сравнения действий из одинаковых физических историй с
  deterministic-продолжением, затем отдельные 9 ветвей wide из одного
  стохастически достигнутого состояния. В последней проверке использованы
  три общих массива квантилей Beta: при одиночном `flexors +0.05` фактическая
  дисконтированная награда за 2 s улучшилась во всех трёх продолжениях, а GAE
  уменьшилась; обратное вмешательство ухудшило награду, но повысило GAE.
  Это локальная ошибка ранжирования при стохастическом продолжении, не
  доказательство единственной причины неудачи. Эффект действий мал, рука
  остаётся около нижнего упора; три пробы не являются проверкой обобщения.

Для общих случайных квантилей использована имеющаяся `mpmath`: максимальный
остаток Beta CDF `1.04e-10`; контроль известных квантилей дал ошибку не более
`5.7e-12`. Новые зависимости не устанавливались. Попытка
`.venv/bin/python3 runs/plot_architecture_comparison.py` завершилась отсутствием
`matplotlib`; график не создан, анализ выполнен по числовым отчётам.

## Сравнение малой и расширенной MLP — 2026-11-02

Запущены два новых локальных CPU-опыта с seed 0: прямые Beta-команды,
`--hidden-layers 128 128` и `--hidden-layers 1024 1024 512`, каталоги
`runs/d1_architecture_small_tanh` / `runs/d1_architecture_wide_tanh`.
Команды и условия — в [bounded-controller.md](bounded-controller.md).
Tanh, reward, физика, PPO, статистики наблюдений и 18 сценариев одинаковы;
не добавлены LayerNorm, память команды или teacher-метки. Физический SHA прежний.
Изменение ширины/глубины проверяется совместно, на одном seed; вывод об общем
превосходстве архитектуры из этого сравнения не следует.

Начальная проверка `runs/d1_architecture_initial_comparison.json`:

| Policy | Обучаемых параметров, actor+critic | Среднее время deterministic-вызова |
| --- | ---: | ---: |
| 128×128 | 232845 | 0.211 ms |
| 1024×1024×512 | 4740621 | 0.826 ms |

По 500 вызовов на CPU/один поток при параллельно работающем обучении;
это локальная оценка стоимости forward, не гарантия задержки GUI.
Runtime-загрузка обоих начальных ZIP побитово сохраняет deterministic-действия.
Центрирование входов совпало; все тензоры малой начальной policy совпали
с `runs/d1_bounded_beta/initial.zip`. Метаданные сохраняют фактическую архитектуру,
runner SHA и прежние физические/action/history контракты. Снимок исходника runner
сохранён в обоих каталогах как `runner.py`.
Отдельная попытка продолжить широкий checkpoint с `--hidden-layers 128 128`
завершилась ожидаемым `ValueError` до обучения; отчёт —
`runs/d1_architecture_resume_guard.json`. `git diff --check` — без ошибок.

После добавления выбора архитектуры выполнено `.venv/bin/python3 -m pytest -q`:
**82 passed, 1 failed, 2 warnings in 19.29 s**. Единственный отказ — запрет
UDP-сокета в sandbox. Отдельный запуск
`.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`
с разрешённым loopback: **1 passed in 0.21 s**. Все 83 проверки прошли
в двух запусках; это не результат обучения.

Обе серии завершились по `plateau` на **117760 шагах**. Последние оценки:
**43.12104** для 128×128 и **43.16332** для 1024×1024×512; у обеих **0/12
движений и 0/6 проходов**. На 2026-11-03 обучение не выполняется, полезная
новая demo-policy не получена. Подробности диагностики —
[controller-learning-review.md](controller-learning-review.md).

## Отказ от интегрирования выхода сети — 2026-11-02

Предложение трактовать нулевой выход как сохранение предыдущего возбуждения
отклонено: оно вводит искусственную память команды без биологического
обоснования. Удалены residual-policy, её initializer, runtime-интеграция и тест
этого отвергнутого контракта. Исходники сохранены только в ignored
`runs/rejected_residual_design/` для происхождения экспериментальных артефактов.
Были выполнены только инициализация и проверка необученных весов, `trained_steps=0`;
обучение PPO на этой архитектуре не запускалось. Успех короткого подготовленного
удержания не является выученным навыком.

В рекомендуемом контракте действие — прямое возбуждение 0…1. Нулевая команда
проходит обычную моторную задержку и динамику активации; история остаётся
наблюдением. Физические состояния и их инерция не заменяются интегратором policy.
Предшествующая persistent Beta также добавляет искусственную динамику;
её исходник/загрузка сохранены для воспроизводимости, рекомендация убрана.

Итог уже завершённых серий (оценка меньше — лучше):

| Серия | Статус / actor-шаги | Лучшая оценка | Успешные задания |
| --- | --- | ---: | --- |
| Persistent Beta, 10 эпох | plateau / 264960 | 37.343 | 0/12 движений, 0/6 проходов |
| Persistent Beta, 1 эпоха | plateau / 117760 | 42.600 | 0/12 движений, 0/6 проходов |
| Подготовленное удержание | stage_plateau / 19136 | 9.444 | 3/18 коротких удержаний в лучшем блоке |

Лучший учебный блок удержания (13248 шагов) отдельно проверен на номинальных
холодных командах: подъём 20→75° завершился на 15.00°, опускание 75→20° —
на 15.49°, устойчивого достижения нет. Отчёт:
`runs/d1_prepared_holding/best_stage_nominal.json`.
Новая демонстрируемая policy не получена; эти серии больше не выполняются.

После удаления отвергнутой архитектуры выполнено:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
git diff --check
```

Полный запуск в sandbox: **82 passed, 1 failed, 2 warnings in 15.52 s**;
единственный отказ — `PermissionError` при создании локального UDP-сокета.
Этот же тест отдельно с разрешённым loopback: **1 passed in 0.16 s**.
Таким образом, все 83 проверки прошли в двух запусках, без изменения теста
обмена командами. `git diff --check` — без ошибок. Это проверка удаления
архитектуры и совместимости оставшихся путей, не успех обучения.

## Подготовленные состояния для обучения удержанию — 2026-11-02

Добавлены `PreparedProtocol` и `myo.train_holding`. Перед actor-эпизодом
эвристика 2 s управляет обычными мышечными командами; затем actor получает
реальное текущее состояние с сохранением fatigue/задержки/истории/времени.
В buffer идут только действия actor; teacher-меток нет. Физический SHA прежний.
Этапы и ограничения — в [prepared-curriculum.md](prepared-curriculum.md).

Выполнена физическая проба холодных/подготовленных состояний для 45°/75°/120°,
начальной и обученной persistent Beta, seed 0. В холодных двухсекундных пробах
средний settled bonus практически нулевой; после подготовки 0.025–0.074.
Это доступность полезных состояний, не успешное удержание. Отчёт и снимок скрипта
сохранены в `runs/d1_prepared_holding_probe.json`, `runs/probe_prepared_holding.py`.

```bash
.venv/bin/python3 -m myo.train_holding --output-dir runs/d1_prepared_holding
.venv/bin/python3 -m pytest -q tests/test_compact_protocol.py
.venv/bin/python3 -m pytest -q
```

Целевой набор: **8 passed in 6.73 s**. Полный: **83 passed, 2 warnings in
37.77 s**, с разрешённым UDP loopback. Новая регрессия сравнивает handoff с
непрерывным прогоном, сохраняет изменившуюся capacity и фактическую историю,
проверяет порядок открытия команды и запрещает teacher при actor-шагах.
Предупреждения SB3 прежние. Наличие зелёных тестов не означает освоения навыка.

Первые четыре блока короткого удержания (1472/2944/4416/5888 actor-шагов)
дали учебные оценки **14.595/13.661/12.503/11.695**, успешных коротких
проверок **0/3/2/1 из 18**. Бонус >0.5 встречался примерно в 13–14% учебных
шагов. Это ещё полусекундные подготовленные упражнения; main cold-проверка
ими не заменяется. Это промежуточная запись; окончательный статус —
`stage_plateau` на 19136 actor-шагов (см. итог выше и `summary.json`).

Контроль с одной эпохой PPO завершился по **плато** на **117760 шагах**:
оценки 43.190/43.147/42.939/42.600, во всех блоках 0/12 движений и 0/6 проходов.
Уменьшение повторных обновлений само по себе не дало движения. Контроль с
десятью эпохами на 176640 шагах дал 37.551, также 0/12 и 0/6; номинальный
подъём заканчивается на 17.56°. Улучшение общей оценки не означает
освоения подъёма. Контроль затем завершился плато на 264960 шагах;
окончательные показатели приведены выше.

## Ограниченные возбуждения и авторегрессионное исследование — 2026-11-02

Добавлены `BetaExcitationPolicy` и `PersistentBetaPolicy`: пробы сразу лежат
в (0,1), deterministic-действие равно среднему распределения физических
возбуждений. У второго варианта среднее условной пробы зависит от предыдущей
команды в наблюдении; log-probability при replay использует ту же записанную
историю. Это часть policy, а не внешний фильтр или изменение динамики мышц.
Схема, параметры и команды — в [bounded-controller.md](bounded-controller.md).

Фактически запущены:

```bash
.venv/bin/python3 -m myo.train_bounded --output-dir runs/d1_bounded_beta
.venv/bin/python3 -m myo.train_bounded --persistence 0.9 \
  --output-dir runs/d1_bounded_persistent_beta
```

В обоих случаях обучение с нуля по физическим результатам, без teacher-меток,
CPU/один поток/seed 0, прежние 18 упражнений. Физический SHA остаётся
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Reward/value масштабированы на 0.01, входы центрированы по прежним обучающим
целым эпизодам, rollout 1472, minibatch 64, lr=0.0003, GAE lambda=0.95,
gamma=0.99, до 10 эпох, target KL=0.02. Исходная награда и критерии не менялись.

Независимая Beta после 29440/58880 шагов дала оценку **43.213/43.148**, оба раза
0/12 движений и 0/6 проходов. Серия остановлена для переработки исследования,
статус `stopped_for_exploration_redesign`, а не формальное плато. Последний
полный checkpoint — 58880; последний завершённый rollout до прерывания —
73600. Эти дополнительные несохранённые шаги не входят в выбранные веса.
Начальные номинальные подъём/опускание также проверены: оба закончились около 15°.

Физическая проба необученного авторегрессионного варианта на том же seed 0
посетила 99.40° в 10-секундном подъёме при persistence=0.9; при 0.97 максимум
59.06°. Это охват, не освоение команды. Отчёт — ignored
`runs/d1_persistent_beta_coverage.json`, использованный скрипт сохранён рядом.
Коэффициент 0.9 обеспечивает связь около 190 ms; он также меняет deterministic
динамику policy, поэтому сравнение не изолирует только случайный шум.

Targeted-команды `.venv/bin/python3 -m pytest -q tests/test_policy_beta.py`:
сначала **2 passed in 2.19 s**, после авторегрессионного варианта —
**3 passed in 3.59 s**. Полный набор после двух вариантов — **82 passed,
2 warnings in 46.60 s** с разрешённым UDP loopback. До этого независимая
версия дала **81 passed, 2 warnings in 33.26 s**; обычный sandbox блокировал
один UDP-тест (`80 passed`, `PermissionError` при создании сокета), поэтому
набор повторён с разрешённым локальным loopback, без изменения тестов.

Регрессии проверяют допустимость проб/совпадение среднего, сохранение
существенных возбуждений у расслабления, конечные likelihood/градиенты,
обновление PPO и перенос checkpoint. Для условного распределения дополнительно
проверены восстановление предыдущей команды из нормализованного наблюдения и
совпадение log-probability при перемешанном replay. Вручную проверены runtime
обеих policy, отказ при неверном/отсутствующем SHA и при подмене коэффициента
авторегрессии. Эти проверки не являются доказательством освоения движения.

После усиления runtime-проверки коэффициента/привязки истории полный набор
повторён: **82 passed, 2 warnings in 39.17 s**. `git diff --check` — без ошибок.

Дополнительное сравнение числа эпох:

```bash
.venv/bin/python3 -m myo.train_bounded --persistence 0.9 --epochs 1 \
  --output-dir runs/d1_bounded_persistent_one_epoch
```

Начальные 21 тензор двух авторегрессионных вариантов совпали побитово;
сравнение сохранено в `runs/d1_bounded_epoch_initial_comparison.json`.
У варианта с десятью эпохами после первого блока Adam выполнил 3433 шага,
у прежнего gSDE mixed на таком же физическом бюджете — 295. Поэтому отдельно
проверяется уменьшение повторного использования rollout; это гипотеза,
а не доказанная причина провала. Награда, seed, физика и критерии одинаковы.

На момент прерывания рабочей сессии варианты ещё выполнялись. У десяти эпох
полные проверки на 29440/58880/88320 шагах дали **42.787/42.921/42.870**,
все 0/12 движений и 0/6 проходов; последний наблюдавшийся rollout — 111872.
У одной эпохи первая полная проверка на 29440 дала **43.190**, также 0/12
и 0/6; собран блок до 58880, его оценка ещё выполнялась. Это промежуточные
результаты, не окончание серий и не полезный демонстрационный контроллер.
Итоговый статус/отчёты следует читать в `summary.json` соответствующих
каталогов: runner автоматически останавливается при готовности или плато.

## Локальная проверка удержания и распределения действий — 2026-11-02

Выполнен `scripts/probe_policy_holding.py` для
`runs/d1_feedback_refine/cycle_02.zip` и `runs/d1_feedback_mixed/cycle_02.zip`.
На каждом checkpoint проверены номинальные подъём/опускание по 10 s:
детерминированная policy, переключение на эвристику через 5 s, эвристика с начала.
Команды и физика сохранены, обучение не выполнялось. У первых двух вариантов
совпали хеши последовательностей наблюдений до переключения. Полные команды
и ограничения — в [ppo-diagnosis.md](ppo-diagnosis.md).

У refine переключение повысило среднюю награду последних 2.5 s
с −1.202 до +0.910 в подъёме и с −0.252 до +0.897 в опускании; конечные углы
74.94° и 19.84°. Это проверка доступной лучшей альтернативы, не имитационное
обучение. У нижнего ограничителя сырые средние двух сгибателей ≈−0.464/−0.440
при σ≈0.1: вероятность возбуждения >0.05 составляет ≈1.31e−7/4.98e−7 на
посещённых наблюдениях. Исследование после обрезания здесь сильно ограничено.
Эти маргинальные вероятности не означают независимых проб во времени.

Отчёты — ignored `runs/d1_feedback_holding_probe.json` и
`runs/d1_feedback_mixed_holding_probe.json`. Исходники dynamics, наблюдений,
reward, checkpoint/runtime и защищённой policy не изменялись; для добавленного
диагностического скрипта проверено фактическое выполнение. Предыдущий полный
набор из 79 тестов не повторялся. `git diff --check` — без ошибок.

## Диагностика PPO: шум, окно обновлений и удержание — 2026-11-02

Выполнены семь локальных CPU-серий `scripts/probe_ppo_feedback.py`, seed 0,
по 29440 новых управляющих шагов. Пять стартовали с общего начального actor/critic,
два продолжили один checkpoint с 29440 до 58880. Физика, груз 1 kg, задержки,
сухожилия, 18 фиксированных упражнений и критерии готовности сохранены.
Полные команды и ограничения — в [ppo-diagnosis.md](ppo-diagnosis.md).

| Опыт | Итоговая оценка (меньше лучше) | Движения / проходы |
| --- | ---: | --- |
| Обычный gSDE, 20 ms, rollout 128 | 43.380 | 0/12, 0/6 |
| Обычный gSDE, 200 ms, rollout 128 | 45.551 | 0/12, 0/6 |
| Unit-latent gSDE, 200 ms, rollout 128 | 40.394 | 0/12, 0/6 |
| Unit-latent gSDE, 200 ms, rollout 1472 | 27.550 | 0/12, 0/6 |
| Продолжение предыдущего с прежним шумом | 29.996 | 0/12, 0/6 |
| С нуля, rollout 1472, GAE lambda=1 | 38.961 | 0/12, 0/6 |
| Продолжение mixed с σ=0.1 | 23.980 | 0/12, 0/6 |

У обычного gSDE фактическая медиана σ выросла до ≈1.79/2.07. Нормирование
признаков только для шума удержало σ≈0.54; проверены выборка и log-probability.
Увеличение rollout улучшило RMSE номинального прохода ≈62→29°, но одновременно
уменьшило число Adam-обновлений 1142→295, поэтому механизм эффекта не изолирован.
У лучшего итогового варианта конец номинального подъёма 77.61° при цели 75°,
но RMSE последних 5 s 35.29°, установления нет. Опускания упираются примерно
в 14.9°. Ни один из этих checkpoint не признан готовым для демо.

Дополнительно выполнены физические пробы корреляции шума, реакции на разные
команды из общего префикса и трёх декодеров действия. Смена декодера не дала
устойчивого управления. Отчёты и снимки скриптов находятся в ignored `runs/`.
Старые демонстрационные веса не заменялись; GUI/Unreal не проверялись.

Побитово проверены общие начальные тензоры обычных вариантов, пары unit/mixed,
восстановление весов/Adam в продолжении. Между двумя продолжениями до обучения
различается только `log_std`; Adam совпадает полностью. Физический SHA не изменён.
Unit-checkpoint загружается через `myo.runtime.load_controller`, выдаёт 6 действий.
Неверный и отсутствующий SHA исходника exploration отвергаются. Старый runner
`myo.continue_compact` теперь отвергает reward_scale≠1 вместо молчаливой потери
масштаба награды; для таких опытов используется runner с восстановлением настроек.

Фактически выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_compact_protocol.py
.venv/bin/python3 -m pytest -q
git diff --check
```

Результат целевого набора — **7 passed in 6.39 s**; полного — **79 passed,
2 warnings in 57.73 s**, с разрешённым локальным UDP loopback. Предупреждения
SB3 о Box прежние. Добавлены регрессии сохранения амплитуды/выборки/likelihood
при масштабировании latent и запрета терять reward_scale при resume.
Диагностические серии завершены по бюджету сравнения, не по критерию сходимости.

## Контролируемая диагностика PPO — 2026-11-02

Выполнены `scripts/diagnose_compact_ppo.py` (сбор 14720 шагов без обновлений,
обучение critic на фиксированных целях, измерение градиентов), две серии
`--phase online --case baseline/scaled` по 14720 шагов и исследование
`--phase exploration`, `exploration-wide`, `exploration-fast-wide`.
Это один seed 0 и прежняя физика, без teacher-меток.
Команды, методика, версии и результаты — в [ppo-diagnosis.md](ppo-diagnosis.md).

На одинаковых данных после 200 обновлений EV critic на отложенных целых
эпизодах равна 0.008 у исходного варианта и 0.836 при масштабе целей 0.01.
Контрольный PPO точно воспроизвёл все веса прежнего smoke checkpoint.
Масштабирование награды/value уменьшило насыщение critic со 100% до 10.86%,
медианная EV последних 20 rollout выросла с ≈0 до 0.222. При этом подъём
20→75° всё ещё не освоен. Общий gradient clipping на первом пакете не
оказался единственной доказанной причиной; исследование углов начальным
Gaussian-actor оказалось очень слабым. С σ≈0.135 проход доходит лишь до 18–20°.
Увеличение одной длительности или одной амплитуды шума почти не расширило
проход; при σ≈0.541 и сохранении случайной компоненты на 200 ms тот же
необученный actor достигает 146.01°. Это охват состояний, не успешное tracking.
Старые checkpoints не менялись.

Артефакты — `runs/d1_ppo_diagnosis/`, диагностические веса без v2 metadata
не предлагаются для демо. Полный набор `.venv/bin/python3 -m pytest -q`:
**77 passed, 2 warnings in 49.90 s**, с разрешённым локальным UDP loopback.
Предупреждения SB3 о диапазоне Box прежние. Тесты не устанавливают качество
управления; для него выполнены отдельные физические прогоны, описанные выше.

## Продолжение компактного PPO до результата или плато — 2026-11-02

Добавлен `myo.continue_compact`: продолжение полного PPO checkpoint с actor,
critic, состоянием Adam и счётчиком шагов, проверками после каждых двух циклов,
сохранением каждого блока и лучшего оценённого варианта. Награда, физика,
гиперпараметры и фиксированный набор упражнений этой серии не менялись.
Seed остаётся 0; обучение локальное, headless, CPU, один поток PyTorch.
Критерии готовности/плато приведены в [evaluation.md](evaluation.md).

Фактически запущены:

```bash
.venv/bin/python3 -m myo.continue_compact \
  --controller runs/d1_compact_ppo_smoke.zip \
  --output-dir runs/d1_compact_continued --block-cycles 2 --patience 3
.venv/bin/python3 -m myo.continue_compact \
  --controller runs/d1_compact_continued/block_001.zip \
  --output-dir runs/d1_compact_resumed --block-cycles 2 --patience 3
.venv/bin/python3 -m pytest -q
```

Второй запуск — восстановление после прерывания рабочей сессии. В первом
сохранён и оценён checkpoint на 44160 шагах; лог оборвался на 69376 шагах
внутри следующего блока, который не успел сохраниться. Эти несохранённые
25216 шагов не входят в восстановленную модель. Старые веса/логи/отчёты
оставлены в `runs/d1_compact_continued`, его summary отмечен `interrupted`.
Второй запуск восстановил веса и оптимизатор с 44160, начал новый физический
эпизод с seed 0; это не побитовое продолжение потерянного RNG/состояния среды.
Между последующими блоками состояние обучения сохраняется.

Отдельно проверена загрузка исходного optimizer: 13 состояний параметров,
Adam step=638, сумма норм `exp_avg` ≈0.54648, то есть накопленные моменты
не обнулены. При первом пробном старте проверка metadata остановила процесс
до обучения из-за сравнения JSON-списков с Python-кортежами; сравнение приведено
к единому JSON-представлению без ослабления проверки содержимого протокола.

Серия завершилась автоматически со статусом **`plateau`** на **161920 шагах**
(около 11 циклов набора в сохранённой цепочке весов). Три блока после 73600
не дали накопленного улучшения хотя бы 2% от опорной оценки 43.467.
Процесс обучения завершился с кодом 0; дальнейшие обновления не запускались.

Итоговые результаты:

| Шагов в checkpoint | Оценка, меньше лучше | Одиночные движения | Проходы |
| ---: | ---: | ---: | ---: |
| 14720, исходный | 81.564 | 0/12 | 0/6 |
| 44160 | 78.945 | 0/12 | 0/6 |
| 73600 | 43.467 | 0/12 | 0/6 |
| 103040 | 43.677 | 0/12 | 0/6 |
| 132480, лучший | 43.429 | 0/12 | 0/6 |
| 161920, последний | 43.482 | 0/12 | 0/6 |
| Эвристика, та же физика и упражнения | 5.791 | 12/12 | 6/6 |

Снижение средней ошибки на 73600 не означает освоение команды: при подъёме
и опускании рука заканчивает около 14.85°, возле нижнего упора. На 44160 подъём
с trigger=1/capacity=1 заканчивался на 21.33°, опускание — на 143.71°.
У лучшего варианта оба движения заканчиваются на 14.894°, у последнего —
на 14.835°. Все оценённые эпизоды завершены, но это не успешное управление:
в последней оценке пик реакции нижнего joint limit достиг 91.93 Nm.

Лучший checkpoint — `runs/d1_compact_resumed/best.zip`, копия `block_003.zip`,
в паре с `.zip.metadata.json`; SHA:
`dee59144ff0cbfb3ab849ae93eec666b81efc518f1323bc53e4bfcb70841b57b`.
Последний `block_004.zip` имеет SHA:
`054a61ecbcf3ee25f75334ff5b85503d2278882861cd1a9c95bd67b9b34df71b`.
Оба проверены через `myo.runtime.load_controller`: hash/контракт совместимы,
обычный actor выдаёт шесть возбуждений. Это проверка загрузки, не качества
поведения. Все веса и отчёты остаются локальными в ignored `runs/`.
`runs/d1_compact_resumed/summary.json` содержит критерии, историю и причину
остановки; `evaluation_000.json`…`evaluation_004.json` — полные сценарии.

Для диагностики без обновлений весов выполнены локальные скрипты:

```bash
.venv/bin/python3 /tmp/myo_probe_compact_policy.py \
  runs/d1_compact_ppo_smoke.zip runs/d1_compact_continued/policy_probe_parent.json
.venv/bin/python3 /tmp/myo_probe_compact_policy.py \
  runs/d1_compact_continued/block_001.zip runs/d1_compact_continued/policy_probe_001.json
.venv/bin/python3 /tmp/myo_probe_compact_policy.py \
  runs/d1_compact_resumed/block_001.zip runs/d1_compact_resumed/policy_probe_001.json
.venv/bin/python3 /tmp/myo_probe_compact_policy.py \
  runs/d1_compact_resumed/best.zip runs/d1_compact_resumed/policy_probe_best.json
.venv/bin/python3 /tmp/myo_compare_compact_rewards.py
```

Копии этих экспериментальных скриптов сохранены в ignored-каталоге
`runs/d1_compact_resumed/`. Первый собирает все 2450 наблюдений первых трёх
упражнений (trigger=0.3, capacity=1), измеряет скрытые слои/выходы сохранённой
сети и отдельно сравнивает команды 20°/75°/125° при одинаковой начальной позе.
Второй сравнивает фактические слагаемые reward actor и эвристики на этих же
трёх упражнениях; он не использует действия эвристики как обучающие метки.

Измеренные признаки проблемы:

- Уже у исходного checkpoint весь второй Tanh-слой critic имеет `abs(output)>0.99`.
  На 2450 состояниях предсказанная ценность меняется лишь от −33.19603 до
  −33.19402. На 44160 — от −81.01779 до −81.01753, на 73600 — от −99.20367
  до −99.20338. В журнале PPO `explained_variance` близка к нулю.
  У выбранного лучшего checkpoint на 132480 этот признак сохраняется:
  99.85% значений первого скрытого слоя critic и 100% второго имеют
  `abs(output)>0.99`, ценность лежит в диапазоне −147.69704…−147.69688.
- Во всех 916 записях `explained_variance` возобновлённой серии абсолютное
  значение <0.001. Из 920 PPO rollout в 877 обновления закончились раньше
  десяти эпох из-за ограничения KL. Это остановка отдельного обновления,
  не причина завершения всего процесса: вся серия остановилась по оценке поведения.
- На 44160 детерминированные возбуждения BICshort и всех трёх трицепсов
  обрезаются до нуля на всём измеренном участке. На 73600 режим изменился:
  BIClong/BRA обнулены, TRImed обрезается до 1 примерно на 97.5% наблюдений.
  Это режимы почти постоянного управления, а не успешное слежение за целью.
  У лучшего checkpoint BIClong и TRImed равны 1 на всём измеренном участке,
  BRA равна 0, TRIlat обрезается до 1 примерно на 91.9% наблюдений.
- На 73600 средняя награда actor за шаг равна −2.614/−2.410/−0.715 для
  прохода/подъёма/опускания, у эвристики +0.093/+0.648/+0.655 соответственно.
  Следовательно, на этих упражнениях текущая награда предпочитает правильное
  движение упору. Это не доказывает оптимальность самой функции награды.

Насыщение critic и обрезание выходов измерены; их роль в срыве оптимизации,
масштаб returns и соотношение обновлений actor/critic требуют отдельного
контролируемого опыта. Из этих данных нельзя заключать, что проблема в силе
мышц, нехватке числа нейронов или принципиальной неспособности PPO учиться.
Следующий предмет разбора — масштаб целей critic и его оптимизация, а также
параметризация распределения действий до обрезания в допустимые возбуждения.
Новые настройки в этой серии не проверялись. **Нового пригодного PPO-контроллера
для демонстрации не получено**; продолжать те же обновления после плато не стали.

Полный набор после изменения продолжения/сериализации:
**77 passed, 2 warnings in 34.30 s**, с разрешённым локальным UDP loopback.
Два предупреждения SB3 о несимметричном диапазоне Box сохранены.
Новые регрессии проверяют накопление небольших улучшений при обнаружении
плато и отказ считать готовым демо с одним проваленным направлением движения.
Прохождение тестов не заменяет оценку обученного управления.

## Компактные упражнения и награда за результат — 2026-11-02

По решению владельца добавлены `myo.train --protocol compact` и
`myo.evaluate --suite compact`: один seed 0, груз 1 kg, trigger 0.3/0.6/1.0,
начальная capacity всех мышц 1.0/0.8. Для каждого сочетания — непрерывный
проход 15°,25°,…,145°,150°,145°,…,15° (29 s) и два отдельных движения
20→75° / 75→20° (по 10 s). Всего 18 эпизодов / 294 s / 14700 шагов на цикл.
В этом запуске нет пяти минут удержания, перебора seeds или учительских меток.
Спецификация награды, допусков и команды запуска — в [evaluation.md](evaluation.md).

Физика и её hash не менялись:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Сценарий управляет командами и reward; начальная масса/capacity задаются только
при reset. Сглаженная команда и её история в начале согласуются с позой.
Первая пробная серия выявила сохранение цели 75° при старте руки с 20°;
три пробных процесса остановлены до завершения, их логи сохранены как
`runs/d1_compact_*.initialization_trial.log`. После исправления вся серия
запущена заново. Эти прерванные попытки не входят в результаты ниже.

Фактически выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_compact_protocol.py tests/test_evaluate.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --protocol compact --steps 14700 --seed 0 --threads 1 \
  --log-std-init -2 --target-kl 0.02 --output runs/d1_compact_ppo_smoke.zip
.venv/bin/python3 -m myo.evaluate --controller heuristic \
  --config configs/d1_train.json --suite compact --seed 0 \
  --output runs/d1_compact_heuristic.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite compact --seed 0 --output runs/d1_compact_previous_actor.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_compact_ppo_smoke.zip \
  --suite compact --seed 0 --output runs/d1_compact_ppo_evaluation.json
```

Целевые проверки — **5 passed in 1.44 s**; полный набор —
**75 passed, 2 warnings in 38.11 s** с разрешённым локальным UDP loopback.
Предупреждения SB3 о диапазоне Box прежние. Новые регрессии проверяют
начальную команду/историю, физическую непрерывность через смену цели и учебный
лимит, отсутствие teacher-вызовов, предпочтение раннего точного достижения,
различие пересечения цели и установления, отказ считать прерванное окно успехом.

Короткий PPO-прогон завершён: **14720 шагов** (округление SB3 до 128),
**18 завершённых эпизодов** и начало следующего цикла. MLP 128×128,
без imitation и обученного normalizer; параметры и порядок наблюдений сохранены
в sidecar. SHA checkpoint:
`c7d282b88de4314439ccfa77572c6dcff1c79a6eb29223bbd9ed2ed00769fad0`.
SHA исходника протокола:
`2ea2b971dabb3e97056972f3d70566e11a27dbdea4deac6106ca859f52312776`.
Это проверка работающего обучения по reward, не подтверждение сходимости.

Эвристика и прежний imitation actor завершили все 18 сценариев без физических
или численных срывов. Условие установления: ±3°, скорость ≤5°/s, удержание до
конца текущей команды минимум 0.3 s. Отсчёт — от выдачи команды, не от достижения
сглаженной целью конечного угла. Это оценка на фиксированном учебном наборе.

| Проверка | Эвристика | Прежний `contact_weighted` |
| --- | --- | --- |
| Подъём 20→75°, trigger 1, capacity 1 | 75.00°, установление 1.44 s | 21.52°, установления нет |
| Опускание 75→20°, trigger 1, capacity 1 | 20.00°, установление 1.38 s | 17.17°, внутри допуска ±3°, но ошибка −2.83° |
| Проход вверх-вниз, trigger 1, capacity 1 | Установление на 19/29 командах | На 1/29 командах |
| Команда 150° в этом проходе | 141.75° к концу окна, контакт | 20.85°, до контакта не доходит |

Для эвристики подъёмы во всех шести сочетаниях установились за 1.44–1.46 s,
опускания — за 1.38 s. В коротком проходе некоторым доступным точкам не хватает
односекундного окна для полного установления; это измерение быстроты, не вывод
о недостижимости. Контактные 145°/150° сохраняются в отчёте вместе с нагрузками.
Прежняя сеть провалила подъём из 20° во всех шести сочетаниях; её хорошие
результаты из стартовой позы 75° не переносились на это упражнение.
Полный круг оценки занял 144.8 s у heuristic и 148.9 s у прежнего actor
при одновременном локальном выполнении с обучением; это не изолированный benchmark.

Оценка нового PPO завершена: все 18 сценариев прошли без численных/физических
срывов, но управление **не освоено**. При свежей capacity оба одиночных движения
заканчиваются около 143.3–143.4° в контакте вместо заданной цели. При capacity
0.8 подъём остаётся около 20.5°, опускание заканчивается около 143.1°.
Ни одно из 12 одиночных движений не установилось в целевом положении.
Полный круг занял 100.2 s; это один короткий опыт с seed 0, не сравнение seeds
и не доказательство невозможности обучения PPO. Checkpoint оставлен как smoke
в игнорируемом `runs/`; в демо по умолчанию он не включён. Награда прошла
поведенческие проверки раннего/точного достижения, однако её достаточность
для сходимости PPO данным коротким опытом не подтверждена.

`git diff --check` прошёл. Старый `d1_actor_contact_weighted.zip` и его
sidecar не менялись; текущий physical fingerprint по-прежнему совместим.
Следующие прогоны могут повторять тот же компактный набор с тем же seed;
никаких фоновых обучений или пяти­минутных проверок после этой серии не оставлено.

## Обучение контроллера под профильный контакт — 2026-11-01–02

По новой команде владельца начато обучение с нуля под текущую физику.
Старый `d1_actor_calibrated_transitions.zip` и его sidecar сохранены без изменений.
Первый этап — imitation того же нейросетевого actor, без обновлений PPO:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 101 --threads 1 --warm-start-steps 60000 \
  --command-imitation --imitation-rounds 3 --log-std-init -4 \
  --output runs/d1_actor_contact_initial.zip > runs/d1_actor_contact_initial.log 2>&1
.venv/bin/python3 -m myo.evaluate --controller heuristic \
  --config configs/d1_train.json --suite contact \
  --output runs/d1_contact_heuristic_contact.json
.venv/bin/python3 -m pytest -q
```

Сбор начинается в позах не выше 135°, чтобы не создавать глубокое пересечение
оболочек при reset. Это только распределение начальных состояний, не новый
предел движения или команды. Высокие цели достигаются обычными мышечными
возбуждениями. Механика, teacher, задержки и состав наблюдений не изменены;
`dynamics_sha256` сохраняется равным `bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
В конфигурации обучения явно записаны стандартные параметры контакта.

Добавлен `--suite contact`: достижимая цель 138°, команда 175° с возвратом
к 125°/45°, release и forced zero после высокой команды из идентичного состояния.
Эвристика завершила все четыре сценария: 138° без контакта; возврат к 44.996°;
после отпускания — 17.167°. Максимальная контактная сила в маршруте возврата
69.23 N, проникновение 4.062 mm. Сравниваемый снимок до release/forced zero
совпал. Эти результаты относятся к teacher, не к обучаемой сети.

После изменения сбора начальных состояний и сценариев оценки полный набор:
**72 passed, 2 warnings in 27.45 s**, с разрешённым локальным UDP loopback.
Первый этап завершён: 60 тыс. переходов, 66 обучающих и 7 отдельных
validation-эпизодов (6300 переходов). RMSE возбуждений по раундам:
0.00999 / 0.01974 / 0.02053; выбраны эпохи 15 / 19 / 1. Физических срывов
и выходов за учебный диапазон в сборе не было. Checkpoint:
`runs/d1_actor_contact_initial.zip`, SHA
`2654057df9764f6093a756a8b1ec37036625a3b578f025a34aeb0549c913ad63`.

Самостоятельные проверки первого checkpoint выявили неприемлемые ошибки:

| Проверка | Результат первого actor |
| --- | --- |
| 30 s, цели 75° / 120° / 125° | Конечные углы 76.10° / 117.58° / 122.76° |
| Контакт → release | К 24 s остаётся на 121.44°, возбуждение сгибателей ≈8.6% |
| То же состояние → forced zero | 17.167°; одинаковый снимок перед ветвлением |
| 300 s, цель 75° | 91.676°, capacity сгибателей ≈78.4% |
| 300 s, цель 125° | 119.781°, capacity ≈79.7% |
| Ещё 120 s после release с цели 125° | 98.706°, возбуждения ≈12.3%, capacity продолжает снижаться |

Файлы: `runs/d1_actor_contact_initial_{commands,holds,contact,endurance}.json`.
Это промежуточный неудачный actor; отсутствие численных срывов не делает его
пригодным контроллером. После этого запущено исправление:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 111 --threads 1 --warm-start-steps 32000 \
  --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_contact_initial.zip \
  --imitation-curriculum endurance_contact \
  --output runs/d1_actor_contact_refined.zip > runs/d1_actor_contact_refined.log 2>&1
```

Новый набор `endurance_contact` содержит 20 семейств: прежние удержания,
асимметричную capacity, отпускание и покой, плюс release после команд
155°/175°, возврат 175° → 125° → 45° и удержание 138° со сниженной capacity.
Высокие позы достигаются движением; состояние во время эпизода не исправляется.
Отдельные 16 тыс. validation-переходов покрывают все семейства. Отбор весов
сравнивает parent и кандидатов по удержанию, отпусканию и возврату;
точность достижения возле контакта оценивается при доступных 138°.
Награды за достижение недоступного угла через продавливание оболочек в отборе нет.
Контактные сценарии отбора частично совпадают по командам с итоговой suite;
они не являются независимой проверкой обобщения. Для дополнительной диагностики
подготовлены отдельные последовательности с массой 0.8/1.25 kg и другими целями.
После добавления набора полный тест: **72 passed, 2 warnings in 27.24 s**.
Второй этап завершён: 32 тыс. переходов, 46 train / 23 validation-эпизода.
Выбран первый раунд, эпоха 80; второй раунд ухудшил поведение и не заменил веса.
SHA `d1_actor_contact_refined.zip`:
`c6e323edd788332508231b891d0fb35211f31495660a9d1bd1f852a6c247ca1e`.
Сбор не имел физических срывов или выходов за учебный диапазон.
При этом отбор на массе 0.95 kg пропустил ошибку возврата при номинальных 1 kg.

| Проверка | Refined |
| --- | --- |
| 30 s, цели 75° / 120° / 125° | 75.909° / 118.274° / 124.470° |
| Команда 175° → 125° → 45°, 1 kg | Конечные 35.280°, tail RMSE 11.399° |
| Контакт → release | 17.167°, установившиеся возбуждения всех мышц — 0 |
| Удержание 300 s, цели 75° / 125° | 73.970° / 126.236° |
| 120 s отдыха после обоих удержаний | 17.167°, возбуждения — 0 |
| Слабый триггер 0.1, цель 105° | 17.167°; поведение не освоено |

Затем увеличен вес слабого триггера в supervised loss:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 121 --threads 1 --warm-start-steps 16000 \
  --command-imitation --imitation-rounds 1 \
  --resume-imitation runs/d1_actor_contact_refined.zip \
  --imitation-curriculum endurance_contact --imitation-weak-weight 6 \
  --output runs/d1_actor_contact_weighted.zip > runs/d1_actor_contact_weighted.log 2>&1
```

16 тыс. переходов, 23 train / 23 validation-эпизода. Выбрана эпоха 35.
SHA `280f68770913f73002e8f8913dd02d25de09e5f396dbb90677ef66045909836c`.
Сила, утомление, teacher и runtime не менялись. Полный тест после добавления
весов: **72 passed, 2 warnings in 28.92 s**.

| Проверка | Weighted |
| --- | --- |
| 30 s, цели 75° / 120° / 125° | 75.593° / 104.870° / 121.438° |
| Команда 175° → 125° → 45°, 1 kg | 142.82° / 121.30° / 46.31° в моменты 10/20/30 s |
| Обычное опускание к 45° | 45.184° |
| Слабый триггер 0.1, цель 105° | 89.026°; улучшение, но цель не достигнута |
| Удержание 300 s, цели 75° / 125° | 74.541° / 123.495° |
| Release после контакта и после обоих удержаний | 17.167°, установившиеся возбуждения — 0 |

Оба checkpoint проверены `myo.evaluate` с suites `holds`, `commands`,
`extension`, `contact`, `endurance`; JSON и логи лежат под соответствующим
префиксом `runs/d1_actor_contact_{refined,weighted}_*`.
Диагностика `runs/check_contact_novel_commands.py` с массами 0.8/1.25 kg выявила
крупные ошибки промежуточных целей при обоих actor, хотя отпускание сработало.
Это не контроллер произвольной нагрузки или начальной позы.

Для `weighted` также выполнен offscreen-прогон:

```bash
MUJOCO_GL=egl .venv/bin/python3 runs/render_contact_actor.py \
  --controller runs/d1_actor_contact_weighted.zip --output runs/contact_weighted_viewer_qa
```

Просмотрены четыре кадра: удержания 125°/138°, контакт при команде 155° и
расслабленная рука. Все позы получены действием сети. Полное интеграционное
состояние MuJoCo и телеметрия до/после каждого рендера совпали.
Отчёт — `runs/contact_weighted_viewer_qa/report.json`. У нижней позы кисть
слегка перекрывает первую строку экранной подсказки; интерактивный GLFW-сеанс
и темп реального времени этой проверкой не подтверждены.

Исторически второй этап использовал равные веса примеров; поддержка
`--imitation-weak-weight` для контактного набора появилась на третьем этапе.
Кроме того, ниже исправлено распределение начальных поз и отбор. Поэтому
повтор прежних команд на новом коде не обязан воспроизводить прежние веса.
Индивидуальные настройки и результаты каждого запуска записаны в sidecar.

После регрессии цели 120° в контактный набор добавлены 30-секундные подъёмы
75° → 120°/125° в каждом цикле вместо старта сразу в конечной позе.
Отбор теперь также проверяет эти подъёмы и возврат из контакта при 1 kg,
сохраняя проверку возврата при 0.95 kg. Это диагностические сценарии отбора,
не независимый тест обобщения. Четвёртый этап:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 131 --threads 1 --warm-start-steps 36000 \
  --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_contact_weighted.zip \
  --imitation-curriculum endurance_contact --imitation-weak-weight 2 \
  --output runs/d1_actor_contact_balanced.zip > runs/d1_actor_contact_balanced.log 2>&1
```

После изменения свежих подъёмов и отбора выполнен полный
`.venv/bin/python3 -m pytest -q`: **72 passed, 2 warnings in 24.42 s**,
с разрешённым локальным UDP loopback. Предупреждения SB3 о диапазоне Box
прежние.

Четвёртый процесс завершился с кодом **143** до сохранения checkpoint;
причина по логу не установлена. Первый раунд собрал 18 тыс. переходов и
проверил кандидатов. Подъёмы 120°/125° улучшились примерно до 119.6°/124.9°,
слабый триггер — до 101.5°, но возврат к 45° заканчивался около 50.2°/50.7°.
Из-за двух превышений порога 5° критерий отбора сохранил parent, несмотря
на его гораздо большую ошибку подъёма к 120°. Это ограничение нынешнего
порогового отбора; пригодность нового распределения данных не доказана.
Второй раунд не завершён, `runs/d1_actor_contact_balanced.zip` не создан.
Исправленный сбор и отбор остаются в коде, но успешного обучения с ними
не заявляем. Запущенных фоновых обучений к завершению работы нет.

Для исследования оставлен **`runs/d1_actor_contact_weighted.zip`** со своим
sidecar, SHA указан выше. Это третий завершённый этап, не результат четвёртого.
Все три завершённых этапа собрали 108 тыс. обучающих переходов; не каждый
раунд вошёл в выбранные веса. Веса не включены в git и не заменяют старую
отслеживаемую пару. Эвристика остаётся запуском по умолчанию.

Фактически выполненные проверки `weighted` (для `refined` использован тот же
набор suites с соответствующими именами файлов):

```bash
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite holds --output runs/d1_actor_contact_weighted_holds.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite commands --output runs/d1_actor_contact_weighted_commands.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite contact --output runs/d1_actor_contact_weighted_contact.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite extension --output runs/d1_actor_contact_weighted_extension.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite endurance --output runs/d1_actor_contact_weighted_endurance.json
.venv/bin/python3 runs/check_contact_novel_commands.py \
  --controller runs/d1_actor_contact_weighted.zip \
  --output runs/d1_actor_contact_weighted_novel.json
```

Первые четыре suite вызывались последовательно через `myo.evaluate.main` в
одном Python-процессе с ровно этими аргументами; endurance и отдельная диагностика
— указанными CLI. Все 21 сценарий `weighted` завершились без физических и
численных срывов. Это не значит, что все команды выполнены: ошибки приведены
выше. Снимки ветвления совпали в `commands`, `contact`, `extension`.
За последние 5 s трёх обычных удержаний std угла — 0.0252°/0.0226°/0.0217°;
малый разброс вокруг неверной цели 120° не означает точного управления.
В пятиминутных опытах capacity сгибателей снизилась до 77.24%/79.95%,
после ещё 120 s отдыха — 95.73%/96.27%; возбуждения всех мышц равны нулю.
Это результаты нашей capacity proxy, не подтверждение человеческой физиологии.
Пик силы контакта в возврате — 66.64 N, проникновение — 3.93 mm.
В `extension_release` есть пик реакции нижнего ограничения 8.89 Nm;
даже успешное расслабление не является доказательством безударного торможения.

Проверены четыре рендера, загрузка checkpoint с текущим fingerprint и
`git diff --check`. Старый отслеживаемый actor сохранил SHA
`816cad5d63ba518d0f4e4771bc199e13897de2ecc10100739845080c9ef18399`.
Произвольные грузы, другие наклоны стенда и полная D1-приёмка этой серией
обучения не закрыты.

## Профили контактных оболочек и настройка мягкости — 2026-11-01

Два прежних эллипсоида заменены непрерывными выпуклыми профилями: 7 сечений
плеча и 6 предплечья, по 16 вершин в каждом. Продольные размеры опираются
на положения локтя и запястья MyoArm; поперечные размеры — инженерные оценки.
Есть утолщение плеча, сужение у локтя и к запястью. Область общего шарнира
исключена из контактного объёма. Это собственная процедурная форма, без
импорта BodyParts3D. Параметры записаны в локальный manifest.
Одна пара мешей может дать несколько точек контакта; телеметрия суммирует
нормальные силы и отдельно считает момент относительно локтя.

Мягкость задают `tissue_contact_time_constant=0.03 s` и
`tissue_contact_transition_depth=0.015 m`. В `d1_myoarm_soft.json` первое
значение увеличено до 0.05 s, остальное совпадает. Импеданс контакта
возрастает от 0.1 до 0.95 по мере проникновения. Это податливость решателя,
зависящая от геометрии и эффективной инерции, а не измеренный материал тканей.
Меши допускают пересечение, но визуально не сплющиваются. Активация их форму
или мягкость пока не меняет; верхний joint limit остаётся `+inf`.

Контроллер не адаптировали. Новый `dynamics_sha256`:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Сохранённый actor и sidecar не менялись, SHA весов остаётся
`816cad5d63ba518d0f4e4771bc199e13897de2ecc10100739845080c9ef18399`;
загрузка отклонена проверкой несовместимой физики. Во всех опытах ниже
использована прежняя эвристика либо явно заданное диагностическое воздействие.

Фактически выполнены:

```bash
.venv/bin/python3 scripts/prepare_myoarm.py
.venv/bin/python3 -m pytest -q tests/test_myoarm_geometry.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/audit_tissue_contact.py --output runs/profile_contact_response.json
.venv/bin/python3 scripts/audit_tissue_contact.py --config configs/d1_myoarm_soft.json --output runs/profile_contact_response_soft.json
.venv/bin/python3 runs/probe_profile_contact_geometry.py
.venv/bin/python3 runs/check_profile_contacts.py
MUJOCO_GL=egl .venv/bin/python3 runs/render_profile_contacts.py
git diff --check
```

Assets пересобраны из 39 проверенных локальных файлов без загрузки.
Геометрические проверки: **10 passed in 0.99 s**. Первый полный запуск
в sandbox дал 71 passed и отказ существующего UDP-теста открыть сокет;
повтор с разрешённым loopback: **72 passed, 2 warnings in 18.05 s**.
Предупреждения SB3 о диапазоне действий прежние. Проверены отсутствие добавленной
массы/инерции, свободные позы 15–135°, предотвращение прежнего проворота,
отдельная телеметрия контакта и влияние обоих параметров мягкости.

Первое касание — **139.9289°**, одинаковое в стандартном и мягком вариантах.
В `audit_tissue_contact.py` фиксируются поза и скорость, отключены гравитация,
приложенные силы и собственное демпфирование сустава; мышцы и интегрирование
не вызываются. Это мгновенный отклик решателя, не равновесие удержания:

| Максимальное проникновение | Сила при нулевой скорости, стандарт | Более мягкий вариант |
| --- | ---: | ---: |
| 0.302 mm | 0.34 N | 0.12 N |
| 2.412 mm | 6.50 N | 2.34 N |
| 4.980 mm | 37.96 N | 13.66 N |
| 7.692 mm | 132.11 N | 47.56 N |

При той же глубине 4.980 mm и скорости сгибания локтя 0.5/2 rad/s
стандартный вариант дал 95.12/266.62 N, более мягкий — 47.96/150.86 N.
Это угловая скорость, не линейная скорость каждой точки контактного пятна.
Сила возрастает с глубиной и скоростью сближения; 15 mm — масштаб перехода,
а не запрет на большее проникновение.

Механическое воздействие +100 N·m в течение 3 s от 125° дало максимум
**153.482°**, итог **146.479°**, пик проникновения 18.20 mm и суммарной силы
3370 N. Без оболочек тот же скелет в регрессии проходит за 180°.
Внешний момент используется только в тестовом стенде, не в runtime-контроллере.

Восемь непрерывных 16 s сценариев с 1 kg (`profile_contact_behavior.json`)
завершились без физического или численного сбоя: удержание и маршрут
75° → 175° → 75° → release для обычного, горизонтального, перевёрнутого
и более мягкого вариантов. Обычный/горизонтальный удержали 125°,
перевёрнутый — 75°. В контактной фазе обычный вариант установился на
142.875° с 3.557 mm и 35.09 N, более мягкий — на 143.787° с 4.788 mm
и 33.97 N. После обратной команды в 12 s углы всех вариантов лежали
в 74.976–75.523°, контакта не было. После release в 16 s обычный/мягкий
оказались около 17.167°, горизонтальный — 16.172°, перевёрнутый — 121.378°
из-за другого направления тяжести. Достижение запрошенных 175° не заявляется.

Максимальное возбуждение сгибателей `[1,1,1,0,0,0]` на 3 s от 125°
проверено с обычной моторной задержкой, при одинаковом периоде управления 20 ms:

| Контакт | dt | Максимальный угол, выборка 50 Hz | Конечный угол | Пик силы по подшагам | Пик проникновения |
| --- | ---: | ---: | ---: | ---: | ---: |
| Стандартный | 1 ms | 147.338° | 145.280367° | 774.30 N | 9.668 mm |
| Стандартный | 0.5 ms | 147.384° | 145.280373° | 775.25 N | 9.753 mm |
| Более мягкий | 1 ms | 150.375° | 146.287505° | 628.18 N | 13.756 mm |
| Более мягкий | 0.5 ms | 150.439° | 146.287511° | 627.58 N | 13.842 mm |

Реакция joint limit во всех четырёх опытах нулевая. Эти близкие результаты
подтверждают проверенные режимы, не произвольные нагрузки и шаги интегрирования.

EGL сохранил десять кадров трёх ориентаций и двух вариантов контакта,
с оболочками и без: `runs/profile_contact_viewer_qa/report.json`.
Дополнительный inline EGL-прогон сохранил позы 15/75/135° и
`pose-checks.json`. Визуально проверены форма и совмещение оболочек, обычный
и мягкий контакт, три ориентации и дополнительные позы. Во всех 13 рендерах
интеграционное состояние и телеметрия совпали до/после изображения.
В позе 15° кисть частично заходит под нижнюю подсказку управления;
реальное GLFW-окно и пользовательский ввод этим offscreen-прогоном не проверены.

## Первые эллипсоидные оболочки и ориентация плеча — историческая проверка

В предыдущую механику были добавлены две фиксированные контактные оболочки плеча
и предплечья. Существующие кости и направляющие сухожилий остаются неконтактными;
одна явно заданная пара эллипсоидов создаёт нормальную податливую реакцию MuJoCo.
Массы и инерции исходных сегментов не изменились. Предел локтя сверху остаётся
`+inf`, команды не обрезаются. Размеры и жёсткость оболочек — инженерные
приближения, пока без зависимости от активации/длины мышц и без подгонки к человеку.

По указанию владельца **контроллер не адаптировался и обучение не выполнялось**.
Все прогоны этого раздела используют прежнюю эвристику либо явно обозначенный
механический стресс-тест. Нейросетевые результаты следующих разделов относятся
к прежней физике без контактных оболочек.
Новый `dynamics_sha256`:
`b461fd6ae194e3c815721d480ac5034235b8d0160bd8582f085d30d044e2daf1`.
Сохранённые веса `d1_actor_calibrated_transitions.zip` не изменены (SHA
`816cad5d63ba518d0f4e4771bc199e13897de2ecc10100739845080c9ef18399`);
их загрузка проверена и отклонена с `Policy dynamics source/model fingerprint
does not match this installation.` Метаданные не переписаны для обхода проверки.

Фактические команды:

```bash
.venv/bin/python3 scripts/prepare_myoarm.py
.venv/bin/python3 -m pytest -q tests/test_myoarm_geometry.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 runs/probe_tissue_contact_geometry.py
.venv/bin/python3 runs/check_contact_mounts.py
MUJOCO_GL=egl .venv/bin/python3 runs/render_contact_mounts.py
git diff --check
```

Assets пересобраны из 39 локальных проверенных файлов без загрузки.
Геометрические регрессии: **9 passed in 0.78 s**; полный набор:
**71 passed, 2 warnings in 14.90 s**. Для существующей UDP-проверки полному
набору разрешён локальный loopback. Дополнительный тест покрывает прежнее
сквозное прохождение, нулевое добавление массы/инерции, свободные позы до 140°,
разделение контакта и joint limit. В существующую проверку путей добавлена
инверсия крепления: локальные длины/плечи силы сохраняются, гравитационный
момент меняет знак. Переключение C проверено без изменения физического состояния.

Геометрический отчёт `runs/tissue_contact_geometry.json`: первый контакт
**144.8021°**. Механический стресс-тест подаёт постоянные +100 N·m от 125°
на 3 s только для проверки коллизии, это не обход мышц в runtime-контроллере.
С контактом максимум **155.879°**, итог **147.236°**; без оболочек тот же
скелет проходит за 180°. Ударный пик проникновения 23.87 mm, нормальной силы
2452 N; установившееся проникновение менее 10 mm. Эти числа характеризуют
выбранную мягкость solver, не измеренную компрессию или пределы тканей человека.

`runs/contact_mount_behavior.json` содержит шесть непрерывных 16 s опытов
с 1 kg и свежей исходной capacity. Для удержаний цель меняется с 2 s:

| Крепление | Цель | Угол в 16 s | Активация трицепса в 16 s | Контакт |
| --- | ---: | ---: | ---: | --- |
| Обычное, 30° | 125° | 124.9971° | практически 0 | Нет |
| Горизонтальное, 90° | 125° | 125.0009° | 8.755% | Нет |
| Перевёрнутое, 210° | 75° | 75.0061° | 14.807% | Нет |

В контактных опытах задавались 75° → 175° с 2 s → 75° с 8 s → trigger=0
с 12 s. Максимальные углы обычного/горизонтального/перевёрнутого вариантов —
145.619°/145.973°/145.510°. При удерживаемой высокой команде в 8 s контакт
даёт около 19.96 N и 0.174 mm проникновения; конечные углы удержания около
144.887°. В 12 s после обратной команды получены 75.506°/74.972°/75.539°
без контакта. После отпускания в 16 s — 17.167°/16.172°/121.378°;
в перевёрнутой постановке тяжесть сгибает руку, поэтому расслабление
не приводит к обычному нижнему покою. Все шесть опытов завершены без
численных/физических сбоев; достижение недоступных 175° не заявляется.

Отдельно выполнены 3 s максимального возбуждения сгибателей `[1,1,1,0,0,0]`
от 125° с обычными моторной задержкой и активацией. При dt=1/0.5 ms и одном
периоде управления 20 ms максимумы угла **149.5951°/149.6721°**, итоговые
**145.825050°/145.825056°**. Пики нормальной силы **800.86/800.92 N**,
проникновения **10.351/10.601 mm**. Joint-limit reaction равна нулю;
контактный момент регистрируется отдельно. Это проверка двух конкретных
шагов/воздействий, не гарантия устойчивости при любом ударе или любой нагрузке.

Исходные прикрепления проверены отдельно: все шесть путей, sites, wraps
и sidesite совпадают с pinned upstream. Исходная 38-DOF цепь при остальных
`q=0` и производная 1-DOF дали расхождения длин не более 2.22e−16 m,
плеч силы 1.11e−16 m; численная производная `−dL/dq` согласуется до
7.41e−11 m. Аудиты: `runs/attachment_audit_angles.json` и
`runs/mount_orientation_audit.json`. Исчезновение рычага трицепса на
155–162° присутствует в самом исходнике вне его диапазона 0–130.004°.
Подробная интерпретация — [calibration.md](calibration.md).

EGL-проверка сохранила и визуально проверила восемь кадров трёх ориентаций
и контакта, с оболочками и без них: `runs/contact_mount_viewer_qa/report.json`.
Камера охватывает руку/груз, оболочки совмещены с сегментами. Для каждого кадра
интеграционное состояние и телеметрия до/после рендера совпали.
После обнаруженного перекрытия подписи грузом контактный HUD сокращён,
кадры повторно отрисованы. Это offscreen-проверка: реальные GLFW-события
и интерактивное окно не проверялись. Кожа, Flesh и деформируемые контактные
оболочки пока не реализованы.

## Снятие верхнего предела и предварительная калибровка — 2026-11-01

Следующий раздел описывает физику до добавления контакта тканей. Все результаты ниже раздела
«Исправление нейросетевого демо» исторические: checkpoints `d1_actor_initial.zip`
и `d1_actor_corrected.zip` с ней несовместимы и отвергаются по fingerprint.
Первый новый checkpoint — `runs/d1_actor_calibrated.zip`; его обучение
завершено, но проверка обнаружила срыв при 155° (подробности ниже).
Итоговый локальный checkpoint — `runs/d1_actor_calibrated_transitions.zip`:
проверены удержания 75°/125° по 300 s, отпускание после них и отдельный проход
к 155° с возвращением. Резкий переход 125° → 155° остаётся неустойчивым.
Ниже сохранены результаты промежуточных этапов и итоговые измерения.

У MyoArm сохранён нижний предел 15°, верхний диапазон MuJoCo теперь действительно
`inf`. Верхняя мягкая пружина, damping и соответствующий защитный guard не
действуют. Команды 175° и 200° не обрезаются; конечная область тренировочных
целей до 158° не является ограничителем физики. Телеметрия сериализует
отсутствующую верхнюю границу как `null`, а разворот мышечных путей отмечает
предупреждением без изменения движения.

```bash
.venv/bin/python3 scripts/prepare_myoarm.py
.venv/bin/python3 -m myo.calibration --fit-source-width \
  --fit-reference configs/adult_male_strength_reference.json \
  --output runs/arm_calibration_fit.json
.venv/bin/python3 -m myo.calibration --config configs/d1_myoarm.json \
  --output runs/arm_calibration.json
.venv/bin/python3 -m myo.fatigue_calibration --output runs/fatigue_calibration.json
.venv/bin/python3 -m myo.evaluate --controller heuristic --suite extension \
  --output runs/calibrated_heuristic_extension.json
.venv/bin/python3 -m myo.evaluate --controller heuristic --suite vertical \
  --output runs/calibrated_heuristic_vertical.json
```

Assets пересобраны из 39 уже проверенных локальных файлов. Статическая настройка
дала ширину force–length **0.7949002963** и масштаб активной силы сгибателей
**1.3692387128**. Отложенные ошибки относительно исходной кривой MyoArm:
0.440/0.903 N·m для сгибания/разгибания. Мужской ориентир 64.3 N·m при 90°
использован только для предварительного масштаба: это средний момент 10 s MVC
из несовпадающего по позе протокола, а не подтверждённая антропометрия.
Масштаб не меняет пассивную упругость и жёсткость сухожилия.

Коэффициенты утомления F=0.00912 s⁻¹, R=0.00094 s⁻¹ и множитель восстановления
в покое 15 перенесены из литературы. Отдельный идеальный тест даёт времена
565.4/115.7/27.77 s для 20/50/80% MVC. На отложенной сетке опубликованной
кривой MAPE=28.69%; ошибки особенно велики около максимальной нагрузки.
Это редуцированный proxy с прежней активацией, не полная модель 3CC-r и
не индивидуальная человеческая валидация. Источники и допущения:
[calibration.md](calibration.md).

Старая сеть при release сохраняла около 8% возбуждения сгибателей в покое.
При этом точные 15° с полным триггером требуют активного момента против
нижней пассивной опоры. Поэтому отпускание и точная команда оцениваются отдельно.
У teacher убрана постоянная коактивация командного режима; торможение у нижней
границы масштабируется по доступному мышечному моменту. Демпфирование tracking
увеличено с 9 до 14, что устранило перелёт при отдельном подъёме от 75° к 155°.
Это не устраняет описанный ниже срыв при смене цели 125° → 155°.
Все команды проходят прежние 40 ms задержки и динамику активации.

Heuristic, 1 kg, начальная capacity=1, непрерывные 30 s:

| Сценарий | Конечный угол | Возбуждение последних 5 s |
| --- | ---: | --- |
| Точная команда 15°, g=1 | 15.001° | Трицепсы 6.21%, сгибатели 0 |
| Отпускание g=0 | 17.167° | Все мышцы 0 |
| Принудительный ноль | 17.167° | Все мышцы 0 |
| Цель 140° | 139.999° | Сгибатели 5.95%, трицепсы 0 |
| Цель 150° | 150.000° | Сгибатели 2.14%, трицепсы 0 |
| Цель 155° | 155.000° | Сгибатели 0, трицепсы 11.62% |
| Цель 175° — экстраполяция | 188.941° | Разворот путей; цель не удерживается |

Гравитационный момент меняет знак при **146.113°**, необходимый активный
момент с учётом пассивных мышц — при **153.490°**. Плечи трицепса меняют
знак при **161.546°**: за этой точкой нельзя интерпретировать движение как
анатомически правильное. При 160° уже не хватает разгибающего момента даже
для статического удержания 1 kg. Это ограничение исходной геометрии, не новый
программный предел. Дополнительный stress-прогон teacher: 155° удерживаются
при 1 kg/capacity=0.5, но при 2 kg происходит перелёт даже со свежими мышцами.
Отпускание при 2 kg/capacity=0.5 задействует нижний численный упор.

```bash
MUJOCO_GL=egl .venv/bin/python3 runs/render_extended_rom_qa.py
```

Проверены семь EGL-кадров в `runs/extended_rom_viewer_qa`: фиксированные
140°/150°/155°/175° и фактические удержания 140°/150°/155°. Пути конечны,
нативные кости и процедурные ткани отображаются; при 175° видны складывание
за область исходной анатомии и предупреждение. При 155° в движении получены
нулевые сгибатели и 11.38% активации трицепса. На больших углах кисть и груз
частично перекрывают левую панель. Кожа и реальное GLFW-окно здесь не проверялись.

```bash
.venv/bin/python3 -m myo.evaluate --controller heuristic --suite endurance \
  --output runs/calibrated_heuristic_endurance.json
.venv/bin/python3 -m pytest -q
```

Оба опыта удержания 1 kg завершили 300 s без срыва, затем продолжили ещё
120 s после отпускания без reset. Heuristic:

| Цель | Угол в 300 s | Capacity сгибателей в 300 s | После 120 s отдыха |
| --- | ---: | ---: | ---: |
| 75° | 74.9958° | 77.39% | 95.79% |
| 125° | 124.9973° | 80.37% | 96.34% |

В конце отдыха оба опыта имеют угол 17.1674° и нулевое возбуждение всех мышц.
Это проверка связанной симуляции и teacher; она не заменяет отдельного опыта
с нейросетью или независимой проверки человеческой выносливости.

Полный pytest после изменений физики и телеметрии: **68 passed, 1 warning
in 28.31 s**. Для UDP-теста был разрешён только необходимый локальный loopback;
предупреждение SB3 о диапазоне действий прежнее. Проверены отсутствие верхнего
упора и обрезания команды, конечный учебный диапазон, JSON `null`, разворот
путей, статический баланс, независимость пассивных тканей от масштаба активной
силы, сохранение задержки перед ускоренным восстановлением. Прямой запуск
загрузчика подтвердил отказ для обоих старых checkpoints. Текущий
`dynamics_sha256`: `23f8a1313177949964d42521e2fa721a0500a5cc733d92a551c77ed4ff143fa8`.

### Первый actor на новой физике: обнаруженный срыв

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 7 --warm-start-steps 60000 \
  --command-imitation --imitation-rounds 3 --log-std-init -4 \
  --output runs/d1_actor_calibrated.zip > runs/d1_actor_calibrated.log
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated.zip \
  --output runs/d1_actor_calibrated_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated.zip \
  --suite holds --output runs/d1_actor_calibrated_holds.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated.zip \
  --suite extension --output runs/d1_actor_calibrated_extension.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated.zip \
  --suite vertical --output runs/d1_actor_calibrated_vertical.json
```

60 тыс. переходов, 85 обучающих и 9 отдельных validation-эпизодов;
6300 validation-переходов, без обновлений PPO. Normalizer заморожен после
первого раунда. RMSE возбуждения по раундам 0.01330 → 0.01190 → 0.01128.
Сбор завершил 7/5/8 тренировочных и 2 validation-эпизода при выходе за область
160°; физической остановки в runtime это не добавляет. Для нулевых teacher-label
использован raw target −0.03: точный ноль получается прежним clipping PPO,
без нового runtime-порога или умножения на триггер.

Отпускание и пассивный покой заканчиваются на 17.16744° с точным нулём
возбуждения. Обычные 30 s удержания заканчиваются на 78.52°/120.51°/125.94°
для целей 75°/120°/125°. Но точные 15° дают 20.08° с лишней активацией
сгибателей, а trigger=0.1 не поднимает руку. При 155° сеть сначала оказывается
на 153–154°, затем раскачивается и проходит через область разворота путей:
максимум около 371°. Это **не успешный нейросетевой проход вертикали**,
несмотря на малую ошибку на validation и успех teacher.

`MUJOCO_GL=egl .venv/bin/python3 runs/render_calibrated_actor.py` воспроизвёл
срыв на 10 s: 208.66°, максимум 370.50°. Кадр и след лежат в
`runs/extended_rom_viewer_qa/actor-155.*`; рендер показывает фактическое состояние
и предупреждение, а не фиксирует позу. Длительная оценка первого кандидата
прервалась с кодом 143 без итогового отчёта и не считается выполненной.

### Второй actor: короткие проверки проходят, длительное удержание — нет

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 17 --warm-start-steps 20000 --command-imitation \
  --imitation-rounds 2 --resume-imitation runs/d1_actor_calibrated.zip \
  --output runs/d1_actor_calibrated_refined.zip
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated_refined.zip \
  --suite endurance --output runs/d1_actor_calibrated_refined_endurance.json
```

Дополнительно выполнены suites `commands`, `holds`, `extension`, `vertical`
и соседние цели 154°/156°. Продолжение обучения проверяет контракт родительского
checkpoint, сохраняет normalizer и записывает SHA родителя; физика не меняется.
20 тыс. новых переходов, 22 обучающих и 13 validation-эпизодов; выбор снимков
actor по отдельным замкнутым сценариям, выбранные эпохи 90/60.
RMSE возбуждения 0.006732/0.005841. Отрицательная raw-метка −0.03 применяется
только к строкам, где teacher расслабляет все мышцы. Runtime остаётся одной сетью
с прежним clipping выходов и обычной задержкой команд.

На 30 s цель 155° достигается: итог 155.456°, максимум 156.744°, RMS ошибки
последних 5 s 0.734°. Среднее возбуждение сгибателей в этом окне около 0.002,
трицепсов 0.146. Цель 156° уже срывается; это ошибка controller до разворота
геометрии при 161.55°, а не свидетельство успешного контроля всего диапазона.
Команда 15° и отпускание заканчиваются в пассивном положении 17.167° с нулевым
возбуждением. При отпускании максимум proxy реакции сустава 2.02 N·m против
41.23 N·m при принудительном нуле, но максимум силы сухожилия выше:
430.6 против 147.2 N. Это сравнение конкретного опыта, не гарантия защиты.

Непрерывная проверка 420 s выявила регрессию, отсутствовавшую в коротких тестах:

| Цель | Угол в 300 s | Capacity сгибателей | Capacity после 120 s release |
| --- | ---: | ---: | ---: |
| 75° | 77.488° | 77.81% | 95.87% |
| 125° | 104.039° | 79.29% | 72.74% |

Второй опыт после release сохраняет около 11% возбуждения сгибателей;
мышцы продолжают утомляться. Этот checkpoint не является исправлением
длительного удержания и расслабления после высокой цели.

Причина подтверждена контрфактическими пробами
`runs/probe_refined_fatigue_shortcut.py`: при одинаковой позе 125°, capacity
сгибателей 0.8, одинаковых силах и нулевой активации трицепсов изменение только
их capacity 0.8 → 1 снижает команду сгибателям 0.09632 → 0.08596, тогда как
teacher сохраняет 0.10263. Ранее все мышцы начинали учебный эпизод с одинаковой
capacity; длительное удержание создаёт не представленный в обучении профиль.
Отдельно, в покое 18.64° с trigger=0 смена сохранённой цели 75° → 125° даёт
команду 0 → 0.08437 при неизменном физическом состоянии; teacher выдаёт ноль.
Нужны примеры как раздельного утомления, так и покоя после высоких целей.

После добавления продолжения imitation: `.venv/bin/python3 -m pytest -q` —
**68 passed, 2 warnings in 22.79 s**; предупреждения SB3 о диапазоне действий.
SHA второго checkpoint:
`7d50bc93a505fadf4a43a47c7fe0a13f2a5961344d6417d8696763d529d5112f`.

### Асимметричное утомление: исправление выборки

```bash
.venv/bin/python3 -m myo.train --steps 0 --seed 27 --threads 1 \
  --warm-start-steps 20000 --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_calibrated_refined.zip \
  --imitation-curriculum endurance --output runs/d1_actor_calibrated_balanced.zip
```

16 систематических семейств включают удержания 75°/120°/125° с capacity
сгибателей 0.75/0.85 при свежих разгибателях, отпускание после 125° и покой
с сохранёнными высокими целями. Профиль задаётся только перед первым шагом:
пересчитываются равновесие мышц и начальная сенсорная история, задержки
сохраняются. При проверке максимальная невязка равновесия 3.64×10⁻⁸ N.
В работающем эпизоде такая инициализация запрещена. Физический fingerprint
не менялся; в runtime нет подмены команды эвристикой.

36 обучающих и 18 отдельных validation-эпизодов, 10 тыс. validation-переходов.
Выбраны эпохи 80/120, RMSE возбуждения 0.003608/0.002836. В отдельных замкнутых
проверках используется промежуточный профиль 0.8/1, которого нет среди начальных
обучающих профилей. Удержание 125° и покой со старой целью исправились,
однако номинальный 30 s опыт с целью 155° вновь срывается: максимум 365.69°
(`runs/d1_actor_calibrated_balanced_nominal155.json`). Этот промежуточный
checkpoint также не подходит для итогового демо.

`.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated_balanced.zip
--suite endurance --output runs/d1_actor_calibrated_balanced_endurance.json`
завершился без физических и численных срывов. В 300 s углы 75.0765°/125.0305°,
capacity сгибателей 77.14%/80.33%. Удержание исправлено, но после 120 s release
осталось возбуждение сгибателей 1.157%/1.032%; capacity восстановилась лишь
до 87.35%/85.54%. Остаток около инженерного порога покоя 1% мешает ускоренному
восстановлению. Это ещё одна причина включать свежий покой после высоких целей.

После добавления инициализации профилей `.venv/bin/python3 -m pytest -q`:
**69 passed, 2 warnings in 23.36 s**. SHA этого checkpoint:
`6150038ddcae86c043d3089fa56d88be69cd6916be7eb9f3fd5808de153fcb1a`.

### Дополнительные состояния возле вертикали

```bash
.venv/bin/python3 -m myo.train --steps 0 --seed 37 --threads 1 \
  --warm-start-steps 30000 --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_calibrated_balanced.zip \
  --imitation-curriculum endurance_vertical \
  --output runs/d1_actor_calibrated_balanced_vertical.zip
```

24 семейства: сохранены предыдущие удержания/отпускания, добавлены состояния
148–157° с целями 150°/154°/155°, вариацией массы/начальной скорости/capacity
и свежий покой после целей 125°/155°. Бюджет 15 тыс. переходов на раунд позволяет
охватить все 24 семейства. Loss весит состояния выше 140° в 4 раза сильнее,
слабый триггер — в 2 раза. Это веса обучения, не изменение физической силы.

64 обучающих и 32 validation-эпизода; 15 тыс. validation-переходов.
Выбраны эпохи 80/80, RMSE возбуждения 0.003828/0.004045. Во втором раунде
проверка 155° с 1.05 kg на 12 s достигает 154.99°, но номинальная проверка
1 kg на 30 s срывается до 235.45°. Остаток возбуждения при release исчезает.
Из-за срыва 155° дальнейшие suites для этого промежуточного checkpoint
не запускались. SHA:
`bc3d8aa3d9e5dd67866f0341203b7895fa9efd4b20457522523e946159937334`.

Подробная проба предыдущего `balanced` на одинаковых физических состояниях
объясняет чувствительность: в 4.5 s при 155.528° и скорости 0.082 rad/s сеть
выдаёт сгибателям 0.0140, трицепсам 0.1036, а teacher — 0 и 0.2333. После этого
ускорение ведёт в область исчезающего плеча трицепса. Небольшая ошибка
возбуждения сильных сгибателей здесь имеет большой механический эффект.
Кроме того, положительно обрезанный шум 0.012 в teacher-rollouts систематически
возбуждает даже неактивные сгибатели; это отдельная проблема выборки возле
верхней вертикальной позы.

```bash
.venv/bin/python3 -m myo.train --steps 0 --seed 47 --threads 1 \
  --warm-start-steps 30000 --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_calibrated_balanced_vertical.zip \
  --imitation-curriculum endurance_vertical --imitation-vertical-noise 0 \
  --imitation-inactive-flexor-margin 0.01 --imitation-weak-weight 6 \
  --output runs/d1_actor_calibrated_control.zip
```

В этом опыте шум teacher при высоком угле отключён. Для неактивных сгибателей
на строках с работающими разгибателями raw target смещается до −0.01,
плавно от нуля при росте команды разгибателей до 0.05. Начало включения
трицепса не получает отрицательной метки; runtime-маски по углу/триггеру нет.
60 обучающих и 31 validation-эпизод, 15 тыс. validation-переходов;
выбраны эпохи 120/40, RMSE 0.004288/0.005870. Номинальный 30 s проход
155° завершается на 154.849°, но полное отпускание после удержания даёт
сильную коактивацию около 0.4. Инициализированный низкий покой при этом
выдаёт ноль: одного такого теста недостаточно. Этот вариант также не принят.
SHA: `b8ae84b339576682c46fa69459f76caa0bdf95f1f79f3ef3b42c2b5eb6744804`.

Независимая проба `runs/probe_teacher_cold_vertical.py` обнаружила ошибку
подготовки высоких начальных поз: `reset(target_angle=q)` задаёт запрошенную
цель, но сглаженная цель остаётся 75°. Все восемь noiseless teacher-опытов
с q=153°/155°/156°/157° и двумя профилями capacity покидают область 160°.
Например, старт 153° сначала опускается до 118.56°, затем разгоняется обратно.
Обычный физический подъём 75° → 155° проходит успешно: 155.00029° через 12 s.
Это проблема учебных начальных условий, а не доказательство невозможности
удержания 155° или недостаточной силы.

После последних параметров обучения `.venv/bin/python3 -m pytest -q`:
**69 passed, 2 warnings in 22.40 s**; `git diff --check` без замечаний.

### Достижимые начальные состояния возле вертикали

В `endurance_reachable` высокие начальные состояния получаются после 8 s
обычного подъёма teacher от 75°. При передаче управления сохраняются поза,
скорость, силы, утомление, очередь задержки и вся история. Это только подготовка
учебных эпизодов; runtime по-прежнему управляется одной сетью. Два номинальных
прохода к 155° продлены до 30 s; добавлены отпускания после 75° со свежими
и отдельно утомлёнными сгибателями. Всего 26 семейств.

Предварительная проверка `runs/probe_teacher_reachable_families.py` завершила
12/12 опытов: шесть подготовленных состояний при 1 и 1.05 kg, по 20 s
непрерывной физики. Максимум 157.8505°, конечная ошибка ≤0.00034°.
Дополнительное удержание 155° на 30 s с исходной capacity трицепсов 0.95
также прошло: максимум 155.00065°, итог 155.00029°. Эти результаты относятся
к teacher, а не к обученной сети.

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 57 --threads 1 --warm-start-steps 60000 \
  --command-imitation --imitation-rounds 3 \
  --resume-imitation runs/d1_actor_calibrated_control.zip \
  --imitation-curriculum endurance_reachable --imitation-vertical-noise 0 \
  --imitation-inactive-flexor-margin 0.01 --imitation-weak-weight 6 \
  --output runs/d1_actor_calibrated_reachable.zip
```

Запуск завершён: 60 тыс. новых переходов, 103 обучающих и 31 отдельный
validation-эпизод, 20 тыс. validation-переходов, без PPO. Выбраны эпохи
106/40/120; RMSE возбуждения 0.001620/0.005315/0.002104. Первый раунд
имел меньшую ошибку действий, но срывался в движении; после двух раундов
исправлений closed-loop score снизился с 18326.12 до 3.47.
Подготовка teacher не сорвалась ни разу; сбор на состояниях сети во втором
и третьем раундах завершил по пять эпизодов при выходе за учебные 160°.
Веса: `d716b86b5c02ca05204885c99f5f9b2fd6d0e7ef71c9738c51f52b72d1f6abd3`.
Суммарно цепочка шести этапов использовала 220 тыс. обучающих переходов;
валидация и физическая подготовка высоких поз в этот бюджет не входят.

Отдельный `--suite vertical` с обычным начальным углом 75° завершён:

| Цель | Угол в 30 s | RMS ошибки последних 5 s |
| --- | ---: | ---: |
| 140° | 139.3149° | 0.6858° |
| 150° | 149.8483° | 0.1482° |
| 155° | 155.5000° | 0.4661° |
| 175° | 230.9664° | 55.8287° |

Для 155° максимальный угол 155.8918°, возбуждение всех сгибателей в последнем
окне точно нулевое, среднее возбуждение трицепсов 15.588%. Для 175° максимум
364.8995°: опыт завершил заданное время без численного сбоя, но **удержание
провалено**, пути меняют роли за областью исходной анатомии. Само
`completed_duration=true` не означает успешного управления.

`--suite extension`: отпускание, принудительный ноль и пассивный отдых
заканчиваются на 17.16744° с нулевым возбуждением. Точная команда 15° с полным
триггером пока даёт 17.6229° и лишние 2.871% возбуждения сгибателей:
это остаточная ошибка actor, её нельзя объяснять только пассивным равновесием.
При отпускании proxy реакции нижнего ограничения 0 против 40.56 N·m
при forced zero, но пик силы сухожилия выше: 560.36 против 150.90 N.
Торможение уменьшает удар в этом опыте, не даёт общего доказательства защиты.

Полный прогон `.venv/bin/python3 -m myo.evaluate --controller
runs/d1_actor_calibrated_reachable.zip --suite endurance --output
runs/d1_actor_calibrated_reachable_endurance.json` завершился с кодом 0:

| Цель | Угол в 300 s | Capacity сгибателей в 300 s | Capacity после 120 s release | Возбуждение в конце отдыха |
| --- | ---: | ---: | ---: | ---: |
| 75° | 74.4835° | 77.30% | 95.78% | 0 |
| 125° | 124.7557° | 80.33% | 94.74% | 1.0004% |

Удержание работает, но при восстановлении до capacity около 0.95 после высокой
цели вновь появляется небольшой остаток возбуждения. Короткие release-проверки
с начальным профилем 0.8/1 этого не обнаружили. Wall time двух опытов
234.66/162.63 s; среднее время физического шага управления 10.19/7.09 ms,
policy 0.69/0.45 ms. Прогоны шли параллельно с другой оценкой, поэтому это
наблюдение текущей нагрузки ноутбука, а не отдельный аппаратный benchmark.

Пробы `runs/probe_rest_excitation_history.json` и `_02.json` не подтвердили,
что постоянная недавняя история возбуждения сама по себе достаточна для этого
остатка: после 8 s физического возбуждения сгибателей 0.01 или 0.02 сеть
сразу выдавала ноль и сохраняла его 12 s, как и teacher из идентичного состояния.
Конечный угол 17.16744°. Точная зависимость остатка от траектории не установлена;
короткий покой не заменяет длительный непрерывный опыт.

`--suite holds` даёт 74.3981°/119.7252°/124.6873° через 30 s; RMS ошибки
последнего окна 0.6042°/0.2828°/0.2966°. Отдельная цель 156° тоже удержана:
итог 156.063°, максимум 157.195°, RMS ошибки 0.543°; это одиночный опыт.
Однако `--suite commands` обнаружил существенную регрессию опускания:
при 75° → 45° рука сначала достигает 45.12°, затем сползает до 18.37°;
при 105° → 45° итог 18.23°. В обучении этот режим был представлен только
с capacity сгибателей 0.85. Поэтому даже этот checkpoint ещё нельзя считать
универсально исправленным демо.

Рендер реального движения `MUJOCO_GL=egl .venv/bin/python3
runs/render_final_actor_qa.py --controller runs/d1_actor_calibrated_reachable.zip
--output runs/final_actor_qa/actor-155.json` сохранил три просмотренных кадра.
На 147.276° активация сгибателей 5.075%, трицепсов практически нулевая;
на 154.205° — 0.097% и 9.216%; в 30 s на 155.50° — практически ноль и 18.516%.
Пути конечны, разворота их направления нет. Это фактические состояния сети,
не постановочные позы; GLFW-взаимодействие и кожа здесь не проверялись.

Дополнительная последовательность 75° → 120° → 60° → 125° → 155° обнаружила
границу, которой не видно в отдельном старте 75° → 155°: после команды
125° → 155° в 23 s получено 160.88° и 0.730 rad/s, затем выход в область
разворота путей. Последующие команды уже не дают проверки обычного движения;
отпускание выше 130° в этом диагностическом сценарии не выполнялось.
Отчёт — `runs/final_actor_qa/command-sequence.json`.

`runs/probe_teacher_125_to_155.json` воспроизводит ту же проблему у teacher:
после 8 s физического достижения 125° новая цель 155° за секунду приводит
к 160.616° и 0.630 rad/s. Такие демонстрации не используются как образец
успешного движения. Это известное ограничение резкой смены высокой цели
у существующего command/teacher, а не устраняемый увеличением imitation-budget
недостаток сети. Физический ограничитель для скрытия срыва не добавлялся.
Обратные teacher-переходы с сохранением истории проходят:
155° → 145° даёт 144.99947°, 145° → 60° — 59.99583° после 12 s;
максимумы 155.00064°/144.99947°. Результат —
`runs/probe_teacher_reverse_vertical.json`.

После добавления этой подготовки `.venv/bin/python3 -m pytest -q`:
**69 passed, 2 warnings in 35.90 s**. Физический fingerprint не изменился.
В логе текущего опыта поле `warmup_physical_steps` содержит число шагов
управления по 0.02 s, а не физических подшагов. В коде следующих запусков
оно переименовано в `warmup_control_steps` с явным `warmup_control_dt_s`.

### Сохранение освоенного поведения и переходы между целями

Выбор весов исправлен после подтверждённой регрессии: в `balanced` первый
раунд имел closed-loop score 27.66, второй — 2079.28, однако раньше сохранялся
второй. Теперь исходный checkpoint и лучшие кандидаты всех раундов сравниваются
на одном наборе сценариев. Метаданные сохраняют выбранный раунд, эпоху и score;
неудачный следующий fit не перезаписывает победителя.

`endurance_transitions` сохраняет предыдущие 26 семейств и добавляет шесть:
свежее опускание 75° → 45°, физически подготовленное 105° → 45°,
155° → 145°, 145° → 60° и покой с сохранёнными целями 125°/155° при capacity
сгибателей 0.90–0.98 и свежих разгибателях. Начальные высокие позы достигаются
обычным 8 s движением teacher. Полный цикл содержит 21 тыс. меток;
бюджет 22 тыс. на раунд и validation покрывает все 32 семейства.
Девять подготовительных проходов добавляют 3600 шагов управления вне бюджета
меток. Физика и преобразование входа сети не изменились.

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 67 --threads 1 --warm-start-steps 44000 \
  --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_calibrated_reachable.zip \
  --imitation-curriculum endurance_transitions --imitation-vertical-noise 0 \
  --imitation-inactive-flexor-margin 0.01 --imitation-weak-weight 6 \
  --output runs/d1_actor_calibrated_transitions.zip
```

Этап завершён: 44 тыс. новых переходов, 70 обучающих и 34 отдельных
validation-эпизода, 22 тыс. validation-переходов. Выбраны эпохи 80/80;
RMSE возбуждения 0.001974/0.002245. Score исходного checkpoint 10060.36,
после раундов 5097.76/3.00616. В первом раунде свежие опускания уже исправились,
но высокая цель колебалась; второй раунд исправлений на состояниях сети
восстановил её удержание. Все 32 семейства представлены в каждом раунде.
Сбор на actor завершил два эпизода при выходе за учебные 160°;
физических срывов и неудачных подготовительных проходов не было.
Финальный SHA:
`816cad5d63ba518d0f4e4771bc199e13897de2ecc10100739845080c9ef18399`.
Суммарно семь этапов использовали 264 тыс. обучающих переходов. Это imitation
с исправлениями на собственных состояниях, без последующих обновлений PPO.

После исправления отбора `.venv/bin/python3 -m pytest -q`:
**70 passed, 2 warnings in 26.37 s**. Первый запуск в ограниченном sandbox
завершился как 69 passed/1 failed из-за запрета локального UDP-сокета;
повтор с разрешённым loopback прошёл без изменения теста.
После добавления уже согласованного обратного маршрута в официальный
`--suite vertical`: `.venv/bin/python3 -m pytest -q tests/test_evaluate.py` —
**2 passed in 0.69 s**. Это сценарий, также используемый для выбора весов,
а не независимый holdout.

### Итоговые проверки сохранённого actor

Проверялся `runs/d1_actor_calibrated_transitions.zip` с указанным выше SHA,
без дообучения между сценариями. Физический fingerprint всех прогонов:
`23f8a1313177949964d42521e2fa721a0500a5cc733d92a551c77ed4ff143fa8`.
Фактические команды:

```bash
.venv/bin/python3 runs/evaluate_transitions_suites.py
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated_transitions.zip \
  --suite endurance --output runs/d1_actor_calibrated_transitions_endurance.json
.venv/bin/python3 runs/evaluate_transitions_jump.py
MUJOCO_GL=egl .venv/bin/python3 runs/render_final_actor_qa.py \
  --controller runs/d1_actor_calibrated_transitions.zip \
  --output runs/transitions_actor_qa/actor-155.json
```

Первый локальный helper последовательно вызывает официальный `myo.evaluate`
с `--suite vertical`, `extension`, `holds`, `commands`, затем дополнительный
30 s опыт с целью 156°. Отчёты:
`runs/d1_actor_calibrated_transitions_{vertical,extension,holds,commands,156}.json`.
Все процессы завершились с кодом 0; это само по себе не критерий успеха движения.

При массе 1 kg, свежих мышцах, старте с 75° и новой цели с 2 s:

| Цель | Угол в 30 s | RMS ошибки последних 5 s |
| --- | ---: | ---: |
| 75° | 74.5251° | 0.4801° |
| 120° | 119.8423° | 0.1439° |
| 125° | 125.4142° | 0.4127° |
| 140° | 139.7798° | 0.2381° |
| 150° | 149.9282° | 0.0701° |
| 155° | 155.2041° | 0.1363° |
| 156° | 155.175° | 0.6473° |

При цели 155° максимум 155.4630°, стандартное отклонение угла последних
5 s — 0.0611°. Возбуждения всех сгибателей в этом окне равны нулю,
среднее возбуждение трицепсов 12.66%, средняя активация 12.79%.
Обратный маршрут 75° → 155° → 145° → 60° завершился на 60.1028°,
RMS последнего удержания 0.1008°. Этот маршрут участвовал в выборе весов;
его успешное повторение не является независимой оценкой обобщения.

Команда удерживать 15° с полным триггером даёт 14.999934°: сгибатели выключены,
возбуждение трицепсов 6.2314%. Оно нужно против пассивного сопротивления модели.
Отпускание, принудительное обнуление и пассивный покой дают одинаковые 17.16744°
с нулевыми возбуждениями всех шести мышц в последнем окне. Runtime не маскирует
выход actor при trigger=0; транспортная задержка и активация сохранены.

В `commands` свежее опускание к 45° завершается на 44.6599°, сценарий
подъём–удержание–опускание — на 44.6006°. При trigger=0.1 цель 105° даёт
103.7504° за 6 s. Обычное отпускание и отпускание с исходной capacity 0.7
заканчиваются в пассивном покое с нулевыми возбуждениями. Однако до отпускания
в последнем сценарии RMS tracking составляет 20.3189°: уверенное управление
при одновременном сильном снижении capacity всех мышц не подтверждено.

Два непрерывных опыта `endurance` длятся по 420 s: команда удержания до 300 s,
затем 120 s trigger=0. Масса остаётся 1 kg, сбросов состояния и восстановления
в обход закона утомления нет.

| Цель | Угол перед отпусканием, 300 s | Capacity сгибателей, 300 s | Capacity сгибателей, 420 s |
| --- | ---: | ---: | ---: |
| 75° | 74.6471° | 77.2980% | 95.7727% |
| 125° | 125.9469° | 80.4010% | 96.3499% |

Оба опыта завершили всю длительность без физических/численных сбоев.
В 420 s угол 17.16744°, все возбуждения последнего окна равны нулю.
Восстановление — результат текущего capacity proxy; эти числа не устанавливают
время восстановления человека. Wall time 158.13/134.63 s, среднее время
шага управления физикой 6.918/5.884 ms, сети 0.413/0.358 ms; одновременно
выполнялись другие локальные проверки, поэтому это не изолированный benchmark.

EGL сохранил три реально просмотренных кадра финальных весов:
при 147.55° активация сгибателей 4.56%, трицепсов практически нулевая;
при 154.07° — 0.053%/0.657%; в 30 s при 155.20° — практически ноль/14.26%.
Все пути конечны, разворота плеч в этих кадрах нет. Это исходные кости и
процедурные ткани; проверка не включает кожу, UE или ввод в настоящем GLFW-окне.
Небольшое перекрытие подписи груза/кисти на высоких углах сохраняется.

Оставшиеся неудачные опыты записаны явно:

- При цели 175° максимум 365.26°, итог 233.47°. Отсутствие numerical failure
  не означает успешное управление: модель попадает за область исходных путей.
- Прямой переход 125° → 155° после 8 s удержания повторно проверен на итоговых
  весах (`runs/transitions_125_to155.json`): в 9 s угол 176.75°, скорость
  3.761 rad/s; максимум 365.37°, итог 237.07°, RMS последнего окна 81.99°.
  Аналогичный срыв teacher описан выше. Для таких переходов текущий контроллер
  не готов; скрытого верхнего ограничителя или спасательного сброса не добавлено.

## Исправление нейросетевого демо — 2026-11-01

Найдена ошибка начальных условий: `demo --controller runs/d1_actor_initial.zip`
с seed 0 использовало учебную рандомизацию checkpoint (`task_mode=curriculum`).
Получались **1.4554 kg и capacity=0.78094**, хотя обычное interactive-демо
начиналось с 1 kg и capacity=1. Теперь только `demo` при старте и явном **R**
передаёт номинальную массу конфигурации и capacity=1; обучение и headless-rollout
сохраняют рандомизацию. Во время движения состояние не сбрасывается.

Отдельно воспроизведена ошибка самого старого actor на равных условиях:
1 kg, capacity=1, начальный угол 75°, полный триггер, новая цель с 2 s,
непрерывный прогон 30 s. Физика, утомление, задержка и мягкий ограничитель
совпадают с checkpoint; `dynamics_sha256` не менялся.

```bash
.venv/bin/python3 runs/policy_repair_metrics.py --controller runs/d1_actor_initial.zip --output runs/policy_old_metrics.json
.venv/bin/python3 runs/policy_repair_metrics.py --controller heuristic --output runs/policy_teacher_metrics.json
.venv/bin/python3 runs/policy_repair_sequence.py --controller runs/d1_actor_initial.zip --output runs/policy_old_sequence.json
.venv/bin/python3 runs/policy_repair_sequence.py --controller heuristic --output runs/policy_teacher_sequence.json
```

| Цель | Старый actor: угол в 30 s | Heuristic: угол в 30 s |
| --- | ---: | ---: |
| 75° | 57.90° | 74.95° |
| 120° | 102.52° | 119.94° |
| 125° | 105.28° | 124.87° |

У старого actor при удержании 75° к концу осталось 70.19% capacity сгибателей,
у heuristic — 73.62%. При цели 125° сеть достигла максимум 117.73° и затем
сползала при недостаточном возбуждении. В старых условиях окна (1.4554 kg,
capacity=0.78094) максимумы для целей 120°/125° — только 102.56°/105.24°.
Это не подтверждает гипотезу, что вся ошибка объясняется утомлением.

В отдельной последовательности 75° → 120° → 60° → 125° (34 s) средние углы
старого actor в последних 3 s каждой команды — 64.08°/110.26°/50.28°/104.18°.
После удаления линейного дрейфа стандартное отклонение угла 0.001–0.005°;
смен знака скорости нет. **Устойчивое угловое дрожание этим опытом не
воспроизведено**; проверка настоящего GLFW-окна по-прежнему не выполнена.

`.venv/bin/python3 -m pytest -q`: **62 passed, 1 warning in 22.78 s**.
Запуск разрешал локальный loopback для UDP-теста. Добавлены проверки номинальных
условий при старте/reset демо и переноса нормализации вместе с PPO ZIP; изменение
кода преобразования признаков отвергается по fingerprint. Прежние checkpoints
без преобразования признаков сохраняют совместимость.

### Исправленный imitation actor

Фактически выполнено локально на CPU:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 7 --warm-start-steps 45000 \
  --command-imitation --imitation-rounds 3 --log-std-init -4 \
  --output runs/d1_actor_corrected.zip > runs/d1_actor_corrected.log
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_corrected.zip \
  --output runs/d1_actor_corrected_evaluation.json
.venv/bin/python3 -m myo.evaluate --suite holds --controller runs/d1_actor_initial.zip \
  --output runs/d1_actor_initial_holds.json
.venv/bin/python3 -m myo.evaluate --suite holds --controller runs/d1_actor_corrected.zip \
  --output runs/d1_actor_corrected_holds.json
.venv/bin/python3 runs/policy_repair_metrics.py --controller runs/d1_actor_corrected.zip \
  --output runs/policy_corrected_metrics.json
.venv/bin/python3 runs/policy_repair_sequence.py --controller runs/d1_actor_corrected.zip \
  --output runs/policy_corrected_sequence.json
.venv/bin/python3 runs/policy_repair_metrics.py --controller runs/d1_actor_corrected.zip \
  --targets 45 90 110 130 --output runs/policy_corrected_extra_metrics.json
```

MLP 128×128 получает все прежние причинные наблюдения с историей. Нормализация
вычислена только по первому тренировочному набору и затем заморожена; buffers
переезжают вместе с ZIP. Три раунда по 15 тыс. переходов, всего 60 эпизодов;
вероятность выполнения teacher-action 1.0 → 0.3 → 0.0. Во всех раундах label —
heuristic на **текущем** состоянии; небольшие возмущения teacher-action при
сборе данных не попадают в label. Оптимизация — 180 эпох на раунд с выбором
по отдельным validation-эпизодам. В runtime остаётся только один actor без
подмешивания heuristic, прямого момента или изменения мышечной механики.

Validation: 4000 переходов, 5 отдельных эпизодов, seed 110007; RMSE возбуждений
по раундам 0.2163 → 0.1965 → 0.1705. Это небольшой и неравномерный набор:
55% переходов относятся к удержаниям 128–130°. Поэтому само уменьшение этой
ошибки не считается доказательством управления; ниже отдельные замкнутые опыты.

| Цель, непрерывно 30 s | Старый actor: конечный угол | Новый actor: конечный угол | Новый: RMSE последних 5 s |
| --- | ---: | ---: | ---: |
| 75° | 57.90° | 74.18° | 0.99° |
| 120° | 102.52° | 115.41° | 4.62° |
| 125° | 105.28° | 123.75° | 1.02° |

При цели 125° максимум нового actor **125.54°**. При удержании 75° конечная
capacity сгибателей **73.38%**, близко к heuristic **73.62%**. Модель утомления
не ослаблялась; это инженерный proxy, а не физиологически откалиброванный темп.
Для дополнительных целей 45°/90°/110° конечные углы 43.25°/86.13°/105.12°:
остаточная ошибка обратной связи заметна и в середине диапазона.
При цели 130° достигнут максимум 129.57°, затем угол снижается до 124.81°
при полном возбуждении сгибателей и capacity 0.280. Здесь сохраняется
физическое ограничение утомлённой модели, описанное ниже для heuristic.

Три основных удержания дополнительно воспроизведены через сохранённый в коде
`myo.evaluate --suite holds`: все шесть сравнительных прогонов старого и нового
actor завершили 30 s без срыва и подтвердили конечные углы таблицы. Режим
продолжает учебный time limit без сброса физического состояния, как `demo`;
обычные шесть сценариев оценки сохраняют прежнее ограничение эпизода.
Итоговый `.venv/bin/python3 -m pytest -q`: **63 passed, 1 warning in 14.12 s**;
предупреждение SB3 о диапазоне действий прежнее. `git diff --check` — без ошибок.

При смене 75° → 120° → 60° → 125° новый actor имеет средние углы в последних
3 s удержания 73.08°/118.68°/56.45°/124.24°. Остаточные изменения — преимущественно
медленный дрейф; после его удаления STD угла не превышает 0.012°.
В дополнительных тяжёлых условиях (1.455 kg, начальная capacity 0.781, 20 s)
цели 110°/125° заканчиваются на 108.63°/122.45°, RMSE последних 5 s 0.69°/1.99°.
Отчёты: `runs/review_corrected_heavyweak.json`, `runs/review_teacher_heavyweak.json`.
Все перечисленные прогоны завершились без численного/физического срыва.

Стандартный подъём–удержание–опускание: RMSE **5.35°** вместо прежних **9.73°**;
управляемое опускание — **4.79°**. Все шесть сценариев завершены; состояния
перед ветвлением controlled lower/release/forced zero совпадают.
После release скорость движения к пределу **1.48 rad/s** против **4.30 rad/s**
при forced zero; реакция жёсткого ограничителя **0 против 40.29 Nm**.
При этом пик силы сухожилия **823 N против 166 N**: снижение скорости удара
не означает улучшения всех нагрузочных метрик. После release tracking-ошибка
не учитывается, потому что нулевой триггер снимает задачу удержания угла.

Это улучшенная imitation-policy, **не успешная PPO-policy и не гарантия защиты**.
Компенсация утомления остаётся неточной, особенно при малой capacity и высоких
углах. Новые веса сохранены отдельно; прежние не перезаписывались. Настоящее
GLFW-окно, субъективная плавность и произвольные команды пользователя здесь
не проверены. `runs/` содержит локальные артефакты и не включается в репозиторий.

## Диагностика сгибания около 125° — 2026-11-01

По наблюдению пользователя выполнены headless-сравнения при цели 130°, старте
75°, грузе 1 kg и исходной capacity=1. Производственные настройки и веса не
менялись; варианты без утомления/пассивного ограничителя созданы только для
сравнения в памяти. Лимит эпизода продолжен так же, как в интерактивном окне.

```bash
.venv/bin/python3 runs/upper_angle_qa/heuristic.py > runs/upper_angle_qa/heuristic.log
```

| Heuristic, длительность 30 s | Максимальный угол | Угол в 30 s | Capacity сгибателей в 30 s |
| --- | ---: | ---: | ---: |
| Обычные настройки, trigger=1 | 129.47° | 124.45° | 0.267 |
| Без утомления, trigger=1 | 130.00° | 130.00° | 1.000 |
| Без мягкого ограничителя, trigger=1 | 129.93° | 129.93° | 0.562 |
| Обычные настройки, trigger=0.5 | 128.01° | 122.94° | 0.457 |

В обычном варианте на 25 s угол **125.62°**, возбуждение сгибателей **1.0**,
capacity **0.311**. Четыре прогона завершились без физического termination.
Подробности сил/моментов/длин каждые 5 s: `runs/upper_angle_qa/heuristic.json`.

Мягкая пружина ограничителя начинается при 120°; её сопротивление при нулевой
скорости равно **1.52 Nm** на 125° и **6.09 Nm** на 130°. Это выбранный
инженерный параметр, не откалиброванное сопротивление локтя человека.
Гравитационный момент на этих углах уменьшается: **2.17 → 1.67 Nm**.
Сгибатели при этом укорачиваются и теряют силовую эффективность; растянутые
разгибатели создают пассивный разгибающий момент.

Отдельно решено статическое мышечно-сухожильное равновесие в фиксированных позах
с активацией сгибателей 1 и разгибателей 0. Ни фиксация позы, ни мгновенная
активация из этого диагностического расчёта не перенесены в runtime:

| Угол | Требуемый мышечный момент, Nm | Доступный при capacity=1 | При capacity=0.3 |
| --- | ---: | ---: | ---: |
| 120° | 2.655 | 21.977 | 5.657 |
| 125° | 3.693 | 17.318 | 4.169 |
| 130° | 7.761 | 12.656 | 2.718 |

Доступный момент учитывает пассивное противодействие разгибателей.
Это статические значения данного приближения, не обещание достижимости позы
при задержках, движении и накоплении утомления. Файл: `runs/upper_angle_static.json`.

`d1_actor_initial.zip` в отдельном 20 s опыте с той же командой достигает
**120.61° на 2 s**, при capacity **0.970** и возбуждении сгибателей около
**0.206**; к 20 s угол **112.83°**, capacity **0.755**. Здесь недостаточная
команда actor видна до значимого утомления. Файл: `runs/upper_angle_actor.json`.
Предел 125° не зашит в код: верхняя граница диапазона 130°, а конкретная
недостижимая поза зависит от настроек сопротивления, состояния и контроллера.

## Непрерывное демо и раздельные ткани — 2026-11-01

Исправлен автоматический reset окна по лимиту обучающего эпизода: раньше он
происходил каждые 20 s для interactive-конфига или 10 s для текущих весов.
`demo` и `rollout --viewer` продолжают отсчёт времени, мышечное состояние,
утомление, задержанные команды и историю. Конфигурация checkpoint не меняется.
Физический guard останавливает окно до **R**, **Space** его не обходит.
Headless-rollout, обучение и оценка сохраняют прежние границы эпизодов.

В режиме **1 / tissues** одновременно показаны активация брюшка и натяжение
сухожилия. Раздельные длины волокна и сухожилия определяют границы тканей;
сокращение утолщает брюшко, растяжение утончает. Для сухожилия утончение действует
сверх slack length; нулевая длина не создаёт бесконечного радиуса. Геометрия
сохраняет нативные огибания MuJoCo. Это процедурная диагностическая форма,
не BodyParts3D-поверхности, Flesh или кожа. Суммарное сухожилие поделено между
концами поровну — явное визуальное допущение.

Фактически выполнено:

```bash
.venv/bin/python3 -m pytest -q tests/test_demo.py -k 'cli or horizon or physical_failure'
.venv/bin/python3 -m pytest -q tests/test_demo.py
.venv/bin/python3 -m pytest -q
MUJOCO_GL=egl .venv/bin/python3 runs/render_tissue_qa.py
git diff --check
```

Проверка цикла: **6 passed**; целевая проверка окна/геометрии: **14 passed**;
итоговый полный набор после исправления нулевой длины: **60 passed, 1 warning
in 13.58 s**. Прежнее предупреждение SB3 о диапазоне действий `[0,1]`.
Для полного набора разрешены локальные UDP-сокеты. `git diff --check` чист.

Дополнительно через настоящий CLI/физику MyoArm, с подменённым окном и без
ожидания wall clock, выполнены **42 s heuristic** и **22 s imitation actor**.
В обоих случаях один эпизод, ноль физических срывов, монотонное время пакетов;
пройдены по два прежних лимита без reset. Артефакты:
`runs/continuous_demo_qa/`. Это проверка цикла и загрузки прежних весов,
не проверка настоящих событий GLFW или качества длительного управления.

Через EGL отрисованы девять кадров: 15°, 45°, 75°, 105°, 129°, сокращение
при фиксированных 75° и три дополнительных цветовых режима. Проверены крайние
позы и различие расслабленной/напряжённой ткани, читаемость двух легенд;
камера сдвинута, чтобы уменьшить перекрытие кисти подсказками. Кадры и измерения:
`runs/tissue_viewer_qa/`. При фиксированных костях и возбуждении 0.8 на 300
мышечных подшагах у BIClong длина волокна изменилась **128.01 → 119.73 mm**,
сухожилия **277.04 → 285.31 mm**, радиус брюшка **10.07 → 10.41 mm**.
Это изометрический проверочный стенд мышцы; прикладывать скрытый момент
фиксации в интерактивную физику он не добавляет. Рендер не меняет физическое
состояние, что проверяется снимками до/после.

Настоящее GLFW-окно в текущем окружении без дисплея не запускалось. Физический
fingerprint не менялся; ранее сохранённый imitation actor совместим.
Две постоянные цветовые полосы кешируются, чтобы не вычислять их каждый кадр.

## Linux-этап D1 — 2026-11-01

Реализованы и проверены MyoArm с одним подвижным локтем, шесть внешних
мышечно-сухожильных приводов, команды угла/триггера, 200 ms истории,
сценарная оценка, MuJoCo-изображение и Python-канал локальных команд.
UE, Flesh, BodyParts3D-поверхности мышц, подкожный объём и кожа не создавались.
Кожа остаётся обязательным критерием полного D1.

Окружение: Linux, Python **3.12.16**, MuJoCo **3.17.0**, Gymnasium **1.4.0**,
NumPy **2.5.4**, PyTorch **2.15.0+cpu**, Stable-Baselines3 **2.9.2**,
pytest **9.2.0**. Полный проверенный список — `requirements-verified.txt`.
Шаг физики 1 ms, управление 20 ms, моторная задержка 40 ms.
Измерения относятся к текущему Linux-окружению; это не результат Windows/UE.

### Установка и импорт

Фактически выполнено:

```bash
UV_CACHE_DIR=/tmp/myo-uv-cache PATH="$HOME/.local/bin:$PATH" bash scripts/setup.sh
UV_CACHE_DIR=/tmp/myo-uv-cache "$HOME/.local/bin/uv" pip install \
  --python .venv/bin/python3 torch --index-url https://download.pytorch.org/whl/cpu
UV_CACHE_DIR=/tmp/myo-uv-cache "$HOME/.local/bin/uv" pip install \
  --python .venv/bin/python3 --editable '.[train]'
.venv/bin/python3 scripts/prepare_myoarm.py
```

`setup.sh` завершился успешно, `pip check` не нашёл несовместимостей.
Для установки потребовалось разрешение sandbox на сеть; для cache использован
записываемый `/tmp`. Облачные сервисы обучения не подключались.
MyoArm закреплена на `93b0ca8f4ec90c9899ee7f05fee561e9911da91b`: 39 проверенных
исходных файлов, 33 mesh assets, 1 DOF, 0 встроенных actuators, 6 пространственных
путей. Исходные и производные файлы находятся в игнорируемом `data/myoarm`.
Происхождение и ограничения — [myoarm.md](myoarm.md).

### Автоматические проверки

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_demo.py tests/test_commands.py
git diff --check
```

Итоговый полный набор после добавления imitation initialization и CLI:
**55 passed, 1 warning in 21.72 s**. Предупреждение SB3 рекомендует
симметричный action space; наш `[0,1]` сохраняет явную семантику возбуждения.
После исправления учёта текущего trigger в CLI и выбора ручного режима для
внешнего ввода целевая повторная проверка: **13 passed in 1.50 s**.
`git diff --check` — без замечаний. Полный набор запускался с разрешением
локальных сокетов: без него UDP-тест блокируется sandbox до отправки пакета.

### Механика и изображение

Проверены равенство `r=-dL/dq`, совпадение концов отображаемых путей с физическими
sites, отсутствие нативной мышечной/сухожильной силы, крепление груза к кисти,
независимость отрисовки от состояния физики. На дополнительной сетке из 101 позы
максимальное расхождение плеча и конечной разности — **1.22e-10 m**.

Два 10 s опыта toy-геометрии при шагах 1/0.5/0.25 ms показывают сходимость первого
порядка. Максимальное расхождение приложенной силы на паре 1/0.5 ms — **0.141 N**;
силы снимка конечной позы — **1.430 N**, при следующем делении шага — **0.719 N**.
Снимок и приложенная сила намеренно различаются: повторного шага ткани нет.
При прогоне всех шести мышц по реальным путям MyoArm, 4 s, 15–130°, 0.5 Hz,
с возбуждением 0 и 1 максимальная невязка решения **1.17e-7 N**, не более
6 итераций решателя. Это ограниченные численные проверки, не анатомическая
валидация или доказательство устойчивости для любых параметров.

Через `MUJOCO_GL=egl` и `myo.demo.render_frame()` отрисованы и просмотрены
45°, 75°, 105°, 129° при 960×720, режимы активации, силы и strain. Кадры:
`runs/viewer_qa/`. Камера исправлена против перекрытия кисти числовой панелью.
На изображении кости и пути мышц; объёмные мышечные брюшки и кожа отсутствуют.
События клавиатурной очереди проверены тестом; настоящее GLFW-окно с мышью
в этом окружении не проверялось.

Для самой MyoArm дополнительно выполнен `python3 runs/qa_timestep.py`:
6 s удержания/отпускания heuristic при шагах 1 и 0.5 ms с неизменными периодом
управления 20 ms и задержкой 40 ms. Максимальные расхождения: угол **0.00799 rad**,
скорость **0.0793 rad/s**, активация **0.0200**, приложенная сила **16.95 N**.
Контроллер с пороговым торможением выбирает разные команды на немного различных
траекториях; это измерение чувствительности замкнутого контура, не утверждение
об эквивалентности бэкендов. Результат: `runs/timestep_qa.json`.

### Сценарии и обмен

```bash
.venv/bin/python3 -m myo.evaluate --controller heuristic --seed 101 \
  --output runs/d1_heuristic_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller zero --seed 101 \
  --output runs/d1_zero_evaluation.json
.venv/bin/python3 runs/qa_loopback.py
```

Оба набора из шести сценариев завершены без численного сбоя или выхода за
аварийные границы. Ветви controlled_lower/release/forced_zero имеют одинаковый
hash состояния перед разделением **внутри каждого контроллера**.
Heuristic в подъёме–удержании–опускании: **RMSE 5.58°**, конечный угол **44.93°**.
Слабый триггер 0.1 не поднимает груз 1 kg к 105°: конечный угол **17.79°**.

Сравнение после 2 s одинакового удержания heuristic:

| Метрика после отпускания | Heuristic с торможением | Принудительное нулевое возбуждение |
| --- | ---: | ---: |
| Пик скорости к нижнему пределу | 1.90 rad/s | 4.34 rad/s |
| Пик реакции численного joint limit | 0 Nm | 40.85 Nm |
| Пик отдельной сухожильной силы | 857.49 N | 164.75 N |

Торможение уменьшает удар, но увеличивает натяжение. Это результат эвристики,
не доказательство обученной защиты; нагрузки названы инженерными прокси.
У `zero` подъём–удержание–опускание даёт RMSE **63.78°**.

`runs/qa_loopback.py` — локальный проверочный сценарий CLI: получен 51 пакет
V2 за 1 s симуляции, команда trigger=0.7 принята, устаревший sequence отвергнут,
после timeout trigger стал 0; масса сохранилась, физического срыва не было.
Результат — `runs/loopback_qa.json`. Сокеты использовали только `127.0.0.1`;
для проверки понадобилось разрешение sandbox на локальные сокеты.

### Обучение: проверка поведения, включая неудачные опыты

Фактически выполнены следующие локальные CPU-опыты без predictor:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 100000 --seed 0 --output runs/d1_ppo.zip
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 10000 --seed 1 --warm-start-steps 10000 --log-std-init -2 \
  --output runs/d1_ppo_warm.zip
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 1 --warm-start-steps 10000 --log-std-init -2 \
  --output runs/d1_actor_initial.zip
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 5000 --seed 1 --warm-start-steps 10000 --log-std-init -4 \
  --learning-rate 0.0001 --target-kl 0.01 --output runs/d1_ppo_low_noise.zip
.venv/bin/python3 -m myo.evaluate --controller runs/d1_ppo.zip \
  --seed 101 --output runs/d1_ppo_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_ppo_warm.zip \
  --seed 101 --output runs/d1_ppo_warm_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_initial.zip \
  --seed 101 --output runs/d1_actor_initial_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_ppo_low_noise.zip \
  --seed 101 --output runs/d1_ppo_low_noise_evaluation.json
```

| Контроллер | Демонстрации / PPO transitions | RMSE подъём–удержание–опускание | Итог |
| --- | ---: | ---: | --- |
| Heuristic | — | 5.58° | Диагностический ориентир |
| PPO с нуля | 0 / 100096 | 63.75° | Почти нулевые возбуждения, груз внизу |
| Imitation → PPO | 10000 / 10112 | 63.12° | Дообучение разрушило полезную инициализацию |
| Только imitation | 10000 / 0 | 9.73° | Полезное, но неточное выполнение команд |
| Imitation → PPO, меньшие шум и learning rate | 10000 / 5120 | 46.37° | Избыточное сгибание, команда release не выполняется |

Обучение с нуля завершилось примерно за 629 s, но **не дало рабочей policy**.
Низкие нагрузки после release у провалившихся PPO не доказывают торможения:
они не удержали исходный угол ещё до отпускания.
Последний короткий опыт с `std≈0.0183`, ограничением KL и меньшим learning rate
тоже ухудшил actor: после release рука осталась на **123.39°**. Он не выбран для
демо. Изменение этих параметров само по себе не исправило обучение; необходима
дальнейшая работа над PPO и reward, а не увеличение бюджета вслепую.

Imitation обучает тот же MLP actor `[64,64]` на причинных демонстрациях
диагностического heuristic. Seed демонстраций 10001; 18 эпизодов для обучения,
2 целиком отделённых эпизода для выбора весов; 100 epochs. RMSE возбуждения
на этих validation-эпизодах **0.01465**. Это другая метрика, не ошибка движения.
В runtime действует только actor; нет переключения на teacher, отдельной
защитной сети или недоступных будущих команд. Результат получен имитацией
инженерной эвристики, а не самостоятельным открытием защитного поведения PPO.

Для imitation-only все шесть стандартных сценариев завершились без численного
сбоя или аварийного выхода; состояния перед разделением ветвей идентичны.
После подъёма и опускания итоговый угол **36.59°** при цели 45° — заметная
неточность остаётся. Слабый триггер 0.1 не поднял груз, итог **17.95°**.
Сравнение release после одинаковых 2 s удержания actor:

| Метрика после отпускания | Actor | Принудительный ноль после того же actor |
| --- | ---: | ---: |
| Пик скорости к нижнему пределу | 1.23 rad/s | 4.10 rad/s |
| Пик реакции численного joint limit | 0 Nm | 37.53 Nm |
| Пик отдельной сухожильной силы | 675.14 N | 180.22 N |
| Среднее превышение trigger по мышцам и времени | 0.0281 | 0 |

Торможение здесь уменьшило скорость/удар, но увеличило натяжение; нулевая реакция
численного ограничителя не означает отсутствия пассивного сопротивления.
Этого опыта недостаточно для общей гарантии защиты или принятия полного D1.

Дополнительно выполнен 10 s rollout сохранённого actor в его curriculum:

```bash
.venv/bin/python3 -m myo rollout --controller runs/d1_actor_initial.zip \
  --seconds 10 --output runs/d1_actor_rollout.jsonl
```

RMSE **10.51°** на 405 кадрах с trigger > 0, физических срывов 0.
500 control steps: среднее `env.step` **8.31 ms**, p95 **8.97 ms**;
среднее исполнение policy **0.418 ms**, p95 **0.593 ms**. Время симуляции 10 s,
wall time **4.84 s** с записью JSONL. Параллельно выполнялись другие CPU-проверки;
это измерение данного запуска без окна, не FPS графики или UE.
Физический fingerprint всех этих весов:
`844ab19ae6e64fba812243c727d525dcca01de30d70ec559afe26016a38a938c`.

### Отложенные условия для imitation actor

После фиксации `d1_actor_initial.zip` отдельно выполнено:

```bash
.venv/bin/python3 runs/d1_holdout_audit.py > runs/d1_holdout_audit.log
```

Четыре сценария выбраны до просмотра их результатов. Они не использовались
для подбора гиперпараметров actor; содержат другие условия, а не только другой
seed стандартной фиксированной оценки. Начальный угол 75°, trigger=1;
неуказанные масса/capacity/скорость равны 1 kg / 1 / 0 rad/s.

| Сценарий, seed | Условия и команды от начала опыта |
| --- | --- |
| `light_lift_release`, 4201 | 0.5 kg; 105° в 0.8 s, release в 2.4 s; длительность 6 s |
| `heavy_fatigued_release`, 4202 | 2 kg, capacity=0.7; release в 2.4 s; 6 s |
| `moving_early_release`, 4203 | Начальная скорость −1 rad/s; release в 0.4 s; 4 s |
| `reversal_release_repress`, 4204 | 105° в 0.6 s, 45° в 1.6 s, release в 2.3 s, 90°/trigger=1 в 3.7 s; 7 s |

Каждый выполнен с actor, heuristic и принудительным нулём после того же actor.
Все 12 прогонов дошли до заданной длительности без численного сбоя и срабатывания
грубого аварийного guard. Начальные состояния совпадают; во всех четырёх парах
actor/forced-zero совпадают также состояния перед отпусканием.

| Метрика по четырём сценариям | Actor | Heuristic | Ноль после actor |
| --- | ---: | ---: | ---: |
| Tracking RMSE при trigger > 0 | 12.08° | 7.88° | 38.18° |
| Максимальная скорость разгибания после release, на control frames | 4.27 rad/s | 4.39 rad/s | 5.09 rad/s |
| Пик реакции joint limit после release | 38.80 Nm | 31.19 Nm | 117.68 Nm |
| Пик отдельной сухожильной силы после release | 726.55 N | 871.45 N | 250.20 N |
| Среднее возбуждение после release | 0.0368 | 0.0377 | 0 |

Метрики release используют только кадры с trigger=0; пики сил — физические
подшаги. Forced-zero остаётся выключенным после повторного нажатия, поэтому
его общий tracking RMSE включает намеренный отказ от этой команды.
Heuristic и actor имеют разные траектории до release; их ветви напрямую
не являются опытом из одного физического состояния.

**Тяжёлый груз со сниженной capacity всё же достигает ограничителя:** у actor
минимум угла 14.36° при номинальном нижнем пределе 15° и ненулевая реакция joint
limit. Отсутствие аварийного termination не означает успешной защиты.
Результаты: `runs/d1_holdout_audit.json`, трассы: `runs/d1_holdout_traces.jsonl`.
Имитация полезна для исследования, но поведенческая приёмка полного D1 не закрыта.

---

# Историческая проверка V0

Дата: **2026-10-29**. Проверки выполнены локально в headless Linux-окружении.
Это отчёт о реализации и ограниченных экспериментах, не валидация биомеханики
человека и не измерение будущей UE-сцены.

## Окружение

- Python 3.12.14.
- MuJoCo 3.17.0, Gymnasium 1.4.0, NumPy 2.5.4.
- PyTorch 2.15.0+cpu, Stable-Baselines3 2.9.2, pytest 9.2.0.
- Полный список установленного окружения: [requirements-verified.txt](../requirements-verified.txt).
- Шаг физики 1 ms, период управления 20 ms, моторная задержка 40 ms.
- Собственная модель: 1 DOF, четыре мышцы, nominal payload 1 kg.

GPU, Unreal Engine, графический дисплей и анатомические datasets для этих
проверок не использовались. Данные и веса опытов записывались в игнорируемый
`runs/`; в репозитории остаются код, конфигурации, тесты и этот отчёт.

## Автоматические тесты

```bash
OPENBLAS_NUM_THREADS=1 python3 -m pytest -q
```

**76 passed**, одно предупреждение SB3, время данного запуска 7.85 s.
Предупреждение рекомендует симметричный диапазон actions; в V0 намеренно
используется физический контракт excitation `[0,1]`.

Проверены:

- точная задержка и её отличие от фильтра активации;
- натяжение, slack, равновесие, изометрическое укорочение волокна и энергия;
- fatigue/recovery, локальная устойчивость и изменение шага интегрирования;
- знак мышечного момента, гравитация, закреплённое плечо, reset и seed;
- отдельные ROM/load/stretch penalties и coactivation при неизменной позе;
- признаки очереди задержки и совместимость observation/action contract;
- причинность predictor, разделение эпизодов и train-only normalization;
- сохранение/загрузка predictor и отклонение несовместимых артефактов;
- JSON/SI, отсутствие NaN/Infinity и разделение activation/force;
- перенос PPO + metadata + bundled predictor в новую папку и последующий запуск.

Тест PPO условный: если train extra не установлен, он пропускается. Остальные
проверки не требуют PyTorch. Workflow GitHub Actions устанавливает base/dev и
проверяет CPU-среду; факт локального прохождения не подменяет его отдельный статус.

Первый CI-прогон выявил различие около `6.94e-18` между одиночным и пакетным
матричным вычислением на другой BLAS/CPU сборке. Тест исправлен: JSON roundtrip
по-прежнему проверяет точное совпадение при одинаковой форме входа, а сравнение
GEMV/GEMM использует `rtol=1e-14, atol=1e-15`. Физика и predictor не изменялись.

## Повторная проверка установки после ошибки ensurepip

После сообщения пользователя о системном Python 3.10 проверен новый
`scripts/setup.sh` в отдельной копии репозитория, начиная с неполной `.venv`:

- uv 0.13.4 скачал managed CPython **3.12.15** и создал окружение с pip **26.2.2**;
- editable-установка `.[dev]` завершилась; `pip check` не нашёл конфликтов;
- marker из старой `.venv` сохранился в уникальном backup;
- повторный запуск использовал исправную `.venv`, сохранил marker внутри неё
  и не создал дополнительного backup;
- `OPENBLAS_NUM_THREADS=1 .venv/bin/python3 -m pytest -q`: **75 passed, 1 skipped**,
  4.89 s; PPO-тест пропущен, поскольку train extra не устанавливался;
- 10 s heuristic rollout: RMSE **1.998°**, физических срывов **0**.

Это повторная проверка установки base/dev на Linux с новой patch-версией Python,
а не повторное обучение PPO. Первоначальное окружение 3.12.14 и результаты
обучения ниже сохранены как отдельный проведённый эксперимент. В CI также
добавлено создание неполной `.venv` и проверка её сохранения перед установкой.

## Проверка связи тканей с механикой

Два 10-секундных сценария сравнивались при dt=1 ms и 0.5 ms, с неизменными
20 ms control period, 40 ms delay, seed и начальными условиями.

| Максимальное различие | Heuristic controller | Постоянное excitation |
|---|---:|---:|
| Угол | 0.00137 rad | 0.000914 rad |
| Угловая скорость | 0.00921 rad/s | 0.00579 rad/s |
| Сила одного сухожилия | 0.110 N | 0.0635 N |

Постоянная команда: `[0.15, 0.15, 0.15, 0.04]`. Все четыре прогона дошли до
time limit без физического termination. Проверены знак мощности по virtual work,
локальный residual и неотрицательность упругих энергий/диссипации.

Это проверка двух сценариев; она не доказывает сходимость или устойчивость для
произвольной жёсткости, груза и шага. First-order split оставляет небольшое
различие времени геометрии и последней рассчитанной силы; см. [model.md](model.md).

## Диагностический контроллер

```bash
python3 -m myo rollout --seconds 10 --controller heuristic --seed 0 \
  --output runs/curl-smoke.jsonl
```

Результат этого запуска:

- RMSE угла **1.998°**;
- RMSE угловой скорости **0.08335 rad/s**;
- физических срывов **0**;
- mean reward **0.9830**.

Это результат heuristic с preview известной команды, а не обученной сети.
Он подтверждает, что упрощённой системой можно выполнить исходную задачу.
Первоначальные дополнительные прогоны seed 1/2 дали около 3.10°/2.79° без срыва.

Зафиксированное wall time headless-прогона — около 0.86 s на 10 s симуляции.
Mean `env.step` около 1.54 ms, p95 около 2.23 ms; один вызов включает 20
физических подшагов. Это наблюдение в текущем окружении без целевого аппаратного
профиля. Оно не является обещанием FPS, точным бюджетом одного `mj_step` или
производительностью полного тела/Unreal. CLI сообщает состав измерения.

## Предиктор

```bash
python3 -m myo.predictor collect --episodes 8 --horizon 0.1 \
  --controller heuristic --output runs/predictor-data-smoke.npz
OPENBLAS_NUM_THREADS=1 python3 -m myo.predictor train \
  --data runs/predictor-data-smoke.npz --epochs 100 \
  --output runs/predictor-smoke.json
```

Получено 3968 пар, 2976 train samples и 992 validation samples. Train episodes:
`0,1,3,5,6,7`; validation episodes: `2,4`. Сеть: 185 входов → 32 tanh units →
два выхода. Горизонт 100 ms, или пять шагов контроллера.

| Прогноз | Validation RMSE ошибки угла, rad | Validation RMSE ошибки скорости, rad/s |
|---|---:|---:|
| Ошибка равна нулю | 0.055267 | 0.132163 |
| Текущая ошибка сохранится | 0.015765 | 0.167786 |
| Обученный predictor | **0.008595** | **0.029475** |

Лучший epoch — 100; validation использовалась для выбора весов. Независимого
test set в этом smoke-опыте нет. Эти результаты относятся к heuristic policy,
которая собрала данные. Они **не доказывают**, что добавление predictor улучшает
PPO, компенсирует все задержки или переносится на другую задачу.

Wrapper проверен в реальном цикле env. С данным обученным predictor выполнен
отдельный PPO smoke на 128 переходов, сохранение артефактов и 2-секундный rollout
загруженной политики. Это проверка совместного пути, а не сравнение качества:
длительность, seed и объём обучения отличаются от остальных опытов.

## PPO: короткий smoke и стандартный бюджет

```bash
python3 -m myo.train --steps 4096 --seed 0 --threads 1 \
  --output runs/ppo-smoke.zip
python3 -m myo rollout --controller runs/ppo-smoke.zip --seconds 10 --seed 100
```

После 4096 transitions checkpoint успешно загрузился. На одном 10-секундном
эпизоде seed 100: RMSE **53.07°**, mean reward **0.1557**, физических срывов 0.
**Этот короткий запуск не освоил движение.** Отсутствие аварийного termination
не считается успехом tracking; сравнение с heuristic выше это показывает.

Затем выполнен стандартный бюджет из README:

```bash
python3 -m myo.train --steps 100000 --seed 0 --threads 1 \
  --output runs/ppo-100k.zip
python3 -m myo rollout --controller runs/ppo-100k.zip --seconds 10 --seed 100
```

Фактически выполнено **100096 transitions** (782 полных PPO rollout chunks).
Политика без predictor оценена детерминированно на трёх 10-секундных эпизодах;
для сравнения heuristic проверен на тех же seed и конфигурации.

| Seed | PPO RMSE угла | Heuristic RMSE угла | PPO mean reward | Физические срывы PPO |
|---|---:|---:|---:|---:|
| 100 | 6.97° | 2.79° | 0.8255 | 0 |
| 101 | 7.52° | 3.12° | 0.8048 | 0 |
| 102 | 8.38° | 3.30° | 0.7731 | 0 |

Контроллер научился выполнять tracking в этом ограниченном опыте и улучшился
относительно короткого запуска. Heuristic остаётся точнее. Три эпизода не
устанавливают статистическую надёжность, естественность движения или перенос
на другой груз/жёсткость. Для приёмки D1 нужен более широкий заранее заданный
test set; predictor здесь не использовался, поэтому сравнение его пользы ещё впереди.

## Простое окно демо и схема активаций

После добавления `python3 -m myo demo` выполнен полный локальный набор:
`OPENBLAS_NUM_THREADS=1 .venv/bin/python3 -m pytest -q` — **80 passed**, одно
прежнее предупреждение SB3, 7.64 s. Четыре новые проверки покрывают:

- неизменность физической model/data и мышечных состояний при построении сцены;
- изменение только цвета при изменении активаций в фиксированной позе;
- отсутствие шагов физики и вызовов policy на паузе, полный reset и остановку
  цикла после закрытия;
- закрытие до первого шага с корректным JSON без NaN/Infinity.

Последние две проверки используют настоящий env/controller и подменяют только
окно. Геометрия проверена на настоящих `MjvScene`. Кости и мышцы нарисованы для
нескольких углов, в том числе 45°, 75° и 105°. Через `MUJOCO_GL=egl` отрисован
и визуально просмотрен кадр 960×720 с теми же геометрией, цветовой шкалой и
текстом, что использует новое окно. При отрисовке снимок телеметрии не изменился.
EGL здесь использует программный Mesa; это проверка изображения, не GPU/FPS.

Исходники физики и XML не изменены; `dynamics_sha256` остался
`5e2f6d93f18abb3a4c4bf24b5da110f15d9f1a9c2160ecf6301ea5a58d8e98ea`.
Ранее обученный `ppo-100k.zip` загружен и прошёл короткий 0.1 s rollout без срыва.

**Настоящее GLFW-окно и реальные события мыши/клавиатуры здесь не проверены:**
дисплей отсутствует, а попытка получить Xvfb через зеркало пакетов завершилась
HTTP 503 до загрузки. Headless EGL и проверки цикла не подменяют эту проверку.

Описание нового вида и управления: [demo.md](demo.md).

## Исправление крепления brachialis и проверка активаций

В первой схеме дистальный маркер brachialis находился на расстоянии 16.769 mm
от оси локтевой кости. При радиусах стержня 7.5 mm и маркера 4.5 mm между
поверхностями оставался зазор около **4.77 mm**. Теперь точка крепления
вычисляется на поверхности именованной `ulna`; отрисовка кости и вычисление
крепления используют общее описание её оси.

`OPENBLAS_NUM_THREADS=1 .venv/bin/python3 -m pytest -q`: **83 passed**, прежнее
предупреждение SB3, 7.76 s. Новый параметризованный тест при 45°, 75° и 105°
измеряет расстояние между реальными геометриями маркера и кости в `MjvScene`,
а не повторяет вычисление вспомогательной функции крепления. Кадры этих трёх
поз через EGL просмотрены; часть соединения при 45° перекрывается шарниром
и проксимальной частью кости, но разрыва больше нет.

Заново отрисован `render_frame()` после 100 шагов стандартного heuristic,
`seed=0`, t=2 s: угол 61.196°; снимок телеметрии при отрисовке не изменяется.
Обновлён `docs/images/arm-demo.png`. Физическая модель и контроллер не изменены;
`dynamics_sha256` совпадает с указанным выше.

Отдельный 10 s прогон `PreacherCurlEnv()` с `reset(seed=0)` и
`step(env.baseline_action())` подтвердил причину одинаковых цветов:
возбуждения и активации трёх сгибателей совпадают на всех 500 шагах, а их силы
различаются. Снимок того же прогона при t=2 s:

| Мышца | Активация | Сила сухожилия |
| --- | ---: | ---: |
| `biceps_long` | 12.9187% | 48.8606 N |
| `biceps_short` | 12.9187% | 41.0423 N |
| `brachialis` | 12.9187% | 61.6282 N |
| `triceps` | 1.5000% | 10.4062 N |

На всех 500 шагах этого эпизода возбуждение трицепса оставалось 0.015 —
это заданный фон в heuristic. Его ненулевую активность в данном прогоне
нельзя приписывать обученной стабилизации или отдельному импульсу торможения.
Это наблюдение относится к конкретной конфигурации и seed; в коде есть ветка
увеличения команды разгибателя при отрицательном остаточном требуемом моменте.

## Ревизия тестов — 2026-10-30

По запросу владельца набор сокращён с 83 до **38 тестовых случаев**
(53 → 36 функций). Изменение: `23162e641b737766770d0cda69704770b059c4f5`.
Удалены преимущественно матрицы ошибочных входов и отдельные проверки
копирования; связанные проверки включены в существующие сценарии.
Код `src/`, физическая модель и защитные проверки входов не менялись.
Обоснование отбора и дальнейшие правила — [tests/README.md](../tests/README.md)
и раздел Proportionate testing в [AGENTS.md](../AGENTS.md).

[GitHub Actions, run 41079583728](https://github.com/boris-shurygin/myo/actions/runs/41079583728)
успешно выполнил установку с восстановлением неполной `.venv`, затем:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo rollout --seconds 1 --controller heuristic
```

Результат CI: **37 passed, 1 skipped in 4.31 s**. PPO-проверка пропущена,
поскольку CI устанавливает base/dev без train extra. Односекундный headless
rollout завершился без физических срывов; RMSE угла 1.542935°.
Окружение этого запуска: Ubuntu 26.04.1, Python 3.12.16, MuJoCo 3.17.0,
Gymnasium 1.4.0, NumPy 2.5.4. Этот запуск не повторяет обучение PPO и не проверяет
настоящее графическое окно. Локально проверены разбор и компиляция пяти
изменённых тестовых модулей; runtime-проверку выполнил CI, а не локальный sandbox.

Сокращение уменьшает покрытие ошибочных входов; оно не объявляется сохранением
полного прежнего покрытия. Числа 76/80/83 выше относятся к историческим запускам.

## Что ещё не проверено

- Польза predictor для качества/устойчивости обученной policy при сопоставимом бюджете.
- Перенос на MyoSuite/MuscleMimic, GPU backend и анатомические модели.
- Native GLFW viewer и реальные события ввода в текущем окружении без дисплея.
- UE receiver, active Flesh assets, обученный ML Deformer и executable UE build.
- Обмен по UDP с реальным Unreal-получателем; проверены encoder/контракт.
- Full-body движение, естественность и несколько одновременных задач.
- Физиологическая калибровка параметров и любых нагрузочных/болевых proxies.

Демо 1 целиком пока не завершено. Критерии перехода к приседу определены в
[roadmap.md](roadmap.md); текущий отчёт не снимает эти критерии.

