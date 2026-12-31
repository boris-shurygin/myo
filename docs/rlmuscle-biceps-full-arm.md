# Бицепс ARAP + Volume + anisoARAP в полной правой руке

2026-12-26. По запросу владельца перенесён выбранный профиль отдельного
бицепса в существующий стенд22мышц с MuJoCo. Обычный запуск теперь:

```powershell
.\view-rlmuscle-mujoco.cmd
```

Прежний контроль сохраняется:

```powershell
.\view-rlmuscle-mujoco.cmd --biceps-profile original
```

Фон по умолчанию светлый; `--background dark` возвращает чёрный.
При разворачивании на другой машине ассеты viewer создаются командой
`.\view-rlmuscle.cmd --prepare`. В текущем workspace они подготовлены.
Нет таймера выхода: Esc закрывает просмотр.

## Что перенесено

Reference — actual `bicep90-arap-volume-aniso-soft1e2-01`, выбранная маска
8050-02: верх80мм, низ50мм, переход20мм, платоm.89/брюшкоm0. Original-ID
mapping связывает1251вершину/3938тетраэдров/171hard с полной рукой
14463вершины/41607тетраэдров/2117hard. Restкоординаты, connectivity,
усреднённые исходные волокна и membership креплений совпали точно.
Не выполнялись масштабирование, подбор ближайших точек или перерисовка геометрии.
Деформированные частицы из100шагового отдельного теста не вставлялись в руку:
перенесены параметры и поле маски, после чего ткани считаются в новом окружении.

Параметры BIC: ARAP-SVD1e6, anisoARAP1e8/contraction_ratio.6/scale1,
VolumeB10MPa, мягкие костные связиK100. Дополнительные3938Volume rows
созданы ТОЛЬКО для BIC штатным kernel. Они сохраняют каждый signed restV0,
`C=V-V0`, `K=B/abs(V0)`, damping0, finite-complianceXPBD; это не max-volume cap.
У других мышц нет новыхVolume rows, их маски не менялись. CPUаудит подтвердил
отсутствие общих вершин между BIC и другими объёмами, неизменность их cellmask,
совпадение FEM density reference1933.663230/full1933.663276 вrtol1e-6.
Это FEM density, не масса жёстких звеньев MuJoCo.

Нужное отличие численного цикла: ВСЯ рука использует coloredGS и сохраняет
множители в пределах подшага; hard2117 имеют нулевую обратную массу в
ограничениях. Это не только изменение поля BIC: численная схема затрагивает
другие мышцы. Жёсткие точки и их цели не переносились. Штатные ядра материалов
не менялись, исходный checkoutRLMuscle не редактировался.

Остаются12346softK100,2225межмышечных пружин, InterMuscleCollider,
AnimatedBoneMeshCollider и ClosedBoneContact. Пружины — прежняя генерация
rest-neighbor, не авторская анатомическая карта фасции. Fine-onlyCUDAgraph
проверен на pre+fine приa0/a1, включая8массивов сm2m_L. Postконтакты не
захватывались и остаются обычными; не выдаём эту проверку за верификацию
всего contactpostpass или полного moving-ROM равновесия.

## Управление

- A/D — вращение, W/S — наклон, Q/E — масштаб, R — начальный ракурс.
- Up/Down — физический целевой угол; Left/Right — усилие; +/- — груз.
- I удерживает текущий сустав настоящим equality MuJoCo; X/Z или[/]
  задают возбуждение BIC в этой проверке. Вне I, X/Z управляют усилием эвристики.
- Space удерживает физическую позу И фактические активации, FEM продолжает
  обновляться. P останавливает расчёт целиком; камера остаётся доступной.
- B — показать только BIC;1 — мышцы/кости;4 — прозрачные ткани и MuJoCo overlay.
- Esc — выход.

В штатном запуске q и активации идут из существующей мышечной физики MuJoCo,
без покадрового присваивания q и без нового servo. Shoulder/hand/fingers
сохраняют прежние ограничения. Параметры MyoArm, масса предплечья+кисти
1.783386кг и существующие tendon paths этим переносом не менялись.

Бицепс окрашен по перенесённой pointmask (vertex interpolation). Это отличается
от CPU flatper-tet палитры; не изменение поля расчёта. Начальная камера выбирает
направление hingeaxis, обращённое к бицепсу. Фон — unlitdome без collision/shadow.

## Что действительно проверено

`biceps-full-profile-smoke-01`: native8совместных MuJoCo/FEM шагов,
PASSED65.719s/children0; activation/collider/guide transport0, harderror0.
Source rest/fibers/mask/constraints checks и отдельный `transfer-cpu-check.json`
подтверждены. Движение было небольшим: отображаемый угол21.9→27.8°.

Первый GUI `rlmuscle-biceps-profile-view-01` дал валидную изометрическую пару
при отображаемых24.391°: actualphysical activation .00043698→.999999999999,
дрейф сустава .000015904°, BICsurfaceRMS6.77619мм/max12.93094мм.
Это одна последовательная сессия с коротким отпусканием/напряжением,
не независимые100шаговые равновесия. Её общий guard **FAILED220.875s** на
ошибке НАШЕГО ожидания R после тестового zoom. Nativeпара записана до ошибки;
все дочерние процессы завершились. Проверку R исправили: сравнивать с
начальной камерой сцены, не с изменённой камерой перед тестом.

Повторный liveGUI `rlmuscle-biceps-profile-view-02`: PASSED254.375s/children0.
WM A/D/W/S/Q/E/R, Space удержание с продолжающимсяFEM, P fullpause/ACK,
возобновление; physical Up/Down, X/Z, I, modes4/1 и возврат materialrole
проверены. Camera~50..60FPS, actualtissue~5.8..6.5s/update (0.15..0.2Hz).
Во втором сеансе также исправлялось отображение: physicalmode1 ранее
заменял customBICmaterial обычным; исправлено. Затем выяснилось, что
output'RGB' не подключил MaterialVertexColor кBaseColor (prepareаудит
previous_vertex_color_connected=False). Подключение заменено наdefaultoutput,
проверяется returnTrue; затем shader сохранён и заново просмотрен.

`prepare-02` PASSED21.25s/children0; `biceps-profile-replay-02` PASSED23.359s/
children0, безFEM/MuJoCo. Из ТОЙЖЕ сохранённой nativeпары повторно показаны
пассивная и активная полная рука на светлом фоне, с исправленной палитрой и
общей фронтальной камерой. Actual обаPNG просмотрены, exactmesh/bone
readback0cm и cameraWM проверены. Первая replayпопытка остановилась вCLI
за1.125s из-за слишком строгой проверки сочетания --replay/--test; исправлена,
движок/FEM в ней не запускались. Исходные particlepayloads сSHA сохранены.

[Активная полная рука, исправленный UEрендер](../.cache/unreal/rlmuscle-biceps-profile-replay-02/full-arm-active.png),
[пассивная](../.cache/unreal/rlmuscle-biceps-profile-replay-02/full-arm-passive.png),
[nativeизометрическая проверка](../.cache/unreal/rlmuscle-biceps-profile-view-01/profile-visible-check.json),
[WM/clock/physicalkeys](../.cache/unreal/rlmuscle-biceps-profile-view-02/keyboard-validation.json).

Быстрый просмотр этих двух состояний, камера и Z/X, без повторногоFEM:

```powershell
.\view-rlmuscle.cmd --replay .cache/unreal/rlmuscle-biceps-profile-view-01
```

Это диагностическое воспроизведение, не обучающий geometrycache.
Потеря объёма не исправлена самим переносом. Большие сгибания и длительная
сходимость нового fullarmпрофиля ещё не приняты. Нет заявления real-time,
forceequilibrium, анатомической валидации или teacherдляML. 17CPUtests и
compilePASS (pytesttmp перенесён внутрь workspace). Все ownedjobs вышли,
viewerlock свободен. Новых Millard/ML/cachetraining/Gitpublishing действий нет.
