# Авторский симуляционный риг Emil: статический аудит ArtSource

**2026-12-13.** По запросу владельца проверено содержимое поставляемой
Houdini-сцены. Прежняя отсрочка проверки исходников уточнена этим запросом:
разрешён разбор файлов; Houdini/UE, симуляция, установка ПО и обучение в этом
аудите **не запускались**. Разработка нашего контактного блока остаётся на паузе.

**Результат:** полный ML Deformer Sample содержит авторскую процедуру
подготовки и симуляции мышц и тканей **для Houdini/Vellum**, включая сохранённую
разметку креплений. Это существенно больше, чем поверхности, анимация и
обученная skin-сеть. Отсутствие найденного готового Chaos Flesh asset не
означает отсутствия исходного симуляционного рига вообще.

## Источник и воспроизведение

Архив: `data/epic/MLDeformerSample/Content/ArtSource.zip`.
SHA256: `44ec08380789f614562a0f712f8e5c4b5a7a900f8688cb122b65658c82be4b35`.
Сцена: `ArtSource/simRoot/Mio_muscle_setup.hip`, 25 905 420 байт.
SHA256: `e1cb13e559884fb3777ffb58f0ac1a7d06822d6a33c50a648c3fadda642f1897`.

`.hip` читается как ASCII old-portable cpio без загрузки сцены в Houdini.
Разобраны **3794 записи / 827 node definitions**; параметры и связи прочитаны
как данные. Скрипт проверяет границы записей, trailer, ZIP CRC и наличие всех
объявленных параметров в разборе; выражения HScript/VEX/Python не выполняет.

```powershell
.venv\Scripts\python.exe scripts/audit_emil_artsource.py --output .cache/unreal/emil-artsource-audit-01/report.json
```

В JSON сохранены версии/хеши, ZIP inventory, типы узлов, bypass flags, wiring,
literal object-merge references, сырые параметры и каналы. Большие embedded
geometry поля заменены длиной/хешем и читаемой метаинформацией, а не base64.
Исходная сцена, извлечённые записи и отчёт остаются ignored.

`info.txt` внутри архива указывает **Houdini 19.5.569** и порядок подготовки:
`REST_MUSCLE_CACHE` → `REST_MUSCLELINES_CACHE` → `REST_TISSUE_CACHE` →
`tasks/pdg_sim`. Это версия из нашего архива; историческое сообщение о
19.5.534 не является его точной конфигурацией.

## Что действительно сохранено

| Часть | Конкретное свидетельство в сцене |
| --- | --- |
| Кости и анимация | FBX import `skeleton_neutral.fbx`, `upperBody_7000.fbx`; выходы `OUT_REST_BONES`, `OUT_ANIM_BONES` |
| Расчётные объёмы мышц | 22 узла `musclesolidify`, перед ними remesh; число узлов не равно числу отдельных мышц |
| Волокна | 22 узла `fibergroom`; в части узлов сохранены groom/stroke geometry с атрибутом `materialW`. У `fibergroom8/9` ручные groom payloads пусты, хотя процедурный `fiberflow` включён; не называть все поля волокон вручную нарисованными |
| Разметка концов/сухожилий/креплений | 20 узлов `musclepaint`, сохранённые strokes и baked geometry с `_attrib_muscleendmask_f`, `_attrib_tendonmask_f`, `_attrib_muscletobonemask_f`; в части групп также `_attrib_muscletomuscleglue_f` |
| Связи мышца–кость и мышца–мышца | 13 узлов `muscleconstraintpropertiesvellum`; неодинаковые жёсткости, damping, tangent/sliding параметры по группам |
| Материалы | 11 узлов `muscleproperties`, отдельные параметры волокон, объёмной формы, сухожилий, массы и damping; дополнительные painted masks и wrangles |
| Костная контактная геометрия | `blast15 → timeshift14 → remesh33 → rest14 → OUT_REST_SOLID_BONES`; анимированный вариант `pointdeform3 → group4 → OUT_ANIM_SOLID_BONES`, где `group4` создаёт primitive group `bones` |
| Контакты мышц | `musclesolvervellum`: `enablebonecollisions=on`, `enablemusclecollisions=on`, `enableselfcollisions=off`; второй вход подключён к `IN_ANIM_BONE`. Подготовленная solid-bone ветка также используется как reference в constraint properties; не путать эти разные входы |
| Надмышечная ткань | `tissuesolidify2`, `tissueproperties_base`, `paint_armpits → tissueproperties_armpits`, `tissuesolvervellum1`; сохранены параметры внутренних и поверхностных связей, скольжения и контактов |
| Перенос на отображаемую поверхность | Узлы FEM/point deformation, `skin_deform`, `skin_deltamush`, выходы skin/muscle mesh и Alembic exporters |
| Пакетное получение данных | `tasks/pdg_sim`: muscle/tissue simulation, отдельные mesh jobs, атрибуты выбора кешей, pose range и scheduler |

В архиве лежат **три подготовленных rest cache**: мышцы, muscle lines, tissue.
Также есть `bodyMuscles.abc`, `Emil_body_hiRes.obj`, `skeleton_neutral.fbx`,
`core_surface_03.bgeo.sc`, `solid_tissue_04.bgeo.sc` и тренировочная анимация.
Готовый полный ряд результатов симуляции этим не подтверждён: каталог
`outputFiles/` в ZIP пуст. Сжатые rest `.bgeo.sc` в этом аудите не декодировались.

## Конкретно правая рука

Это не вывод по похожим названиям узлов: прослежены входы от named selection
исходной геометрии до материалов и свойств креплений.

**Бицепс/брахиалис:**

`object_merge44` выбирает `_mus_biceps_R`, `_mus_brachialis_R`,
`_mus_coracobrachialis_R` → `remesh10 → musclesolidify8 → rest2 → fibergroom8`
→ `musclepaint8 → Muscle_Merge8 → attribwrangle35 → muscleproperties35`
→ `muscleconstraintpropertiesvellum8`.

В `musclepaint8` сохранены stroke geometry **223 027 байт** и baked geometry
**206 551 байт**. Метаданные baked payload перечисляют маски сухожилий,
креплений к кости и концов мышц. Последующий `attribwrangle35` устанавливает
`muscleendmask` из `muscletobonemask`. Таким образом, автор явно задаёт области
креплений, а не оставляет их определение только общему радиусу поиска.

**Трицепс:** `object_merge46` выбирает три named heads → `remesh11`
→ `musclesolidify9 → fibergroom9 → musclepaint9 → musclepaint4_JTEST`
→ `Muscle_Merge9 → muscleproperties36 → muscleconstraintpropertiesvellum9`.
`musclepaint9` содержит stroke geometry **423 405 байт** и baked geometry
**132 242 байта** с масками концов, сухожилий, костных связей и межмышечного glue.
Это доказательство сохранённых данных, не измерение правильности точек на кости.

В свойствах этих двух групп различаются, например, включённые значения
`muscletobonestiffness1`: **100 / 200**, `muscletomusclestiffness1`: **10 / 50**.
Это параметры Vellum в авторской сцене, **не значения для прямого копирования
в Chaos Flesh**. Списки конкретных target bones в этих двух узлах пусты при
`enablemuscletobonetargets1=off`: маски/геометрия и алгоритм связывания остаются
частью процедуры, а не экспортированной таблицей particle→bone.

Все 13 constraint-property узлов не bypassed и находятся в сохранённых
предшественниках muscle solver, в том числе при учёте буквальных выборов switch.
`muscle_chooser.input=1` выбирает общий `Muscle_Merge13`, а не тестовую изоляцию.
Но это статическая связность: PDG, expression channels и внутренности HDA
здесь не вычислялись. Не выдавать её за проверенный runtime граф.

## Активации, контакты и параметры

`muscleflex1` подключён к rest muscles, animated bones и rest muscle lines;
атрибут сокращения/формы в solver — **`muscletension`**. Сохранены управляющие
поля и driver links: `_mus_biceps_R_driver=biceps_r_act`,
`_mus_brachialis_R_driver=biceps_r_act`. У трёх правых головок трицепса driver
поля пустые, прямые muscle values равны нулю, хотя поле `triceps_r_act` существует.
По наличию канала нельзя утверждать, что все мышцы уже активируются независимо.
Связи с MuJoCo в авторской сцене нет.

Сохранённые muscle solver settings: first-order integration, timescale **500**,
**10 substeps / 20 constraint iterations**, 5 collision iterations,
6 post-collision iterations, gravity zero, muscle/bone collisions on,
самоконтакт off. Включены muscle-to-bone и muscle-to-muscle constraints.
Параметр `usecollider=off` относится к отдельному дополнительному collider input,
а не выключает `enablebonecollisions=on`.

Tissue solver: second-order integration, timescale **500**, **4 substeps /
50 iterations**, internal collisions on, 50 collision iterations и
10 post-collision iterations. Сохранены `rigid_points`, sliding method closest,
контактные радиусы и свойства тканей. Timescale 500 сам по себе не доказывает
математически статический решатель или сходимость.

Не все значения `.parm` — эффективные числа: сохранённые `.chn` содержат
выражения. Например, muscle damping зависит от кадра. PDG также переключает
выборы кешей и источники состояний. Отчёт сохраняет выражения, не подставляет
произвольные значения. Числа и единицы Houdini нельзя механически переносить
в UE или трактовать как физические константы ткани человека.

## Что это меняет и что ещё неизвестно

1. **Авторскую постановку не обязательно восстанавливать с нуля по поверхностям.**
   Для исходного Houdini/Vellum есть существенная разметка и процедура сборки.
   Прежнее общее утверждение «Emil поставляет только геометрию» неверно для
   полного ArtSource; оно описывало ограниченность проверенного UE-пакета.
2. Эти данные **не являются готовым Chaos Flesh ригом**. Перенос потребует
   сопоставления геометрии/единиц, переноса масок/направлений/областей связей
   и выбора эквивалентов материалов/контактов. Одних численных stiffness мало.
3. Наличие графа не доказывает его работоспособность на установленном ПО,
   качество глубокого сгиба, отсутствие инверсий, независимый activation test
   или полноту всех внешних зависимостей. В PDG найдены, например, два узла
   `labs::filter_by_value::1.1`; совместимость HDA/Labs и cook ещё не проверена.
4. Tissue/skin pipeline не доказывает наличие отдельно размеченного
   анатомического жирового слоя, соответствующего нашим четырём режимам.
5. Проверенные нами неудачи собственного Flesh-рига не являются результатами
   этой авторской Houdini-сцены. Обратное также неверно: её наличие не исправляет
   наш риг автоматически и не гарантирует качество всех поз.

Следующий возможный этап после решения владельца: проверить авторскую сцену
на исходных данных без обрезки и изменения параметров, затем оценить доступность
экспорта разметки. В этом аудите такой расчёт **не запускался**.

Смысл используемых узлов сверялся с документацией SideFX:
[Muscle Constraint Properties](https://www.sidefx.com/docs/houdini/nodes/sop/muscleconstraintpropertiesvellum.html),
[Muscle Solver Vellum](https://www.sidefx.com/docs/houdini/nodes/sop/musclesolvervellum.html),
[Muscle Flex](https://www.sidefx.com/docs/houdini/nodes/sop/muscleflex-.html).
Документация текущая; точные сохранённые типы и параметры 19.5 берутся из архива.
