# Методологии получения данных мышечного рига

Проверка публикаций и документации **2026-12-13**, по запросу владельца.
Это чтение источников, без запуска DCC, новых симуляций или обучения.

## Разделять происхождение данных и алгоритм решателя

| Материал | Что он объясняет | Чего его наличие не доказывает |
| --- | --- | --- |
| Emil: документация/GDC 2023 + исходный ArtSource | Происхождение анатомии и фактическую авторскую Vellum-постановку | Что исходный полный ML sample считался в Flesh |
| Han et al., SIGGRAPH 2024: neural musculoskeletal skin model | Послойную тканевую модель, подготовку учебных состояний, разделение pose/activation | Совпадение всех ассетов и параметров с Emil 2023 |
| Chen et al., SIGGRAPH 2024: PBNG | Численный Gauss–Seidel решатель, weak constraints/contact | Автоматическое получение анатомических областей крепления |
| SideFX Otis/Otto docs и VBD paper | Авторинг атрибутов/ограничений и численную основу Otis соответственно | Что VBD сам восстанавливает недостающую анатомическую разметку |
| RLMuscle, preprint 2026 | Подготовку и применение pins/springs/SDF, перенос активаций из 1D в 3D | Полный skin/fat rig или отсутствие ручного авторинга |

## Emil: источники именно оригинального примера

[Epic: ML Deformer Sample](https://dev.epicgames.com/documentation/unreal-engine/ml-deformer-sample-in-unreal-engine)
указывает сочетание MRI, сканирования скелета и вручную подготовленных мышц.
[Официальный доклад GDC 2023](https://www.youtube.com/watch?v=OmMi6E0EkQw)
рассказывает о создании обучающих данных и ML-процессе.
[Наш статический разбор исходной сцены](emil-artsource-audit.md) подтверждает
сохранённые Vellum graphs/masks. Полного опубликованного протокола измерения
каждой анатомической attachment-площадки Emil мы пока не установили.

## Работа о тканевой модели и разметке

**Yushan Han et al., A Neural Network Model for Efficient Musculoskeletal-Driven
Skin Deformation**, ACM TOG/SIGGRAPH 2024,
[DOI 10.1145/3658135](https://doi.org/10.1145/3658135).

Метод подробно разобран в главе 3 диссертации Han:
[Novel Methods for Efficient Musculoskeletal-Driven Skin Deformation of Animated Characters](https://escholarship.org/content/qt4fk0x7n8/qt4fk0x7n8_noSplash_87b79d1f5e44e02b5ece023d9c730df7.pdf).

Полезные разделы: **3.3.1.1** — ручной выбор origin/insertion и поле волокон
через FEM Laplace; **3.3.1.2** — ближайшие треугольники для связей и контактов;
**3.3.1.3** — дополнительная мембрана у лопатки; **3.3.2–3.3.3** — фасция
и тетраэдральный слой fat/skin. Это численно и геометрически определённая
процедура, но она предполагает исходную анатомию и ручные решения.
Не утверждать, что глава воспроизводит наш ArtSource побитово.

## Работа, на которую прямо ссылается Flesh tutorial

**Yizhou Chen, Yushan Han, Jingyu Chen, Zhan Zhang, Alex McAdams, Joseph Teran —
Position-Based Nonlinear Gauss-Seidel for Quasistatic Hyperelasticity**,
SIGGRAPH 2024, [DOI 10.1145/3658154](https://doi.org/10.1145/3658154),
[авторский PDF](https://zhanzhangzz.com/publication/pbgs/pbgs.pdf).

[Урок Epic](https://dev.epicgames.com/community/learning/tutorials/RZwB/unreal-engine-chaos-flesh-muscle-simulation-tutorial-5-6)
называет эту работу источником технических деталей Gauss–Seidel режима.
В **§11.2.3 Muscles** показан расчёт мускулатуры с контактами и connective
weak constraints. Это подтверждает назначение метода, но не анатомическую
корректность нашей постановки и не эквивалентность установленного бинарника
опубликованной реализации. Статья о решателе не заменяет авторинг рига.

## Otis: численная основа и практическая процедура

Otis — решатель, **Otto** — поставляемый персонаж/набор геометрии.
Документация [Otis overview](https://www.sidefx.com/docs/houdini/muscles/overview.html)
прямо указывает VBD как основу. Научная работа:
**Anka He Chen et al., Vertex Block Descent**, SIGGRAPH 2024,
[страница проекта и код](https://graphics.cs.utah.edu/research/projects/vbd/).
Это общая численная схема, не метод извлечения muscle insertions из скана.

Практический авторинг:
[подготовка геометрии](https://www.sidefx.com/docs/houdini/muscles/geopreparation.html),
[настроенная процедура Otto](https://www.sidefx.com/docs/houdini/muscles/muscle_ottomuscletissuesim.html).
Она использует готовый `axialramp` и muscle IDs для инициализации полей,
сухожильных/концевых областей, затем уточняет muscle-end/glue masks по группам,
создаёт тканевые слои и constraints. Ручные overrides предусмотрены.
Это не протокол независимого измерения каждого участка анатомии Otto.

## RLMuscle

**RLMuscle: Muscle-Driven Character Animation via Reinforcement Learning**,
2026, [основная статья](https://arxiv.org/html/2610.30033),
[проект](https://chunleili.github.io/project-page-rlmuscle/),
[код](https://github.com/chunleili/rlmuscleV2),
[данные](https://huggingface.co/datasets/chunleili/rlmuscleV2-assets).

Читать **III-D5** (маски hard tendon pins/soft belly springs, ближайшие точки
костей), **III-D6** (костные SDF; явный inter-muscle collision в описанном
варианте опущен), **III-E** (retarget/muscle mapping) и **V** (ограничения
физического обоснования связей и тонких мышц). Маски задаёт пользователь;
межмышечные пружины строятся в rest pose. Это близко нашей границе
«физическая модель → поза/активации → объёмная визуализация», но не решает
автоматически выбор корректных креплений. Происхождение исходной 3D анатомии
и комплектность препроцессинга пока отдельно не установлены.

README репозитория подтверждает отдельные art assets и per-frame Houdini
geometry/constraint inputs. Текущее содержимое кода может отличаться от статьи;
полноценные fat/skin и анатомический допуск не подтверждены этим чтением.
Сайт проекта имеет свою лицензию; её нельзя автоматически приписать коду/данным.
Ничего из репозитория не запускалось и большие пакеты не скачивались.

## Вывод для нашего процесса

Опубликованные методологии существуют. Они сочетают исходную анатомию,
авторские маски и процедурное построение расчётных связей; научная статья
о быстром решателе не устраняет этот ввод. Нужна воспроизводимая процедура
и сохранённые решения, а не произвольное число ограничений на проблемных
ячейках. Заимствование готовых авторских полей требует проверки регистрации,
координат, топологии и независимого same-pose activation отклика.

Не интерпретировать похожие ограничения из публикаций как доказательство
правильности нашего конкретного contact adapter или как разрешение продолжать
его настройку. Разработка остаётся на паузе до следующего решения владельца.
