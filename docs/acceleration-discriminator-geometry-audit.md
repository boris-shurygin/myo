# Аудит геометрии награды D и предпосылок VDB

**ACC-D-GEOMETRY-01 v1.0, 6 декабря2026.** База:
[PPO-MUSCLE-1.0](training-protocol.md). Parent — завершённый
[ACC-WINDOW-03 v1.0](acceleration-window-amp-protocol.md).
Статус: AWR01/02 завершены. Протокол зафиксирован до запусков;
итоговые результаты добавлены ниже. Полного PPO с VDB не запускали.

## Вопрос и границы

Отделить ошибку реализации награды от неинформативной классификации
происхождения окон. Проверить, есть ли экспериментальное основание применять
VDB, прежде чем менять полное PPO. Исходные runtime/runner/checkpoints,
физика, actor, critic и завершённый основной run неизменны. Новых PPO
updates нет. Никаких position/velocity targets или фазового входа не добавляем.

## Неизменные условия и данные

Физика ACC-WIN03: variant4, масса1кг, physics1мс, control20мс,
transport40мс, activation/deactivation15/50мс, series elasticity.
Единственный native witness:25 ускорений/500мс,11 ordered окон по15
интервалов/300мс, нормировка `/0.1 м/с²`. Один постоянный reference code.
D получает нормированное окно и код; собственные q/v/мышечные входы
политики в D не передаются. Награда `max(0,1−.25*(D−1)^2)`.

Parents best57344/last139264, их frozen reward D/E. Данные AWA01:
1024 actual transitions каждого parent, физические gain controls и
8 states ×5 альтернатив первой команды ×40 интервалов с одинаковыми
дальнейшими командами. Используем сохранённые физические исходы, восстанавливаем
окна из causal history и ускорений; сверяем исходную ветку с rollout.
Новые смешанные окна ниже — только геометрические probes, не физические
исполнения и не training labels.

## AWR01: read-only аудит, 0 D / 0 PPO updates

| Гипотеза | Проверка |
|---|---|
| Ошибка порядка, единиц, сдвига, reward mapping или замена frozen D | Независимая сборка окон; native replay; score→reward; frozen/live identities; одинаковый код real/fake |
| Локальные инверсии — float32 artifact | Тот же D с теми же весами/входами в float64; scalar/batch и ранжирование физических forks |
| R1 в эталонах обеспечивает полезность далеко от них | Нормы input gradients на real/fake, вклад loss; ориентация к ближайшему эталонному окну |
| Полезный сигнал существует между visited fake и real | 16 actual окон ×41 интерполяция к nearest real; score/reward и монотонность, без объявления интерполяций физическими |
| Простое сглаживание уже улучшает оценки | Gaussian convolution frozen reward: sigma=`0/.025/.1/.25/.5/1` от RMS reference,64 antithetic samples; actual forks/gain controls |

Сглаживание frozen D не является VDB и не проверяет обучение нового D.
Его успех/неуспех сам по себе не доказывает пользу/бесполезность VDB.
Input-gradient D здесь диагностический: PPO не дифференцирует физику через D.
Парные оценки forks зависимы; не называем80 пар независимыми эпизодами.

## AWR02: условный D-only контроль VDB

Выполняем после AWR01, если награда воспроизведена и нет блокирующей ошибки
данных/формулы. В противном случае сначала журналируем ошибку и отдельную
ревизию, без обучения поверх неё.

Два matched варианта для last: текущая LS/R1/L2 архитектура и та же
архитектура с Gaussian information bottleneck перед последним linear D.
Общие веса инициализируются одинаково с нуля, seed17001; reference encoder
заморожен из last. Отдельная variance head, diagonal posterior,128 latent
features; mean — прежние128 features. VDB: target KL0.5nat,
adaptive beta `max(0,beta+1e−5*(KL−.5))`, initial beta0,
variance-head weights/bias0. Это LS/AMP+VDB, не реплика оригинального VAIL.

Одинаковые реальные11 окон; одинаковые fake batches из last replay и
equilibrium1/8 по действующему sampler. Один batch128 real+128 fake,
Adam3e−4, grad clip5, R1=5, L2 последнего веса=.01. В VDB R1 вычисляется
на reparameterized noisy positive score; KL на равной смеси real/fake.
PPO reward оценивается по mean posterior, как упрощение в VDB paper;
отдельно показываем achieved KL/beta и mean-score separation.

**8192 D updates на вариант**, checkpoints512/2048/4096/8192.
Это заранее ограниченная диагностика, не заявление о плато D или lower.
Выбор по test-ошибке не делаем: показываем все заданные срезы и last.
Архивный frozen last — дополнительная исходная точка, не matched fresh control.
Native и VDB используют одинаковый batch RNG19001; noise RNG23001.

Проверяем на тех же physical gain controls и actual forks, не использованных
в D-only fitting, долю правильных предпочтений, контраст real/fake,
zero fraction, направление изменения reward при уменьшении physical error.
Окна future rollout с индексом<15 исключаем из held-out распределения:
это temporal continuation того же episode, не независимый episode test.
Physical error служит только внешней диагностикой, в D loss её нет.

## Допустимые выводы и остановка

Если native pipeline точен, но score/reward плоски/неверно ориентированы,
это недостаток выученной функции, не вычисления PPO. Если VDB улучшает
отложенные физические сравнения при сохранённом различении, это основание
следующего отдельного PPO опыта, не доказательство сходимости. Неудачный
8192-update VDB не доказывает невозможности метода; учитываем достигнутый KL.
В обоих случаях калибровка критика остаётся отдельным фактором.

## Ресурсы и воспроизводимость

Один тяжёлый процесс: CPU12/nice19/idle I/O, Torch/BLAS threads1.
Сохраняем source/protocol/parent/data hashes, resolved plan, snapshots и
полные JSON/NPZ/логи в ignored `runs/acceleration_discriminator_geometry`.
Веса и generated данные не коммитим. Новое D-only обучение требует только
этого протокола, production runtime не меняется. Фактические команды и
проверки записываем в [validation](validation.md).

Источники: [VDB, раздел4 и эксперименты VAIL](https://arxiv.org/html/1810.00821v3),
[AMP, equations6–7](https://arxiv.org/html/2104.02180#S5.SS2).

## Журнал

| Дата / run | Версия | PPO / D updates | Статус / результат |
|---|---|---|---|
| 2026-12-06 / AWR01 | 1.0 | 0 /0 | Exit0,12,23с; порядок/единицы/reward верны; float64 сохраняет локальные инверсии |
| 2026-12-06 / AWR02 | 1.0 | 0 /16384 | Exit0,132,19с; по8192 updates; VDB поднял reward, но не улучшил локальное ранжирование устойчиво; target KL не достигнут |

## Изменения протокола

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Новый отдельный аудит | Не возобновлять ACC-WIN03; PPO и критик фиксированы |

## Результаты AWR01: ошибка вычислений не обнаружена

Независимо восстановленные causal histories совпали с настоящим rollout:
максимальное расхождение нормированного входа2,32e−6 —округление float32.
History совпадает с соответствующими channels next observation; самое
новое среднее ускорение находится в конце, единицы делятся на0.1 один раз.
Независимый manual forward совпадает с фактическим D. Scalar/environment
reward воспроизводится до2,39e−7. Native witness точно восстанавливает real11.

Замена только арифметики D на float64 при тех же weights/inputs оставила
ранжирование actual forks неизменным:36/80 correct у best,35/80 у last.
Максимальная разность score32/64≤3,22e−7. У gain-панели last изменился один
почти точный tie; основной недостаток награды не численный. 80 сравнений
зависимы: это8 физических states с5 продолжениями, не80 test episodes.

Frozen/live D имеют одинаковые weights. Live reference encoder после PPO
уже немного отличается от frozen reward encoder; это предусмотренный
контракт. Награда берётся из frozen пары, real/fake получают одинаковый
фиксированный code. Скрытой подмены source награды не найдено.

### Геометрия и градиенты

RMS компонента ускорения в положительных окнах0,2748м/с²; у actual best/last
3,9136/2,7244м/с². Это в14,2/9,9 раза больше. Full25-frame reference RMS0,2320
отличается от window-weighted RMS из-за перекрытий; эти величины не смешиваем.

На том replay, с которым D обучался, LS classification≈2,2e−7,
R1 contribution≈1,6e−8…2,8e−8; L2 последнего веса≈8,2e−6…1,4e−5.
Таким образом, различение происхождения почти решено, но полезный физический
порядок не возник. R1 сглаживает в эталонных точках и не обеспечивает
нужного направления награды в далёких посещаемых состояниях.

На16 прямых геометрических путях actual→nearest real у best reward становится
>0,01 только после60–80% пути. Это не физические исполнения: такой путь
проверяет поле D, а не доступность соответствующего действия мышцами.
На input-gradient нельзя непосредственно обучать PPO через MuJoCo;
контроллер получает только численную награду.

Сглаживание готовой функции не решило проблему. При sigma=0,25×full-reference
RMS правильных forks стало40/80 best,37/80 last, а gain ranking ухудшился.
При sigma=1×RMS —42/80 и48/80, но reference reward упала до0,717/0,858,
gain ranking —до43/66 и38/66. Это Gaussian convolution frozen reward,
не VDB и не evidence о его обучаемости.

## Результаты AWR02: VDB пока не даёт устойчивого улучшения

Одинаковые начальные shared weights и все реальные/fake batches проверены
hashes. Native diagnostic objective и его parameter gradients независимо
сверены с исходным `d_objective`: совпадение до1e−6.

| D updates / вариант | Native: correct local forks /80 | VDB: correct local forks /80 | VDB KL смеси, target0,5 |
|---|---:|---:|---:|
| 512 | 62 | 66 | 3,010 |
| 2048 | 48 | 36 | 2,088 |
| 4096 | 52 | 32 | 1,617 |
| 8192 | 42 | 31 | 1,394 |

Last VDB reward на held-out continuation0,244 против0,00366 у matched native;
reference reward0,985 против≈1. Награда стала гораздо менее пустой, но это
не превратилось в правильные предпочтения. На gain controls last VDB60/66
правильных пар против57/66 native: эффект различается между пространствами
проверки. Ни одно число не является доказательством пользы для полного PPO.

У обоих mean-posterior score даёт100% sign-classification на мониторной
real/fake смеси; у VDB это не означает отсутствие posterior overlap.
Аналитическая expected accuracy при Gaussian posterior noise на последнем
срезе95,19%. Adaptive beta дошла до0,1543, но KL1,394 всё ещё выше0,5.
Это ограничивает вывод: выполнен bounded D-only probe, **не** полноценная
проверка VDB с достигнутым information constraint и не отрицание метода.
Добавленные variance head/KL/noise составляют один вариант regularization;
не утверждаем точное воспроизведение VAIL paper.

Уже native D без VDB меняет local fork ranking с62/80 до42/80 при дальнейшем
fitting на неподвижных данных. Минимальный training objective или100%
classification не являются достаточным условием полезного policy reward.
Один seed и восемь состояний не устанавливают универсальный оптимум D budget.

## Обнаруженный дефект positive dataset и решение о следующем шаге

[AWR03: проверка непрерывности](acceleration-discriminator-stationarity-audit.md)
обнаружила самостоятельное несоответствие: все real windows имеют отрицательное
mean acceleration. При uniform sampling края clip представлены1 раз,
середина11 раз; mean training distribution−0,06473м/с² против−0,001018
у полного clip. В bounded continuous rollout нельзя бесконечно совпадать
с таким распределением. Это свойство наших данных/постановки, не баг VDB
или критика и не общая невозможность acceleration imitation.

При этом реальные повторения исходных мышечных commands дают M≈0,204/0,231,
coverage100% и mean D reward0,481/0,576 без reset —то есть текущая мягкая
приёмка достижима. Нельзя объявить dataset bias единственной причиной
провала PPO или сказать, что D не даёт награды никакому хорошему движению.

Следующий причинный контроль — **только positive data**: физически
непрерывная запись того же малого репертуара, включая переходы/замыкание,
а не расширение до десятков кодов. Сначала D-only при прежних LS/AMP,
сравнить старую и новую выборку на одинаковых физических probes. Это пока
предложение следующего versioned протокола, не выполненное исправление.
Критик остаётся отдельной проверкой. Полный PPO с VDB сейчас не обоснован
результатами AWR01/02 и не запущен.

## Воспроизводимость

[Общий график AWR01–03](../runs/acceleration_discriminator_geometry/analysis/reward_audit.png)
и его SVG лежат в ignored локальных артефактах.

Artifacts AWR01/02: `runs/acceleration_discriminator_geometry/` —protocol
snapshots, input/source hashes, summary, trajectories, четыре среза каждого
D и optimizer, полные логи. Исходные policy/D/checkpoint files не изменены.
Дополнительные `native_objective_check.json` и `posterior_analysis.json`
содержат численную проверку контрольного loss и exact noisy accuracy.
Фактические команды/проверки —[validation](validation.md).
