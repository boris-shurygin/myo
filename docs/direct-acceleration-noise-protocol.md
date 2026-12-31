# ADS02: узкое исследование с первого rollout

**ACC-DIRECT-STYLE-NOISE-02 v1.0, 7 декабря2026.** Статус: условный план.
Parent: [ADS01 v1.0](direct-acceleration-style-protocol.md), база PPO-MUSCLE-1.0.
Этот опыт запускается **только если одиночный ADS01-L0 завершится без успеха**.
Его результат не заменяет и не переименовывает предыдущий run.
Журнал: [общий отчёт](direct-acceleration-style-results.md).

## Гипотеза и единственный фактор

Непрерывная квадратичная a-error при широком независимом шуме создаёт
намного большие штрафы за шумные ускорения, чем различия полезных действий.
После discovery старые returns также надолго определяют масштаб value.
Проверяем изменение **только расписания Beta concentration**:
discovery k1→729, consolidation k81→729. Остальные стадии прежние,
включая одну расширенную k81 probe при плато.

Это не изолированное доказательство причины в critic: смена шума меняет
распределение физических попыток, reward/GAE и последующий training path.
В ADS01 на98304 raw V положителен в некоторых состояниях при заведомо
неположительных returns; это мотивация, не установленная причинность.

## Всё остальное сохраняем

Тот же15-input lower без E/D/фазы, state12+a0/40/80, физика variant4,
100мс prep+500мс native profile, исходные source-параметры, reward/метрики,
gate NRMSE≤0,3 и gain0,75…1,25, finite terminal, seed0 и **те же начальные
actor/critic/body weights**. Новый run с нулевыми optimizer/value statistics,
не resume ADS01. Начальные mean возбуждения совпадают, меняется разброс.

LR caps **не меняем**:3e−4→3e−5→1,5e−5→7,5e−6; существующий KL backoff
вправе самостоятельно снизить фактический LR, события сохраняем. Полный
набор PPO parameters, value normalization с первого rollout,32k минимумы,
eval8192, patience4, cumulative2%, success2, motor budget1048576 прежние.
Noise k729 с начала не является способом отключить likelihood guard.

После успеха — прежний L1 bank без изменения его критериев/заданий;
там сохраняется заранее назначенное discovery k81. D/upper требуют
реального освоения L1, а не одного native sanity-check. Общий бюджет
данной новой lower линии учитывает опыт L0+L1; ADS01 показываем отдельно.

## Реализация и воспроизводимость

Opt-in adapter и runner, исходные ADS01 source-pinned файлы не редактируем.
Отдельный schema myo.direct_acceleration_style.narrow.v1, собственный
contract с расписанием и hashes adapter/runner; отдельный snapshot и SHA
этого документа записываются до PPO. Старый
loader не должен молча принять эту модель; нужен явно новый loader.
Параметры precision/Beta/value и физический kernel общие с ADS01.

До PPO проверяем exact initial policy weights и разные action std, настоящий
PPO и strict next update после загрузки. Логи обоих controls и причины
остановки сохраняем. Это новый протокол, не молчаливый resume/reset ADS01.
Ресурсы: один training process CPU12/nice19/idle I/O/threads1.

| Run | Условие | Старт | Разрешение запуска |
|---|---|---|---|
| ADS02-L0 | k729 с первого rollout | Fresh seed0, matched ADS01 weights | Только если ADS01-L0 не пройдёт gate |
| ADS02-L1 | Прежний9-profile bank | Успешный ADS02-L0 best | Только после native gate |

## Изменения

| Дата/версия | Поле | Намерение |
|---|---|---|
| 2026-12-07 /1.0 | k discovery/consolidation1/81→729/729 | Изолировать расписание исследования при прежнем прямом acceleration objective |
