# FIT-01: длительность D fitting при неподвижных данных

**ACC-REWARD-FIT-01 v1.0, 6 декабря2026.** База PPO-MUSCLE-1.0;
parent [DATA-01 v1.0](acceleration-reward-data-protocol.md),
[план серии](acceleration-reward-research-plan.md).
Протокол выбора задан до завершения DATA-01; новых updates здесь нет.
Промежуточные finite-срезы128…4096 уже просмотрены. Это последовательное
исследование на dev, не слепая предрегистрация и не независимая test оценка.

## Вопрос / фактор

Как изменяется полезность reward при увеличении числа D updates?
Рассматриваем только заранее сохранённые128/512/1024/2048/4096/8192
срезы каждой DATA-01 arm. Физика, positive/fake batches, initialization,
loss/reward/optimizer остаются теми же, меняется только длительность fit.
Не смешиваем finite и continuous внутри причинной кривой.

## Диагностика и выбор

QA eligibility: real>equilibrium rank≥90%, legacy margin≥0,02 как в
ACC-WIN03; дополнительно mean real AMP reward≥0,75. Это eligibility
для данного dev выбора, не обещание полезности и не условие идеального
GAN equilibrium. В новом REG-01 дополнительно потребуется достигнутый KL
для VDB. Срезы, не прошедшие gates, остаются в таблице.

Dev score —минимум из macro physical fork ranking по старому finite target
и по своему positive corpus. Обе macro усредняют best/last AWA01 contexts;
это защита от выбора по одной удачной форме ошибки. При различии≤0,00625
(одна из160 зависимых пар) считаем практически равными, затем больше
macro gain rank, затем более ранний checkpoint. Не используем test.

Основная continuous arm выбирается по согласованности с continuous plant
независимо от эффекта DATA-01. Если continuous хуже, так и записываем;
не объявляем исправление датасета автоматическим улучшением reward.
Для finite отдельно сохраняем лучший matched comparator.

Все метрики сохранённых срезов показываем, включая train objective,
real/fake reward и zero fraction. Objective plateau не заменяет physical
reward quality. Выбор лучшего по dev может быть оптимистичным: следующий
UPDATE/test контроль обязателен. Новые motor/D budgets0/0, source/data
hashes DATA-01 сохраняются. Один CPU13/threads1 для краткого анализа.

## Запуск и журнал

После DATA-01: `scripts.study_acceleration_reward_fit`, artifacts
`runs/acceleration_reward_studies/ARF01`. Это анализ fixed checkpoints,
а не restart/resume. Протокол DATA-01 не меняется задним числом.

| Run | PPO /D | Статус |
|---|---|---|
| ARF01 | 0 /0 | Завершён: выбран finite128 и continuous512; source/data snapshots сохранены |

## Изменения

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Отдельный анализ fit duration | Зафиксировать dev rule до просмотра всех кривых |

## Результат выбора

| Arm | Выбранный D updates | Dev score | Gain rank | Ограничение |
|---|---:|---:|---:|---|
| finite | 128 | 65,63% | 60,61% | Хороший far-field rank не означает точности рядом с эталоном |
| continuous | 512 | 61,25% | 83,33% | Continuous128 имеет чуть лучший rank, но не проходит прежний QA margin |

Поздние веса не выигрывают по зафиксированному dev rule. Минимальный LS
loss не соответствует лучшему reward ordering. Это выбор по ранее
просмотренному dev; проверка настоящего actor update и новых test episodes
остаётся обязательной. Выбранные files/hashes и полная таблица eligibility
зафиксированы в `runs/acceleration_reward_studies/ARF01/summary.json`.

Важно для переноса в online PPO:128/512 —накопленные updates D **с нуля**
на неподвижных данных. Делать512 warm-start updates после каждого rollout
не эквивалентно этому результату: опыт D продолжает накапливаться. Режим
refresh/freeze/reset D для полного PPO должен быть отдельным зафиксированным
решением, а не неявным следствием выбора раннего checkpoint.
