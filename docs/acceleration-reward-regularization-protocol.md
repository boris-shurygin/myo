# REG-01: сглаживание D на согласованных положительных данных

**ACC-REWARD-REG-01 v1.0, 6 декабря2026.** База PPO-MUSCLE-1.0;
parent [DATA-01](acceleration-reward-data-protocol.md),
[FIT-01](acceleration-reward-fit-protocol.md).
Статус: ARR01 завершён. Протокол задан до запуска. Меняется только способ regularization
в D-only matched сравнении; actor/critic updates0.

## Контроль и варианты

| Arm | Отличие от native |
|---|---|
| native | Прежний LS+real R1=5+last-weight L2=.01 |
| instance_noise | Только одинаковый Gaussian noise на real/fake D inputs во время fitting: sigma=.25×RMS полного native reference, то есть≈0,058м/с²; inference без noise |
| vdb | Gaussian information bottleneck128 перед linear D; mean —прежние128 features, отдельная log-variance head с нулевой инициализацией; KL target0,5nat, initial beta0, dual step1e−3 |

В VDB R1 вычисляем на sampled positive score, KL на равной смеси real/fake;
policy reward оценивается по posterior mean, как AWR02. Это LS/AMP+VDB,
не точное воспроизведение VAIL. Dual step1e−3 зафиксирован намеренно:
прежний AWR02 с1e−5 не достиг target за8192. Это не isolated сравнение
dual step с AWR02: positive data и fake sampler здесь другие. Причинные
сравнения только внутри ARR01, где native и другие варианты matched.

## Неизменные условия

Positive —continuous25 corpus ARD01, тот же один frozen reference code
из ACC-WIN03 last. Fake —last replay+equilibrium1/8. Общие начальные weights
seed17001; real/fake RNG18001/19001; draw rule DATA-01. Noise RNG23001.
Сеть, нормировка `/0.1`, batch128+128, Adam3e−4, grad clip5, R1/L2,
AMP reward и физические dev probes сохранены. Физических изменений нет.

## Бюджет и наследование

Каждая arm до32768 D updates, фиксированные срезы128/512/1024/2048/4096/
8192/16384/32768. Это D-only cap, не motor plateau. Все срезы показываем.
Native8192 prefix можно точно продолжить из ARD01 continuous8192:
сохраняем optimizer и оба RNG; сверяем batch/weights на общем prefix.
Он уже оплачен в DATA-01; новые updates native24576, остальные по32768,
суммарно90112 новых D updates и0 PPO. Заявленные common-budget сравнения
всегда используют одинаковый накопленный update count каждой arm.

Мы не останавливаем VDB по одному красивому train loss: achieved mixture
KL≤0,55 на двух последовательных заданных срезах нужен, чтобы считать
information constraint практически выполненным. Если это не получилось
до32768, результат VDB остаётся ограниченным и cap не расширяем молча.

## Dev selection и проверка

Панель обоих parents best/last AWA01 из DATA-01. Числа correct forks,
gain rank, QA/zero fractions и score/reward показываем. Eligibility/dev
score/ties —точно FIT-01 v1.0; для VDB добавлен указанный KL gate.
Наличие/отсутствие eligibility не маскирует отдельные результаты.
Выбранный по dev checkpoint —кандидат для UPDATE-01, не доказанный lower.
До выбора не открываем новые test episodes. Physical error не становится
D training label. Сеть не получает reference phase, q/v targets или
будущие actual outcomes.

## Ресурсы, запуск и журнал

Один CPU12/nice19/idle I/O, threads1. Entry point:
`scripts.study_acceleration_reward_regularization`; artifacts
`runs/acceleration_reward_studies/ARR01`, полные configs/source/input hashes,
все snapshots+RNG, train curves. Original источники/checkpoints не меняем.

| Run | PPO / новые D | Статус |
|---|---|---|
| ARR01 | 0 /90112 | Exit0 за753,82с, fixed_budget; native8192 prefix сохранён, suffix fake batches всех arms совпали |

## Изменения

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Новое matched исследование regularization | Добиться действующего information constraint, сравнить с простым input noise |

## Результаты common-budget

Macro fork ranking по старому finite target, среднее best/last dev panels.
Собственный continuous target даёт близкие числа; все исходные метрики
сохранены. Проценты не являются оценкой160 независимых episodes.

| D updates | Native | Instance noise | VDB | VDB KL |
|---|---:|---:|---:|---:|
| 128 | 66,88% | 67,50% | 24,38% | 0,178 |
| 512 | 61,25% | 62,19% | 37,50% | 0,053 |
| 1024 | 56,25% | 57,50% | 55,00% | 0,032 |
| 2048 | 48,13% | 48,75% | 53,75% | 0,020 |
| 4096 | 50,63% | 55,00% | 40,63% | 0,013 |
| 8192 | 50,00% | 46,88% | 44,38% | 0,481 |
| 16384 | 40,00% | 43,75% | 40,00% | 0,509 |
| 32768 | 33,13% | 45,00% | 50,63% | 0,518 |

При32768 VDB лучше двух длительно обученных контролей, но не лучше
раннего eligible native512. В отличие от AWR02 information constraint
теперь практически выполнен: последние три KL около0,5. Начальная
adaptive beta overshoot вызывает чрезмерное сжатие KL≈0,01 и почти
неразличимые mean scores; позднее система восстанавливает различение.
Ранние collapsed срезы не проходят прежний QA margin, и мы их не выбираем.
Это один вариант dual step/initialization, не отрицание VDB вообще.

## Выбор по ранее заданному dev rule

| Arm | Выбранный updates | Dev score (min двух target ranks) | Gain rank |
|---|---:|---:|---:|
| native | 512 | 61,25% | 83,33% |
| instance_noise | 512 | 62,19% | 87,88% |
| vdb | 32768 | 50,00% | 87,88% |

Лучший REG candidate —instance_noise512; выигрыш относительно native512
невелик, поэтому до physical update/test проверки его не объявляем
улучшением PPO. Более сложная сеть VDB на этом стенде пока не обоснована
результатами. D-only веса/optimizer/RNG всех срезов и summary с hashes
лежат в `runs/acceleration_reward_studies/ARR01`.
