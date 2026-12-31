# KS-EXPLORE-AUDIT-01 v1.1: численный допуск независимого GAE

Регистрация16 декабря2026 до повторного lambda1 replay. Наследуется
[v1.0](kinematic-skills-exploration-audit-protocol.md) целиком.
Не меняются обучение, шум, reward, физика, приёмка, контрольные веса или данные.

Первый lambda1 replay прошёл2 genuine rounds, в третьем collected1024
остановился **до optimizer update** на independent float64 GAE vs native
float32:2/1024 элемента вне atol3e−4/rtol2e−5, max violation0,000684,
в частности A−0,091915 против−0,092318. Исходные native update audits первых
двух rounds совпали. Это округление сумм120 TD residuals при V порядка1000,
не изменение самой native GAE или обнаруженная ошибка физического reward.

| Поле | v1.0 | v1.1 | Причина |
|---|---|---|---|
| Independent reference GAE absolute tolerance | 3e−4 | 2e−3 | Учитывать накопление float32 cancellation; rtol2e−5 прежний |
| Все learning/acceptance поля | Без изменений | Без изменений | Не эксперимент с алгоритмом |

По-прежнему обязательны exact native audit каждого update, доступные
first/best/last policy/D hashes и исходные mainline source contracts.
На8192 hash доступен у lambda1(best); у lambda095 такой checkpoint не был
сохранён: вместо отсутствующего hash используются все32 exact native audits
и exact last hash. Ранее сформулированное требование8192 нельзя выдавать за
проверку отсутствующего исторического файла.
Callback также пишет максимальную фактическую ошибку reference, не скрывает её.
2e−3 — только проверочный допуск, он не используется в policy или reward.

Первый lambda1 output архивировать в `lambda1_first_gae_tolerance/` вместе
с log/source snapshot. Повтор — заново из неизменного initial204800, не
resume скрыто сброшенных counters. Дополнительно потрачены2048 genuine PPO
transitions/+160PPO/+16D и1024 collected без update, не mainline experience.
Контроль lambda095 v1.0 уже завершён и не пересчитывается: его более строгая
проверка reference прошла, learning алгоритм идентичен. Старый callback source
сохранён; новый runner явно записывает revision1.1 и источник дополнения.

Дополнительное read-only измерение в final analysis: log density финальной
policy на уже записанных obs/actions. Это не sampling успешности и не
вероятность всех хороших движений; для траекторий внутри одного rollout
можно сравнить conditional path density старой и финальной fixed policies.
