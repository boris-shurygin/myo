# MOTION-SIMILARITY-PPO-SIGNAL-LAST-01 v1.0

24 декабря 2026. Дополнительный posthoc frozen-аудит до новых ветвлений.
Метод полностью наследует [SIGNAL-AUDIT-01 v1.0](motion-similarity-ppo-signal-audit.md).
Меняется только исследуемый snapshot: вместо family best32768 берём
последний доступный согласованный family last MP02 после второго probe
(не ранее131072). Zip и sidecar атомарно согласуются SHA до расчётов.
Checkpoint не выбирается по величине обнаруженных инверсий.

Вопрос: сохраняется ли локальный правильный порядок S-return/GAE в более
поздней деградировавшей политике? Те же3 train контекста fast_up,
±2σ по q-команде, prefix1/4, Beta future через common inverse-CDF draws,
seeds9001…9003 +100×context, остальные условия/пороги прежние.
Максимум2205 evaluation решений с preparation и zero replays,
0 PPO/D/S updates; основной MP02 неизменен. Короткий CPU13/nice19/threads1.

Сравнение с ранним best диагностическое: изменились actor и critic,
поэтому разница не является изолированным эффектом обучения critic.
Результат не используется для выбора best, изменения stopping или reward.
Исполняемый вариант исходного audit script, его SHA, snapshot и outputs
сохраняются в ignored MP02. Старый audit и его протокол не переписываются.
