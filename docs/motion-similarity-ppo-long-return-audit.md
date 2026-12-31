# MOTION-SIMILARITY-PPO-LONG-RETURN-01 v1.0

24 декабря 2026. Posthoc план до новых продолжений; основной MP02 не меняется.
Продолжение диагностики [позднего snapshot](motion-similarity-ppo-signal-last-audit.md).
Snapshot уже зафиксирован: family last139264 в `signal_audit_last/family_best.zip`
(имя файла унаследовано от первого audit, metadata однозначно задаёт last139264).

Вопрос: правильно ли поздний V предпочитает худшую краткосрочную команду
из-за более далёкого будущего? GAE инвертировал35/35 локальных сравнений,
но reward-only часть ранжировала их верно. По этому факту нельзя объявить
V неверным, не проверив длинный return: постоянная скорость ограничена
рабочим диапазоном стенда.

Берём заранее выбранный центральный train контекст1, fast_up,
тот же initial snapshot после5 mean warmup+10 mean действий; prefix1,
q offset−2σ/0/+2σ, v mean, seeds9001…9003 +100×context.
После первой команды та же stochastic Beta policy с common uniform draws.
Один offset не выбирается по величине обнаруженной инверсии.
Продолжаем **тот же код**1200×20мс=24с с gamma.99. Для этой evaluation
отключается только искусственный timeout45: scored_steps=1210 после
restore step15. Политика не получает часы; проверяем точное совпадение
первых30 переходов с прежними ветвями, включая rewards/действия/физику/V.
Физика, задержки, lower, пределы target mapping и physical failure прежние.
При physical failure начисляется обычный штраф и далее absorbing reward0;
rescue, clamp состояния или продление после physical failure отсутствуют.

Считаем фактический discounted S-return без terminal V; отдельно первые30
и продолжение, сравниваем с прежним bootstrapped return/GAE. Для пары
консервативная неопределённость остатка после1200 не более
`220*gamma^1200` (r_style≤1, единичный failure−10). Разности в пределах
bound не объявляются определённым порядком. Три coupled реализации —
не точное ожидание Qπ, но проверяют знак на фиксированных stochastic futures.

9 ветвей×1200 плюс3 zero replays×1200+15 preparation — максимум14415
новых evaluation решений,0 optimizer updates. Frozen hashes прежние.
Последний snapshot, протокол, код, uniform seeds и traces сохраняются ignored.
CPU12/nice19/threads1: audit делит **то же одно ядро** с основным trainer,
нагрузка на ноутбук не расширяется на ещё одно тяжёлое ядро. Main только
замедляется на ограниченное время; его counters/stopping не меняются.
Это проверка смысла bootstrap, не новый PPO learning protocol.
