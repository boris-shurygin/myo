# FIVE-HOLD-CREDIT-01 v1.0

21 декабря2026, до запуска. Подопыт к
[FIVE-HOLD-REWARD-AUDIT-01](five-hold-reward-audit-protocol.md), база
PPO-MUSCLE-1.0. [Общий журнал](five-hold-reward-audit-results.md).
Веса K5S01/last, E/D/lower, физика, нормировки, gamma0,99/lambda0,95 прежние.
PPO/D optimizer updates0; это не изменение протокола обучения.

## Вопрос и единственный фактор

Sustained +0,2мм q* улучшает удержание на наиболее дрейфующих состояниях,
а D иTD-lambda это различают. Но замечается ли **одна**20-мс команда на фоне
штатного независимого исследования? Меняется только первая q-команда,
остальные действия выдаёт таже frozen policy среальными обновлёнными входами.

Три исходных состояния после15 штатных mean команд hold: train0/train1/dev0.
На первом шаге policy mean без/с q*+0,2мм;v* прежняя. После него29 шагов
policy sampling из её реальной Beta при k81 (последняя стадия K5S01).
16 парных seeds901…916. Для каждой пары одинаковые U(0,1) накаждый будущий
шаг/канал; actual Beta sample черезinverseCDF сalpha/beta текущего состояния.
Это сохраняет штатное условное распределение исогласованные случайные числа;
параметры Beta меняются причинно вслед задвижением. Sampling не называется
Torch bitwise replay,нет PPO updates илиlog-prob подмены.

Всего3×16×2×30=2880 middle переходов,плюс3 префикса15. Не менять физическую
активацию/FIFO,не повторять поправку после первого шага. Clips/failures считать.
Нулевая mean ветвь изосновного аудита уже exact replay;новые stochastic
исполнения имеют другие seeds ислужат отдельной парной диагностикой.

## Метрики и остановка

По каждой паре: Δdiscounted finite D return, Δfrozen TD-lambda A0,
Δvelocity MSE ивременной профиль изменения reward/velocity. Конечный
bootstrap не приравнивать чистой награде; V(s0) уобеих ветвей одинаков.
Выдать paired mean/SE и95% t-интервал(df15),показать dispersion исходногоA0
иотношение mean effect/std(A0) какdescriptive scale,не доказанную sample complexity.
Точностьчисел черезindependent return/GAE recursion;one-factor/пары/seeds/hash
зафиксированы до исполнения.0updates,никаких grid searches поδ/horizon/seed.
Остановка после96 ветвей,даже если эффектне найден. Недостаток статистической
силы не объявлять отсутствием эффекта. ОдинCPU12/nice19/threads1,
результатыignored runs/five_hold_audit/CREDIT01,source/protocol/parent SHA.
