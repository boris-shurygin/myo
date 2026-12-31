# MOTION-SIMILARITY-PPO-SIGNAL-AUDIT-01 v1.0

24 декабря 2026. Posthoc диагностическое приложение к
[MOTION-SIMILARITY-PPO-01 v1.1](motion-similarity-ppo-protocol.md).
Зарегистрировано до контрфактических ветвей. Основной MP02 не меняется;
это не новый learning factor, не продолжение fitting и не выбор policy.

Вопрос: получает ли физически более точная поправка fast_up лучший
фиксированный S-return и лучший GAE? Проверяем frozen family best,
выбранный основной панелью. Перед расчётом zip/metadata копируются
в отдельный ignored audit; исходные веса и counters не меняются.

Старт: три прежних train контекста, skill fast_up; rest reset,
5 mean warmup +10 mean решений. Из полного физического snapshot step15
сравниваем q action offsets −2σ/0/+2σ (σ Beta из текущей frozen policy),
v action остаётся mean. Forced prefix1 — основная проверка одного
действия; prefix4 — вторичная проверка последовательности80мс.
После prefix идёт та же stochastic Beta policy до прежнего timeout45.
Для сравниваемых ветвей общие uniform draws: seeds9001…9003 +100×context;
Beta inverse CDF сохраняет закон policy и связывает случайность ветвей.
Это оценка сигналов на отдельных реализациях, не точное вычисление Qπ.
Во время forced prefix команда = текущая mean + фиксированный offset,
clipped только к declared action bounds; clipping отдельно записывается.
Никакие такие команды не используются для PPO update.

Показатели: vRMSE относительно12мм/с на оставшемся интервале;
сумма gamma^t reward, та же сумма с terminal bootstrap V;
GAE(lambda=.95,gamma=.99) из записанных V(s),r,V(next).
Для prefix4 GAE не является оценкой только первой изменённой команды:
сравнивается целая принудительная последовательность.
Сравниваем nonzero offset с собственной zero ветвью того же context/
prefix/seed. «Лучше/хуже физически» определяется измеренной vRMSE,
различия <0,02мм/с пропускаем. Сравнение return/GAE tolerance1e−4.
Показываем correct/inverted/flat, не выбираем только наглядные примеры.
Максимум54 ветви×30=1620 решений,18 zero replays×30=540 и45
подготовительных решений: всего2205 новых evaluation переходов,
0 PPO/S/D updates, source/parent/config SHA и все результаты сохраняются.

Проверки: равенство исходного snapshot/RNG, zero-prefix replay,
неизменность lower/reward/policy, отсутствие нарушений рабочей области.
Один короткий headless audit CPU13/nice19/threads1 рядом с основным CPU12.
Результат не доказывает причину всего плато и не меняет success/stop MP02.
