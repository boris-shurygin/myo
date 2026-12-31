# KS-REWARD-AUDIT-01 v1.0: награда, GAE и обновление среднего уровня

Регистрация 16 декабря 2026 до запуска. База PPO-MUSCLE-1.0;
постановка и checkpoint contracts наследуются из
[DIRECT-01 v1.1](kinematic-skills-full-bank-protocol.md).
Это диагностика существующего обучения, не новая линия продолжения.
[Журнал и результаты](kinematic-skills-reward-audit-results.md).

## Вопрос и зафиксированные условия

Где теряется полезный сигнал: физическая награда, оценка будущего критиком
или изменение распределения PPO? Проверка восстановления целей из кода
этого не устанавливает. Нормировку кода пока не вводим.

Снимки: `runs/kinematic_skills/fullbank1/{best,last}.zip`, 204800/237568.
SHA256 соответственно
`daa43b46fe243818e7d80246582df12ba0dd41983942368836a2b21bf861327e` и
`6fab4bfdf086d77d8ab701c06accdff762ab534e648a26117d316586e959f3f7`.
Frozen lower MKR1, те же dataset12/4/4, физика1мс, transport40мс,
activation15/50мс, elastic muscle/tendon, lower5мс, middle20мс.
E42→2×128SiLU→sphere8, actor/critic26→2×128SiLU; D наблюдатель.
Входы, action mapping, память и маршруты градиентов не меняются.

Награда: `r=1−min(C50,25)−10*failure`,
`C50=.5*(qerror/5мм)^2+.5*(verror/50мм/с)^2`.
Независимая M10 использует скорость10мм/с. Их возможное расхождение
ранжирования не объявляется ошибкой реализации. PPO1024/128/10,
RMSprop(.99,eps1e−5), LR7.5e−6/k81 (унаследованный post_probe),
gamma.99/lambda.95, normalized V/advantage, exactKL.03, остальные
коэффициенты v1.1. Не сбрасываем оптимизатор, V или RNG.

## Пробы — до изменения весов

Для каждого снимка: три train удержания, starts0/90, fork offsets0/10/60.
Из идентичного полного состояния/FIFO исполняем60 middle шагов (1.2с).
Девять вариантов: mean; изменение q* на ±1мм или на q эталона на одном
шаге; те же три изменения на пяти шагах (100мс); проксирование q эталона
все60; проксирование q/v эталона все60. Остальные команды — текущая
mean policy. Не выходим за action bounds. Это **не PPO samples**.
Нативные mean traces должны точно воспроизводиться.

Сохраняем физические результаты, отдельные позиционные/скоростные costs,
clipping/failures, r и V. Проверяем G60, terminal bootstrap, A(lambda=.95)
и A(lambda=1), аналитическое разложение A на награду и V.
Для пар с mean считаем инверсии ΔG/ΔA; tie epsilon1e−6.
Первое влияние на ощущения и награду отделяем от первого влияния на V.

Дополнительно best, три удержания/start90/offset60: первая q*=mean±1мм
или mean, далее sampled policy, seeds9301…9308. Сравнение парных
G60 и A с оценкой разброса (95% paired t CI, df7). Это ограниченная
оценка условного действия при будущей текущей policy, не точное Q∞.
Терминальное V показываем отдельно; deterministic forks не выдаём за Qπ.

## Один настоящий раунд PPO на копии

Строго загружаем best с resume=True и собираем нативный1024 rollout.
Независимо проверяем r, timeout bootstrap, raw V и рекурсию GAE.
На тех же sampled actions измеряем log probability до/после обычного
моторного обновления (до80 minibatches; с E regularizer и KL guard).
Наблюдатель D здесь frozen: награду он не определяет.
Проверяем изменение вероятностей, средних команд и физического G на тех
же18 fork states. Отдельная строго загруженная копия выполняет нативный
`learn(1024)` вместе с D; policy hash и buffer должны совпасть с
инструментированным моторным обновлением. Основные файлы не перезаписываем.

Это фиксированный диагностический бюджет, не утверждение о плато.
Новые reward/LR/lambda/normalization варианты не обучаем.
Один seed/один PPO раунд не доказывают долговременную причину несходимости.

## Ресурсы, запуск и журнал

Один процесс CPU12/nice19/ionice3/Torch+BLAS1, headless/local.
Entry `scripts/audit_kinematic_skills_reward.py`, output
`runs/kinematic_skills_reward_audit/KSRA01`; source/config SHA до исполнения.
Generated traces/weights остаются ignored. Проверки: компактная algebra
regression, независимые reward/GAE пересчёты, exact native replay/update,
неизменность исходных файлов и frozen lower. Production physics/reward/
serialization не меняются. Фактические команды — в docs/validation.md.

| Версия | Изменение | До применения |
|---|---|---|
|1.0|Новая read-only диагностика и один нативный PPO раунд на копии|KSRA01|
