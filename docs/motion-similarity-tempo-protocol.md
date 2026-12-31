# MOTION-SIMILARITY-TEMPO-01 v1.0

28 декабря2026. Зарегистрирован до fitting. База организации —
[PPO-MUSCLE-1.0](training-protocol.md), S-only настройки наследуются из
[MOTION-SIMILARITY-RANKING-01 v1.0](motion-similarity-ranking-protocol.md).
[Журнал и результаты](motion-similarity-tempo-results.md).

## Вопрос и единственный фактор

Улучшают ли дополнительные контролируемые отношения ошибок темпа
ранжирование S на отложенных retiming-примерах и физических исполнениях?
Matched fresh seed0/1: `control` — прежний family loss; `tempo` — тот же
loss плюс1×ordinal tempo loss. Семейные batches/initial weights/Adam/
reconstruction идентичны; temporal batches общие, control не получает
от них градиента. Прежняя MS01 и её weights остаются историческим контролем.
Новых clocks, фаз, архитектур, нормировок, PPO и физических rollout нет.

## Данные и разметка

Пять прежних навыков0/±5/±12мм/с, физический банкK5T01 неизменен.
S по-прежнему получает два newest-first окна16×q/v за300мс, q offset
вычитается, масштабы5мм/10мм·с⁻¹, без времени начала задания/skill ID.
Actor/critic/E/lower не обучаются и их входы не меняются.

Прежние family batches:390 train/260 dev физических окон из15/10
эпизодов. Дополнительные пары строятся только для4 движущихся навыков.
Все варианты физического эпизода остаются в исходном train либоdev.

- Train coefficients:0,4/0,6/0,8/1/1,2/1,4/1,6/1,8.
- Dev coefficients:0,5/0,7/0,9/1/1,1/1,3/1,5/1,7/1,9.
- Физические train endpoints:0,66/0,72/0,78/0,84/0,90с;
  dev:0,65/0,73/0,81/0,89с. Reference и retiming заканчиваются в одном
  исходном моменте. Все необходимые исходные точки внутри записи0,02…0,90с.
- Между исходными q/v снимками используется CubicHermiteSpline с v
  как производной q. При retiming: q_k(t)=q(T+k*t), v_k(t)=k*v(T+k*t),
  t∈[−0,3;0], а reference соответствуетk1. q/v изменяются согласованно.
  Это кинематическая конструкция; достижимость нового движения не утверждается.
- Ошибка e_k — RMSE(v_k−v_reference)/max(RMS(v_reference),1мм/с).
  Порядок задаётся **измеренной ошибкой**, не одним толькоk: фрагмент может
  включать разгон. Пары с разницейe<0,05 пропускаются. На произвольные
  движения разных источников этот порядок не переносится автоматически.
- Дополнительно train-only идеальные постоянные окна четырёх исходных
  скоростей с теми же train coefficients; здесьe=|k−1|. Это не новые навыки.
  Tempo batch128:64 физических и64 идеальных пары, с повторением.
  Dev tempo metric только на других физических исходных эпизодах.
- Hold не получает отрицательных retiming labels: его темп не определён.
  Его прежние family/reconstruction terms сохраняются.

## Сеть, loss и обучение

Неизменная S:32→128SiLU→128SiLU→unit16, decoder16→64SiLU→32.
S=1−||f(h)−f(r)||²/4, не вероятность. Fresh веса и Adam states для каждой
matched пары; seeds0/1. Family loss и reconstruction0,1 точно MS01.

Дополнительный term:
`L_tempo=mean(relu(0.1*min(e_bad−e_good,1)+d_good−d_bad))`.
Margin зависит от разницы ошибок и не требует одинакового большого шага
между всеми соседними уровнями ограниченной шкалы. Это выбранная разметка,
не автоматически установленная универсальная мера естественности.

Adam3e−4, batch128, betas0,9/0,999, eps1e−8, weight_decay0, grad clip5.
Расписания LR/k PPO неприменимы. Family sampler4103+seed, отдельный tempo
sampler8103+seed; оба RNG сохраняются. Control на данном family batch обязан
дать тот же update, что исходный S.update. Train indices одинаковы в arms.

## Остановка и выбор

Максимум32768 updates на arm, минимум8192; evaluation каждые1024,
включая initial и final. Общий dev показатель **M=family_hinge+tempo_hinge**
применяется к обеим arms. Best — минимальныйM, при равенстве ранний.
Так новый критерий проверяет и отношения внутри темпа, а не только пять
identity. Это намеренное изменение общего критерия относительно MS01,
одинаковое для control и treatment; исторические best не matched выбор.

Значимый прогресс: M меньше последнего значимого рекорда наmax(0,5%,1e−4).
Шесть пустых evaluation после минимума — plateau arm. Matched пара
останавливается только когда обе arms на плато или общий cap; бюджеты arms
совпадают. Вторая seed пара идёт последовательно. Счётчики при resume
сохраняются. Причины:paired_dev_plateau/comparison_budget/numerical_failure.

## Независимая оценка и допустимые выводы

После выбора best/last: известные60/400 аналитические tempo probes,
согласованные dense speed curves, реальные MD01 окна и старые FD02
физические deviations. Они не используются при выборе checkpoint.
Показываем order и величину контраста отдельно; initial/control/tempo,
best/last, оба seed. Известные probes — диагностический, не слепой test.

Prospective gate: dev tempo правильных пар≥95%, family relations≥90%,
own-top1≥95% в каждой identity; synthetic tempo inversions не больше control;
на FD02 ни одна семья не теряет более10п.п. correct относительно matched
control. Это gate перспективности S, не успех PPO или перенос на тело.
PPO не запускается автоматически, замена S вMD01 не разрешена этим протоколом.

## Проверки и ресурсы

Preflight: disjoint физические source episodes; q/v consistency и масштаб
скорости при retiming; ошибка конкретной пары8,4/16,8 для цели12;
градиент ordinal term; control update совпадает сMS01 на том же batch;
exact next update/optimizer/RNG после save/reload; matched initial weights.
Preflight weights не входят в main. Full pytest для нового loss/checkpoint
контракта; новых тестовых модулей не требуется.

Один CPU12,nice19,ionice idle,Torch/BLAS threads1, локальный Python3.12.
Generated outputs ignored `runs/motion_similarity_tempo/{preflight,MT01}`.
Source/protocol/data SHA и развёрнутый config сохраняются до fitting.
Runner: `python3 -m scripts.study_motion_similarity_tempo --mode preflight/main`.

| Run | Версия | Начало | Статус при регистрации |
|---|---|---|---|
|preflight|1.0|fresh temporary seed0|Не запущен|
|MT01/seed0|1.0|fresh matched control/tempo|Не запущен|
|MT01/seed1|1.0|fresh matched control/tempo|Не запущен|

v1.0: новый S-only опыт. Временная память/часы обсуждаются отдельно и не
включаются в этот causal comparison. Изменения этого протокола — новая
версия до затронутого запуска; неудачные попытки сохраняются в журнале.
