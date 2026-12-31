# FIVE-SKILLS-CONTINUATION-01 v1.0

21 декабря 2026. Основа **PPO-MUSCLE-1.0** и
[KS-FIVE-REFERENCE-START-01 v1.1](five-reference-start-protocol.md).
Статус: зарегистрирован до запуска. [Журнал и результат](five-skills-continuation-results.md).

## Вопрос и границы

Поможет ли продолжение с учётом прогресса отдельных навыков и полными циклами
«широкая проба → узкое закрепление» улучшить средний контроллер?
Это **совместный вариант протокола остановки, шума и выбора best**, не
изолированное доказательство эффекта одного коэффициента. Исторический
контроль K5S01 завершён; matched контроль старого правила не запускаем.

Родитель: `runs/five_skills/K5S01/main/last.zip`, 188416 переходов.
Строгий native loader восстанавливает E/actor/critic/D, оба optimizer,
value statistics, replay, физику, очереди, shuffled deck и все RNG.
Не используем копию одиночного аудита UPDATE01. Родитель неизменен.
Архивируем прежние study/monitor/best/events; новая версия начинает явно
обозначенную стадию продолжения, не выдаёт её за обычный resume старого stop.
Суммарные моторные/PPO/D counters и elapsed сохраняются.

## Без изменений

Физика 1 кг, 2×80 Н; physics1 мс/lower5 мс/middle20 мс; transport40 мс,
activation15/50 мс, independent series elasticity, fatigue off.
Frozen lower actor2×32SiLU, identity и data/motion hashes — как K5S01.
Пять кодов hold/up/down/fast_up/fast_down, speeds0/±5/±12 мм/с; canonical
M42 постоянен для навыка. E42→2×128SiLU→unit8; actor/critic2×128SiLU.
State18 прежний (ощущения и три absolute q*/v*); относительное q* mapping
±10 мм и прежнее v* mapping. Смесь 50% rest /50% reference эпизодов,
rest5 warmup+40 scored, reference0+25. Нет внешней фазы и подсказок скорости.

Награда только conditional D: history16×q/v (300 мс), scales[.05,.1],
LS±1, AMP max(0,1−.25(D−1)^2), R1=.005, Adam3e−4, прежние QA/replay.
PPO RMSprop, rollout1024/minibatch128/epochs10, gamma.99/lambda.95,
clip.2/entropy.001/vf.5/gradnorm.5, advantage/value normalization,
exact Beta KL .03; whole-rollout rejection→LR/2 floor1e−7.
LR ceiling7.5e−6, без повышения. Сеть и D продолжают обучаться как раньше.

Основная панель прежняя: rest train15+dev10, evaluate8192; M каждого случая:
mean((v−v_skill)/.005)^2 + hold(drift/.003)^2 +100failure.
Success thresholds прежние: vRMSE≤3 мм/с (fast≤4), gain.5…1.5/sign;
hold span/drift≤3 мм, failures0. **Короткий hold pass не означает отсутствия
дрейфа или длительной стабилизации**. Приёмку не ужесточаем и не ослабляем.
Test10 и noisy seeds801…816×10 — только после выбора best/last.

## Изменения протокола (зафиксированы до первого rollout)

| Поле | Ранее | Здесь / гипотеза |
|---|---|---|
| Начало продолжения | Stop после k81 probe | Первое узкое закрепление k729, минимум32768 новых переходов |
| Прогресс | Только aggregate M −2% | Aggregate −2% **или** семейство −max(2% его anchor, .002 M) **или** впервые прошедший основной случай |
| Почти нулевые ошибки | Только относительный порог | Абсолютный floor .002 M для family; исключает бесконечные микрорекорды |
| Сохранение | Общий M мог скрыть потерю pass | Прогресс засчитывается только без failure и без потери любого из22 родительских passed случаев |
| Probe | k81×8192, затем stop при отсутствии2% | k81×8192 **всегда** сменяется k729 закреплением; проба сама не объявляет plateau |
| Закрепление | После успешной пробы оставалось k81 | k729 минимум32768, далее до4 eval подряд без значимого прогресса |
| Stop plateau | Один probe | Два подряд полных probe+consolidation цикла без значимого narrow прогресса |
| Best | [failures,M] | [failures,lost_parent_passes,−successes,M], earliest tie |

Anchor aggregate и5 family инициализируются текущей родительской основной
панелью; старые monitor anchors остаются в архиве. Прогресс накопительный:
anchor сдвигается только при достижении своего порога; records не сбрасываются
при смене фазы/цикла/resume. Family M — среднее5 случаев; error улучшения
другого family нельзя отменить общей ошибкой. Новое прохождение учитывается
один раз за всю линию продолжения, не при каждом повторном освоении.
В широких пробах метрики журналируются, но progress anchors/stale не меняются:
проверяем закреплённый результат на narrow стадии. Успех25/25 два контроля
подряд допускает досрочное завершение на любой стадии.

Первая narrow стадия при плато начинает первый цикл. В каждом цикле narrow
progress сбрасывает счётчик безуспешных циклов; их отсутствие увеличивает его.
Не делаем отката weights/RNG или подмены действий. Сравнение mean-команд не
зависит от текущего sampling k напрямую, но зависит от обученных весов.

Прежние глобальные cap: motor1048576 (остаток860160), D1048576
(сохранённый disc_updates учитывается), native D recovery131072/fit,
minimum32768/patience6, QA не ослабляется. Исчерпание cap ≠ plateau.

## Воспроизводимость, проверка и план

Run `K5C01/main`, продолжение вышеописанного parent; отдельно
`K5C01/preflight` для проверки следующего1024 native PPO+D после сохранения.
Сначала компактные регрессии: индивидуальный прогресс при aggregate<2%,
защита от микрорекордов/потери pass, обязательное narrow после probe,
два полных failed cycles и сериализация monitor. Затем native exact resume.

Entry: `python3 -m scripts.train_five_skills_continuation`.
В protocol.json до обучения: resolved config, parent SHA/contract/counters,
архив старого study, protocol/source SHA и версии среды. Native контракт
предыдущего runtime не переписываем; continuation identity дополнительно
проверяется runner на resume. Source/protocol snapshots сохраняются в run.
Финально strict reload best/last, physical/reward verification и графики.
Один heavy процесс CPU12/nice19/ionice idle/threads1. Generated files ignored.
Действительные команды и результаты — docs/validation.md.

## Журнал версий

| Версия | Изменение | Применение |
|---|---|---|
| 1.0 | Новый согласованный пакет stopping/noise/selection, изложен выше | До K5C01/preflight/main |
