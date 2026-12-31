# KS-SINGLE-01 v1.1: пустой набор wrong-reference QA

16 декабря2026, до повторного preflight и до первого motor PPO update.
Наследуется [v1.0](kinematic-skills-single-protocol.md). Моторная постановка,
сети, инициализация, reward, default LR/noise, rollout/batch/epochs,
приёмка и бюджеты неизменны. Исторический CALM/D runtime не исправляется.

В native preflight v1.0 frozen lower oracle прошёл3/3 (q1,002мм/v2,346мм_с).
Однако в D QA42 окна одного эталона не дали ни одной пары с прежней
normalized history MSE>.05. Wrong accuracy/margin вычислялись по пустому
массиву→NaN; `ready=false` принципиально не могло измениться от дообучения.
При этом physical bootstrap pairs979, ranked1,0,margin0,598 уже проходили QA.
Попытка остановлена SIGINT до первого motor update: собран bootstrap1024,
принятых PPO0; последний logged D counter1536, реальное число перед interrupt
могло быть чуть больше. Артефакты и source snapshots сохранены в
`preflight_v1.0_undefined_wrong_QA/`. Не называть это motor plateau.

| Поле | v1.0 | v1.1 | Причина |
|---|---|---|---|
| Wrong QA при0 eligible pairs |NaN/вечный ready=false|`not_applicable`, accuracy/margin=null|Пустой набор не означает провал классификации|
| Wrong QA при≥1 eligible pair |Старые пороги|Без изменений|Не ослаблять проверку существующих пар|
| Остальной D QA |real≥.7,reward≥.65,bootstrap physical≥32/rank≥.6/margin≥.02|Без изменений|Сохранить применимые проверки|
| Motor PPO/данные/награда/приёмка |v1.0|Без изменений|Это исправление readiness observer, не новый motor фактор|

Обучение D использует прежний LS loss: positive native/fake policy;
wrong-code term уже добавлялся только при наличии distinct pairs. Это правило
не меняется. При пустом wrong QA score строится по применимым real/physical
отношениям, без NaN; отсутствие проверки явно отражается в log.
D остаётся только observer. Его QA не является доказательством naturalness
или успешного motor управления. Новый single runtime содержит локальный
override и version1.1/schema, старые источники/чекпоинты не изменены.
Добавляется behavioral regression для пустого wrong QA; ранее полный suite
дал415 passed/1 skipped и sandbox socket failure, isolated UDP повтор прошёл.
После этой локальной поправки повторить её regression и native preflight;
общий suite заново не расширять: production physics/reward не меняются.
Fresh preflight1.1 заново создаётся из seed0; это не скрытый resume/reset.
Main fresh run стартует только после exact next1024/PPO+D и oracle gate.
