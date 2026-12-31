# SKILL-KINEMATIC-DIRECT-01 v1.1: продолжение с полным мониторингом

Регистрация 15 декабря 2026 до запуска. База PPO-MUSCLE-1.0;
наследуется [DIRECT-01 v1.0](kinematic-skills-direct-protocol.md) целиком,
кроме явно перечисленных полей. [Журнал и результат](kinematic-skills-full-bank-results.md).
Статус этой неизменяемой регистрации: подготовка.

## Вопрос и фактор

Достаточно ли продолжить ту же линию, контролируя весь train+validation банк,
чтобы освоить репертуар? В v1.0 остановка dev8/8 произошла при train0/24.
Исследуем **протокол мониторинга и продолжение после преждевременного успеха**,
не новую архитектуру, награду, данные, LR или шум. Это последовательное
продолжение, не fresh matched A/B; дополнительный опыт нельзя отделить от
нового правила остановки по одному сравнению финалов.

## Фиксированный parent и сохранение состояния

Parent — последний, а не выбранный по test checkpoint v1.0:
`runs/kinematic_skills/direct1/last.zip`, 204800 middle / 819200 lower решений.
Zip SHA `201d43c4aed56880c2a51298098becc7d49a030e0afe478ecb7689a9f1596ac2`;
policy SHA `1f6073aaefa57c28cabee97b2cd6cf95aaf7718f82131b21b960c96fdebb530b`;
D SHA `2ba9b2bfce96316e43b3fae356fe8295135d7b9e75353aa6fcf2443d19630cfe`.
В нём 15375 accepted / 12 rejected PPO и 2232 D updates.

Сохраняются веса E/actor/critic/D, RMSprop/Adam states, value normalization,
RNG, sampler, физический state/FIFO/history, `_last_obs`, все накопленные
счётчики и прошедшие фазы. Это не новый seed и не cold start.
Lower — прежний frozen MKR1, SHA и gates как в v1.0.
Стадия остаётся post_probe со start147456, LR7,5e−6/k81; probe уже использована,
новая не выдаётся. Не делаем discovery заново и не повышаем LR.

## Изменение мониторинга

| Поле | v1.0 | v1.1 | Основание |
|---|---|---|---|
| Controls каждые8192 | dev8 | train24+dev8 | Учебный репертуар обязан входить в контроль |
| M / failures / best | macro dev8 | macro32, каждый случай вес1/32 | Та же физическая метрика, полное покрытие |
| Success | dev8/8 дважды | train24/24+dev8/8 дважды | Исключить успех только в центральной области |
| Plateau | 2% M dev, patience4 | 2% M32, patience4 | Новый агрегат с прежним правилом |

M и pass каждого случая **не меняются**: qRMSE≤5мм, vRMSE≤10мм/с,
без failure; для размаха≥5мм gain0,5…1,5, correlation≥0,5.
M=.5*mean((qerror/.005)^2)+.5*mean((verror/.01)^2), прежняя failure penalty.
Reward по-прежнему scale5мм/50мм/с, cost clip25 и failure−10.
D — прежний обучаемый наблюдатель с унаследованными readiness gates/caps.

Смена измеряемой величины требует явной границы: перед первым новым PPO
оценить parent на32 случаях. Сохранить исходный monitor и всю старую study
в `ancestor_study`, добавить событие `monitor_scope_revision` на204800.
Для **нового** M32 anchor=начальная M32, stale=0, confirmations=0;
два старых dev success не считаются успехом32. Phase/phase_start и история
probe не сбрасываются. Это однократное перебазирование метрики, не маскировка
старого plateau. На обычном resume эти поля повторно не обнуляются.
Начальный parent участвует в выборе best новой ветви. Ранние checkpoints
v1.0 не переоцениваются задним числом: их старый best/history сохранены;
новый best относится к продолжению с204800. Rank: failures, M32, earliest tie.

Motor cap остаётся отключённым, как v1.0. Stop: новый success / motor_plateau /
D gate/budget / numerical / interrupted. В текущем post_probe четыре controls
без совокупного улучшения≥2% остановят продолжение; это не автоматическое
расширение patience. Все steps и elapsed показывать накопленно и новыми.

## Неизменные постановка и обучение

Все параметры [v1.0](kinematic-skills-direct-protocol.md) остаются: native
12/4/4 clips, starts0…90, 2,4с, те же train sampling/начальные snapshots;
1кг/80Н, physics1мс, transport40мс, activation15/50мс, compliant muscle/tendon;
middle20мс→absolute q*/v*, lower5мс→excitation. E42→2×128SiLU→sphere8,
actor/critic26→2×128SiLU, D40→2×128SiLU; gradient routing прежний.
PPO1024/128/10, RMSprop(.99,eps1e−5), gamma.99/GAE.95, clip.2,
entropy.001/vf.5/gradnorm.5, exactKL.03 rollback, normalized V/advantage,
raw V GAE. Whole-rollout KL backoff /2 floor1e−7. D LS±1, Adam3e−4,
прежние R1/L2/replay, quality gates и суммарные counters/budgets.
Полные inherited contract/source hashes сохраняются; новые runtime/runner/
протокол имеют отдельный strict schema и добавленные source hashes.

## Запуск, проверка и ресурсы

Run `runs/kinematic_skills/fullbank1`, entry point
`scripts/train_vertical_kinematic_skills_full_bank.py`; обычный resume —
`--resume runs/kinematic_skills/fullbank1/last.zip`.
До запуска: unit regression для ложного dev success, веса случаев/selection,
сохранения состояния/следующего PPO update после смены schema. Native initial
train/dev traces должны совпасть с финальными parent traces; verify hashes.
Проверить реальную конфигурацию, strict source contracts и first-rollout
continuation без сброса bootstrap/счётчиков. Full pytest для serialization.

Final best/last: train24/dev8/test8 mean, sampled dev/test seeds801…816.
Test не управляет монитором или выбором модели; знакомый банк не является
новым holdout. В отчёте отделить освоение32, generalization/test и noisy.
Показать M и pass по каждому split/family, общую динамику, KL и D updates,
команды q*/v* на удержаниях, неизменность frozen lower. Exact native replay.
Все eval сохраняют training RNG/состояние; no future outcomes in inputs.

Один тяжёлый процесс, CPU12/nice19/ionice3/Torch+BLAS1, headless/local.
Краткая проверка CPU13 допустима; generated weights/data остаются ignored.
Без cloud, новых масс/эталонов/наград, экономичности и контроллера целей.

## Журнал изменений

| Версия | Изменение | До применения |
|---|---|---|
|1.1|На204800 controls/selection/success/plateau dev8→macro train+dev32; продолжение последнего checkpoint с явной миграцией monitor|Первый новый rollout, fullbank1|
