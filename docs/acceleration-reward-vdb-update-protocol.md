# UPDATE-VDB-01: проверка VDB через реальный actor update

**ACC-REWARD-UPDATE-VDB-01 v1.0, 6 декабря2026.** База PPO-MUSCLE-1.0;
parents REG-01/UPDATE-01. Протокол до ARU02; actor/D исходники не меняем.

## Причина отдельного опыта

UPDATE-01 сравнивает лучший REG candidate по dev proxy, которым оказался
instance_noise512. Однако худший pair ranking VDB не доказывает худший
policy gradient. Поэтому eligible VDB32768 проверяем отдельно реальным
update, прежде чем исключить из финального выбора. Это не переоценка
UPDATE-01 test и не изменение его состоявшегося протокола.

## Единственный фактор / контроль

Источник actor reward —VDB32768 вместо лучшего простого candidate UPDATE-01.
Shared fixed data, MC estimator с константой, исходный critic и его native
targets, parent LR/k/optimizer/guard/shuffle16000,1 PPO round на parent
точно как UPDATE-01. Используем его3072 physically observed histories,
а не генерируем выгодный новый rollout. Ни actual error labels в D, ни
новых D updates. Старый простой control —его уже сохранённые policy weights
после того же update; их повторно не изменяем.

Dev: те же AWA01 snapshots/9301…9304, два parents, все значения до/после.
Новые updates≤160. Сохранить выбор лучшего между простым candidate и VDB
**до** открытия нового test. Score/ties —UPDATE-01 v1.0, не D-return.
VDB допускается к сравнению, поскольку REG-01 KL≈0,5 и QA пройден.

Новый test: отдельный episode q/v0 при seed9601,1024 commands, snapshots
до64/192/320/448/576/704/832/960. Mean+sampled seeds9701…9704. Сравнить
VDB, прежний выбранный простой candidate и historical MC control на этих
одинаковых состояниях. Все три weights фиксированы до открытия test.
Предыдущий test9401/9501…9504 остаётся исторической проверкой; не называем
его новым независимым test после выбора. Не менять выбор по новому test.

Граница для полного PPO та же: выбранный вариант улучшает mean/sample
macro cost≥2%,≥8/16 states,failures0. Это local gate, не успешный lower.
Если gate не пройден, долгий PPO не запускаем без нового обоснования.
Отдельная проверка критика нужна, если reward MC явно помогает.

## Ресурсы, запуск и журнал

Один CPU12/nice19/idle I/O/threads1, исходные contracts/weights сохраняем.
Entry point `scripts.study_acceleration_reward_vdb_updates`, artifacts
`runs/acceleration_reward_studies/ARU02`. Полные hashes/source snapshots,
MC labels, local optimizer/policy states и выбор до test сохраняются.

| Run | PPO /D | Статус |
|---|---|---|
| ARU02 | 160 /0 | Exit0 за92,35с; VDB проиграл по dev, выбор finite128 сохранён до нового test |

## Изменения

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Дополнительный реальный VDB update | Не подменять пользу policy gradient pairwise proxy |

## Результаты

| Reward / mode | Best dev | Last dev | Best новый test | Last новый test |
|---|---:|---:|---:|---:|
| VDB, mean | +1,92% | +0,67% | +1,67% | +2,22% |
| VDB, sampled | +1,75% | +0,80% | +1,44% | +2,47% |
| Finite128, mean | −2,77% | −3,27% | −2,77% | −3,43% |
| Finite128, sampled | −2,64% | −3,03% | −2,87% | −3,14% |

Plus означает ухудшение физической acceleration cost. VDB не только
хуже по proxy: его реальные weight updates ухудшают движение в большинстве
этих states. Target KL практически выполнен (0,518 при target0,5), так что
прежняя оговорка «constraint не активировался» здесь уже не объясняет всё.
Вывод ограничен выбранными LS/AMP+VDB, dual step, одной initialization и
этими policies; это не опровержение VDB literature.

Выбор остаётся finite128, сделан до test. На новой панели macro mean−3,10%,
sampled−3,00%,improved16/16,failures0. Gate пройден второй раз. Следующий
протокол проверяет V независимо, а не одновременно меняет D и критик.
