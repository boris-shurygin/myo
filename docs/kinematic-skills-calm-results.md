# CALM над малым q/v мышечным регулятором

[Протокол SKILL-KINEMATIC-CALM-01 v1.2](kinematic-skills-calm-protocol.md),15 декабря2026.
**15 декабря2026 KSC1 v1.2 завершён по плато. Полный репертуар не освоен.**
Финальные mean/sampled панели best/last и независимые проверки завершены.
Новый нижний MKR1 прошёл gates; его фактический стык проверен на полном банке.
Нижний пригоден для выбранного банка; готового среднего контроллера навыков пока нет.

## Состояние нижнего уровня

| Lower | Best train/dev/test | Transfer gate | Stop |
|---|---|---|---|
|MKP1, absolute q*/v*|16/24,4/8,6/8|25/40|Motor plateau589824|
|MKE1, target−actual,reward speed10|19/24,7/8,6/8|32/40|Motor plateau557056|
|**MKR1,target−actual,reward speed50**|**24/24,8/8,8/8**|**40/40**|**Success229376**|

[Итог награды](muscle-kinematic-reward-results.md). Один reward-only фактор
разрешил освоить прежний выбранный банк. Прежние неуспешные lower не удалены.
Нижний по-прежнему2×32SiLU,full40/control5мс,никакого instant torque/PD.

## Что реализовано и проверено

Отдельные runtime/runner с action2 q*/v*, state18+reference42, actor/critic
input26. Нет fiber-goals в действиях. Production runner проверяет завершённый
lower gate/его SHA до создания обучаемых сетей. Строгий lower loader/runtime
выбирается по schema, включая новый reward50; внешний causal q/v API прежний.
Нижние weights frozen и исполняют mean4×5мс с прежними transport/activation.

Актуальная проверка `tests/test_vertical_kinematic_skills.py`: **5 passed**,4,28с.
Exact feedback4×5мс для трёх lower formats, причинность reference,
E actor-only gradients, shape60/2/26, неизменность frozen lower,
следующий PPO+реальный Adam(D) update и физическое состояние после strict resume.
Прямой state+code→q*/v* inference совпал с полным actor.

`scripts/audit_kinematic_servo_bridge.py`: native goals, все40 CALM starts0/90,
120границ20мс на каждый. **40/40**,4800 boundary physical states и raw history
точно совпали с отдельным reward50 lower. Policy SHA неизменен; никаких PPO
или D updates. Это actual native interface audit, не только toy fixture.

Выбранный checkpoint: `runs/muscle_kinematic/speed50/best.zip`,identity в
протоколе/metadata и `runs/muscle_kinematic/speed50/bridge_audit.json`.

D readiness/physical reward QA в маленьком fixture mocked: он не содержит
разных плохих движений. Проверен запрет обходить physical QA только за счёт
wrong-code QA. Настоящая native reward QA остаётся обязательной перед PPO;
Фактические native проверки и результаты KSC1 приведены ниже.
Третий контроллер целей не обучался.

## Журнал KSC1

Запуск с нуля, без изменения зарегистрированного протокола v1.2.
Артефакты: `runs/kinematic_skills/calm1`, stdout:
`runs/kinematic_skills_calm_main.log`. Исходники и протокол сохраняются runner
до первого rollout; нижние веса неизменны. Команда:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -u scripts/train_vertical_kinematic_skills.py \
  > runs/kinematic_skills_calm_main.log 2>&1
```

Начальная validation:0/8, без физических срывов; qRMSE14,92мм,
vRMSE25,86мм/с, M8,4857. Это исходная случайная middle policy до обучения.

Bootstrap:1024 middle transitions, без PPO; D прошёл оба QA за128 updates.
Физических пар977, native reward выше в96,11%, средняя margin0,11960.
Wrong-code accuracy0,814, real accuracy1,0, real reward0,803.
На32768 решений: M6,8314, q13,60мм/v23,33мм/с,0/8; без срывов.
Расписание автоматически перешло к consolidation LR3e−5/k81.
Это промежуточный срез, не итог обучения.

## Завершение PPO

Остановка `motor_plateau`:139264 middle решений20мс,557056 lower решений5мс,
23,52мин обновлений/регулярной оценки на одном CPU12. D1912 updates,
PPO9680 accepted/24 KL rejected; whole-rollout LR backoff не возникал.
Нижняя policy SHA не изменилась. Все зарегистрированные стадии сохранены:
32768→consolidation,65536→acquisition,98304→refinement,131072→probe.
Проба8192/k81 не улучшила M на необходимые2%; остановка не по моторному бюджету.

| Срез | M validation | qRMSE,мм | vRMSE,мм/с | Pass |
|---|---:|---:|---:|---:|
|Initial0|8,4857|14,921|25,857|0/8|
|Discovery32768|6,8314|13,597|23,328|0/8|
|Consolidation65536|6,6503|13,495|22,867|0/8|
|**Best98304**|**6,5995**|**13,481**|**22,707**|**0/8**|
|Refinement131072|6,6179|13,476|22,776|0/8|
|Last139264|6,6599|13,509|22,919|0/8|

Во всех регулярных validation controls failures0. M best лучше initial на22,23%,
но это не освоенный репертуар. У best не прошли ни hold, ни transfer, ни sine,
ни asymmetric. Фактические задания middle плохо соответствуют эталонам:
например, при native hold около−9мм среднее q* остаётся около+9мм.

Поле `reward_mean` в PPO audit относится к rollout buffer: в нём есть timeout
value bootstrap; оно не является чистой средней наградой D и может превышать1.
Для графика берём только raw `style_reward` из physical evaluation traces.
На validation этот raw D reward **снизился**0,7446→0,6132(best)/0,5952(last).
Значения разных обученных D не образуют фиксированную внешнюю шкалу качества.
Рост train critic explained variance почти до1 и wrong-code QA до≈1 не
заменяет physical tracking. Причина отсутствия освоения пока не установлена.

## Финальная оценка best

| Набор | Pass | qRMSE,мм | vRMSE,мм/с |
|---|---:|---:|---:|
|Train mean|4/24|13,854|20,865|
|Validation mean|0/8|13,481|22,707|
|Test mean|2/8|6,455|10,266|
|Validation sampled,16 seeds|0/128|13,660|22,712|
|Test sampled,16 seeds|32/128|6,399|10,321|

Best выбран только по validation, не по test. Успешны train_hold_2 с обоими
стартами и поздние start90 train_sine_1/train_asymmetric_1; test — только
test_hold_4 с обоими стартами. Все эти случаи находятся в положительной части
диапазона (среднее reference q примерно+9…+18мм). Native hold−18/−9/0мм
не освоены: среднее actual q у best остаётся примерно+8…+10мм.
Это не небольшое превышение приёмочного порога и не только ошибка фазы.

Для сравнения границ задачи: тот же frozen lower при непосредственной подаче
native q*/v* ранее прошёл40/40 и побайтный bridge replay. Следовательно,
возможность выполнить этот банк на текущей физике показана; преобразование
через E→middle PPO с conditional D reward ещё не освоено. Это не доказывает,
что lower одинаково хорош на всех произвольных заданиях middle вне native bank.

## Last и форма ошибки

Last сохранил те же4/24 train,0/8 validation,2/8 test. Test qRMSE6,444мм,
vRMSE10,275мм/с; sampled validation0/128, test32/128. Физических срывов нет
ни на одной финальной mean/sampled панели обоих checkpoints. На validation
last хуже best: M6,6599 против6,5995; расширение исследования не закрепило
новые успешные случаи. Один training seed0;16 sampled seeds — повторения
одной обученной политики, не16 независимых обучений.

Графики показывают общий начальный рывок вверх, затем частичное воспроизведение
формы движения с большим положительным смещением. Например, вместо удержания
−9мм груз поднимается примерно к+9мм и там останавливается; это не колебания
около правильной цели. Best/last физически близки. Нельзя описывать результат
как полный навык, который только не прошёл слишком строгую приёмку.

Локальные generated артефакты (не коммитятся):

- [Кривая обучения](../runs/kinematic_skills/calm1/plots/learning.png).
- [Все validation траектории best/last против эталонов](../runs/kinematic_skills/calm1/plots/validation_trajectories.png).
- [Все test траектории](../runs/kinematic_skills/calm1/plots/test_trajectories.png).
- [Raw reward D и critic EV](../runs/kinematic_skills/calm1/plots/training_signals.png).
- `report.json`, `native_audit.json`, `best/last_evaluation.json`, protocol/source snapshots в run directory.

## Проверки и вывод о D

`scripts/report_vertical_kinematic_skills.py`: exit0, независимо пересчитаны
q/v RMSE и M по80 финальным mean траекториям; best совпал с минимумом
validation history. Все8 зарегистрированных source hashes и protocol snapshot
не изменились; исходный lower zip также сохранил SHA.

`scripts/audit_vertical_kinematic_skills.py`: exit0. Best/last точно повторили
16 validation эпизодов, включая style reward; external state+code→q*/v*
совпал с полным actor на1920 решениях. Policy/D/lower weights неизменны.
По журналу воспроизведены monitor, переходы стадий и остановка по плато.

Дополнительно D оценён на **validation**, без обновлений и без использования
результата для выбора модели. При одинаковых reference/code сравнили actual
history и native history; оставили грубые расхождения M≥1:

| Checkpoint | Пар | Native reward выше | Средняя native−actual reward |
|---|---:|---:|---:|
|Best|860|99,884%|0,2892|
|Last|859|99,767%|0,3178|

Это говорит против объяснения «D вообще не отличает эталон от текущего
ошибочного выполнения». Оно **не** доказывает правильное ранжирование двух
близких достижимых действий, достаточную вариативность advantage или полезный
PPO gradient. Сравнение native и actual histories не является контрфактическим
сравнением двух команд из одного физического состояния.

## Следующий узкий эксперимент, пока не запускался

[Отдельная диагностика удержаний](kinematic-skills-hold-debug.md) без PPO
подтвердила ошибку выходного q*: замена только этого канала на исходную цель
даёт10/10 против4/10, обнуление только v* не помогает. Roundtrip и lower
error observations проверены; E-коды различны и actor на них реагирует.
Дополнительно показаны raw commands и стационарные срезы frozen D reward.
Это диагностика источника ошибки, не новое обучение или исправленный checkpoint.

Сначала отделить reward от остальных частей: сохранить lower/interface,
данные, E/actor/critic, инициализацию и расписание, но в отдельном fresh
контроле заменить только motor reward D на прямую q/v tracking reward.
D можно обучать прежним способом как наблюдатель. До запуска потребуется
отдельный зарегистрированный протокол с точной формулой награды.

Если контроль освоит банк, исследуем локальную информативность D reward и
её связь с advantage. Если нет — проверяем декодирование задания из E и
PPO-обновления среднего актора. Не увеличиваем размер lower и не меняем
физику одновременно: воспроизводимость native bank нижним уже показана.
