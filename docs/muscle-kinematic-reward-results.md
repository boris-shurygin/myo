# Скоростной вес награды малого q/v регулятора

[MUSCLE-KINEMATIC-REWARD-01 v1.0](muscle-kinematic-reward-protocol.md).
Начат14 декабря, завершён15 декабря2026: **success на229376 решениях5мс**.
Все32 train+validation случая пройдены дважды; final test8/8, native transfer40/40,
sampled test128/128, физических срывов нет. Best и last — одна финальная policy.

## Единственное изменение

При прежних error-input целях q*/v* изменён только learning reward:

`reward_cost=.5*((q−q_ref)/.005)^2+.5*((v−v_ref)/.05)^2`.

Прежний масштаб скорости был .01м/с; её квадратичный коэффициент ослаблен
в25раз. Reward1−min(cost,25) выдаётся на20-мс границах, failure penalty прежний.
Проверочная **M10**, best selection, plateau и pass остались5мм/10мм/с,
с прежними gain[.5,1.5]/correlation≥.5 и обязательным полным train+dev.
Это успех по прежним требованиям, не облегчённая приёмка.

Actor2×32SiLU,2116 параметров; critic4×128,53505, normalizedV с начала,
RMSprop, тот же seed0 и **побайтно те же начальные policy weights**, что MKE1.
Тот же банк12train/4dev/4test clips6с, sampling/snapshots/FIFO/history.
Full variant4,1кг/две80Н мышцы, series/passive elasticity, motor delay40мс,
activation15/50мс, physics1мс, commands5мс, goals/reward20мс.
Никаких PD/predictor/D, teacher excitation labels и effort reward.

## Сравнение с контролем MKE1

| Показатель | Reward speed10,MKE1 | Reward speed50,MKR1 |
|---|---:|---:|
|Stop|Plateau557056|Success229376|
|Best steps|196608|229376|
|Best M10 train+dev|0,44323|**0,07405**|
|Train|19/24|**24/24**|
|Validation|7/8|**8/8**|
|Test|6/8|**8/8**|
|Native transfer starts0/90|32/40|**40/40**|
|Sampled test,k81|95/128|**128/128**|
|Test q RMSE,мм|3,297|**0,933**|
|Test v RMSE,мм/с|4,533|**1,907**|

Best M10 уменьшилась на83,3%, примерно в6раз. Test errors уменьшились по обеим
координатам, несмотря на меньший скоростной вес в learning reward.
Один training seed и уже использовавшийся test: это сильный результат данного
однофакторного контроля, не статистическая оценка устойчивости метода.
Остановка по success разрешена до исчерпания минимума текущей стадии.

## Финальные панели

Mean исполняет среднюю excitation Beta; ошибки — средние RMSE отдельных случаев.
Best/last веса совпадают, обе панели дали одинаковые результаты.

| Панель | Прошли | q RMSE,мм | v RMSE,мм/с | M10 |
|---|---:|---:|---:|---:|
|train|24/24|1,302|2,195|0,07489|
|validation|8/8|1,286|2,592|0,07154|
|test|8/8|0,933|1,907|0,04221|
|sampled_test|128/128|0,961|7,503|0,30372|

Sampled test — seeds801…816, k81 у обоих сравниваемых best. Выученные
alpha/beta могут различаться; одинаковый k не означает одинаковую дисперсию.
Noisy v RMSE7,503мм/с заметно больше mean1,907мм/с, хотя все128 случаев
проходят допуск10мм/с. Frozen muscle servo в иерархии исполняет **mean**.

Перед CALM отдельная native панель starts0/90:24/24 train,8/8 dev,8/8 test.
Это не та же панель, что starts0/120 при выборе best, и она не выбирает веса.
Усилия/коактивация/усталость не оптимизировались; произвольные массы и все
сочетания q*/v* вне банка этим не проверены.

## Журнал

| Lower решений5мс | Стадия | M10 | Train | Validation |
|---:|---|---:|---:|---:|
|0|Initial|3,16476|6/24|2/8|
|32768|discovery|7,66313|2/24|0/8|
|65536|discovery|3,09453|1/24|0/8|
|98304|discovery|0,42360|23/24|8/8|
|131072|discovery|0,57519|19/24|8/8|
|163840|consolidation|0,30238|23/24|8/8|
|196608|consolidation|0,13868|24/24|8/8|
|229376|consolidation|0,07405|24/24|8/8|

32/32 подтверждены на196608 и229376. Последующие acquisition/refinement/probe
не запускались: критерий успеха достигнут раньше. Main+final evaluation ≈15,4мин,
один CPU12,nice19,ionice3,Torch/BLAS1.4480 accepted minibatch updates,
KL rejections0,max accepted KL0,01138; LR backoff не понадобился.
Старые веса/протоколы MKP1/MKE1 и их результаты сохранены.

## Проверки и артефакты

- 10 связанных behavioral tests passed11,29с: одинаковая физика/inputs/metric,
  новый reward, одинаковые fresh веса, exact next-update/physical resume,
  отказ несовместимого reward loader. Это не повтор полного suite.
- Native smoke128/128/1 отдельно:1accepted,KL0,00012146,ratio error5,33e−15.
  Его weights не продолжались. Native initial M и policy SHA совпали с MKE1.
- Финальные best/last строго загружены и оценены, final_evaluation_complete=true.
  Post-run strict audit120 случаев и local goal probe16/16 прошли;
  подготовленный CALM bridge40/40 также проверен отдельно.

[Обучение](../runs/muscle_kinematic/speed50/learning.png),
[train траектории](../runs/muscle_kinematic/speed50/train_trajectories.png),
[test траектории](../runs/muscle_kinematic/speed50/test_trajectories.png),
[сравнение reward10/50](../runs/muscle_kinematic/speed50/reward_comparison.png).
Полные JSON/PNG/SVG/weights/source snapshots — в ignored `runs/muscle_kinematic/speed50/`.
Команды/фактические проверки — [validation.md](validation.md).

M50 на сравнительном графике пересчитана по q/v из записанных traces. Это
не старый fiber-goal loss: внутренние длины/скорости волокон туда не входят.
Best/stop используют только M10. Общие counters сравниваются до229376;
недостигнутые393216/524288 не считаются результатом новой линии.

## Что установлено

Изменение только скоростного коэффициента learning reward позволило освоить
весь выбранный банк по прежним q/v критериям. Дополнительная целевая
информация о внутренних волокнах **не обязательна для успеха этого набора**,
а малой сети2×32 достаточно для показанного результата.

Пробел покрытия удержаний остаётся фактом банка, но он не оказался
непреодолимым препятствием для проверенных траекторий. Прежнее предположение,
что сначала обязательно расширять банк, этим опытом не поддерживается.
Общий вывод о полном теле/произвольных состояниях требует следующих опытов.
После strict lower audit возвращаемся к [CALM v1.2](kinematic-skills-calm-protocol.md):
этот нижний frozen, средний выдаёт q*/v*, E кодирует кинематический reference,
conditional D формирует награду. Третий контроллер целей пока не обучается.


## Post-run проверки

`scripts/audit_vertical_kinematic_servo.py --run runs/muscle_kinematic/speed50`:
120 mean случаев best/last train/dev/test +best transfer после strict reload
совпали точно. Независимые q/v RMSE, source identity, best selection и весь
monitor/причина success воспроизведены.

`probe_vertical_kinematic_servo.py --controller .../speed50/best.zip`:
**16/16** dev q*±5мм проб, qRMSE1,664мм/v6,916мм/с,failures0,weights unchanged.
Это изменённая цель при прежнем physical start, не новый train и не подбор по test.
Показатель v выше native из-за начального скачка целевой координаты.

5 tests CALM bridge v1.2 passed4,28с, включая reward50 lower format при том же
causal q/v API/4×5мс и frozen weights. D QA остаётся mocked в unit fixture;
native D/skills не обучались. Train-график и reward-comparison просмотрены:
форма движения повторяется, включая большую верхнюю область; остаются
начальные переходные отклонения и небольшой lag. Pass не означает нулевую ошибку.


Полный actual CALM bridge: `audit_kinematic_servo_bridge.py` прошёл40/40;
все4800 boundary states и raw command histories побайтно совпали с отдельным
регулятором, lower hash неизменен. Средний уровень CALM v1.2 подготовлен;
его собственное native обучение в reward-only MKR1 не входило и не запускалось.
