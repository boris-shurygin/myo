# Прямой исполнитель ускорений и отдельный prior движения

**ACC-DIRECT-STYLE-01 v1.0, 7 декабря 2026.** Завершён на L1 по motor_plateau
8 декабря. D/upper не запускались; [результаты](direct-acceleration-style-results.md).
База: [PPO-MUSCLE-1.0](training-protocol.md).
Журнал и фактические результаты: [отдельный отчёт](direct-acceleration-style-results.md).

## Вопрос и границы

Проверяем совместную новую постановку: lower PPO получает прямую квадратичную
награду за ускорение; отдельный D оценивает q/v; upper получает task+style.
Это новый baseline, **не однофакторный A/B** с прежним ускорительным D.
Этапы идут последовательно. Неуспешный lower не заменяется эвристикой или
supervised actor. При плато/бюджете очередного обязательного этапа останавливаем
цепочку и записываем результат. Код следующих этапов не означает их освоения.

## Физика и интерфейс

Vertical variant4: масса1кг, F0=80Н, physics1мс, muscle command20мс,
transport40мс, activation/deactivation15/50мс, независимое series-elastic
сухожилие; утомление выключено. Workspace±0,28м. Мгновенных спасательных
моментов, коррекции скорости или изменения массы нет.

В этой ветке **нет E и latent codes**. Lower принимает state12 из прежнего
VerticalMotionEnv и три известных заданных средних ускорения: интервалы
[t,t+20], [t+40,t+60], [t+80,t+100]мс, /0,1м/с². Всего15 входов.
Это заданное будущее, не прогноз/подсмотренное будущее физики.
Выход: два абсолютных возбуждения через независимые Beta.
Нижний не получает целевые q/v, identity профиля, фазу или teacher excitation.
Собственные q/v являются сенсорами механики, не целями.

Прежний frozen physical encoder8→4×128 SiLU из runs/body_predictor/best.pt
сохраняем с SHA. Actor и critic: собственные15→128→128 SiLU, concat с
frozen physical128, затем256→128→128 и отдельные Beta/V heads.
Обе сети свежие, seed0; начальные means соответствуют равновесному preload,
суммарная базовая Beta concentration10. Предиктор/его prediction head не учим.
Параметры float32, forward/actions/likelihood float64: устраняем уже найденную
потерю точности likelihood при k729. Value normalization с первого rollout.

## L0: один достижимый профиль

Ровно native bipolar witness из прежнего sanity-check,500мс после100мс
unscored preparation, q=v=0. Тот же реальный physical witness и interval
labels. Команды witness используются только для генерации эталона и
контрольного физического повтора, не как PPO actions или action labels.

Награда на каждом scored20мс интервале:
`r = -((a_actual-a_reference)/0.1)^2`; physical failure дополнительно−10.
Нет D, q/v tracking, effort, action-change rewards. Конец конечного задания
— настоящий terminal, bootstrap0. Никаких искусственных timeout bootstrap.

M=mean squared a-error / reference RMS². Gate: profile и active NRMSE≤0,3,
waveform gain0,75…1,25, нет физического срыва; две регулярные проверки подряд.
Active: abs(a_ref)≥0,02. Конечные q/v не влияют на gate/best.
Это контроль запоминания одного случая, не test обобщения.

## L1: репертуар и перенос

Только после L0 success. Warm start из его выбранного best с сохранением
optimizer/value statistics. Прежние9 ShortSkill: zero100мс, transfer up/down
normal/fast и velocity-change up/down normal/fast. Новых73 профилей нет.
100мс unscored prep; finite profile без длинного stationary tail.
Изменения эталонов между train/dev/test нет; проверяем новые физические
контексты. Train: q/v/tempo=(−0,02/−0,015/0,75), (0/0/1),
(0,02/0,015/1,25), (−0,02/0,015/1,25), (0,02/−0,015/0,75).
Dev: (−0,01/−0,01/0,85), (0,01/0,01/1,15), (0/0/1).
Test: (−0,015/0,012/0,9), (0,015/−0,012/1,1), (0/0/1).
Единицы qм/vм/с. Phase/rate не подаются сети, используются генератором labels.
Темп меняет время профиля без дополнительного умножения амплитуды a на tempo².
Train sampler: равномерная перестановка45 случаев, сохраняем очередь/RNG.

M — macro среднее normalized MSE по профилям и контекстам; у каждого профиля
одинаковый вес. Nonzero normalizer — RMS его101 эталонного значения; zero0,1.
Gate каждого dev случая: NRMSE≤0,3 и gain0,75…1,25 для nonzero; RMSE≤0,03м/с²
для zero; без срывов. Active NRMSE отчётный для различения слабого сигнала.
Best: физические failures, затем M. Train/dev отдельно; test открывается
после фиксации best. Один seed не устанавливает устойчивость метода.

## Оптимизация lower и остановка

Все постоянные PPO параметры, KL/backoff и plateau — PPO-MUSCLE-1.0.
Rollout1024/batch128/epochs10, RMSprop alpha0,99/eps1e−5, gamma0,99/lambda0,95,
entropy0,001/value0,5/grad norm0,5/exact Beta KL≤0,03, advantage normalization.
L0: discovery3e−4/k1→consolidation3e−5/k81→acquisition1,5e−5/k729
→refinement7,5e−6/k729→одна probe7,5e−6/k81. Первые стадии/минимумы32768,
probe8192, evaluation8192, cumulative progress2%, patience4, success2.
L1 — заранее назначенная новая data-stage: discovery cap3e−5/k81,
consolidation cap1,5e−5/k729; последующие стадии прежние. LR не повышаем:
min(current,cap). Monitor/best новые из-за смены панели, counters/optimizer/
value/RNG не сбрасываем. Суммарный lower motor budget1048576 на L0+L1.
Probe сравнивается с anchor **на входе в probe**, а не с последним маленьким
улучшением. Resume сохраняет все состояния и не создаёт новую data-stage.

## D: prior по положению и скорости

Запускается только после L1 success. Безусловный D:16 последовательных
snapshot(q/0,05, v/0,1), шаг20мс, ровно300мс между крайними;32 входа.
Нет a, кода, фазы, целей upper или скрытого состояния мышц. Один формат
для recorded reference и физического исполнения. Эталоны — q/v, согласованные
интегрированием тех же acceleration profiles, в перечисленных контекстах;
включаем статические положения и непрерывные переходы. Из окон с reset
не делаем якобы непрерывные движения. Конечный corpus и split hashes
фиксируются до D fit, train/dev разделяются целыми эпизодами.

MLP32→128→128→linear1 SiLU; LS real+1/fake−1, R1=5, last-weight L2=0,01,
Adam3e−4,batch128+128,clip norm5. Negatives — сохранённые реальные ранние/
текущие lower исполнения и физические шумовые пробы; неподвижность сама
по себе не объявляется плохой, она присутствует среди положительных примеров.
Policy style reward: max(0,1−0,25(D−1)²).

QA: на whole-episode dev balanced AUC≥0,8 и ≥80% coarse физических пар
reference-like против явно нарушенных движений ранжированы правильно;
median reward gap≥0,02. Локальная reconstruction MSE не является D target.
Два подтверждения с интервалом128; минимум1024 updates. Initial fit cap32768,
при неуспехе recovery и общий budget — как в default. Не продолжаем upper
на одном лишь низком D training loss. Точные сборщик/QA фиксируются в
resolved contract перед этапом; изменение этих полей требует версии протокола.

## Upper: цель и style

Только после L1 и D QA. Lower и D фиксируем. Верхний каждые20мс задаёт
одно ускорение на80мс вперёд (Beta scalar→[−0,6;+0,6]м/с²). Очередь из
заданных ускорений обеспечивает согласованные preview0/40/80 для lower.
Upper видит state12, собственную очередь заданий и текущие q_ref/v_ref;
мышечных команд учителя и будущих физических outcomes нет.
Две раздельные4×128 SiLU сети, PPO default, отдельный budget1048576 решений.

Task reward: прежнее anchored-log1p положение плюс совпадение v с v_ref,
без effort/action-change; style через D300мс. Веса task0,9/style0,1;
масштаб task фиксируется до запуска. Набор upper: прежние удержания/смены
целей/гладкие и асимметричные циклы в±30мм, отдельные train/dev/test параметры.
Оценка — точность q/v и срывы независимо от D-return, плюс smoothness,
D reward, нижняя a-error и частота выхода заданий за train envelope.
Полный набор, допуски и reward constants разворачиваем в contract до PPO;
дальнейшие методологические изменения — только новой версией.

## Воспроизводимость и план

Один тяжёлый процесс CPU12/nice19/idle I/O, threads1. Локальный headless.
Короткие проверки CPU13. Python3.12 из .venv; generated данные/weights ignored.
До первого update: protocol snapshot, sources/physics/reference/body SHA,
resolved config, packages, initialization. Best/last strict reload, точные
mean replays и отдельная проверка следующего PPO update после resume.
Финальные16 noisy seeds801…816 отдельно от mean, не16 обучений.

| Run | Этап | Начало | План |
|---|---|---|---|
| ADS01-L0 | Одиночный lower | Fresh seed0 + прежний frozen body | До success/plateau/budget |
| ADS01-L1 | Нижний9×контексты | L0 best | Только после L0 success |
| ADS01-D | D по q/v300мс | Fresh seed0 | Только после L1 success |
| ADS01-U | Верхний task+style | Fresh seed0, frozen lower/D | Только после D QA |

Изменения до старта: новая награда/интерфейс15 без E, новая архитектурная
разводка вместо code+phase, precision correction, отдельные D features и
роль D. Ни одному из этих факторов отдельно причинный эффект не приписываем.
Исторические runners/checkpoints не меняем.

## Журнал изменений

| Дата/версия | Что | Намерение |
|---|---|---|
| 2026-12-07 /1.0 | Новый совместный protocol | Разделить исполнение ускорений и стиль q/v; gates до следующего этапа |
