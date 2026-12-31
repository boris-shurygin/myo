# Проверки проекта

## KFD01: read-only аудит критика — 18 декабря2026

[План/результаты](fixed-code-critic-audit.md).0 PPO/D optimizer updates,
production reward/dynamics/serialization не менялись;full pytest не повторялся.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_fixed_code_critic > runs/kinematic_fixed_direct_critic_audit_retry.log 2>&1
.venv/bin/python3 -m py_compile scripts/audit_fixed_code_critic.py
git diff --check
```

Exit0.124080 GAE rows,maxdiff2,72e−5;native post-fit EV exactly0,03119930695.
Последние16 blocks EV median0,00884218.122 полных поздних sampled episodes,
по2 finite60 фрагмента наэпизод;ранние228 эпизодов отдельно. Frozen mean
trace420,full observation tail span2,81e−8;reward periodic reconstruction
maxdiff3,21e−8. Policy/D/lower parameters unchanged;PNG просмотрен.
Первый analysis log сохранён:EV float64 vsnative float32 variance differed
2,10e−8;повтор используетnative dtype иstrict EV tolerance1e−12.
Это не изменение training/gate. Нового learning/success не заявляется.

Финальный verifier:4 artifact SHA,script SHA илокальные Markdown links совпали;
`git diff --check` exit0,result.json/critic.png ignored.

## KS-FIXED-DIRECT-01 v1.0 — 18 декабря2026

[Протокол](fixed-code-direct-protocol.md),[журнал](fixed-code-direct-results.md).
Один постоянный M/z,замена motor D reward на time-aligned C50.
Historical источники сохранены;новые schema/runtime/runner.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_kinematic_fixed_direct.py tests/test_kinematic_ready_d.py > runs/kinematic_fixed_direct_scoped_tests_final.log 2>&1
```

3 passed,10,87с. В предварительной реализации тот же набор3 passed10,38с;
до native preflight формула использует явный float64 target,чтобы Python
scalar/np.float32 promotion не понижало точность q/v cost. Пороги/формула
не менялись,повтор regression пройден. Frozen E/reload проверены.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_kinematic_fixed_direct --preflight --output runs/kinematic_fixed_direct/KFD01/preflight > runs/kinematic_fixed_direct_preflight.log 2>&1
```

Native preflight exit0:oracle4/4,q0,256804мм/v0,776752мм_с;initial M0,975578
точно совпадает с KRD01. Первый1024 rollout совпал точно с сохранённым KRD01
по observations/actions/episode starts/q/v/target/mean/std;C50/clock targets
всех строк пересчитаны независимо. Новые2048 scored/160 acceptedPPO,
D21688→24968. Следующий1024 PPO+D после strict reload совпал по rollout
arrays/weights/обоим optimizer states/physics/QA/counters. E/lower сохранены.
Main не наследует preflight motor weights. Full pytest запущен:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > runs/kinematic_fixed_direct_full_tests.log 2>&1
```

Full pytest:421 passed,1 skipped,1 failed,8 warnings,773,13с.
Единственный failure — sandbox `PermissionError` socket(AF_INET,SOCK_DGRAM)
в прежнем telemetry test. Отдельный повтор с разрешением локального socket:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation > runs/kinematic_fixed_direct_udp_tests.log 2>&1
```

Exit0,1 passed,0,23с. Единого full-pass без sandbox не заявляем.
Основная линия запущена после проверок:

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_kinematic_fixed_direct > runs/kinematic_fixed_direct_main.log 2>&1
```

Main exit0,`motor_plateau`139264,final evaluation complete. Best остался
initial;last M10=1,159728,mean0/2,extra0/2,sampled0/32. Всего10880 acceptedPPO,
KL rollback0,D+64384;все136 D fits ready. Frozen E/lower неизменны.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.analyze_kinematic_fixed_direct > runs/kinematic_fixed_direct_analysis.log 2>&1
```

Exit0:108 independent physical metrics,8 exact native replays,30240 D rewards,
139264 constant-M rows ивсе direct C50 training rewards/clock targets совпали.
Clock C50 на mean initial0,501942→last0,688094;на учебных transitions cap25
не сработал ни разу. E/lower/26 train source SHA совпали. PNG просмотрены,
`analysis.json`/`integrity.json` сохранены. Это не успешный навык.

Финальные команды:

```bash
.venv/bin/python3 -m py_compile src/myo/vertical_kinematic_fixed_direct.py scripts/train_kinematic_fixed_direct.py scripts/analyze_kinematic_fixed_direct.py tests/test_kinematic_fixed_direct.py
git diff --check
git check-ignore runs/kinematic_fixed_direct/KFD01/sine1/best.zip runs/kinematic_fixed_direct/KFD01/sine1/analysis.json runs/kinematic_fixed_direct/KFD01/sine1/trajectories.png
```

Exit0;все3 generated paths ignored. Локальный Python verifier проверил7 links
двух новых документов,181 artifact SHA иpostprocessor SHA:все совпали.

## KS-READY-D-01 v1.0 — 18 декабря 2026

[Протокол](fixed-cycle-ready-d-protocol.md),[журнал](fixed-cycle-ready-d-results.md).
Отдельные runtime/schema/runner;historical KF01/KR01 файлы сохранены.
Предварительные команды:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_kinematic_ready_d.py tests/test_kinematic_fixed_cycle.py > runs/kinematic_ready_d_scoped_tests.log 2>&1
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_kinematic_ready_d --preflight --output runs/kinematic_ready_d/KRD01/preflight > runs/kinematic_ready_d_preflight.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > runs/kinematic_ready_d_full_tests.log 2>&1
```

Scoped:4 passed,12,28с. Native preflight exit0:lower oracle4/4,
qRMSE0,256804мм,vRMSE0,776752мм/с. Первые2048 scored/PPO transitions
дали160 accepted updates;D inherited21688→25096. Следующий1024 PPO+D
после strict reload совпал точно по rollout arrays,weights,обоим optimizer
states,physical state,QA иwarmup counters. Frozen E иlower прежние.
Широкая новая генерация потребовала1416 и1992 D updates до stable QA;
pretrained D не считается навсегда готовым после смены policy.
Main не наследует preflight motor weights. Full pytest:420 passed,1 skipped,
1 failed,8 warnings,583,47с. Единственный failure — прежний
`PermissionError` при socket(AF_INET,SOCK_DGRAM) в telemetry test внутри sandbox.
Тот же test отдельно вне sandbox с разрешением локального socket:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation > runs/kinematic_ready_d_udp_tests.log 2>&1
```

1 passed,0,23с. Единого full-pass без sandbox не заявляем;каждый
непропущенный сценарий проверен с учётом этого повтора.

Основная линия запущена после проверок:

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_kinematic_ready_d > runs/kinematic_ready_d_main.log 2>&1
```

Основная линия завершилась:exit0,`motor_plateau`139264,final evaluation
complete. Best24576 M10=0,858926,mean0/2,extra0/2,sampled0/32;last также
0/2,0/2,0/32. Всего10364 acceptedPPO,64704 новых D updates;E/lower прежние.
Все136 D fits прошли stable QA. Это не успешная motor policy.

Независимый postprocessing:

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.analyze_kinematic_ready_d > runs/kinematic_ready_d_analysis_retry.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_kinematic_ready_d.py scripts/train_kinematic_ready_d.py scripts/analyze_kinematic_ready_d.py tests/test_kinematic_ready_d.py
```

Exit0.108 independent metric cases,8 exact native replays,30240 D rewards,
139264 constant-M rollout rows и все train-source snapshots/SHA проверены.
Read-only closed physical hold panel best/last:100% negative signs;
oracle rewards0,99683/0,99858. Recorded training reward39,31% zero,
79,56% below0,1;не доказательство единственной причины провала PPO.
Training/E/lower не менялись в postprocessing. `analysis.json`/`integrity.json`
сохранены,trajectories/learning PNG просмотрены.

Первая analysis попытка exit1:исторический независимый helper вычислял
amplitude в float32,production в float64;при почти нулевом фазовом наклоне
period ratio6267,688/6267,682 разошёлся на9,1e−7 относительно.
В новом postprocessor отдельный helper использует явный float64 span и
строгую проверку period rtol1e−12;прежние sources и приёмка не менялись.
Первая ошибка сохранена в `runs/kinematic_ready_d_analysis.log`.

Финальные `git diff --check` и `git check-ignore` для best.zip/analysis.json/
trajectories.png exit0. Локальный Python verifier проверил8 Markdown links
нового протокола/отчёта,178 artifact SHA и SHA postprocessor:все совпали.
Сгенерированные checkpoints/rollouts/PNG остаются ignored.

## KF-D-R1-01 v1.0 — 17 декабря 2026

[Протокол](fixed-cycle-r1-sweep-protocol.md) зарегистрирован до fitting;
[журнал/результаты](fixed-cycle-r1-sweep-results.md).
Исследуется только R1 при одних augmented данных,weights/Adam moments;
E/actor/critic/lower,механика,наблюдения,production reward и serialization
не менялись. PPO updates0;full pytest повторно не запускался.

Фактические команды:

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.study_fixed_cycle_r1 > runs/kinematic_fixed_cycle/KR01.log 2>&1
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m scripts.report_fixed_cycle_r1 > runs/kinematic_fixed_cycle/KR01/report.log 2>&1
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.verify_fixed_cycle_r1 > runs/kinematic_fixed_cycle/KR01/verification.log 2>&1
```

Все exit0.12 fits,212992 новых D updates,2203,63с fit wall (подготовка/анализ
отдельно);CPU12/nice19/threads1.0/0,05/0,5 по3 runs остановлены по stable QA;
для5 два stable QA и один budget32768. Plateau не заявляется.
Сравнения на общем4096 отдельно от last разных длительностей.

Literal objective/один Adam update точно совпали для0/5,включая optimizer
moments. Первые1024 augmented fits seed20261217 точно повторили KD01
dev LS и все общие score summaries. Frozen z совпал с encoder(M).
Source snapshots/resolved config/parent hashes сохранены до первого fit.
Parent ZIP,E/actor/critic/lower и исходный D hashes не изменились.

Все24 best/last D checkpoints повторно загружены:264 raw score arrays
совпали точно;reward независимо пересчитан;noise metrics/dev LS совпали.
Отдельный verifier точно восстановил1480 новых test hold histories из raw
float32 q/v (нормировка после приведения),повторил42 test score arrays,
пересчитал их sign/reward и проверил144 Adam parameter step counters.
Все archived/source/frozen hashes совпали. См.
`runs/kinematic_fixed_cycle/KR01/independent_verification.json` и integrity.json.

Выбран R1=0,5 по заданному до fitting правилу;test открыт после сохранения
selection.json. Stable dev3/3 и locked physical panel3/3;control0 также3/3.
Новые q25/q75 holds отрицательны100%,oracle reward0,994…0,999.
Это D классификация/robustness,не PPO success и не обобщение на новые тела.
R1=5 clean sign panels passed3/3;одна полная noise QA не пройдена из-за
p95 Δreward0,057004>.05 при отсутствии sign flips. Это не потеря способности
различать примеры. Малый sensor jitter не использовался для fitting.

Learning/CDF PNG просмотрены;generated данные/weights/plots ignored.
Полный набор тестов production в последнем KF01 проверялся отдельно;
здесь проверялись новые диагностические процедуры и сохранение старых контрактов.

Финальные проверки:

```bash
.venv/bin/python3 -m py_compile scripts/study_fixed_cycle_r1.py scripts/report_fixed_cycle_r1.py scripts/verify_fixed_cycle_r1.py
git diff --check
git check-ignore runs/kinematic_fixed_cycle/KR01/data.npz runs/kinematic_fixed_cycle/KR01/r1_0.5_seed20261217/last.pt runs/kinematic_fixed_cycle/KR01/learning.png
```

Exit0;все3 generated paths ignored. Локальный Python verifier Markdown links
проверил11 ссылок двух новых документов,112 archived SHA и5 postprocessing
SHA:все совпали. Sensitivity PNG также просмотрен;last разных длительностей
подписаны явно. Best/last/curves и все неудачные проверки сохранены.

## Пошаговая нормировка ускорения ADS03 — 2026-12-08

[Протокол](acceleration-pointwise-protocol.md),
[журнал/результаты](acceleration-pointwise-results.md).
Отдельные runtime/runner/loader; исторические ADS01 source contracts не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_pointwise.py tests/test_direct_acceleration_style.py
```

**7 passed,8,96с.** Проверены равенство reward и приёмочной ошибки, zero floor,
знаки target, прежняя физика/inputs, отсутствие q/v/gain в gate; реальный PPO
и strict следующий update после reload совпадают по rollout, weights,
RMSprop и physical state. Старый loader отвергает новую нормировку.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 -m pytest -q \
  > runs/acceleration_pointwise_pytest.log 2>&1
```

**349 passed,1 failed,1 skipped,499,22с.** Единственный failure — прежний
UDP test, `PermissionError` при `socket.socket` в sandbox.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > runs/acceleration_pointwise_udp_pytest.log 2>&1
```

Точечный повтор вне sandbox: **1 passed,0,24с**. Все350 непропущенных
сценариев проверены с учётом этого повтора; единого full pass без sandbox
не заявляем. `py_compile` новых файлов и `git diff --check` прошли.

Отдельный migration audit на настоящем ADS01-L0 best подтвердил одинаковые
веса и **точное совпадение27 начальных физических dev траекторий** со старым
ADS01-L1. Сохранены614400 weight steps/622592 consumed, LR7,5e−6,k81;
`runs/acceleration_pointwise/migration_audit.json`. Исторические traces
пересчитаны командой `python3 -m scripts.report_acceleration_pointwise`.
Это проверки plumbing и сравнимости старта, не успешный lower.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 -m scripts.report_acceleration_pointwise \
  --run runs/acceleration_pointwise/ADS03-L1 --audit \
  > runs/acceleration_pointwise_report.log 2>&1
```

**Exit0:198 exact physical replays; exact next PPO update True.**
Независимо проверены delta-v, pointwise M, train/dev/test mean panels
best/last. Две временные копии last повторили следующий1024-step rollout,
weights/RMSprop/value/физику/sampler; frozen predictor сохранился.
2048 диагностических перехода не записаны в learned checkpoint.
Report сформировал сравнение с историей,35 новых dev points и PNG/SVG
кривой/9 профилей. Для plots добавлен Matplotlib3.10.7; зафиксированные
physics/training package versions проверены до/после —не изменились.

Сам training runner завершился exit0 по motor_plateau:286720 новых /
909312 total,15250 accepted PPO updates,36,6мин, CPU12/nice19/threads1.
Best=last,dev2/27,test1/27,не готовый lower. Noisy test0/432. Все jobs
обучения/независимого аудита завершены. Исторические checkpoints/source
contracts не изменены; новые weights/data остаются ignored.

## Длинное продолжение совместного PPO — 2026-11-27–28

[План](vertical-joint-extended.md). Новые opt-in runtime/runner:
`vertical_joint_training.py`, `scripts/train_vertical_joint_extended.py`.
Исторические sources предыдущего эксперимента не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_vertical_joint_training.py tests/test_vertical_joint_ppo.py
```

**4 passed, 4,46 с**; отдельно новые два сценария2 passed,3,69 с.
Проверены exact next shared rollout, оба GAE и likelihood, оба следующих
optimizer updates после mid-episode training reload; сохранение prior и
monitor. Plateau запрещён до минимального бюджета и сбрасывается при
заметном прогрессе отдельной задачи/RMSE.

Перед обновлениями длинного запуска независимое сравнение файлов parent и
новой initial pair подтвердило побитное равенство всех policy/value tensors
и всех RMSprop states обоих уровней (`migration_audit.json`). RNG и physical
episode меняются явно; старый evaluation-only checkpoint их не хранил.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/train_vertical_joint_extended.py \
  > runs/vertical_joint_extended.log 2>&1
```

Завершено: **276480 новых переходов,307200 total**,216 общих блоков.
Stop `total_budget_cap`, не plateau: максимум3 stale checks при требовании6,
на последней проверке новый sample RMSE record/stale0. Приняты21600 lower
и4320 upper updates, KL rejects/backoff0. Last6/8 train/dev/test,
dev/test RMSE0,741/0,783 мм; best по заданному худшему случаю выбран на
107520 total, dev/test6/8,0,827/0,857 мм. Test не участвовал в monitor.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/audit_vertical_joint_extended.py \
  > runs/vertical_joint_extended_audit.log 2>&1
```

Аудит прошёл: все216 блоков и model counters, точный replay plateau monitor
и выбора best, contracts/source/file hashes, frozen E/predictor и reload
последнего training checkpoint. В свежих921 полном эпизоде: большой подъём
8/115, большой спуск0/115; лучший спуск88,7% вместо90%. Таблица кривых
сохранена в `runs/vertical_joint_extended/learning_curve.csv`.

Попытка запустить полный pytest вне sandbox не выполнилась: автоматическая
проверка разрешения истекла по deadline. Это не rejection по опасности кода.
Выполнен безопасный вариант с обычным полным набором и узким UDP-повтором:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q > runs/vertical_joint_extended_pytest.log 2>&1
```

**279 passed,1 skipped,1 failed,6 warnings,317,95 с**. Единственный failure —
существующий UDP-тест телеметрии, `PermissionError` при `socket.socket`
из-за sandbox. Новые runtime и тесты не меняли телеметрию.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > runs/vertical_joint_extended_udp_pytest.log 2>&1
```

Точечный запуск вне sandbox: **1 passed,0,24 с**. Все280 непропущенных
проверок прошли с учётом отдельного UDP-повтора; единого полного прогона
без sandbox не заявляем. `py_compile` четырёх новых Python-файлов и
`git diff --check` прошли. Все training/audit/test jobs завершены.

## Совместный task PPO уровней — 2026-11-27

[План и результаты](vertical-joint-ppo.md). Runtime
`src/myo/vertical_joint_ppo.py`, runner
`scripts/experiment_vertical_joint_ppo.py`, независимый аудит
`scripts/audit_vertical_joint_ppo.py`. Исторические sources/checkpoints сохранены.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q tests/test_vertical_joint_ppo.py
```

Начальная проверка: **2 passed, 3,62 с**. Проверены общий native rollout,
две likelihood и временные шкалы, сборка upper reward из пяти native rewards,
раздельный GAE с timeout bootstrap/reset, реальные PPO updates и точный
sampled replay после paired reload. Затем тот же сценарий дополнен проверкой
изменения именно actor head обоих уровней и bootstrap на границе незавершённого
эпизода; обе дополненные проверки прошли в полном наборе ниже.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/experiment_vertical_joint_ppo.py \
  > runs/vertical_joint_ppo.log 2>&1
```

План записан до первого update. Все три запуска завершили по30720 физических
переходов, всего92160. Результат mean train/dev/test5/8,6/8,5/8 у всех;
совместное обучение на этом бюджете не улучшило результат. Это **step cap,
не измеренное плато**. Удвоение эпох в третьей ветви не увеличивало количество
свежих физических попыток. Сравнение и ограничения — в отчёте.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/audit_vertical_joint_ppo.py \
  > runs/vertical_joint_ppo_audit.log 2>&1
```

Аудит прошёл. Начальные веса совпадают с прежним narrow_start; первый общий
rollout всех трёх ветвей побитно совпадает по всем17 массивам. Проверены
все92160 native transitions, действия/code intervals, native/upper reward,
внутренние GAE recurrence, reset и timeouts. Базовый и joint5 имеют1200/240
принятых updates, joint10 —2400/480; rejects/backoff0. Проверено изменение
actor heads обоих уровней. Все три пары точно воспроизводят mean/sample
test после strict reload. В training по12 полных больших спусков на ветвь,
успешных0/12; это не означает отсутствия плотной награды за частичный прогресс.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q > runs/vertical_joint_ppo_pytest.log 2>&1
```

В ограниченной песочнице: **277 passed, 1 skipped, 1 failed, 6 warnings,
373,37 с**. Единственный failure — существующий UDP-тест телеметрии:
`PermissionError: [Errno 1] Operation not permitted` непосредственно при
`socket.socket(AF_INET, SOCK_DGRAM)`, до проверки поведения кода.

Точечный повтор вне запрета создания сокета:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > runs/vertical_joint_ppo_udp_pytest.log 2>&1
```

**1 passed, 0,20 с**. Код/тест телеметрии не изменялись. Таким образом, все278
непропущенных проверок прошли с учётом отдельного UDP-повтора; единого полного
прогона без sandbox-ограничения не заявляем. `py_compile` четырёх новых Python
файлов и `git diff --check` прошли. Все обучения, аудиты и тесты завершены.

## Согласование мышечного исследования — 2026-11-27

[План и отчёт](vertical-consistent-exploration.md). Новый runtime
`vertical_consistent_exploration.py` и runner
`scripts/experiment_vertical_consistent_exploration.py`; прежние runtime
и checkpoints не редактируются.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_vertical_consistent_exploration.py tests/test_vertical_adaptation_study.py
```

Результат: **6 passed, 5,62 с**. Отдельно новые 2 сценария: 2 passed,
4,18 с. Проверены одинаковые sampled native commands/rewards/physical state
между фазами; сохранение средней команды и reference prior при annealing;
согласованная likelihood; реальные PPO обоих уровней и точный sample replay
после paired reload. Эти проверки не доказывают motor success.

`python3 -m py_compile` для runtime, runner и теста прошёл;
`git diff --check` прошёл. Полное сравнение запущено последовательно:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/experiment_vertical_consistent_exploration.py
```

До обучения записаны `plan.json` и runner snapshot с SHA в
`runs/vertical_consistent_exploration/`. Все 3 primary ветви завершены по
30720 native transitions; общий parent/critic, один training seed, прежняя
физика. Ещё один практический профиль выбран по dev до чтения итогового test:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/experiment_vertical_consistent_exploration.py \
  --profile narrow_start --branches consistent_annealed \
  --output runs/vertical_consistent_narrow_start
```

- Primary mean dev/test: mixed 1/8+1/8, consistent constant 1/8+1/8,
  consistent annealed 3/8+5/8. Mean dev RMSE 2,558/2,494/1,603 мм.
  Narrow-start mean train/dev/test 6/8+7/8+7/8, dev/test 0,721/0,746 мм;
  sample dev/test 21/24+21/24, 0,606/0,662 мм. Исходный mean parent точнее:
  dev 0,624 мм. Полный motor gate не получен, default demo сохранено.
- Каждая из четырёх ветвей: 800 lower + 320 upper принятых updates, backoff 0;
  10240 lower steps + 4096 upper decisions×5 = 30720 native transitions.
  Суммарно **122880 новых PPO native transitions**. Полные времена с оценками:
  primary 343,21/304,00/350,31 с; narrow 384,06 с. Первая primary ветвь
  включает общую baseline-оценку, это не performance-сравнение алгоритмов.
- У всех четырёх final pairs точный mean и sample test replay после strict
  reload, включая native samples. Physical failures в контрольных оценках 0.
- Расширение runner профилем сделано после завершения primary. Обе версии
  snapshot сохранены в своих корнях; source-pinned runtime за это время
  не менялся. Новый paired loader предназначен для evaluation, не in-flight resume.

Независимые read-only аудиты с тем же CPU/IO prefix:

```text
scripts/audit_vertical_consistent_exploration.py
scripts/audit_vertical_consistent_exploration.py --root runs/vertical_consistent_narrow_start --upper-sampling
```

- Source/runner/data/critic hashes и все budgets/exposure совпали. Первые
  четыре lower rollout всех primary ветвей побитно одинаковы по observations,
  actions, rewards, values, advantages, returns, log_prob, episode_starts.
  У constant/annealed также совпали оба upper rollout и обе policy до конца
  первого этапа. Первый lower блок совпал по weights с предыдущим warm_precise.
- Фактический sigma верхней мышцы у primary annealing:
  0,003726→0,001239→0,000413; у narrow start 0,001242→0,000717→0,000414.
  Prior всегда при reference concentration 729, без скрытого усиления.
- Дополнительные 28800 read-only native transitions проверили исходный и
  final narrow upper в sampled-режиме, при mean/sample lower. Final dev
  21/24 в обоих случаях; все провалы — большой спуск. Это обе версии
  замороженных весов, не дополнительное обучение. Веса после probes неизменны.
- Логи: `runs/vertical_consistent_exploration.log`,
  `runs/vertical_consistent_narrow_start.log`,
  `runs/vertical_consistent_audit.log`, `runs/vertical_consistent_narrow_audit.log`.
  JSON-результаты/rollouts/checkpoints ignored в двух одноимённых корнях.

Полный `.venv/bin/python3 -m pytest -q` с тем же prefix и локальным UDP
loopback после всех экспериментов: **276 passed, 1 skipped, 6 warnings,
398,10 с**. Лог `runs/vertical_consistent_pytest.log`. Предупреждения
SB3/Gymnasium о диапазонах Box прежние. Все training/probe/pytest jobs завершены.
`py_compile` всех четырёх новых Python-файлов, whitespace/EOF новых файлов
и `git diff --check` прошли. `comparison.json` подтверждает 4 final пары,
общие runtime/data/critic/parent и суммарный training budget 122880.

## Исследование дообучения иерархии — 2026-11-27

[Отчёт и сравнительные таблицы](vertical-adaptation-study.md).
Новые runtime: `vertical_adaptation_study.py` и
`vertical_adaptation_precision.py`; исходные source-pinned модули/checkpoints
не изменялись. Все тяжёлые команды выполняются последовательно с prefix:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3
```

Выполненная подготовка и screening (строки ниже — аргументы этого python3):

```text
scripts/audit_vertical_adaptation.py
scripts/experiment_vertical_adaptation_study.py --phase prepare
scripts/experiment_vertical_adaptation_study.py --phase screen --recipes cold constant warm fast_critic actor_moments rehearsal strong_prior wide_noise goal_actor small_actor
scripts/experiment_vertical_adaptation_study.py --phase screen --recipes lambda_one large_batch few_epochs entropy_zero wide_matched reward_center
scripts/experiment_vertical_adaptation_study.py --phase screen --recipes narrow_noise narrow_strength
scripts/experiment_vertical_adaptation_study.py --phase screen --recipes warm_precise narrow_precise
scripts/analyze_vertical_adaptation.py --skip-native
scripts/analyze_vertical_adaptation.py
scripts/probe_vertical_sampling_bias.py
```

- Подготовка: 24 полных физических эпизода + old-skill rehearsal,
  15300 native transitions, 68,03 с. Split по эпизодам; future outcomes
  только в critic labels. Подготовка critic завершилась по patience после
  1100 updates, выбран 700-й. Held-out MC RMSE 9,227→0,139, EV 0,646;
  actor weights побитно неизменны.
- Все 20 screen recipes завершили по 4096 native transitions: всего 81920.
  Каждая final pair прошла точный deterministic reload своего dev JSON,
  включая native samples. Источники/parent/физика/chart/weights записаны.
  Archived runner snapshots сохранены между сериями: `screen_runner.py`,
  `screen_extra_runner.py`, `narrow_runner.py`, `precision_screen_runner.py`.
- Native counterfactual: 84 forks из 6 полных состояний, 8400 шагов после
  снимков + подготовительные шаги. Первые 40 мс q/v совпали точно;
  полезные действия найдены, средняя rank correlation finite return с GAE
  0,798/Cold и 0,938/Warm. Это ограниченный 2-секундный probe, не точный Q.
- Frozen mean/sample: 5 policies, 8 dev задач, для sample 3 реализации шума.
  Веса не менялись. Initial sample 2/24, 2,402 мм; Warm sample 16/24,
  0,989 мм. Mean Initial 7/8, 0,624 мм; Warm 2/8, 2,142 мм.
  Scalar activation control с одинаковыми commands меняет знак bias при
  перестановке tau и убирает его при равных tau. Actual muscle совпала
  с формулой на каждом подшаге с atol 1e−12.
- Focused `.venv/bin/python3 -m pytest -q tests/test_vertical_adaptation_study.py`:
  **4 passed, 4,19 с**. Первая версия обнаружила несовместимость числа
  optimizer groups при reload; группы перенесены в конструктор policy,
  повторная проверка реального PPO/save/load прошла.
- Первый запуск sampling probe остановился из-за отсутствовавшего reset
  изолированной мышцы; после добавления reset полный probe завершён заново.
  Это сбой диагностического скрипта; исходные checkpoints не менялись.
- `python3 -m py_compile` для обоих runtime, пяти новых скриптов и теста
  прошёл. `git diff --check` прошёл.

Полные команды с тем же prefix:

```text
scripts/experiment_vertical_adaptation_study.py --phase alternate --recipes upper_only warm_precise narrow_precise
scripts/experiment_vertical_adaptation_study.py --phase alternate --series alternate_short --short --recipes narrow_precise
scripts/probe_vertical_skill_sampling.py
```

- Четыре полных запуска завершены по 30720 новых native transitions,
  всего 122880 сверх screening. Время ветвей до final test/reload:
  upper-only 147,89 с; warm_precise 250,86 с; narrow_precise 200,25 с;
  narrow short 265,61 с. Физика/encoder/chart/predictor сохранены.
- Final mean dev/test: upper-only 6/8+6/8, Warm 3/8+2/8, Narrow 6/8+6/8,
  Narrow short 6/8+5/8. Dev RMSE 0,746/2,185/1,282/1,028 мм.
  Все четыре strict paired reload воспроизвели final test JSON точно,
  включая native samples. Physical failures 0; полного motor gate нет.
- Old9 replay завершён для обеих policy, train/dev, mean/sample:
  14400 физических шагов. Dev Initial 2,084/2,112 мм, Warm 2,895/2,556 мм.
  Рост ошибки остаётся и с sample; не всё забывание объясняется режимом оценки.
- На той же замороженной narrow-паре float32 mean KL −0,004887 против
  float64 +0,001143; 50,7% float32 значений отрицательны. Контроль не меняет
  веса и отделяет численную ошибку от различий между trained policies.
- Финальный независимый manifest-аудит проверил все 24 summary, бюджеты,
  reload flags, хэши текущих runtime, final checkpoint files и соответствие
  runner SHA сохранённым архивам. Совпало всё; суммарно 204800 новых PPO
  native transitions. Индекс: `runs/vertical_adaptation_study/research_index.json`.
- Полный `.venv/bin/python3 -m pytest -q` после завершения всех экспериментов,
  с тем же CPU/IO prefix и разрешённым локальным UDP loopback:
  **274 passed, 1 skipped, 6 warnings, 401,04 с**. Лог:
  `runs/vertical_adaptation_pytest.log`. Предупреждения SB3/Gymnasium о
  диапазонах Box прежние. Новые файлы прошли whitespace/EOF check,
  `git diff --check` прошёл. Все training, probe и pytest jobs завершены.

Логи: `runs/vertical_adaptation_*.log`; артефакты ignored в
`runs/vertical_adaptation_study/`. Ни одно старое demo не заменено.

## Попеременное task-driven PPO — 2026-11-27

Постановка,ограничения и результаты:[vertical-alternating-ppo.md](vertical-alternating-ppo.md).
Новые `src/myo/vertical_alternating.py`,
`scripts/experiment_vertical_alternating.py`,
`tests/test_vertical_alternating.py`;historical source-pinned runtime и
исходные checkpoint не редактировались.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/experiment_vertical_alternating.py \
  --output runs/vertical_alternating_pilot
```

- Завершены обе ветви,по40960 native training transitions:alternating
  20480 lower steps+4096 upper decisions×5;control8192 upper decisions×5.
  Оценки/retention сверх этого бюджета,время до финального test274,94/209,43с.
  Один тяжёлый процесс,torch_threads1,affinity12/13,nice19/idle IO.
- Среда:Python3.12.16,PyTorch2.15.0+cpu,MuJoCo3.17.0,
  Stable-Baselines3 2.9.2,Gymnasium1.4.0. Проверка толькоCPU.
- Исходный upper SHA:`b560d00a4f117a8c8c28c5e05407dce08c1b4037243321ba61e61bf4593e6669`;
  исходные lower policy weights:`c57afb839b219aeafd525a5b5efe13ecd157c8d60d57e6437295ba47b2370089`.
  Обе ветви воспроизвели начальные train/dev7/8,0,747/0,624мм RMSE.
- Alternating:1440 принятых lower updates+320 upper,dev3/8,test4/8,
  dev1,750мм/test1,728мм. Control640 upper updates,dev/test7/8,
  0,819/0,827мм. Physical failures0 во всех контрольных оценках.
- Lower LR после отклонённых rollout1024/2048 уменьшен1e−5→5e−6→2,5e−6;
  дальнейшие18 rollout приняли по80 updates. E/predictor hashes неизменны;
  противоположный уровень не менялся в каждой фазе. В control lower неизменен.
- Первая попытка без backoff остановлена после10 lower rollout с0 accepted
  updates;upper-фаза уже началась. Это не полноценный matched результат.
  Сохранены `runs/vertical_alternating_rejected_lr/`,исходный runner и log.
  Обе основные ветви после исправления запущены заново от одного parent.
- Сохранение/загрузка двух final пар воспроизводит весь test JSON,включая
  native samples,без допусков. Loader проверяет source/config/chart/weights
  identity;training resume этой версией loader не реализован.
- Отдельные read-only probes9 combinations(q=−6,0,+6мм×chart0/0,5/1)
  для initial/final lower показали сохраняющееся различие команд по кодам
  и общий небольшой сдвиг возбуждений. `code_sensitivity.json` содержит
  числа;это не rollout и не доказательство универсальности кодов.
- `python3 -m py_compile` для обоих новых модулей прошёл.
- `.venv/bin/python3 -m pytest -q tests/test_vertical_alternating.py`:
  **2 passed,4,64с**. Проверены отсутствие goal leak в actor,исходные mean
  commands,likelihood,реальный PPO каждого уровня,замороженные E/predictor,
  native reward/timing/code boundary,6-секундный horizon и paired reload.

- Полный `.venv/bin/python3 -m pytest -q` с тем же CPU/IO prefix и локальным
  UDP loopback:**270 passed,1 skipped,6 warnings,352,58с**.
  Лог:`runs/vertical_alternating_pytest.log`. `git diff --check` прошёл.
  Training и pytest завершены;фоновых jobs этого опыта нет.

## Гипотезы быстрого спуска — 2026-11-26

[Сравнительная таблица и отчёт](calm-fast-hypotheses.md).
Исторические source-pinned runtime, reward, observations и checkpoints
не менялись. Два новых скрипта — диагностика;обновлений optimizer сетей0.
Каждая команда с prefix
`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3`:

```bash
scripts/audit_calm_fast_hypotheses.py profiles
scripts/audit_calm_fast_hypotheses.py mechanisms
scripts/audit_calm_fast_hypotheses.py gradients
scripts/audit_calm_fast_feasibility.py
```

- Profiles: **72 native episodes/7200 lower commands**,40,83 с;четыре
  checkpoint×9 задач×train/dev. Дополнительно проверены policy SHA на
  acquire-end/fast-initial. Physical failures0;policy/D и оба optimizer
  проверены неизменными. Числа coarse gate совпали с прежними записями.
- Mechanisms: **21 fork из разных состояний,16 trajectory comparisons,
  4 короткие force-пробы,2 подготовки driven starts**;2710 lower commands,
  18,68 с. Physical failures0. На каждом native шаге проверено совпадение
  MuJoCo acceleration с applied net force/mass минус gravity,rtol/atol1e−9.
  Подача известного кода воспроизводит исходный actor с rtol1e−6/atol1e−7.
- Gradients: **18 новых on-policy episodes/1800 transitions**,12,42 с,
  physical failures0. Frozen D,таймаут bootstrap и raw GAE;policy-term
  gradients с общей нормировкой advantage. Это не PPO optimizer updates
  и не повторное обучение D;веса и состояния обоих optimizer не изменены.
- Feasibility: **64 native candidate/replay rollouts/6400 lower commands**,
  9,80 с;две итерации подбора команд для каждого известного train/dev
  быстрого спуска. У найденных планов failures0,перелёты0;точный native
  повтор q/v с atol1e−12. Верхняя excitation17,36–18,52%,нижняя6,25%,
  прежние delay/activation/series elasticity. Это open-loop witness,
  не обученный навык и не тест устойчивости.

Прямой D reward согласован с environment evaluator с rtol/atol2e−6.
Первый предварительный profiles-прогон остановился на слишком строгом
atol1e−6:scalar/batch float32 GEMM дал разницу1,907e−6;проверена её величина,
уточнён только допуск аудита,затем profiles выполнен полностью заново.
Предварительный запуск добавил900 native commands,не обучение.

Артефакты:`runs/calm_fast_hypotheses/{profiles,mechanisms,gradients,feasibility,comparison}.json`,
одноимённые NPZ,`*_run.json` с timing/source identity.
Логи:`runs/calm_fast_hypotheses_{profiles,mechanisms,gradients,feasibility}.log`.
Существующие upper-search результаты использованы после проверки SHA нижнего,
без повторения прежнего PPO. Generated weights/data не коммитились.

`.venv/bin/python3 -m py_compile scripts/audit_calm_fast_hypotheses.py scripts/audit_calm_fast_feasibility.py`
и `git diff --check` прошли. Полный pytest повторно не запускался:
изменения ограничены audit scripts/docs,существующие physics/timing/reward/
observation/checkpoint implementations не менялись. Все четыре процесса
завершены успешно;причинные A/B обучения по гипотезам3/6 не заявлялись.

## Предыдущий upper action — 25–26 ноября 2026

Протокол и результаты: [calm-code-history.md](calm-code-history.md).
Реализованы изолированный15-входовый adapter и matched zero-channel control.
Проверены причинность/reset, неизменность native physics/reward при одинаковых
действиях, начальных выходов actor/value и optimizer, реальный PPO update,
точные следующие rollout/weights/RMSprop после strict resume.

Все команды с prefix:
`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 ionice -c 3 taskset -c 12,13`.

- `.venv/bin/python3 -m pytest -q tests/test_compact_code_history.py`:
  **1 passed,5,54 с**.
- `.venv/bin/python3 -m pytest -q`: **267 passed,1 skipped,1 failed,
  6 warnings,303,97 с**. Единственный failure — запрет sandbox на локальный
  UDP socket в `tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
- Тот же единственный test с разрешённым loopback socket:
  **1 passed,0,24 с**. Лог полного прогона `runs/calm_code_history_pytest.log`.
- `.venv/bin/python3 -m py_compile src/myo/compact_code_history.py scripts/train_calm_code_history.py`
  и `git diff --check`: прошли.

Основной запуск: `.venv/bin/python3 scripts/train_calm_code_history.py --controller runs/calm_staged_upper/position_focused_lr/best.zip --output runs/calm_code_history --mode both --learning-rate 1e-5 --minimum-steps 32768 --max-steps 65536`.
History завершила32768 новых решений,2560 updates;затем JSON-export
диагностических rows упал на NumPy float32. Checkpoints и PPO не повреждены.
После исправления exporter выполнен тот же runner с `--verify-only`,затем
`--mode control` от того же parent. Control завершила32768/2560 по тому же
plateau. Логи:`runs/calm_code_history.log`,
`runs/calm_code_history_verification.log`,`runs/calm_code_history_control.log`.

Обе ветви **complete**,lower frozen,физических failures0/1092 полных
обучающих episodes. Best/last проверены strict reload и реальными
native эпизодами,метрики воспроизведены точно. В каждой проверке:
best/last×train/dev×обычный/замаскированный вход —64 эпизода/19200 lower
commands. History проверена ещё раз после исправления JSON-export без
новых updates. Все32 behavior rollout каждой ветви сохранены в ignored runs.

Аудит `runs/calm_code_history/analysis.json`:max causal error/reset0,
первый rollout побитно совпадает,все16 paired pass checks одинаковы,
архивные training runners совпадают со своими source SHA. Best остался
parent7/8 оба,last6/8 оба,трудный train-спуск0/68 в каждой ветви.
Это отрицательный результат опыта,не готовый новый motor policy.
В существующий regression test добавлен реальный JSON-export native rows.
Заключительный `.venv/bin/python3 -m pytest -q` с тем же CPU prefix
и разрешённым loopback: **268 passed,1 skipped,6 warnings,326,99 с**.
Лог:`runs/calm_code_history_pytest_final.log`.
Повторные `py_compile` обоих новых модулей и `git diff --check` прошли.
Все процессы обучения и проверки завершены.

## Диагностика закрепления — 2026-11-25

Подробный [разбор LR/reward/credit](calm-temporal-retention.md).
Новый `scripts/audit_calm_temporal_retention.py` не меняет исторические
runtime/физику/reward/serialization. Все запуски последовательные,с prefix
`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3`:

```bash
scripts/audit_calm_temporal_retention.py rewards --output runs/calm_temporal/retention_rewards.json
scripts/audit_calm_temporal_retention.py updates --output runs/calm_temporal/retention_updates.json
scripts/audit_calm_temporal_retention.py gradients --output runs/calm_temporal/retention_gradients.json
```

Каждая строка выполнялась с указанным Python/CPU prefix.
Логи:`runs/calm_temporal_retention_rewards.log`,
`runs/calm_temporal_retention_updates.log`,
`runs/calm_temporal_retention_gradients.log`.

- Rewards:68 физических эпизодов/20400 native commands,60,24 с.
  Все14 исходных каналов состояния и метрики совпали с архивом точно;
  сумма native reward-компонентов совпала с real return с atol1e−12.
  Reward ранжирует успех выше провала в956/960 пар;weights неизменны.
- Updates:141,59 с.32 replay rollout,все2560 reference minibatch updates;
  максимальная разница behavior means=0,конечные weights и RMSprop state
  совпали побитно. Дополнительно320 minibatches в четырёх one-update LR-forks;
  шесть ветвей оценены на16 известных случаях каждая:96 физических эпизодов,
  28800 native commands. Это локальные контроли,не новое длительное обучение.
- Gradients:сравнение fixed200 успешных состояний;nominal band probability
  выросла0,00866%→0,10647%. Раздельные локальные gradients и гипотетический
  OU-mean score посчитаны без optimizer updates. Score проверен конечными
  разностями с rtol/atol1e−7. Это не полное разложение actual PPO gradients.

`.venv/bin/python3 -m py_compile scripts/audit_calm_temporal_retention.py`
и `git diff --check` прошли. Новые изменения ограничены диагностикой
и документацией;полный pytest повторно не запускался. Checkpoints и
исторические source-pinned runtime не переписывались. Все audit jobs завершены.

## Согласованные пробы кодов — 2026-11-25

Реализация и программа опыта — [calm-temporal-exploration.md](calm-temporal-exploration.md).
Все тяжёлые запуски последовательные,с prefix
`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3`.

- `-m pytest -q tests/test_calm_staged_upper.py`:**1 passed**,11,09 с,
  `runs/calm_temporal_test.log`. Проверены тождественное исходное управление
  при z0,условные log_prob/entropy,реальный PPO update и exact resume
  по weights/actions/observations/native state/RMSprop/probe RNG.
- `-m pytest -q`:**266 passed,1 skipped,1 failed**,6 warnings,309,44 с,
  `runs/calm_temporal_pytest.log`. Единственный failure — запрет sandbox
  создавать локальный UDP socket (`PermissionError`),не изменение поведения.
- `-m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`
  вне sandbox с тем же CPU prefix:**1 passed**,0,24 с,
  `runs/calm_temporal_udp_test.log`. Остальные проверки заново не повторялись.
- `-m py_compile src/myo/compact_temporal_exploration.py scripts/experiment_calm_temporal_probe.py`
  и `git diff --check` прошли.

Read-only сравнение,без обучения:
`scripts/experiment_calm_temporal_probe.py probe --controller runs/calm_staged_upper/position_focused_lr/best.zip --output runs/calm_temporal/probes --repetitions 64`.
Лог:`runs/calm_temporal_probes.log`. Завершено:256 sampled эпизодов/76800 native
commands;дополнительно48 baseline эпизодов/14400 команд. Таймер двух новых
ветвей249,72 с,без предварительного parent baseline.0 физических срывов,
веса неизменны,0 training updates.
Iid успехи1/64+2/64;коррелированные19/64+24/64. При z0 обе ветви совпадают
с parent по7/8 train/dev и RMSE0,747/0,624 мм.

Завершено PPO-продолжение:
`scripts/experiment_calm_temporal_probe.py train --controller runs/calm_temporal/probes/persistent/initial.zip --output runs/calm_temporal/persistent --learning-rate 0.00001 --max-steps 32768 --minimum-steps 32768`.
Лог:`runs/calm_temporal_persistent.log`;прежний CPU prefix,нижний frozen,
reward/gate прежние.32768 новых upper decisions/163840 обучающих native
commands,799,91 с,2560 принятых updates,20/68 successful train down,
last6/8 train/dev. Best остался parent7/8 оба.

Matched контроль с теми же аргументами,но
`--controller runs/calm_temporal/probes/iid/initial.zip --output runs/calm_temporal/iid`:
32768 новых решений/163840 обучающих native commands,786,71 с,
2560 принятых updates,1/68 successful train down,last5/8 train и7/8 dev.
Лог:`runs/calm_temporal_iid.log`. Обе ветви завершены по
`train_development_plateau` после минимальных32768 решений и16 stale checks;
LR1e−5,0 физических срывов,lower immutable. Оценка full train/dev выполнялась
отдельно каждые2048 решений;эти read-only команды не входят в training budget.

Strict reload обоих `last.zip` через `load_probe` и `evaluate_probe`:
все train/dev метрики точно совпали с last summary;hashes неизменны,
оба best имеют исходные weights.32 дополнительных физических эпизода,
`runs/calm_temporal/verification.json`. Запуски завершены,исходное демо сохранено.
`scripts/audit_calm_temporal_credit.py --run runs/calm_temporal/persistent --output runs/calm_temporal/persistent_credit.json`
и аналогичный `--run runs/calm_temporal/iid --output runs/calm_temporal/iid_credit.json`
описали сохранённые GAE/условные score. Это не фактический minibatch gradient.
Повторный py_compile всех трёх новых Python файлов и `git diff --check` прошли.

## Поиск большого спуска верхним — 2026-11-24

Read-only диагностика,полный отчёт — [calm-upper-discovery.md](calm-upper-discovery.md).
Оба запуска последовательные,один Torch thread;полный CPU prefix:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/audit_calm_staged_upper_discovery.py \
  --constant runs/calm_staged_upper/position_focused_lr/best.zip \
  --conditional runs/calm_staged_upper/state_initial.zip \
  --repetitions 64 --output runs/calm_staged_upper/discovery64

env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/probe_calm_staged_downward_search.py \
  --controller runs/calm_staged_upper/position_focused_lr/best.zip \
  --output runs/calm_staged_upper/downward_search_exact
```

Первый:256 эпизодов/76800 native commands,0 полных успехов,0 физических
срывов;частичный train максимум87,8% в допуске. Второй:60 эпизодов/18000
native commands,47,72 с. Координата0,1 на1 с,затем исходная сеть:
train90,9%/dev100%,gate пройден;baseline77,8%/83,0%. Полный дисконтированный
return также выше. Веса upper/lower неизменны,0 training updates.
Логи:`runs/calm_staged_upper_discovery64.log`,
`runs/calm_staged_upper_downward_search_exact.log`.
Предварительный `downward_search/` отличался epsilon на границе окна оценки;
повтор `downward_search_exact/` использует прежний gate без epsilon.
Прямое сравнение обеих baseline-траекторий с
`runs/calm_staged_upper/reward_audit/ppo_traces.npz`:max abs delta=0.

`.venv/bin/python3 -m py_compile scripts/probe_calm_staged_downward_search.py`
и `git diff --check` прошли. Новые изменения ограничены диагностическим
скриптом и документацией;runtime/физика/reward/контракты не менялись,
полный pytest заново не запускался. Заданные вмешательства не являются
PPO-выборками или новым выученным управлением. Подробных исторических
rollouts недостаточно для вывода о закреплении успехов при прошлом обучении.

## Верхний над staged lower — 2026-11-24

`.venv/bin/python3 -m pytest -q tests/test_calm_staged_upper.py`:
**1 passed**,8,14 с. Лог:`runs/calm_staged_upper_test.log`.
На fixture normalized tempo9 проверены строгая загрузка,экспорт выбранных
train-кодов с прежними возбуждениями,immutable lower,пустые верхние optimizer
и value statistics,реальный верхний PPO update и точный следующий update
после strict resume по actions,weights,native state/RMSprop.
`python3 -m py_compile` новых audit/probe/preparation/test и `git diff --check` прошли.

`scripts/audit_calm_staged_primitives.py --output runs/calm_staged_upper/audit`:
288 episodes/16650 commands,0 failures,66,9 с;policy/D hashes неизменны.
`scripts/probe_calm_staged_chart.py --output runs/calm_staged_upper/chart`:
27 episodes/2700 commands,0 failures,chart из0 монотонен в измеренных9 точках.
Все команды с prefix `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3`.
Эти проверки не являются обучением upper или успехом управления задачей.
Полный pytest выполнен отдельно,до тяжёлого обучения:
**267 passed,1 skipped**,6 warnings,340,38 с.
Лог:`runs/calm_staged_upper_pytest.log`;локальный UDP тесту разрешён вне sandbox,
CPU-ограничение сохранено. Это проверки реализации,не результат моторного обучения.
Подготовлен fresh snapshot `runs/calm_staged_upper/initial.zip`,затем запущен
`train_calm_compact_upper_velocity.py --resume .../initial.zip --stage 0 --learning-rate 0.0003 --max-steps 32768 --minimum-steps 32768 --rollout-steps 1024 --gae-lambda 0.95 --output runs/calm_staged_upper/position0`.
Лог:`runs/calm_staged_upper_position0.log`. Lower/E/predictor frozen,
у верхнего отдельные новые RMSprop/value statistics. Это начало опыта,
а не подтверждение освоения upper-задач.

Продолжения и read-only физические сравнения записаны в
[calm-staged-upper.md](calm-staged-upper.md). Первые семь ветвей завершены:
229376 actual upper decisions,1146880 native lower commands;
лучший122880 проходит7/8 train и development,RMSE dev0,624 мм.
Большой step вниз медленный;полный stage0 не подтверждён. Нижний неизменен.
Read-only reward ranking и Beta CDF не являются новыми обучающими запусками.

После диагностики добавлена отдельная conditional Beta policy с расширением
распределения при большой текущей ошибке. Исторические source-pinned файлы
не менялись. Повторный focused test с прежним CPU prefix:
`.venv/bin/python3 -m pytest -q tests/test_calm_staged_upper.py` —
**1 passed**,11,61 с,лог `runs/calm_staged_upper_state_test.log`.
Тест дополнен проверкой consistent rollout/PPO log_prob/entropy,сохранения
mean и near-goal variance,расширения far-goal variance,реального conditional
PPO и exact next update после strict resume по weights/actions/native state
и RMSprop. Полный pytest запущен отдельно до обучения новой ветви,
лог `runs/calm_staged_upper_state_pytest.log`.
Полный повтор завершён: **267 passed,1 skipped**,6 warnings,412,32 с.
Для localhost UDP использовано то же разрешённое выполнение вне sandbox,
CPU prefix сохранён. `py_compile` новых policy/preparation/audit и
`git diff --check` прошли. Миграция best122880→`state_initial.zip`:
веса upper/lower неизменны;запущена `position_state` с прежним velocity
trainer,LR1e−5,lambda0,95,reward scale0,02,без глобального `--concentration`,
который заменил бы conditional policy на историческую constant-temperature.

Все9 upper-ветвей завершены,итоговая стоимость296960 actual upper decisions
и1484800 native lower commands,7948,78 с trainer elapsed (без initial eval,
pytest и аудитов). Лучший по development остаётся122880,7/8 train/dev,
0,624 мм;последняя conditional LR5e−5 ветвь остановлена157696 по четырём
независимым stale checks после34816 новых решений. Её train RMSE снизился
0,747→0,724 мм,но полного gate нет. Stage1 не запускался.

С тем же CPU prefix фактически выполнены:

- `scripts/probe_calm_staged_feasibility.py --output runs/calm_staged_upper/feasibility`:
  28 episodes/8400 native commands,8/8 position-задач train/dev,0 failures,
  lower неизменен;полные14 задачи проходят8/14 оба.
- `scripts/audit_calm_staged_upper_reward.py --controller runs/calm_staged_upper/position_focused_lr/best.zip --output runs/calm_staged_upper/reward_audit`:
  16 readonly episodes;успешный witness получает больше reward на обоих
  трудных спусках,upper/lower неизменны. Это не обучение и не final test.
- `scripts/audit_calm_staged_upper_exploration.py --controller runs/calm_staged_upper/position_focused_lr/best.zip --output runs/calm_staged_upper/action_probability`:
  conditional Beta CDF в mean-visited состояниях,2 коротких native прогона,
  weights неизменны. Вероятность отдельной coordinate<0,1≈9,82e−9/4,84e−11;
  это не вероятность полной траектории.
- `scripts/audit_calm_staged_upper_discovery.py --constant runs/calm_staged_upper/position_focused_lr/best.zip --conditional runs/calm_staged_upper/state_initial.zip --output runs/calm_staged_upper/discovery`:
  32 frozen sampled episodes,одинаковые learned weights,seeds9000–9007,
  успех трудного спуска0/8 train и0/8 dev для обоих распределений.
  Никакого обучения/подбора training seed;малый probe не доказывает невозможности.
- `scripts/demo_calm_compact.py --controller runs/calm_staged_upper/position_focused_lr/best.zip --seconds 12 --mode hold`:
  600 commands,0 failures,0 restarts,RMSE hold0=1,211 мм.
  GUI в этом запуске не проверялся. Лог:`runs/calm_staged_upper_demo_smoke.log`.

Попытка дополнительного matplotlib-графика закончилась `ModuleNotFoundError`:
matplotlib отсутствует в `.venv`;график не создан. Физические q/v traces
сохранены в NPZ и дополнительно экспортированы в CSV для двух трудных спусков
в `runs/calm_staged_upper/reward_audit/`. Пакеты для необязательного графика
не устанавливались. `py_compile` новых diagnostic scripts и `git diff --check`
проверены отдельно;physics/runtime после полного pytest не менялись.

## Увеличение warm D budget — 2026-11-24

Добавлена явная миграция checkpoint через `scripts/extend_calm_d_budget.py`;
исторические source-pinned runtime/runner файлы не менялись.
`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 -m pytest -q tests/test_calm_d_budget.py`:
**1 passed**,5,75 с. Лог:`runs/calm_d_budget_test.log`.
Проверены неизменные веса/оба optimizer/value count/native observation,
strict resume и реальные D-only updates сверх старого лимита с точным
совпадением прямого продолжения по D weights/Adam/RNG. Parent ZIP сохранён.
Первый вариант фикстуры предполагал непустой Adam после короткого неудачного
fit, но тот штатно восстановил лучший update0 с пустым Adam. В фикстуру
добавлен реальный D update на эталонных парах до основного обновления;
runtime best-selection не менялся.
`python3 -m py_compile scripts/extend_calm_d_budget.py tests/test_calm_d_budget.py`
и `git diff --check` прошли. Полный прогон с тем же ресурсным prefix:
`.venv/bin/python3 -m pytest -q` — **266 passed,1 skipped**,6 warnings,
303,52 с. Лог:`runs/calm_d_budget_pytest.log`. Для локального UDP теста
использован доступ за пределами sandbox; CPU-ограничение сохранено.

Реальная миграция `last.zip`→`runs/calm_staged_normalized_extended/start.zip`
выполнена на5120 transitions: только maximum_updates8192→32768.
После завершения тестов запущен прежний runner с `--resume` от этого ZIP,
output `runs/calm_staged_normalized_extended/seed0`, лог
`runs/calm_staged_normalized_extended_seed0.log`. Данные исходного запуска
сохранены; увеличение действует на текущем warm, последующие budgets прежние.

Продолжение доведено до штатного завершения:196608 native transitions,
`train_development_plateau`,без нового D-quality failure. На исходных5120
D прошёл прежний QA за20384 дополнительных updates при фиксированных E/actor.
Warm/shape завершены на32768/65536,value count переносится до196608.
Основные7 дважды7/7 train/development на114688 и122880. Расширенный9 проходил
9/9,но не сохранился после продолжения широкого исследования;last5/9 оба.
Стоимость всей линии от0:125856 D updates,≈97,8 мин без тестов.
Manifest `elapsed_s` отражает только подготовку;для полной стоимости добавлены
исходный запуск1193,84 с и child controller1242,66 с к новым3432,84 с.

После завершения обучения выполнена read-only native оценка best122880:
низкоприоритетный `.venv/bin/python3 -` с `train_calm_staged.load(...,resume=False)`,
`evaluate_calm_lower_clips.evaluate_clips` и `tempo_bank(0,split)` для train/validation.
**9/9 оба**,RMSE2,220685/2,273421 мм. Policy/D hashes до/после совпали,
value count122880,обновлений весов/optimizer не было;final test не открывался.
Артефакт `runs/calm_staged_normalized_extended/seed0/best_evaluation.json`
содержит case-level peak/first90/overshoot. Fast-коды в3/4 пар медленнее обычных;
phase-free gate не означает освоения заданного темпа. [Отчёт](calm-d-budget-extension.md).

## Нормировка value с начала подготовки — 2026-11-23

По решению владельца [версия3 протокола](calm-staged-protocol.md) использует
value normalization с первого rollout, без сброса статистики между стадиями.
`.venv/bin/python3 -m pytest -q tests/test_calm_preparation_value.py`:
**1 passed**,12,00 с. Реальные warm/shape PPO/D updates, normalized loss и
count с первого rollout, strict resume обоих этапов, перенос в canonical7
без сброса statistics/изменения V; frozen predictor сохранён.
Лог:`runs/calm_preparation_value_test.log`.
`python3 -m py_compile` новых module/runner и `git diff --check` прошли.
Полный `.venv/bin/python3 -m pytest -q` с доступом к локальному UDP:
**264 passed,1 skipped,1 failed**,6 warnings,296,78 с.
Лог:`runs/calm_preparation_value_pytest.log`. Единственный сбой нового теста:
он требовал принятого PPO update в каждом коротком rollout, включая
допустимый exact-KL rejection на canonical handoff при большом fixture LR.
В фикстуре зафиксирован seed, LR этапов согласован с production, условие
обязательного принятия оставлено для первого реального warm update;
нормировка/статистика/strict resume проверяются на всех шагах.
Runtime KL guard не менялся.
Повтор нового и соседнего исторического тестов:
`.venv/bin/python3 -m pytest -q tests/test_calm_preparation_value.py tests/test_calm_historical_staged.py`:
**2 passed**,33,55 с. Лог:`runs/calm_preparation_value_recheck.log`.
Все265 выполняемых сценариев прошли в совокупности этих команд;
это не один успешный полный прогон.

После проверок запущена новая попытка с нуля:
`scripts/train_calm_normalized_staged.py --output runs/calm_staged_normalized/seed0`.
Лог:`runs/calm_staged_normalized_seed0.log`. Один Torch/BLAS thread,
nice19,ionice idle,affinity12,13. Value normalization включена до первого
rollout, статистика начинается с count0 и переносится между стадиями.
Запуск наблюдался до штатного выхода:5120 transitions,1193,84 с,
400 accepted PPO updates,28256 D updates с bootstrap/recovery.
Сохранённая статистика value count5120,mean0,192800,std2,273892.
Статус `complete`,причина `discriminator_quality_failure` после8192+8192
D updates при фиксированных E/actor;real92,31%,wrong73,89%,ranking92,52%.
Это непрохождение QA по бюджету восстановления,не доказанное плато:
последняя D trace продолжала улучшаться. Checkpoint `last.zip` и
`d_failure_5120.zip` сохранены в каталоге запуска;следующие стадии не начаты.
Итоговый JSON и ZIP data прочитаны стандартной библиотекой,процесс завершился;
runtime исходники и QA пороги при наблюдении не менялись.

Предыдущая версия2 сохранена в `runs/calm_staged_historical/seed0`:
3072 transitions, `warm_quality_failure` после дополнительного D-only fit.
Она не является успешным протоколом и не подтверждает необходимость
отложенной value normalization.

## Поэтапный протокол CALM — 2026-11-23

План: [calm-staged-protocol.md](calm-staged-protocol.md).
`.venv/bin/python3 -m pytest -q tests/test_calm_staged_protocol.py`:
**2 passed**,25,09 с. Проверены фазовые решения, рекорды/plateau/gate,
реальный PPO/D update, сохранение weights/RMSprop/value statistics/FIFO
при смене стратегии, накопительный7→9 и точное следующее обновление после
strict resume. Лог:`runs/calm_staged_targeted.log`.
`python3 -m py_compile` новых runner/protocol и `git diff --check` прошли.
Полный `.venv/bin/python3 -m pytest -q`: **262 passed,1 skipped,1 failed**,
6 warnings,294,05 с. Единственный сбой — запрет создания локального UDP socket
в sandbox у `test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
Его отдельный повтор с доступом к локальному сокету: **1 passed**,0,24 с.
Логи:`runs/calm_staged_pytest.log`, `runs/calm_staged_udp_test.log`.
Таким образом, все263 выполняемых проверки прошли в двух командах;
это не заявляется одним успешным полным прогоном.

Основной запуск с нуля: `scripts/train_calm_staged.py --output runs/calm_staged/seed0`,
без фиксированного transition cap. Лог:`runs/calm_staged_seed0.log`.
Один Torch/BLAS thread,nice19,ionice idle,affinity12,13.
Версия1 завершилась на17408 transitions: train3/7,development1/7,
RMSE6,96/7,93 мм;1277 accepted PPO updates,18912 D attempts с recovery,
823,35 с. Причина `discriminator_quality_failure`, не policy plateau:
после дополнительного D-only real100%,wrong81,22%,ranking99,16%.
Фазы закрепления/fast этой версии не запускались.

Версия2 возвращает историческую подготовку фаз и позднюю нормировку value.
`.venv/bin/python3 -m pytest -q tests/test_calm_historical_staged.py`:
**1 passed**,28,62 с. Пройден реальный raw PPO/D update, последующие
переносы raw→coverage→canonical→normalized, сохранение policy/state,
отсутствие скачка V и exact resume следующего PPO/D update.
Первый вариант fixture ошибочно ожидал непустой Adam после исторического
`transfer_coverage`, который намеренно создаёт новый Adam D; исправлено
ожидание теста, runtime алгоритмы не менялись.
Лог:`runs/calm_historical_staged_test.log`.
Повторный полный `.venv/bin/python3 -m pytest -q` с доступом к локальному UDP
socket: **264 passed,1 skipped**,6 warnings,352,60 с.
Лог:`runs/calm_historical_staged_pytest.log`.
`python3 -m py_compile` новых scripts/protocol и `git diff --check` прошли.

Версия2 запущена с нуля:
`scripts/train_calm_historical_staged.py --output runs/calm_staged_historical/seed0`.
Manifest:`runs/calm_staged_historical/seed0/summary.json`, общий лог
`runs/calm_staged_historical_seed0.log`; отдельные child logs лежат рядом
с их каталогами. Ресурсный prefix прежний: один Torch/BLAS thread,nice19,
ionice idle,affinity12,13. Готовность нового lower пока не установлена.
Начальный QA D второй версии пройден за3264 updates, затем начат PPO warm.

## Аудит протоколов CALM — 2026-11-23

[Отчёт](calm-training-protocol-audit.md).
`.venv/bin/python3 scripts/audit_calm_training_lineage.py` успешно прочитал
14 журналов и JSON data завершённых ZIP, проверил их SHA по metadata.
Артефакт: `runs/calm_protocol_audit/report.json`. Подтверждены initial/final
счётчики, LR, концентрации Beta, состояние value normalization и before/after
PPO diagnostics. Сети не загружались, native stepping/обновления не выполнялись.
Исторические runtime/runner исходники не менялись. Аудит и документация
не являются новым обучением или доказательством причинности между запусками.
`git diff --check` и `.venv/bin/python3 -m py_compile scripts/audit_calm_training_lineage.py`
прошли. Повторный полный pytest для чтения журналов и правок документации
не запускался; результаты последнего полного прогона приведены ниже.

## Matched fresh7/fresh9 — 2026-11-23

Протокол:[calm-repertoire-ab.md](calm-repertoire-ab.md).

- `.venv/bin/python3 -m pytest -q tests/test_calm_repertoire_ab.py`:
  **1 passed**,60,17 с. Initial policy/E/D/frozen predictor,RNG и D input
  buffers совпадают;общие7 initial native evaluations одинаковы. Обе ветви
  выполняют реальный PPO/D update,strict resume воспроизводит следующий
  update,банки7/9 и физическое состояние. Лог:`runs/calm_repertoire_ab_targeted.log`.
- Полный `.venv/bin/python3 -m pytest -q` с локальным UDP socket:
  **261 passed,1 skipped**,6 warnings,253,47 с.
  Лог:`runs/calm_repertoire_ab_pytest.log`.
- `git diff --check`,`python3 -m py_compile scripts/train_calm_repertoire_ab.py`
  прошли. Runtime source-pinned модули не редактировались.

Все команды выполнялись с одним Torch/BLAS thread,nice19,ionice idle,
affinity12,13. А завершён по budget131072:best2/7+2/7,last2/7+0/7,
10240 accepted PPO updates; Б завершился на36864 по D QA,0/9,
2880 accepted PPO updates,36896 D attempts с bootstrap512. Подробные результаты
в протоколе; сопоставление с исторической цепочкой — в аудите выше.

## Совместный старт обычных и ускоренных навыков — 2026-11-23

Протокол:[calm-tempo-joint.md](calm-tempo-joint.md). Все9 навыков используют
прежний общий phase-free gate;скорость и торможение —отдельные метрики.

- `.venv/bin/python3 -m pytest -q tests/test_calm_tempo_joint.py tests/test_vertical_calm_tempo.py`:
  **2 passed**,18,80 с. Проверены fresh E/actor/critic/D без накопленных
  optimizer/value statistics,неизменный pretrained physical encoder,
  оценка всех9 по одинаковому критерию,strict save/load. Прежняя регрессия
  реального PPO/D update/resume также проходит.
- Полный `.venv/bin/python3 -m pytest -q` с доступным локальным UDP socket:
  **260 passed,1 skipped**,6 warnings,190,45 с.
  Лог:`runs/calm_tempo_joint_pytest.log`.
- `git diff --check` и `python3 -m py_compile` двух runner/evaluator файлов
  прошли. Эти проверки не доказывают освоение ускоренных движений.

Все команды с одним Torch/BLAS thread,nice19,ionice idle,affinity12,13.
Запуски обучения завершены/остановлены;готового ускоренного репертуара нет.

- `scripts/train_calm_tempo_joint.py --output runs/calm_tempo_joint/fresh`:
  сохранено87040 transitions,6800 принятых PPO updates,train/dev0/9.
  Прерван намеренно для явной широкой пробы;это не plateau/cap failure.
  Лог:`runs/calm_tempo_joint_fresh.log` содержит соответствующий SIGINT.
- `scripts/migrate_calm_tempo_joint_exploration.py --controller runs/calm_tempo_joint/fresh/last.zip --output runs/calm_tempo_joint/broad_initial`:
  реальные checkpoint проверены на сохранение mean,weights,physical state,
  FIFO и strict load;Beta729→1,std≈0,0037/0,0033→0,0952/0,0841.
- `scripts/train_calm_tempo_joint.py --resume runs/calm_tempo_joint/broad_initial/initial.zip --max-steps 65536 --output runs/calm_tempo_joint/broad`:
  ещё29696 transitions,2320 принятых PPO updates,train/dev0/9,RMSE24,86/25,45 мм.
  Остановка `discriminator_quality_failure`,последний fit8192 попытки,
  не готовность policy и не доказанное плато. Лог:`runs/calm_tempo_joint_broad.log`.
- `scripts/evaluate_calm_tempo_joint.py --controller runs/calm_tempo/stage0/best.zip --output runs/calm_tempo_joint/previous_retained_complete`:
  mean gate9/9 train/dev,но темп новых кодов не улучшен устойчиво.
  Сохранены JSON/NPZ/CSV,policy/D weights unchanged. Первый запуск helper
  завершился `ModuleNotFoundError: matplotlib` после сохранения метрик;
  необязательная отрисовка удалена,повтор полностью завершён без новой зависимости.
- В обоих обучениях `ValueSettings(normalized=True)`,physical predictor
  frozen,финальный test не открывался. Старый upper не заменялся.

Команды Python запускаются через `.venv/bin/python3` с указанными выше
CPU/thread/nice ограничениями. Полный отчёт,разделение gate/темпа и пределы
вывода:[calm-tempo-joint.md](calm-tempo-joint.md). Все jobs этой серии завершены.

## Два быстрых нижних навыка — 2026-11-22

Протокол:[calm-tempo-skills.md](calm-tempo-skills.md).

- `.venv/bin/python3 -m pytest -q tests/test_vertical_calm_tempo.py`:
  **1 passed**,10,61 с;native reset/reference sampling включают старые7 и
  новые2,политика обновляется,реальные D-fit попытки выполняются,строгий
  resume воспроизводит следующий PPO/D update. Physical predictor frozen.
- Полный `.venv/bin/python3 -m pytest -q` с доступным локальным socket:
  **259 passed,1 skipped**,6 warnings,205,33 с. Лог
  `runs/calm_primitives/pytest_tempo_full.log`.
- `.venv/bin/python3 -m py_compile src/myo/vertical_calm_tempo.py scripts/train_calm_tempo.py tests/test_vertical_calm_tempo.py` прошёл.
- `scripts/train_calm_tempo.py --max-steps 65536 --output runs/calm_tempo/stage0`:
  65536 новых native transitions,5120 accepted PPO minibatch updates,2560 D updates
  включая bootstrap.691,92 с wall с bootstrap/initial evaluation;
  stop `step_cap`,monitor stale3.
  Fast0/2 в обоих наборах;best239616 сохраняет old7/7 обоих наборов,last6/7 и6/7.
  Исходная архитектура/физика/нормировка награды прежние,новый dataset9 и
  отдельный schema/SHA. Применён прежний CPU/thread/nice prefix.
- `scripts/migrate_calm_tempo_exploration.py --controller runs/calm_tempo/stage0/best.zip --output runs/calm_tempo/wide_initial`:
  distribution729→81,weights/mean/native observation неизменны;реальный
  strict roundtrip нового checkpoint и его распределения прошёл.
- `scripts/train_calm_tempo.py --resume runs/calm_tempo/wide_initial/initial.zip --max-steps 32768 --output runs/calm_tempo/wide`:
  фактически8192 новых transitions,640 accepted PPO minibatch updates,1056 D updates
  включая повторный bootstrap.102,16 с с initial evaluation;
  stop `plateau_after_exploration_probe`.
  Old3/7 train/dev,fast0/2. Это отдельная ветвь от retained best,
  не продолжение ухудшившегося last;вариант не принят.
- `scripts/audit_calm_tempo_reward.py` на initial198656 и snapshot222208:
  0 updates,4 train/dev пары каждый,идеальные fast windows выше2×/3×
  time-dilated по full/active reward. Это не physical controllability test.
- `scripts/probe_calm_tempo_sampling.py --controllers runs/calm_tempo/stage0/best.zip runs/calm_tempo/wide_initial/initial.zip runs/calm_tempo/wide/last.zip --output runs/calm_tempo/sampling_probe`:
  24 native эпизода/2400 команд,0 updates,mean и3 фиксированных paired seeds
  для двух fast reference. Все0/8 по fast gate;sampled81 даёт пики25–44 мм/с,
  но переноса с устойчивым торможением нет. Это не аудит всех исторических PPO samples.
- `scripts/demo_calm_compact.py --controller runs/calm_primitives/upper_motion_lambda1_finish/last.zip --mode fast_up --amplitude-mm 6 --period 4.8 --seconds 6`:
  300 native команд,0 physical failure,0 рестартов,RMSE1,509 мм за весь эпизод.
  Повторяет известный train профиль;не открывает held-out test и не
  объявляет fast_up пройденным. GUI не проверено.
- Дополнительные migration/reward/sampling scripts прошли `py_compile`;
  `git diff --check` и whitespace check новых файлов прошли.

Серия остановлена на неосвоенном быстром lower. Upper на5 кодах не обучался,
test новых motion целей закрыт. Проверенные исходные lower/upper не заменены.

## Продолжение compact upper на движениях — 2026-11-22

Протокол и таблицы: [calm-compact-motion.md](calm-compact-motion.md).
Все main training jobs сохраняют ограничение affinity12,13, один поток
PyTorch/BLAS, nice19,ionice idle. Lower immutable, верхний100 мс/мышцы20 мс,
физика variant4/1 кг/задержка40 мс. Новые motion test случаи не открыты.

Последовательные запуски, с тем же CPU prefix, что ниже:

```bash
.venv/bin/python3 scripts/train_calm_compact_upper_horizon.py --resume runs/calm_primitives/upper_motion_coverage/initial.zip --stage 1 --learning-rate .0001 --max-steps 65536 --output runs/calm_primitives/upper_motion_lr100
.venv/bin/python3 scripts/train_calm_compact_upper_extended.py --resume runs/calm_primitives/upper_motion_lr100/last.zip --stage 1 --learning-rate .0001 --minimum-steps 32768 --max-steps 65536 --output runs/calm_primitives/upper_motion_extended100
.venv/bin/python3 scripts/train_calm_compact_upper_focused.py --resume runs/calm_primitives/upper_motion_extended100/best.zip --stage 1 --learning-rate .0001 --concentration 9 --minimum-steps 32768 --max-steps 65536 --output runs/calm_primitives/upper_motion_focused9
.venv/bin/python3 scripts/train_calm_compact_upper_velocity.py --resume runs/calm_primitives/upper_motion_extended100/best.zip --stage 1 --learning-rate .0001 --velocity-scale .02 --minimum-steps 32768 --max-steps 65536 --output runs/calm_primitives/upper_motion_velocity020
.venv/bin/python3 scripts/train_calm_compact_upper_velocity.py --resume runs/calm_primitives/upper_motion_velocity020/best.zip --stage 1 --learning-rate .00005 --velocity-scale .02 --gae-lambda 1 --minimum-steps 32768 --max-steps 65536 --output runs/calm_primitives/upper_motion_lambda1
```

A/B/C завершены:8192+61440+32768+65536 новых upper decisions. Lambda1 прошёл40960 сохранённых новых upper decisions,последний13/14 train,
14/14 dev;остановлен по4 stale checks. Лучший dev204800:12/14 train,14/14
dev,0,391 мм;последний223232:13/14,14/14,0,597 мм. Полного gate нет. Для новой
награды velocity scale0,02 отдельный schema/SHA; обучение не скрывает смену
objective под старым contract. Концентрация Beta сохраняет mean до updates.

Фактические проверки и диагностика:

- Targeted `tests/test_vertical_calm_compact.py`:1 passed9,11 с для
  concentration adapter;1 passed14,59 с после velocity reward adapter.
  Позже проверенный, но не использованный в training input-scaling prototype
  убран из рабочего кода; эти прототипные проверки не являются motor results.
- `scripts/audit_calm_compact_velocity_input.py`: причинные counterfactual
  q/v цели, unchanged weights; отдельно RMSprop moments. Actor eps suppression
  не подтверждено:median RMS/(RMS+eps)0,991/0,988 для q/v колонок.
- `scripts/audit_calm_compact_lag.py` на best124928:6 dev эпизодов/1800
  native команд;отставание формы0,44–0,56 с при близком размахе.
- `scripts/audit_calm_compact_fast_motion.py --controller runs/calm_primitives/upper_motion_lambda1/best.zip --output runs/calm_primitives/fast_motion_audit`:
  зафиксирован snapshot192512,4 train/dev эпизода и36 локальных constant-code
  branches по0,5 с. Upper/lower weights неизменны, no test; оба быстрых dev
  случая pass,оба train fail. Не является глобальным speed bound.
- `scripts/probe_calm_compact_velocity_gain.py --controller runs/calm_primitives/fast_motion_audit/controller.zip --output runs/calm_primitives/fast_velocity_gain_probe`:
  30 train-only эпизодов/9000 native команд,0 updates. Ручные входные gains
  1/1,25/1,5/2/3 дают4/4/4/5/4 motion pass из6;быстрое опускание проходит
  при2/3. Дополнительные `--gains 2.25 2.5` (output
  `runs/calm_primitives/fast_velocity_gain_fine_probe`) дали6/6 train motion
  каждая,12 эпизодов/3600 команд. Это положительное свидетельство выполнимости
  быстрых задач тем же lower,но ручные модификации, не результат PPO.
- `scripts/demo_calm_compact.py --controller runs/calm_primitives/upper_motion_velocity020/best.zip --mode sine --amplitude-mm 5 --period 5.2 --seconds 6`:
  300 native команд,0 failures,0 auto resets,RMSE0,788 мм по всем6 с,
  deterministic/no exploration. Это headless проверка; GUI/клавиши вручную
  не проверены. CLI содержит opt-in `--view`,default демо не заменён.
- `.venv/bin/python3 -m py_compile` новых motion module/scripts/test и
  `git diff --check` прошли; whitespace untracked motion files проверен отдельно.
  Полный `.venv/bin/python3 -m pytest -q`:257 passed,1 skipped,1 failed
  (UDP socket запрещён песочницей),6 warnings,227,01 с. Тот же один loopback
  test повторён с доступным локальным сокетом:1 passed,0,20 с. Суммарно
  **258 passed,1 skipped**;новых регрессий не найдено. Логи
  `runs/calm_primitives/pytest_motion_full.log` и `pytest_motion_udp.log`.

При техническом прерывании lambda1 последний полный219136 сохранён;
продолжение без диагностической обёртки:

```bash
.venv/bin/python3 scripts/train_calm_compact_upper_velocity.py --resume runs/calm_primitives/upper_motion_lambda1/last.zip --stage 1 --learning-rate .00005 --velocity-scale .02 --gae-lambda 1 --minimum-steps 0 --max-steps 32768 --output runs/calm_primitives/upper_motion_lambda1_finish
```

Minimum0 не отменяет исходные32768:к219136 та же lineage уже прошла36864
новых решений;исторические records/stale сохранены.4096 дополнительных,
34 accepted minibatch updates,119,29 с без initial evaluation;остановка
по4 stale checks. Диагностический profiling run до этого завершился
segfault при faulthandler dump;причина не установлена,checkpoint из
неполного запуска не используется. Обычное продолжение и полный pytest
после него завершились штатно. Физика/source-pinned модули не редактировались.

- `scripts/audit_calm_compact_tempo.py --output runs/calm_primitives/tempo_code_audit`:
  27 native эпизодов/2700 команд,0 training updates,upper/lower hashes сохранены.
  Короткие duration0,7/0,5 —невиданные ранее inputs старого E;вместо
  ускорения наблюдаются меньшие скорости и недоходы. Это проверка
  обобщения encoder/executor,а не обучение новых быстрых навыков.

## Малый adversarial lower и верхнее управление — 2026-11-22

Протокол: [calm-compact-hierarchy.md](calm-compact-hierarchy.md).
Новые opt-in файлы не меняют исторические source-pinned checkpoints.
Все тяжёлые запуски: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`,
`nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3`.

- `scripts/audit_calm_primitives.py --output runs/calm_primitives/small_audit`:
  182 native эпизода/10850 команд,0 срывов,39,8 с; policy/E/D weights неизменны.
  Все7 известных train-кодов, пять равновесных стартов, реальные переключения
  после400 мс движения с сохранением FIFO/активации/упругости.
- `scripts/probe_calm_compact_chart.py --output runs/calm_primitives/chart_audit`:
  27 эпизодов/2700 команд,0 срывов,7,04 с; промежуточные коды проверены отдельно.
- `.venv/bin/python3 -m pytest -q tests/test_vertical_calm_compact.py`:
  **1 passed**,4,86 с. Композиция E→actor совпадает с прямой подачей фиксированного
  кода; цель не попадает в lower; повтор5×20 мс физически эквивалентен одному100-мс
  upper шагу. Реальный PPO update, lower frozen, value statistics и следующий
  optimizer update после strict resume воспроизводятся точно.
- `.venv/bin/python3 -m pytest -q`: **257 passed,1 skipped**,6 warnings,158,41 с;
  один UDP loopback test заблокирован песочницей `PermissionError`.
  Он повторён отдельно с разрешённым локальным сокетом:
  `tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`
  — **1 passed**,0,20 с. Суммарно **258 passed,1 skipped**.
  Полный лог: `runs/calm_primitives/pytest.log`.
- `python3 -m py_compile` для новых module/audit/chart/training scripts и
  `git diff --check` прошли.

Основные запуски (каждый отдельный output directory,последовательно):

```bash
.venv/bin/python3 scripts/train_calm_compact_upper.py --output runs/calm_primitives/upper_stage0
.venv/bin/python3 scripts/train_calm_compact_upper.py --resume runs/calm_primitives/upper_stage0/last.zip --learning-rate 0.0003 --max-steps 16384 --output runs/calm_primitives/upper_lr_probe
.venv/bin/python3 scripts/train_calm_compact_upper.py --resume runs/calm_primitives/upper_lr_probe/last.zip --max-steps 16384 --output runs/calm_primitives/upper_continue
.venv/bin/python3 scripts/train_calm_compact_upper_progress.py --resume runs/calm_primitives/upper_continue/last.zip --learning-rate 0.00005 --max-steps 32768 --output runs/calm_primitives/upper_refine
.venv/bin/python3 scripts/train_calm_compact_upper_progress.py --resume runs/calm_primitives/upper_refine/ready.zip --stage 1 --learning-rate 0.00003 --max-steps 32768 --output runs/calm_primitives/upper_motion
.venv/bin/python3 scripts/train_calm_compact_upper_coverage.py --resume runs/calm_primitives/upper_motion/initial.zip --stage 1 --learning-rate 0.00003 --max-steps 32768 --output runs/calm_primitives/upper_motion_coverage
.venv/bin/python3 scripts/train_calm_compact_upper_horizon.py --resume runs/calm_primitives/upper_motion_coverage/initial.zip --stage 1 --learning-rate 0.00003 --max-steps 32768 --output runs/calm_primitives/upper_motion_horizon
```

На практике ко всем командам применён указанный выше CPU/thread/nice prefix.
Успешный stage0 `ready_twice` после61440 upper decisions:train/dev8/8 дважды,
dev RMSE0,654/0,685 мм. Был исправлен только монитор остановки в новом opt-in
runner: lexicographic pass-priority не должен скрывать отдельный RMSE прогресс.
При миграции история и patience восстановлены, не сброшены.
Три stage1 ветви по8192 новых решений остановлены по4 stale checks:
конец4/14,5/14,8/14 dev;новые6 motion skills не освоены. Начальные upper/lower
SHA одинаковы, `n_steps`256/1024/1024,GAE lambda0,77378/0,77378/0,95,
LR3e−5 одинаковый.640 actual minibatch updates и0 KL rejection в каждой.
Всего86016 новых upper decisions/430080 muscle commands main training,
выбранная lineage61440; lower weights не менялись.

- `scripts/audit_calm_compact_control.py --controller runs/calm_primitives/upper_continue/best.zip --output runs/calm_primitives/upper_best_audit`:
  10 эпизодов/3000 native команд,0 updates;из q0 цели−6/0/+6 мм меняют среднюю
  верхнюю координату0,330/0,506/0,699. Проверка демонстрирует использование цели,
  не доказывает точность всех задач. Mean и sampled исполнения сохранены отдельно.
- `scripts/probe_calm_compact_feasibility.py --output runs/calm_primitives/feasibility`:
  28 эпизодов/8400 native команд,один нетюнингованный causal code-level регулятор,
  0 updates. Train8/14,dev12/14,RMSE0,827/0,694 мм. Все старые8 случаев и4 из6
  новых dev движений пройдены с тем же lower. Это свидетель выполнимости
  конкретных движений,не выученная нейросетевая policy и не отрицательное
  доказательство невозможности остальных.
- `scripts/evaluate_calm_compact_stand.py --controller runs/calm_primitives/upper_refine/ready.zip --output runs/calm_primitives/final_pose_evaluation`:
  selection SHA записан до test,0 updates,upper/lower weights неизменны.
  **57/57**,19500 native команд,0 физических срывов,48,37 с. Train/dev/test8/8
  (RMSE0,756/0,685/0,713 мм),12-с dev8/8,оба pulse±0,25 Н8/8,cross-start9/9.
  Test8 новых позиционных случаев открыт только после выбора;6 новых motion
  test профилей остались закрыты. Диапазон±6 мм/1 кг,gate2 мм/10 мм/с;
  fatigue выключено,это не проверка физиологической выносливости.
  Все физические результаты записаны в `summary.json`;последующий необязательный
  plot завершился `ModuleNotFoundError: matplotlib`. Сохранён точный исходный
  evaluation script с совпадающим SHA в output directory. Исправлено поведение
  отсутствующей optional plotting dependency:проверки сохраняются без графика;
  физический test после просмотра результатов не повторялся и модель не менялась.
- Расширенная regression-проверка размера buffer:
  `.venv/bin/python3 -m pytest -q tests/test_vertical_calm_compact.py` —**1 passed**,
  6,51 с. Изменение32→64 rollout steps не трогает native state/last observation,
  strict load воспроизводит следующий optimizer update и actions с новым buffer.

Финальный повтор после проверки нового rollout buffer:
`.venv/bin/python3 -m pytest -q` —**257 passed,1 skipped**,6 warnings,159,19 с;
единственный blocked UDP loopback case повторён отдельно с разрешённым сокетом —
**1 passed**,0,21 с. Суммарно **258 passed,1 skipped**. Полный лог:
`runs/calm_primitives/pytest_final.log`. Все10 новых module/scripts прошли
`python3 -m py_compile`; `git diff --check` прошёл. Все training и evaluation
jobs завершены; default demo/checkpoints не заменялись.



## CALM: повторение ранее освоенных движений — 2026-11-20

Протокол и исходы предыдущих стадий: [calm-value-protocol.md](calm-value-protocol.md).
Первый stage1 остановлен после98304 новых transitions по
`plateau_after_exploration_probe`, не по бюджету. Все96 D gates прошли;
7680 PPO updates. Train9/9 сохранялся пять последовательных проверок, но
полный gate переноса/сохранения не выполнен. Перед пробой9/9 и7/9,
после k81 —5/9 и5/9; исходный pre-probe state сохранён отдельно.

С тем же однопоточным nice19/ionice/affinity prefix выполнены:

```bash
.venv/bin/python3 scripts/audit_calm_forgetting.py --before runs/calm_value_protocol/stage0/ready.zip --after runs/calm_value_protocol/stage1/before_exploration.zip --output runs/calm_value_protocol/forgetting_before_probe
.venv/bin/python3 scripts/audit_calm_forgetting.py --before runs/calm_value_protocol/stage0/ready.zip --after runs/calm_value_protocol/stage1/last.zip --output runs/calm_value_protocol/forgetting_audit
```

Оба exit0, суммарно112 frozen native episodes/11200 transitions, training updates0,
weights восстановлены. Основной pre-probe: старые E+actor7/7 и7/7; старый E/новый
actor4/7 и4/7; новый E/старый actor7/7 и7/7; новый E+actor5/7 и3/7.
L2 кодов0,294, cosine0,909–0,992. Это интервенции с соадаптировавшимися
компонентами, не обученные гибриды. Числа после failed probe хранятся отдельно.

На фактических `stage0/ready.zip`, `stage1/before_exploration.zip`,
`stage1/last.zip` проверен `load_value(..., resume=True)` и roundtrip
`Progress(**model.value_protocol_progress['progress']).state()`.
Сохранились ready_streak2, plateau stale4 и probe stale1; num_timesteps198656,
288768,296960; LR7,5e−6/3,75e−6/3,75e−6. Все exit0.

Для новой накопительной программы добавлены opt-in schema, strict loader и
behavioral test на реальных PPO/D updates. Команды с тем же resource prefix:

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_calm_rehearsal.py
.venv/bin/python3 scripts/train_calm_rehearsal.py --max-steps 1024 --output runs/calm_value_protocol/rehearsal_smoke
.venv/bin/python3 -m pytest -q
```

Новый test1 passed in10,11 s. Smoke exit0,1024 новых transitions,9/9 train,
6/9 development, стоп explicit_smoke_budget; навыком это не объявляется.
В ZIP data явно проверено сохранение всех7+7 обязательных старых случаев.

Последний полный pytest: **256 passed,1 skipped,6 warnings**,193,54 s,
единственный failure — PermissionError создания UDP socket в песочнице.
Отдельный повтор loopback-теста с разрешением сокета: **1 passed in0,16 s**.
Итого **257 passed,1 skipped**. Лог `runs/calm_rehearsal_tests.log`.

Основной накопительный запуск, без smoke cap:

```bash
.venv/bin/python3 scripts/train_calm_rehearsal.py --output runs/calm_value_protocol/rehearsal_stage1
```

Лог `runs/calm_rehearsal_stage1.log`. Источник — before_exploration, без
неудачных8192 переходов последней пробы. Фактические переходы ветвей
и счётчик выбранной линии не смешиваются. Накопительный запуск завершён диагностической остановкой по оставшейся
цели восстановления: **173056 сохранённых transitions**,288768→461824,
13520 PPO updates,5440 D updates,169/169 D gates,0 KL rollbacks. Промежуточные
текущие9/9+9/9 наблюдались, но полного old+new gate не было.

Уточнение автоматики: она считала прогресс по текущему набору, а retention
только по readiness. Отдельный пересчёт тем же Progress показал четыре
retention-stale проверки147456/155648/163840/172032. Это ручная диагностическая
остановка по оставшемуся навыку, не автоматически объявленная сходимость.
Перед Ctrl-C сохранена SHA-проверенная копия `retention_stop_seed.zip`, затем
через strict loader/save записан `retention_plateau.zip` с причиной и reference.
Прерванная часть до1024 transitions отброшена отдельно; сохранённые счётчики
не завышаются.

Воспроизводимый пересчёт, exit0:

```bash
.venv/bin/python3 scripts/check_calm_retention_progress.py --summary runs/calm_value_protocol/rehearsal_stage1/summary.json --output runs/calm_value_protocol/retention_progress_reproduced.json
```

Последняя адресная проба и frozen reward audit, с тем же resource prefix:

```bash
.venv/bin/python3 scripts/audit_calm_rehearsal_reward.py --candidate runs/calm_value_protocol/rehearsal_stage1/retention_plateau.zip --output runs/calm_value_protocol/rehearsal_reward_before_probe
.venv/bin/python3 scripts/probe_calm_retention.py --output runs/calm_value_protocol/retention_probe
```

Оба exit0. Frozen audit:28 native episodes/2800 transitions,weights неизменны,
0 training updates. В каждом из пяти потерянных случаев сохранённый успешный
actor получает больший discounted return от **одного текущего E/D**.

Probe8192: `retention_no_progress`, текущие5/9+4/9, старые2/7+3/7;
640 PPO updates,256 D updates,8/8 D gates,KL rollback0. Начальный guard текущие
9/9+6/9, старые5/7+4/7; ни он, ни конец пробы не подменяются историческим
пиком9/9+9/9. LR3,75e−6 сохранился, k729→81. Время84,7 s.

Strict `load_rehearsal(..., resume=True)` фактических guard и probe прошёл;
num_timesteps461824/470016, value counts336896/345088, режимы k729/k81.
Все15 refs присутствуют в production replay8192; старые уникальные строки
40,19%/51,81%. Перед пробой каждый1024-блок содержит7–9 refs из15,
старых2–5 из6. Результат `runs/calm_value_protocol/replay_coverage.json`.

Все тяжёлые jobs остановлены. Подтверждённые main transitions серии320512,
smoke2048 отдельно, прерванная часть до1024 отдельно; выбраная линия от157696
до470016 отбрасывает предыдущую неудачную8192-пробу. Итоговый учёт
`runs/calm_value_protocol/final_summary.json`. Stage2/upper и final-test не
запускались; default демо прежний. Все новые auxiliary scripts скомпилированы
через `python3 -m py_compile`; модельные исходники после записи checkpoint
не редактировались. Последний full regression остаётся257 passed,1 skipped
суммарно, как указано выше.

## CALM: поэтапное обучение с нормировкой — 2026-11-20

Протокол: [calm-value-protocol.md](calm-value-protocol.md). Исторические policy,
физика, reward и loaders не изменены. Новый runner хранит protocol progress
в checkpoint и проверяет hashes протокола/runner при продолжении.

Проверка прежнего навыка на исходном normalized checkpoint через
`load_value(..., resume=True)` и `train_calm_history.diagnostics` со stage0:
train4/7, RMSE3,736 мм; development4/7,4,315 мм. Поэтому первый учебный этап
возвращается к stage0 с сохранёнными network/optimizer/value statistics.

Команды с одним потоком OMP/BLAS/MKL, nice19, ionice idle, affinity12,13:

```bash
.venv/bin/python3 -m pytest -q tests/test_calm_training_protocol.py
.venv/bin/python3 scripts/train_calm_value_protocol.py --restart-simple --max-steps 1024 --output runs/calm_value_protocol/smoke
.venv/bin/python3 -m pytest -q
```

Progress test: **1 passed in0,02 s**. Smoke: exit0,1024 новых перехода,
bootstrap512 D updates, train4/7→5/7, development4/7→4/7; RMSE3,166/4,045 мм.
Стоп `explicit_smoke_budget`: это проверка pipeline, не освоенный навык.
Лог `runs/calm_value_protocol_smoke.log`; smoke не используется как parent
основного обучения. Полный pytest: **255 passed,1 skipped,6 warnings**,200,25 s; единственный failure
при создании UDP socket из-за песочницы. Отдельный повтор с разрешением loopback:
**1 passed in0,32 s**. Итого256 passed,1 skipped. Лог полного прогона:
`runs/calm_value_protocol_tests.log`.

Основной запуск с тем же resource prefix:

```bash
.venv/bin/python3 scripts/train_calm_value_protocol.py --restart-simple --output runs/calm_value_protocol/stage0
```

Лог `runs/calm_value_protocol_stage0.log`. Основной запуск не ограничен smoke cap.

Дополнительно проверены ZIP `data` трёх фактических checkpoints через
`zipfile.ZipFile(...).read('data')`: raw last LR1,5e−5; normalized last и текущий
stage0 last LR7,5e−6. В `progress.lr_backoffs` normalized записан шаг126976,
KL0,0515895 и уменьшение LR вдвое. Предыдущий A/B-отчёт уточнён: одинаковы
начальный LR и общий callback, но фактические финальные LR различаются.

Основной stage0: exit0, **40960 новых transitions**,157696→198656,
**stage_ready** после двух последовательных7/7 train/dev. Финальные RMSE
1,235/2,450 мм; все40 D gates прошли,3200 принятых PPO updates,1280 D updates
после bootstrap512. LR7,5e−6, k729 неизменны. Время550,1 s.

Stage1 запущена от `stage0/ready.zip` с `--stage 1`, LR3,75e−6;
лог `runs/calm_value_protocol_stage1.log`. Прежние14 train/dev случаев stage0
проверяются при каждом новом gate. Результат будет дополнен после остановки.



## CALM: нормировка value — 2026-11-20

Протокол и результаты: [calm-value-normalization.md](calm-value-normalization.md).
Исторические модули не изменены. Новые opt-in schema, raw V для GAE/bootstrap,
output-preserving статистика и точное продолжение PPO/D защищены проверками.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_vertical_calm_value.py

env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 -m pytest -q

# Отдельный повтор с разрешённым локальным сокетом:
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

Узкие проверки: **2 passed in 7,25 s**. Полный прогон: **254 passed, 1 skipped,
6 warnings**, единственный failure — `PermissionError` песочницы при создании
UDP socket; время 191,72 s. Отдельный повтор этого теста вне ограничения:
**1 passed in 0,16 s**. Итого **255 passed, 1 skipped**. Проверки не устанавливают
успешность двигательной политики.

Read-only контроль `/tmp/audit_calm_value_raw.py` (сохранён также как
`scripts/audit_calm_value_control.py`) выполнил два продолжения по 1024 перехода
от `runs/calm_curriculum/stage1_32k/initial.zip`. Raw-режим нового модуля и прежний
PPO дали **побитово одинаковые policy/D tensors и RMSprop states**, по 80 принятых
обновлений. Это отдельная проверка реализации, не часть бюджета A/B.

Все тяжёлые команды выполняются последовательно с тем же ограничением
потоков, `nice`, `ionice` и affinity выше. Команды A/B:

```bash
.venv/bin/python3 scripts/train_calm_value.py --mode raw --steps 32768 --output runs/calm_value/raw_32k
.venv/bin/python3 scripts/train_calm_value.py --mode normalized --steps 32768 --output runs/calm_value/normalized_32k
.venv/bin/python3 scripts/report_calm_value.py --raw runs/calm_value/raw_32k --normalized runs/calm_value/normalized_32k --output runs/calm_value/comparison.json
```

Обе ветви завершены по бюджету, по **32768 transitions**; первый rollout и
исходные внешние проверки побитово одинаковы. Raw воспроизвёл все четыре
исторические проверки stage1. Итог raw/normalized: train **7/9 и 4/9**,
development **6/9 и 6/9**, dev RMSE **4,917 и 4,400 мм**; принятые PPO updates
**2067 и 2401**, D gates **32/32** у обеих. Summary/report exit0, веса fixed
предиктора сохранены. Логи: `runs/calm_value_{raw,normalized}_32k.log`,
`runs/calm_value_comparison.log`; подробные ограничения сравнения в отчёте.

После добавления gradient-диагностики повторены обе узкие проверки:
**2 passed in 11,14 s**. Финальные raw/normalized checkpoints дополнительно
прошли strict loader на фактических артефактах этой серии: оба имеют157696
общих transitions,32768 накопленных train targets и правильный режим.
Команда с тем же resource prefix:

```bash
.venv/bin/python3 - <<'CHECK'
from myo.vertical_calm_value import load_value
for mode in ('raw', 'normalized'):
    model, env, meta = load_value(f'runs/calm_value/{mode}_32k/last.zip', resume=True)
    assert model.value_settings.normalized == (mode == 'normalized')
    assert int(model.policy.value_net.count) == 32768
    assert model.num_timesteps == 157696
    model.get_env().close()
CHECK
```

Результат: оба strict load OK; `py_compile` новых scripts и `git diff --check`
также exit0. Все jobs
обучения завершены; final test не открывался, default демо не менялось.


## CALM: наблюдаемость и нижний репертуар — 2026-11-19

Протокол и результаты: [calm-observability-study.md](calm-observability-study.md).
Новые opt-in модуль и checkpoint schema не изменяют исторические исходники.
Команды выполняются последовательно с ограничением нагрузки:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/audit_calm_observability.py \
  --output runs/calm_observability_fixed

env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q tests/test_vertical_calm_stationary.py
```

Read-only audit:234 native episodes/23400 transitions,0 failures; weights hashes
unchanged. Лог `runs/calm_observability_fixed.log`. Первая сериализация summary
ошиблась на numpy.int64; после исправления аудит полностью повторён.

Behavioral tests:2 passed in8,94 s, лог `runs/calm_stationary_tests_fixed.log`.
Проверяют реальные joint/frozen PPO updates, неизменность frozen E/D и reward
при переносе, обновление actor, строгий отказ legacy loader и совпадение
следующего обучения/физического состояния после resume. В первом запуске
одно test-ожидание ошибочно требовало изменения D даже при законном rollback
его weights по quality gate; исправлено на проверку fitting attempts и
изменения E в joint.

Остальные узкие проверки с тем же resource prefix:

| Команда после `.venv/bin/python3 -m pytest -q` | Результат | Лог в `runs/` |
|---|---|---|
| `tests/test_vertical_calm_motion_sampling.py` | 1 passed,5,32 с | `calm_motion_sampling_tests.log` |
| `tests/test_vertical_calm_history.py` | 2 passed,7,94 с | `calm_history_tests.log` |
| `tests/test_vertical_calm_vector.py` | 1 passed,5,22 с | `calm_vector_tests.log` |
| `tests/test_vertical_calm_direction.py` | 1 passed,6,34 с | `calm_direction_tests.log` |
| `tests/test_vertical_calm_curriculum.py` | 1 passed,11,90 с | `calm_curriculum_tests.log` |

Native диагностические команды с тем же prefix:

```bash
.venv/bin/python3 scripts/validate_calm_clip_evaluator.py --output runs/calm_clip_positive_control
.venv/bin/python3 scripts/probe_calm_action_coherence.py --output runs/calm_action_coherence.json
.venv/bin/python3 scripts/audit_calm_direction_labels.py --output runs/calm_direction_labels.json
```

Все exit0. Positive control:старый рабочий no-D исполнитель прошёл39/39
train и39/39 development,RMSE0,998/0,847 мм;новая CALM policy не подменяется
им в отчёте. Coherence:120 native-эпизодов/12000 transitions,срывов0;
веса неизменны. Direction audit:из66 панелей старый filter оставлял12
wrong-code пар,новый52;старый D ранжировал38/52. JSON/trace paths и исходные
hashes записаны в самих артефактах. Noise probe использовал прежний
`probe_calm_exploration.collect`,4 эпизода×6 с для k81/729/6561 без обучения;
данные `runs/calm_noise_scale_probe.json`,это не PPO-training запуск.

Тренировочные команды;в каждой папке сохраняются initial/best/last,
metadata/source/physics contracts,history и фактический stop reason:

```bash
.venv/bin/python3 scripts/train_calm_stationary.py --freeze --steps 32768 --output runs/calm_stationary/frozen_32k
.venv/bin/python3 scripts/train_calm_stationary.py --resume runs/calm_stationary/frozen_32k/initial.zip --freeze --steps 32768 --output runs/calm_stationary/frozen_repeat_32k
.venv/bin/python3 scripts/train_calm_stationary.py --steps 32768 --output runs/calm_stationary/joint_32k
.venv/bin/python3 scripts/train_calm_stationary.py --motion-sampling --steps 32768 --output runs/calm_stationary/motion_sampling_32k
.venv/bin/python3 scripts/train_calm_stationary.py --concentration 729 --steps 32768 --output runs/calm_stationary/noise729_32k
.venv/bin/python3 scripts/train_calm_history.py --mode causal --steps 32768 --output runs/calm_history/causal_32k
.venv/bin/python3 scripts/train_calm_history.py --mode current --steps 32768 --output runs/calm_history/current_32k
.venv/bin/python3 scripts/train_calm_vector.py --n-envs 16 --steps 32768 --output runs/calm_vector/env16_32k
.venv/bin/python3 scripts/train_calm_vector.py --n-envs 1 --steps 32768 --output runs/calm_vector/env1_32k
.venv/bin/python3 scripts/train_calm_direction.py --r1 5 --steps 32768 --output runs/calm_direction/r1_5_32k
.venv/bin/python3 scripts/train_calm_curriculum.py --stage 0 --steps 32768 --output runs/calm_curriculum/stage0_32k
.venv/bin/python3 scripts/train_calm_curriculum.py --stage 0 --resume runs/calm_curriculum/stage0_32k/last.zip --steps 32768 --output runs/calm_curriculum/stage0_continue
.venv/bin/python3 scripts/train_calm_curriculum.py --stage 1 --parent runs/calm_curriculum/stage0_continue/ready.zip --steps 32768 --output runs/calm_curriculum/stage1_32k
```

Первый frozen process потерян инфраструктурой после1024 transitions;
повтор от его initial завершён полностью. Все остальные перечисленные
ветви до stage0 включительно завершены;неудачный motor-result не скрывается
успешным exit code. Stage0 continuation остановлено раньше бюджета после
двух all-pass проверок:24576 новых transitions,итого57344 на простом этапе.
Stage1 завершён32768 transitions,485,9 с;last7/9 train и6/9 development,
moving4/6 и3/6,сохранены все32 D QA. Две последовательные all-pass проверки
не достигнуты. До следующего блока выполнено:

```bash
.venv/bin/python3 scripts/audit_calm_curriculum_objective.py \
  --controller runs/calm_curriculum/stage1_32k/last.zip \
  --output runs/calm_curriculum_objective/stage1_32k_last
```

С тем же resource prefix,**exit0**:36 native-эпизодов/3600 transitions,
все network hashes неизменны. Старый физический control9/9 train и9/9
development,новый CALM7/9 и6/9. Два проваленных development reaches получают
большую mean raw reward,чем точное полное движение control при том же code/D.
Finite discounted returns приведены без V-bootstrap,не названы полным
бесконечным objective. По этому контрпримеру stage1 continuation/stage2
не запускались;это диагностическая остановка,не заявленное плато всех PPO.
Лог `runs/calm_curriculum_objective_stage1_32k_last.log`.

AST24 новых/изменённых Python файлов —OK;`git diff --check` —exit0.
```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q
```

Полный прогон:252 passed,1 skipped,6 warnings,**1 environment failure**,184,39 с.
Единственный failed —существующий telemetry loopback test:песочница запретила
`socket.socket(AF_INET,SOCK_DGRAM)` с PermissionError ещё до проверки поведения.
Лог `runs/calm_observability_full_pytest.log`. Повторён только этот случай
с разрешённым локальным сокетом,с тем же resource prefix:

```bash
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed,0,23 с**,exit0;лог `runs/calm_observability_udp_pytest.log`.
Итого253 проверки прошли,1 skipped;это полный прогон плюс отдельный повтор
средового отказа,не ещё один полностью зелёный запуск всей suite.
Все8 новых CALM checks прошли в полном прогоне без исключений.

Дополнительная попытка построить PNG из native traces остановилась на
`ModuleNotFoundError:matplotlib`;зависимости окружения не менялись.
Для анализа сохранены JSON-таблицы и NPZ trajectories. Новое GUI не создавалось.

## CALM: frozen objective на полных и неполных циклах — 2026-11-18

[Протокол и результат](calm-cycle-objective.md). Новые только read-only scripts,
динамика,training reward,observations и сериализация learned policies не менялись.
Все тяжёлые команды последовательно с одним Torch/BLAS thread,CPU12/13,
nice19,ionice idle:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/audit_calm_cycle_objective.py \
  --output runs/calm_cycle_objective
```

**Exit0,40 native-эпизодов/24000 transitions,87,22 с**,срывов0.
Полные циклы рабочей tracking hierarchy8/8,mean RMSE1,339 мм.
Пять вариантов из каждого одинакового snapshot,общая code sequence
исходного reference,без преобразования готовых native q/v.
Хэши frozen E/actor/D/upper/lower и physical contracts сверены.
Лог:`runs/calm_cycle_objective.log`.

```bash
.venv/bin/python3 scripts/report_calm_cycle_objective.py \
  --audit runs/calm_cycle_objective --output runs/calm_cycle_objective_report_final
.venv/bin/python3 scripts/probe_calm_cycle_schedules.py --output runs/calm_cycle_schedules
```

Обе команды с теми же resource flags,**exit0**. Report сверил840 raw rewards
с настоящим runtime `style_reward`;max abs error2,5034e−5,float32 batch/one.
Первый reporter остановился на слишком строгом численном допуске;
итоговый допуск1e−4,исходные данные и reward map не менялись.
Добавлены отдельно обозначенные идеальные кинематические D-only controls,
не synthetic physics/learning labels. Сохранены CSV paired reward,
discounted return с исходными20-мс интервалами,ideal comparison и JSON.
Policy probe:24 дополнительных6-с episodes/7200 steps,срывов0,mean0/8
для всех трёх расписаний. Никаких новых training updates или final-test
задач;default controller не заменён.
Logs:`runs/calm_cycle_objective_report_final.log`,`runs/calm_cycle_schedules.log`.

```bash
.venv/bin/python3 -m pytest -q tests/test_calm_successful_audit.py tests/test_vertical_calm_gate.py
```

**3 passed in6,55 s**,exit0;лог`runs/calm_cycle_objective_tests.log`.
Это проверки causal history/clock и неизменности raw reward при gate.
Новый audit дополнительно проверяет фактическое поведение native-физики
без рендеринга,совпадение clocks/initial state и реконструкцию кодов из reference.
Полная регрессия245 passed из предыдущей серии здесь не повторялась:
изменены только scripts/documentation,нового обучения и core-изменений нет.

## CALM: исследование, reset и классификационный порог — 2026-11-18

[Протокол и таблицы](calm-exploration.md). Все тяжёлые команды последовательно
с `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`,nice19,ionice idle,
`taskset -c 12,13`;использована `.venv/bin/python3`.

```bash
.venv/bin/python3 scripts/probe_calm_exploration.py --output runs/calm_exploration_probe.json
.venv/bin/python3 scripts/train_vertical_calm_exploration.py --output runs/calm_exploration/control_8k
.venv/bin/python3 scripts/train_vertical_calm_exploration.py --aligned-reset --output runs/calm_exploration/aligned_8k
.venv/bin/python3 scripts/train_vertical_calm_exploration.py --concentration 81 --output runs/calm_exploration/concentrated_8k
.venv/bin/python3 scripts/train_vertical_calm_exploration.py --aligned-reset --concentration 81 --output runs/calm_exploration/combined_8k
```

Probe exit0:48 эпизодов/14400 transitions,срывов0,weights unchanged.
Все четыре training runner exit0 с обработанным D-quality stop:
1024/1024/2048/2048 новых transitions,не заявленные8192 на каждую ветвь.
Всего34432 D updates,1112,80 s вместе с финальными оценками;успешного
нового репертуара не получено. Raw reward formula и native dynamics сохранены.
Logs:`runs/calm_exploration_{probe,control_8k,aligned_8k,concentrated_8k,combined_8k}.log`.

Первый credit audit остановился на exact-replay assertion:
SB3 заново назначал seed следующего reset. Исправлена сериализация pending
VecEnv seeds/options,а не физический rollout. Собственные восемь новых файлов
мигрированы явно командой `scripts/migrate_calm_exploration_reset.py`:
exit0,исходные архивы/metadata сохранены в `.legacy`,веса/optimizers/RNG/FIFO
не изменены,hash mapping —`runs/calm_exploration/serialization_migration.json`.
Прежний успешный resume-тест охватывал текущий эпизод,но не следующий reset.

```bash
.venv/bin/python3 scripts/evaluate_calm_exploration.py \
  --controllers runs/calm_exploration/control_8k/initial.zip runs/calm_exploration/concentrated_8k/initial.zip \
  --output runs/calm_exploration_initial_evaluation.json
.venv/bin/python3 scripts/audit_calm_exploration_credit.py \
  --runs runs/calm_exploration/control_8k runs/calm_exploration/aligned_8k runs/calm_exploration/concentrated_8k runs/calm_exploration/combined_8k \
  --output runs/calm_exploration_credit_final.json
.venv/bin/python3 scripts/audit_calm_gate_threshold.py \
  --controllers runs/calm_exploration/control_8k/last.zip runs/calm_exploration/aligned_8k/last.zip runs/calm_exploration/concentrated_8k/last.zip runs/calm_exploration/combined_8k/last.zip \
  --output runs/calm_exploration_gate_calibration.json
```

Все exit0. Initial evaluation:sampled0/16 и mean2/16 при k1 и k81;
RMSE sampled19,555→9,849 мм без обучения. Credit audit:точное совпадение
первых native1024 histories всех четырёх ветвей;первые PPO updates воспроизведены
в памяти,у двух одноцикловых ветвей совпал и policy hash. Файлы checkpoint
не изменены,D не дообучался. Согласованная k81-ветвь даёт513 совместимых окон
против4 у контроля;это не513 успешно выполненных заданий.
Train-only threshold audit:validation real98,29–100%,wrong95,64–96,39%
при тех же85%/85%;никаких сдвигов фактического reward или weights.
Все эти оценки —development,новый final-test split не открывался.

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_calm_gate.py tests/test_vertical_calm_exploration.py
```

**4 passed,9,08 s**,exit0;лог`runs/calm_exploration_gate_tests.log`.
Защищены правильная likelihood изменённой Beta,нативное равновесие,первый
reset после загрузки с явными seed/options,неизменность raw reward при
калибровке gate,реальные joint updates и exact continuation.

```bash
.venv/bin/python3 scripts/train_vertical_calm_exploration.py \
  --calibrated-gate --parent runs/calm_exploration/combined_8k/last.zip \
  --aligned-reset --concentration 81 --steps 32768 \
  --output runs/calm_exploration/calibrated_gate_32k
```

**Exit0,step_budget**,32768 новых transitions,1056 D updates,2480 принятых
PPO SGD,338,09 s с финальной оценкой. Все32 D-gates пройдены с прежними
ограничениями качества и raw reward. Existing KL guard отклонил первый update,
backoff снизил LR3e−5→1,5e−5. Final sampled1/16,8,194 мм;mean3/16,7,526 мм.
Полный репертуар не освоен;новый upper/default не выбран. Final-test не открывался.
Лог:`runs/calm_exploration_calibrated_gate_32k.log`.

Полная регрессия с теми же resource flags:

```bash
.venv/bin/python3 -m pytest -q
```

**245 passed,1 skipped,6 warnings in175,31 s**,exit0.
Лог:`runs/calm_exploration_full_pytest.log`. Для существующих localhost UDP
тестов выполнено вне socket sandbox;это не сетевой training/tracking.
Проверены10 новых Python файлов AST/whitespace,`git diff --check`,relative
file-links изменённых документов,10 актуальных zip/metadata/source hashes.
Gate transfer сохранил policy/D hashes parent;generated checkpoints остаются
ignored,исходное интерактивное демо не заменено. Все jobs завершены.

## Полный CALM PPO после D-only выводов — 2026-11-18

[Протокол,фактические бюджеты и результаты](calm-coverage-ppo.md).
Новый opt-in `vertical_calm_coverage.py`,training/audit/report runners;
исторические физика/контракты/weights не переписывались. Новый schema
содержит coverage-bank identity,frozen statistics D и adaptive-fit settings.

Префикс всех тяжёлых команд:один процесс/поток,пониженный приоритет:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/train_vertical_calm_coverage.py \
  --mode coverage --steps 32768 --output runs/calm_coverage/coverage_32k
```

**Exit0 с обработанным quality-stop**,факт3072 transitions,8992 D attempts,
319,64 s;лог`runs/calm_coverage_32k.log`. Exit0 здесь означает корректно
завершённый runner,а не освоение моторного навыка.
Тем же runner и теми же resource flags последовательно:

```bash
.venv/bin/python3 scripts/train_vertical_calm_coverage.py \
  --mode control --steps 3072 --output runs/calm_coverage/control_3k
.venv/bin/python3 scripts/train_vertical_calm_coverage.py \
  --mode coverage --learning-rate 3e-5 --steps 16384 \
  --output runs/calm_coverage/coverage_lr3e5_16k
.venv/bin/python3 scripts/train_vertical_calm_coverage.py \
  --mode coverage --resume runs/calm_coverage/coverage_lr3e5_16k/last.zip \
  --max-d-updates 8192 --steps 15360 \
  --output runs/calm_coverage/coverage_lr3e5_continue15k
.venv/bin/python3 scripts/train_vertical_calm_coverage.py \
  --mode control --learning-rate 3e-5 --max-d-updates 8192 --steps 16384 \
  --output runs/calm_coverage/control_lr3e5_16k
```

Все **exit0**,фактические бюджеты3072/1024/15360/5120 соответственно.
Остановки low-LR initial/control по D-quality,continuation по полному
запрошенному бюджету. Их логи:`runs/calm_coverage_control_3k.log`,
`runs/calm_coverage_lr3e5_16k.log`,`runs/calm_coverage_lr3e5_continue15k.log`,
`runs/calm_coverage_control_lr3e5_16k.log`.
Всего27648 новых PPO transitions,33664 D attempts;ошибочный вывод о равном
бюджете16384 для контроля и corrected исключён. Верхний controller не учился.

Read-only audits с теми же resource flags:

```bash
.venv/bin/python3 scripts/audit_calm_coverage_replay.py \
  --controller runs/calm_coverage/coverage_lr3e5_continue15k/last.zip \
  --output runs/calm_coverage/coverage_lr3e5_continue15k/posthoc_audit.json \
  --mean-evaluation --native-episodes 4
```

**Exit0**,также выполнено для остальных четырёх training segments и
`coverage_32k/initial.zip` как baseline. Всего6 audits,16 mean+4 fresh
sampled эпизода каждый:120 эпизодов/36000 native steps,срывов0.
Новые144 reference histories/71 допустимая wrong-code пара;старый replay
оценён отдельно,его posthoc rewards не выдаются за использованные в PPO.
Веса по hashes не изменились. Логи`runs/calm_coverage_audit_<каталог>.log`
и`runs/calm_coverage_audit_initial.log`. Первый короткий replay-only audit
до mean/fresh расширения:`runs/calm_coverage_replay_initial.log`,exit0;
он не входит в число120 свежих эпизодов.

```bash
.venv/bin/python3 scripts/report_calm_coverage.py \
  --runs runs/calm_coverage/control_3k runs/calm_coverage/coverage_32k \
  runs/calm_coverage/coverage_lr3e5_16k \
  runs/calm_coverage/coverage_lr3e5_continue15k \
  runs/calm_coverage/control_lr3e5_16k \
  --output runs/calm_coverage_report
```

**Exit0**,сводные CSV/JSON,лог`runs/calm_coverage_report.log`.
Posthoc mean/sample разделены,checkpoint identities сверены. Final test
не открывался,default demo не заменён. У ранних коротких blocks исправлен
только выбор best по уже полученной final-validation;новых updates не было.

С теми же resource flags:

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_calm_coverage.py
.venv/bin/python3 -m pytest -q
```

Targeted:**2 passed in5,44 s**,лог`runs/calm_coverage_targeted_tests.log`.
Полный:**241 passed,1 skipped,6 warnings in132,53 s**,
лог`runs/calm_coverage_full_pytest.log`;для существующих localhost UDP-tests
получено разрешение запуска вне sandbox. Новые regressions проверяют
принадлежность history тому же clip,train-only statistics,сохранение
начальной функции D при переносе,реальные PPO/D updates и точное
продолжение policy/D/RMSprop/Adam/replay/FIFO/RNG. Legacy loader отвергает
новый schema. AST,source hashes,whitespace и ignored generated-файлы проверены.
Passing tests не означают успешное управление:итог corrected sample/mean0/16.

## Методология CALM D:данные,количество и единицы R1 — 2026-11-18

[Протокол,таблицы и границы переноса](calm-discriminator-methodology.md).
Существующие физика,reward mapping,policy/checkpoint contracts не изменены.
Новые D-only runner,native audit и reporter opt-in;их веса остаются ignored.

С общими флагами одного процесса/потока:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/probe_calm_discriminator_methodology.py \
  --output runs/calm_methodology
```

**Exit0,441,44 s**:7 условий×2 seeds×4096 updates=57344 D updates.
Formula reward прежняя;policy/E/исходный D неизменны по hashes;PPO updates0,
final test не открывался. Сохранились source/checkpoint/data hashes,
точки0/256/1024/4096 без validation-selection. Лог`runs/calm_methodology.log`.
Перед этим plumbing smoke того же runner с аргументами:
`--output runs/calm_methodology_smoke --updates 256 --seeds 0 --trials sparse_far more_pairs rescaled_same_r1`.
**Exit0,6,65 s**,768 D updates;после smoke уточнён пересчёт L2 при смене единиц.
Smoke не входит в итоговые таблицы;лог`runs/calm_methodology_smoke.log`.

С теми же resource flags:

```bash
.venv/bin/python3 scripts/audit_calm_methodology_native.py \
  --experiment runs/calm_methodology --output runs/calm_methodology_native
```

**Exit0,20,85 s**:27 новых физических эпизодов,8100 native20-мс шагов,
срывов0. Три новые цели вне train-сеток D,варианты команд±1/2/5/10 мм.
Сравнение по реально достигнутым историям,без правки qpos/velocity/load.
Веса источников неизменны. Native near ranking43,33% исходный D,
94,17% dense_far,96,67% dense_near,100% less_r1/rescaled на этой панели.
Лог`runs/calm_methodology_native.log`;разницы seeds/ограничения в отчёте.

```bash
.venv/bin/python3 scripts/report_calm_methodology.py \
  --experiment runs/calm_methodology --native runs/calm_methodology_native \
  --output runs/calm_methodology_report
```

**Exit0**,сводные CSV/JSON;лог`runs/calm_methodology_report.log`.
AST четырёх новых Python-файлов,соответствие source hashes completed-запускам,
тождественность банков в R1/scale условиях,git diff whitespace и ignored
артефакты проверены. Тесты не устанавливают правильность всех D-наград.

С теми же resource flags:

```bash
.venv/bin/python3 -m pytest -q tests/test_calm_discriminator_methodology.py
.venv/bin/python3 -m pytest -q
```

Targeted:**2 passed in1,92 s**,лог`runs/calm_methodology_targeted_tests.log`.
Полный:**239 passed,1 skipped,6 warnings in108,77 s**,
лог`runs/calm_methodology_full_pytest.log`. Полный запуск выполнен с разрешением
вне sandbox для существующих localhost UDP-tests. Проверены density-ratio
controls,согласованность синтетических q/v и сохранение начальной функции/
компенсированного loss при смене единиц. Лёгкий CSV/JSON reporter дополнительно
проверен реальным запуском с exit0.

## Read-only CALM D audit на успешном управлении — 2026-11-17

[Протокол,таблицы и ограничения выводов](calm-successful-motion-audit.md).
Новый аналитический runner использует уже проверенную tracking-иерархию;
физика,обучение,reward runtime и checkpoint-contracts не изменены.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/audit_vertical_calm_successful.py \
  --output runs/calm_successful_audit
```

**Exit0,133,56 s**. Рабочая иерархия26/26 текущих CALM train/validation задач,
средний scored RMSE0,851 мм. Всего156 реальных шестисекундных эпизодов,
46800 native steps,срывов0. Это записи диагностики,не новые training transitions.
Сравнены два D,три согласования времени,реальные альтернативные команды
и отдельно синтетические q/v-массивы. Hashes upper/lower/E/D/predictor
до/после совпали;training updates0,final test не открывался. Лог
`runs/calm_successful_audit.log`;данные в ignored `summary.json`,`traces.npz`.

С теми же resource flags:
`scripts/report_vertical_calm_successful.py --input runs/calm_successful_audit`.
Первый запуск завершился с`ModuleNotFoundError:matplotlib` после записи CSV;
лог`runs/calm_successful_report.log`. Plot сделан необязательным,удалён только
созданный этим запуском частичный CSV. Повтор **exit0**,числовые
`derived.json`,`comparison.csv` сформированы;лог
`runs/calm_successful_report_verified.log`. Plot не создавался;зависимости
и конфигурация рабочего окружения не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_calm_successful_audit.py \
  tests/test_vertical_calm_quality.py tests/test_vertical_calm_reward.py
```

**5 passed in7,37 s**,лог`runs/calm_successful_audit_tests.log`.
Новый regression проверяет causality/reset padding,старый reference на
последнем шаге интервала,согласованную историю constant velocity и shared
phases,которые нельзя автоматически объявлять неправильными.
Полный pytest этой read-only серией не повторялся;последний полный запуск
до добавления аналитического runner —236 passed,1 skipped,см.ниже.

## Контраст CALM reward и локальные пики D — 2026-11-17

[Протокол и таблицы](calm-reward-temperature.md).
Добавлены `vertical_calm_reward.py`, runners температуры/калибровки и
read-only проверка поля D;старые physical contracts сохранены.

Targeted-проверка:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q tests/test_vertical_calm_reward.py
```

**2 passed in3,21 s**. Проверяются контраст отрицательных logits,
тождественность старой карты при T=1,сохранение−10 при фактическом выходе
из workspace,неизменность E/D/physical predictor,реальные PPO updates,
точное продолжение весов/наблюдения после resume и отказ legacy loader.

Реальные headless-запуски последовательно,с теми же resource flags:

- `scripts/train_vertical_calm_reward.py`:T=1/20/5 по16384 transitions
  из общего `runs/calm_quality/joint_32k/last.zip`. Логи
  `runs/calm_reward_control_t1_16k.log`,`runs/calm_reward_tempered_t20_16k.log`,
  `runs/calm_reward_tempered_t5_16k.log`. Все exit0;0/13 phase,0/18 holds,
  средние RMSE18,055/15,564/12,490 мм.
- `scripts/audit_vertical_calm_reward_field.py` до/после калибровки:exit0,
  frozen policy/D hashes до/после совпали. Сохранены
  `runs/calm_reward/reward_field.json`,`calibrated_reward_field.json`.
- `scripts/calibrate_vertical_calm_reward.py --parent
  runs/calm_quality/joint_32k/last.zip --output runs/calm_reward/local_calibration
  --updates 4096`:exit0,порог достигнут на256 updates,5,72 s.
  До допуска одновременно требуются прежнее D-quality и stationary peaks≤5 мм.
  Лог`runs/calm_reward_local_calibration.log`. Это новая conditional data
  calibration,а не только увеличение числа прежних D-updates.
- PPO с этим D/T=5 ещё16384 transitions:exit0,RMSE13,487 мм,0/13 phase,
  0/18 holds. Продолжение32768 transitions:exit0;лучший RMSE7,526 мм
  на65536 total steps,last11,207 мм на81920;везде0/13. Логи
  `runs/calm_reward_calibrated_t5_16k.log`,
  `runs/calm_reward_calibrated_t5_continue32k.log`.

Новых training transitions98304 во всех ветвях вместе;final test не открывался,
верхняя policy не переобучалась. CPU1 thread,affinity12/13,nice19,ionice idle.
Изменение только D при калибровке и read-only оценка best проверяются отдельно;
результаты успешного классификатора не объявляются успешным управлением.

Read-only best audit: `runs/calm_reward/calibrated_best_audit.json`,exit0,
RMSE7,526 мм,phase0/13,holds0/18,native distance1,902,8,92% внутри допуска1,
срывов0. Совпали policy/D hashes до/после. Parent→calibrated:
содержимое полного snapshot,веса actor/critic,их optimizer и все три RNG
равны;D изменился. Первый ad-hoc assert сравнивал deepcopy-объекты мышц
по identity и завершился ошибкой;повтор сравнивает их внутренние поля
и FIFO. Логи`runs/calm_reward_best_audit.log` и
`runs/calm_reward_best_audit_verified.log` сохранены.

Полный запуск с теми же resource flags:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q
```

**236 passed,1 skipped,6 warnings in124,78 s**,exit0,
лог`runs/calm_reward_full_pytest_2026_11_17.log`. Команда выполнена с разрешённым
локальным UDP-сокетом для существующей telemetry-проверки;новой sandbox-ошибки
в этом запуске не было. Предупреждения —рекомендации env_checker об action Box
и бесконечных границах observation Box. Также пройдены AST новых Python-файлов
и `git diff --check`. GUI,Unreal,GPU и перенос на другую физику здесь не проверялись.

## Адаптивная подготовка CALM discriminator — 2026-11-17

[Протокол,изменения критериев и результаты](calm-reward-quality.md).
Новые `vertical_calm_quality.py`,training/audit runners и компактные проверки
не меняют native механику или выбранное tracking-демо. Quality settings/SHA
включены в metadata;legacy resume отвергает новый протокол,не заменяя его D8.

Первый targeted запуск:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q tests/test_vertical_calm_quality.py
```

**2 passed in6,27 s**,лог`runs/calm_quality_targeted.log`. Затем обнаружен
pre-first-rollout `Motion(stage=...)` placeholder,несовместимый с Task restore.
Сохранение начальной среды исправлено;в те же проверки добавлены initial
save/load и запрет legacy resume. Runtime-поведение проверяет настоящие
PPO/D updates,прерывание до следующего rollout,отсутствие D-gradient в E,
однократный replay и точное D-only/Adam/RNG после resume. Постоянный высокий
logit не проходит quality gate;0↔16 мм теперь проверяемая negative-пара,
общая фаза разных clips не считается negative.

Полный `.venv/bin/python3 -m pytest -q` с теми же resource flags в sandbox:
**1 failed,233 passed,1 skipped,6 warnings in107,95 s**,
лог`runs/calm_quality_full_pytest_2026_11_17.log`. Единственный сбой —
`PermissionError:[Errno1]Operation not permitted` на `socket(AF_INET,SOCK_DGRAM)`
в существующей проверке loopback command receiver,до выполнения её логики.

Повторена та же полная команда с разрешёнными локальными UDP-сокетами:
**234 passed,1 skipped,6 warnings in106,84 s**,
лог`runs/calm_quality_full_pytest_sockets_2026_11_17.log`.
Это проверка обучающего кода,дополненная runtime audit ниже;не подтверждение
успешности моторной policy.

Headless training последовательно использует один Torch/BLAS thread,
CPU12,13,nice19,ionice idle. Первый native reward audit нового checkpoint2048:

```bash
.venv/bin/python3 scripts/audit_vertical_calm_quality.py \
  --controller runs/calm_quality/adaptive8192_seed0/last.zip \
  --output runs/calm_quality/adaptive8192_seed0/native_last.json
```

13 новых native validation-эпизодов/3900 кадров,срывов0. Из3846 явно плохих
историй99,43% отвергнуты,близких историй только27:это проверка плохих
движений,а не точности награды около цели. Source/weights не меняются.
Первый audit bootstrap snapshot обнаружил описанную ошибку Task restore;
исправленная копия `initial_repaired.zip` сохраняет hashes E/actor/D и physical
state,её restore реально выполнен. Provenance —`initial_repair.json`.

Пилот продолжен до32768 физических transitions с adaptive D. Все актуальные
пороги перед последним rollout пройдены;физика и frozen body predictor не
менялись. Итоговый checkpoint SHA256
`698e89ad059ac667c236d18b4fff3deefdd8411008f1877a55a2be0e7b2127e3`.
Sampled phase-tracking validation0/13,RMSE16,410 мм,срывов0;новая demo-policy
не объявляется успешной. Последний runtime audit:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 scripts/audit_vertical_calm_quality.py \
  --controller runs/calm_quality/joint_32k/last.zip \
  --output runs/calm_quality/joint_32k/final_audit.json
```

Команда завершилась с кодом0. Development real100%,wrong86,54%,ranking99,0%.
Native13 эпизодов/3900 кадров:3473 явно несовместимых истории,99,63% отвергнуты,
близких только24. Из одинакового cold-state проверены постоянные E(hold)
train/validation на трёх одинаковых seeds:0/18 pass,из них3 повторяют нулевой
код. Параметры actor/E/D до и после audit побитно совпадают по hashes.

Затем тот же native sampling повторён для нового анализа плотности reward,
не для подбора checkpoint:`final_native_reward_bins.json`. По bad-окнам mean
reward0,0136,по близким4,594;Pearson(logit,distance)=−0,874. Это гипотеза
о контрасте scalar reward,не доказательство причины провала PPO. Изменения
в read-only audit проверены его реальным запуском;динамика/reward training
после полного pytest не менялись. Финальный test задач не открывали.

Итоговый checkpoint отдельно реально открыт с `load_quality(...,resume=True)`:
32768 steps,consecutive_passes1,точное равенство сохранённой `_last_obs[0]`
восстановленному native observation;hashes policy/E/D совпадают с metadata.
Попытка legacy resume отвергнута ожидаемым ValueError. AST,whitespace,
локальные ссылки нового отчёта и `git diff --check` прошли. Git подтвердил,
что checkpoint,metadata и финальная generated-сводка ignored. Все training
и audit jobs завершены.

Generated weights/data остаются ignored. Новая GUI/Unreal-интеграция и
перенос CPU/GPU в этом опыте не проверялись.

## CALM-путь с условным дискриминатором — 2026-11-16

[Постановка и отдельные результаты](calm-vertical.md). Native механика,
прежний tracking checkpoint/default сохранены. Новые файлы:
`vertical_calm.py`, `vertical_calm_hierarchy.py`, `train_vertical_calm.py`,
`scripts/demo_vertical_calm.py`, `tests/test_vertical_calm.py`.

Первый targeted pytest:1 failed,1 passed in5,71 s. Конкретная причина:
ортогональная инициализация SB3 с нулевым bias отображала zero-hold в zero
вместо единичного кода. Исправлены инициализация/fallback;повтор **2 passed
in5,88 s**. Полный `.venv/bin/python3 -m pytest -q` с разрешёнными локальными
сокетами: **232 passed,1 skipped,6 warnings in134,81 s**,лог
`runs/calm_vertical_pytest_2026_11_16.log`.

Затем уточнён запрет false negatives: разные reference clips могут включать
одинаковый фрагмент удержания. Проверка всех окон другого clip исключает
такую пару;добавлена в существующий тест. Также LR-backoff перенесён на
границу каждого rollout,не только блока. Последний targeted запуск:
**2 passed in5,70 s**,лог`runs/calm_vertical_targeted_final.log`.

Тесты выполняют реальные updates и проверяют: причинную sensory history,
точное совпадение native state, отдельную style reward, единичную сферу,
маршруты gradient, неизменность frozen body encoder, обновления D/policy/E,
точное следующее обновление обеих сетей/optimizer/replay/RNG после resume,
а также frozen нижний уровень и self-contained upper checkpoint.
Прохождение этих тестов не означает приобретения полезного моторного навыка.

Нагрузка ограничена одним job,affinity12,13,Torch/BLAS1,nice19,ionice idle.
Первый настоящий lower run:`python3 -m myo.train_vertical_calm lower
--output runs/calm_vertical/lower_seed0 --steps 65536`.
Первый pilot завершён. Полный путь описан в [отчёте](calm-vertical.md);
полезная новая моторная policy не заявляется. Основные запуски:

```bash
.venv/bin/python3 -m myo.train_vertical_calm lower \
  --output runs/calm_vertical/lower_seed0 --steps 65536
.venv/bin/python3 -m myo.train_vertical_calm lower \
  --resume runs/calm_vertical/d_warmup_fixed/lower.zip \
  --output runs/calm_vertical/d32_seed0 --steps 32768 --disc-rounds 4
.venv/bin/python3 -m myo.train_vertical_calm lower \
  --resume runs/calm_vertical/d32_seed0/best.zip \
  --output runs/calm_vertical/hold1_3s_seed0 --steps 32768 --hold-ms 1000 3000
.venv/bin/python3 -m myo.train_vertical_calm upper \
  --executor runs/calm_vertical/hold1_3s_seed0/last.zip \
  --output runs/calm_vertical/upper_sampled_seed0 --steps 8192 --block 2048
.venv/bin/python3 -m myo.train_vertical_calm upper \
  --resume runs/calm_vertical/upper_sampled_seed0/last.zip \
  --output runs/calm_vertical/upper_sampled_continue_seed0 --steps 8192 --block 2048
```

Нагрузка у всех команд ограничена,как указано выше. Верхний frozen lower
семплирует обученное Beta-распределение;режим записан в contract. Goal-входы
q/0,05 иv/0,1. Eval noise10000+i зафиксирован до обучения верхнего уровня.
Выбранbest10240 по validation;потом noise20000/30000:
**0/8,0/8,0/8**,scored RMSE16,391843/18,478596/12,044917 мм,срывов0.
Goal-test после провала validation не открывался. Результаты:
`runs/calm_vertical/final/evaluation.json`;SHA выбранного upper:
`fa9a519ac8cc185253dec24fa8fc74bafe179f81c4fdf90d8ad1476b9251ee6c`.

Дополнительные регрессии включены в те же2 теста:timing-transfer сохраняет
native state/FIFO/observation,requires_grad фиксированного E восстанавливается;
с тем же RNG explicit executor побитно повторяет E+policy;upper resume
совпадает через границу эпизода с очередью заданий. JSON trace действительно
экспортируется. Последний targeted: **2 passed in7,54 s**,
`runs/calm_vertical_execution_contract_pytest.log`.

Финальный полный `.venv/bin/python3 -m pytest -q`:
**232 passed,1 skipped,6 warnings in127,51 s**,
лог`runs/calm_vertical_final_pytest_2026_11_16.log`.
Пропуск прежний —поверхности BodyParts3D. При base-окружении без train
новый CALM-test использует importorskip для Torch/SB3.

Проверки реального интерфейса/рендеринга:

```bash
MUJOCO_GL=egl .venv/bin/python3 scripts/demo_vertical_calm.py \
  --mode hold --seconds 12 --seed 40000 --amplitude-mm 12 \
  --output runs/calm_vertical/final/demo.json \
  --snapshot runs/calm_vertical/final/preview.png
.venv/bin/python3 /tmp/qa_vertical_calm_window.py \
  --controller runs/calm_vertical/upper_sampled_continue_seed0/best.zip \
  --output runs/calm_vertical/final/gui.json
MUJOCO_GL=egl .venv/bin/python3 scripts/demo_vertical_hierarchy.py \
  --mode sine --seconds 12 --output runs/calm_vertical/final/old_default.json
```

EGL PNG просмотрен,заголовок `CALM EXPERIMENT`,тела/цель/телеметрия читаются.
12-с новый demo:RMSE12,197335 мм,срывов0,restart0. GLFW только в собственном
окне:9 ожидаемых клавиш,пауза сохраняет время,`R`=1 reset,`P`=5 native кадров,
exit0. GUI5-с RMSE14,325436 мм —это не подтверждение точности.
Проверенный helper сохранён в `runs/calm_vertical/final/`.
Прежний default12 с:RMSE1,287251 мм,срывов0,restart0;исходная рабочая
модель не подменена. Общий лог:`runs/calm_vertical_final_checks.log`.

Исправленные ошибки новых probes:первый JSON-export завершился TypeError
на numpy.float32 после сохранения D-warmup;экспорт переведён в Python numbers
через ndarray.tolist. Первая дополнительная D-only петля повторно вставляла
тот же rollout в replay;этот warmup не принят. Исправленная петля обновляет
только D/optimizer,сохраняет replay;одна вставка остаётся на PPO-rollout.
Принятый warmup —32×8=256 D updates.

После pilot сделан расширенный read-only аудит D:

```bash
.venv/bin/python3 scripts/audit_vertical_calm.py \
  --controller runs/calm_vertical/hold1_3s_seed0/last.zip \
  --output runs/calm_vertical/final/discriminator_pairs.json
```

На16256 кандидатных wrong-парах фильтр оставляет1240 validation;
conditional ranking50,16%,а не вывод о надёжности по прежним3/3 парам.
Проверены также3752 train пары и до/после D-only с тем же E/policy.
D-only улучшил ranking validation78,06→91,13%;при последующем совместном
обучении условность ухудшалась. Веса при audit не изменяются (проверяется hash).

На этой зацепке выполнен **отдельный**,явно помеченный адресный опыт:

```bash
.venv/bin/python3 -m myo.train_vertical_calm lower \
  --resume runs/calm_vertical/d_warmup_fixed/lower.zip \
  --output runs/calm_vertical/fixed_encoder_long_seed0 --steps 32768 \
  --disc-rounds 4 --freeze-encoder --hold-ms 1000 3000
```

32768 новых transitions,420,99 с,E-gradient0;SHA E до/после совпал.
Mean-diagnostic best0/13;23,33 мм,last0/13;28,06 мм.
Расширенный ranking validation55,24%:фиксация E сама проблему не решила.
Это не повторение прежней heldout-policy проверки:верхний checkpoint
первого pilot остаётся прежним,новый lower изучается отдельно.
Итого163840 lower transitions и16384 upper decisions всей серии.
Raw traces/branch масштабы в `conditioning_probe.json` и
`fixed_encoder_long_seed0/sampled_known_codes_last.json`.
Все jobs завершены;веса/generated data не добавляются в Git.
Финальные `compileall -q` всех новых CALM-модулей/scripts/tests и
`git diff --check` —без ошибок. Локальные Markdown-ссылки и whitespace
новых файлов проверены. Все training summary имеют status `complete`,
manifest SHA совпадает,registry сохраняет `experimental_not_converged`.
Проверка процессов не обнаружила оставшихся собственных Python jobs.
`git check-ignore` подтвердил,что новые веса/registry/PNG остаются ignored.

## Завершённый двухуровневый вертикальный стенд — 2026-11-16

Итоговая модель: `runs/ase_vertical/velocity_calibration_seed0/controller.zip`,
SHA256 `3fd9418100428ce04da901d4e9eef5f2694a4fcef1c7730575630ff753ef0f5c`.
Выбрана до heldout test;после него веса,гиперпараметры и допуски не менялись.
Это PPO плюс однофакторная калибровка actor на train,не успех чистого PPO.
[Архитектура,все опыты,метрики и ограничения](ase-vertical-stand.md).

Последовательно,с `nice -n19 ionice -c3 taskset -c12,13`,
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`,Torch1 поток:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/evaluate_vertical_hierarchy.py \
  --controller runs/ase_vertical/velocity_calibration_seed0/controller.zip \
  --output runs/ase_vertical/velocity_calibration_seed0/final_test.json --split test
.venv/bin/python3 /tmp/qa_vertical_window.py \
  --controller runs/ase_vertical/velocity_calibration_seed0/controller.zip \
  --output runs/ase_vertical/velocity_calibration_seed0/gui_final.json
MUJOCO_GL=egl .venv/bin/python3 scripts/demo_vertical_hierarchy.py \
  --mode sine --seconds 12 \
  --output runs/ase_vertical/velocity_calibration_seed0/default_demo.json \
  --snapshot runs/ase_vertical/velocity_calibration_seed0/preview.png
```

- Полный suite: **230 passed,1 skipped,6 warnings in139,77 s**.
  Пропуск — отсутствующие поверхности BodyParts3D. Лог:
  `runs/ase_vertical_final_pytest_2026_11_16.log`.
- Heldout test: **20/20**,physical failures0;scored RMSE1,065698 мм,
  all-frame RMSE2,772438 мм. Прочитаны все20 результатов,не только итоговый pass.
- Native GLFW/X11:9 ожидаемых клавиш действительно приняты собственным окном;
  пауза сохраняет время, `R` даёт ровно1 reset, `P` —5 интервалов по20 мс;
  процесс завершился с exit0. Итоговый5-с прогон без физических срывов.
  Harness не отправляет события другим приложениям;helper сохранён локально
  рядом с отчётом. Предварительная попытка с25-с timeout/неверными X11
  timestamps не завершилась в срок;исправлены timestamps,таймаут и разделены
  GLFW и EGL проверки. Вывод faulthandler через10 с во время работающего окна
  не является сообщением о падении. Финальная проверка повторена после удаления
  двойной синхронизации viewer.
- Default без `--controller` загрузил manifest/SHA и прошёл12 с:
  RMSE1,287251 мм,срывов0,автоматических перезапусков0.
  `preview.png` отрисован через EGL и просмотрен:тела,цель,легенда,телеметрия
  и подсказки видны;камера2,2 отделяет геометрию от текста.
- Сводный orchestration log:`runs/ase_vertical_final_checks.log`;
  последняя запись — `All final checks passed; no new training after heldout test`.

До открытия test, тем же замороженным кандидатом:

```bash
.venv/bin/python3 scripts/evaluate_vertical_hierarchy.py \
  --controller runs/ase_vertical/velocity_calibration_seed0/controller.zip \
  --output runs/ase_vertical/velocity_calibration_seed0/extended_validation.json \
  --split validation --long --pulses
```

Validation20/20;четыре30-с программы4/4;16/16 ненулевых импульсов±0,5/±2 Н
на100 мс и4/4 baseline. Все20-мс native отсчёты сохранены. Удержания и циклы
без reset. Отдельно все6 режимов демо прошли24 с без срыва/авторестарта;
у sequence большая all-frame RMSE из-за мгновенной смены цели отражена
отдельно от ошибки удержания после приобретения цели.

Адресный тест калибровки и hierarchy: **3 passed in5,25 s** до финального
full suite. Сохраняется точная функция actor приv_ref=0;изменяется один
столбец,остальные веса/critic/frozen lower неизменны. Train-поиск8 множителей
использовал24000 native интервалов;выбор5 зафиксирован до validation/test.
Калибровка не добавляет вымышленные PPO SGD или transitions.

Финальный `compileall -q` новых модулей/runners/scripts и изменённых renderer
прошёл без ошибок; `git diff --check` —чисто. Локальные Markdown-ссылки
в восьми изменённых/новых документах проверены. Manifest имеет status
`validated`,SHA выбранного zip совпадает;все upper summary —`complete`.
Проверка процессов после pipeline не обнаружила оставшихся Python jobs.

Все собственные training jobs завершены. Последняя ветвь длинного GAE
сLR1e−5 исчерпала16384 upper decisions за714,82 с и не улучшила best.
Её test не использовался для выбора итоговой модели. Утомление/масса/задержки
в финальной модели прежние;режимы других масс и перенос на руку не проверены.

## Два уровня вертикального стенда — 2026-11-16

Реализованы `vertical_hierarchy.py`, runner верхней policy и интерактивное
демо. Нижний исполнитель фиксирован; верхняя policy не получает окно эталона
и не обучается повторять коды учителя. Физика прежней variant4 не менялась.

С прежним ограничением нагрузки (один job,affinity12,13,Torch/BLAS1,nice19):

- `.venv/bin/python3 -m pytest -q tests/test_vertical_hierarchy.py` —
  **2 passed in5,50 s**. На время targeted-проверки собственный training job
  был приостановлен и продолжен в `finally`, конкурентной нагрузки не было.
- `.venv/bin/python3 -m pytest -q` — **228 passed,1 skipped,6 warnings
  in104,41 s**. Пропуск прежний — отсутствующие поверхности BodyParts3D.
  Лог:`runs/ase_vertical_hierarchy_pytest_2026_11_16.log`.
- `.venv/bin/python3 -m compileall -q scripts/demo_vertical_hierarchy.py
  scripts/evaluate_vertical_hierarchy.py scripts/probe_vertical_codes.py`
  — без ошибок.
- `scripts/probe_vertical_codes.py --executor
  runs/ase_vertical/repertoire_seed0/best.zip --output
  runs/ase_vertical/repertoire_seed0/chart_probe.json` —13 native проб,
  срывов0. Главная координата даёт−31,85/+17,75 мм за3 с из одинакового
  сбалансированного состояния. PCA использует только train-коды:6 координат
  сохраняют99,704% их дисперсии. Это не доказательство полного рабочего диапазона.

Итоговые проверки обученной верхней policy и GUI записываются после их
выполнения; модульные тесты сами по себе не подтверждают успешное движение.

Дополнительная диагностика:77 проб по осям/углам координат,затем77 с
масштабами×2,по1,5 с. Срывов0,максимум+18,25/+20,84 мм. Обучение на время
каждой пробы было приостановлено. Результаты в `chart_corners.json` и
`chart_scale2.json` у `repertoire_seed0`;полного математического bound нет.

Добавлен отдельный data contract расширенного нижнего репертуара:
23 задания начальной стадии вместо17,включая широкие удержания.
`tests/test_vertical_repertoire.py` проверяет явный перенос всех весов,
нативного состояния и заполненного RMSprop,отказ прежнего loader для нового
контракта,настоящий PPO-update и подключение новых весов к верхнему уровню.
Повторный полный `.venv/bin/python3 -m pytest -q` с тем же ограничением нагрузки:
**229 passed,1 skipped,6 warnings in111,21 s**.
Лог:`runs/ase_vertical_repertoire_pytest_2026_11_16.log`.
Схема,последовательность и текущие ограничения — в
[отчёте двухуровневого стенда](ase-vertical-stand.md).

Уточнение двухуровневого контрактаv2:верхнее действие удерживается100 мс,
нижние команды пересчитываются20 мс,discount/GAE масштабируются по времени.
Добавлены малый старт curriculum и явные ограничения train-code prior.
Полный `.venv/bin/python3 -m pytest -q` — **229 passed,1 skipped,6 warnings
in125,67 s**,лог:`runs/ase_vertical_hierarchy_v2_pytest_2026_11_16.log`.
Проверены точное совпадение пяти lower-шагов с одним upper-шагом и суммы
reward,а также self-contained resume с этим timing и одномерным кодовым prior.
После добавления render-only target marker и PNG-export:
`pytest -q tests/test_vertical_viewer.py tests/test_vertical_visualization.py`
— **3 passed in0,38 s**;компиляция изменённых renderer/demo прошла.

Проверка LR-backoff и renderer:первый targeted запуск дал1 failed/4 passed
из-за слишком строгого равенства двух способов сложения reward
(разница5,55e−17). Допуск изменён на1e−14;физика/reward не менялись.
Повтор: **5 passed in5,57 s**,лог
`runs/ase_vertical_backoff_pytest_final_2026_11_16.log`.
Реальные тесты backoff сохраняют веса/RMSprop,не уменьшают LR повторно
на том же rollout и проверяют новый LR после resume/следующего update.

После focus-sampling targeted **2 passed in8,74 s**:
`runs/ase_vertical_sampling_pytest_2026_11_16.log`. Сериализуются конкретная
последовательность заданий и её указатель;с тем же production callback
следующий rollout/update/RMSprop после resume совпадают точно.
Callback выбирает только следующий эпизод,не меняет уже выданное observation.

Headless `.venv/bin/python3 scripts/demo_vertical_hierarchy.py --controller
runs/ase_vertical/high_v2_smoke.zip --seconds .4 --output ...json
--snapshot ...png` при `MUJOCO_GL=egl` завершился с кодом0:
0,4 с,physical failure false,restarts0,RMSE0,627 мм. Это техническая проверка
с **необученной верхней policy**,не демонстрация освоенного задания.
Кадр `runs/ase_vertical/high_v2_smoke.png` просмотрен:подписи читаемы,
отдельные мышцы/сухожилия и render-only цель видны.

## Начальный исполнитель через код движения — 2026-11-16

Реализованы новая среда вертикальных траекторий, кодировщик/исполнитель/critic,
guarded PPO, strict checkpoint/resume, runner и evaluator. Исходные файлы
физики и прежних policy не менялись. Отдельный прямой исполнитель не обучался.
Архитектура и текущие результаты — в [отчёте](ase-vertical-results.md).

Проверки выполнены с `nice -n 19 ionice -c 3 taskset -c 12,13 env
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`:

- `.venv/bin/python3 -m pytest -q tests/test_vertical_motion.py` —
  **3 passed in7,53 s**. До этого одна проверка ошибочно требовала различить
  продолжения, пока начало движения ещё не входило в400-мс окно; исправлено
  время начала в тесте, физика и правило окна не менялись.
- `.venv/bin/python3 -m pytest -q` — **226 passed,1 skipped,6 warnings
  in110,79 s**. Запуск вне sandbox для существующих localhost UDP-проверок.
  Лог:`runs/ase_vertical_pytest_2026_11_16.log`. Skip — прежние отсутствующие
  локальные поверхности BodyParts3D, не новый coded путь.
- `.venv/bin/python3 -m myo.train_vertical_motion prepare` — strict загрузка
  имеющегося предиктора успешна;7 native проверок малого train-набора без срывов,
  RMSE движений2,21–2,32 мм. Лог:`runs/ase_vertical_prepare_2026_11_16.log`.
- `.venv/bin/python3 -m myo.train_vertical_motion train` — pilot завершён
  после114688 переходов по train/validation-плато;best81920,train/validation7/7.
  112 rollout,2001 принятый SGD,97 откатов,wall time666,49 с.
- `scripts/evaluate_vertical_motion.py --controller .../best.zip --split validation
  --output .../best_validation.json --codes --perturbations` —7/7;known codes
  дают+15,716/−16,197 мм из одинакового состояния. Native импульсы±0,5 Н
  по100 мс:4/6 строгих pass,physical failures0,возврат к baseline у всех.
- Тем же evaluator,последовательно без параллельного job:best train7/7,
  best test7/7;last validation3/7,last test4/7. Новый test открыт после
  фиксации выбора. Лог:`runs/ase_vertical_evaluation_completed_2026_11_16.log`.

Первая попытка evaluation остановилась при JSON-экспорте кодовой пробы:
NumPy float32 не сериализовался. Исправлен только exporter, добавлена проверка
`json.dumps` реальной пробы; веса/физика не менялись. После этого targeted:
**3 passed in7,39 s**, повторный полный pytest с тем же ограничением нагрузки:
**226 passed,1 skipped,6 warnings in113,42 s**.
Лог:`runs/ase_vertical_pytest_final_2026_11_16.log`.

Дополнительно `git diff --check` и компиляция четырёх новых Python-файлов
через `.venv/bin/python3 -m compileall -q` прошли без ошибок.
Все training jobs завершены. Новых GUI/UE проверок и верхней policy пока нет.

## Пересмотр цели и порядка работ с кодами движения — 2026-11-16

По замечанию владельца пересмотрены общий план и план вертикального стенда:
отдельное предварительное обучение прямого исполнителя и обязательный A/B
исключены. Основной путь — сразу кодировщик и исполнитель, curriculum,
проверка известных кодов и ранняя верхняя policy на освоенном репертуаре.
Различие с оригинальным adversarial ASE сохранено явно; алгоритм на него
молчаливо не заменялся. Согласованы README и статус.

`git diff --check` — без ошибок. Inline-проверка через `.venv/bin/python3`
тех же четырёх документов проверила **114 локальных ссылок**, все пути существуют.
Изменена только документация; код, pytest, симуляция и обучение не запускались.

## План реализации ASE на вертикальном стенде — 2026-11-15

Добавлен [план реализации](ase-vertical-implementation-plan.md), ссылки из
общего плана, README и текущего статуса. Проверены существующие модули,
размерности наблюдений, конфигурация физики и наличие локальных checkpoint;
их загрузка и повторная оценка в этой задаче не выполнялись.

Выполнено:

- `git diff --check` — без ошибок.
- Inline-проверка через `.venv/bin/python3`: в `README.md`, `docs/status.md`,
  `docs/ase-motion-codes.md`, `docs/ase-vertical-implementation-plan.md`
  проверено **115 локальных ссылок**, все целевые пути существуют.

Изменена только документация; pytest, симуляция и обучение не запускались.
Новый путь A/B пока является планом, не реализованным контроллером.

## Объединение Linux-исследований и десктопной ветви — 2026-11-14

Перед публикацией main сохранён код и отчёты Linux-исследований, затем
объединены опубликованные изменения Unreal и план ASE из `origin/main`
(`7d838d4`). Конфликты README и двух журналов разрешены с сохранением
обоих направлений; устаревшее утверждение об отсутствии UE-проекта заменено
на фактический статус десктопа. Новых запусков обучения не было.

На объединённом дереве выполнено вне sandbox, чтобы проверить и localhost UDP:

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

**223 passed,1 skipped,6 warnings in100,35 s**.
Лог:`runs/main_publish_2026_11_14_pytest.log`.
Пропущен тест поверхностей BodyParts3D: на ноутбуке нет подготовленного
`data/bodyparts3d/manifest.json`. Причина отдельно подтверждена командой
`python3 -m pytest -q -rs tests/test_unreal_muscles.py` из той же venv.
Нормали и экспорт костей проверены; это не запуск UE/Flesh или GUI на Linux.

`git diff --cached --check` пройден. У документального SVG убраны только
концевые пробелы; до/после сравнены разобранные XML-элементы, геометрия и текст.
В публикацию не включены generated weights/rollouts/assets и личный
`Untitled.ipynb`; его содержимое проверено на неизменность по SHA.
Выводы серии сохранены отдельным разделом
[отчёта о накопительной экономизации](arm-accumulated-economy.md#выводы-для-следующих-опытов--2026-11-14).

## Накопительная экономизация — 2026-11-13

Протокол до запуска: [arm-accumulated-economy.md](arm-accumulated-economy.md).
Новый schema `myo.arm_accumulated_economy.v1` явно сохраняет task+effort reward;
старый source-pinned weakening adapter не редактировался. Родительские веса,
короткая история, задержки, активация и независимая series elasticity прежние.

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_economy_curriculum.py
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused: **2 passed in3,46 s**, `runs/arm_economy_curriculum_tests.log`.
Полный sandbox-запуск: **220 passed,1 failed,6 warnings in112,52 s**,
`runs/arm_economy_curriculum_pytest.log`. Единственный сбой — запрет localhost
UDP-сокета. Отдельный разрешённый запуск той же неизменённой UDP-проверки:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,37 s**. Все221 различных проверок пройдены суммарно в двух
запусках; единого полного221-passed запуска вне sandbox не было.
Проверяются fixed-reference gate, full/tail затраты, неизменная физика при тех
же командах, точный новый reward, настоящий PPO update, перенос nominal,
сохранение RMSprop и отказ при подмене сохранённого reward.

Обучение выполнено командами из [протокола](arm-accumulated-economy.md):
`train_arm_economy_curriculum.py --out runs/arm_economy_curriculum_10ms/main`,
затем `train_arm_economy_continuous_control.py --reference
runs/arm_economy_curriculum_10ms/main --out runs/arm_economy_curriculum_10ms/continuous`.
Оба запуска завершены;nice19/ionice idle,CPU12–13,Torch/BLAS1,четыре
последовательные DummyVecEnv и один evaluation process. Initial перенесена
с прежнего controller;веса/RMSprop сохранены,все метрики свежих трёх native
оценок совпали с исходными. Первые два отчёта continuous control точно совпали
с первым циклом короткого контроля;дальше продолжались last weights/RMSprop.

Фактически по22528 PPO transitions/1760 SGD в каждой из трёх ветвей,
ещё704 принятых auxiliary SGD у intervention. Всего67584 transitions,
5280 PPO SGD,704 auxiliary SGD,без KL-обрезаний. Цепочка11 принятых шагов
проверена по parent path/SHA;сохранённый source checkpoint не менялся.
Все snapshots executed source совпали с текущими файлами. Сводка и проверяющий
script:`runs/arm_economy_curriculum_10ms/study_summary.json` и `summarizer_source.py`.

Локально3/3 на75°:mean(a²)−15,07%,RMSE0,226→0,471° в fixed допуске.
Exploratory secondary выбран до transfer по не худшему RMSE каждого старта:
−14,34%,0,224°. Control best=initial;continuous last дороже исходного на8,75%.
Аудит actual deterministic traces показал,что у primary потеря позиционной
награды в19,47 раза выше выигрыша effort. Сам по себе этот расчёт не проверяет
арифметику GAE и не устанавливает причинное объяснение всех PPO gradients.

`finalize_arm_economy_curriculum.py --root runs/arm_economy_curriculum_10ms/main
--continuous runs/arm_economy_curriculum_10ms/continuous --precision-matched
--out runs/arm_economy_curriculum_10ms/transfer`:все группы завершены.
Primary/secondary pilot19/20 и18/20 против20/20,known test9/11 и7/11 против10/11.
Новые60/90°6/6 у обоих. Удержание75°20 с:1/1 у обоих,comparative gate пройден;
экономия14,91%/14,15%,RMSE0,6086°/0,3683° против0,4759°.
Physical failures0. Полные36 train/validation после отказа retention не выполнялись.
Control baseline pilot/known-test воспроизведены точно;continuous best имеет
те же bytes/metadata,поэтому его transfer отчёты явно reused от control.

`probe_arm_economy_perturbations.py --transfer
runs/arm_economy_curriculum_10ms/transfer/summary.json --out
runs/arm_economy_curriculum_10ms/perturbations`:16 свежих native эпизодов,
по8 на55/75/95/125°,±1 Н на100 мс с2,5 с,эпизод6 с. Исходные8 pulse rows
переиспользованы по SHA. На75° оба2/2,включая сравнительные ограничения;
Primary8/8 абсолютных pass,но gate не пройден на125° по точности.
Secondary6/8,оба провала125°. Physical failures0. Проверены actual force
steps,prehistory и реакция native qvel;нет rescue torque/reset.

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_economy_curriculum_10ms/main/weakening/cycle_10_ppo_1.zip \
  --mass .5 --tilt 30 --initial-angle 75 --target 75 --seconds .05
```

Пять физических шагов,failure=false (`runs/arm_economy_curriculum_demo_smoke.log`);
это проверка загрузки,не новая оценка качества. GUI не открывался.
`py_compile` новых modules/runners/tests и `git diff --check` прошли.
Все jobs завершены;default исходный,после transfer веса/параметры не менялись.

## Ослабление команд — 2026-11-13

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_weakening.py
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused после исправления KL-проверки: **2 passed in5,93 s**;
после добавления moment-aware regression: **3 passed in7,83 s**.
Первый полный sandbox-запуск: **217 passed,1 failed,6 warnings in148,04 s**.
Итоговый после нового loss: **218 passed,1 failed,6 warnings in176,86 s**.
Единственный сбой — запрет локального UDP-сокета. Отдельный разрешённый запуск:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,40 s**. Все219 различных проверок пройдены суммарно:
218 в итоговом sandbox-запуске, неизменённый UDP-тест отдельно вне sandbox.
Единого полного219-passed запуска вне sandbox не было.
Логи: `runs/arm_weakening_tests_checked.log`, `runs/arm_weakening_pytest.log`,
`runs/arm_weakening_objective_tests.log`, `runs/arm_weakening_objective_pytest.log`.

Проверяются causal gate синтетических labels, сохранение `g@mu`, настоящее
уменьшение nominal-команды через веса, отсутствие обновления critic на auxiliary
шаге, точная likelihood независимой Beta, исходная физика, PPO update,
strict roundtrip и полный откат weights/RMSprop при KL-отказе.
Парная regression-проверка нового loss подтверждает меньший RMS сдвига
активного момента-прокси при сохраняющемся уменьшении команд.
Первый focused-запуск1 passed/1 failed выявил потерю малой положительной
Beta KL в float32; проверка перенесена в float64. Лог сохранён отдельно.

Initial20-case оценка `runs/arm_weakening_10ms/checked/initial.zip` полностью
совпала с baseline по всем метрикам; deterministic-команды исходной policy
при переносе сохранены. Один preflight до обучения остановился на сравнении
tuple-условий со списками из JSON. Исправлено нормализацией pilot в JSON-форму;
0 PPO transitions/0 auxiliary updates, `pilot/aborted.json`. Дополнительная
парная native-диагностика показала побитовое совпадение действий/наблюдений
на семи завершённых условиях до остановки; это не новая полная assessment.

Завершён [matched pilot ослабления](arm-weakening.md):16x Beta в обеих ветвях,
task-only PPO против auxiliary weakening+PPO. Actual бюджет20480 PPO transitions,
1600 PPO SGD,159 auxiliary attempts, включая3 попытки начавшейся неоценённой
фазы; это не полностью выполненные четыре цикла каждой intervention.
Coarse остановлен ради меньшего auxiliary LR; fine/moment — после двух циклов
без принятого улучшения. Все checkpoints/статусы/снимки source в ignored
`runs/arm_weakening_10ms/`, сводка `study_summary.json`.

Frozen auxiliary+backtracking candidate: pilot20/20, mean(a²)−1,9497%,
tail coactivation−0,9451%, RMSE0,79560→0,80137°. Дополнительные native оценки:
6/6 local,35/36 train+validation,10/11 known test,3/3 удержания по20 с;
physical failures0. Строгий retention **не пройден** на удержании30°:
RMSE0,374735→0,737691° при допустимом ухудшении0,25°. Все прежние pass
по абсолютным task-порогам сохранены, но кандидат не заменяет исходное демо.

Отдельный `scripts/evaluate_arm_weakening_perturbations.py` проверил original
и candidate на55/75/95/125°,±1 Н касательной силы на COM payload на100 мс
с2,5 с в6-с эпизодах. Оба8/8,physical failures0,comparative gate пройден.
Проверены десять force steps, одинаковая prehistory пары±pulse и различие
реальной qvel после pulse. Это проверка небольших возмущений, не общая
гарантия устойчивости. Отчёт `perturbations/summary.json`.

После добавления schema dispatch в viewer:

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_weakening.py \
  tests/test_arm_timing.py tests/test_arm_relaxation.py tests/test_arm_correlated_relaxation.py
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_weakening_10ms/backtracking/fraction_0.5.zip \
  --mass .5 --tilt 30 --initial-angle 20 --target 75 --seconds .05
```

Итоговый focused по указанным четырём файлам: **10 passed in7,62 s**
(`runs/arm_weakening_final_focused.log`).
Headless demo: пять native steps,0,05 с, failure=false; это проверка загрузки,
не оценка motor skill (`runs/arm_weakening_demo_smoke.log`). GUI не открывался.
Старые pinned-модули и демонстрационный checkpoint не менялись.
`py_compile` новых modules/runners, loader dispatch и `git diff --check` прошли.
Python3.12.16,Torch2.15.0+cpu,MuJoCo3.17.0,SB3 2.9.2,NumPy2.5.4,
Gymnasium1.4.0; `checked/environment.json`. Обучение/оценки ограничены CPU12–13,
nice19/ionice idle,Torch/BLAS1,одним evaluation worker.

## Коррелированный остаток исследования — 2026-11-12

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_correlated_relaxation.py
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused: **2 passed in7,71 s**. Полный sandbox-запуск: **215 passed,
1 failed,6 warnings in143,29 s**. Единственный сбой — запрет localhost UDP.
Отдельный разрешённый запуск вне sandbox:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,35 s**. Все216 разных проверок пройдены в двух запусках;
единого полного запуска216 passed вне sandbox не было. Логи:
`runs/arm_correlated_10ms_tests.log`, `runs/arm_correlated_10ms_pytest.log`.
Результат отдельного UDP-теста сохранён в выводе инструмента.

Новые проверки: точная joint log-probability с якобианом sigmoid, положительная
полноразмерная ковариация, равные одномерные маргиналы диагонального контроля,
подавление момента-прокси корреляцией, конечные градиенты, перенос nominal,
неизменная физика при одинаковых командах, PPO update, strict roundtrip.
Это не проверка успеха моторного обучения.

Native-пробы выполнены двумя запусками [описанного исследования](arm-correlated-exploration.md):
grid9 на75° и три проверочных положения; затем узкий вариант0,05/0,001
на55/65/75/85/95/125°, с диагональным контролем. По64 команды каждого
распределения, полный native snapshot, первая команда10 мс и общее
продолжение90 мс. Reward на10 baseline-шагах каждого состояния совпала
с исходным wrapper и efficiency-добавками до1e−12. Общий probe gate
не пройден на125°; локальный PPO-пилот разрешён отдельно с сохранением
высоких углов в retention gate. Native GUI не открывался.

`.venv/bin/python3 -m py_compile src/myo/arm_correlated_relaxation.py
scripts/probe_arm_correlated.py scripts/train_arm_correlated.py
scripts/train_arm_relaxation.py` и `git diff --check` прошли.
Python3.12.16,Torch2.15.0+cpu,MuJoCo3.17.0,SB3 2.9.2,NumPy2.5.4,
Gymnasium1.4.0; `runs/arm_correlated_10ms/environment.json`.

`scripts/audit_arm_correlated_gradients.py --checkpoint
runs/arm_correlated_10ms/low_lr_rounds/continuous/initial.zip --out
runs/arm_correlated_10ms/gradient_audit_checked` собрал1024 transitions без
optimizer updates. Проверено побитовое равенство всех весов и buffers до/после.
Reconstructed gradient diagnostic не доказывает корректность reward attribution
или успех обучения; метод и пределы интерпретации — в отчёте.

PPO-пилот завершён: по16384 transitions, восемь полных20-case оценок;
все candidates20/20, physical failures0.933/990 SGD, по6 KL-остановок
из16 rollout на ветвь. Выбранные pilot candidates формально дешевле исходной
лишь на0,000417%/0,001627%; коактивация не уменьшилась. Практического
успеха нет. После завершения учебных блоков отдельная стадия extended checks
остановлена в начале повторной оценки original; незаконченные результаты
не используются. Для изменённых candidates test/long-hold проверки не заявляются.
Итог сохранён из полных pilot artifacts, `status=complete,success=false`,
`low_lr_rounds/finalizer_source.py`; демонстрационная policy исходная.

Actual parent→initial проверка: `policy.pth` побитово одинаковы, совпали
все40 тензорных записей RMSprop, изменён назначенный LR. Initial двух
ветвей и их первый4096-step блок побитово одинаковы по weights/RMSprop;
первый блок совпал и по всем20-case метрикам. Исходный checkpoint не менялся.
Данные: `runs/arm_correlated_10ms/low_lr_rounds/{summary.json,table.json}`;
логи `runs/arm_correlated_10ms_low_lr_rounds.log`. Отдельный preflight LR1e−5
остановлен после4096 transitions/4 SGD из-за KL7,7…39,9;
его результат не смешан с новым matched запуском1e−7.

После полного pytest менялись только runners/отчёты, не физика, reward,
distribution module или tests. Финальный `py_compile` включает также
`scripts/audit_arm_correlated_gradients.py`. Повторный `git diff --check` прошёл.

## Согласованное расслабление в PPO — 2026-11-12

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_relaxation.py tests/test_arm_efficiency.py
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused: **4 passed in5,79 s**. Полный sandbox-запуск: **213 passed,
1 failed,6 warnings in127,86 s**. Единственный сбой — прежний запрет
localhost UDP-сокета. После разрешённого запуска этого теста вне sandbox:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,27 s**. Итого все214 различных проверок пройдены
в двух запусках; единого полного запуска214 passed вне sandbox не было.
Логи: `runs/arm_relaxation_10ms_focused.log`,
`runs/arm_relaxation_10ms_pytest.log`; результат отдельного UDP-теста
зафиксирован в выводе инструмента.

Проверены точные likelihood совместной/факторизованной смесей, одинаковые
маргиналы и разная корреляция, конечные градиенты actor и энтропии,
перенос nominal-команд, PPO update, strict roundtrip и идентичность
физических результатов при одинаковых командах. Проверка энтропии
не устанавливает малую дисперсию её Monte Carlo оценки.

Физическая диагностика:

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/probe_arm_relaxation.py \
  --out runs/arm_relaxation_10ms/probe
```

Четыре состояния55/75/95/125°,16 native branches по200 мс; все80
контрольных шагов совпали с независимым продолжением исходной среды
с точностью1e−10 по углу/скорости/активациям/натяжениям/capacity.
Расслабление0,25 через100 мс снижает квадрат активации на30–31,5%,
разница угла<0,025°. Это проверка локальных направлений, не выученный навык.
Запущен matched PPO по [протоколу](arm-coordinated-relaxation.md).

`.venv/bin/python3 -m py_compile src/myo/arm_relaxation.py
scripts/probe_arm_relaxation.py scripts/train_arm_relaxation.py
scripts/demo_arm_preacher.py` и `git diff --check` выполнены успешно.
После полного pytest исправлен только диагностический callback нового runner:
pressure читается перед шестью новыми каналами, добавлены progress logs.
Физика, reward, распределение и serialization после pytest не менялись.

Окружение: Python3.12.16, Torch2.15.0+cpu, MuJoCo3.17.0,
SB3 2.9.2, NumPy2.5.4, Gymnasium1.4.0. Ресурсы и версии также сохранены
в `runs/arm_relaxation_10ms/environment.json`. Native GUI не открывался.

Matched PPO завершён нормально: по65536 transitions, independent5120 SGD,
joint5093(одна KL-остановка из64 rollout). Initial обеих ветвей совпали
побитово по `policy.pth` и `policy.optimizer.pth`. Все40 тензорных записей
RMSprop совпали с исходным parent; LR назначен1e−5 вместо1e−4.
Обе initial20-case оценки совпали с baseline по всем метрикам.
Новой допустимой policy нет: best=initial. Итоговые baseline checks:
6/6 дополнительных test,35/36 прежних train/validation,10/11 известного test,
3/3 удержаний по20 с; все assessment failures0. Эти unchanged-best результаты
не являются достижением нового обучения. Основной запуск2126,96 с,
`status=complete`, `success=false`; лог `runs/arm_relaxation_10ms_comparison.log`.

Дополнительная физическая диагностика:

```bash
nice -n 19 ionice -c 3 taskset -c 12,13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/audit_arm_relaxation.py \
  --root runs/arm_relaxation_10ms/comparison \
  --out runs/arm_relaxation_10ms/action_audit_final
```

Выполнена из одного и того же native snapshot; по64 одношаговых samples
каждой initial policy и контрольная mean-проба, горизонт100 мс.
Настоящая reward-формула сверена на10 контрольных шагах с wrapper до1e−12.
Без остаточного шума: mean(a²)−1,523%, максимальная разница угла0,00191°,
скорости0,0713°/с; return delta`+9.65e-5`. Joint со случайным остатком:
8/64 экономных проб с положительной разницей return; independent3/64.
Это короткий conditional return без critic bootstrap, **не PPO advantage**.
Средние return deltas отрицательные из-за скорости; детали в отчёте.
Лог `runs/arm_relaxation_10ms_action_audit_final.log`, traces и summary
в одноимённом каталоге. Это не обучение и не новое качество controller.

Новый checkpoint schema проверен в общем demo loader:

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_relaxation_10ms/comparison/joint/best.zip \
  --mass .5 --tilt 30 --initial-angle 75 --target 75 --seconds .03
```

Три10-мс шага, failure=false. Это headless plumbing; выбранные веса исходные,
дополнительное исследование выключено, GUI не проверялся. Лог:
`runs/arm_relaxation_10ms_demo_smoke.log`. Все обучающие/оценочные jobs завершены.

## Устойчивое экономичное удержание 10/10 мс — 2026-11-12

```bash
nice -n 19 taskset -c 12-13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_efficiency.py
nice -n 19 ionice -c 3 taskset -c 12-13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Focused: **2 passed in 5,45 s**. Физика/наблюдения совпадают с исходным
10/10-мс стендом при тех же командах, стоимость считается по фактической активации;
новый checkpoint загружается с optimizer, gate отвергает jitter/замедление.
Полный запуск: **211 passed,1 failed,6 warnings in224,40 s**. Единственный
сбой — `PermissionError` при localhost UDP в sandbox, не изменение reward.
Этот тест повторён с разрешённым локальным сокетом:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

Отдельный повторный запуск: **1 passed in0,44 s**,
лог `runs/arm_efficiency_10ms_udp_pytest.log`. Все212 проверок пройдены
суммарно в полном sandbox-запуске и повторе единственного socket-теста;
единого полного запуска212 passed вне sandbox не выполняли.
Логи остальных проверок: `runs/arm_efficiency_10ms_pytest.log` и focused output.
Обучение выполняется по [заранее записанному протоколу](arm-efficiency-10ms.md),
лог `runs/arm_efficiency_10ms_aligned.log`. До обновления policy исходная сеть
прошла20/20 локальных/retention условий; это baseline, не результат экономизации.

После фиксации initial двух ветвей проверены SHA вложенных `policy.pth` и
`policy.optimizer.pth`: Control и Effort совпадают побитово. Первые32768
Control повторили все численные нетайминговые поля CSV Stability (32 rollout),
не являются независимым seed. Execution identity исходного и сохранённого
Stability best совпала; это основание переиспользовать их итоговые replay.

Проверен вход нового contract в demo (только plumbing, не новый навык):

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_efficiency_10ms/aligned/stability/best.zip \
  --mass 0.5 --tilt 30 --initial-angle 75 --target 75 --seconds 0.03
```

Три10-мс шага, failure=false; настоящий GLFW viewer не открывался.

Основной опыт завершил163840 новых transitions и12800 SGD без KL-остановок:
Stability32768,Control/Effort по65536. Все assessment physical failures0.
Новые допустимые best не найдены,выбраны initial; результаты last и критерии
приведены в отчёте. Control/Effort last:15/20;2,620°;mean(a²)0,07021 и
17/20;2,663°;0,06056. Это не успешная экономизация.

После завершения оптимизации и полного итогового replay исходной policy
остановлены только повторы одинаковых best. Выполнен:

```bash
nice -n 19 ionice -c 3 taskset -c 12-13 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/finalize_arm_efficiency.py \
  --out runs/arm_efficiency_10ms/aligned
.venv/bin/python3 runs/arm_efficiency_10ms/aligned/summarize.py
```

Finalizer проверил одинаковые weights,execution contracts и побитово
равные pilot physical traces. `summary.json`:status=complete,success=false;
`finalization.json` фиксирует reuse. Неизменившаяся policy:6/6 дополнительных
движений,35/36 прежних train+validation,3/3 удержаний по20 с,10/11 известного
test. Лог —`runs/arm_efficiency_10ms_finalization.log`.

С тем же resource-префиксом выполнены одноразовые диагностические источники:

```bash
.venv/bin/python3 runs/arm_efficiency_10ms/aligned/probe_activation_bias.py
.venv/bin/python3 runs/arm_efficiency_10ms/aligned/probe_concentration.py
```

В первой пробе фиксирован вход policy,20 с команд с10-мс периодом,
активационный фильтр сверяется с нативными1-мс подшагами:
max error2,22e−16. Шум дал положительное смещение средней активации,
снижение разброса его уменьшило. Вторая проба —одна closed-loop траектория
75°,seed0,4 с,без обучения/смены weights:Beta×4 дала RMSE1,250° и RMS
скорости8,975°/s;Beta×16 —0,593° и2,612°/s. Это диагностика механизма,
не новая выученная policy или проверка обобщения. Источники/NPZ/JSON с SHA
сохранены в ignored каталоге. Логи рядом: `*_activation_bias.log`,
`*_concentration.log`. Все workers закрыты.

После исключения повторных replay в runner выполнен синтаксический контроль:

```bash
.venv/bin/python3 -m py_compile src/myo/arm_efficiency.py \
  scripts/train_arm_efficiency.py scripts/finalize_arm_efficiency.py \
  scripts/demo_arm_preacher.py
```

Ошибок нет. Изменение только организации отчётов/кэша не выдается за
повторное полное обучение: текущий результат получен сохранённым исходником
runner в каталоге опыта. Модуль reward/физические исходники после испытаний
и начала обучения не менялись; новые checkpoints продолжают strict-load.

## Аудит усилий и коактивации — 2026-11-12

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_tension_diagnostics.py
```

**2 passed in0,16 s**. Проверены порядок усреднения коактивации,реальные
знаки/плечи моментов и нулевая механическая мощность при статическом усилии.
Pinned dynamics/timing/reward/observations/checkpoints не редактировались.
Полный pytest сегодня не повторялся;это новые read-only диагностические скрипты.

С CPU12–13,nice19,ionice idle,Torch/BLAS1 выполнены:

```bash
.venv/bin/python3 scripts/audit_arm_tension.py \
  --out runs/arm_effort_curriculum/tension_audit --workers 2
.venv/bin/python3 scripts/audit_effort_gradients.py \
  --out runs/arm_effort_curriculum/tension_audit/gradient_analysis.json
.venv/bin/python3 runs/arm_effort_curriculum/tension_audit/derive_analysis.py
```

Полные resource-префиксы и методика —[в отчёте](arm-tension-audit.md).
282 эпизода,64000 решений,8 контроллеров/режимов:старые5 policy+heuristic
на18 train/27 validation,новая policy+heuristic на6 отдельных пробах.
Основной replay завершён за478,98 с,все jobs закрыты;training не запускался.
Все старые pass/failure,RMSE иmean(a²) совпали с историческими оценками
(RMSE delta<1e−9°,cost delta<1e−12). Новый15°/30-с probe подтверждает
сильную коактивацию и падение capacity proxy BIClong до0,778 при0,5 кг.
Сравнение75° отдельно исключает влияние нижней пассивной пружины.

Первые1024 matched учебных перехода восстановлены точно по физике;
logp в оригинальном batch4 совпал точно,value max error1,91e−6.
Batch1024 даёт logp roundoff до1,526e−4;в начальном surrogate ratio1
вычислен с одинаковым ядром. Проверка неизменности всех policy tensors
и optimizer_steps прошла:градиенты измерены без обновления весов.
Reward delta соответствует`-.01*mean(a²)` с ошибкой≤1,71e−17.
Нормы actor-gradient:task6,625,effort credit1,409,entropy regularizer0,173
в этом начальном full-batch diagnostic;это не весь реальный PPO-run.
АртефактыJSON/NPZ и snapshots источников остаются локальными ignored.

## Поэтапный PPO при10/10 мс — 2026-11-11

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_curriculum.py tests/test_arm_timing.py
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Результаты: **5 passed in3,04 s**; **207 passed,6 warnings in109,26 s**.
Полная регрессия выполнена с разрешённым локальным UDP-сокетом.
Проверено сохранение весов/моментов RMSprop между заданиями,изменение LR
в schedule и optimizer,strict reload и следующий реальный PPO-update.
Это проверка механизма продолжения,а не освоения заданий.
Запущен `scripts/train_arm_curriculum.py --out runs/arm_timing/curriculum_10ms`
с теми же ограничениями CPU/потоков;[протокол и результаты](arm-curriculum-10ms.md).

После добавления явного resume и защиты от ложного плато при улучшении полного
train gate повторён полный набор: **208 passed,6 warnings in91,85 s**;
лог `runs/arm_curriculum_pytest.log`. Первое обучение завершено:
локально9/9 train,6/6 validation;расширенный набор27/27 train,8/9 validation.
Запущено продолжение той же стадии с меньшим LR:

```bash
.venv/bin/python3 scripts/train_arm_curriculum.py \
  --out runs/arm_timing/curriculum_10ms_refine \
  --resume runs/arm_timing/curriculum_10ms/angle_range/best.zip \
  --learning-rate 0.00003
```

Полная команда использует те же nice/ionice/taskset/BLAS ограничения выше.
Решение о продолжении принято по validation,без чтения промежуточных test-оценок.

Обучение завершено,программа остановлена перед массами/ориентациями:

| Лучшие веса | Train | Validation | Test |
| --- | --- | --- | --- |
| Local precision,131072 | 9/9;1,373° | 6/6;0,945° | 6/6;1,084° |
| Angle range,229376 | 27/27;0,916° | 8/9;1,001° | 10/11;1,524° |

Здесь средние tail RMSE последней секунды,physical failures0. Условия0,5 кг,
плечо30°,capacity1,4 с. Прежние6 validation-условий проходят все проверки
расширения/уточнения. Уточнение3e−5 выполнило65536 переходов/5120 updates
без KL-stop,но best остался входным parent;last val8/9;2,309°.
Первый запуск360448 фактических переходов,вместе с уточнением425984;
счётчик выбранной линии229376. Провалыval/test относятся к неизученной
промежуточной цели25°,проверка меньшего LR их не устранила.

Проверен строгий loader нового best через headless-demo:

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_timing/curriculum_10ms/angle_range/best.zip \
  --mass 0.5 --tilt 30 --initial-angle 20 --target 75 --seconds 4
```

Результат4 с,failure=false,full RMSE14,040539° с учётом начальной ошибки55°.
Для того же перехода итоговый test:tail RMSE0,184843°,
установление1,09 с,перелёт0,193873°. GUI не проверялось.
Вес/ориентация и reward экономии не расширялись. Логи и checkpoint остаются
локальными ignored;[подробный отчёт](arm-curriculum-10ms.md).

## Прямой PPO с новым таймингом руки — 2026-11-11

С CPU12–15,nice19,ionice idle и одним Torch/BLAS-потоком выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_timing.py
.venv/bin/python3 -m pytest -q
```

Timing-проверки: **3 passed in3,59 s**,повтор после уточнения общей нормировки
**3 passed in3,68 s**. Полная регрессия: **205 passed,6 warnings in120,35 s**,
включая UDP-тесты вне socket sandbox;лог `runs/arm_timing_pytest.log`.
Проверены10-мс транспорт,отдельная активация15/50 мс,lossless pending FIFO,
native replay,реальный fresh PPO-update,пустой начальный optimizer и строгий
тайминг checkpoint. Эти проверки не означают освоение motor task.

Запущено самостоятельное обучение с прежними4×128 SiLU/RMSprop/LR1e−5,
без переноса weights/optimizer,предиктора и иерархии:

```bash
.venv/bin/python3 scripts/train_arm_timing.py --out runs/arm_timing/fresh_10ms
```

Новые задержка/период10/10 мс;physics1 мс,остальная механика прежняя.
После262144 transitions и20480 RMSprop updates остановка по validation-плато,
не по cap1048576. Все256 rollouts выполнили по80 updates;KL-остановок0.
Последние веса:train0/18;19,561°,validation0/27;17,785°,известный test0/8;17,432°,
physical failures0. Best остался initial:0/18;18,851°,0/27;17,128°,0/8;16,801°.
Повторные train/validation оценки после reload точно совпали с кривой.
Полезная policy не получена;не объявляем снижение задержки причиной неуспеха:
прежний успешный checkpoint имел длительную предысторию обучения.
Демо-loader распознаёт новый отдельный контракт;GUI пока не проверялось.
[Полный протокол](arm-timing-10ms.md).

После добавления нового demo-loader:
`.venv/bin/python3 -m pytest -q tests/test_demo.py` — **16 passed in1,19 s**.
Реальные headless-запуски (с тем же resource-prefix):

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_timing/fresh_10ms/last.zip --mass 1 --tilt 120 --initial-angle 125 --target 125 --seconds 4
.venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_exploration/stall_audited_continuation/best.zip --mass 2 --tilt 120 --initial-angle 135 --target 135 --seconds 4
```

Оба корректно загрузились и завершили4 с без physical failure. Новый10-мс
checkpoint:400 решений,full RMSE19,3759°;старый40/20-мс:200 решений,
full RMSE4,7133°. Это проверка runtime-совместимости,не matched-сравнение
обучения:цели/массы разные,а full RMSE включает холодный переходный процесс
и не равна tail-метрике основных таблиц. Новая GUI-сессия не открывалась.
Учебные и оценочные workers закрыты после завершения прогона.

## Верхняя нейросеть над frozen lower — 2026-11-11

С прежним префиксом CPU12–15,nice19,ionice idle,Torch/BLAS1 выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_neural_upper.py
.venv/bin/python3 scripts/train_arm_neural_upper.py --lower runs/arm_hierarchy/inverse_cold_grid/best.zip --out runs/arm_hierarchy/neural_upper --warm-updates 2000 --ppo-steps 32768
.venv/bin/python3 scripts/demo_arm_hierarchy.py --motion test_lower
```

Тесты upper: **2 passed in3,79 s**. Проверяют маскирование ответа эвристики,
тот же physical replay через frozen lower,досчёт двух flush-интервалов,
отсутствие lower weight updates при настоящем PPO-step,self-contained
checkpoint без исходного lower-file и renderer-adapter через оба wrappers.
Первый training запуск остановился до warmup:timing guard обнаружил,что
последние два интервала больше не содержат новых заданий. После исключения
их из imitation pairs выполнен полный запуск2000 warm updates +32768 PPO.

Best —imitation1500. Вся neural hierarchy:train11/11;mean RMSE угла1,030°,
validation5/5;1,021°,известный test3/3;1,043°,physical failures0. Lower frozen.
Upper PPO:validation0/5 после16384,3/5 после32768 против5/5 у warmup;
не улучшил best. Выбранный critic ещё начальный и не нужен для исполнения;
EV обученной PPO-ветви нельзя приписывать выбранному imitation-checkpoint.
Условия прежние:120–135°,1 kg,наклон120°,capacity1,6 s.
Headless default-демо с обоими neural policies:302 steps,failure=false,
test_lower RMSE1,3751°. Новое GUI-окно не открывалось.

Первая полная регрессия нового этапа:201 passed,1 failed. Причина —добавленный
renderer-тест читал загруженный env до обязательного `reset`;исправлен setup
теста,реальные physics/policy не менялись. Повтор двух upper checks успешен;
итоговый полный запуск: **202 passed,6 warnings in115,15 s**,включая localhost
UDP вне socket sandbox. Лог: `runs/arm_hierarchy/pytest_final.log`.
Подробный отчёт —[arm-neural-upper.md](arm-neural-upper.md).

График нижнего этапа построен Matplotlib3.10.7/NumPy2.5.4 в изолированном
временном uv-окружении;зависимости проектной `.venv` не менялись:

```bash
UV_CACHE_DIR=/tmp/myo-plot-cache MPLCONFIGDIR=/tmp/myo-mpl \
uv run --no-project --python .venv/bin/python3 \
  --with matplotlib==3.10.7 --with 'numpy<3' python3 scripts/plot_arm_hierarchy.py
```

SVG сохранён в `docs/images/arm-hierarchy-trajectories.svg`,PNG-preview
просмотрен локально;это график численных rollouts,не проверка GLFW-окна.

## Иерархия ускорений руки — 2026-11-11

Команды ниже выполнены локально с префиксом `nice -n19 ionice -c3 taskset -c12-15`,
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`; тяжёлые jobs последовательно.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_hierarchy.py
.venv/bin/python3 scripts/train_arm_hierarchy.py --out runs/arm_hierarchy/feasibility --heuristic
.venv/bin/python3 scripts/train_arm_hierarchy.py --out runs/arm_hierarchy/ppo_lr1e5 --steps 65536
.venv/bin/python3 scripts/train_arm_hierarchy.py --out runs/arm_hierarchy/ppo_stall_lr1e5 --steps 65536 --broaden
```

**5 passed in3,49 s**: производные и развороты траекторий, очередь ускорений
40–60 ms/досчёт конца, точное native-воспроизведение одинаковых excitations,
отсутствие текущей и прошлых позиционных целей, реальный PPO-update/strict
roundtrip и перенос actor при фиксированной старой цели без нового goal-входа.
Это проверка механизма,не результата обучения.

Heuristic allocator:12/13,physical failures0,mean RMSE угла2,117°,ускорения
0,8123 rad/s². Обе fresh-PPO ветви завершены по65536 transitions,gate не
пройден. Без расширения best=last:train0/7,val0/3,test0/3;с расширением
best=initial,также0/7,0/3,0/3. Полная таблица,правила отбора и дальнейший
опыт с переносом —[arm-acceleration-hierarchy.md](arm-acceleration-hierarchy.md).

Python3.12.16,Torch2.15.0+cpu,MuJoCo3.17.0,Gymnasium1.4.0,SB3 2.9.2.
Исходная git-база4c77d52,новые модули локальные. Physics/policy источники,
проверяемые прежними checkpoint,не изменялись. Изначальный запуск SubprocVecEnv
в sandbox остановился при bind локального IPC-сокета; оба выполненных
four-worker запуска разрешены вне socket sandbox с прежними CPU-ограничениями.

Дальнейшие jobs выполнены последовательно:

```bash
.venv/bin/python3 scripts/train_arm_hierarchy.py --out runs/arm_hierarchy/fixed_goal_actor_lr1e5 --steps 65536 --initial-actor runs/arm_exploration/stall_audited_continuation/best.zip
.venv/bin/python3 scripts/pretrain_arm_inverse.py --out runs/arm_hierarchy/inverse_relabelled --updates 3000
.venv/bin/python3 scripts/pretrain_arm_inverse.py --out runs/arm_hierarchy/inverse_augmented --updates 3000 --augment-from runs/arm_hierarchy/inverse_relabelled/best.zip
.venv/bin/python3 scripts/pretrain_arm_inverse.py --out runs/arm_hierarchy/inverse_counterfactual --updates 1500 --augment-from runs/arm_hierarchy/inverse_relabelled/best.zip --native-selection
.venv/bin/python3 scripts/pretrain_arm_inverse.py --out runs/arm_hierarchy/inverse_cold_grid --updates 3000 --native-selection --cold-grid
```

PPO с переносом:0/7 train,0/3 val,0/3 test,validation RMSE4,908°.
Суммарно три PPO-ветви196608 transitions;это не успешный PPO-lower.
Первый inverse:6/7,3/3,2/3. Два добавочных раунда завершились по stop
после1000 updates без улучшения своего selection,best=initial.

**Итог inverse_cold_grid:**3298 train examples/11 episodes,1500 validation/5
episodes,Adam1e−3,3000 updates,best2000 по native validation.
Train11/11;mean RMSE1,075°,расширенный validation5/5;1,122°,известный
test3/3;1,136°,physical failures0. Эти результаты получены без PPO-обучения
нижнего actor в финальной ветви. Нейросеть верхнего уровня пока не обучена.
Условия:1 kg,наклон120°,локальная зона120–135°,capacity1 в reset,6 s.
Известный test после анализа провала134° не является новым независимым holdout.

После всех изменений выполнен единый полный запуск с localhost UDP вне
socket sandbox и прежними ограничениями ресурсов:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/diagnose_arm_hierarchy.py runs/arm_hierarchy/inverse_cold_grid/best.zip --out runs/arm_hierarchy/inverse_cold_grid/diagnosis.json
.venv/bin/python3 scripts/demo_arm_hierarchy.py --motion test_lower
```

**200 passed,6 warnings in95,14 s**. Лог: `runs/arm_hierarchy/pytest.log`.
Новые8 behavioral checks включают renderer-only reference без изменения
native command/physics и selection,который предпочитает выполнение движения
низкой teacher-MSE. Предупреждения —существующие Gymnasium Box-bound warnings.
Обнуление acceleration-input итоговой policy:validation RMSE0,990→9,056°.
Headless demo:302 steps,failure=false,RMSE1,4006° на test_lower. Новое
GLFW-окно не открывалось;проверены headless-путь и renderer-adapter без GUI.
В этой ранней проверке default ещё был `inverse_cold_grid/best.zip` с
эвристическим upper;текущий default —обе neural policies,см.раздел выше.

## Подготовка curriculum экономии усилий — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_arm_exploration.py tests/test_arm_reward_curriculum.py
```

**6 passed in26,00 s**. Проверены прежние физические/likelihood/roundtrip
инварианты и защита effort-selection от дешёвого провала цели или превышения
допустимой ошибки. Используется прежний `position_efficiency` wrapper;
runner задаёт коэффициенты явно и сохраняет их с новым training snapshot.
Изменённые веса награды не допускают переноса старой plateau-reference.
Исходный успешный checkpoint и pinned physical/reward modules не изменены.
Протокол —[arm-effort-curriculum.md](arm-effort-curriculum.md).

Полный запуск выполнен с теми же CPU/priority/BLAS ограничениями вне socket
sandbox,чтобы включить локальный UDP-loopback:

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

**192 passed,6 warnings in95,50 s**. Это единый полный запуск,UDP не исключён.
Warnings —существующие Gymnasium observation-space предупреждения.

Четыре последовательных training jobs завершены:weight0/0,1 при LR1e−5,
по65536 transitions;weight0/0,1 при LR3e−6,по32768. Всего196608 transitions.
Best всех четырёх остался initial:новой policy,сохранившей все18 train и27
validation pass со снижением затрат,нет. Last меньшего LR со штрафом
дешевле last контроля на4,398% по равновзвешенному mean(a²) train/validation,
но оба проходят16/18 и25/27. Это не успех экономизации и не доказанное плато.
Полные таблицы/выбор —в журнале опыта,данные —
`runs/arm_effort_curriculum/comparison.json`.

Начальные policy/optimizer serialized payloads первого matched-опыта
побитово совпали с parent;первые1024 исходных учебных перехода совпали
по физике/командам/mean/logp. Разница reward равна ожидаемому штрафу;
max absolute error1,70e−17. Для выбранных best проверены checkpoint SHA,
совпадение policy payloads и физического/input/detector contract с parent
после удаления только reward mode/коэффициентов. Старый test8/8;0,670°
переиспользован только для неизменившегося parent,не для новых last.

Отдельно с тем же resource-prefix:

```bash
.venv/bin/python3 scripts/diagnose_arm_effort.py
```

Выполнены15 native replay(5 policy×3 удержания),по200 шагов,без physical
failures. Диагностика разделила position/speed fractions:для Control LR1e−5
Hold135°,tilt150°,2 кг position fraction1,0,speed fraction0,333,RMS скорости
7,665°/s против0,779°/s у parent. Для Activation0.1 LR1e−5 Hold135°,tilt120°
ошибка5,363° при RMS скорости0,254°/s. Нельзя считать эти разные провалы
одной лишь нехваткой активации или одним лишь дрожанием.
Артефакт —`failure_diagnostics.json`,включая per-step forces/activation/commands.
Наблюдаемое несовпадение position-only reward и speed-критерия pass
зафиксировано как направление следующей проверки,не как установленная
единственная причина неуспеха PPO. Все свои training/diagnostic/test jobs
завершены с exit0;новых работающих процессов обучения не оставлено.

## Продолжение PPO с журналом эпизодов — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_exploration.py
```

Результат: **4 passed in15,95 s**. Новый реальный PPO-сценарий с двумя worker
и двумя rollout проверил512 записанных переходов и два завершённых эпизода,
пересекающих update. Веса с включённым и выключенным audit побитово совпали;
сырые advantages сопоставлены с исходными time/worker после SB3 flatten.
Проверены полный train+validation gate,прежний detector/контракт/roundtrip.
Это проверка диагностического кода,а не успеха дальнейшего обучения.
Изменены runner и отдельный read-only audit;физические модули,наблюдения,
награда,action mapping и `arm_exploration.py` остаются прежними.

Дополнительный запуск с тем же resource-prefix:

```bash
.venv/bin/python3 -m pytest -q \
  --deselect=tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/report_arm_exploration.py \
  --roots runs/arm_exploration/stall_audited_continuation \
  --output runs/arm_exploration/audited_comparison.json
.venv/bin/python3 runs/arm_exploration/analyze_audited_continuation.py
```

Тесты: **191 passed,1 deselected,6 warnings in80,04 s**. Исключён только
ранее проверенный вне sandbox UDP-loopback тест:создание socket здесь запрещено.
Это не заявление о новом полном запуске192 passed.

Продолжение с неизменными физикой/PPO/LR/reward завершилось после114688
переходов,6825 optimizer steps,1247,1 s по`train_and_validation_stage_passed`.
Отдельный deterministic assessment подтвердил **18/18 train;0,800°**,
**27/27 validation;1,027°**,**8/8 test;0,670°**,failures0 во всех наборах.
Все policy tensors/contract/timestep best и last совпали. Runner/audit
source snapshots совпали с SHA в metadata. В журнале572 завершённых
учебных эпизода;script анализа использует исходные traces,не повторный
frozen-policy replay. Test оценивался после выбора checkpoint и остаётся
известным набором прошлых опытов,а не новым независимым holdout.
Подробные результаты и ограничения —в журнале опыта;новые weights и данные
остаются ignored в`runs/arm_exploration/`.

Headless demo отдельно запущен с новым best,`--mass 2 --tilt 120
--initial-angle 135 --target 135 --seconds 4 --output
runs/arm_exploration/stall_audited_continuation/demo_135_tilt120.jsonl`:
200 native v2 telemetry строк,4,0 s,failure false,full RMSE4,713°.
Этот full RMSE включает начальный переходный процесс;tail RMSE2,442°
получен отдельно в assessment,их не смешиваем. Viewer/GLFW не запускался.
Полный gzip-аудит прочитан до конца:114688 переходов;runner/audit/exploration
source snapshots совпали также с текущими файлами. Все свои training,
assessment,analysis,test и demo jobs завершены с exit0.

## Причинное исследование при застое — 2026-11-10

Протокол: [arm-stagnation-exploration.md](arm-stagnation-exploration.md).

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_exploration.py \
    tests/test_arm_reward_curriculum.py tests/test_arm_workload.py
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Целевой запуск: **8 passed in7,06 s**. Полный: **189 passed,1 failed in67,44 s**;
единственная ошибка —sandbox запрещает создание UDP socket в
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
Этот же тест отдельно повторён с тем же resource-prefix вне sandbox:
**1 passed in0,18 s**. Это не единый полный запуск190 passed.
Проверены detector/reset,неизменность native transitions/reward,перенос функций
и RMSprop,равенство PPO forward/evaluate_actions log probabilities при pressure1,
рост variance без сдвига mean,конечные градиенты,реальное PPO-обновление и strict
checkpoint roundtrip с сохранением optimizer state. Эти проверки не устанавливают
качество движения;парное обучение/assessment выполняются отдельно.

Парный пилот завершён:по65536 переходов. Off train13/18,val14/27;7,500°,test4/8;
7,799°;stall train14/18,val17/27;4,891°,test6/8;2,714°. Все deterministic,
failures0. Best=last в обеих ветвях;при assessment проверено равенство всех
policy tensors/contract/timestep,результаты last повторно использованы.
SGD5044/4995 (target-KL активен),время475,92/482,45 с. Контракты исходной
физики/reward не менялись. Внешний read-only `/proc` probe подтвердил CPU12–15,
nice19 всех6 собственных процессов и summed RSS2,133 GiB между оценками.

```bash
# Каждая команда с тем же nice/ionice/taskset/OMP/BLAS-prefix выше.
.venv/bin/python3 scripts/train_arm_exploration.py --mode off --root runs/arm_exploration/off
.venv/bin/python3 scripts/train_arm_exploration.py --mode stall --root runs/arm_exploration/stall
.venv/bin/python3 scripts/report_arm_exploration.py --roots runs/arm_exploration/off runs/arm_exploration/stall
```

В standalone head probe100000 samples из сохранённых screenshot-alpha/beta
при pressure1 доли>95% у TRIlong/TRIlat/TRImed43,03/2,06/17,46%;средние сохранены.
Это проверка распределения,не движение. После добавления resume/adaptive stop
в runner целевые проверки повторены:**2 passed in4,88 s**,в том числе перенос
уже156-channel модели без потери tensors/counters. AST4 новыхPython-файлов passed.
Строгий policy module после пилота не изменялся;исходный runner сохранён
в каждом root,а продолжение использует новый runner snapshot.

Завершены ещё две фазы stall:131072(23/27;2,408°,stop`budget_cap`) и32768
(25/27;1,192°,stop`validation_stage_passed`). Initial каждого совпал с last
parent. Вторая фаза использовала`--steps0 --adaptive-stop` и перенесённый
reference/counter;она остановилась по gate,а не по плато. Source module
policy/physics не менялся. Итог от общего parent:229376 новых переходов.

```bash
# Все команды с тем же resource-prefix,последовательно.
.venv/bin/python3 scripts/report_arm_exploration.py \
  --roots runs/arm_exploration/stall_continuation runs/arm_exploration/stall_until_plateau \
  --output runs/arm_exploration/continuation_comparison.json
.venv/bin/python3 runs/arm_exploration/diagnose_final.py
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_exploration/stall_until_plateau/best.zip \
  --mass 2 --tilt 135 --initial-angle 125 --target 125 --seconds 4
.venv/bin/python3 scripts/demo_arm_preacher.py --seconds .2
```

Все exit0. Final train16/18;1,291°,validation25/27;1,192°,отдельная
проверка6/8;2,666°,physical failures0. Полный18/18 train-gate не пройден,
экономизация не начиналась. Best/last tensors/contract/timestep совпадают
в обеих фазах;assessment last переиспользован. Пробные14 frozen-policy
прогонов(mean / base samples / broad samples) не участвовали в отборе;
все passfalse по строгому критерию,failures0. На130° broad samples уменьшили
tail error11,29→2,38…3,69°,но settled fraction лишь0,235…0,510.
На135° broad error6,24…6,83° против7,01° mean. Это иллюстрация остаточных
режимов,не новый статистический benchmark.

Новый demo checkpoint прошёл4-секундный headless запуск125→125°,mass2,tilt135:
failurefalse,full RMSE3,011°(включает переходный процесс). Старый default controller
загружен и прошёл0,2-секундный smoke безfailure;это не проверка точности движения.
Native GLFW/view/input здесь не запускались. Demo поддерживает строгие
exploration/reward loaders и явные initial/target;старые defaults сохранены.

После добавления переноса plateau-состояния целевые тесты:**3 passed in5,88 s**;
проверка защищает accumulated reference от подмены любым малым новым best.
После прогонов runner дополнен сохранением block counter до выхода по gate
и восстановлением счётчика старых gate-summary по history:это исправление
остановки будущих продолжений,не изменение выполненных policy/rollouts.
Финальный повтор целевого файла:**3 passed in4,99 s**. AST5 новых/изменённых
Python-файлов passed;для всех4 roots подтверждены завершённый status,SHA best
checkpoint,неизменный exploration source и соответствие runner snapshot его
записанному SHA. `git diff --check` без ошибок. Все собственные training,
assessment,probe и headless sessions завершились exit0;обучения в фоне не оставлено.

## Выходная Beta-head на проблемных состояниях — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/problem_poses/inspect_output_head.py
```

Exit 0. Три screenshot-состояния воспроизведены; конечные углы совпали с
manifest с допуском1e−8°. Прочитаны raw logits,alpha,beta,mean,STD и производные
среднего по logits;по100000 Beta samples/состояние с seed0. Выход
`Linear(128,12)→Softplus+0.05→Beta`,deterministic mean;скрытые функции SiLU.
У трёх разгибателей при q142,48° alpha22,023/12,229/24,274,
beta5,193/19,166/10,974:floor0,05 не достигнут. P(u>0,95) соответственно
0,0064332/4,9446e−18/5,4959e−7 при фиксированном состоянии.
Хвосты добавлены отдельным проходом по сохранённым параметрам без повторной
симуляции:96-node Gauss–Legendre, независимая сверка192 nodes для всех36
интегралов (18 мышечных распределений×2 порога),max relative difference
8,01e−13,exit0. Script затем дополнен этим же расчётом для повторяемости.
Исходные данные —ignored `runs/problem_poses/output_head.json`.
Это диагностика выходов,не история нахождения действий во время PPO.
Код policy/физики и веса не изменялись;новое обучение/pytest не запускались.

## Эвристика из идентичных проваленных состояний — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/problem_poses/same_state_heuristic.py
```

Exit 0. Три learned-прогона воспроизведены до 4 с, затем команды заменены
эвристикой на 2 с без вмешательства в физическое состояние/задержки. Изменён
только горизонт truncation 4→6 с при reset; на 4 с углы, скорости, активации,
силы, плечи сил, относительные длины волокон и capacity совпали с исходными
кадрами с абсолютным допуском 1e−10. Первое попадание в ±1° от исходной цели
через 0,64/0,70/0,94 с; конечные углы 124,973/119,971/29,923°, failures 0/3.
Это времена пересечения полосы, не критерий времени установления.

В отдельной диагностике копии мышц каждой исходной позы интегрированы 300 мс
при фиксированной общей длине с неизменной первой командой сети/эвристики.
Это не native-движение руки и не прогноз движущегося сустава. SHA исходных
q/qvel/observation/полных muscle state vectors до и после проб совпал.
При 142,48° net muscle torque сети/эвристики −6,543/−9,585 Н·м; при 20,52°
+7,466/+8,645 Н·м. В последней позе эвристика запрашивает BRA 42,23% вместо
29,92% сети, при немного меньших командах бицепсу. Native endpoint-моменты
антагонистов на исходных кадрах: 0,047/0,037/0,124 Н·м по модулю.
Данные и код остаются в ignored `runs/problem_poses/`; таблицы в галерее.
Обучение и код физики/контроллеров не менялись, pytest заново не запускался.

## Силы и механические рычаги на проблемных снимках — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/problem_poses/inspect_forces.py
```

Exit 0. Повторены три пары четырёхсекундных прогонов: конечные углы
совпали с manifest снимков с точностью 1e−8°, активации — с абсолютным
допуском 1e−10. На каждом шаге сохранены шесть сил сухожилий, плечи сил,
моменты, активации, bias/constraint/passive-limit и состояние контакта.
Артефакт — ignored `runs/problem_poses/muscle_forces.json`; таблицы добавлены
в галерею. При цели 125° TRIlong сети даёт 555,92 Н × 4,61 мм = 2,57 Н·м,
эвристики — 330,48 Н × 8,72 мм = 2,88 Н·м: сравнение активаций разных поз
не отражает сравнение моментов. В старом E8 при цели 30° подтверждена
поддержка пассивного ограничителя 1,224 Н·м в ошибочной позе 20,52°.
Код симуляции, policy и условия не менялись; новых обучений не проводилось.

## Скриншоты проблемных положений — 2026-11-10

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env MUJOCO_GL=egl \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/problem_poses/capture.py
```

Exit0. Сохранены и визуально просмотрены7 PNG1440×1080:три пары policy/heuristic
и дополнительный кадр контактных оболочек. Снимки на4-й секунде реальных
deterministic-прогонов с2 кг. Два примера —selected final position-only,
третий —E8 (это явно подписано). Наклон/условия/камера совпадают внутри пары;
camera fit уточнён для целевой/провальной позы на private render model/data.
Первый общий-ROM render тоже завершился exit0,затем заменён более читаемым fit.

Пары q policy/heuristic:target125°,tilt135° —142,476/125,015°;
130→120°,tilt120° —142,437/120,010°;
target30°,tilt45° —20,519/29,988° (E8).
Для каждого кадра SHA integration-state MuJoCo,полных muscle states,
observations и telemetry до/после рендера совпал. Это не тест GLFW-окна/ввода.
Core physics/viewer не изменялись;новые pytest для получения снимков не нужны.
PNG headers/dimensions,завершение manifest и source SHA проверены отдельным
stdlib-скриптом. Полные условия/идентичности policy —в `runs/problem_poses/manifest.json`,
галерея —`runs/problem_poses/README.md`. Все снимки и их source остаются в ignored runs/.

## Завершение поэтапной награды и активации эвристики — 2026-11-10

После paired65536-transition пилотов position-only продолжена adaptive-фазой
из last. Initial validation побитово равна parent last; stopping initial-check
не считается учебным прогрессом. После229376 переходов/17549 SGD фаза
завершилась exit0 по`validation_plateau_two_blocks`,best/last13/27;7,97351°.
Все training/evaluation выполнялись последовательно,nice19,CPU12–15,
ionice idle,Torch/BLAS1. При освобождении evaluation-пула проверены6 собственных
процессов и summed RSS2,131 GiB между проверками;affinity/nice сохранены.

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/evaluate_arm_reward_curriculum.py \
  --roots runs/arm_reward_curriculum/native runs/arm_reward_curriculum/position_only \
    runs/arm_reward_curriculum/position_continuation --workers 2 --include-test
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 runs/arm_reward_curriculum/contact_escape_source.py
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/audit_arm_reward_rollout.py \
  --controllers runs/arm_reward_curriculum/native/best.zip \
    runs/arm_reward_curriculum/position_only/best.zip \
    runs/arm_reward_curriculum/position_continuation/best.zip \
  --output runs/arm_reward_curriculum/reward_rollout_1p5kg.json --angle 125 --tilt 135 --mass 1.5
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/probe_arm_heuristic_activation.py
```

Все exit0. Train/test native10/18 и2/8;position-only pilot10/18 и2/8;
после продолжения13/18 и4/8. Test не использовался для выбора checkpoint
или продолжительности обучения;physical failures0. Схемы/контракты checkpoint
проверены loader,outputs сохранены в ignored roots. Экономизация не запускалась.
Escape-проба:три одинаковых состояния на2 с подтверждены SHA256;из142,45°
эвристика пересекла125° через0,68 с,full extensors —через0,52 с,learned не вышла.
Моментные значения относятся к endpoint,не среднему по20-ms интервалу.
Проба эвристики прошла52/52 известных провальных условий сетей;выходы
возбуждения и активации не смешивались. Максимальный sampled-пик бицепса59,67%,
трицепса≈100%;tail-max30,30% и64,35% соответственно.
Попытка построить необязательную Matplotlib-фигуру завершилась
`ModuleNotFoundError`:библиотеки нет в venv. Зависимости не устанавливались,
результаты представлены таблицами/JSON. Новых регрессионных прогонов после
изменения только runner/диагностик не добавляли;проверки reward/serialization ниже.
Финальные AST-проверки7 изменённых/новых Python-файлов прошли;для всех3
выбранных policy подтверждены SHA checkpoint,pinned workload/reward source
и сохранённого runner snapshot. `git diff --check` без ошибок.

## Поэтапная награда руки — 2026-11-09

План: [arm-reward-curriculum.md](arm-reward-curriculum.md).

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_arm_reward_curriculum.py tests/test_arm_workload.py
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Первая команда:6 passed in5,00 s. Полный запуск:187 passed,1 failed in67,88 s;
единственный failure — запрет создания UDP-сокета sandbox в
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
Повтор только этого теста вне sandbox:1 passed in0,19 s. Это два запуска,
не единый прогон188 passed. `git diff --check` без ошибок.
Pinned SHA `arm_workload.py` совпал с контрактом родителя E10.
Новые контракт/loader/reward не делают старые checkpoint совместимыми молча.
Training-результаты записываются отдельно после фактического завершения.

## Разбор провалов по ориентации руки — 2026-11-09

Локальной `.venv/bin/python3` выполнена агрегация сохранённых `best_validation`
и `best_test` E8/E10:144 строки на модель,12 на каждый наклон. Проверены размеры
групп и48/48 pass при0,75 kg у обеих моделей. Статические моменты восстановлены
из `runs/arm_workload_audit/audit.json` через `C+A*cos(tilt)+B*sin(tilt)`;
assert остатка<1e−12 Nm выполнен для всех использованных поз. Exit0;
сводка `runs/arm_workload/angle_analysis.json`,описание E13 в журнале.
Новых симуляций/обучения не было. Менялись только документы; pytest не запускался.

Для E14 той же `.venv/bin/python3` прочитаны tail-активации E8/E10 и временные
ряды `hold_joint/preload_probe_2kg.json`; exit0. Числа в таблице — средние
трёх сгибателей/трёх разгибателей, не силы и не проценты запаса момента.

Для E15 stdlib-скриптом `.venv/bin/python3` сверены сохранённые reward terms,
суммы tail-наград и аналитический пример position/velocity; exit0. Assert
подтвердил более высокую tail-награду heuristic и разность excitation-cost
меньше1e−5 до multiplier. Использована формула с `1-exp(-1)` из
`arm_precision.py`. Результат:`runs/arm_workload/reward_balance_analysis.json`.
Физика,награда и policy не изменялись; новых training/evaluation прогонов нет.

## Ограничение фонового обучения на ноутбуке — 2026-11-09

По просьбе владельца оставлен один основной опыт `hold_joint`. Для его дерева
из 10 процессов проверены affinity CPU 12–15 и nice 19; существующие потоки
обработаны через `/proc/PID/task`, I/O приоритет установлен `ionice -c 3`.
Использованы `os.sched_setaffinity`, `os.setpriority`, затем проверены значения
через `/proc`, `ps` и `os.sched_getaffinity`. Другие пользовательские процессы
не изменялись.

Вспомогательный `fatigue_refine` завершён SIGTERM вместе с дочерними процессами
после сохранённой validation на 16384 новых шагах; exit 143 ожидаем для этой
остановки. Основной процесс продолжает работу, физика/learning rate не менялись.
`free -m`: available RAM 2179 → 5493 MiB; swap остаётся занят, принудительной
очистки не было. Повторный `ps` подтвердил отсутствие вспомогательных Python
процессов. Новых training/test/GUI запусков для этой настройки не потребовалось.

## Разные нагрузки/ориентации и затраты — 2026-11-09

План/журнал: [arm-load-orientation-efficiency.md](arm-load-orientation-efficiency.md).

Последовательные проверки после ограничения нагрузки:

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/probe_arm_workload_exploration.py \
  --controller runs/arm_workload/hold_joint/best.zip \
  --output runs/arm_workload/hold_joint/exploration_probe.json
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/evaluate_arm_efficiency.py \
  --roots runs/arm_workload/fatigue_control runs/arm_workload/fatigue_03 --workers 2
```

Обе exit0. Основное обучение временно SIGSTOP и возобновлено через SIGCONT
в`finally` без reset/RNG restart; snapshot пробы — SHA`f347eef47e27…`,
best после393216 дополнительных transitions. Детерминированная probe-wrapper
побитово воспроизвела6 сохранённых validation-строк. Всего24 эпизода:
deterministic2/6,stochastic0/18; physical failures0. В худших двух положениях
sampled-команды не исправили~18° ошибку; в остальных выросла RMS скорости.
Шум/mean — частичное отличие, а не установленная причина всего провала.

Baseline E8 завершилась по`validation_plateau_two_blocks`:458752 дополнительных
transitions,35735 SGD,best2,240°;56/72,last2,498°;50/72,failures0.
Проба`probe_arm_workload_preload.py --angle 125 --tilt 135 --mass 2`
на этом best: learned cold/equilibrium17,907°/17,912°,
heuristic0,01389°/0,01550°. Reset-preload сохранилq/qvel/time и дал
статический баланс−9,271183 Nm приaext0,442807; learned сразу снижаетu до0,3007.
Это диагностические reset-условия, не помощь policy во время обучения.

Перед E10 повторено`python3 -m pytest -q tests/test_arm_workload.py` в проектной
venv с nice19/CPU12–15/одним BLAS потоком: **4 passed in3,74 s**.
Runner E10 с`--hold-targets 30 60 90 120 135 --hold-start-offsets 0 10`
создал9 учебных пар/324 комбинации, initial validation72 побитово равна best
родителя E8. Новая training-фаза ещё не является успешной motor policy;
actual runner source/spec/parent SHA сохранены в её root.

E10 затем завершилась exit0 по`validation_plateau_two_blocks`:131072 новых
transitions/10240 SGD,best65536 —2,098°;57/72,last2,214°;55/72,
failures0. Проверки не меняли PPO,наград,наблюдений или исходной механики.

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/probe_arm_workload_coverage.py \
  --controllers runs/arm_workload/hold_joint/best.zip \
  runs/arm_workload/hold_joint_corrective/best.zip \
  --output runs/arm_workload/coverage_probe.json --workers 2
```

Exit0.12 predefined **train**-условий:hold120/135°×tilt120/150°×0,5/1/2 kg,
capacity1,4 s. Принадлежность каждой ячейки training-spec проверена.
E8/E10:5/12;7,118° и6/12;6,843°. Native heuristic:12/12;0,01298°.
Physical failures0. Провал есть на самих учебных условиях,а не только между
углами validation. После двух плато совместное обучение остановлено;
вся последующая evaluation использует уже выбранные frozen snapshots.

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/evaluate_arm_workload.py \
  --roots runs/arm_workload/hold_joint runs/arm_workload/hold_joint_corrective \
  --kind hold_joint --workers 4
```

Exit0. Отдельный заранее определённый test72 —holds30/60/90/120°,
6 промежуточных tilt,массы0,75/1,5/2 kg,capacity1. Обе selection frozen до test;
strict replay best/last побитово равен сохранённой validation у обеих моделей.
E8 initial/best/last:5,634°;25/72 /2,650°;54/72 /2,878°;51/72.
E10 initial/best/last:2,650°;54/72 /2,518°;52/72 /2,640°;53/72.
Все432 test-эпизода без physical failure. Выбор checkpoint по test не менялся.
При более низкой средней ошибке E10 best прошла меньше удержаний,чем E8 best;
универсальное управление разными грузами/ориентациями не получено.

```bash
nice -n 19 ionice -c 3 taskset -c 12-15 env \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_workload/fatigue_03/matched_efficiency.zip \
  --mass 2 --tilt 30 --seconds 16 --scripted \
  --output runs/arm_workload/fatigue_03/demo_2kg.jsonl
```

Exit0,failure false,full-transition RMSE20,596° с изменениями целей.
Телеметрия проверена:800 последовательных v2-кадров,один episode,
simulation time0,02→16,00 s. Это headless-проверка загрузчика/непрерывности,
а не новая оценка GUI и не ошибка установившегося удержания.
`scripts/report_arm_workload.py --plot` с доступным локальным Matplotlib
завершился exit0; сводка/PNG/SVG обновлены после финальных evaluation.
Фигура из собственных агрегированных метрик сохранена как
`docs/images/arm-workload-validation.svg`; геометрия/веса/rollouts в неё не включены.
`py_compile` пяти изменённых training/evaluation/probe scripts и`git diff --check`
завершились exit0. Физика,шаги,добавленные155 входов и checkpoint-source hash
`arm_workload.py` за это продолжение не менялись; новых зависимостей не установлено.

Efficiency: выбор обеих моделей frozen до test, одинаковые selector/parent/
PPO/budget/validation; strict replay совпал у обеих. Test control2,008°;25/33,
cost1,831°;26/33; mean active fraction−4,26%,mean a²−19,30%.
Четыре20-s holds обе4/4:0,636/0,709°,active fraction−1,06%.
Maximum per-muscle capacity loss0,062207→0,047442,но mean net-loss всех мышц
снизилась только на1,25%,а coactivation выросла.10%-gate active fraction
не достигнут. Полные числа/ограничения сравнения — в журнале E7.

Исходное состояние сохранено коммитом `8ea11f9`. Старые physics/observations/
policy contracts не менялись; новая среда/155-channel checkpoint отдельные.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_workload.py
taskset -c 12 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/audit_arm_workload.py
```

Targeted: **4 passed in2,76 s**. Проверены точные native transitions при30/210°,
1/2 kg, периодичность+360°, сохранение dynamics при новой cost и перенос
старой функции/RMSprop в155 inputs с нулевыми новыми колонками, strict reload.
Full suite: **185 passed,1 failed,6 warnings in190,44 s** при параллельном
аудите/пробных процессах. Единственный failed — sandbox запрещает UDP socket.
Повтор вне sandbox: **1 passed in1,14 s**. Все186 проверок выполнены;
это не один полный186-pass запуск. Пакеты не менялись.

Аудит exit0: масса подвижной руки без груза1,783386 kg; humerus1,99757 kg
закреплён. Из672 статических условий2 недостижимы для разгибателей:
135°,2,5 kg,capacity0,7,tilt120/150°. На изученных≤125° и≤2 kg статический
запас есть. Исходная mean tail RMSE шести20-s удержаний1,878°,
zero-extensor intervention18,688°. Это отключение команд без переобучения
сгибателей, не доказательство обязательной коактивации.

Smoke:

```bash
taskset -c 0,2,4,6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/train_arm_workload.py --stage mass \
  --root runs/arm_workload_smoke --fixed-steps 1024 --check-steps 1024 --minimum-steps 32768
```

Exit0,4 среды×256,1024 transitions,80 SGD. Это plumbing, не успешный контроллер.
Initial validation27 условий7,819692°;10/27, after7,901573°;10/27, failures0.
Первые66k-опыты используют параллельную evaluation; smoke был с serial evaluation.
Гиперпараметры, hashes parent/runner, версии, reset/sampling schedule и spec
сохраняются в metadata. Actual runner source архивируется в каталоге опыта.
Веса/rollouts в ignored `runs/arm_workload*`.

Выполнены:

```bash
taskset -c 0,2,4,6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/train_arm_workload.py --stage mass \
  --root runs/arm_workload/mass --minimum-steps 65536
taskset -c 8,10,12,14 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/train_arm_workload.py --stage fixed \
  --root runs/arm_workload/fixed_control --fixed-steps 65536
```

Обе initial validation равны smoke:7,819692°;10/27. Mass завершён после98304
по success gate:1,963°;25/27. Fixed-control65536:best6,891°;10/27.
На одинаковых65536 mass1,965°;22/27 против fixed last7,094°;9/27.
После freeze strict replay best/last обеих веток совпал побитово;
test33 при0,75/1,5/2,5 kg:mass2,658°;26/33, fixed best9,631°;8/33.
Четыре20-s удержания приcapacity0,85 не пройдены (mass6,624°;0/4).
Команда final evaluation:

```bash
taskset -c 8,10,12,14 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/evaluate_arm_workload.py \
  --roots runs/arm_workload/fixed_control runs/arm_workload/mass --kind mass --long
```

Отдельная ветка `mass_capacity` обучена сcapacity0,7/1,0, прежними массами/
заданиями/reward. После163840 новых transitions validation при0,85:
**0,973°;25/27;failures0**,12800 SGD, `validation_stage_passed`.
Ближние ориентации `hold_near`:147456 новых transitions,1,187°;11/12,
failures0; success gate. Полный круг продолжается. Первоначальный процесс
`hold_circle` завершился внешним SIGTERM/143; причина неизвестна. Последний
checkpoint131072 новых transitions строго загружен в `hold_circle_resume`;
weights/moments перенесены, среды/RNG перезапущены явно.

Диагностика худшего125°/tilt135° на промежуточном circle checkpoint65536:
`scripts/probe_arm_workload_preload.py`, exit0. Cold/preloaded learned дают
17,68667°/17,68670°, heuristic0,00899°/0,00687°. Проверены неизменностьq/qvel/
time при reset-preload и статический баланс−6,007326 Nm. Это диагностическое
начальное состояние, не изменение runtime-динамики или помощь обучению.

Offscreen `MUJOCO_GL=egl`: фактически отрисованы и просмотрены PNG при
tilt30/120/210/300°,75° elbow,1 kg после1 s heuristic. Камера охватывает
кости/груз/мышцы и сохраняет отдельные цветовые шкалы; изображения в ignored
`runs/arm_workload/render_review/`. Это проверка визуализации ориентаций,
не проверка новой PPO-policy или клавиатурного GUI.
Headless CLI `scripts/demo_arm_preacher.py --controller runs/arm_workload/mass/best.zip --mass 2 --tilt 30 --seconds 16 --scripted`:
exit0,16 s без failures/reset, telemetry800 кадров. Full-transition RMSE21,548°
включает четыре смены цели и не заменяет tail-метрики.
Текущая сводка:
`.venv/bin/python3 scripts/report_arm_workload.py`.

Продолжение E4 final evaluation выполнено с`--roots runs/arm_workload/mass_capacity
--kind mass --long --workers 1`: exit0,strict validation replay best/last
совпал с training evaluation четырёх workers. Общий fresh mass-test:
1,782°;26/33;failures0. Четыре20-s удержания приcapacity0,85:
**0,860°;4/4**,full-episode RMSE0,343/0,638/1,921/1,205°,
установление0,56/0,66/0,40/0,30 s. Максимальная фактическая потеря capacity
0,05673 у BICshort; physiological calibration этим не подтверждена.

Тот же scripted CLI демо с`--controller runs/arm_workload/mass_capacity/best.zip`
и`--mass 2 --tilt 30 --seconds 16 --scripted` завершился exit0 без failure.
Телеметрия`mass_capacity/demo_2kg.jsonl`:800 кадров, единственный episode0,
время0,02→16,00 s, последнее положение46,24° при цели45°.
Full-transition RMSE20,495° включает смены цели и не является ошибкой удержания.
Нового GUI smoke для этой policy не запускали.

Полный круг E5 вышел на плато: первая фаза131072 сохранённых transitions,
продолжение196608;best2,062°;20/24. Уточнение только LR3e−5→1e−5 из этого
best,32768 transitions/2560 SGD,241,35 s:1,866°;22/24;failures0.
Прошёл practical validation-gate, но125°/tilt135° остаётся с17,356° ошибки.
Не смешивать этот критерий с успешностью каждого угла.

E6: обе парные ветки2×512 завершены после65536. Initial policy/optimizer/
pytorch tensor archives совпали побайтово. Control4987 SGD,1526,86 s;
activation²-cost5066 SGD,1505,67 s. Efficiency-best со штрафом остался initial;
снижение затрат без потери accuracy/pass не установлено. Tracking-best
1,673°;25/27,mean a²0,030824 (initial0,030475);last2,315°;22/27.
Код runner при E6 архивирован до более поздней смены efficiency-selection.

```bash
taskset -c 1,3,5,7 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/audit_arm_workload.py --effort-reference
```

Exit0: native heuristic на validation27 даёт0,232°;27/27,a²0,009137,
active fraction0,060359; на20-s holds0,00479°;4/4,a²0,010383,
active fraction0,057652. Это reference, не доказанный optimum.

Postprocessing compile/diff checks прошли. Для evaluator проверено совпадение
полного uncompressed ZIP+sidecar содержимого best/last E4 иinitial/energy-best E6
(исключены только ZIP timestamps и внешняя SHA). Новая версия переиспользует
evaluation только для таких идентичных архивов и одинакового списка условий;
файловая SHA/metadata и strict replay результата по-прежнему проверяются.
Reporter больше не импортирует training/Torch ради чтения JSON. Кривые
группируются по точному validation-набору; по осиX — lifetime transitions,
чтобы последовательные curriculum-фазы не выглядели запуском с одного parent.

## Интерактивное PPO-демо руки — 2026-11-09

[Запуск и клавиши](arm-interactive-demo.md). Launcher `scripts/demo_arm.sh`
выбирает tested Python и прежний лучший none-controller
`runs/arm_continuation/best.zip`; физика/observations/reward/веса не менялись.
В этом позиционном viewer trigger фиксирован1, release/trigger keys выключены;
generic viewer в остальных режимах сохраняет их. Ручные цели не перезаписываются
автоматическим сценарием, если явно не указан `--scripted`.

```bash
.venv/bin/python3 -m pytest -q tests/test_demo.py tests/test_vertical_viewer.py
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  bash scripts/demo_arm.sh --seconds 3
.venv/bin/python3 -m py_compile src/myo/demo.py scripts/demo_arm_preacher.py
bash -n scripts/demo_arm.sh
git diff --check
```

Targeted: **18 passed in0,86 s**. Старый keyboard-сценарий расширен fixed-trigger
вариантом; регрессия ожидания native cleanup вертикального viewer дополнена
рукой. Проверяются сохранение реальной физики при GUI-edits и блокирование
`0` только в fixed-trigger режиме. Новых dynamics/schema тестов не добавлялось.
Full suite: **181 passed,1 failed,6 warnings in63,70 s**. Единственный failed —
создание UDP-сокета, запрещённое sandbox. Повтор этого теста вне sandbox:
**1 passed in0,14 s**. Все182 проверки выполнены, это не один182-pass запуск.
Compile, shell syntax и diff-check: exit0.

На реальном X11 desktop `:1` проверены окно, отрисовка и программное закрытие
через3 simulated seconds. Из sandbox X11 недоступен; GUI smoke выполнялся
вне sandbox. Первый запуск выявил зависание после public passive-handle close;
его тестовый процесс завершён и заменён исправленным запуском. Исправление:
как в `VerticalViewer`, собственный render-thread вокруг pinned MuJoCo3.17
`_launch_internal`, ожидание `join()` до освобождения model/data и завершения
GLFW. **Повторный GUI smoke exit0**, без зависания и physical failure.

Отдельный inline прогон через настоящий `DemoViewer.poll()` с очередью
клавиш↑/↓ и фиксированным trigger выполнил75→20→105→45° по200 шагов.
Команды`0/-/=` не изменили trigger1. Во всех800 шагах запрошенная цель
оставалась ручной, **16 s без reset/failure**, с родной динамикой задержки
и series elasticity. Tail RMSE: **0,527/1,496/2,745/0,101°**.
Результат — ignored `runs/interactive_arm_demo/controls.json`.

Через `MUJOCO_GL=egl`, существующие временные PIL dependencies
(`PYTHONPATH=/tmp/myo-supervised-plot-deps`) и `myo.demo.render_frame`
сняты реальные конечные позы каждого участка,1280×960:
`runs/interactive_arm_demo/goal_{75,20,105,45}.png`. Кадры75° и105° просмотрены:
кости, отдельные объёмы брюшек/сухожилий, нагрузка1 kg, числовые сигналы,
цветовые шкалы и правильная fixed-trigger подсказка видны, текст не перекрывается.
Это процедурное изображение, не UE/Flesh/skin. Физические клавиатурные события
на X11 не инжектировались: управление проверено на callback-очереди и real env.

## PPO с absent/old20/new60 признаками — 2026-11-09

Протокол: [arm-anticipation-ppo.md](arm-anticipation-ppo.md).
Новый policy/extractor и strict loader вынесены в отдельный модуль;
source-pinned `arm_precision.py`, `arm_learning.py`, `arm_anticipation.py`
и физика не менялись. Демо научилось строго загружать новый тип policy.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_feature_comparison.py
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 -m py_compile src/myo/arm_feature_comparison.py \
  scripts/compare_arm_anticipation_ppo.py scripts/report_arm_anticipation_ppo.py \
  scripts/demo_arm_preacher.py
git diff --check
```

Новый regression: **3 passed in3,38 s**, проверены сохранение mean/value и
RMSprop moments при подключении предиктора, неизменность frozen-весов при
изменении private-весов после PPO, roundtrip и запрет подмены frozen encoder.
Полный suite: **179 passed,1 failed,6 warnings in60,02 s**.
Единственный failed — создание UDP-сокета в sandbox: `PermissionError`.
Этот тест повторён отдельно вне sandbox: **1 passed in0,23 s**.
Таким образом, выполнены все180 проверок; это не один полный180-pass запуск.
Compile/diff — exit0.

Завершены три headless CPU-ветки на ядрах0/2/4 с одним Torch/BLAS потоком,
общим родителем212992, LR3e−5, по65536 новых переходов.
Все три начальные validation совпали точно: **1,3147004645660703°;9/9**.
Test не использовался для выбора; все initial/best/last hashes совместно
зафиксированы в `frozen_selection.json` до открытия test.

Фактические train-команды (exit0):

```bash
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_anticipation_ppo.py train --kind none
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_anticipation_ppo.py train --kind old20
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_anticipation_ppo.py train --kind new60
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_anticipation_ppo.py evaluate
```

Всего196608 новых переходов; `fixed_equal_budget`, не плато.
Trainable parameters172941 во всех ветках; frozen parameters55700/55700/73748.
SGD5000/4996/5043, у каждой2/64 KL-stop; wall с validation792,98/809,80/811,83 s.
Best validation: none1,148°;9/9, old20 1,196°;9/9, new60 initial1,315°;9/9.
Last validation:1,148°;9/9,1,202°;8/9,1,632°;8/9.
Строгие загрузки и точный replay best/last validation прошли, frozen digest
неизменен. Вся none validation-история и SGD точно воспроизвели прежний
none_3e5 запуск. Общие начальные trainable weights и полные RMSprop states
трёх веток дополнительно сравнены по именам параметров: равны.

Best test: none**2,264°;8/11**, old20**2,125°;9/11**, new60**1,940°;10/11**,
но последний — initial с нулевым readout предиктора, а не выученная польза.
Last test: **2,264°;8/11 /2,144°;8/11 /2,709°;7/11**.
Все без physical failures. New60-last не прошёл удержания120/130/15°
и подъём60→125°, то есть4/5 движений; none/old20-best проходят5/5.
Прежний демо-controller не заменён, GUI не открывался.

Артефакты/веса/rollouts в ignored `runs/arm_anticipation_ppo/`.

После выбора выполнены (exit0):

```bash
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_anticipation_ppo.py --plot
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_anticipation_ppo/new60/last.zip --seconds 16 --scripted \
  --output runs/arm_anticipation_ppo/new60/demo.jsonl
```

Прежние временные matplotlib dependencies; пакеты проекта не менялись.
График просмотрен; после уточнения легенды new60-best как initial/zero readout
функция `plot` отдельно выполнена повторно, без повторного расчёта диагностики.
На5400 train-only наблюдениях new60-last h→mean меняет excitation в среднем
на0,00050; validation1,632°;8/9→1,791°;8/9, h→zero1,856°;7/9.
Old20-best mean-ablation1,196→1,286° при сохранённых9/9.
Замороженные признаки используются с небольшим эффектом, но это не означает
превосходства над исходным parent или none-контролем.

Все три selected-best исполнили16 s с75→20→105→45° без reset/failure.
Настоящий CLI new60-last также исполнил16 s без failure;800 кадров v2,
один run/episode, sequence0…799, шаг20 ms, physics1 ms и время непрерывны.
Tail ошибки0,601/1,081/3,391/0,948°; full RMSE20,900° включает переходы.
Финальный inline-аудит `evaluation_audit.json`: общие initial trainable
weights/full optimizer states, все selection hashes,65536 переходов на ветку,
побитовое совпадение **всей** none validation/SGD истории с прошлым запуском,
непрерывность demo — passed. GUI не проверялся.

## Увеличенный бюджет прямого предиктора60 ms — 2026-11-09

Протокол до запуска: [arm-anticipation60-continuation.md](arm-anticipation60-continuation.md).
Core-модули физики, наблюдений, reward и checkpoint schema не менялись.
Новый runner использует прежний save/load с provenance продолжения.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_anticipation_resume.py tests/test_arm_anticipation.py
.venv/bin/python3 -m py_compile scripts/continue_arm_anticipation.py scripts/compare_anticipation_budgets.py
git diff --check
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/continue_arm_anticipation.py
```

Тесты: **5 passed in2,04 s**, включая конкретную регрессию resume:
исходный и восстановленный Torch RNG, minibatch draws, полные RMSprop moments
и веса после следующего update совпали точно. Compile/diff: exit0.
Полный suite заново не запускался: формат/core не менялись, предыдущий полный
прогон176 проверок описан ниже.

Запущено продолжение150000→максимум450000, LR1e−4. Данные/normalization/sampling
те же; референс progress восстановлен из прежней validation-истории.
Завершено с exit0: **300000 дополнительных updates**, общий номер450000,
best**448000**. Продолжение с validation574,43 s CPU.
Остановка `maximum_updates`, не плато: последнее значимое улучшение448000.
Train balanced MSE на фиксированных8192 окнах0,023055→0,005690,
full validation balanced MSE0,027753→0,009601, уменьшение65,4%.

После фиксации hash и строгого replay validation выполнены:

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_anticipation.py \
  --root runs/arm_anticipation60_extended --diagnostics --plot
.venv/bin/python3 scripts/compare_anticipation_budgets.py
```

Обе команды exit0, график просмотрен. Использованы прежние временные
matplotlib dependencies, пакеты проекта не менялись.
Test на тех же28710 окнах: угол**0,1559→0,1009°**, скорость**3,441→2,229°/s**;
старый×3 по-прежнему0,1800°/3,999°/s. Повторный direct150k точно воспроизвёл
все старые test-метрики, включая отдельные источники и20 каналов.

В22 новых deterministic policy-эпизодах на неизменённых11 TEST_CASES и
двух прежних controllers: none q/v0,2080°/5,597°/s→**0,0910°/3,081°/s**,
frozen0,1827°/5,708°/s→**0,0699°/2,752°/s**. Identities controllers и
persistence-метрики совпали точно с исходным опытом.
В16 парах команд ошибка контраста q/v0,1137°/9,072°/s→0,0666°/6,353°/s;
старый×3 всё ещё точнее по эффекту скорости3,367°/s.
Нативные исходы/33 входа/команды32 ветвей совпали с исходными записями побитово.

Финальный inline-аудит сохранён в `evaluation_audit.json`: initial parameters
и полный RMSprop state/paramgroups совпали с родителем; mean/STD совпали
с train-only пересчётом; selected hash, минимум/replay validation и
parent/dataset hashes проверены. Optimizer step counters совпали:
initial150000, best448000, last450000. Нормировки, данные и LR не менялись.
Проверенные версии: torch2.15.0+cpu, stable-baselines3 2.9.2,
MuJoCo3.17.0, NumPy2.5.4.

Артефакты ignored: `runs/arm_anticipation60_extended/`.
Новые test/probe/counterfactual labels не использовались в train или выборе best.
PPO с новым encoder не обучался, demo controllers не изменены.

## Прямой предиктор ощущений60 ms — 2026-11-09

Протокол: [arm-anticipation60.md](arm-anticipation60.md).
Новые standalone predictor/trainer/report; core физики и PPO не менялись.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_anticipation.py
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 -m py_compile src/myo/arm_anticipation.py src/myo/train_arm_anticipation.py scripts/report_arm_anticipation.py
git diff --check
```

Новые тесты: **4 passed in2,04 s**. Полный pytest в песочнице:
**175 passed,1 failed,6 warnings in45,64 s**. Единственный failure —
`PermissionError` создания localhost UDP-сокета в старом telemetry-тесте.
Повтор именно этого теста вне сетевой песочницы: **1 passed in0,20 s**.
Таким образом выполнены все176 проверок; полный suite целиком вне песочницы
не перезапускался. Compile/diff: exit0.

Обучение запущено локально, без новых зависимостей:

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m myo.train_arm_anticipation
```

Данные124200 переходов/621 эпизод дали66726 train-окон,27522 validation-окон.
Label60 —фактический третий следующий кадр, inputs33 только из текущего
состояния и двух FIFO-команд; новая команда подаётся в голову после encoder.
Проверены непрерывность физических каналов/FIFO и3 valid-перехода каждого окна.
Нормировки получены только из train; старые dataset/checkpoints не меняются.
Завершено с exit0: **150000 updates**, best150000, **335,22 s** CPU с validation.
Train/validation balanced MSE на последнем шаге0,02306/0,02775;
validation снизилась с1,55547. Остановка `maximum_updates`, не плато.
Выбранный hash сохранён до test, строгий reload и replay validation совпали.
Test28710 окон: direct q60/v60 **0,1559°/3,441°/s**, прежний one-step×3
**0,1800°/3,999°/s**, persistence2,1650°/20,994°/s.
Активации хуже прежнего ×3: RMSE0,00855–0,00956 против0,00132–0,00417.
Поканальные значения и отношение ошибки к изменениям20/60 ms сохранены в отчёте.

После фиксации best:

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_anticipation.py --diagnostics --plot
```

Exit0, график просмотрен. Использованы прежние временные matplotlib dependencies;
пакеты проекта не менялись. В16 native-состояниях из8 test hold/ramp-эпизодов
выполнены32 ветви с разными текущими командами. Переигранный префикс дал
побитовое совпадение33 входов; input не конструировался из future labels.
Ошибка контраста положения0,1137° против0,2051° у старого ×3; скорости
9,072 против3,367°/s. RMS реального эффекта0,1852°/26,028°/s.
Знак скорости верен во всех16 пробах у обеих моделей; это не проверка всего Jacobian.

Дополнительно собраны22 новых deterministic policy-эпизода без обучения:
11 TEST_CASES у none212992 и frozen_3e5 196608, по2178 forecast-окон.
На none direct q/v0,2080°/5,597°/s против ×3 0,1248°/3,127°/s;
на frozen —0,1827°/5,708°/s против0,0906°/1,947°/s.
Польза нового представления для текущего управления не подтверждена.
Новые probe/counterfactual labels в train не переносились; PPO не запускался.
Финальный inline-аудит (`evaluation_audit.json`) подтвердил побитовое совпадение
mean/STD с пересчётом только train delta60, неизменность выбранного hash и
исходного dataset, минимум validation у best и одинаковые state_dict best/last.

Версии: Python3.12, torch2.15.0+cpu, stable-baselines3 2.9.2, MuJoCo3.17.0,
NumPy2.5.4. Все веса/labels/графики ignored в `runs/arm_anticipation60/`;
прежние checkpoints, core dynamics/observations/reward и demo не менялись.

## Frozen-предиктор и меньший LR — 2026-11-08

Протокол до запуска: [arm-predictor-lower-lr.md](arm-predictor-lower-lr.md).
Четыре продолжения по65536 новых переходов: none/frozen и LR1e−4/3e−5.
Внутри пары один родитель, между парами родители разного уровня обучения.
Core-модули физики/наблюдений/награды/сериализации не менялись.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_predictor_lr.py tests/test_arm_continuation.py tests/test_arm_conditioning.py
.venv/bin/python3 -m py_compile scripts/compare_arm_predictor_lr.py scripts/report_arm_predictor_lr.py
git diff --check
```

**5 passed in4,24 s**. Новый параметризованный тест проверяет сохранение weights
и RMSprop moments при смене LR, schedule/paramgroups, строгую загрузку обоих
форматов и сохранение нового LR при следующем update. В первом запуске два
новых случая выявили отсутствие `set_env` в самом тесте после reload;
после подключения возвращённой среды повторный запуск прошёл полностью.
Compile и diff: exit0. Полный pytest не запускался.

Четыре train-команды из протокола запущены локально на CPU2/4/6/8 с одним
вычислительным потоком каждая. Frozen_3e5 перенесена с медленного CPU8 на CPU0
через `taskset -apc 0 741356` без перезапуска процесса. Бюджет и выбор best не зависят от test.
Все четыре процесса завершились с exit0 и `fixed_equal_budget`: по65536
переходов, всего262144. Стартовые weights/buffers/RMSprop moments внутри
каждой пары побитово одинаковы, кроме LR в paramgroups; physics/predictor
identities совпадают. Это проверено отдельным inline-аудитом initial archives.
На каждом validation-check predictor/head/normalization/gain оставались
побитово неизменными; исходные архивы не менялись.
Проверенные версии: torch2.15.0+cpu, stable-baselines3 2.9.2,
MuJoCo3.17.0, NumPy2.5.4; обучение CPU, по одному потоку.

После завершения обучения выполнены:

```bash
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/compare_arm_predictor_lr.py evaluate
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_predictor_lr.py --plot --diagnostics
```

Обе команды exit0. До test сохранены hashes initial/best/last всех четырёх веток.
Строгие loaders проверили conditioning identity и LR; replay best/last validation
совпал с записанным, rank best совпал с минимумом истории. Тестирование не меняло
выбор моделей. График просмотрен; использованы прежние временные matplotlib
dependencies, пакеты проекта не менялись.

| Ветка | Best validation, °;pass | Best test, °;pass | Last test, °;pass | Новых SGD |
| --- | --- | --- | --- | ---: |
| none_1e4 | 1,315;9/9 | 1,940;10/11 | 3,603;4/11 | 752 |
| none_3e5 | 1,148;9/9 | 2,264;8/11 | 2,264;8/11 | 5000 |
| frozen_1e4 | 4,351;6/9 | 4,483;5/11 | 4,118;3/11 | 3862 |
| frozen_3e5 | 1,635;7/9 | 3,492;5/11 | 3,492;5/11 | 5120 |

Физических failures0. Ниже80 SGD на rollout получили63/64,2/64,25/64,0/64
циклов соответственно. Все пять test-перемещений прошли у обеих none,
три из пяти —у обеих frozen. У none_3e5 потеряны удержания30/130°;
набор провалов frozen общий:15/30/120/130° и движения105→25°,60→125°.
Сравнение относится к одному seed и знакомому test; разные родители не
изолируют причинную пользу предиктора. Frozen_3e5 улучшался на последней
проверке, поэтому бюджетная остановка не объявляется плато.

Для всех четырёх best выполнена следующая команда с соответствующим trial
(CPU0/2/4/6, каждый с OMP/OPENBLAS/MKL=1):

```bash
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_predictor_lr/frozen_3e5/best.zip --seconds 16 \
  --output runs/arm_predictor_lr/frozen_3e5/demo_best.jsonl
```

Все четыре exit0, failure false. По800 v2-кадров, один episode, непрерывные
sequence/время20 ms без reset; команды75/20/105/45° по4 s.
Tail RMSE этих четырёх участков у frozen_3e5:0,219/0,309/2,102/2,019°;
у none_3e5:0,081/1,137/2,133/1,482°. GUI не запускался.

Feature-аудит использовал5400 общих исторических train-состояний. У frozen_3e5
h1→mean меняет возбуждения в среднем на0,02613, validation1,635→1,870°,
pass остаётся7/9; h1→zero —1,896°;7/9. Случайная перестановка векторов меняет
возбуждения на0,03737, exact joint KL2,440. Это влияние, но не доказательство
сильной полезности предобучения. Веса и buffers после вмешательств не менялись.
Проверены также два stochastic streams на четырёх фиксированных заданиях:
у frozen_3e5 mean20→75°0,219° против samples1,849/3,388°; зависимости успешного
подъёма исключительно от sampling на этих пробах нет.

Артефакты остаются ignored в `runs/arm_predictor_lr/`. Прежний demo checkpoint
не заменён, код физики/награды и serialized contracts не менялись.

## Продолжение руки с LR0,0001 — 2026-11-08

Протокол и результаты: [arm-low-lr-continuation.md](arm-low-lr-continuation.md).
Core-модули физики, наблюдений, награды и сериализации не менялись.
Полный pytest в этом продолжении не запускался; выполнены два новых behavioral
теста и проверки реального обучения, загрузки и исполнения.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_continuation.py
.venv/bin/python3 -m py_compile scripts/continue_arm_precision.py scripts/report_arm_continuation.py
git diff --check
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 scripts/continue_arm_precision.py
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_arm_continuation.py --measure-probes --plot
.venv/bin/python3 scripts/demo_arm_preacher.py \
  --controller runs/arm_continuation/best.zip --seconds 16 \
  --output runs/arm_continuation/demo_best.jsonl
```

Тесты: **2 passed in2,95 s**. Они проверяют сохранение RNG/физического
эпизода/весов/счётчика optimizer при stochastic-validation и отсутствие ложного
прогресса от специализации на одной цели. Compile и diff: exit0.
Для рисунка использованы ранее установленные временные matplotlib dependencies;
зависимости проекта не менялись. Рисунок просмотрен.

Обучение завершено с exit0, `validation_all_cases_passed`: родитель163840 →
best212992, **49152 новых перехода,1410 SGD**,432,75 s с промежуточными проверками.
Validation **4,233°;3/9 →1,315°;9/9**, equal-goal RMSE4,489→1,552°.
Test после фиксации выбора: **4,002°;4/11 →1,940°;10/11**, failures0.
Все пять test-перемещений прошли; единственный провал —15→15°,5,668°.
Ни один прежний pass не потерян. Это успешная остановка для просмотра,
не свидетельство плато или полного D1.

Отдельной парной проверкой из одного checkpoint установлено точное совпадение
одного `learn(2048)` и двух `learn(1024)` при `reset_num_timesteps=False`:
все tensors policy, RMSprop state/paramgroups, Torch/NumPy RNG и native observation
совпали, счётчик8131. Результат — `runs/arm_continuation/loop_equivalence.json`.
Начальные tensors и полный optimizer state совпали с родителем; исходный архив
не изменён. Строгие reload/replay прошли; best/balanced_best/last имеют одинаковые
обученные параметры. Пробы использовали изолированный RNG и не выбирали модель.
Четыре задания проб пересекаются с историческим test; независимым новым набором
он не является.

Непрерывное headless-демо16 s прошло без failure и reset:800 v2-кадров,20 ms,
цели75/20/105/45° по4 s. Последняя секунда каждого участка имеет RMSE
0,527/1,496/2,744/0,100°; полная RMSE с переходами21,60°.
GUI не запускался. Артефакты остаются ignored в `runs/arm_continuation/`.

## Проверка гипотез о плохом обучении руки — 2026-11-08

Протокол и поэтапные выводы: [arm-hypotheses.md](arm-hypotheses.md).
Core-модули динамики/observations/reward/serialization не менялись. Новый полный
pytest не запускался: добавлены диагностические scripts и runner существующего
PPO; проверены реальные переходы, updates и строгие reload ниже.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_hypotheses.py gradient
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_hypotheses.py concentration
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_hypotheses.py critic
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_exploration_duration.py
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_exploration_duration.py --concentration-multiplier .2 --output runs/arm_hypotheses/exploration_wide.json
```

Все exit0. Gradient31,96 s:5 свежих1024-step rollout/update,80/12/4/17/1
реальных SGD для initial none/none best/gain0,25/raw frozen/vertical best.
Захвачены pre-clip norms actor/critic, необъяснённых обучаемых gradients нет,
веса копий действительно менялись, исходные checkpoints не перезаписывались.
В проверенных updates critic не доминирует>90% нормы; у gain0,25 median share10,3%.

Concentration55,92 s:36 полных4-s эпизодов двух arm policy,3 задания,
k4/16/64,2 streams. Условное среднее Beta сохранено на каждом шаге,
model tensors неизменны. На frozen20→75° сужениеk16 вернуло ошибку≈51,7°;
на опускании и другом подъёме точность, напротив, выросла.

Critic137,44 s:32 независимых12-s stochastic-продолжения4 состояний,
без failures. MC labels без bootstrap; V в начале20→75° ниже12-s MC
примерно на0,49/0,55. Положительный остаток return после12 s≤0,0241.
Дополнительно original native env и deepcopy после stochastic-prefix проверены
на12 одинаковых последовательных действиях: observations/rewards/dones,
q/qvel, активации, delayed excitation, fiber lengths/capacity совпали точно.
Это независимый value-audit, а не доказательство причинного ущерба от critic.

Исследование:12 native+12 wider эпизодов initial-policy, задержки/упругость
сохранены. При исходном шуме20/100/200-ms holds ни одна из4 последовательностей
не подняла руку выше старта. k0,2 с100/200-ms holds иногда дал21–24°, но ни одного
достижения75°. При20-ms draw исходные trajectories совпали с прежним аудитом.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/resume_arm_budget_check.py
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_update_drift.py
```

Оба exit0. Неизменённое продолжение:32768 дополнительных transitions,
153 SGD,232,85 s обучения/validation. Родительские model tensors, полный RMSprop
state, PPO scalars и contract совпали с continuation initial побитово; RNG/среда
перезапущены seed0, это не bitwise resume исторического процесса. Best139264
выбран до test:validation6,448°;4/9, test8,618°;3/11. Подъём20→75° достиг
RMSE0,166°, но ряд верхних целей ухудшился; исходный test7,334°;2/11.
Last test6,775°;2/11 не выбран заново.32/32 новых rollout с KL early stop.
Best/last/initial строго загружены, initial private/optimizer count сохранены,
native best-validation воспроизведена, parent SHA не изменился.

Update drift:3 отдельных настоящих1024-step updates, исходные weights не
перезаписаны. Whole-rollout exact KL после принятого первого шага none139264
**0,08633**, при guard0,045; это допускается штатной SB3-проверкой без rollback.
Для none131072 после12 принятых steps0,06822, gain0,25 после4 steps0,05815.
Сценарии rollout содержали только цели15/35°, query-grid включал все27 train-пар.
Snapshot none139264 с проверенным SHA сохранён только в ignored runs.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/resume_arm_budget_check.py --root runs/arm_hypotheses/lr_1e4_none --learning-rate .0001
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/resume_arm_budget_check.py --root runs/arm_hypotheses/order_none --case-order round_robin
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/check_arm_update_drift.py --model none_low_lr --output runs/arm_hypotheses/update_drift_lr.json
```

Все exit0. Раздельные контроли LR/порядка заданий завершены из одного none131072:
оба32768 новых transitions,1997/681 SGD,328,91/320,76 s обучения с validation.
Сохранены initial tensors и полный RMSprop moments; scalars/groups отличаются
только заданным LR, у order — только последовательность27 тех же пар.
KL-stop11/32 у LR против29/32 у order и32/32 у неизменённого продолжения.
LR best163840:validation4,233°;3/9,test4,002°;4/11. Order best139264:
validation5,940°;2/9,test5,122°;3/11;last7,871°;2/11. Каждый best выбран
и frozen до собственного test; native validation точно воспроизведена,
parent SHA и strict reload проверены. Новый default не выбирали по test.

Matched low-LR update: exact KL1-го шага0,00458 вместо0,04436 при прежнем LR;
после80 принятых steps0,00564 на rollout и0,02384 на query-grid.
Уменьшился разовый policy drift; гарантии сохранения всех целей нет.

```bash
env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_arm_hypotheses.py
.venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_hypotheses/lr_1e4_none/best.zip --seconds 16 --output runs/arm_hypotheses/lr_1e4_none/demo_best.jsonl
.venv/bin/python3 -m py_compile scripts/check_arm_hypotheses.py scripts/check_arm_exploration_duration.py scripts/check_arm_update_drift.py scripts/resume_arm_budget_check.py scripts/plot_arm_hypotheses.py
git diff --check
```

Все exit0. График `runs/arm_hypotheses/hypotheses.png` осмотрен, SVG рядом.
Headless LR-demo16 s без failure:full RMSE22,641°, tail по75/20/105/45°
3,300/0,345/3,243/1,978°.800 последовательных v2-кадров, один episode,
20-ms timestep без reset; final minimum capacity proxy0,9648. Отдельные test
всё ещё не освоены, release не обучен; GUI не открывался. Все новые weights,
snapshots, rollout и графики остались в ignored runs; Untitled.ipynb не менялся.

## Диагностика переноса PPO со стенда на руку — 2026-11-08

Отчёт: [arm-learning-bottlenecks.md](arm-learning-bottlenecks.md).
Физика, reward, наблюдения, checkpoint contracts и веса не менялись;
новые файлы — только read-only diagnostics и документация. Новое обучение
и дополнительный полный pytest не запускались; прежний результат168 passed
из раздела ниже относится к предыдущему изменению.

```bash
.venv/bin/python3 scripts/audit_arm_learning_bottlenecks.py
.venv/bin/python3 scripts/audit_arm_execution_gap.py
.venv/bin/python3 scripts/audit_arm_vertical_transfer.py
.venv/bin/python3 scripts/audit_arm_learning_bottlenecks.py --output runs/arm_bottlenecks/audit_verified.json
env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/audit_arm_execution_gap.py --plot-only
.venv/bin/python3 -m py_compile scripts/audit_arm_learning_bottlenecks.py scripts/audit_arm_execution_gap.py scripts/audit_arm_vertical_transfer.py
git diff --check
```

Все exit0. Первый audit86,08 s, повтор90,03 s; результаты45 исполнений,
24 ветвей/контролей,63 целевых проб и5 initial vertical эпизодов совпали точно.
Добавленные assert проверяют trigger1/нулевой excess cost, общий q/v в1 s
у21 native/импульсной ветви и telescoping identity приλ1. Совместно с двумя
остальными audits —82 полных arm эпизода,35 vertical и3 коротких arm прохода40 ms,
без failures; повтор первого набора учитывается отдельно. Строгие загрузки,
неизменность model tensors и SHA checkpoints проверены. Все генерации в ignored
`runs/arm_bottlenecks/`; `Untitled.ipynb` не изменён.

Frozen gain0,25 best20→75°: mean tail RMSE53,00°, stochastic14,08–16,26°
в4 диагностических seeds; это разные samples, не новые обучения. Native mean
останавливается около22°;200-ms усиление сгибателей на0,1 после1 s переводит
к84,33° и RMSE9,33°. Из6 стартов20–30° при цели75° итог≈22°, из35/45°≈84,36°.
На других заданиях stochastic также может быть хуже deterministic, успешной
универсальной policy не заявляем. Вертикальные successful checkpoints тоже
имеют mean/sample разрыв, чаще с лучшим mean исполнением на проверенных задачах.

У vertical reset балансирует нагрузку с residual force<1e−8 N; у arm03-start
остаток без constraints−3,02/−5,20/−3,40 Nm на20/75/125°. Новая команда не влияет
на падение в первые40 ms. В offline реконструкции5 реальных последовательностей
закон активации15/50 ms+FIFO40 ms совпал с native activation до6,2e−16;
симметричный15/15-ms фильтр применён только к записи, механика руки не менялась.
У18 парных импульсов Δreturn и ΔGAE положительны; это замороженный critic-probe
на изменённых траекториях, не повтор исторических on-policy advantages.
График `execution_gap.png` осмотрен; SVG сохранён рядом. GUI не открывался.

## Чтение h и глубина после concat — 2026-11-08

Протокол: [arm-predictor-readout-and-depth.md](arm-predictor-readout-and-depth.md).

```bash
.venv/bin/python3 scripts/audit_arm_scale_equivalence.py
.venv/bin/python3 scripts/audit_arm_scale_equivalence.py --output runs/arm_conditioning/scale_equivalence_moments.json
.venv/bin/python3 -m pytest -q tests/test_arm_depth.py tests/test_arm_conditioning.py
taskset -c 8,9 .venv/bin/python3 -m pytest -q
.venv/bin/python3 -m py_compile src/myo/arm_depth.py src/myo/train_arm_depth.py src/myo/train_arm_conditioning.py scripts/report_arm_depth.py scripts/demo_arm_preacher.py scripts/audit_arm_scale_equivalence.py
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_depth train
```

Scale audit exit0: на5400 состояниях `h*0,25` и соответствующий блок weights*4
сохранили prediction20, action parameters12 и V **с max abs difference0,0**.
Проверены initial/best gain1 и gain0,25; сохранённые веса не менялись.
Это проверка функциональной эквивалентности, не успешности обучения readout.
Дополнительный moments audit exit0: RMS вклада h=2,401, centered RMS1,806;
private0,486/0,199. После gain0,25 initial centered ratio≈2,3 вместо≈9,1.
Данные относятся к общему5400-state batch, не к каждому распределению новых PPO.

Целевые: **2 passed,2,76 s**. Полный набор с прежним локальным UDP-тестом:
**168 passed,6 прежних warnings,91,96 s**. Защищены включение новых слоёв в
optimizer, реальные изменения новых actor/critic weights после PPO-update,
неизменность predictor, совпадение общих исходных weights/RNG с двухслойной
веткой, восстановление RMSprop и отказ при несовместимой depth identity.
Compile exit0. Новый PPO завершил **131072 перехода,3662 optimizer steps,
106/128 KL-stop,1350,08 s**, stop maximum_transitions. С контролем совпали
все общие исходные tensors, Torch RNG, predictor/PPO/physical identities.
Изменились только post-concat слои и их depth identity; дополнительных
обучаемых параметров66048, всего PPO238989.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_depth evaluate
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_depth/best.zip --seconds 16 --output runs/arm_depth/demo_best.jsonl
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_depth.py --plot --audit-features
```

Все exit0. Best98304: validation28,066°;1/9 (105→105°), test **33,856°;1/11**
(15→15°). Last test30,865°;2/11 (15→15°,120→120°). Оба test без failures;
best selection зафиксирован до test, predictor encoder/head/normalization frozen
проверены побитово, native validation воспроизведён. Нового best по test нет.
Контроль2×128:10,400°;2/11; увеличение глубины при прежнем PPO не улучшило результат.
Непрерывное демо16 s без failure:full RMSE55,552°,capacity proxy0,9791,
800 последовательных v2-кадров без reset. Проверены timestamps/sequence;
полезного непрерывного движения пока нет. Feature audit на прежних5400 состояниях:
mean-|Δu|0,03103/0,04108 для mean/shuffle h, веса не менялись.
График `runs/arm_depth/depth.png` осмотрен; `.svg`, JSON-таблицы и traces
сохранены рядом. GUI/другие seeds/backends не проверялись.

## Learning rate и масштаб h1 MyoArm — 2026-11-08

Протокол: [arm-ppo-conditioning.md](arm-ppo-conditioning.md).
Старые core-модули с закреплёнными hashes и checkpoints не переписаны.

```bash
.venv/bin/python3 -m pytest -q tests/test_arm_conditioning.py
taskset -c 8,9 .venv/bin/python3 -m pytest -q
.venv/bin/python3 -m py_compile src/myo/arm_conditioning.py src/myo/train_arm_conditioning.py scripts/demo_arm_preacher.py
.venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_conditioning/gain_025/initial.zip --seconds 0.2
```

Целевой: **1 passed,2,13 s**. Полный набор, с разрешённым прежним локальным
UDP-тестом: **167 passed,6 прежних warnings,125,73 s** одновременно с тремя
новыми PPO на отдельных CPU. Проверены одинаковые trainable weights,
тождественность gain1 исходной policy, точное применение gain0,25, заморозка
предиктора после PPO-update, сохранение/загрузка масштаба и отказ при расхождении
gain с metadata. Compile exit0. Начальный headless demo0,2 s без failure;
это проверка загрузки/исполнения, не качества управления.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_conditioning train --trial lr_1e4
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_conditioning train --trial lr_3e5
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_conditioning train --trial gain_025
```

Обучение завершено: lr1e−4 **131072 перехода,10227 optimizer steps,1640,1 s**,
1/128 KL-stop; lr3e−5 **65536,5120,965,8 s**,0/64 KL-stop, stop validation
plateau по прежнему критерию; gain0,25 **131072,5829,1624,3 s**,85/128 KL-stop.
Остальные остановлены по бюджету, не по сходимости. Запуски выполнялись
одновременно на отдельных CPU; wall-clock не является чистым CPU-бенчмарком.

```bash
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_conditioning evaluate
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_conditioning/lr_1e4/best.zip --seconds 16 --output runs/arm_conditioning/lr_1e4/demo_best.jsonl
taskset -c 4 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_conditioning/lr_3e5/best.zip --seconds 16 --output runs/arm_conditioning/lr_3e5/demo_best.jsonl
taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_conditioning/gain_025/best.zip --seconds 16 --output runs/arm_conditioning/gain_025/demo_best.jsonl
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_conditioning.py --plot --audit-features
```

Все exit0. Selections зафиксированы до test, native validation воспроизведён,
проверены strict loading и frozen encoder/head/mean/std, исходные trainable weights
и Torch RNG. Test best: lr1e−4 **32,547°;0/11**, lr3e−5 **56,944°;1/11**
(только15→15°), gain0,25 **10,400°;2/11** (75→20°,25→105°).
Последний вариант улучшил исходный frozen29,643°;0/11, но не baseline без h1
7,334°;2/11. Все непрерывные демо16 s без failure, по800 v2-кадров без reset,
последовательные timestamps/sequence; ошибки52,453/55,944/50,430° соответственно.
Хорошего непрерывного управления пока нет. График `conditioning.png` осмотрен;
JSON-проверки, таблицы по параметрам/сценариям и проверки использования/масштабов
ветвей сохранены в ignored `runs/arm_conditioning/`. Нового test-бенчмарка,
проверки других seeds, GPU или GUI этот опыт не устанавливает.

## Использование признаков предиктора руки — 2026-11-08

```bash
.venv/bin/python3 -m py_compile scripts/audit_arm_predictor_features.py
.venv/bin/python3 scripts/audit_arm_predictor_features.py
```

Оба exit0. Без обучения: 5400 одинаковых состояний, best/last и none-control;
mean/shuffle/zero подмены только h1, raw-входы сохранены. Проверены совпадение
ручной композиции actor/critic с production policy, нулевая реакция none-control,
неизменность weights/buffers/hash. Native validation воспроизведён с atol1e−5°.
54 headless-эпизода (10800 переходов),0 physical failures: best original/mean/zero
11,503/43,359/19,821° и3/0/1 pass; last13,849/9,152/12,131° и0/3/0 pass.
Полный отчёт — [arm-balanced-predictor.md](arm-balanced-predictor.md#проверка-использования-признаков--2026-11-08),
числа/идентичности/результаты по сценариям — ignored
`runs/arm_preacher_balanced/feature_use_audit.json`.
Признаки используются, польза зависит от checkpoint. Test, selection, физика,
reward и checkpoint contracts не менялись; полный pytest для этого отдельного
диагностического скрипта не повторялся.

## Расширенный набор предиктора руки — 2026-11-08

Протокол: [arm-balanced-predictor.md](arm-balanced-predictor.md).
Добавлены независимые capacity/амплитуды, feedback-пробы удержания/движения,
быстрые возмущения и causal sampling по состояниям. Исходные physical/observation/
reward/checkpoint модули и старые weights не менялись.

```bash
taskset -c 4 .venv/bin/python3 -m pytest -q tests/test_arm_balanced.py
taskset -c 6,7 .venv/bin/python3 -m pytest -q
taskset -c 2,4,8 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m myo.train_arm_balanced collect --workers 3
.venv/bin/python3 -m py_compile src/myo/arm_balanced.py src/myo/train_arm_balanced.py scripts/report_arm_balanced.py
```

Целевые: **2 passed,1,83 s**; полный pytest вне sandbox для прежнего локального
UDP-теста: **166 passed,6 прежних warnings,52,58 s**. Проверены реальное
удержание 80° без фиксации сустава, полное произведение capacity/предела возбуждения
и повышение веса редких средних положений без удаления распространённых.
Compile: exit0. Сбор завершён: **621 эпизод,124200 переходов,0 failures**,
67400/27800/29000 train/validation/test,285,08 s wall-clock на 3 локальных workers.
Data audit подтвердил конечность массивов и побитовую непрерывность физических
состояний/FIFO внутри эпизода; изменение внешней цели не считается reset.
Train30–120°:39,54% вместо 10,56%; middle/slow6939 кадров вместо 59,
максимальная непрерывная последовательность 3,64 s вместо 0,08 s.

```bash
taskset -c 6,7 .venv/bin/python3 -m myo.train_arm_balanced predictor --threads 2
taskset -c 4 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_balanced.py
taskset -c 4 .venv/bin/python3 -m myo.train_arm_balanced train
```

Predictor exit0: **78000 дополнительных updates**, best66000, stop validation
plateau,143,58 s wall-clock. Новый общий test q20/v20:0,0541°/2,746°/s
против старых 0,2148°/7,499°/s на тех же эпизодах. На новых policy-test прогонах:
**0,0748°/3,452°/s** против **0,2891°/10,390°/s**; q60 **0,2124°** против 0,9416°.
Прежний motor-test не ухудшился: q20 0,0459° против 0,0488°.

Initial predictor совпадает с прежним best побитово; mean/STD сохранены.
Новый PPO initial содержит точно selected encoder/head/normalization.
Private weights, initial Torch RNG, PPO settings и task contract совпали с
прежними none/frozen. Проверки exit0, `initialization_audit.json`:passed.
PPO завершён: **131072 перехода,1122,50 s wall-clock,4107 actual optimizer steps**,
stop maximum_transitions, не convergence. Best122880: validation11,503°;3/9,
все три прохода для цели 75°. Test best **29,643°;0/11**; last **21,430°;1/11**.
Test не использован для изменения selection. Улучшения управления против старого
baseline не получено; выявлен перевес цели 75° в validation-критерии.

```bash
taskset -c 4 .venv/bin/python3 -m myo.train_arm_balanced evaluate
taskset -c 2 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_preacher_balanced/frozen/best.zip --seconds 16 --output runs/arm_preacher_balanced/demo_best.jsonl
taskset -c 6 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_preacher_balanced/frozen/last.zip --seconds 16 --output runs/arm_preacher_balanced/demo_last.jsonl
taskset -c 4 .venv/bin/python3 scripts/probe_balanced_arm_policy.py
taskset -c 6 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_balanced.py
```

Все команды exit0. `evaluation_audit.json`:passed —3 strict loads, точное
воспроизведение selected validation, правильный ранг, frozen predictor weights
и нормировка совпадают побитово от initial до last; настройки/инициализация
совпали с предыдущими запусками. На 5400 новых stochastic-состояниях выбранного
контроллера новый/старый предикторы: q20 **0,0844/0,3685°**, v20 **3,186/12,578°/s**,
q60 **0,2420/1,2028°**;0 failures, эти данные не дообучают предиктор.

Headless demo best/last:16 s, без termination/reset, full RMSE51,753/37,937°,
final min capacity proxy0,9605/0,9704. Проверены по 800 v2 кадров, непрерывные
20-ms timestamps и один episode. Release/protection и интерактивный GUI не проверялись.
Графики comparison/movement сгенерированы и просмотрены. После полного pytest
семантика core-модулей не менялась; добавлены только отчёты/диагностические scripts
и уточнён комментарий к pending-команде в новом sampler.

## Покрытие motor-пробами состояний PPO руки — 2026-11-07

Отчёт: [arm-predictor-movement-coverage.md](arm-predictor-movement-coverage.md).
Повторного обучения нет. Физика, наблюдения, награда, serialization и веса
не менялись; новый скрипт только собирает и анализирует диагностические траектории.

```bash
taskset -c 4 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/compare_arm_movement_coverage.py
taskset -c 4 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/compare_arm_movement_coverage.py --reuse
.venv/bin/python3 -m py_compile scripts/compare_arm_movement_coverage.py
```

Сбор/анализ exit0. Исходный motor-train 12800 кадров; новые stochastic-срезы
initial/none-best/frozen-best по 27 TRAIN_CASES, по 5400 кадров, по 0 failures.
Это новые прогоны, не сохранённые исторические rollout обучения PPO.
Строгие loader сверили source/config/checkpoint identities; `--reuse` проверил
совпадение выбранных checkpoint с записанными identities.

Motor train: ниже 30°81,62%, в 30–120°10,56%; средняя область с |v|≤5°/s:
59 кадров, максимальная последовательность 80 ms, ни одной≥500 ms.
PPO none/frozen: в 30–120°57,74/57,26%; median |Δu| за 20 ms 0,05807/0,05778
против 0,00163 в motor train. Подтверждена связка initial capacity/limit в исходных
эпизодах: (1,.06),(0.8,.12),(1,.24),(0.8,.4), по 16 train-эпизодов.

Предиктор неизменен. Motor-test q20/v20 повторены: 0,04877°/3,536°/s;
новые PPO none/frozen: 0,3061/0,3262° и 10,403/10,957°/s. Ошибка остаётся выше
внутри общей области 30–120°, поэтому разница углов объясняет сдвиг не полностью.
Сгенерированы и просмотрены distributions/trajectories; полный JSON и npz в
ignored `runs/arm_preacher/movement_coverage/`. Pytest не повторялся: core-код
со времени полного 164-passed прогона не менялся.

Дополнительные локальные Python-проверки: exit0. Сверены все 27 case и config
identities, 16200 конечных допустимых переходов, побитовая непрерывность соседних
кадров внутри эпизода, по5346 окон горизонта3 без переходов через reset,
совпадение motor-test метрик с исходным training.json с допуском1e−5,
конечность массивов и относительные ссылки документации. `git diff --check`: exit0.

## Возобновление обучения MyoArm на скамье Скотта — 2026-11-07

Протокол: [arm-preacher-training.md](arm-preacher-training.md).
Фактические команды:

```bash
taskset -c 6 .venv/bin/python3 -m pytest -q tests/test_arm_precision.py
taskset -c 6,7 .venv/bin/python3 -m pytest -q
taskset -c 2 .venv/bin/python3 -m myo.train_arm_precision collect
taskset -c 6,8 .venv/bin/python3 -m myo.train_arm_precision predictor --threads 2
taskset -c 4 .venv/bin/python3 -m myo.train_arm_precision train --trial none
```

Целевые: **3 passed, 2,32 s**. Полный pytest вне sandbox для прежнего UDP-теста:
**164 passed, 6 прежних warnings, 54,70 s**. Native-переходы нового wrapper побитово
совпадают с исходной средой; моторная очередь сжимается без потери порядка.
Проверены причинность предиктора, split по эпизодам, frozen weights, embedded
identity и следующий одинаковый RMSprop-step после загрузки.

Feasibility: 8 нативных проходов эвристики по 4 s, без физической помощи.
20→75 и 75→20: steady RMSE 0,415/0,437°;90→135:0,371°.
90→150 остановился на 141,722° с contact peak 16,306 N; не объявлен достижимым.
`heuristic_feasibility.json` и его числа приведены в протоколе.

Collection exit0: **112 эпизодов,22400 переходов,0 failures**,64/24/24 эпизода
по train/validation/test;12800/4800/4800 переходов. Сбор 168,56 s wall-clock
вместе с параллельными тестами/обучением, не изолированный performance benchmark.
Predictor завершён: **27500 updates**, stop по заданному validation plateau,
best 21500,70,41 s wall-clock. Held-out test: q20/q60 RMSE **0,04877/0,22094°**,
v20/v60 **3,536/5,705°/s**. Persistence: q20/q60 **0,9844/2,9315°**,
v20/v60 **10,363/24,861°/s**. Train-данные не используют эвристику или цели.
Запущена frozen-ветвь:

```bash
taskset -c 2 .venv/bin/python3 -m myo.train_arm_precision train --trial frozen
```

Initial private weights и начальное состояние Torch RNG совпали у none/frozen;
предиктор не переобучается по их PPO-rollout. Обе PPO-ветви завершены по бюджету
**131072 перехода**, не по плато: none 1404,61 s, frozen 1398,06 s wall-clock
(частично параллельные процессы). Actual optimizer steps 6074/5729.

```bash
taskset -c 4 .venv/bin/python3 -m myo.train_arm_precision evaluate
taskset -c 2 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_preacher/none/best.zip --seconds 16 --output runs/arm_preacher/demo_none.jsonl
taskset -c 6 .venv/bin/python3 scripts/demo_arm_preacher.py --controller runs/arm_preacher/frozen/best.zip --seconds 16 --output runs/arm_preacher/demo_frozen.jsonl
taskset -c 4 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_arm_preacher.py
.venv/bin/python3 -m py_compile scripts/demo_arm_preacher.py scripts/report_arm_preacher.py
```

Все перечисленные прогоны exit0. Best выбран по validation до открытия test:
none 131072, frozen 90112. Validation **8,374°;2/9** против **29,408°;1/9**;
test best **7,334°;2/11** против **28,085°;1/11**; test last 7,334°;2/11
против 27,845°;1/11. Знакомые опорные пары выделены в отчёте; без них новые
test-пары: **7,368°;2/9** против **27,659°;0/9**. Успех none —75→20° и 25→105°;
frozen прошёл только знакомое 15→15°. Независимая эвристика прошла 9/9 validation,
средний tail RMSE 0,215°, не используется как teacher.

`evaluation_audit.json`: **passed**, 6 строгих загрузок initial/best/last,
побитово неизменные predictor encoder/head/normalization у обеих ветвей,
точное воспроизведение selected validation и проверка его ранга.
16-s demo headless: full RMSE 34,832/56,263°, без termination, final min capacity
proxy 0,9702/0,9768. По 800 v2-пакетов, sequence 0…799, один episode, непрерывные
20-ms timestamps. Это не проверка release/protection и не успешная приёмка D1.

Графики comparison/movement сгенерированы и просмотрены. EGL offscreen через
существующий `myo.demo.render_frame`: none 35→95°, конец 97,45°, кадр
`runs/arm_preacher/none_validation_pose.png` просмотрен; интерактивный GUI
не запускался. После полного pytest менялись только helper scripts/документация;
код динамики/награды/наблюдений/сериализации с того момента не менялся.

## Сглаживание поверхностей и конфликт освещения UE — 2026-11-08

После просмотра крупного плана исправлено плоское освещение каждого треугольника.
`myo.render_normals` рассчитывает угловое взвешивание нормалей в совпадающих
позициях STL/OBJ, включая раздельные вершины triangle soup. Порог перегиба — 75°;
противоположные стороны тонких поверхностей не усредняются. В UE передаются
собственные corner normals, автоматический пересчёт нормалей выключен.
Новые локальные StaticMesh имеют суффикс `angle75_v1`, чтобы не переиспользовать
старые assets с плоскими нормалями. Пересохранены 32 костных и 24 мышечных меша,
восемь статических уровней. Исходные позиции и треугольники не менялись;
размеры и число треугольников каждого импортированного mesh проверены повторно.
Это улучшение освещения, не повышение анатомической детализации и не Flesh.

У key/fill DirectionalLight назначены ForwardShadingPriority 1/0.
Это устраняет причину предупреждения о двух конкурирующих источниках;
экранные сообщения не отключались. Назначение параметра — в
[документации Epic](https://dev.epicgames.com/documentation/en-us/unreal-engine/BlueprintAPI/Rendering/Lighting/SetForwardShadingPriority).
Повторная загрузка сцены подтверждает разные приоритеты и единственный максимум.

Выполнено из корня репозитория:

```powershell
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-bones --seconds 120
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --view muscles --seconds 120 --fps 20 --capture-frame
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view muscles --seconds 45 --fps 20 --capture-frame
.\.venv\Scripts\python.exe -m pytest -q tests/test_render_normals.py tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-ue-smooth-final
.\.venv\Scripts\python.exe -m compileall -q src/myo/render_normals.py integrations/unreal/scripts
git diff --check
```

| Опыт | Время, s | Peak job commit, GiB | Общая VRAM max, MiB | GPU max, °C | Результат |
| --- | ---: | ---: | ---: | ---: | --- |
| NullRHI, сглаженные меши и уровни | 25.13 | 1.91 | 1045 | 50 | exit0 |
| Повторная загрузка, кадр и PIE | 42.16 | 3.58 | 1551 | 51 | exit0, light priorities=[1,0] |
| Отдельный `-game`, кадр после прогрева | 45.45 | 2.09 | 1383 | 51 | stopped_at_time_budget |

В графических опытах сохранены DX11, 640×360, cap20 FPS, два логических CPU
и hard job commit 6 GiB. Во всех трёх опытах ресурсные пороги не срабатывали,
fatal/ensure нет, после остановки 0 процессов Job Object.
Проба PIE повторно проверяет 32 кости, шесть мышц, камеру, невидимый навигатор
и неизменность объектов сцены при перемещении камеры.

Кадр до изменения — `.cache/unreal/profiles/20261108T141311856960Z-render-bones/frame.png`,
после — `20261108T145021350205Z-render-bones/frame.png`, тот же исходный ракурс.
Оба просмотрены: сглаживание особенно заметно на лопатке и длинных костях;
силуэт остаётся упрощённым. Кадр самого `-game` также просмотрен:
`20261108T145208360544Z-viewer/frame.png`.
NullRHI-отчёт: `20261108T144942742294Z-prepare-bones`.

Выбранные проверки: **13 passed**; compileall и `git diff --check` успешны.
Новая регрессия проверяет шов между раздельными STL-треугольниками,
сохранение резких/обратных граней и отсутствие изменения геометрии.
Код физики, телеметрии и контроллера не менялся; полный training-набор не запускался.
Более подробные поверхности в этом шаге не загружались: проверенный текущий
[официальный каталог BodyParts3D](https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/)
содержит OBJ99; уточнение геометрии и активная мышечная деформация остаются отдельной работой.

## Первые поверхности мышц BodyParts3D в UE — 2026-11-08

По запросу продолжить мышечную визуализацию получены 10 открытых OBJ из официального
BodyParts3D 4.0 IS-A OBJ 99: шесть различных мышечных головок/областей и четыре
опорные кости. Каталоги подтверждают соответствие FMA/element IDs каждому из
`BIClong`, `BICshort`, `BRA`, `TRIlong`, `TRIlat`, `TRImed`.
Пакет, лицензия CC BY 4.0, атрибуция, старые комментарии лицензии внутри OBJ,
методика и ограничения записаны в [bodyparts3d.md](bodyparts3d.md), per-file SHA-256 —
в `integrations/unreal/bodyparts3d-source.json`. Исходники/производные assets игнорируются Git.
Из архива 142903898 bytes через HTTP Range передано 1009926 bytes;
весь архив не скачивался. Два каталога скачаны отдельно. Повторная подготовка
локального набора проверила все hashes и IDs без сетевой загрузки.

После объединения только точных дубликатов вершин швов у шести мышц:
0 открытых рёбер, 0 nonmanifold-рёбер, 0 вырожденных треугольников;
всего 10054 треугольника. Это не проверка самопересечений или tet-качества.
Первичная similarity ICP-подгонка source-костей к MyoArm даёт средние расстояния
между вершинами 5.29 mm (humerus), 5.35 mm (radius), 3.87 mm (ulna).
Остаточные ошибки и attachment-маски требуют ручной работы; анатомическая точность
не заявляется. Сохранены 24 позных StaticMesh и четыре уровня `L_Muscles_*`.
Цвет материала постоянный. Здесь нет активной деформации, Flesh, сухожильных
объёмов, кожи или изменения физики; временное смешивание у локтя зависит только от позы.

Фактически выполнено из корня:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_bodyparts3d.py
.\.venv\Scripts\python.exe -m myo.unreal_muscles
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-bones --seconds 120
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --view muscles --seconds 120 --fps 20 --capture-frame
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view muscles --pose 120 --seconds 45 --fps 20 --capture-frame
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --view muscles --pose 15 --seconds 45 --fps 20 --capture-frame
.\.venv\Scripts\python.exe -m pytest -q tests/test_myoarm_geometry.py tests/test_unreal_geometry.py tests/test_unreal_muscles.py --basetemp=.cache/pytest-camera-muscles-final
```

| Опыт | Время, s | Peak job commit, GiB | Общая VRAM max, MiB | GPU max, °C | Результат |
| --- | ---: | ---: | ---: | ---: | --- |
| NullRHI, кости +24 muscle meshes | 34.05 | 1.80 | 1260 | 52 | exit0 |
| Мышцы 90°, editor capture + PIE | 49.33 | 3.78 | 1670 | 51 | exit0, 32 костных +6 мышечных объектов |
| Мышцы 120°, отдельный `-game` | 45.38 | 2.21 | 1624 | 52 | кадр после прогрева, time budget |
| Мышцы 15°, отдельный `-game` | 45.41 | 2.20 | 1475 | 51 | кадр после прогрева, time budget |

Кадры 15/90/120° просмотрены: кости, груз и мышечные поверхности видны;
это первичная проверка размещения, не подтверждение прикреплений и скольжения.
45° пока проверены только экспортом/импортом, без отдельного просмотра кадра.
В PIE-мышечной сцене проверены один невидимый навигатор, прикреплённая камера,
её перемещение/поворот и неизменность трансформов костей, мышц и груза.
Во всех четырёх опытах после остановки 0 процессов в Job Object, fatal/ensure нет,
ресурсные пороги не срабатывали. Viewer-пробы завершены по времени, а не exit0.

Отчёты в `.cache/unreal/profiles/`:
`20261108T141157235012Z-prepare-bones`, `20261108T141311856960Z-render-bones`,
`20261108T141424311959Z-viewer`, `20261108T141608662461Z-viewer`; кадры — `frame.png`.
Выбранные geometry-тесты: **12 passed**. Compileall, PowerShell parser и
`git diff --check` успешны. Полный training-набор не запускался; код динамики не менялся.

Запуск для пользователя: `.\view-arm.cmd -View muscles`; камера и ограничения
нагрузки те же, что у вида костей. Подготовка активного сокращения остаётся следующим этапом.

## Управление камерой UE и лишний шар — 2026-11-08

Клавиши раньше двигали штатный DefaultPawn с шарообразным мешем, пока CameraActor
оставался неподвижным. Теперь камера прикреплена к явно размещённому навигатору
с отключёнными мешем и коллизиями. Отдельный GameMode не создаёт дополнительный
pawn. Мышь и WASD управляют камерой, Q/E или Ctrl/Space задают высоту;
Home перезагружает статическую сцену для возврата исходного вида, Esc закрывает окно.
Груз у кисти сохранён; это другой объект. Физика и мышцы MuJoCo не менялись.

Команды: `profile_unreal.py --stage prepare-bones --seconds 120`, затем
`--stage render-bones --seconds 120 --fps 20 --capture-frame` и
`--stage viewer --visible --seconds 60 --fps 20 --capture-frame` через `.venv\Scripts\python.exe`.
NullRHI-импорт `20261108T140135629411Z-prepare-bones`: exit0 за15.45 s.
PIE-проба `20261108T140347493252Z-render-bones`: exit0 за41.31 s;
один pawn,0 render-мешей у навигатора, камера прикреплена к нему.
Вызваны штатные callbacks перемещения и поворота: камера сдвинулась на16.42 cm
и повернулась на53.44°, трансформы33 объектов костей/груза не изменились.
Это проверка реакции камеры, не измерение скорости мыши.

Видимый `-game` `20261108T140511929411Z-viewer`: окну собственного PID адресованы
Win32-сообщения W/E/Right/Home/Esc (без глобального ввода клавиатуры).
Home подтверждён повторным LoadMap той же сцены, Esc — штатным exit0.
Кадр просмотрен: кости и груз видны. Пик job commit2.24 GiB, общая VRAM1493 MiB,
GPU52°C; после остановки0 процессов, fatal/ensure нет. Само движение от W/E
по этому кадру не оценивается; его callbacks проверены отдельно в PIE.
Ручная оценка удобства управления мышью остаётся за пользователем.
Запуск: `.\view-arm.cmd`, ограничения нагрузки и120 s по умолчанию сохранены.

## Отдельный UE-вьювер и исправление пустой сцены — 2026-11-08

Добавлены `view-arm.cmd` и `scripts/viewer.ps1`: запуск установленного UE5.8.4
с `-game`, без редакторских панелей. Параметры: `-Pose 15|45|90|120`,
`-Seconds 15..120` (по умолчанию90° и120 s). Это запуск через движок,
не упакованный автономный executable. Статические кости и груз уже видны;
live-телеметрия, управление, мышцы Flesh и кожа здесь пока не реализованы.

Причина отсутствия костей найдена: GeometryScript создавал StaticMesh в памяти,
но `.uasset` не сохранялись. Сохранение только карты оставляло потерянные ссылки
в следующем процессе. Теперь каждый меш явно сохраняется, проверяется файл;
при повторной загрузке проверяется весь ожидаемый набор из32 костей.
**Прежние результаты PrepareBones и профили «костей» ниже подтверждали создание
мешей в памяти/загрузку карты, но не сохранённую геометрию и не её изображение.**

Камера теперь автоматически назначается Player0 и охватывает скелет с грузом.
Два DirectionalLight переведены в Movable, экспозиция фиксирована; запекание
света для этих сцен не требуется. Проба Play проверяет выбранный CameraActor.
В диагностике сохранён отдельный кадр редактора и кадр `-game` после120 кадров
прогрева. Оба изображения позы90° просмотрены: видны кости руки, лопатка и груз.
Проверка остальных трёх поз по изображениям остаётся открытой.

Фактически выполнено последовательно, с прежними ограничениями ресурсов:

```powershell
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage prepare-bones --seconds 120
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --seconds 120 --fps 20 --capture-frame
.\view-arm.cmd -Seconds 60
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage viewer --seconds 45 --fps 20 --capture-frame
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage selftest
.\.venv\Scripts\python.exe -m compileall -q scripts/profile_unreal.py scripts/unreal_profile_win32.py integrations/unreal/scripts
.\.venv\Scripts\python.exe -m pytest -q tests/test_myoarm_geometry.py tests/test_unreal_geometry.py --basetemp=.cache/pytest-viewer-final
```

| Опыт | Фактическое время, s | Peak job commit, GiB | Общая VRAM max, MiB | GPU max, °C | Результат |
| --- | ---: | ---: | ---: | ---: | --- |
| Импорт с сохранением32 мешей | 19.52 | 1.89 | — | — | exit0, все32 файла существуют |
| Повторная загрузка, кадр, Play camera | 45.34 | 3.57 | 1606 | 51 | exit0,32 костных компонента, missing=[] |
| Видимое окно через `view-arm.cmd` | 60.73 | 2.10 | 1287 | 51 | `-game`, целевая карта, окно MYO Arm Viewer |
| Кадр самого `-game` после прогрева | 45.45 | 2.12 | 1684 | 51 | frame.png просмотрен, кости видны |

В двух viewer-опытах монитор завершил дерево по времени: `stopped_at_time_budget`,
это не штатный exit0. После каждого опыта осталось0 процессов Job Object,
ресурсные пороги не сработали; fatal/ensure в итоговых графических логах нет.
Измерения GPU/VRAM относятся ко всей системе, включая другие приложения.
Камера и ресурсы проверены, но отзывчивость рабочего стола самим пользователем
в этих конкретных опытах отдельно не подтверждена.

Отчёты: `.cache/unreal/profiles/20261108T123933331461Z-prepare-bones`,
`20261108T124447021747Z-render-bones`, `20261108T124556620989Z-viewer`,
`20261108T124720834746Z-viewer`; в последнем лежит `frame.png` режима `-game`.
Selftest `20261108T124807853993Z-selftest`: **passed**, включая наследование
affinity, лимит памяти, завершение дерева и kill-on-close.
В мониторе устранена гонка чтения метаданных уже завершающегося процесса:
ошибка отдельного PID сохраняется в `process_query_errors`, общая нативная
статистика Job Object продолжает контролироваться. Порог commit дополнительно
учитывает peak job commit, а не только сумму доступных private bytes.

В ходе исправления были неуспешные промежуточные пробы: запрет записи shader
working directory вне workspace (путь перенесён в `.cache/unreal/ShaderWorking`),
ensure от редакторского realtime override (вызов удалён), ранний кадр до загрузки
материалов и ошибка `__file__` в отложенном Python callback (путь вычисляется заранее).
Они не засчитываются как успешная визуальная проверка.
Итог: **11 passed** в выбранных geometry-тестах, compileall и PowerShell parser
для обоих launcher-скриптов и `git diff --check` успешны. Физика/контроллер не менялись;
полный набор с optional training-зависимостями не перезапускался.

## Подготовка видимого просмотра — 2026-11-08

По запросу о доступной картинке проверено наличие четырёх `L_Bones_*.umap`.
Скриншотов в `Saved/Myo` пока нет; визуальная приёмка остаётся открытой.
В ограниченный profiler добавлен `--visible`: используется `UnrealEditor.exe`
и отключается offscreen, сохраняются Job Object, DX11 и временной бюджет.
Проверены compileall, `profile_unreal.py --help`, построение команды с существующим
editor executable и правильной картой первым аргументом после проекта,
`git diff --check`: exit0. Движок при этих проверках **не запускался**;
работающий видимый интерфейс не заявляется. Команда просмотра — в
[инструкции профилирования](unreal-load-profiling.md#просмотр-сцены).

## Ограниченное профилирование Windows/UE — 2026-11-08

После сообщения о системном зависании добавлены `scripts/profile_unreal.py`
и Windows helper `scripts/unreal_profile_win32.py`. Новые зависимости не
устанавливались. CPU по реестру: **i5-12400F**, физическая RAM по Win32 —
**31.82 GiB**. GPU и движок те же: RTX 3060 12 GiB, UE 5.8.4 CL 58902052.
Методика, параметры и ограничения — в [unreal-load-profiling.md](unreal-load-profiling.md).

Дерево UE получает **affinity mask 0x3**, Below Normal priority и hard limit
**6 GiB committed memory** через Windows Job Object до возобновления процесса.
Монитор останавливает его по времени, при свободной RAM/commit менее6 GiB,
VRAM более8192 MiB, GPU ≥75°C, задержке отсчёта более5 s или private bytes
дерева более90% hard limit. VRAM, температура и CPU системы — общие показатели,
не изолированная стоимость UE. Сами бюджеты — инженерные настройки опыта.

Фактически выполнено последовательно, каждый следующий графический опыт
запускался после анализа предыдущего:

```powershell
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage selftest
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage baseline --seconds 15
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage probe --seconds 45
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-entry --seconds 45
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-entry --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --seconds 90
.\.venv\Scripts\python.exe scripts/profile_unreal.py --stage render-bones --seconds 90 --fps 20
```

| Опыт | Время окна/фактическое, s | Пик commit дерева, GiB | Минимум свободной RAM, GiB | Пик общей VRAM, MiB | GPU max, °C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Фон без UE | 15 /15.52 | — | 17.89 | 901 | 51 |
| NullRHI Probe | 45 /38.94 | 1.50 | 16.21 | 902 | 51 |
| Пустая Entry | 45 /45.38 | 3.01 | 15.17 | 1260 | 52 |
| Та же Entry | 90 /90.64 | 3.43 | 15.39 | 1278 | 52 |
| Кости `L_Bones_90`, исправленный запуск | 90 /90.59 | 3.47 | 17.96 | 1347 | 52 |
| Те же кости, cap20 FPS | 90 /90.63 | 3.36 | 17.99 | 1374 | 52 |

Графика: **DX11, offscreen, запрошено640×360, cap10 и затем20 FPS**, два логических CPU.
Ограничения FPS подтверждены строками `t.MaxFPS = "10"` / `"20"`, а настройка shader
compiler — `Using 1 local workers`. Активных ShaderCompileWorker в отсчётах
не обнаружено; кэш уже прогрет. Нагрузку массовой/холодной компиляции это
**не проверяет**. Между графическими пробами изменялись длительность и затем
карта, затем только cap FPS. DX12, cap30 FPS и большее разрешение в этих опытах не запускались.

NullRHI-проба закончилась самостоятельно с exit0. Графические процессы были
намеренно завершены внешним монитором по временному бюджету; это
`stopped_at_time_budget`, а не штатный exit0 редактора. Во всех пяти
графических запусках редактор инициализировался; после остановки в каждом
Job Object осталось **0 активных процессов**. Пороги ресурсов не сработали,
максимальный интервал монитора во всех опытах ≤**0.829 s**.
В костной пробе с cap10 FPS общий CPU: среднее **14.18%**, пик **44%**;
общий GPU: среднее **18.35%**, пик **30%**. Это не измерение frame time.
После подтверждения пользователем отзывчивости выполнена ступень cap20 FPS:
общий CPU — среднее9.28%, пик52.78%; GPU — среднее6.58%, пик22%.
Фоновая нагрузка всей системы между опытами различается; эти числа не доказывают
снижение стоимости рендера при увеличении cap. Окно заняло90.625 s,
получено113 отсчётов, ресурсные пороги не сработали, загруженная карта проверена,
после остановки0 процессов. Cap в консоли не является измерением достигнутого FPS.

Первая попытка `render-bones` фактически загрузила `Entry`: UE читает как
карту только первый аргумент после `.uproject`. Лог обнаружил ошибку,
результат **не засчитан** как профиль костей. Сохранённый отчёт помечен
`target_not_loaded` с прежним статусом в `status_before_map_review`.
Порядок аргументов исправлен также в ручном `unreal.ps1 -Action Open`.
Повторная костная проба подтверждена строкой `MAP LOAD FILE` с полным путём
`Content/Generated/Bones_v1/L_Bones_90.umap`; `target_map_loaded=true`.
Это проверка загрузки карты, не визуальная приёмка позы или screenshot.

Итоговый selftest повторён: **passed**, проверены наследование affinity,
завершение дерева процессов, отказ512 MiB выделения при128 MiB лимите и
завершение дочернего процесса при закрытии job handle **без** явного terminate.
Первый selftest предполагал ровно два процесса и обнаружил дополнительные
Windows/venv launcher processes; проверка исправлена на наблюдение конкретного
дочернего PID. Это не требует ослабления ограничений дерева.

Сырые отчёты в игнорируемом `.cache/unreal/profiles/`:
`20261108T115341358817Z-baseline`, `20261108T115411961152Z-probe`,
`20261108T115648312183Z-render-entry`, `20261108T115830150788Z-render-entry`,
`20261108T120243186698Z-render-bones`, `20261108T120848952109Z-render-bones`
(последний — cap20 FPS); финальный guard selftest:
`20261108T120528628585Z-selftest`. Неправильная карта сохранена отдельно в
`20261108T120029670375Z-render-bones` и не входит в успешную строку таблицы.
Каждый отсчёт JSONL сбрасывается на диск до следующего опроса.

Compileall двух новых Python-скриптов, PowerShell parser для изменённого
launcher и `git diff --check`: exit0. Физика/контроллер/телеметрия не менялись;
pytest динамики не повторялся. Массовая компиляция, видимый GUI, screenshot,
DX12 и активный Flesh остаются отдельными проверками. Объективные показатели
этих коротких запусков не устанавливают причину прежнего системного зависания.

## Начало UE-визуализации на Windows — 2026-11-08

Исходный checkout: `aaced208ce1fcd6200a7fa052a2651f0d60b76ce`.
Установлен UE **5.8.4, CL 58902052**, RTX 3060 **12288 MiB**, драйвер **610.88**;
Windows registry build **26200.9711**, DisplayVersion **25H2**.
WMI в sandbox недоступен; сведения о GPU получены через `nvidia-smi`,
версия UE — из установленного `Engine/Build/Build.version`.

Созданы `scripts/setup-windows.ps1`, начальный `MyoD1.uproject`, editor-скрипты
и экспортёр `myo.unreal_geometry`. Собственный C++-модуль пока не создавался:
Visual Studio C++/Windows SDK не обнаружены в проверенных стандартных местах
и реестре. В проект добавлен `.vsconfig`; его компиляция не проверялась.

Фактически выполнены из `D:\myo`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup-windows.ps1
.\.venv\Scripts\python.exe scripts/prepare_myoarm.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/unreal.ps1 -Action Probe
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/unreal.ps1 -Action PrepareBones
.\.venv\Scripts\python.exe -m pytest -q tests/test_myoarm_geometry.py tests/test_unreal_geometry.py --basetemp=.cache/pytest-unreal-final
.\.venv\Scripts\python.exe -m myo rollout --config configs/d1_myoarm.json --controller heuristic --seconds 1 --output runs/windows_ue_smoke.jsonl
```

- Bootstrap повторно завершился успешно: **Python 3.12.13, MuJoCo 3.17.0,
  NumPy 2.5.4, Gymnasium 1.4.0**, `pip check` без ошибок.
- Импорт MyoArm: **39 файлов** проверены по закреплённым hashes;
  исходники и производные оставлены в игнорируемом `data/myoarm`.
- `Probe`: exit0; доступны отражённые Flesh/Dataflow types, три поставляемых
  engine assets и создание Flesh terminal node. Первоначальный запуск с Zen
  не мог записать security config/подключиться к локальному сервису;
  launcher переключён на файловый DDC. USD dependencies пишут предупреждения
  о загрузке плагинов; USD-import этим прогоном не проверялся.
- `PrepareBones`: финальный прогон **exit0**, **32 meshes**, четыре уровня
  15/45/90/120°. Для каждого Static Mesh проверены bounds с допуском
  0.001 cm и точное число треугольников. Для STL без UV добавлена диагностическая
  UV0. Неманифолдные участки сначала теряли грани в DynamicMesh; финальная
  сборка использует независимые render-треугольники, сохраняя исходную геометрию.
- Геометрические проверки: **11 passed in 7.64 s**. Новый сценарий читает
  экспортированный JSON и сравнивает все мировые вершины во всех четырёх позах
  с MuJoCo; учитывает отражение Y, масштаб, quaternion и mesh-to-body offsets.
- Headless heuristic: **1 s**, **0 physical failures**, RMSE угла
  **3.105371°**, wall time **0.781887 s**. Это только smoke test Windows-расчёта,
  не доказательство успешной policy или эквивалентности Linux/Windows.

Полный `pytest -q --basetemp=.cache/pytest-full` предпринимался, но **не прошёл
сбор тестов**: сначала отсутствовал `torch`, после установки CPU PyTorch
`2.15.0+cpu` — `stable_baselines3` (5 collection errors). Установка оставшихся
optional train dependencies не выполнилась: автоматическая проверка разрешения
вернула **HTTP 403**, не вынеся решения о безопасности действия. Наличие
успешных 11 проверок выше не объявляется успешным полным pytest.
Обучение не запускалось. Windows bootstrap по умолчанию остаётся base/dev.

Отдельная проба пассивного Flesh-объёма получила ненулевую коллекцию
(в engine log — 232 nodes) с половинными размерами **3×3×10 cm**.
Повторная загрузка сохранённого asset вызвала
`ensure(Version == GetLatestVersionNumber())` в `GeometryCollection.cpp:1491`;
редактор вернул exit1. Существование `.uasset` не считается успехом.
Этот эксперимент теперь выделен в `-Action FleshProbe`; его итоговый launcher
дополнительно сохраняет exit code редактора в JSON, не подменяя его Python-флагом.
Активное сокращение, curve override и корректность Flesh solver **не доказаны**.

Графический запуск `-Action Capture` предпринят до добавления опции
`-EnableRendering`. Он запускал D3D12-редактор для четырёх offscreen-кадров;
лог показывает **9 local workers for shader compilation**. В начале процесса
было 32.6 GB RAM суммарно, около 11.3 GB свободно. Итогового отчёта и PNG нет.
Пользователь сообщил о полном зависании компьютера; причина не установлена,
связь с CPU/RAM/GPU нагрузкой остаётся предположением. После возобновления
процессов Unreal/ShaderCompileWorker/Zen не обнаружено.

После сообщения о зависании UE **не запускался**. В launcher добавлен
`-corelimit=2`, а `Open`/`Capture` требуют `-EnableRendering`; FPS ограничен 30.
Семантика core limit сверена с локальными `GenericPlatformMisc.cpp` и
`ShaderCompiler.cpp`: при двух сообщаемых ядрах выбирается один shader worker.
Это ещё не проверка реальной нагрузки с новыми настройками и не ограничение
RAM/VRAM. Из конфигурации удалена автоматически добавленная секция Android
File Server; этот ненужный плагин явно отключён.

После последних правок проверены синтаксис обоих PowerShell-скриптов,
геометрические тесты выше и `git diff --check`. Видимые позы, screenshot runner,
сборка C++, standalone, live UDP и деформация тканей остаются непроверенными.
Подробные команды и текущий объём: [MyoD1](../integrations/unreal/MyoD1/README.md).

## План параллельной работы десктоп/ноутбук — 2026-11-07

Добавлен [план Unreal-демо скамьи Скотта](desktop-unreal-preacher-plan.md).
Проверены текущие MyoArm importer, telemetry v2 и поведение CLI; учтены
отсутствующие UE rig exporter, Windows bootstrap и непрерывный headless bridge.
Flesh curve override и surface binding сверены с официальными документацией
и tutorial Epic; источники стоят возле соответствующих пунктов плана.
Там же отделены существующие возможности Python от будущих desktop-проверок.

Изменена только документация. Проверены относительные Markdown-ссылки,
`git diff --check` и `git diff --cached --check`: exit0.
Новые обучения, установка UE, импорт анатомических assets, Flesh-симуляции
и Windows-команды в этой работе не выполнялись; pytest не повторялся.

## Фиксация кода и результатов перед публикацией — 2026-11-07

Перед общим коммитом MyoArm, вертикальных стендов и исследовательских отчётов
повторно выполнены:

```bash
taskset -c 6,7 .venv/bin/python3 -m pytest -q
.venv/bin/python3 -m compileall -q src/myo scripts
git diff --check
git diff --cached --check
```

Полный pytest вне sandbox для существующего UDP-теста: **161 passed,
6 прежних warnings, 36,50 s**. Compileall и проверка whitespace: exit0.
Проверка относительных Markdown-ссылок в README и docs локальным Python:
отсутствующих файлов нет. Результаты опытов сохранены в отчётах и карте
экспериментов; новых обучений при фиксации не запускали.
Сгенерированные данные и новые weights остаются в ignored `runs/`;
ранее разрешённый tracked demo checkpoint не изменён. Лог MuJoCo и Jupyter
checkpoint-кэш игнорируются, несвязанный `Untitled.ipynb` оставлен локально.

## Сопоставление PPO с предиктором и без — 2026-11-07

Новых обучений и физических оценок не запускали. Существующие `summary.json`
из `shared_vertical` (3), `detached_vertical/online`, `pretrained_vertical` (3)
и `vertical_precision/combined` проверены локальным `.venv/bin/python3`:
assert одинаковых physical contract, observation_names, reward, train/validation/
test cases, seed0 и steps131072; все8 имеют status=complete. Проверка exit0.
Из сохранённых test-score пересчитаны относительные изменения RMSE:
fixed pretrained против strict independent **−61,4017%**, против исторического
precision PPO **−10,7812%**. Эти сравнения отличаются архитектурой/затратами,
а историческое — также KL-контролем; это не новые изолированные абляции.
Полная таблица и ограничения добавлены в
[pretrained-predictor-ppo.md](pretrained-predictor-ppo.md#сравнение-с-ppo-без-предиктора).
Изменена только документация; `git diff --check` exit0. Pytest не повторялся.

## PPO с отдельно предобученным h1 — 2026-11-07

Протокол: [pretrained-predictor-ppo.md](pretrained-predictor-ppo.md).
Проверены перенос только predictor weights/train-нормировки в новую policy,
одинаковая private-инициализация трёх ветвей, frozen/online поведение и runtime
без внешнего `.pt`. В policy сохранены оба RMSprop states; одинаковый следующий
шаг после загрузки даёт побитово те же веса, подмена predictor identity отвергается.

```bash
.venv/bin/python3 -m pytest -q tests/test_pretrained_vertical.py
taskset -c 6,7 .venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_pretrained_vertical prepare
taskset -c 2 .venv/bin/python3 -m myo.train_pretrained_vertical train --trial random_frozen
taskset -c 3 .venv/bin/python3 -m myo.train_pretrained_vertical train --trial pretrained_frozen
taskset -c 4 .venv/bin/python3 -m myo.train_pretrained_vertical train --trial pretrained_online
```

Целевой тест: **1 passed, 1,88 s**. Полный pytest вне sandbox для прежнего
UDP-теста: **161 passed, 6 прежних warnings, 44,43 s**. Prepare exit0.
Три обучения завершены, все exit0: по131072 PPO-перехода, seed0. Затем:

```bash
taskset -c 6 .venv/bin/python3 scripts/evaluate_pretrained_vertical.py
taskset -c 2 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/pretrained_vertical/random_frozen/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/pretrained_vertical/random_frozen/critic_audit.json
taskset -c 4 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/pretrained_vertical/pretrained_frozen/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/pretrained_vertical/pretrained_frozen/critic_audit.json
taskset -c 8 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/pretrained_vertical/pretrained_online/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/pretrained_vertical/pretrained_online/critic_audit.json
taskset -c 10 .venv/bin/python3 scripts/demo_shared_vertical.py \
  --controller runs/pretrained_vertical/pretrained_frozen/best.zip --seconds 12
taskset -c 6 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_pretrained_vertical.py
```

Evaluator exit0, `evaluation_audit.json`: **passed**,9 strict loads,
33 точных native test-replay. У pretrained-пары совпали initial weights и
первая rollout; у всех одинаковы private weights. Оба frozen predictor/head
побитово неизменны, все delta-нормировки сохранены. Best выбран до test.
Контроль повторил всю validation-кривую, первую rollout и test C12 frozen.

Best test random/frozen/online: **3/11;8,320 mm /10/11;3,187 mm /1/11;19,871 mm**,
0 physical failures. Last: **3/11;9,354 /5/11;4,303 /1/11;19,871 mm**.
Frozen best106496: все4 test-движения установились0,689–1,402 s,
максимальный перелёт2,450 mm. Hold+70 mm не прошёл (RMSE8,661 mm).
Online на широком motor test ухудшил v20 с2,530 до60,923 mm/s, но на одинаковых
старых управляющих validation улучшил7,526→3,767 mm/s: специализация/забывание,
не глобальное ухудшение predictor. Guard всех PPO-принятых шагов≤.03;
двухфазный online KL до.031958 (выше.03 дважды), predictor-only до.005182.

MC-аудиты exit0: одинаковые12 состояний,6 stochastic продолжений по16 s,
gamma .99, reward×.1, без bootstrap. RMSE V к MC mean: **.31458 /.42424 /.80431**,
bias **−.00598 /−.15820 /+.20146**, EV **.1681 /.3678 /.2227**,0 failures.
Source-состояния SHA256 `48d616b9263e4ac4ab677d0d435ddce10b284b3230a2462b9861d50d1050596e`.
Это малая диагностика, различия critic сами по себе не объясняют policy.

Headless demo exit0:12 s,0 failures, full RMSE18,003 mm с переходами целей.
В повторном последовательном12-s replay без reset последние секунды участков
+60/−60/0 mm дали RMSE **4,304 /1,176 /1,830 mm**, сохранены `demo_trace.json`
и `demo_evaluation.json`. GUI в этой сессии не открывалась.
Reporter exit0, экспортированы `comparison.png/svg` и `movement.png/svg`;
оба PNG просмотрены, подписи/кривые читаемы. `py_compile` новых модулей,
evaluator/reporter и изменённых demo/critic-loader прошёл; `git diff --check`
exit0. Checkpoints и metadata подтверждены ignored через `git check-ignore`.

## Отдельный предиктор на разнообразных моторных пробах — 2026-11-07

Протокол: [body-predictor-pretraining.md](body-predictor-pretraining.md).
Сохранены сеть 8→4×128 SiLU→6 (51462 параметра), текущие 8 входов и RMSprop.
Actor/critic не обучаются. Полная механика 4 без изменений; фиксированные
whole-episode splits, нормировка по полным train-переходам.

Фактические команды:

```bash
.venv/bin/python3 -m pytest -q tests/test_body_predictor.py
taskset -c 2,3 .venv/bin/python3 -m pytest -q
taskset -c 0 .venv/bin/python3 -m myo.train_body_predictor collect
taskset -c 2,3 .venv/bin/python3 -m myo.train_body_predictor train
```

Целевые: **3 passed, 2,07 s**. Полный pytest вне sandbox для существующего
UDP-теста: **160 passed, 6 прежних warnings, 41,90 s**. Проверены native labels,
границы эпизодов, детерминизм/плавность команд, исходная инициализация сети,
замороженная train-нормировка, экспорт без изменения private heads,
causal FIFO и побитово одинаковый следующий RMSprop update после загрузки.

Collection exit0: **56 эпизодов, 33600 полных переходов, 0 physical failures**.
Train/validation/test: **32/12/12** эпизодов, **19200/7200/7200** переходов.
Положение −0,19446…+0,15031 m, скорость −1,5363…+1,0015 m/s на 20-ms кадрах.
Median корреляции команд внутри train-эпизодов independent/reciprocal/common/
multisine: **−0,0123 / −0,8263 / +0,9596 / +0,0672**. Сигналы заранее
генерируются, реакции на положение, силовой поддержки и изменения массы нет.
Train-данные зафиксированы и повторяются; test до выбора не оценивался.
Обучение и итоговый аудит завершены. После фиксации выбора выполнены:

```bash
taskset -c 2,3 .venv/bin/python3 -m myo.train_body_predictor evaluate
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_body_predictor.py
```

Все exit0. Обучение **50000 updates**, **6,4 млн** предъявлений с повторами,
**100,5 s** CPU/2 torch threads. Best **44500** по всей six-channel validation
MSE **0,005118**; train на нём **0,004489**. Лимит 50000 наступил раньше
plateau-stop: прошло 5500 updates после последнего значимого улучшения,
patience6000. После 10000 validation MSE была 0,02122; плато на том бюджете нет.

Новый test best q RMSE **0,0409/0,1848/0,4146 mm**, v RMSE
**2,530/4,557/4,951 mm/s** через 20/60/120 ms. Прежний parallel actor-best
на тех же 7200 началах через 20 ms: **0,9998 mm /101,160 mm/s**.
Одношаговые ошибки относительно RMS изменения q/v **1,04% /8,94%**.
На старой fixed-policy validation v60 **37,23→10,07 mm/s**.
Last чуть точнее по q/v, но хуже по совокупной test MSE: **0,006174**
против best **0,005224**, поэтому после test выбор не менялся.

На **12** новых общих native-пробах 60 ms replay источников точный,
Jacobian relative error best **61,04%**, parallel actor-best **30,12%**;
cosine best **0,9905**, проекция на native **1,5704**. При лучшем прогнозе
величина реакции на вмешательство остаётся неточной. Pending/0 и activation
в train коррелируют **0,9895/0,9910**; причинная роль этой связи не установлена.

`final_audit.json` — passed:3 строгих загрузки, train-нормировки точные,
whole-episode окна 20/40/60/120 ms без reset-переходов, best/plateau критерий
пересчитан. `learning_and_forecast` и `motor_examples` экспортированы PNG/SVG,
PNG просмотрены. `py_compile` новых модулей и `git diff --check` прошли.
Веса/данные остались ignored; новое PPO и GUI не запускались.

## Раздельное обучение признаков предиктора и PPO — 2026-11-07

Протокол: [detached-predictor-ppo.md](detached-predictor-ppo.md).
Новые independent-private actor/critic ветви используют detached h1 предиктора;
PPO и predictor имеют раздельные RMSprop. Предиктор обновляется после PPO,
его собственный вклад в сдвиг policy KL измеряется отдельно и не ограничен
PPO-guard. Физика/награда/13 наблюдений сохранены.

Фактические проверки:

```bash
.venv/bin/python3 -m pytest -q tests/test_detached_vertical.py
taskset -c 0,1 .venv/bin/python3 -m pytest -q
```

Целевые: **3 passed, 2,52 s**. Полный набор вне sandbox для существующего
локального UDP-теста: **157 passed, 6 прежних warnings, 40,40 s**.
Проверены stop_gradient и отсутствие чужих optimizer-параметров, causal FIFO,
неизменность actor/critic параметров при predictor-update при ненулевом policy
KL, frozen-контроль, заморозка train-нормировки и побитово одинаковый следующий
шаг обоих RMSprop после строгой загрузки. Source/metadata хранят новый контракт.

Подготовлена копия прежних 1800 predictor-validation transitions с проверкой SHA;
их не используют в optimizer/normalizer/выборе best. Завершены свежие matched
frozen/online по 131072 transitions, seed0; всего 262144 перехода.

```bash
taskset -c 0 .venv/bin/python3 -m myo.train_detached_vertical prepare
taskset -c 2 .venv/bin/python3 -m myo.train_detached_vertical train --trial frozen
taskset -c 3 .venv/bin/python3 -m myo.train_detached_vertical train --trial online
```

Оба обучения exit 0, остановка по бюджету. Начальные веса и первые 1024
observations/actions/labels/valid mask совпали по SHA. Frozen h1 и обе train-only
нормировки проверены после обучения. Params обеих ветвей 187531, из них
predictor 51462. Best frozen/online: **90112 / 114688**; test selections
зафиксированы до test, модели и гиперпараметры по test не менялись.

Итоговые фактические команды:

```bash
taskset -c 2 .venv/bin/python3 scripts/evaluate_detached_vertical.py
taskset -c 3 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/detached_vertical/frozen/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/detached_vertical/frozen/critic_audit.json
taskset -c 4 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/detached_vertical/online/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/detached_vertical/online/critic_audit.json
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_detached_vertical.py
taskset -c 0 .venv/bin/python3 scripts/demo_shared_vertical.py \
  --controller runs/detached_vertical/online/best.zip --seconds 12
```

Все exit 0. Best test: **8,320 mm; 3/11 / 4,531 mm; 8/11**. Last test:
**9,354 mm; 3/11 / 6,438 mm; 5/11**. У online все четыре движения достигают
устойчивого допуска5 mm/0,03 m/s за0,471–1,209 s, перелёт максимум2,788 mm.
Три провала best относятся к удержаниям −30/+70/−35 mm. Best/last test
без physical failure. Все22 best-траектории повторены native побитово
на границах управления, измерены физические samples1 ms. Строгая загрузка
initial/best/last обеих ветвей воспроизвела selection/validation; дополнительно
сравнены frozen h1 initial/last. Предикторная validation и normalizer сохранены.

Online q RMSE на fixed validation **0,244/1,511 mm** через20/60 ms; на
собственной **0,243/1,505 mm**. Скорость на собственной validation хуже
persistence: **18,89/37,17** против **8,61/22,95 mm/s**. Native-Jacobian
на тех же шести почти установившихся пробах: relative RMSE **16,14%**,
cosine **0,9932**. Точность всех каналов или всего пространства не заявляется.
Read-only замена h1 средним дала KL actor **0,00119 / 0,05355**; веса не менялись.

Принято PPO updates **2715 / 3196**, отвергнуто **103 / 102**, без принятого
update остались **30 / 24** из128 rollout. Предиктор online: **10240** updates.
PPO-guard соблюдён; predictor-only KL mean/max **0,001614 / 0,010002**,
суммарный KL обеих фаз максимум **0,030883**, выше0,03 один раз.
Ограничение0,03 не распространяется на отдельную supervised-фазу.

Critic MC: **144** stochastic-продолжения16 s без срыва; 12 общих snapshots,
по6 повторов, одинаковый SHA состояний и seed917. RMSE **0,315 / 0,465**,
bias **−0,006 / −0,400**, EV **0,168 / 0,192**. Обучение признаков не улучшило
critic на этой малой выборке собственных returns. Headless-демо12 s без срыва,
whole-run RMSE **16,621 mm**, включая смены целей. GUI не проверялся.
PNG просмотрен, SVG экспортирован; `py_compile` изменённых модулей и `git diff --check` прошли.
Сырые отчёты, нормировки и веса остались ignored в `runs/detached_vertical/`.

## Общий кодировщик: первое сравнение — 2026-11-07

Полный протокол и результаты: [shared-encoder-ppo.md](shared-encoder-ppo.md).
Три новые ветви с нуля: independent, shared, shared_prediction; масса 1 kg,
механика 4, прежние 33 задания и log-reward. У всех одинаковый точный
post-update KL-guard, включая critic/auxiliary-вклад; отменённый update
восстанавливает параметры и RMSprop state. Прежняя физика и checkpoints не менялись.

Фактические команды (три обучения параллельно):

```bash
.venv/bin/python3 -m pytest -q tests/test_shared_vertical.py
taskset -c 0,1 .venv/bin/python3 -m pytest -q
taskset -c 0 .venv/bin/python3 -m myo.train_shared_vertical prepare
taskset -c 2 .venv/bin/python3 -m myo.train_shared_vertical train --trial independent
taskset -c 3 .venv/bin/python3 -m myo.train_shared_vertical train --trial shared
taskset -c 4 .venv/bin/python3 -m myo.train_shared_vertical train --trial shared_prediction
```

Целевые проверки: **3 passed, 2,20 s**. Полный pytest вне sandbox для
существующего loopback UDP-теста: **154 passed, 6 прежних warnings, 35,16 s**.
Проверены три gradient-пути в encoder, строгие нули воздействия команды
до 40 ms, terminal-observation labels до reset, замороженная train-нормировка,
точный rollback weights/optimizer и следующий RMSprop update после загрузки.

Первоначальная проверка подсказала не пропускать pending/1 и предыдущую команду
в predictor-кодировщик: иначе на втором предсказанном шаге появляется путь
действия раньше transport delay. До запусков протокол уточнён: общий encoder
видит 6 физических каналов, pending/previous/goal добавляются в actor/critic
heads, predictor получает только действующее pending/0. Проверки первых двух
нулевых и третьего ненулевого производных прошли; неверная версия не обучалась.

Подготовлены 1800 фиксированных validation-переходов прежней precision policy,
в optimizer/normalization не поступают. Общие ветви имеют одинаковые начальные
тензоры и SHA первого rollout observations/actions/labels/valid mask. Новый
independent имеет побитово те же начальные веса, что старый precision baseline.
Trainable params: independent **103301**, shared/shared_prediction **119947**
(включая predictor-head, не обучаемую у контроля shared).
Завершены **393216 transitions**, по 131072 на ветку. Best steps:
independent/shared/shared_prediction **131072 / 114688 / 131072**.
Test после фиксации трёх selections: **8,257 / 6,813 / 10,093 mm**, pass
**5/11 / 5/11 / 3/11**. Все четыре test-движения у всех трёх без перелёта,
но не входят устойчиво в допуск из-за недохода. Вспомогательная ошибка
предиктора с весом 0,05 не улучшила управление. Прежний precision best
на том же test точнее; сравнение со старым опытом меняет также KL-guard.

Итоговые фактические команды:

```bash
taskset -c 2 .venv/bin/python3 scripts/evaluate_shared_vertical.py
taskset -c 3 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/shared_vertical/independent/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/shared_vertical/independent/critic_audit.json
taskset -c 4 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/shared_vertical/shared/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/shared_vertical/shared/critic_audit.json
taskset -c 5 .venv/bin/python3 scripts/audit_vertical_precision_critic.py \
  --controller runs/shared_vertical/shared_prediction/best.zip \
  --state-controller runs/vertical_precision/combined/best.zip \
  --output runs/shared_vertical/shared_prediction/critic_audit.json
taskset -c 6 .venv/bin/python3 scripts/audit_vertical_precision_mass.py \
  --controller runs/shared_vertical/independent/best.zip --masses .5 1 1.5 \
  --output runs/shared_vertical/independent/mass_audit.json
taskset -c 1 .venv/bin/python3 scripts/audit_vertical_precision_mass.py \
  --controller runs/shared_vertical/shared/best.zip --masses .5 1 1.5 \
  --output runs/shared_vertical/shared/mass_audit.json
taskset -c 2 .venv/bin/python3 scripts/audit_vertical_precision_mass.py \
  --controller runs/shared_vertical/shared_prediction/best.zip --masses .5 1 1.5 \
  --output runs/shared_vertical/shared_prediction/mass_audit.json
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_shared_vertical.py
taskset -c 0 .venv/bin/python3 scripts/demo_shared_vertical.py --seconds 12
```

Все exit 0. Evaluator: **9** строгих загрузок, **33** побитово совпавших
native test replay. Нормировки обоих shared-вариантов совпали; суммы
accepted/rejected по всем 384 rollout совпали со счётчиками. На всех
accepted updates KL≤0,03. Полностью без принятого update остались
**37 / 4 / 1** rollout соответственно — ограничение текущего guard,
который не делает backtracking на меньший шаг. Новых параметров после
просмотра test не подбирали.

Critic: по 12 одинаковым state snapshots × 6 stochastic-продолжений
16 s, всего **216** эпизодов без падений. SHA входных состояний у всех
ветвей одинаков. RMSE по средним MC **0,521 / 0,523 / 0,483**; у auxiliary
mean bias снизился до −0,014, но существенные state-dependent ошибки остались.

Предиктор auxiliary: position RMSE **0,149/0,821 mm** на 20/60 ms,
velocity RMSE **25,40 mm/s** на 60 ms. На шести почти установившихся
validation-пробах Jacobian relative RMSE **0,0784**, cosine **0,9976**;
это другие состояния/распределение, чем у прежнего standalone predictor.

Массы 0,5/1/1,5 kg: по 33 эпизода на ветку, всего **99**, без падений.
Все три mass-аудита при 1 kg точно повторили сохранённые test control-samples.
Auxiliary pass на 0,5/1,5 kg лишь 2/11 и 1/11 — переноса не освоил.
Headless demo auxiliary best: **12 s**, без падения, whole-run RMSE
**19,832 mm** со сменами целей; GUI не проверялся. PNG/SVG экспортированы,
PNG просмотрен. `py_compile` новых/изменённых модулей и `git diff --check`
прошли. Сырые артефакты — ignored `runs/shared_vertical/`.

## Карта истории экспериментов — 2026-11-07

Документальная пауза по решению владельца; новых обучений/rollout нет.
Создана [карта опытов](experiment-history.md): 3 исторические группы V0,
13 контроллерных и 5 predictor-групп MyoArm, 10 predictor- и 10
контроллерных/диагностических групп вертикального стенда. Есть указатель
по механике, заданиям, reward/loss, входам/памяти, архитектуре и оптимизации.
Общий кодировщик actor/critic/predictor отмечен как ещё не реализованный шаг;
соседний `bnn` и замена backprop в ближайший scope не включены.
Ссылки на обзор добавлены в README и общую методику экспериментов.

Фактическая проверка inline Python через `.venv/bin/python3`: **59** локальных
ссылок/якорей без пропусков, 38 уникальных последовательных M/D/P/C-обозначений
плюс 3 V0-группы. Свежие position-RMSE, pass по массам и RMSE критика сверены
с сохранёнными `runs/vertical_budget`, `vertical_precision` JSON. Проверка
процессов `ps -eo pid,args` с фильтром по project train/continue runners
не обнаружила активных обучений. `git diff --check` — exit 0.
Изменены только Markdown-документы; pytest повторно не запускался.

## Независимая оценка критика — 2026-11-07

```bash
taskset -c 2 .venv/bin/python3 scripts/audit_vertical_precision_critic.py
.venv/bin/python3 -m py_compile scripts/audit_vertical_precision_critic.py
git diff --check
```

Все exit 0. Только frozen precision best, масса 1 kg, без обучения/отбора.
12 реальных состояний (начала/200 ms четырёх движений и четыре hold),
по шесть stochastic Beta-продолжений 16 s: 72 траектории, 57 600 transitions,
ни одного physical failure. Наблюдения после восстановления snapshot
совпали побитово. MC-return использует training reward ×0,1 и gamma=0,99,
без критика в targets и без bootstrap. Положительный непосчитанный хвост
после 16 s ограничен сверху 0,00323. Учебный timeout 4 s не прерывает
фиксированную цель, что соответствует TimeLimit-bootstrap алгоритма.

RMSE critic против средних MC **0,455**, среднее смещение **−0,409**,
EV **0,190** на выбранных 12 состояниях. Средние returns 8,067–8,834;
SE среднего по шести повторам около 0,04–0,08. Все 12 оценок занижены.
Есть пример неверного ранжирования: подъём −30→+60 на 200 ms vs hold 0.
Не доказано, что именно critic причинно объясняет провалы actor.

Логи последних 32 training rollout: медиана EV **0,263**, отрицательных
**5/32**. SB3 считает их по pre-update values и GAE/TD(lambda)-targets,
а не по независимой истинной доходности сохранённого best. Value loss
не следует интерпретировать как ошибку прогноза одиночной награды.

Отчёт: [vertical-critic-audit.md](vertical-critic-audit.md).
JSON: `runs/vertical_precision/critic_audit.json`. Динамика, reward,
serialization и веса не менялись; полный pytest для диагностического
скрипта повторно не запускался.

## Масса груза и пик верхней активации — 2026-11-07

```bash
taskset -c 2 .venv/bin/python3 scripts/audit_vertical_precision_mass.py
.venv/bin/python3 -m py_compile scripts/audit_vertical_precision_mass.py
git diff --check
```

Все exit 0. Только замороженный precision best (4×128 SiLU RMSprop),
строгая загрузка при train-массе 1 kg; дальнейшее изменение `mass_kg`
между эпизодами явно записано как evaluation-only distribution shift.
Массы 0,5/1/1,5/2/3/5 kg, по 11 эпизодов 4 s, всего 66 прогонов.
Начальный баланс сил под каждую массу: ошибка <1,5e−8 N; в ходе эпизода
масса/физика/активация не корректировались. Пики записаны с шагом 1 ms;
исходные 2200 control-отсчётов при 1 kg совпали побитово с сохранённым test.
Новых unit-тестов/обучений не добавляли: динамика, reward и loader не менялись.

При 1 kg верхняя activation достигает **33,37%** (подъём −30→+60 mm,
60 ms), excitation-команда **39,18%**. Допустимый диапазон обоих [0,1].
На 1 kg pass=9/11 и RMSE=3,572 mm. На всех пяти других массах pass=0/11,
без физического выхода из workspace; средние RMSE последней секунды
**20,48 / 23,79 / 49,74 / 93,73 / 151,57 mm** соответственно.
На hold 0 смещение +30,62 mm при 0,5 kg и −33,63 mm при 1,5 kg.
Большие peaks у тяжёлых масс включают заранее заданную reset-активацию,
а не освоенную компенсацию policy. Сохранённые веса не насыщают верхнюю
активацию в этих сценариях, но не удерживают требуемую высоту при новой массе.

Полный отчёт и ограничения: [vertical-mass-ppo.md](vertical-mass-ppo.md).
JSON: `runs/vertical_precision/mass_audit.json`; checkpoint SHA сохранён.

## Перелёт и торможение вертикального PPO — 2026-11-07

Команда:

```bash
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/audit_vertical_precision_motion.py
```

Exit 0. Read-only повтор четырёх движений для старого/new best: восемь
траекторий по 4 s, физический шаг 1 ms. Инструментация оборачивает исходный
`mujoco.mj_step`, не меняя его вызов или физику; все 1600 границ control-шагов
совпали с сохранёнными t/q/v побитово. Обучение/selection не выполнялись.
Результаты: `runs/vertical_precision/combined/motion_audit.json`, PNG/SVG
`motion_comparison`; PNG просмотрен. `py_compile` скрипта и `git diff --check` прошли.

У старого best два перелёта вниз: **6,02/9,59 mm**, у нового все четыре
движения без пересечения цели на сетке 1 ms. Но установление подъёмов
замедлилось **0,445→1,001 s** и **0,409→0,695 s**. У новой модели при движении
вниз есть ранние небольшие реверсы до цели, поэтому отсутствие перелёта
не равно плавному монотонному торможению. Метрики и графики — в
[vertical-precision-ppo.md](vertical-precision-ppo.md#движение-перелёт-и-торможение).
Здесь установление означает пребывание в допусках ≤5 mm / ≤0,03 m/s на всех
оставшихся подшагах до конца 4 s; на более длительное время вывод не переносится.

## Более плотные задания и логарифмическая награда — 2026-11-07

Новый опыт только 4×128 SiLU RMSprop, variant 4. Вместо 9 — 33 train-сценария;
вместо экспоненты — log1p(abs(error)/5 mm), согласованный со старой кривой
при 0/80 mm. Остальные слагаемые, multiplier=0,1 и физика сохранены.
Полный протокол: [vertical-precision-ppo.md](vertical-precision-ppo.md).

Фактически выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_precision.py tests/test_vertical_architecture.py
taskset -c 0,1 .venv/bin/python3 -m pytest -q
taskset -c 2 .venv/bin/python3 -m myo.train_vertical_architecture \
  --trial combined --protocol precision --output-root runs/vertical_precision --defer-test
```

Целевые проверки: **8 passed, 2,83 s**. Полный pytest внутри sandbox:
150 passed и один PermissionError в существующем loopback UDP-тесте.
Повтор полной команды вне sandbox: **151 passed, 6 прежних warnings, 42,58 s**.
Проверено точное совпадение физических переходов и прочих reward-компонентов,
цикл 33 заданий, сохранение/загрузка нужной архитектуры и rejection неверной
reward identity. Начальные веса совпадают с предыдущим combined побитово.
Для ошибки 5 mm потеря position reward выросла с 0,003314 до 0,131451.

Обучение завершено: **131 072 transitions, 4063 optimizer steps, 295,7 s**
с validation. Best выбран на 114 688 шагах: validation **1,861 mm, 9/9**;
last **3,278 mm, 7/9**. Дальнейшие фактические команды:

```bash
taskset -c 2 .venv/bin/python3 scripts/evaluate_vertical_precision.py
taskset -c 1 .venv/bin/python3 -m myo.vertical_precision \
  --controller runs/vertical_precision/combined/best.zip --seconds 12
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps \
  MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/report_vertical_precision.py
```

Все exit 0. Test-сравнение с прежним combined/best: старые пять сценариев
**2,518→3,079 mm, 4/5→5/5**; расширенные одиннадцать
**2,868→3,572 mm, 9/11→9/11**. У новой модели не проходят удержания ±70 mm;
физических срывов у обеих нет. Смещение −30 mm остаётся **−4,952 mm**,
почти на пороге прохода. Убедительного улучшения точности нет.

Оценка подтвердила четыре строгие загрузки checkpoint, побитовое совпадение
начальных весов со старым опытом, воспроизводимый выбор по validation и
**11 точных native-повторов** best test. Headless demo: **12 s**, без срыва,
whole-run RMSE **14,342 mm** со сменами целей. График сохранён и просмотрен;
GUI не проверялся. Веса, JSON и график находятся в игнорируемом
`runs/vertical_precision/combined/`. `py_compile` новых модулей/скриптов и
`git diff --check` прошли. Новых обучений после просмотра test не запускали.

## Диагностика смещения равновесия — 2026-11-07

Read-only проверка сохранённого Muon, без переобучения и изменений физики.
Inline Python через `.venv/bin/python3` с affinity `taskset -c 0`:
`VerticalMuscles.reset(q)` и 200 native steps с постоянным исходным excitation
для q=−60/−30/0/+30/+60 mm; затем `load_policy` и по 200 deterministic
`model.predict`/`VerticalControlEnv.step` для девяти hold-целей от −60 до +60 mm
с шагом 15 mm. Для цели −30 mm отдельно проверены старты −40 и −20 mm.
Новые исходные состояния задавались только через штатный reset; ни один
переход или сила не корректировались. Результаты:
`runs/vertical_architecture/equilibrium_diagnostic.json`.

Постоянная сбалансированная команда удержала все пять высот; максимальный
дрейф менее 1e−8 mm за 4 s, численная погрешность. Muon при −30/0/+30 mm
даёт равновесия **−35,211 / −0,188 / +34,337 mm**. Два дополнительных старта
для цели −30 mm сходятся к **−35,211 mm**, конечные скорости порядка 1e−10 m/s.
При смещённом равновесии верхняя/нижняя силы **20,215 / 10,405 N**,
разность **9,81 N** равна mg. Это установившееся смещение, не недостаток силы
или продолжающийся переход. На промежуточных hold-целях ошибки больше, чем
на train-hold −60/0/+60 mm. Проверка не устанавливает причинную роль редкой
сетки целей: это гипотеза для отдельной абляции. Validation-hold только на 0
не проверяет постоянное удержание других высот. Потеря сырой position reward
при ошибке 5 mm **0,003314**, но это не доказательство, что effort делает
такое смещение оптимальным. Новые обучения не запускались.

Повтор отчётного скрипта exit 0; таблица равновесий добавлена в
[vertical-architecture-ppo.md](vertical-architecture-ppo.md).

## Архитектура и optimizers собственного PPO — 2026-11-07

Опыт начат 2026-11-06, завершён 2026-11-07. Отдельные таблицы для активации,
глубины, optimizer и их комбинации, кривые и ограничения:
[vertical-architecture-ppo.md](vertical-architecture-ppo.md).
Это нативный PPO-позиционер на механике 4, не MuscleMimic imitation:
50 Hz control, 1 kHz физика, независимое упругое сухожилие, FIFO 40 ms,
activation dynamics 15/50 ms. Награда, входы и Beta-команды не менялись.

Фактические команды обучения (первые шесть выполнялись параллельно):

```bash
taskset -c 0 .venv/bin/python3 -m pytest -q tests/test_vertical_architecture.py
taskset -c 2 .venv/bin/python3 -m myo.train_vertical_architecture --trial control --steps 131072 --eval-every 8192 --defer-test
taskset -c 3 .venv/bin/python3 -m myo.train_vertical_architecture --trial silu --steps 131072 --eval-every 8192 --defer-test
taskset -c 4 .venv/bin/python3 -m myo.train_vertical_architecture --trial deep --steps 131072 --eval-every 8192 --defer-test
taskset -c 5 .venv/bin/python3 -m myo.train_vertical_architecture --trial radam --steps 131072 --eval-every 8192 --defer-test
taskset -c 6 .venv/bin/python3 -m myo.train_vertical_architecture --trial rmsprop --steps 131072 --eval-every 8192 --defer-test
taskset -c 7 .venv/bin/python3 -m myo.train_vertical_architecture --trial muon --steps 131072 --eval-every 8192 --defer-test
taskset -c 2 .venv/bin/python3 scripts/train_vertical_combined.py
taskset -c 0,1 .venv/bin/python3 -m pytest -q
taskset -c 0 .venv/bin/python3 scripts/benchmark_vertical_native_optimizers.py
taskset -c 0 .venv/bin/python3 scripts/evaluate_vertical_architecture.py --include-combined
taskset -c 0 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_architecture.py
taskset -c 1 .venv/bin/python3 -m myo.vertical_control --controller runs/vertical_architecture/muon/best.zip --seconds 12 --targets .06 -.06 0 --hold-seconds 4
.venv/bin/python3 -m py_compile src/myo/optimizer_muon.py src/myo/train_vertical_architecture.py scripts/train_vertical_combined.py scripts/evaluate_vertical_architecture.py scripts/report_vertical_architecture.py scripts/benchmark_vertical_native_optimizers.py tests/test_vertical_architecture.py
git diff --check
```

Все команды exit 0. Targeted pytest: **6 passed**, **2,50 s**.
Полный pytest с разрешённым существующим loopback UDP: **149 passed**,
шесть прежних предупреждений, **60,59 s**. В этой серии нового sandbox-failure
нет: полный набор сразу запущен вне sandbox по ранее установленному ограничению
локального UDP. Для всех шести конфигураций проверены PPO update, перенос
архитектуры и optimizer moments, а также совпадение следующего обновления после
загрузки при одинаковых градиентах/LR. Последнее защищает смешанный Muon/Adam
от потери связи внутренних optimizer с восстановленными группами и состояниями.

Шесть однофакторных опытов и одна комбинация: **131 072 transitions на опыт**,
**917 504 всего**, seed=0, с нуля. Сравниваются 2×128 Tanh Adam; SiLU;
4×128 Tanh; RAdam; RMSprop; PyTorch Muon+Adam fallback. Одинаковые исходные
weights всех пяти неглубоких сетей подтверждены SHA256. У deep и combined
тоже одинаковые исходные weights, но SiLU меняет вычисление активаций.
Контроль содержит **37 253**, глубокие сети — **103 301** параметр.
Общие PPO параметры/версии/physical contract совпадают; LayerNorm не добавлен.

Для каждого опыта выполнено ровно 128 rollout по 1024 transitions, без остановки
по плато. Validation каждые 8192. Из-за target KL=0,03 реальное число minibatch
optimizer updates различается; оно сохранено отдельно, не подменяется числом
эпох SB3. LR=0,0003 общий, отдельного подбора под optimizer здесь не было.
Комбинация 4×128 SiLU RMSprop выбрана только после завершения независимых
SiLU/deep/RMSprop и их выигрыша по validation над контролем. Основания выбора
сохранены до обучения в `combination_protocol.json`. Все семь выборов best
зафиксированы до первых test-прогонов в `frozen_selection.json`.

| Опыт | Best validation steady, mm; pass | Test best steady, mm; pass | Test full, mm | Test last steady, mm; pass |
| --- | --- | --- | ---: | --- |
| control | 3.71; 4/5 | 3.99; 4/5 | 8.50 | 3.99; 4/5 |
| silu | 2.10; 5/5 | 4.27; 3/5 | 8.58 | 8.82; 1/5 |
| deep | 3.13; 5/5 | 2.92; 4/5 | 7.54 | 2.65; 4/5 |
| radam | 10.88; 1/5 | 8.61; 2/5 | 12.51 | 8.61; 2/5 |
| rmsprop | 2.45; 5/5 | 5.18; 4/5 | 10.05 | 7.24; 2/5 |
| muon | 1.81; 5/5 | 2.44; 4/5 | 7.76 | 2.44; 4/5 |
| combined | 1.94; 5/5 | 2.52; 4/5 | 7.95 | 5.06; 3/5 |

Steady — средняя RMSE последней секунды по пяти сценариям; full — вся
четырёхсекундная траектория. Приёмка: |position error|≤5 mm и |velocity|≤0,03 m/s
не менее 90% последней секунды, без physical failure. У всех best test-моделей
в этом опыте физические срывы отсутствовали. Полные траектории и покейсные
результаты сохранены; средние не подменяют строгую приёмку. Ни одна модель
не прошла 5/5 test. Единственная проблема Muon/deep/combined — hold −30 mm
со смещением **5,21 / 5,39 / 5,32 mm** соответственно. У SiLU/RMSprop меньше
ошибка удержаний, но хуже перенос на новые цели движения. Вмешательства
в состояние физики или учительских возбуждений не было.

Muon best совпал с последним checkpoint: фиксированный бюджет не доказывает
плато. SiLU/RMSprop/combined ухудшились после лучших checkpoints. Увеличение
глубины одновременно увеличивает ёмкость; опыт не отделяет этот эффект от
глубины при одинаковом числе параметров. Все результаты — один seed и один LR.

Независимый аудит: **21** строгая загрузка initial/best/last, **35** точных native
replay test-траекторий по записанным возбуждениям, повтор validation и проверка
best selection. Проверены равенство native q/v/time, physical/action/source
contracts и optimizer step counters. Test выполнен для best и last после
окончания отбора. Отчёт: `runs/vertical_architecture/independent_evaluation.json`.

Отдельный kernel benchmark: 10 прогревочных steps и 30 чередующихся замеров
на одном CPU thread, одинаковые начальные параметры и синтетические gradients;
без forward/backprop, clipping и физики. Median optimizer.step:
Adam **0,799 ms**, RAdam **1,251 ms**, RMSprop **0,563 ms**, Muon **71,693 ms**.
Muon использует PyTorch bfloat16 NS; это не проверенная численная копия Optax.
Дополнительный inline Python с `torch.utils.benchmark.Timer(...).blocked_autorange`
на том же CPU измерил `128×128 @ transpose`: float32 **0,121 ms**, bfloat16
**1,008 ms**, отношение **8,31**. PyTorch сообщает capability AVX2. Этот замер
включён также в скрипт для воспроизведения. Это вклад dtype/backend, не доказанное
ускорение полного Muon при замене NS на float32: такой controller не обучался.
Wall time обучения не является чистым kernel benchmark: опыты работали
параллельно и имели разное число optimizer steps из-за target KL.

Headless demo Muon через публичный CLI закончил **12 s** без physical failure;
общая RMSE **14,25 mm** включает переходы между +60/−60/0 mm и не равна
steady RMSE. Результат сохранён в `headless_demo.json`. Новое GUI не проверялось.
PNG/SVG экспортированы и просмотрены. Веса и rollout остаются в ignored
`runs/vertical_architecture`; production defaults и прежние checkpoints не менялись.

## Adam против Muon на MuscleMimic — 2026-11-06

Протокол, таблицы, test checkpoint comparison и графики:
[vertical-mimic-optimizers.md](vertical-mimic-optimizers.md).
Меняется только optimizer на механике 4: Adam (upstream AdamW с decay=0,
eps=1e−5) вместо Muon. Сохраняются LR=0,0004, сеть 4×256, seed=0, reward,
нормализация, GAE, native-физика, 128 сред, 20 шагов, 32 minibatch и одна эпоха.
128 PPO-итераций = 327 680 transitions = 4096 optimizer steps.
Побитово проверены одинаковые исходные params/run_stats; initial validation,
общие training settings, physical contract и версии библиотек совпадают.

Фактические команды:

```bash
taskset -c 0,1 .venv/bin/python3 -m pytest -q tests/test_vertical_mimic.py
.venv/bin/python3 -m myo.train_vertical_mimic --variant 4 --optimizer adam --output-dir runs/vertical_mimic_adam/variant_4 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --seed 0 --cpu-threads 2
taskset -c 4,5 .venv/bin/python3 -m pytest -q
taskset -c 4,5 .venv/bin/python3 scripts/evaluate_vertical_mimic.py --root runs/vertical_mimic_adam --variants 4 --checkpoint-progress
.venv/bin/python3 scripts/benchmark_vertical_mimic_optimizers.py
taskset -c 0,1 env PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_mimic_optimizers.py
.venv/bin/python3 -m py_compile src/myo/train_vertical_mimic.py scripts/benchmark_vertical_mimic_optimizers.py scripts/report_vertical_mimic_optimizers.py tests/test_vertical_mimic.py
git diff --check
```

Targeted pytest: **5 passed**, 11,11 s. Полный pytest: **143 passed**,
шесть прежних warnings, 56,14 s. Первый полный запуск внутри sandbox:
142 passed и один failure из-за запрета существующего loopback UDP-сокета;
повтор вне sandbox прошёл. Проверяется перенос обоих разных optimizer states,
а для Muon — совместимость с точно закреплённым прежним trainer hash.
Неизвестные hash и несовместимые physical/source/weight contracts не разрешаются.

Обучение Adam завершилось за **393.74 s**. Лучший validation
checkpoint — iteration 48, q RMSE **30,91 mm**; last 128 — **48,67 mm**.
Test best: **29,78 mm**, **0,0639 m/s**, completion **5/5**, strict **0/5**.
Для прежнего Muon при том же бюджете: best/last validation **18,16 mm**,
test **20,62 mm**, **0,0522 m/s**, completion **5/5**, strict **0/5**.
Adam точнее в отложенном статическом hold (13,92 против 22,80 mm),
Muon — на четырёх moving clips. Один seed и один LR не доказывают
превосходства optimizer в общем случае.

По вопросу пользователя после обучения дополнительно оценены initial и last
на test: **94,24 → 53,79 mm**; validation-best 48 даёт **29,78 mm**.
Таким образом, есть обучение относительно старта и деградация после лучшего
checkpoint. Это post-hoc диагностика трёх checkpoints, не test-based selection.
Команда исполняла `load_checkpoint` и `evaluate_mimic(..., TEST_MOTIONS)`
для initial/last; затем тот же путь повторён через `--checkpoint-progress`.
Отчёты `initial_test.json`, `last_test.json`, `test_progress.json`
сохранены рядом с основным `test.json`.

Независимый аудит: **3** строгих загрузки,
**5** точных native replay; test-метрики повторились.
Проверены best selection по validation, direct actions, delivered excitation,
activation и native q/v без подмены механики.

Одинаковый готовый batch (2560 transitions), одна архитектура/инициализация,
шесть чередующихся замеров каждого optimizer после отдельной JAX-компиляции:
медиана полного PPO-update Muon **2.2897 s**,
Adam **0.1961 s**, отношение **11.68**.
Из замера исключены сбор опыта и validation; это полный loss/backprop/update,
не отдельный optimizer kernel. Параллельный native-аудит работал на других
CPU cores; частоты/тепловой режим не фиксировались. Отношение wall time старого
и нового обучения не является чистой оценкой optimizer: старые четыре варианта
обучались одновременно. Все сырые времена сохранены в `update_benchmark.json`.

Веса/траектории/PNG/SVG остаются в ignored `runs/vertical_mimic_adam`.
Windows/GPU и новое GUI не проверялись; изменение касается headless PPO-опыта.

## Перенос MuscleMimic на вертикальный стенд — 2026-11-06

Протокол, различия с исходной конфигурацией, таблицы и графики —
[vertical-musclemimic.md](vertical-musclemimic.md).
Исполняются оригинальные JAX `networks.py`, `optimizer.py`, `loss.py` и
`rollout_buffer.py` из commit `47b653db2bce25de834360d2ee6b2dd88142bd78`.
Публичные исходники и LICENSE подготовлены в игнорируемом
`data/musclemimic_methodology`, checksums закреплены в
`configs/vertical_mimic_sources.json`. Чужих weights, моделей и motion capture нет.

Фактические команды (четыре variant-команды выполнялись параллельно):

```bash
uv pip install --python .venv/bin/python3 'jax==0.7.2' 'flax==0.12.0' 'optax==0.2.6' 'distrax==0.1.7'
taskset -c 0,1 .venv/bin/python3 -m pytest -q
taskset -c 2,3 .venv/bin/python3 -u -m myo.train_vertical_mimic --variant 1 --output-dir runs/vertical_mimic/variant_1 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --cpu-threads 2
taskset -c 4,5 .venv/bin/python3 -u -m myo.train_vertical_mimic --variant 2 --output-dir runs/vertical_mimic/variant_2 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --cpu-threads 2
taskset -c 6,7 .venv/bin/python3 -u -m myo.train_vertical_mimic --variant 3 --output-dir runs/vertical_mimic/variant_3 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --cpu-threads 2
taskset -c 8,9 .venv/bin/python3 -u -m myo.train_vertical_mimic --variant 4 --output-dir runs/vertical_mimic/variant_4 --num-envs 128 --updates 128 --hidden 256 256 256 256 --eval-every 16 --cpu-threads 2
taskset -c 0,1 .venv/bin/python3 -u scripts/evaluate_vertical_mimic.py --variants 1 --output runs/vertical_mimic/independent_1.json
taskset -c 2,3 .venv/bin/python3 -u scripts/evaluate_vertical_mimic.py --variants 2 --output runs/vertical_mimic/independent_2.json
taskset -c 4,5 .venv/bin/python3 -u scripts/evaluate_vertical_mimic.py --variants 3 --output runs/vertical_mimic/independent_3.json
taskset -c 0,1 .venv/bin/python3 -u scripts/evaluate_vertical_mimic.py --variants 4 --output runs/vertical_mimic/independent_4.json
taskset -c 0,1 .venv/bin/python3 scripts/demo_vertical_mimic.py --controller runs/vertical_mimic/variant_1/best.msgpack
taskset -c 2,3 .venv/bin/python3 scripts/demo_vertical_mimic.py --controller runs/vertical_mimic/variant_4/best.msgpack
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_mimic.py
git diff --check
```

Все финальные команды exit 0. Полный pytest вне sandbox для существующего
loopback UDP-теста: **142 passed**, шесть предупреждений Gymnasium/SB3,
**95,13 s**. В первом sandbox-прогоне UDP-сокет был запрещён: 140 passed и один
такой failure до добавления reward-parity регрессии. Вне sandbox набор прошёл.
Проверены reference-reset без teacher activation, preview и конец клипа,
прямой Gaussian→excitation mapping, native transport 40 ms, границы GAE,
PPO-update, shape двух actions, сериализация и строгая загрузка checkpoint.
Отдельная регрессия исполняет арифметику исходного `MimicReward` через AST:
покомпонентное xyz-среднее, включая нулевые координаты, совпадает с адаптером.

Основной опыт: **327 680 transitions на вариант**, суммарно **1 310 720**,
seed=0, CPU, четыре скрытых слоя 256 вместо 1024 у закреплённого source-config.
Полный source-размер доступен через CLI; замер с 32 средами дал 136,65/140,90 s
на первые два updates у 4×1024 против 2,93/2,74 s после компиляции у 4×256.
Опубликованный 16-слойный checkpoint, Warp, 8192 среды и миллиардный бюджет
не воспроизведены. Четыре основные policy обучены с нуля; чужих возбуждений,
predictor и градиента через физику нет. Частота controller 100 Hz, physics 1 kHz.

Итоговые test mean position RMSE: **11,58 / 10,75 / 18,97 / 20,62 mm**.
Все четыре модели закончили **5/5** клипов по исходному широкому порогу 25 cm,
но строгую приёмку (полный клип, q RMSE ≤10 mm и v RMSE ≤0,05 m/s)
прошли только **2/5, 2/5, 1/5, 0/5**. Новое статическое удержание +20 mm
не прошло ни у одной. При stochastic actions строгих успехов 0/5 у всех;
демо использует средние выходы policy. Это частично выученное слежение,
не подтверждение произвольного управления ускорением или готового D1.
Выполнимость высокой точности на механике 1 отдельно показывает диагностический
reference-контроллер: **5/5**, mean q RMSE **0,40 mm**. Он не обучает PPO.

Четыре независимых отчёта сведены в `runs/vertical_mimic/independent_evaluation.json`
с hashes частей: **12** строгих загрузок initial/best/last и **20** точных native
replay по записанным excitations, включая delivered/activation, q/v и время.
Повторены test-метрики и проверен отбор best исключительно по validation.
Main-trial summaries/versions/source snapshots — в `runs/vertical_mimic`;
checkpoints и данные остаются ignored. Прямого количественного сравнения с
прежней acceleration-задачей как однофакторной абляцией нет.

Предварительные сбои scalar shape и NumPy JSON-типов исправлены и покрыты
регрессиями. Отдельный pilot с квадратом нормы вместо xyz mean остановлен
до test: 46/27/26/13 полных updates, **286 720** завершённых transitions,
архив `runs/vertical_mimic_site_mean_pilot`; в итоговые веса он не переносился.
Его стоимость, начальные smoke/benchmarks не входят в основной бюджет выше.

Headless demo: оба закончились без физического срыва за **6,20 s**;
q RMSE первого test-клипа **9,15 mm** у варианта 1 и **20,43 mm** у варианта 4.
PNG/SVG сравнений сохранены в `runs/vertical_mimic`. Новое GUI и Windows/GPU
в этом опыте не проверены. Протокол работает локально без cloud tracking.

## Задания ускорения через 40 ms — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_scheduled.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/run_vertical_scheduled.py > runs/vertical_scheduled_ppo.log 2>&1
.venv/bin/python3 scripts/evaluate_vertical_scheduled.py > runs/vertical_scheduled_ppo_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_scheduled.py
.venv/bin/python3 scripts/demo_vertical_scheduled.py --controller runs/vertical_scheduled_ppo/variant_4/best.zip > runs/vertical_scheduled_ppo_demo.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_scheduled.py src/myo/train_vertical_scheduled.py scripts/run_vertical_scheduled.py scripts/evaluate_vertical_scheduled.py scripts/report_vertical_scheduled.py scripts/demo_vertical_scheduled.py tests/test_vertical_scheduled.py
git diff --check
git check-ignore runs/vertical_scheduled_ppo/summary.json runs/vertical_scheduled_ppo/variant_4/best.zip
```

Финальные команды exit 0. Первые три проверки — 3 passed, 4,98 s;
после регрессии отбора — **4 passed**, **3,85 s**. Финальный полный набор
вне sandbox для существующего loopback UDP-теста — **138 passed**, шесть
предупреждений Gymnasium/SB3, **40,71 s**. Проверены отдельная issued/due FIFO,
оценка задания на правильном интервале, отсутствие невыданного будущего во
входе, native-моторная задержка/активация, опустошение очереди перед truncation,
неуспех goal-blind удержания, PPO-update и несовместимость со старым task.

Сеть теперь получает прямые ускорения, без цели положения и PD-эталона:
команда из t относится к среднему ускорению t+40…t+60 ms, reward вычисляется
в t+60 ms. Во входе три уже выданных задания на текущий интервал и через
20/40 ms; итого **7/9/13/15** признаков. Цель не вычисляется из будущего
симулированного состояния. Reward: Gaussian ошибки среднего ускорения с
масштабом 0,5 m/s², исходные малые effort/change и failure; бонуса за
нулевую скорость нет. Физика, груз 1 kg и активации прежние.

Семь фиксированных train-профилей, пять validation и пять test, без перебора
сидов. Знакочередующиеся команды A=0,5…1 m/s² с базовой лобой 100–200 ms,
два сбалансированных цикла и два шага для завершения последних заданий.
Профиль успешен при RMSE≤0,25 m/s² и ≥80% интервалов в допуске 0,35 m/s²,
без физического падения. Все переходы команд входят в метрику. Максимальный
бюджет 131072 на механику, остановка также по плато/повторной готовности.

В первоначальном запуске выявлен дефект отбора: один нулевой успех с RMSE
0,414 скрывал улучшение движений до RMSE 0,399 без порогового успеха.
Отбор/остановка исправлены: failures, полная готовность, mean RMSE,
passed только при равенстве. Критерий изменён до test обученных PPO. Первый запуск
прерван SIGINT, exit 130; **376832** выполненных шагов и точные исходники
сохранены в `runs/vertical_scheduled_threshold_selection/`, PPO test не вычислялся.
Ветки 1/4 повторены. У веток 2/3 passed всегда оставался нулём, поэтому
порядок и момент остановки не изменились; их **196608** шагов переиспользованы
с исходными metadata и hash trainer из архива, без переписывания происхождения.

Итоговые четыре trial содержат **401408** переходов среды, из них **204800**
выполнены в финальном запуске. С учётом первого запуска — **581632** реально
выполненных обучающих перехода. Wall time финального запуска **460,97 s**;
CPU, до четырёх процессов по одному torch-потоку, seed 0. Все четыре остановлены
по плато. Best: **32768/73728/24576/81920**, всего шагов в trial:
**73728/122880/73728/131072**. Не менялись сеть 128×128 Tanh, Beta-excitations
и исходные hyperparameters PPO; предиктора и teacher actions нет.

Test PPO: **0/5, 0/5, 0/5, 1/5**, mean acceleration RMSE
**0,671 / 0,697 / 1,027 / 0,436 m/s²**, физических падений нет.
Успешных ненулевых test-профилей **0/16**; прошёл только нулевой профиль полной
механики. При этом её коэффициент cov(actual,due)/var(due) **0,674** —
частичная реакция на команды есть, но точное исполнение не освоено.
Постоянное удержание даёт **1/5** во всех механиках, ошибки
**0,537/0,541/0,551/0,548 m/s²**. Простая силовая инверсия:
**5/5, 5/5, 1/5, 1/5**, **0,083/0,123/0,322/0,379 m/s²**.
Это диагностические baseline, не обучающие метки; инверсия не моделирует
точно будущие активацию/compliance и не устанавливает оптимум механик 3/4.

Силовые baseline на test-сценариях предварительно проверялись для оценки
выполнимости. `summary.json`: status `complete`, выбор всех четырёх best
зафиксирован до вычисления test обученных PPO.
`independent_evaluation.json`: status `passed`, **12** строгих initial/best/last
загрузок, повторены отбор, initial/last validation, train/validation/test,
native replay и исходные источники переиспользованных веток. **20** test-траекторий
проверены независимо по выданным/действующим заданиям, Δv/Δt, длительности
и точному совпадению native q/v/time. Общие префиксы повторного/первого запуска
совпали точно по physical validation/PPO logs/rollout audits:
**65536/122880/73728/114688** шагов. В rollout audit нет команд вне [0,1].

Headless demo полной механики прошло весь test-профиль **1,44 s**, без падения,
RMSE **0,412 m/s²**, без автоматического повторного reset. Новый GUI не запускался.
Два графика PNG/SVG экспортированы и просмотрены. Протокол и таблицы — в
[vertical-scheduled-ppo.md](vertical-scheduled-ppo.md). Старые физика, predictor
и checkpoints не менялись; новая задача не является чистой абляцией одного
тайминга относительно прежнего PD-опыта. Один seed ограничивает выводы.
Сгенерированные веса и отчёты остаются ignored; внешних сервисов/новых assets нет.

## PPO с наградой за ускорения — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_acceleration.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_vertical_acceleration --variant 4 --objective position --max-steps 8192 --min-steps 8192 --output-dir runs/vertical_acceleration_control_preflight > runs/vertical_acceleration_control_preflight.log 2>&1
.venv/bin/python3 scripts/run_vertical_acceleration.py > runs/vertical_acceleration_ppo.log 2>&1
.venv/bin/python3 scripts/evaluate_vertical_acceleration.py > runs/vertical_acceleration_ppo_evaluation.log 2>&1
.venv/bin/python3 scripts/audit_vertical_acceleration_reward.py > runs/vertical_acceleration_reward_audit.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_acceleration.py
.venv/bin/python3 scripts/demo_vertical_acceleration.py --controller runs/vertical_acceleration_ppo/variant_4/best.zip --seconds 12 > runs/vertical_acceleration_ppo_demo.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_acceleration.py src/myo/train_vertical_acceleration.py scripts/run_vertical_acceleration.py scripts/evaluate_vertical_acceleration.py scripts/audit_vertical_acceleration_reward.py scripts/report_vertical_acceleration.py scripts/demo_vertical_acceleration.py tests/test_vertical_acceleration.py
git diff --check
git check-ignore runs/vertical_acceleration_ppo/summary.json runs/vertical_acceleration_ppo/variant_4/best.zip
```

Команды exit 0. Новые регрессии — **3 passed**, **1,90 s**. Полный набор
вне sandbox (существующий loopback UDP-тест) — **134 passed**, четыре прежних
предупреждения Gymnasium/SB3, **34,23 s**. Проверены знак и среднее ускорение,
PD-эталон из состояния до перехода, неизменный native-переход, сохранение
транспортной задержки и постепенной активации, PPO-update и отказ переносить
checkpoint в среду с позиционной наградой. Новая награда заменяет только
позиционное слагаемое; скорость, effort, изменение команды и failure сохранены.

Эталон `a_ref = 28*(target-q_before)-9*v_before`, реальное ускорение
`(v_after-v_before)/elapsed_time`, масштаб 2,24 m/s². PD-часть heuristic без
preview служит инженерным заданием ускорения. Сеть получает прежние состояние
и цель положения. Модели динамики, градиента через физику и regression loss нет:
actor/critic обучаются настоящим PPO/GAE. Обновление reward не делает действие
мгновенным; первые 40 ms у механик 3/4 по-прежнему независимы от новой команды.

Четыре policy с нуля, seed 0, actor/critic 128×128 Tanh и исходные hyperparameters.
До обучения тензоры каждой точно совпали с исходным initial checkpoint.
Дополнительный контрольный запуск **8192 шагов** с позиционной наградой точно
повторил первый блок исходной механики 4: физические метрики, PPO losses и
восемь rollout audits. Контрольные результаты взяты из `runs/vertical_ppo/`,
его hash закреплён. Результаты дообучения из sweep сюда не подмешаны.

Основная серия — **475136 переходов среды по 20 ms**, **475,68 s** wall time,
четыре локальных процесса по одному torch-потоку. Механики 1/2/3 дошли до
предела **131072**; их плато не установлено. Полная механика 4 остановилась
после **81920** по шести проверкам без существенного улучшения. Best на шагах
**131072 / 131072 / 122880 / 32768**, все выбраны по position-validation
до открытия test, не по ошибке ускорения.

Test: по **1/5** успехов у всех четырёх; mean last-second RMSE
**9,315 / 19,485 / 22,891 / 16,467 mm**. Исходный position-PPO:
**5/5, 5/5, 2/5, 3/5**, **0,359 / 2,887 / 6,256 / 4,213 mm**.
Новая схема хуже в этом запуске; это не утверждение о невозможности PPO
обучаться по ускорению вообще. Выбранные модели прошли test без физических
падений, но точное управление не освоили. Непрерывный headless-загрузчик полной
механики прошёл 12 s с +80/−80/0 mm без reset/падения; полный RMSE с переходами
**34,794 mm**. GUI этого нового загрузчика не запускался.

`summary.json`: status `complete`. `independent_evaluation.json`: status
`passed`, **20** строгих загрузок новых/контрольных checkpoint. Повторены
initial/best/last, initial weights, выбор best, last validation,
validation/test/switches обеих схем, источник и контрольный префикс.
В rollout audit нет команд за [0,1].

`reward_audit.json`: status `passed`. Команды **40** детерминированных test-эпизодов
перепроиграны в native-среде с новой наградой, время/q/v совпали точно.
Выполнены ещё **40** test-эпизодов со стохастическими действиями, fixed seed 0,
без обучения и физических падений. Полный acceleration RMSE у новых моделей
меньше, но steady acceleration RMSE хуже. Средняя новая raw-награда при
детерминированных командах выше у исходных policy, при stochastic seed 0 —
у новых. Например, механика 4: deterministic **0,9787 → 0,9321**,
stochastic **0,6480 → 0,7379**. Последние обучающие распределения заметно
сузились, средняя нижняя команда приблизилась к нулю. Это основание проверить
влияние шума на поиск, а не доказательство единственной причины неудачи.
Один seed и разные посещаемые состояния ограничивают вывод.

Два графика PNG/SVG экспортированы и просмотрены. Формулы, таблицы и разбор —
в [vertical-acceleration-ppo.md](vertical-acceleration-ppo.md). Источники прежней
физики, predictor и policy не менялись; веса/журналы остаются ignored.

## Однофакторный подбор PPO на вертикальном стенде — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_sweep.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/run_vertical_sweep.py > runs/vertical_ppo_sweep.log 2>&1
.venv/bin/python3 scripts/evaluate_vertical_sweep.py > runs/vertical_ppo_sweep_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/report_vertical_sweep.py --output docs/vertical-ppo-sweep.md
.venv/bin/python3 scripts/demo_vertical_sweep.py --controller runs/vertical_ppo_sweep/variant_4/control/best.zip --seconds 12 > runs/vertical_ppo_sweep_demo.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_sweep_env.py src/myo/train_vertical_sweep.py scripts/run_vertical_sweep.py scripts/evaluate_vertical_sweep.py scripts/report_vertical_sweep.py scripts/demo_vertical_sweep.py tests/test_vertical_sweep.py
git diff --check
git check-ignore runs/vertical_ppo_sweep/summary.json runs/vertical_ppo_sweep/variant_4/control/best.zip
```

Команды exit 0. Три новые регрессии — **3 passed**, 2,03 s; полный набор
вне sandbox для существующего loopback UDP-теста — **131 passed**, четыре
предупреждения Gymnasium/SB3, **31,61 s**. Проверяются независимость reward
от физического перехода, отсутствие мутации общего reward, сохранение весов
и моментов Adam при смене параметров, действительная смена buffer gamma/lambda,
размера rollout и schedules, фактические updates и строгий перенос checkpoint.
В матрице каждое изменение относится ровно к одному фактору.

Завершены **48 ветвей**: 16 режимов, включая продолженный контроль, × механики
2/3/4. По **32768 новых переходов среды по 20 ms**; всего **1 572 864**,
**109 198** шагов Adam, wall time оркестратора **2066,48 s**. Факторы проходят
последовательно; три независимые механики выполняются до трёх локальных
процессов, каждый с одним torch-потоком. Исходная механика и predictor не
менялись. Во всех ветвях своей механики один best-родитель, его Adam и seed 0,
свежий reset и одинаковое начало цикла девяти train-задач. Ранней остановки нет.
Это локальные продолжения, не сравнение с нуля и не комбинация улучшений.
При изменении gamma/GAE/reward critic адаптируется из исходного режима.

Лучшие по validation изменения — ширина позиционной награды 20 mm для механик
2/3 и clipping 0,1 для механики 4. Их test RMSE последней секунды —
**1,231 / 3,741 / 2,855 mm**, у продолженного контроля —
**2,075 / 4,535 / 4,473 mm**. Число успешных test-случаев этих ветвей и
контроля одинаково: **5/5, 3/5, 3/5**. Некоторые другие настройки полной
механики дают 4/5 test; ни одна не дала всех 5/5 validation и test.
У механик 3/4 оставшиеся непройденные test-цели выбранных ветвей — ±30 mm,
ошибки 5,36–5,92 mm при допуске 5 mm. Все выбранные checkpoint прошли
validation/test без физических падений. Best механик 2/3 найден на конце
бюджета, поэтому плато для них не установлено. Один seed и фиксированный
набор задач не устанавливают статистический оптимум гиперпараметров.

`runs/vertical_ppo_sweep/summary.json`: status `complete`. Выбор всех весов
зафиксирован **до первого test**. Независимый отчёт
`independent_evaluation.json`: status `passed`, строго загружены **96**
best/last checkpoint и три исходных родителя. Повторены validation для обоих
снимков, test/switches для best, выбор best из истории, параметры PPO/буфера,
счётчики переходов/Adam и hash весов. В сохранённом аудите нет команд за [0,1].
Для сравнения exploration STD сохранены одинаковые причинные probe-наблюдения
родительской policy. Контроль механик 2/3 точно повторил значения history/audit
последовательного preflight; архив `vertical_ppo_sweep_sequential_preflight`
в итоговые 48 ветвей не включён.

Новый загрузчик расширенного контракта прошёл headless 12 s полной механики
с целями +80/−80/0 mm без reset и падения; RMSE с переходами **17,971 mm**.
Это другая метрика, чем установившаяся ошибка таблиц. В этом опыте новый GUI
не запускался. Три графика PNG/SVG экспортированы и просмотрены; десять
таблиц, протокол, actual updates, best/last и ограничения — в
[vertical-ppo-sweep.md](vertical-ppo-sweep.md). Все веса/журналы остаются ignored;
исходные checkpoint сохранены. Новых assets, облачных запусков и сервисов нет.

## Прямой PPO на вертикальном стенде — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_control.py
.venv/bin/python3 -m myo.train_vertical_ppo > runs/vertical_ppo.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/evaluate_vertical_ppo.py > runs/vertical_ppo_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_vertical_ppo.py
.venv/bin/python3 -m myo.vertical_control --controller runs/vertical_ppo/variant_4/best.zip --seconds 12 > runs/vertical_ppo_demo.log 2>&1
.venv/bin/python3 -X faulthandler -m myo.vertical_control --controller runs/vertical_ppo/variant_4/best.zip --view --seconds 0.3 > runs/vertical_ppo_viewer.log 2>&1
.venv/bin/python3 -m py_compile src/myo/vertical_control.py src/myo/train_vertical_ppo.py scripts/evaluate_vertical_ppo.py scripts/plot_vertical_ppo.py tests/test_vertical_control.py
git diff --check
```

Рабочие команды exit 0. Три новых регрессии — **3 passed**, 4,39 s;
финальный полный набор вне sandbox (нужен существующему UDP-тесту) —
**128 passed**, четыре предупреждения Gymnasium/SB3, **36,17 s**.
Проверяются точное совпадение native-переходов с обёрткой, независимая
задержка/активация, смена цели без reset, отказ считать удержание без цели
или раннее падение успехом, PPO-update, сериализация отчёта и перенос
checkpoint с отказом при другой механике. Ошибки пустых reset options и
float32 в JSON были исправлены на подготовке до рабочего обучения.

Исходная физика вертикального стенда и предиктора не менялась. Четыре policy
с нуля: actor/critic 128×128 Tanh, прямые Beta-excitations, PPO по награде
за положение/скорость и малым затратам. Предиктора и размеченных действий
эвристики нет. Seed 0, локальный CPU, один torch-поток. Девять фиксированных
train-эпизодов по 4 s, пять validation и пять test, отдельная проверка
смены команд. Все параметры и reward сохранены в metadata и
[vertical-ppo.md](vertical-ppo.md).

Завершено **311 296** переходов за **706,69 s**, status `complete` в
`runs/vertical_ppo/summary.json`. Механики 1/2: 32768/65536 шагов,
остановка после повторных 5/5 validation. Механики 3/4: 98304/114688,
остановка по плато, лучшие validation 3/5 и 4/5.

У выбранных моделей test пройден **5/5, 5/5, 2/5, 3/5**, средний RMSE
последней секунды **0,359 / 2,887 / 6,256 / 4,213 mm**. Это средние
по случаям, не замена требования прохождения каждого случая. Падений у
выбранных моделей на validation/test нет. Известные train-случаи:
**9/9, 9/9, 8/9, 6/9**. Полное освоение delayed-вариантов не установлено.

Независимая оценка `independent_evaluation.json`, status `passed`:
загружены **12** initial/best/last checkpoint, проверены hash/контракты,
выбор весов по падениям/успехам/ошибке, повторены validation/test/switches.
В PPO buffers не было команд вне [0,1]. Все четыре непрерывных 12-секундных
прогона через учебный time limit дошли до конца без падения. При увеличении
постоянного удержания validation с 4 до 12 s результаты 5/5, 5/5, 3/5, 4/5
и ошибки практически не меняются: у delayed-policy устойчивое смещение,
не только недостаточное время достижения. Снимки движения и learning curves
PNG/SVG экспортированы и просмотрены.

Headless CLI полной механики прошёл 12 s с целями +80/−80/0 mm, без
падения, полная position RMSE с переходами **17,906 mm**. Это другая метрика,
чем установившаяся ошибка в таблице выше. Реальный GUI открыт/закрыт за
0,3 s, без segmentation fault, exit 0. Внутри sandbox X11 не открывался;
повтор вне sandbox успешен. После проверки API надписи исправлен enum
`mjGRID_TOPCENTER` на `mjGRID_TOP`. Для уже обученных весов явно проверено
единственное отличие исходника и выполнена совместимость metadata:
`overlay_compatibility.json`, исходник/metadata до правки сохранены,
фактический training source hash не потерян, веса всех 12 файлов неизменны.
После этого повторены строгие загрузки/метрики и полный набор тестов.

Первый незавершённый подготовительный запуск находится отдельно в
`runs/vertical_ppo_setup_incomplete/` и в результаты не включён.
Новых assets и внешних сервисов нет, generated weights остаются ignored.

## Исходный предиктор: бюджет ×10 и меньшие lr — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_tuning.py
.venv/bin/python3 scripts/train_vertical_budget.py > runs/vertical_budget.log 2>&1
.venv/bin/python3 scripts/evaluate_vertical_tuning.py --run runs/vertical_budget > runs/vertical_budget_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_vertical_budget.py
.venv/bin/python3 -m py_compile scripts/train_vertical_budget.py scripts/plot_vertical_budget.py
git diff --check
```

Команды exit 0. Regression контракта/диапазона/задержки — **4 passed**, 1,63 s.
Полный набор повторно не запускался: изменены только скрипты оркестрации,
графиков и документация; runtime физики, наблюдений, сети и сериализации
сохранён. Последний полный набор — **125 passed** при коротком подборе параметров.

Все четыре исходные механики, данные и split сохранены, без истории.
Tanh 128×128, линейный выход, переход 20 ms, BPTT 60 ms. Бюджет каждой
стадии увеличен 1000/2000 → **10 000/20 000 updates**. Проверены lr
0,001 / 0,0003 / 0,0001 / 0,00003. Обучение с начала, те же seed и minibatch;
не заявляется возобновление старого optimizer. **32 checkpoint**, суммарно
**480 000 updates**, **1036,65 s** CPU с двумя torch-потоками. Артефакты —
`runs/vertical_budget/summary.json`, status `complete`.

По validation выбрана пара **0,001 / 0,0003**. Общий итоговый score
**0,86834** против **0,86934** длинного контроля с lr 0,001 — преимущество
меньшего lr всего **0,114%**. Относительно короткого контроля score улучшился
**1,08144 → 0,86834**, на **19,70%**. При неизменном новом родителе BPTT
score за первые 2000 updates **0,94014**, за все 20 000 — **0,86834**.
Лучшие BPTT updates выбранной пары: **0 / 0 / 15500 / 0**; ноль означает
сохранение подготовки, все запланированные updates выполнены.

После фиксации выбора test velocity RMSE на 60 ms —
**0,488 / 0,606 / 0,522 / 0,630 mm/s** против короткого Tanh/linear контроля
**0,695 / 0,854 / 5,999 / 2,795 mm/s**. На 20 ms —
**0,240 / 0,553 / 0,260 / 0,375 mm/s**. Основная часть улучшения получена
и при прежнем lr, за счёт бюджета. Модель остаётся предиктором, не actor.

Независимая проверка `independent_evaluation.json`, status `passed`:
строго загружены **32 checkpoint**, повторены train/validation/test,
train-only нормировки, все решения выбора. Проверен native replay и
Jacobian всех **16** итоговых кандидатов на шести состояниях каждой механики;
до 40 ms производная по новой команде у задержанных вариантов строго нулевая.
У полной механики относительная ошибка Jacobian на 60 ms **0,5247** —
лучше прежних **0,6034**, но всё ещё велика для вывода о пригодности к actor.

Первые 1000 updates всех **16** одношаговых ветвей точно совпали с прежними
журналами: `budget_comparison.json`. Четыре графика PNG/SVG экспортированы
и просмотрены. При lr 0,0001 best механики 3 на последнем BPTT update;
плато не установлено. У механик 2/4 дальнейший BPTT ухудшает validation,
несмотря на снижение train loss. Методика, таблицы и ограничения —
[vertical-budget.md](vertical-budget.md).

## Исходный предиктор: подбор learning rate и активаций — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_tuning.py
.venv/bin/python3 -m myo.train_vertical_tuning > runs/vertical_tuning.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/evaluate_vertical_tuning.py > runs/vertical_tuning_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_vertical_tuning.py
.venv/bin/python3 -m py_compile src/myo/train_vertical_tuning.py scripts/evaluate_vertical_tuning.py scripts/plot_vertical_tuning.py tests/test_vertical_tuning.py
git diff --check
```

Все команды exit 0. Новые случаи **4 passed**; полный набор вне sandbox:
**125 passed**, два прежних предупреждения Gymnasium/SB3, 24,01 s.
Проверены одинаковые линейные начальные веса между активациями, нулевая
производная по новой команде до 40 ms и ненулевая после, сохранение диапазона
и единичной производной Tanh-головы в нуле, перенос и несовместимость checkpoint.

Восстановлены исходные входы минимального стенда без истории: q/v, длины
волокон, активации в механике 4 и дошедшая команда. Четыре прежние механики,
данные и физика не менялись. Нейронный шаг 20 ms; основные горизонты 20/60 ms,
BPTT на трёх переходах. 120/400 ms — дополнительные проверки, не критерий выбора.

Последовательно проверены пять lr каждой стадии, три скрытые активации
и три выходные головы при выбранной скрытой активации. **72 checkpoint**,
199,29 s CPU с двумя torch-потоками, один seed. `runs/vertical_tuning/summary.json`,
status `complete`. По общему validation выбраны lr **0,001 / 0,001**,
**SiLU / Tanh с train-диапазоном**. Test рассчитан после фиксации выбора.
Меньшие lr при этом бюджете общего выигрыша не дали; оптимальность верхней
границы проверенной сетки не установлена.

Независимая проверка — `independent_evaluation.json`, status `passed`:
72 checkpoint, train-only нормировки и выходные границы, все сохранённые
ошибки и решения выбора повторены. Native replay на шести состояниях
каждой механики совпал побитово; измерены Jacobian 36 кандидатов, у задержанных
вариантов влияние текущей команды до 40 ms строго нулевое. Графики PNG/SVG
экспортированы и просмотрены.

У SiLU-linear test velocity RMSE на 60 ms по четырём механикам —
**0,337 / 4,981 / 5,972 / 1,418 mm/s**, у нового Tanh-linear контроля —
**0,695 / 0,854 / 5,999 / 2,795 mm/s**. Общего улучшения нет. Обычный
выход Tanh ограничивает 13–38% отдельных train-каналов полной механики;
масштабированный вариант представляет все train-значения, но не улучшает
test устойчиво. Формальный общий validation winner не рекомендуется
автоматически вместо всех исходных моделей.

У нового Tanh-контроля механик 3/4 выбран update 0 BPTT, несмотря на
уменьшение полной train loss при дальнейших updates. Прежние checkpoints,
обученные с BPTT 120 ms, на test остаются точнее новых в задержанных
механиках. Это не изоляция только горизонта: отличаются также порядок
minibatch и критерий выбора. Сравнение параметров выполнено, но оно не
установило достаточность короткого горизонта или пригодность для actor.
Методика, таблицы, validation-разбор и ограничения — в [vertical-tuning.md](vertical-tuning.md).

## Аудит параметров обучения предиктора — 2026-11-06

```bash
.venv/bin/python3 scripts/audit_tissue_training.py > runs/tissue_training_audit.log 2>&1
.venv/bin/python3 -m py_compile scripts/audit_tissue_training.py
git diff --check
```

Команды exit 0. Результат `runs/tissue_sampling/training_audit.json`, status
`passed`. На копиях выбранных warm-up весов точно воспроизведены норма
градиента и validation score первого исходного BPTT-update всех **12 ветвей**.
Проверены пять learning rate: 0,001 / 0,0003 / 0,0001 / 0,00003 / 0,00001.
Исходные веса, датасет и код обучения не менялись; новых trained checkpoints
нет. Unit-тесты не добавлялись и полный набор повторно не запускался:
изменены только диагностический скрипт и документация, последняя проверка
runtime — 121 passed в следующем разделе.

В полной механике на 1 ms первый update при lr 0,001 повышает loss на всей
train-выборке **0,06210 → 7,38660**, validation score **0,49518 → 2,72564**.
Норма градиента **3,73**, clipping до 10 не действует. С той же начальной
точки и minibatch при lr 0,00003: **0,05045 / 0,48330**. Это локальная
диагностика размера шага, не утверждение об оптимальном постоянном lr.

Измерены вклады групп каналов в loss, насыщение скрытых Tanh на собственной
развёртке, входная коррелированность и native one-step validation на всех
фазах команды. У полной модели 1 ms в первом/втором Tanh насыщено
**16,21% / 5,56%**, у 20 ms — **1,37% / 0,51%**. Доля активаций в общей
validation loss у 20/1 ms — около 44%, но они не входят в критерий выбора.
Выборка warm-up соответствует 53,33 / 13,33 / 2,67 эквивалентным проходам
по окнам при 20/5/1 ms. Все эти наблюдения требуют раздельных проверок причин.
Параметры, таблицы и приоритеты — в [tissue-training-review.md](tissue-training-review.md).

## Частота ощущений 20/5/1 ms при командах раз в 20 ms — 2026-11-06

```bash
.venv/bin/python3 -m pytest -q tests/test_tissue_sampling.py
.venv/bin/python3 -m myo.train_tissue_sampling > runs/tissue_sampling.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/evaluate_tissue_sampling.py > runs/tissue_sampling_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_tissue_sampling.py
.venv/bin/python3 -m py_compile src/myo/train_tissue_sampling.py scripts/evaluate_tissue_sampling.py scripts/plot_tissue_sampling.py tests/test_tissue_sampling.py
git diff --check
```

Две новые проверки: **2 passed**. После исправления выборки фаз warm-up полный
набор вне sandbox: **121 passed**, два прежних предупреждения Gymnasium/SB3,
31,03 s. Первый полный запуск внутри sandbox: 120 passed и один отказ из-за
запрета loopback UDP-сокета; тот же тест отдельно вне sandbox также passed.
Остальные перечисленные команды exit 0. Окружение — Python 3.12.16.

Повторно собраны физические подшаги всех четырёх механик. Команды эвристики
сохраняют период 20 ms, физика — 1 ms, транспорт — 40 ms при его наличии.
Проверены совпадение с исходным движением, причинная история/reset, все фазы
коротких переходов, неизменная очередь и градиент через собственные прогнозы.
Ни глобальная скорость, ни истинные будущие ощущения не подставляются в сеть.

Основной запуск — `runs/tissue_sampling/summary.json`, status `complete`,
**431,31 s** CPU, два torch-потока. Получены 12 прямых моделей на 20 ms
и 12 моделей развёртки до 60 ms; независимый скрипт строго проверил **32
checkpoints**, train-only нормировки, validation/test ошибки, выбор best и
критерий остановки. `independent_evaluation.json`, status `passed`.
Короткий первый запуск прерван из-за выборки warm-up только в фазе границы
команды; основной запуск использует все фазы, черновые числа исключены.

В полной механике прямой test RMSE длины волокна на 20 ms с историей через
20/5/1 ms — **0,05047 / 0,07574 / 0,10776 mm**. После собственной развёртки
и BPTT ошибка волокна на 60 ms — **0,07381 / 0,08235 / 0,22637 mm**.
Уплотнение сырых кадров не дало общего улучшения. Однако причинная оценка
текущей скорости пути по длинам стала точнее: RMSE
**1,24913 / 0,26296 / 0,000867 mm/s**. Native-скорость использовалась только
как эталон этой отдельной диагностики. Значит, более частые измерения
содержат полезную информацию, которую выбранная MLP не использовала для
общего улучшения прогноза.

В шести native-пробах полной механики ошибка производной местных скоростей
40–60 ms по новой команде относительно нулевого отклика —
**0,88399 / 0,72419 / 0,47147**. Короткий переход улучшил эту метрику
при ухудшении траекторий; ни то ни другое не является доказательством
пригодности для обучения actor. Один seed, одинаковый бюджет обновлений,
разная стоимость графа и число параметров первого слоя; достигнутый предел
точности не установлен. Графики PNG/SVG экспортированы и просмотрены.
Полная методика, все четыре механики, сухожилия, baselines и ограничения —
в [tissue-sampling.md](tissue-sampling.md). Контроллер не обучался.

## Качество, плато и размер локального предиктора — 2026-11-05

```bash
.venv/bin/python3 -m pytest -q tests/test_tissue_capacity.py
.venv/bin/python3 -m myo.train_tissue_capacity > runs/tissue_capacity.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/audit_tissue_quality.py > runs/tissue_quality_audit.log 2>&1
.venv/bin/python3 scripts/evaluate_tissue_capacity.py > runs/tissue_capacity_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl .venv/bin/python3 scripts/plot_tissue_capacity.py
.venv/bin/python3 -m py_compile src/myo/train_tissue_capacity.py scripts/audit_tissue_quality.py scripts/evaluate_tissue_capacity.py scripts/plot_tissue_capacity.py tests/test_tissue_capacity.py
git diff --check
```

Новый regression: **1 passed**, все добавленные скрытые слои получают градиент,
сохраняются/восстанавливаются точно; несовместимая архитектура отвергается.
Полный набор в sandbox: **118 passed, 1 failed**, два прежних предупреждения
Gymnasium/SB3. Единственный отказ — запрет создания loopback UDP-сокета;
тот же тест отдельно вне sandbox: **1 passed**. Остальные команды exit 0.

Исходные 12 небольших моделей проверены против удержания длин и постоянных
местных скоростей, затем на native-изменении команд: шесть snapshot на каждую
из четырёх механик, ±0,005 первой команды, шесть шагов по 20 ms. Replay
состояний совпал до float32. `runs/tissue_predictor/quality_audit.json`,
status `complete`. Прогнозы через 120 ms лучше простых baseline, но влияние
команд существенно менее точно: в полной механике у исходной `derivative_loss`
Jacobian RMSE составляет 1,1645 ошибки нулевого Jacobian.

Завершены 12 новых моделей: четыре механики × 128×128 / 512×512 /
512×512×256, фиксированная ветвь `derivative_loss`. 1000 one-step, до 6000
BPTT; остановка при 1600 обновлениях без значимого улучшения validation ≥1%,
не ранее update 2000. Все завершились этим критерием, 612,33 s суммарно
на CPU, одновременно шли проверки/аудит. Small остановки: 3800/3600/3000/4400;
это не предел точности и не прежний фиксированный бюджет.

Независимо проверены **36 checkpoints**, train-only нормировки, все сохранённые
pooled/test ошибки и stop criterion. Small до update 2000 побитово совпала
с прежней ветвью во всех четырёх механиках; native-эталоны совпали точно.
`runs/tissue_capacity/independent_evaluation.json`, status `passed`.

В полной механике deep против продолженной small: test RMSE местных скоростей
на 120 ms 0,10539 → 0,08998; относительная ошибка native Jacobian
0,9891 → 0,7667, но base test MSE 0,034337 → 0,050473.
Все результаты одного seed; общий достаточный размер сети не установлен.
Никакая policy не обучалась. Графики PNG/SVG просмотрены, методика и полные
таблицы — в [tissue-quality-and-capacity.md](tissue-quality-and-capacity.md).

## Локальные ощущения тканей и их производные — 2026-11-05

```bash
.venv/bin/python3 -m pytest -q tests/test_tissue_predictor.py
.venv/bin/python3 -m myo.train_tissue_predictor > runs/tissue_predictor.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/evaluate_tissue_predictor.py
.venv/bin/python3 -m py_compile src/myo/train_tissue_predictor.py scripts/evaluate_tissue_predictor.py tests/test_tissue_predictor.py
git diff --check
```

Новые проверки **3 passed**. Полный набор в sandbox: **117 passed, 1 failed**,
два прежних предупреждения Gymnasium/SB3. Единственный отказ — запрещённое
создание loopback UDP-сокета; тот же тест отдельно вне sandbox: **1 passed**.
Другие команды exit 0. Проверены независимые волокно/сухожилие, исключение
глобальной скорости, причинные производные/reset по эпизодам, их согласованность
с собственными прогнозами, сдвиг истории с градиентом, точная задержка
и контракт сохранения. Проверка структурного градиента сделана вне насыщения
Tanh, а не на почти постоянных нормировках четырёхшагового fixture.

Обучены 12 ветвей (четыре механики × три условия), 1000 one-step
и 2000 BPTT обновлений; 179,92 s с подготовкой сенсоров и оценками, status
`complete`. Исходная физика и прежние checkpoints не менялись.
Глобальные q/qvel используются только в старом источнике данных; граница
`native_to_tissues` преобразует геометрию в местные относительные длины,
qvel не использует. Новая сеть и loss не получают глобальные координаты.

Независимо загружены **24 checkpoints**, сверены train-only нормировка,
общие масштабы ошибок и точное воспроизведение всех pooled/test метрик.
Прежняя 60 ms модель оценена в тех же локальных каналах без подстановки
будущих истинных ощущений. `runs/tissue_predictor/independent_evaluation.json`,
status `passed`.

Для механики 4 test base MSE: только относительные длины/активации 0,024355,
также производные на входе 0,037697, также ошибка производных 0,038079.
На 120 ms последняя ветвь улучшила ускорение волокон (0,03839 → 0,01724 m/s²),
но ухудшила скорость (1,248 → 2,373 mm/s) и длину (0,1119 → 0,1977 mm).
Это компромисс метрик одного бюджетного запуска, не успешный контроллер
и не установленная точность его будущих градиентов. Полный отчёт —
[tissue-predictor.md](tissue-predictor.md).

## Явная история вертикального предиктора: 60 ms — 2026-11-05

```bash
.venv/bin/python3 -m myo.train_vertical_history --history-steps 3 --output-dir runs/vertical_sensory_history_60ms > runs/vertical_sensory_history_60ms.log 2>&1
.venv/bin/python3 -m pytest -q tests/test_vertical_history.py
git diff --check
```

Обучение завершено, exit 0, status `complete`, 89,23 s, восемь ветвей.
Проверки истории: **2 passed**, включая причинное заполнение трёх кадров,
сдвиг собственных прогнозов с градиентом, задержку и checkpoint contract.
Код физики/наблюдений/обучения и прежние checkpoints не менялись;
применён существующий параметр `--history-steps 3`.
Все четыре контрольных BPTT checkpoint побитово совпали с исходными;
SHA256 эпизодов совпали с опытом 200 ms.
Повторный аудит через `load_history`, `fit_normalization`, `normalized_errors`
строго загрузил 16 checkpoints, проверил train-only нормировку и точно
воспроизвёл все сохранённые нормированные ошибки. Результат:
`runs/vertical_sensory_history_60ms/artifact_check.json`, status `passed`.

В механике 4: test MSE 0,021743 против 0,032666 при 200 ms и 0,040623
без истории; RMSE скорости на 20/60/120/400 ms:
0,333/0,703/0,876/1,334 mm/s. На 20 ms точнее окно 200 ms,
на 400 ms — исходная модель без истории. Во всех механиках test MSE
короткого окна ниже длинного; в 1–3 отсутствие истории всё ещё лучше.
Полные таблицы и команда — в [vertical-sensory-history.md](vertical-sensory-history.md).

## Фиксированный рекуррентный резервуар вертикального предиктора — 2026-11-05

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_reservoir.py
.venv/bin/python3 -m myo.train_vertical_reservoir > runs/vertical_reservoir.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/audit_vertical_reservoir.py
.venv/bin/python3 -m py_compile src/myo/train_vertical_reservoir.py tests/test_vertical_reservoir.py
git diff --check
```

Новые проверки: **3 passed**. Полный набор в sandbox: **114 passed, 1 failed**,
два прежних предупреждения Gymnasium/SB3. Единственный отказ — создание локального
UDP-сокета, `PermissionError: Operation not permitted`; тест отдельно вне
sandbox: **1 passed**. Остальные команды exit 0. Проверены границы/reset эпизодов,
причинная подготовка памяти, обновление по собственному прогнозу с градиентом,
радиус 0,8, фиксированность матриц при optimizer step, транспортная задержка,
точная загрузка обоих readout и отказ при несовместимой конфигурации памяти.

Обучены 8 ветвей: четыре механики × MLP/linear readout, по 1000 one-step
и 2000 BPTT обновлений. `runs/vertical_reservoir/summary.json`, status `complete`,
190,59 s с оценками и подготовкой памяти; рядом выполнялись тесты.
Физика, исходный trainer и предыдущие checkpoints не менялись.
Фиксированный резервуар: 256 нейронов, радиус 0,8, плотности 0,1, seed 0.
Сверены SHA256 исходных данных и строго загружены прежние baseline модели.

Независимый аудит: **16 checkpoints**, совпали с исходной инициализацией
`W_res/W_in`, train-only normalization и все сохранённые нормированные ошибки.
В полной механике test MSE: baseline 0,040623; явная история 0,032666;
reservoir + MLP 0,072564; reservoir + linear 0,451688. В механиках 1–3
резервуар также хуже по test loss. Бюджетный опыт, один seed; сходимость,
точность градиентов по native-динамике и успешный actor не установлены.
Полные результаты и отличия от статьи — в [vertical-reservoir.md](vertical-reservoir.md).

## История ощущений вертикального предиктора — 2026-11-05

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_history.py
.venv/bin/python3 -m myo.train_vertical_history > runs/vertical_sensory_history.log 2>&1
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 -m py_compile src/myo/train_vertical_history.py tests/test_vertical_history.py
git diff --check
```

Новые проверки истории: **2 passed**. Полный набор в sandbox: **111 passed,
1 failed**, два прежних предупреждения Gymnasium/SB3. Единственный сбой —
`PermissionError: Operation not permitted` при создании loopback UDP-сокета;
тот же тест отдельно вне sandbox: **1 passed**. Остальные команды exit 0.
Проверены причинная история внутри эпизода и её reset, сдвиг собственных
прогнозов с градиентом, сохранение задержки 40 ms, общие масштабы loss,
точная загрузка и отказ при несовместимой длине истории/схеме.

Обучены 8 ветвей для четырёх механик: текущие ощущения / также 200 ms
истории, 1000 one-step + 2000 BPTT обновлений на ветвь. Выполненный запуск
`runs/vertical_sensory_history/summary.json`, status `complete`, 104,27 s.
Данные не пересобирались, модель физики и исходный trainer не менялись.
Все выбранные контрольные BPTT веса побитово совпали с исходным опытом.
Внешний повторный аудит через `load_history`, `fit_normalization` и
`normalized_errors` проверил **16 checkpoints**, train-only нормировку
и точное воспроизведение всех сохранённых нормированных ошибок;
также совпали все 8 one-step/BPTT контрольных checkpoints с исходными.
Результат аудита — `runs/vertical_sensory_history/artifact_check.json`.

Результат смешанный: в механике 4 одношаговая test RMSE скорости
0,506 → 0,263 mm/s, но на 120 ms — 1,107 → 1,302,
на 400 ms — 1,005 → 1,969 mm/s. Шестишаговая нормированная test loss
0,040623 → 0,032666. В механиках 1–3 test-ошибки хуже.
Это один seed с прежним бюджетом, не доказательство общей пользы/бесполезности
истории и не успешный обученный контроллер. Полные таблицы и методика —
[vertical-sensory-history.md](vertical-sensory-history.md).

## Поканальный аудит нормированного loss вертикального предиктора — 2026-11-05

```bash
.venv/bin/python3 scripts/audit_vertical_loss.py --run runs/vertical_predictor
.venv/bin/python3 -m py_compile scripts/audit_vertical_loss.py
git diff --check
```

Оценка без optimizer и без изменения весов, exit 0. Строго загружены четыре
выбранных BPTT checkpoints, использованы сохранённые train-only delta scales.
Собраны все окна H=6, stride=1: train 2370, validation/test по 1185.
Проверено совпадение среднего поканальных MSE с точной формулой training loss
с допуском `1e-6 * max(1, loss)`; float64 использован только для агрегации отчёта.
Дополнительно сохранён пересчёт по прежним 231 test-окну, H=20, stride=5.

Результаты в `runs/vertical_predictor/normalized_errors.json` и таблицах
[vertical-predictor.md](vertical-predictor.md). Общие loss train/validation/test:
вариант 1 — 0,001421/0,309415/0,019265;
вариант 2 — 0,014465/1,061662/0,026558;
вариант 3 — 0,016117/0,937185/0,024247;
вариант 4 — 0,017745/0,480095/0,040623.
На test варианта 4 доли loss: скорость 44,96%, две активации 48,20%, положение
и две длины вместе 6,84%. Значительный разрыв validation/test установлен,
его причина здесь не исследовалась. Физика, модель и обучение не менялись.

## Цилиндры мышц и сухожилий вертикального стенда — 2026-11-05

Полноразмерные пути заменены декорациями: на каждую тягу отдельные цилиндры
волокна и сухожилия, независимые длины, радиусы по постоянному объёму,
палитры активации/нагрузки локтевого демо, легенды и две панели телеметрии.
Физический файл `vertical_muscles.py` и алгоритм предиктора не менялись.
Описание геометрии и численной точности — в [vertical-predictor.md](vertical-predictor.md).

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_viewer.py tests/test_vertical_visualization.py tests/test_vertical_muscles.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -X faulthandler -m myo.vertical_muscles --variant 4 --view
.venv/bin/python3 -m py_compile src/myo/vertical_visualization.py src/myo/vertical_viewer.py tests/test_vertical_visualization.py tests/test_vertical_viewer.py
git diff --check
```

Целевые тесты: **5 passed in 2.81 s**; полный pytest с разрешённым loopback
UDP: **110 passed, 2 warnings in 45.35 s**, exit 0. Предупреждения SB3 прежние.
Новая проверка использует два разных равновесия мышцы/сухожилия при одном
положении груза: граница тканей и радиусы должны меняться. Дополнительно
проверены постоянство `r²L`, фактические размеры MuJoCo-цилиндров, фиксированные
палитры и постоянство длины/радиуса нерастяжимого сухожилия варианта 1.
Сохранились проверки неизменности физики и ожидания GUI-потока при закрытии.

Через `MUJOCO_GL=egl` и `myo.vertical_visualization.render_frame()` построены
шесть PNG: варианты 1/4, шаги 25/100/150. Просмотрены кадры 4/25, 4/150 и
1/100; изменена подсветка renderer для читаемых цветов. Итоговые кадры
сохранены в `runs/vertical_tissue_qa/`. Первый PNG-export без PYTHONPATH
не нашёл PIL; повтор использовал уже имеющиеся plotting-зависимости в
`/tmp/myo-supervised-plot-deps`, установки зависимостей не было.

```bash
PYTHONPATH=/tmp/myo-supervised-plot-deps MUJOCO_GL=egl .venv/bin/python3 - <<'PY'
from pathlib import Path
from PIL import Image
from myo.vertical_muscles import VerticalConfig, VerticalMuscles, heuristic
from myo.vertical_visualization import render_frame
out = Path('runs/vertical_tissue_qa')
out.mkdir(exist_ok=True)
for variant in (1, 4):
    env = VerticalMuscles(VerticalConfig(variant=variant))
    env.reset()
    for step in range(151):
        if step in (25, 100, 150):
            Image.fromarray(render_frame(env)).save(out / f'variant_{variant}_step_{step}.png')
        env.step(heuristic(env, 'steps'))
PY
```

В реальном GUI с локальным дисплеем проверены варианты 1–4 по 0,4 s и
вариант 4 на полные 12 s: все exit 0. Полный прогон сохранил прежние 600 шагов
и диапазон −0,04858581656431187…+0,05662575469207157 m. Результаты —
`runs/vertical_tissue_qa/gui_checks.json`.

Все восемь прежних checkpoints строго загрузились с текущими contracts;
переобучения не было. В `precision.json` подтверждены float32 и test-ошибки
положения варианта 4: 0,0117/0,1105/0,3204 mm на 20/120/400 ms. Соседний
интервал float32 около 0,1 m равен `7,45e-9 m`; это численная разрешающая
способность, а не обещание такой точности прогноза.

## Закрытие GUI вертикального стенда — 2026-11-05

Воспроизведён сообщённый пользователем segfault после завершения симуляции:

```bash
.venv/bin/python3 -X faulthandler -m myo.vertical_muscles --variant 4 --view --seconds 0.2
```

До исправления: **exit 139**. Faulthandler показал одновременные
`glfw.terminate` в основном потоке и `_launch_internal` / `simulate.destroy`
в GUI-потоке MuJoCo. `Handle.close()` только отправляет запрос на завершение;
публичный `launch_passive` создаёт daemon-поток и не предоставляет join.

`VerticalViewer` теперь владеет недетаченным GUI-потоком, отправляет запрос
закрытия и дожидается его `join()` до выхода Python. Сохранён штатный GUI
MuJoCo через внутренний launch target версии 3.17. Отдельные model/data
предотвращают перенос GUI-правок в физику; камера/копирование/цвета меняются
под viewer lock. Произвольной задержки после close нет.

На локальном `DISPLAY=:1` вне ограничений sandbox выполнены десять отдельных
коротких запусков по 0,2 s и обычный запуск без `--seconds` на 12 s:
**все exit 0**. Полный запуск дал прежние 600 шагов и диапазон
−0,04858581656431187…+0,05662575469207157 m. В отдельном процессе также
проверены запрос закрытия перед cleanup и исключение из эвристики — exit 0.
Лог: `runs/vertical_viewer_shutdown_check.json`.

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_viewer.py tests/test_vertical_muscles.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_vertical_predictor \
  --output-dir runs/vertical_predictor --seconds 8 \
  --one-step-updates 1000 --bptt-updates 2000 \
  > runs/vertical_predictor.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/plot_vertical_predictor.py --run runs/vertical_predictor
.venv/bin/python3 -m py_compile src/myo/vertical_viewer.py src/myo/vertical_muscles.py tests/test_vertical_viewer.py
git diff --check
```

Целевые тесты: **4 passed in 1.87 s**; полный pytest с разрешённым loopback
UDP: **109 passed, 2 warnings in 36.01 s**, exit 0. Предупреждения SB3 прежние.
Новая регрессия удерживает освобождение GUI в потоке и проверяет, что close
не возвращается раньше завершения cleanup; также имитирует GUI-изменение
положения и проверяет неизменность физического состояния.

Поскольку GUI entry point находился в хешируемом файле стенда, прежний набор
сохранён в `runs/vertical_predictor_before_viewer_fix/` вместе с восстановленным
и проверенным по hash исходником. Набор пересоздан в исходной папке за 68,88 s.
Физический и эвристический код до `main()` совпал точно; во всех четырёх
вариантах совпали состояния, действия, телеметрия, все tensors обоих checkpoints,
normalization и test/native-метрики. Новые checkpoints строго загружаются
с актуальными contracts. Проверка — `final_artifact_check.json`; графики
перестроены, exit 0. Прежние metadata вручную не подменялись.

## Минимальный вертикальный стенд, четыре предиктора — 2026-11-05

Реализован отдельный MuJoCo-стенд с двумя мышцами и грузом 1 kg; подробности,
параметры и ограничения — в [vertical-predictor.md](vertical-predictor.md).

```bash
.venv/bin/python3 -m myo.vertical_muscles --variant 4 --seconds 8
.venv/bin/python3 -m pytest -q tests/test_vertical_muscles.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_vertical_predictor \
  --output-dir runs/vertical_predictor --seconds 8 \
  --one-step-updates 1000 --bptt-updates 2000 \
  > runs/vertical_predictor.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/plot_vertical_predictor.py --run runs/vertical_predictor
.venv/bin/python3 -m py_compile src/myo/vertical_muscles.py src/myo/train_vertical_predictor.py scripts/plot_vertical_predictor.py tests/test_vertical_muscles.py
git diff --check
```

Headless-прогон варианта 4: 400 управляющих шагов, диапазон
−0,04415…+0,05663 m, exit 0. Целевые тесты: **3 passed in 1.36 s**;
полный pytest с разрешённым loopback UDP: **108 passed, 2 warnings in 31.01 s**,
exit 0. Предупреждения SB3 прежние. Обучение и построение графиков завершены,
exit 0. PNG траекторий и сравнения просмотрены. При первом запуске GUI
не проверялся; позднее его реальное закрытие исправлено и проверено выше.

На вариант: 12 эпизодов по 8 s, разделение целыми эпизодами 6/3/3,
96000 физических шагов. MLP `128×128`, 1000 one-step + 2000 BPTT обновлений;
последний этап начинается с выбранного validation one-step checkpoint.
Всего запуск занял 53,85 s на CPU. Никакая управляющая policy не обучалась.

Test BPTT, RMSE положения на 400 ms по вариантам 1–4:
**0,417/0,349/0,331/0,320 mm**; скорости:
**0,000965/0,000933/0,000885/0,001005 m/s**. Cosine native/model Jacobian скорости
на 60–120 ms: **0,990/0,992/0,995/0,938**. Шесть native-проб на вариант и
2880 физических шагов на каждый проверяемый checkpoint; при задержке влияние
до 40 ms нулевое. У варианта 4 ошибка Jacobian 0,157 против нулевого baseline
0,453 — величина чувствительности ещё заметно неточна.

В `final_artifact_check.json` отдельно подтверждены актуальные contracts,
загрузка обоих этапов, раздельные выборки, train-only normalization,
совпадение ручной развёртки с rollout и точная мгновенная активация там,
где она задана. Max-расхождение autograd с центральной разностью самой сети
в float64, epsilon `1e-5`: `2,58e-8/1,74e-8/1,63e-8/4,38e-9`.
Это не проверка анатомической достоверности и не готовый контроллер.

## Шаг 5/1 ms и история дошедших команд — 2026-11-05

Реализован опыт с неизменным физическим шагом 1 ms, задержкой 40 ms и
горизонтом BPTT 120 ms. Методика — в [dynamics-timestep.md](dynamics-timestep.md).
Позднее остановлен владельцем в пользу вертикального стенда: обучение всех
ветвей дошло до 2000, но оценка второй selection последней ветви прервана.
Статус артефактов — `stopped_by_user`, не полностью завершённый опыт.

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_timestep.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_timestep \
  --reference runs/d1_dynamics_sensors \
  --output-dir runs/d1_dynamics_timestep \
  --updates 2000 --batch-size 16 --check-every 200 \
  > runs/d1_dynamics_timestep.log 2>&1
.venv/bin/python3 -m py_compile src/myo/dynamics_command_history.py src/myo/train_dynamics_timestep.py tests/test_dynamics_timestep.py scripts/plot_dynamics_timestep.py
git diff --check
```

Целевые проверки: **4 passed in 1.60 s**; полный pytest с разрешённым
loopback UDP: **105 passed, 2 warnings in 24.55 s**, exit 0.
Предупреждения SB3 прежние. Проверены реальные очереди на 5/1 ms, отсутствие
влияния до 40 ms, точный сдвиг истории дошедших команд, отсутствие будущих
данных, сохранение/проверка шага checkpoint и общие временные метрики.

Переиграны 72 эпизода, 216000 физических шагов. Все 20 физических каналов
на исходной сетке 20 ms совпали с прежними **точно**. Native-проверка меняет
возбуждение на одинаковые 20 ms во всех вариантах: 36 состояний,
51840 физических шагов; максимальное отличие эталонных Jacobian от прежнего
опыта `3,11e-14`, влияние до 40 ms нулевое.

## Скорость волокон и сила сухожилий на входе — 2026-11-05

Добавлены 12 входных признаков большой сети, без изменения физики и loss.
Методика и результаты — в [dynamics-sensors.md](dynamics-sensors.md).

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_sensors.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_sensors \
  --reference runs/d1_dynamics_acceleration \
  --output-dir runs/d1_dynamics_sensors \
  > runs/d1_dynamics_sensors.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/evaluate_dynamics_prediction.py \
  --run runs/d1_dynamics_sensors \
  --reference-run runs/d1_dynamics_acceleration \
  --run-label 'with sensors' --reference-label 'without sensors' \
  --comparison-title 'Wide predictor: fiber-velocity and tendon-force inputs' \
  --acceleration --plot > runs/d1_dynamics_sensors_evaluation.log 2>&1
.venv/bin/python3 -m py_compile src/myo/dynamics_sensors.py src/myo/train_dynamics_sensors.py scripts/evaluate_dynamics_prediction.py tests/test_dynamics_sensors.py
git diff --check
```

Первый полный pytest выявил нестабильность нового тестового примера:
случайная ненормированная сеть насыщала Tanh на силе в N, и проверяемый
градиент исчезал. Исправлена только фикстура: задана нормировка силы и
детерминированные ненасыщенные веса. Рабочие модель и trainer не менялись.
После исправления целевые проверки: **2 passed in 2.63 s**; полный pytest
с разрешённым loopback UDP: **101 passed, 2 warnings in 29.25 s**, exit 0.
Предупреждения SB3 прежние. Обучение и независимая оценка — exit 0.

Сеть `38→1024→1024→512→20`, 1624596 параметров, 2000 обновлений;
оба критерия validation выбрали одинаковый update 1900. Старые состояния,
действия, разделение эпизодов и общая normalization совпали точно;
новые статистики используют только train. Физический контракт неизменен.
Сила на 216 native-показаниях: RMSE 0,00141 N, max 0,00566 N.
36 native-проб, 2808 управляющих шагов; эталонные Jacobian совпали точно.
Hashes, совместимость и метрики проверены в `final_artifact_check.json`.

Test RMSE скорости на 120 ms: 0,40916→0,38375 rad/s, локального ускорения:
10,21920→9,99344 rad/s². На 400 ms ускорение хуже: 10,30039→10,48575.
Совокупная ошибка Jacobian скорости выросла 0,772→0,854; ускорения снизилась
37,746→35,380, но cosine последнего около 0,10. Это небольшой выигрыш части
прогнозов, не доказательство пригодности предиктора для обучения управления.
Новый actor не обучался, демо не переключалось.

## Ускорение вместо скорости в loss предиктора — 2026-11-05

Выполнен контролируемый опыт на той же большой MLP и исходной физике.
Описание цели, эквивалентности one-step и результатов —
в [dynamics-acceleration.md](dynamics-acceleration.md).

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_prediction.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_acceleration \
  --reference runs/d1_dynamics_prediction_wide \
  --output-dir runs/d1_dynamics_acceleration \
  > runs/d1_dynamics_acceleration.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/evaluate_dynamics_prediction.py \
  --run runs/d1_dynamics_acceleration \
  --reference-run runs/d1_dynamics_prediction_wide \
  --run-label 'acceleration loss' --reference-label 'velocity loss' \
  --comparison-title 'Wide dynamics model: velocity loss vs interval acceleration loss' \
  --acceleration --plot > runs/d1_dynamics_acceleration_evaluation.log 2>&1
.venv/bin/python3 -m py_compile src/myo/train_dynamics_acceleration.py scripts/evaluate_dynamics_prediction.py tests/test_dynamics_prediction.py
git diff --check
```

Целевая проверка: **4 passed in 1.27 s**. Добавлена регрессия: нормированные
одношаговые ошибки ускорения/скорости имеют одинаковые значения и градиенты,
но многошаговая ошибка локального ускорения не штрафует постоянный сдвиг
скорости на каждом шаге. Полный pytest с разрешённым loopback UDP:
**99 passed, 2 warnings in 26.12 s**, exit 0; предупреждения SB3 прежние.
Обучение и независимая оценка завершены, exit 0.

Один новый запуск BPTT: 2000 обновлений, та же архитектура 1612308 параметров,
инициализация, данные и normalization. One-step checkpoint переиспользован,
поскольку замена его loss математически тождественна. Критерии validation
по ускорению и по скорости выбрали одинаковые веса на update 1600. Нового
сбора эпизодов нет. 36 native-проб добавили 2808 управляющих шагов;
native Jacobian точно совпал с предыдущим опытом, исходники физики не менялись.

RMSE ускорения в интервалах 0–20/100–120/380–400 ms:
10.397/10.219/10.300 rad/s² против 10.006/10.154/10.412 у прежнего BPTT.
RMSE скорости в концах этих интервалов .20794/.40916/.43273 rad/s против
.20012/.33813/.36360. Устойчивого выигрыша по ускорению нет, скорость хуже.
Совокупная RMSE Jacobian скорости уменьшилась 1.121→.772; Jacobian ускорения
60.915→37.746, но cosine последнего только .111, знак значимых элементов
совпадает примерно в 60%. Эти производные недостаточно точны для доверенного
обучения actor. Готовый контроллер, польза переноса признаков и верхний уровень
в этом опыте не проверялись.

## Большой предиктор `1024×1024×512` — 2026-11-05

Повторён предыдущий опыт с большой MLP, без изменения физики, данных и бюджета.
Полная методика и результаты — в [dynamics-prediction.md](dynamics-prediction.md).

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_prediction.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_wide \
  --dataset runs/d1_dynamics_prediction \
  --output-dir runs/d1_dynamics_prediction_wide \
  --hidden-layers 1024 1024 512 \
  > runs/d1_dynamics_prediction_wide.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/evaluate_dynamics_prediction.py \
  --run runs/d1_dynamics_prediction_wide \
  --reference-run runs/d1_dynamics_prediction --plot \
  > runs/d1_dynamics_prediction_wide_evaluation.log 2>&1
.venv/bin/python3 -m py_compile src/myo/train_dynamics_wide.py scripts/evaluate_dynamics_prediction.py tests/test_dynamics_prediction.py
git diff --check
```

Целевая проверка: **3 passed in 1.25 s**. Добавлена регрессия сохранения всех
трёх скрытых слоёв и точного восстановления выходов, отказа при несовпадении
базовой реализации и сохранения загрузки прежних малых checkpoints.
Полный pytest с разрешённым loopback UDP: **98 passed, 2 warnings in 23.98 s**,
exit 0, предупреждения SB3 прежние. Обучение и независимая оценка — exit 0.

Данные и native snapshots скопированы побайтно; train/validation/test те же
36/18/18 эпизодов. Обе ветви имеют по 1612308 параметров и 2000 обновлений.
Выбор по validation дал updates 1900/1800. Повтор 36 native-проб выполнил
2808 управляющих шагов; эталонные Jacobian совпали с первым опытом **точно**.
Одинаковая normalization и неизменная физика проверены отдельно, старые
checkpoints по-прежнему загружаются с исходными hashes.

RMSE test-скорости one-step на 20/120/400 ms: .20421/.40269/.40907 rad/s;
BPTT .20012/.33813/.36360. Большая BPTT лучше малой по этим значениям,
но совокупная RMSE Jacobian выросла .563→1.121, cosine упал .534→.277.
Особенно неверен первый отклик на 60 ms: противоположное направление в 11/18
состояний с заметным влиянием. На 120 ms направления улучшились: 3/28 таких
ошибок против 8/28 у малой BPTT; общий вывод не означает ухудшения всех горизонтов.

Дополнительная численная проверка фиксированной большой сети в float64
(шесть test-состояний, epsilon `1e-5`, без optimizer): RMSE autograd против
центральной разности `2.94e-8`/`1.27e-8`. Она подтверждает корректность
производных сети, но не точность модели физики. Результаты этой проверки
и hashes находятся в `autograd_check.json`/`final_artifact_check.json`.
Польза переноса признаков и успешное обучение actor через такую модель
не проверялись; большой предиктор не является новым контроллером демо.

## Одношаговая динамика и BPTT — 2026-11-05

Реализован и завершён отдельный опыт action-conditioned dynamics; методика,
состав состояния и ограничения — в [dynamics-prediction.md](dynamics-prediction.md).
Исходная физика не менялась, fingerprint по-прежнему
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Предиктор не подменяет физику и не подключён к actor или обычному демо.

Выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_dynamics_prediction.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_dynamics_prediction \
  --output-dir runs/d1_dynamics_prediction \
  > runs/d1_dynamics_prediction.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/evaluate_dynamics_prediction.py --plot \
  > runs/d1_dynamics_prediction_evaluation.log 2>&1
.venv/bin/python3 -m py_compile src/myo/dynamics_prediction.py src/myo/train_dynamics_prediction.py scripts/evaluate_dynamics_prediction.py tests/test_dynamics_prediction.py
git diff --check
```

Новые проверки: **2 passed in 1.24 s**. Проверены окна без пересечения reset,
независимость normalization от validation, отсутствие градиента до истечения
40 ms и его наличие после задержки при BPTT, потеря связи с ранним действием
при detach, точное восстановление checkpoint и отказ при несовместимом timestep.
Первый полный pytest в sandbox: 96 passed, 1 failed из-за запрета открыть
loopback UDP socket в существующем тесте. Повтор с разрешённым локальным
сокетом: **97 passed, 2 warnings in 28.12 s**, exit 0; предупреждения SB3 прежние.

Обучение и независимая оценка завершились с exit 0. 72 эпизода, 10800 физических
управляющих шагов, 0 срывов; 36 native-проб добавили 2808 шагов. По 2000
обновлений двух одинаково инициализированных MLP; в BPTT шесть применений модели
на обновление. Один seed, train/validation/test = 36/18/18 целых эпизодов.
RMSE test-скорости на 20/120/400 ms: one-step .22310/.42647/.42629 rad/s,
BPTT .23128/.41117/.43728; baseline постоянной скорости
.33978/1.31665/1.48426. BPTT не дал устойчивого преимущества по всем горизонтам.

Native-аудит показал недостаточную точность производных: после задержки знак
значимых производных совпадает лишь в 75.14/76.30%, общий cosine .516/.534.
На 120 ms у BPTT противоположное направление вектора производных в 8 из 28
состояний с заметным откликом. Нулевой отклик первых 40 ms заложен архитектурой,
а не выучен. Ошибки резко возрастают на переходах в нижнюю область движения.
Это первый ограниченный опыт, не доказательство сходимости, полезности переноса
признаков, готового нижнего уровня или надёжного градиента для actor.

## Ускорения на исходной задержанной/упругой механике — 2026-11-04

По новому решению владельца вместо окна rigid-actor реализовано и запущено
обучение на исходном `PreacherCurlEnv`. Сохранены 40 ms моторной задержки,
15/50 ms активации/деактивации, отдельное упругое сухожилие, fatigue proxy,
контакт, геометрия, масса и шаги времени. Веса rigid-опыта не переносятся.
Методика численного отклика и ограничение локального приближения — в
[разборе](controller-learning-review.md#ускорения-на-исходной-задержаннойупругой-механике--2026-11-04).

Выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_delayed_acceleration.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_delayed_acceleration \
  --output-dir runs/d1_delayed_acceleration \
  > runs/d1_delayed_acceleration.log 2>&1
```

Две новые проверки: **2 passed in 3.56 s**. Для холодного старта и после
200 ms управляющей истории проверены совпадение отклика с независимо
клонированной полной средой, нулевое влияние новой команды в первые 40 ms,
ненулевой Jacobian после задержки, соответствие градиента loss независимой
численной разности и неизменность исходных наблюдений/мышечных состояний.
Полный pytest: **93 passed, 2 warnings in 24.96 s**, exit 0; разрешён локальный
сокет для прежнего UDP loopback-теста, предупреждения SB3 прежние.

Первый запуск принудительно остановлен после второго измерения, 600 обновлений:
лучшая оценка 7.32058 против начальной 14.86343, **0/6**. На проверке первой/
второй линеаризации RMSE приближения составила 2.865/1.515 rad/s², максимальный
уход команд .208/.270. Финальный live-счётчик физических шагов прерванного
процесса не получен; его нельзя считать завершённым запуском. Численные
datasets и checkpoints сохранены; избыточные `.pkl` с полным `MjData` удалены.
Исходники первого опыта скопированы в его каталог как `v1_*.py`.

После замены snapshots на `mjSTATE_INTEGRATION` + мышцы/очереди/историю
выполнено **3 passed in 7.43 s**, включая независимое воспроизведение в
контактной позе 142°. Один pickle-снимок уменьшился примерно с 26 MB до
15694 bytes; новый Jacobian измеряется на той же исходной физике.
Повтор полного pytest после исправления: **94 passed, 2 warnings in 35.55 s**,
exit 0. Для продолжения добавлен контроль ухода команд после каждой эпохи
и фиксированные ранние/поздние учебные отсчёты вместо хранения соседних кадров.

```bash
.venv/bin/python3 -m myo.train_delayed_acceleration \
  --initial runs/d1_delayed_acceleration/best.zip --rounds 8 \
  --output-dir runs/d1_delayed_acceleration_local \
  > runs/d1_delayed_acceleration_local.log 2>&1
```

В продолжении исправлено ещё одно конкретное нарушение: на неизменном наборе
round2 после minibatch-обновления RMSE локальной модели выросла
.89324→1.07721 rad/s². После четырёх проверок/670 суммарных обновлений оно
остановлено. В финальной версии каждый шаг использует полный набор, beta1=0
и backtracking с проверкой уменьшения полной loss и ухода команд ≤.03.
Веса и состояние Adam при неудачной пробе восстанавливаются. Для неодинаковой
плотности кадров добавлены веса представляемого физического времени.
Исходники промежуточной версии сохранены как `v2_*.py` в её каталоге.

```bash
.venv/bin/python3 -m pytest -q tests/test_delayed_acceleration.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_delayed_acceleration \
  --initial runs/d1_delayed_acceleration_local/last.zip --rounds 8 \
  --output-dir runs/d1_delayed_acceleration_descent \
  > runs/d1_delayed_acceleration_descent.log 2>&1
.venv/bin/python3 scripts/evaluate_delayed_acceleration.py \
  > runs/d1_delayed_acceleration_descent_evaluation.log 2>&1
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 runs/d1_delayed_acceleration_descent/plot_report.py
.venv/bin/python3 -m py_compile src/myo/delayed_acceleration.py src/myo/train_delayed_acceleration.py scripts/evaluate_delayed_acceleration.py tests/test_delayed_acceleration.py
git diff --check
```

Финальные проверки: **4 passed in 4.28 s**, включая регрессию уменьшения
полной loss в пределах измеренной окрестности.
Полный pytest: **95 passed, 2 warnings in 27.65 s**, exit 0. Компиляция и
`git diff --check` — exit 0. Для PNG/SVG используется ранее установленный
во временный `/tmp` Matplotlib, без изменения среды обучения.

Финальное обучение завершено exit 0, `experiment_budget_exhausted`,
**700.38 s / 8 раундов**. Исходный счётчик 670, 310 новых принятых обновлений,
best/last на 980: score **3.636899**, **3/6**; двух подтверждений 6/6 нет.
У всех 310 принятых шагов loss на своём неизменном наборе уменьшается,
максимальный уход .0296816. Финальная RMSE точной teacher-validation
.40756 rad/s², native-error на учебных probe .42507 rad/s², ошибка самого
линейного приближения .049324 rad/s².

Сбор — **12000 физических управляющих шагов** (648 учебных состояний за
все сборы, из них 144 используются в одном раунде, плюс 60 отдельных
проверочных состояний). Численные отклики — **99288 native-шагов управления**,
включая teacher-продолжения, измерение Jacobian и точные проверки;
13 оценок во время обучения — **15600 физических управляющих шагов**.
Это разные счётчики, не количество PPO samples. Сборы полные, без физических
аварий. Исходные векторы наблюдений — 773, future-меток в них нет.

Независимая проверка best после обучения: **14400 физических управляющих
шагов**, без обновлений или teacher-помощи actor. Из 20°/21° на 4 s — 3/6;
fresh-конечные углы 30.43–30.59°, capacity=.8 — 23.25–23.27°.
На 20 s — также 3/6: fresh 27.45–28.10°, capacity=.8 22.34–22.35°.
Эвристика на 20 s — 6/6, 29.994°, RMSE около .006°. Отчёт:
`runs/d1_delayed_acceleration_descent/independent_evaluation.json`.

Inline native-аудит двух terminal-состояний при trigger=1: **400 шагов
политики + 180 шагов копий**, без обучения. При capacity=.8 и угле 23.255°
RMSE будущего ускорения .71764 rad/s²; все производные по сгибателям
отрицательны, по разгибателям положительны. Полезный градиент после задержки
существует и в этом неудачном состоянии. Первые 40 ms имеют нулевой Jacobian.
Отчёт `terminal_credit_audit.json` хранит команды, ускорения и производные.

Финальный inline-аудит всех восьми datasets подтвердил непересечение episode
IDs с validation, средние временные веса 1, нулевой Jacobian первых 40 ms,
обычную строгую загрузку best/last, неизменность critic/нормализатора и ZIP.
Основной dynamics SHA-256:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Kernel SHA-256:
`a9715668d76bb51d47f20a432c7058796f7e1859a8fb8c4e5d62f4306466176a`;
runner SHA-256:
`14d80ab31fd507e690e302b88903685863f6c7979bcab174b85c6f19f11510f3`.
Best/last ZIP SHA-256:
`dbe82cff2937cbb018222fd71ae667096ebb51d20eaee757681a2db9717f3a37`.
Полные хеши — в `final_artifact_check.json` того же каталога.

Графики — `comparison.png`/`.svg`. Веса и данные остаются игнорируемыми;
в основном demo и механике изменения не вводились. GUI-прогон этой сети
не выполнялся. Ненулевой корректный градиент и положительные результаты
fresh-случаев не означают освоения всех условий, других целей или защиты.

На момент запуска никакого успешного нового motor policy не заявлялось.
Фактические результаты сохраняются в `runs/d1_delayed_acceleration/summary.json`
и оценках по раундам. Физический fingerprint и старые checkpoints сохранены;
новые веса используют исходную физику и обычный v2 runtime-контракт.

## Два supervised-опыта: команды и ускорения — 2026-11-04

Реализован и выполнен `myo.supervised_actuator`: два одинаковых исходных
actor на диагностической `instant_rigid` механике. Без задержки, с мгновенной
активацией и нерастяжимым сухожилием; основной привод D1 не менялся. Различие
ветвей — MSE мышечных команд либо MSE мгновенного физического ускорения от
этих команд относительно ответа эвристики в том же состоянии. Во втором
случае градиент проходит через силы и механический ответ, без мышечного
MSE, критика, PPO/GAE или backprop через время. Детали и ограничения — в
[разборе обучения](controller-learning-review.md#обучение-по-командам-и-ускорениям-эвристики--2026-11-04).

Выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_supervised_actuator.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.supervised_actuator \
  --output-dir runs/d1_supervised_actuator \
  > runs/d1_supervised_actuator.log 2>&1
.venv/bin/python3 scripts/evaluate_supervised_actuator.py \
  > runs/d1_supervised_actuator_evaluation.log 2>&1
.venv/bin/python3 -m pip install --no-cache-dir --target /tmp/myo-supervised-plot-deps matplotlib==3.10.7
PYTHONPATH=/tmp/myo-supervised-plot-deps MPLCONFIGDIR=/tmp/myo-supervised-mpl \
  .venv/bin/python3 scripts/plot_supervised_actuator.py
.venv/bin/python3 -m py_compile src/myo/supervised_actuator.py tests/test_supervised_actuator.py scripts/evaluate_supervised_actuator.py scripts/plot_supervised_actuator.py
git diff --check
```

Новые проверки: **2 passed in 1.59 s** — совпадение ускорения с независимым
расчётом сил/MuJoCo и градиента с центральной разностью при 30° и 142°.
На первом запуске обнаружено отсутствие `data.qM` в установленном MuJoCo;
до обучения исправлено на постоянную инерцию фиксированной 1-DOF модели
`model.dof_M0[0]`. Полный pytest после исправления: **91 passed, 2 warnings
in 37.13 s**, exit 0. Для прежнего UDP loopback-теста разрешён локальный
сокет; предупреждения SB3 прежние. Компиляция и `git diff --check` — exit 0.
Matplotlib 3.10.7 установлен только в `/tmp` для PNG/SVG, среда проекта не
изменялась. Первая попытка загрузки пакета не разрешила DNS в sandbox;
повтор с разрешённой сетью завершился успешно. Это только построение графика,
не другая среда обучения или физики.

Перед обучением inline Python собрал **1200 физических отсчётов** эвристики
и проверил метки ускорения. Диапазон −.2480…4.3633 rad/s², RMS .43138 rad/s²;
максимальное расхождение Torch-предсказания с MuJoCo **5.89e−6 rad/s²**.
Все эти состояния без активных ограничений; ограниченная поза отдельно
проверена тестом. Артефакт: `runs/d1_supervised_target_probe.npz`.

Основное обучение: exit 0, `both_stage_ready`, **330.30 s**. Задача 20→30°,
1 kg, trigger=.3/.6/1 × capacity=1/.8, фиксированный seed=0. Сбор:
1200 teacher-train + 1200 teacher-validation с началом 21° + по 1200
состояний двух собственных actor = **4800 физических управляющих шагов**.
Во втором раунде одинаковые 3600 учебных отсчётов переданы обеим ветвям.
Проверочные эпизоды целиком отделены от обоих учебных наборов.

После первого раунда 200 эпох обе ветви проходили 0/6. Во втором обе достигли
двух последовательных проверок 6/6 и остановлены. Лучшие checkpoints:

| Ветка | Обновлений Adam | RMSE команд на validation | RMSE ускорения на validation | Score 4 s |
| --- | ---: | ---: | ---: | ---: |
| `actions` | 5480 | .004106 | .79998 rad/s² | 1.71219 |
| `accelerations` | 4900 | .085872 | .38512 rad/s² | 1.31542 |

**Обновления оптимизатора не являются физическими шагами**; это явно указано
в metadata. Дополнительно в процессе отбора выполнены 33 полные оценки ×
6 эпизодов, **39600 физических управляющих шагов**, без физических аварий.

После обучения замороженные лучшие actor независимо перепроверены на 4 s
из 20°, 4 s из 21° и 20 s из 20°. Обе ветви проходят короткие условия 6/6.
На 20 s `actions` проходит **0/6**, конечные углы 24.70–26.87°, tail RMSE
3.09–5.15°; `accelerations` — **6/6**, 27.87–28.54°, tail RMSE 1.46–2.09°.
Эвристика на 20 s — 6/6, RMSE около .001°. Всего эта отдельная проверка:
**22800 физических управляющих шагов**, без обновления весов и без
эвристической помощи actor. Малая проверочная ошибка не равна качеству
управления. Ветка ускорений допускает большую совместную активацию
антагонистов; это не подтверждение экономичности или биологических синергий.

Inline-проверка артефактов подтвердила точное совпадение начальных
`policy.state_dict()` обеих ветвей с источником; неизменность критика и
нормализатора у best/last; непересечение episode IDs validation со всеми
учебными наборами; строгую загрузку всех best/last. Обычный `load_controller`
обе новые физики отвергает. ZIP-хеши после проверки не изменились.
Основной dynamics SHA-256 до/после:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Исходник supervised runner, сохранённый в fingerprint:
`63c4f933a0633fcc1047b2a03335b3f18f29a0517a5948e6f6c837bdabb33b80`.

Отчёты и графики: `runs/d1_supervised_actuator/summary.json`,
`independent_evaluation.json`, `final_artifact_check.json`, `comparison.png`
и `comparison.svg`. Лучшие веса — `actions/best.zip` и
`accelerations/best.zip` с `.zip.metadata.json` в том же каталоге.
Данные/веса остаются игнорируемыми. Визуальный GUI-прогон в этом опыте
не выполнялся. Другие ступени, release и исходная задержанная/упругая
механика этими результатами не проверены; основной demo controller сохранён.

Дополнительный inline Python разбор без физических шагов и без обучения:
оба `best.zip` применены к прежнему `validation.npz`, через
`acceleration_tensor` вычислены ошибки и разложены по мышечным каналам.
Сумма вкладов совпала с точным ответом ядра с ошибкой <1e−4 rad/s².
На последней секунде teacher-эпизодов у `actions` ошибка разгибателей
около .00333 даёт −.743 rad/s², сгибателей +.259 rad/s²; суммарное смещение
−.484 rad/s², RMS .491 rad/s². У `accelerations` смещение −.0536 rad/s²,
RMS .0575 rad/s². Сохранены SHA исходных данных и checkpoint,
чувствительности и параметры Beta в
`runs/d1_supervised_actuator/loss_geometry_audit.json`. Это разбор ошибки
на одинаковых teacher-состояниях, не измерение постоянного ускорения в
замкнутом удержании и не новая проверка 20 s. Исходники физики/обучения и
веса не менялись; pytest повторно не запускался. `git diff --check` — exit 0.

## Абляция задержки, активации и сухожилия — 2026-11-04

По явному согласованию с владельцем добавлена отдельная диагностическая
физика `myo.actuator_ablation`: команда сразу равна активации, транспортная
очередь пуста, натянутое сухожилие нерастяжимо. Сохраняются геометрия MyoArm,
мышечные force–length/force–velocity, демпфирование, capacity law, контакт,
масса, timestep, reward, PPO/GAE, размер сети, начальные веса и нормализатор.
Неактивные каналы очереди явно обозначены и заполнены нулями; всего 773 входа.
Основные файлы физики/контроллера и предыдущие checkpoints не изменены.

Выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_actuator_ablation.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_actuator_ablation --mode instant_rigid \
  --output-dir runs/d1_actuator_instant_rigid \
  > runs/d1_actuator_instant_rigid.log 2>&1
.venv/bin/python3 -m myo.train_actuator_ablation --mode full --max-rollouts 2 \
  --output-dir runs/d1_actuator_full_check \
  > runs/d1_actuator_full_check.log 2>&1
.venv/bin/python3 scripts/compare_actuator_ablation.py
.venv/bin/python3 -m myo.train_actuator_ablation --mode instant_rigid \
  --resume runs/d1_actuator_instant_rigid/best.zip \
  --output-dir runs/d1_actuator_instant_rigid_continued \
  > runs/d1_actuator_instant_rigid_continued.log 2>&1
.venv/bin/python3 scripts/compare_actuator_ablation.py \
  --simple runs/d1_actuator_instant_rigid_continued \
  --output runs/d1_actuator_ablation_continued_comparison.json
.venv/bin/python3 -m py_compile src/myo/actuator_ablation.py src/myo/train_actuator_ablation.py tests/test_actuator_ablation.py scripts/compare_actuator_ablation.py
git diff --check
```

Три новых поведенческих проверки: **3 passed in 2.12 s**. Полный pytest
в sandbox: **88 passed, 1 failed** из-за запрета открыть UDP socket в прежнем
loopback-тесте. Повтор той же команды с доступом к локальному сокету:
**89 passed, 2 warnings in 19.95 s**, exit 0. Предупреждения SB3 прежние.
Компиляция и `git diff --check` — exit 0.

Физическая выполнимость отдельно проверена inline Python через
`evaluate_movement`: zero/heuristic × full/instant_rigid, **24 полных эпизода /
4800 управляющих шагов**. Эвристика прошла 6/6 в обеих физических моделях,
конечные углы около 29.99°/29.97°; zero — 0/6, около 17.17°/17.26°.
Отчёт `runs/d1_actuator_ablation_feasibility.json`. Ни подготовки учебного
старта, ни мышечных меток эти прогоны не предоставляли.

Контроль полного привода: exit 0, **2944 новых учебных шага**, первый блок
сравнения. Inline-проверка всех сохранённых массивов двух rollout и
`policy.state_dict()` после PPO установила совпадение с прежним первым блоком
`runs/d1_movement_curriculum` без численного расхождения. Отчёт
`runs/d1_actuator_full_equivalence.json`. Таким образом, новый runner не изменил
траектории и обновление полной контрольной модели на проверенном блоке.

Первый упрощённый запуск: exit 0, **47104 учебных шага**, остановка
`stage_budget_exhausted`. Лучший checkpoint на шаге 35328: score **8.74464**,
конечные углы **20.78–21.95°**, 0/6 успешных условий. У полного контроля
при том же бюджете лучший score **9.68471**, углы **19.59–21.44°**, также 0/6.
В реальных учебных пробах упрощённой модели максимум **144.68°**,
самое долгое попадание в допуски угла/скорости **.14 s**; у полной .12 s.
Отчёт равных первых бюджетов — `runs/d1_actuator_ablation_comparison.json`.
При исчерпании бюджета ещё не было шести блоков плато, поэтому выполнено
продолжение из лучших весов. Оно завершилось exit 0 по `stage_plateau` после
**17664 новых учебных шагов**: шесть блоков не улучшили score 8.74464.
Первый процесс занял 366.87 s, продолжение 137.06 s; вместе около 8 min 24 s.
Всего **64768 фактических учебных шагов** упрощённой модели, как у полного
предыдущего опыта с продолжением. Конечный счётчик ветки 52992: восстановлен
лучший checkpoint 35328, а не последний 47104.

За оба упрощённых запуска в допуск угла/скорости попали **58 отсчётов**, максимум
подряд по-прежнему .14 s; максимальный угол 144.87°. Ни одного физического
termination, успешных детерминированных условий 0/6. Продолжение полного
контроля также не улучшило его лучший результат. Это отрицательный результат
гипотезы «одного устранения этих трёх процессов достаточно для освоения
удержания»: ранний прогресс быстрее, но полезный навык не получен. Он не
доказывает, что задержки/упругость не влияют или GAE является единственной
причиной. Награда за позу и инерция тела сохраняют временную задачу и при
мгновенной активации. Отчёт второй ветки —
`runs/d1_actuator_ablation_continued_comparison.json`.

В новых NPZ сохраняются отдельные конечные наблюдения эпизодов. Независимая
inline-проверка первого rollout восстановила все семь timeout-bootstrap из
исходной сети и этих наблюдений: максимальная ошибка buffer reward
`2.234e-9`, конечный rollout value совпал точно. Оба экспериментальных initial
checkpoints загружаются через `load_ablation_controller` и отвергаются обычным
`load_controller` из-за отдельного physical fingerprint. Отчёт
`runs/d1_actuator_ablation_bootstrap_check.json`.

Финальная проверка четырёх экспериментальных checkpoints (лучшие обеих
упрощённых веток, последний block 6 и полный контрольный block 1) подтвердила
загрузку с правильной физикой и отказ обычного runtime. SHA всех 44 новых
упрощённых rollout совпали с отчётами; initial policy и нормализатор точно
совпадают с необученным источником. Запись —
`runs/d1_actuator_ablation_final_check.json`. Новые веса/данные остаются в
игнорируемом `runs/`, текущий demo controller не заменён.

Базовый физический SHA остаётся
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Упрощённая физика имеет отдельный fingerprint, включая actuator source и
точное описание режима. Это один фиксированный seed и пакет из трёх
упрощений; результат не разделяет их вклады и не устанавливает анатомическую
достоверность или готовность нового демо. Программа —
[movement-curriculum.md](movement-curriculum.md#диагностическое-сравнение-приводов--2026-11-04).

## Разбор фактического поэтапного обучения — 2026-11-03

После запроса владельца разобраны исходные сохранённые буферы и checkpoints,
без `model.learn`, optimizer updates или новых весов. Выполнены:

```bash
.venv/bin/python3 scripts/audit_movement_training.py \
  > runs/d1_movement_training_audit.log 2>&1
.venv/bin/python3 scripts/audit_movement_replay.py \
  > runs/d1_movement_replay_audit.log 2>&1
.venv/bin/python3 -m py_compile scripts/audit_movement_training.py scripts/audit_movement_replay.py
git diff --check
```

Команды завершились с кодом 0. Первый скрипт прочитал **44 настоящих rollout /
64768 учебных шагов**, измерил фазовые награды/advantage, изменение log-prob
после 22 блоков, веса/латенты/разброс восьми checkpoints на общем наборе
состояний. Пересчёт GAE в float64 на всех буферах: максимальная ошибка
`1.093e-6` в учебном масштабе, в пределах float32. Сверены returns, флаги
границ эпизодов, timeout и конечный rollout bootstrap. Отдельные terminal
observations auto-reset не записаны, поэтому этот аудит не пересчитывает
внутренние timeout-bootstrap независимо от сохранённых buffer rewards.
Нормализованный знак advantage иллюстрируется 64 новыми перестановками
minibatches; исторические PPO-перестановки не восстановлены. Второй запуск
этого скрипта после уточнения float64-пересчёта не делал физических шагов.

Второй скрипт выполнил **2272 новых физических управляющих шага**:
400 шагов полного replay двух эпизодов, 672 шага повторения их префиксов
и 1200 шагов двенадцати двухсекундных продолжений. Сеть заморожена.
Все 400 исходных наблюдений совпали без численного расхождения; награды
согласованы до `2e-6`. Источник — настоящий rollout до обновления block 13;
восстановленные old log-prob отличаются максимум на `1.431e-5`.
Шесть ветвей каждого состояния имеют одинаковый hash начального наблюдения
и проверенные префиксы. Импульсы проходят через обычные мышечные команды,
задержку, активацию и сухожилия, без подмены torque или payload.

Из 25.47°/+35.19°/s средняя команда сети даёт перелёт к 143.57° за 2 s.
Ослабление сгибателей на .05 в течение 200 ms даёт через .5 s 30.97°/+4.16°/s,
но после возврата сети рука снова разгоняется. Из 29.91°/+1.50°/s средняя
команда сети опускает руку к 19.43°, тогда как эвристика удерживает 30.01°.
Накопленный GAE в рассмотренных ветвях предпочитает физические улучшения;
одношаговый TD иногда имеет противоположный знак. Продолжения детерминированы,
а V относится к стохастической policy: это физические сравнения, не точный Q.
Ограниченные 2-секундные возвраты не включают последующие последствия.

Отчёты с source hashes: `runs/d1_movement_training_audit.json` и
`runs/d1_movement_replay_audit.json`. Чтение/проверки исходных ZIP, сохранённых
нормализаторов и physical fingerprint подтвердили неизменность исходных
артефактов. Подробная интерпретация и границы выводов —
[controller-learning-review.md](controller-learning-review.md#поэтапное-движение-фактические-данные).
Полный pytest не повторялся: в этом разборе изменены только диагностические
скрипты и документация, core dynamics/reward/observations/serialization прежние.

## Поэтапное обучение движения — 2026-11-03

Реализованы фиксированные ступени `myo.movement_curriculum` и runner
`myo.train_movement`: переход после двух полных успешных проверок, сохранение
лучшего результата, остановка по плато/бюджету, фактические rollout и строгая
проверка совместимости продолжения. Физика, direct-Beta action mapping,
формула reward и PPO/GAE не менялись. Программа и результаты —
[movement-curriculum.md](movement-curriculum.md).

Выполнены команды:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train_movement --output-dir runs/d1_movement_curriculum \
  > runs/d1_movement_curriculum.log 2>&1
.venv/bin/python3 -m myo.train_movement \
  --resume runs/d1_movement_curriculum/stage_0_best.zip \
  --output-dir runs/d1_movement_curriculum_continued \
  > runs/d1_movement_curriculum_continued.log 2>&1
.venv/bin/python3 -m py_compile src/myo/movement_curriculum.py src/myo/train_movement.py tests/test_movement_curriculum.py tests/test_train_movement.py
git diff --check
```

Первый pytest в sandbox упёрся в `PermissionError` существующего теста loopback
UDP. Повтор полного pytest вне ограничения sandbox: **86 passed, 2 warnings
in 15.56 s**, exit 0. Это включает три проверки новых сценариев/runner:
холодное причинное начало, непрерывность физики при смене команды, отказ gates
при пассивной опоре/пролёте/неполном окне и совместимость resume. Два прежних
предупреждения SB3 относятся к нормализованному Box. Компиляция и
`git diff --check` также завершились с кодом 0.

Первый учебный процесс: exit 0, **47104 шага / 32 rollout / 457.89 s**,
`stage_budget_exhausted`. Лучшая оценка первого этапа улучшилась с 14.86343
до 9.68471 на шаге 41216, но успешных условий оставалось 0/6. На конце бюджета
были только три блока без значимого улучшения, поэтому выполнено продолжение
из лучших весов. Оно завершилось exit 0, **17664 новых шага / 12 rollout /
173.80 s**, `stage_plateau`: шесть блоков не улучшили исходную лучшую оценку.
Суммарно выполнено **64768** учебных шагов; конечный счётчик ветки — 58880,
поскольку продолжение восстановило block 14, а не последний block 16.
Этапы 1–5 не запускались. Успешной новой модели для демо нет.

В лучшей проверке без шума конечные углы 19.59–21.44° вместо цели 30°.
Отдельным вызовом `evaluate_movement` из inline Python проверены zero и
`baseline_action`: по шесть полных 4-секундных эпизодов, **2400 физических
управляющих шагов суммарно**, без optimizer и подготовки учебных стартов.
Эвристика прошла 6/6 (конечный угол около 29.99°), zero 0/6 (17.17°).
Отчёт `runs/d1_movement_curriculum_feasibility.json`.

Два разбора NPZ настоящего обучения, без новых симуляций, подтвердили посещение
углов выше пассивной поддержки и большие перелёты. Первый запуск: максимум
144.987°, выше 25° на 4.908% шагов; продолжение: максимум 145.037°, выше 25°
на 7.841%. В допуски угла ±3° и скорости ≤5°/s попали 32 и 13 отсчётов
соответственно. Самые длинные непрерывные серии — 0.12 s и 0.06 s; границы
эпизодов учтены. Отчёты `runs/d1_movement_curriculum_discovery.json` и
`runs/d1_movement_curriculum_continued_discovery.json`. Это обнаруженные краткие
состояния, а не успешное удержание и не доказательство конкретной причины плато.

Независимый пересчёт первого сохранённого rollout подтвердил GAE и returns
с максимальными расхождениями `6.48e-8` и `6.41e-8`; все массивы конечны.
Конечный bootstrap проверен по сохранённому наблюдению и исходной сети.
Ограничение: отдельные terminal observations при auto-reset не записаны,
поэтому внутренние timeout-bootstrap нельзя независимо пересчитать только
из NPZ. EV в отчётах относится к bootstrapped targets и сама по себе не
устанавливает верное ранжирование действий.

Финальная проверка через `load_controller` и `PPO.load` загрузила лучшие
checkpoints обоих запусков и последний block 6 продолжения. Совпали ZIP SHA,
счётчики, curriculum descriptor и fingerprints исходников runner, политики,
наблюдений и физики. Запись —
`runs/d1_movement_curriculum_final_artifact_check.json`; новых физических шагов
или обновлений весов эта проверка не делала. Физический SHA остался прежним:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Новые веса и учебные данные сохранены только в игнорируемом `runs/`.

## Копии actor: одно ограниченное обновление GAE/MC — 2026-11-03

После согласия пользователя на короткий опыт выполнены:

```bash
.venv/bin/python3 scripts/audit_mc_actor_update.py
.venv/bin/python3 -m py_compile scripts/audit_mc_actor_update.py
git diff --check
```

Все команды завершились с кодом 0. Основной запуск занял 62.81 s:
3 учебных и 12 проверочных 10-секундных эпизодов, **7500 управляющих шагов**.
Условия — исходное упражнение 20→75°, 1 kg, trigger/capacity=1; small block 3
выбран до сбора данных. Учебные seeds 0/1/2, проверочные 10/11/12 плюс
детерминированный прогон исходной и двух изменённых копий.

В памяти выполнены реальные actor-only optimizer steps, critic заморожен.
GAE(.95) и `MC_return - V_old` используют одинаковые свежие данные, исходные
веса/Adam и порядок minibatches. В обеих ветках **16 обновлений из 24**:
KL early stop перед 17-м. Это не завершённая эпоха и не длительное обучение.
Косинус градиентов .819; знак нормализованного advantage различается на 29.3%
отсчётов. Средний проверочный scaled discounted return: исходная −1.71105,
GAE −1.70787, MC −1.71454. Удержаний цели нет; deterministic около 15°.

Ограничения: конец 10 s объявлен настоящим терминальным концом диагностического
задания, с `V_terminal=0`, а исходный critic обучался с timeout-bootstrap.
Свежие данные содержат лишь микроподъёмы 1.19–2.72° у упора, не полноценное
полезное движение. Сохранены minibatch-нормировка и старый импульс Adam;
clipping применяется только к actor. Три проверочных seed не устанавливают
превосходство метода или способность обучиться на успешных подъёмах.

Отчёт `runs/d1_mc_actor_update_audit.json`, свежие данные в соседнем NPZ.
Повторным независимым пересчётом проверены все 1500 MC-return/advantage,
число проверочных эпизодов, SHA скрипта, исходных ZIP/metadata и физики.
Физический SHA прежний:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Исходные веса, critic и буферы неизменны; новые weight-файлы не сохранялись.
Полный pytest не перезапускался: core dynamics/reward/serialization не менялись.
Разбор опыта и источники по будущей иерархии —
[controller-learning-review.md](controller-learning-review.md).

## Нагрузка и обнаружение полезных действий — 2026-11-03

Выполнена дополнительная диагностика без обучения, шагов optimizer, изменения
physics/reward, конфигураций и checkpoints. Подробный разбор и ограничения —
[controller-learning-review.md](controller-learning-review.md).

Фактические команды:

```bash
.venv/bin/python3 scripts/audit_rest_reward.py
.venv/bin/python3 scripts/audit_excitation_barrier.py
.venv/bin/python3 scripts/audit_exploration_effort.py
.venv/bin/python3 -m py_compile scripts/audit_rest_reward.py scripts/audit_excitation_barrier.py scripts/audit_exploration_effort.py
git diff --check
```

Первый процесс остановлен Ctrl-C, **exit 130**, после сохранения двух полных
наборов zero/heuristic. Его первоначальный default включал ещё два контроллера;
ни один дополнительный NN-эпизод не выполнен. В окончательном скрипте default
содержит только zero/heuristic, повторных физических прогонов не было.
Оба набора завершили по 18 упражнений / 14700 шагов: **29400 шагов суммарно**.
Суммы проверены по сохранённым NPZ; использована компактная награда на каждом
шаге, не исходные tracking-компоненты базовой среды. Средняя raw-награда по
времени −1.66033 у zero и +0.31963 у heuristic; последняя лучше во всех 18
парных эпизодах также по конечному дисконтированному возврату с gamma=0.99.

Импульсный аудит завершился успешно: **54 импульса + 11 контролей**, каждый
с 1 s пассивной подготовки и 2 s наблюдения; **9750 управляющих шагов**,
124.6 s wall time. Все 65 проб прошли полностью без физических/численных
срывов. Внутри каждой массы совпадают хеши начального состояния, мышц, очереди
и истории. Массы 0.25/1/2 kg задавались при reset отдельных диагностических
эпизодов. Для 1 kg команда сгибателям 0.3 на 500 ms дала максимум 81.68° при
нулевых разгибателях и 17.94° при команде разгибателям 0.1. Даже импульс 0.1
на 20 ms дал небольшое улучшение угла и фактической награды относительно покоя.
Эти примеры не устанавливают вероятность случайного открытия или навык удержания.

Аудит усилий использовал только пять сохранённых frozen-probes, без новой
физики. На каждом рассмотрено 2300 отсчётов после первых 0.5 s и при цели >15°.
Сверены хеши NPZ/checkpoints и порядок наблюдений; восстановленные средние
policy совпали с записанными до `9.84e-7`. Строгие пороги одновременных команд
не объявляются необходимыми условиями движения; команды, активации и полное
натяжение сухожилия анализируются раздельно.

Отчёты: `runs/d1_rest_reward_audit.json` (и два NPZ),
`runs/d1_excitation_barrier_audit.json`, `runs/d1_exploration_effort_audit.json`.
Компиляция трёх скриптов и `git diff --check` — код 0. Подтверждены прежний
физический SHA `bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`
и SHA всех initial/four-block checkpoints обеих сетей. Полный pytest не
перезапускался: изменения касаются диагностических скриптов и документации.

## GAE и случайно найденные улучшения — 2026-11-03

Продолжена диагностика без обучения, изменения reward/физики и шагов optimizer.
Успешно выполнены:

```bash
.venv/bin/python3 scripts/audit_training_records.py --replay-first
.venv/bin/python3 scripts/audit_gae_targets.py
.venv/bin/python3 scripts/audit_exploration_discovery.py
.venv/bin/python3 -m py_compile scripts/audit_training_records.py scripts/audit_gae_targets.py scripts/audit_exploration_discovery.py
.venv/bin/python3 -m pytest -q tests/test_compact_protocol.py::test_fixed_protocol_cycles_conditions_and_preserves_physics_across_commands
git diff --check
```

Отчёты: `runs/d1_training_records_audit.json`, `runs/d1_gae_target_audit.json`,
`runs/d1_exploration_discovery_audit.json`; пошаговые массивы сохранены рядом
в NPZ. Компиляция трёх скриптов и `git diff --check` — код 0. Полный pytest
повторно не запускался: проверены диагностические скрипты с замороженными весами.
Существующий тест соответствия команд и награды — **1 passed in 2.23 s**.
Итоговая проверка SHA подтвердила неизменность физики и всех 10 checkpoints;
хеши двух скриптов с записанным `script_sha256` совпадают с их отчётами.

Из пересекающихся Monitor-буферов checkpoints восстановлены **144 исходные
суммарные награды завершённых эпизодов для каждой архитектуры**: 117600 шагов
и ещё 160 шагов незавершённого эпизода дают 117760. Это подлинные агрегаты
обучения, но не пошаговые траектории. Первый сбор отдельно воспроизведён из
initial-checkpoint: по 1472 шага, **2944 суммарно**, без `model.learn`;
все сохранённые статистики первого rollout совпали. Реконструкция не выдаётся
за найденную запись исходной траектории и не восстанавливает поздние обновления.

Проверка реального SB3 collector на шести синтетических переходах подтвердила
обработку termination, truncation и границы buffer: максимальная ошибка GAE
`7.90e-8`. В каждом реконструированном первом rollout независимо проверены
1471 внутренних равенства GAE, максимальная ошибка `3.32e-8`. Единственная
поправка к награде для timeout находится на шаге 1449. Последнее равенство
буфера отдельно не проверено: `last_value` реконструкции не сохранялся;
этот путь покрыт синтетической проверкой collector.
На тех же ранее сохранённых контрфактических траекториях сравнили
lambda 0.9/0.95/0.99/1.0. При горизонте 2 s первые три значения сохраняют
неверный знак сравнения во всех шести парах; lambda=1 совпадает с направлением
реальной награды в 6/6. При 0.5 s даже lambda=1 ошибается в 5/6 из-за конечного
bootstrap. Это пересчёт оценок, **не результат обучения с новой lambda**;
равенство GAE(1) возврату с bootstrap является алгебраическим тождеством.

Исследование случайных действий повторно использовало четыре набора
initial/final из предыдущей диагностики и собрало только шесть промежуточных
checkpoints: **14700 новых физических шагов**, один seed, по три номинальных
упражнения. В сумме проверены 24500 шагов десяти замороженных policy.
В 23000 отсчётах после исключения первых 0.5 s reset и цели 15° нет положительной
raw-награды или устойчивого удержания 0.3 s. При этом менее отрицательная
награда и частичный прогресс встречаются: small block 3 при неизменной цели
125° поднимается **14.873→21.686° за 0.26 s**, raw-награда меняется
**−3.825→−3.476**; превышение 20° длится 0.1 s. В финальном small есть подъём
14.641→21.027° за 0.42 s, но он тоже не закрепляется в управляемом движении.

В окне последнего подъёма средняя raw-GAE положительна (+0.04425), а после
центрирования по всему диагностическому набору отрицательна (−0.9372).
Это **не фактическая нормировка PPO minibatch**. Вероятности тех же сохранённых
действий по разным checkpoints меняются в обе стороны: окно block 3 становится
менее вероятным в block 4, собственное полезное окно block 4 — более вероятным.
Следовательно, утверждение «все найденные улучшения подавляются» не подтверждено.
Сравнение вероятностей на фиксированных наблюдениях не доказывает, что именно
эти действия встретились при обучении или вызвали конкретное обновление весов.
Подробная интерпретация — [controller-learning-review.md](controller-learning-review.md).

## Диагностика без продолжения обучения — 2026-11-03

По просьбе владельца обучение не возобновлялось: выполнены чтение checkpoints,
замеры представлений и короткие физические пробы с замороженными весами.
Ни `model.learn`, ни шаги optimizer не вызывались; физика, reward и смысл
прямых возбуждений сохранены. Разбор и сопоставление с MuscleMimic —
[controller-learning-review.md](controller-learning-review.md).

Успешно выполнены:

```bash
.venv/bin/python3 scripts/audit_policy_representations.py
.venv/bin/python3 scripts/audit_policy_behavior.py --output runs/d1_architecture_behavior_audit.json
.venv/bin/python3 scripts/audit_critic_signal.py
.venv/bin/python3 scripts/audit_critic_counterfactual.py --output runs/d1_critic_counterfactual_audit.json
.venv/bin/python3 scripts/audit_stochastic_counterfactual.py --output runs/d1_critic_stochastic_counterfactual_audit.json
.venv/bin/python3 -m py_compile scripts/audit_policy_representations.py scripts/audit_policy_behavior.py scripts/audit_critic_signal.py scripts/audit_critic_counterfactual.py scripts/audit_stochastic_counterfactual.py
git diff --check
```

Компиляция пяти скриптов и проверка пробелов завершились с кодом 0. Отчёты
представлений и критика: `runs/d1_architecture_weight_audit.json` и
`runs/d1_critic_signal_audit.json`; остальные указаны в командах. Это
диагностика поведения, не новый запуск pytest или свидетельство успешного демо.
Финальная проверка также подтвердила неизменность физического SHA и всех
10 ZIP (initial + четыре блока каждой архитектуры). Контрольные суммы отчётов
сохранены в `runs/d1_learning_review_manifest.json`.

- Обе последние policy теряют статические цели 20°/45°/75°/120°, в том числе
  после 2 s реального удержания эвристикой. В 23 коротких пробах выявлена
  поддержка руки нижним ограничением при продолжающемся возбуждении мышц;
  причина короткого провала не в утомлении. При цели 75° small создаёт около
  −8.72 Nm мышечного момента, wide — −1.02 Nm, то есть разгибает руку.
  Переключение на эвристику из точно той же истории возвращает угол к
  71.33°/71.66° за 2 s без reset и изменения нагрузки.
- Веса меняются; расширение сети само по себе не устранило поведенческую
  ловушку. Общая explained variance критика относительно GAE-целей около
  0.98 скрывает показатели подъёма/опускания: **0.051/−0.790** у small и
  **−0.052/−0.603** у wide. Отрицательная explained variance при малом
  разбросе целей сама по себе не доказывает причину провала.
- Выполнены 22 сравнения действий из одинаковых физических историй с
  deterministic-продолжением, затем отдельные 9 ветвей wide из одного
  стохастически достигнутого состояния. В последней проверке использованы
  три общих массива квантилей Beta: при одиночном `flexors +0.05` фактическая
  дисконтированная награда за 2 s улучшилась во всех трёх продолжениях, а GAE
  уменьшилась; обратное вмешательство ухудшило награду, но повысило GAE.
  Это локальная ошибка ранжирования при стохастическом продолжении, не
  доказательство единственной причины неудачи. Эффект действий мал, рука
  остаётся около нижнего упора; три пробы не являются проверкой обобщения.

Для общих случайных квантилей использована имеющаяся `mpmath`: максимальный
остаток Beta CDF `1.04e-10`; контроль известных квантилей дал ошибку не более
`5.7e-12`. Новые зависимости не устанавливались. Попытка
`.venv/bin/python3 runs/plot_architecture_comparison.py` завершилась отсутствием
`matplotlib`; график не создан, анализ выполнен по числовым отчётам.

## Сравнение малой и расширенной MLP — 2026-11-02

Запущены два новых локальных CPU-опыта с seed 0: прямые Beta-команды,
`--hidden-layers 128 128` и `--hidden-layers 1024 1024 512`, каталоги
`runs/d1_architecture_small_tanh` / `runs/d1_architecture_wide_tanh`.
Команды и условия — в [bounded-controller.md](bounded-controller.md).
Tanh, reward, физика, PPO, статистики наблюдений и 18 сценариев одинаковы;
не добавлены LayerNorm, память команды или teacher-метки. Физический SHA прежний.
Изменение ширины/глубины проверяется совместно, на одном seed; вывод об общем
превосходстве архитектуры из этого сравнения не следует.

Начальная проверка `runs/d1_architecture_initial_comparison.json`:

| Policy | Обучаемых параметров, actor+critic | Среднее время deterministic-вызова |
| --- | ---: | ---: |
| 128×128 | 232845 | 0.211 ms |
| 1024×1024×512 | 4740621 | 0.826 ms |

По 500 вызовов на CPU/один поток при параллельно работающем обучении;
это локальная оценка стоимости forward, не гарантия задержки GUI.
Runtime-загрузка обоих начальных ZIP побитово сохраняет deterministic-действия.
Центрирование входов совпало; все тензоры малой начальной policy совпали
с `runs/d1_bounded_beta/initial.zip`. Метаданные сохраняют фактическую архитектуру,
runner SHA и прежние физические/action/history контракты. Снимок исходника runner
сохранён в обоих каталогах как `runner.py`.
Отдельная попытка продолжить широкий checkpoint с `--hidden-layers 128 128`
завершилась ожидаемым `ValueError` до обучения; отчёт —
`runs/d1_architecture_resume_guard.json`. `git diff --check` — без ошибок.

После добавления выбора архитектуры выполнено `.venv/bin/python3 -m pytest -q`:
**82 passed, 1 failed, 2 warnings in 19.29 s**. Единственный отказ — запрет
UDP-сокета в sandbox. Отдельный запуск
`.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`
с разрешённым loopback: **1 passed in 0.21 s**. Все 83 проверки прошли
в двух запусках; это не результат обучения.

Обе серии завершились по `plateau` на **117760 шагах**. Последние оценки:
**43.12104** для 128×128 и **43.16332** для 1024×1024×512; у обеих **0/12
движений и 0/6 проходов**. На 2026-11-03 обучение не выполняется, полезная
новая demo-policy не получена. Подробности диагностики —
[controller-learning-review.md](controller-learning-review.md).

## Отказ от интегрирования выхода сети — 2026-11-02

Предложение трактовать нулевой выход как сохранение предыдущего возбуждения
отклонено: оно вводит искусственную память команды без биологического
обоснования. Удалены residual-policy, её initializer, runtime-интеграция и тест
этого отвергнутого контракта. Исходники сохранены только в ignored
`runs/rejected_residual_design/` для происхождения экспериментальных артефактов.
Были выполнены только инициализация и проверка необученных весов, `trained_steps=0`;
обучение PPO на этой архитектуре не запускалось. Успех короткого подготовленного
удержания не является выученным навыком.

В рекомендуемом контракте действие — прямое возбуждение 0…1. Нулевая команда
проходит обычную моторную задержку и динамику активации; история остаётся
наблюдением. Физические состояния и их инерция не заменяются интегратором policy.
Предшествующая persistent Beta также добавляет искусственную динамику;
её исходник/загрузка сохранены для воспроизводимости, рекомендация убрана.

Итог уже завершённых серий (оценка меньше — лучше):

| Серия | Статус / actor-шаги | Лучшая оценка | Успешные задания |
| --- | --- | ---: | --- |
| Persistent Beta, 10 эпох | plateau / 264960 | 37.343 | 0/12 движений, 0/6 проходов |
| Persistent Beta, 1 эпоха | plateau / 117760 | 42.600 | 0/12 движений, 0/6 проходов |
| Подготовленное удержание | stage_plateau / 19136 | 9.444 | 3/18 коротких удержаний в лучшем блоке |

Лучший учебный блок удержания (13248 шагов) отдельно проверен на номинальных
холодных командах: подъём 20→75° завершился на 15.00°, опускание 75→20° —
на 15.49°, устойчивого достижения нет. Отчёт:
`runs/d1_prepared_holding/best_stage_nominal.json`.
Новая демонстрируемая policy не получена; эти серии больше не выполняются.

После удаления отвергнутой архитектуры выполнено:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
git diff --check
```

Полный запуск в sandbox: **82 passed, 1 failed, 2 warnings in 15.52 s**;
единственный отказ — `PermissionError` при создании локального UDP-сокета.
Этот же тест отдельно с разрешённым loopback: **1 passed in 0.16 s**.
Таким образом, все 83 проверки прошли в двух запусках, без изменения теста
обмена командами. `git diff --check` — без ошибок. Это проверка удаления
архитектуры и совместимости оставшихся путей, не успех обучения.

## Подготовленные состояния для обучения удержанию — 2026-11-02

Добавлены `PreparedProtocol` и `myo.train_holding`. Перед actor-эпизодом
эвристика 2 s управляет обычными мышечными командами; затем actor получает
реальное текущее состояние с сохранением fatigue/задержки/истории/времени.
В buffer идут только действия actor; teacher-меток нет. Физический SHA прежний.
Этапы и ограничения — в [prepared-curriculum.md](prepared-curriculum.md).

Выполнена физическая проба холодных/подготовленных состояний для 45°/75°/120°,
начальной и обученной persistent Beta, seed 0. В холодных двухсекундных пробах
средний settled bonus практически нулевой; после подготовки 0.025–0.074.
Это доступность полезных состояний, не успешное удержание. Отчёт и снимок скрипта
сохранены в `runs/d1_prepared_holding_probe.json`, `runs/probe_prepared_holding.py`.

```bash
.venv/bin/python3 -m myo.train_holding --output-dir runs/d1_prepared_holding
.venv/bin/python3 -m pytest -q tests/test_compact_protocol.py
.venv/bin/python3 -m pytest -q
```

Целевой набор: **8 passed in 6.73 s**. Полный: **83 passed, 2 warnings in
37.77 s**, с разрешённым UDP loopback. Новая регрессия сравнивает handoff с
непрерывным прогоном, сохраняет изменившуюся capacity и фактическую историю,
проверяет порядок открытия команды и запрещает teacher при actor-шагах.
Предупреждения SB3 прежние. Наличие зелёных тестов не означает освоения навыка.

Первые четыре блока короткого удержания (1472/2944/4416/5888 actor-шагов)
дали учебные оценки **14.595/13.661/12.503/11.695**, успешных коротких
проверок **0/3/2/1 из 18**. Бонус >0.5 встречался примерно в 13–14% учебных
шагов. Это ещё полусекундные подготовленные упражнения; main cold-проверка
ими не заменяется. Это промежуточная запись; окончательный статус —
`stage_plateau` на 19136 actor-шагов (см. итог выше и `summary.json`).

Контроль с одной эпохой PPO завершился по **плато** на **117760 шагах**:
оценки 43.190/43.147/42.939/42.600, во всех блоках 0/12 движений и 0/6 проходов.
Уменьшение повторных обновлений само по себе не дало движения. Контроль с
десятью эпохами на 176640 шагах дал 37.551, также 0/12 и 0/6; номинальный
подъём заканчивается на 17.56°. Улучшение общей оценки не означает
освоения подъёма. Контроль затем завершился плато на 264960 шагах;
окончательные показатели приведены выше.

## Ограниченные возбуждения и авторегрессионное исследование — 2026-11-02

Добавлены `BetaExcitationPolicy` и `PersistentBetaPolicy`: пробы сразу лежат
в (0,1), deterministic-действие равно среднему распределения физических
возбуждений. У второго варианта среднее условной пробы зависит от предыдущей
команды в наблюдении; log-probability при replay использует ту же записанную
историю. Это часть policy, а не внешний фильтр или изменение динамики мышц.
Схема, параметры и команды — в [bounded-controller.md](bounded-controller.md).

Фактически запущены:

```bash
.venv/bin/python3 -m myo.train_bounded --output-dir runs/d1_bounded_beta
.venv/bin/python3 -m myo.train_bounded --persistence 0.9 \
  --output-dir runs/d1_bounded_persistent_beta
```

В обоих случаях обучение с нуля по физическим результатам, без teacher-меток,
CPU/один поток/seed 0, прежние 18 упражнений. Физический SHA остаётся
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Reward/value масштабированы на 0.01, входы центрированы по прежним обучающим
целым эпизодам, rollout 1472, minibatch 64, lr=0.0003, GAE lambda=0.95,
gamma=0.99, до 10 эпох, target KL=0.02. Исходная награда и критерии не менялись.

Независимая Beta после 29440/58880 шагов дала оценку **43.213/43.148**, оба раза
0/12 движений и 0/6 проходов. Серия остановлена для переработки исследования,
статус `stopped_for_exploration_redesign`, а не формальное плато. Последний
полный checkpoint — 58880; последний завершённый rollout до прерывания —
73600. Эти дополнительные несохранённые шаги не входят в выбранные веса.
Начальные номинальные подъём/опускание также проверены: оба закончились около 15°.

Физическая проба необученного авторегрессионного варианта на том же seed 0
посетила 99.40° в 10-секундном подъёме при persistence=0.9; при 0.97 максимум
59.06°. Это охват, не освоение команды. Отчёт — ignored
`runs/d1_persistent_beta_coverage.json`, использованный скрипт сохранён рядом.
Коэффициент 0.9 обеспечивает связь около 190 ms; он также меняет deterministic
динамику policy, поэтому сравнение не изолирует только случайный шум.

Targeted-команды `.venv/bin/python3 -m pytest -q tests/test_policy_beta.py`:
сначала **2 passed in 2.19 s**, после авторегрессионного варианта —
**3 passed in 3.59 s**. Полный набор после двух вариантов — **82 passed,
2 warnings in 46.60 s** с разрешённым UDP loopback. До этого независимая
версия дала **81 passed, 2 warnings in 33.26 s**; обычный sandbox блокировал
один UDP-тест (`80 passed`, `PermissionError` при создании сокета), поэтому
набор повторён с разрешённым локальным loopback, без изменения тестов.

Регрессии проверяют допустимость проб/совпадение среднего, сохранение
существенных возбуждений у расслабления, конечные likelihood/градиенты,
обновление PPO и перенос checkpoint. Для условного распределения дополнительно
проверены восстановление предыдущей команды из нормализованного наблюдения и
совпадение log-probability при перемешанном replay. Вручную проверены runtime
обеих policy, отказ при неверном/отсутствующем SHA и при подмене коэффициента
авторегрессии. Эти проверки не являются доказательством освоения движения.

После усиления runtime-проверки коэффициента/привязки истории полный набор
повторён: **82 passed, 2 warnings in 39.17 s**. `git diff --check` — без ошибок.

Дополнительное сравнение числа эпох:

```bash
.venv/bin/python3 -m myo.train_bounded --persistence 0.9 --epochs 1 \
  --output-dir runs/d1_bounded_persistent_one_epoch
```

Начальные 21 тензор двух авторегрессионных вариантов совпали побитово;
сравнение сохранено в `runs/d1_bounded_epoch_initial_comparison.json`.
У варианта с десятью эпохами после первого блока Adam выполнил 3433 шага,
у прежнего gSDE mixed на таком же физическом бюджете — 295. Поэтому отдельно
проверяется уменьшение повторного использования rollout; это гипотеза,
а не доказанная причина провала. Награда, seed, физика и критерии одинаковы.

На момент прерывания рабочей сессии варианты ещё выполнялись. У десяти эпох
полные проверки на 29440/58880/88320 шагах дали **42.787/42.921/42.870**,
все 0/12 движений и 0/6 проходов; последний наблюдавшийся rollout — 111872.
У одной эпохи первая полная проверка на 29440 дала **43.190**, также 0/12
и 0/6; собран блок до 58880, его оценка ещё выполнялась. Это промежуточные
результаты, не окончание серий и не полезный демонстрационный контроллер.
Итоговый статус/отчёты следует читать в `summary.json` соответствующих
каталогов: runner автоматически останавливается при готовности или плато.

## Локальная проверка удержания и распределения действий — 2026-11-02

Выполнен `scripts/probe_policy_holding.py` для
`runs/d1_feedback_refine/cycle_02.zip` и `runs/d1_feedback_mixed/cycle_02.zip`.
На каждом checkpoint проверены номинальные подъём/опускание по 10 s:
детерминированная policy, переключение на эвристику через 5 s, эвристика с начала.
Команды и физика сохранены, обучение не выполнялось. У первых двух вариантов
совпали хеши последовательностей наблюдений до переключения. Полные команды
и ограничения — в [ppo-diagnosis.md](ppo-diagnosis.md).

У refine переключение повысило среднюю награду последних 2.5 s
с −1.202 до +0.910 в подъёме и с −0.252 до +0.897 в опускании; конечные углы
74.94° и 19.84°. Это проверка доступной лучшей альтернативы, не имитационное
обучение. У нижнего ограничителя сырые средние двух сгибателей ≈−0.464/−0.440
при σ≈0.1: вероятность возбуждения >0.05 составляет ≈1.31e−7/4.98e−7 на
посещённых наблюдениях. Исследование после обрезания здесь сильно ограничено.
Эти маргинальные вероятности не означают независимых проб во времени.

Отчёты — ignored `runs/d1_feedback_holding_probe.json` и
`runs/d1_feedback_mixed_holding_probe.json`. Исходники dynamics, наблюдений,
reward, checkpoint/runtime и защищённой policy не изменялись; для добавленного
диагностического скрипта проверено фактическое выполнение. Предыдущий полный
набор из 79 тестов не повторялся. `git diff --check` — без ошибок.

## Диагностика PPO: шум, окно обновлений и удержание — 2026-11-02

Выполнены семь локальных CPU-серий `scripts/probe_ppo_feedback.py`, seed 0,
по 29440 новых управляющих шагов. Пять стартовали с общего начального actor/critic,
два продолжили один checkpoint с 29440 до 58880. Физика, груз 1 kg, задержки,
сухожилия, 18 фиксированных упражнений и критерии готовности сохранены.
Полные команды и ограничения — в [ppo-diagnosis.md](ppo-diagnosis.md).

| Опыт | Итоговая оценка (меньше лучше) | Движения / проходы |
| --- | ---: | --- |
| Обычный gSDE, 20 ms, rollout 128 | 43.380 | 0/12, 0/6 |
| Обычный gSDE, 200 ms, rollout 128 | 45.551 | 0/12, 0/6 |
| Unit-latent gSDE, 200 ms, rollout 128 | 40.394 | 0/12, 0/6 |
| Unit-latent gSDE, 200 ms, rollout 1472 | 27.550 | 0/12, 0/6 |
| Продолжение предыдущего с прежним шумом | 29.996 | 0/12, 0/6 |
| С нуля, rollout 1472, GAE lambda=1 | 38.961 | 0/12, 0/6 |
| Продолжение mixed с σ=0.1 | 23.980 | 0/12, 0/6 |

У обычного gSDE фактическая медиана σ выросла до ≈1.79/2.07. Нормирование
признаков только для шума удержало σ≈0.54; проверены выборка и log-probability.
Увеличение rollout улучшило RMSE номинального прохода ≈62→29°, но одновременно
уменьшило число Adam-обновлений 1142→295, поэтому механизм эффекта не изолирован.
У лучшего итогового варианта конец номинального подъёма 77.61° при цели 75°,
но RMSE последних 5 s 35.29°, установления нет. Опускания упираются примерно
в 14.9°. Ни один из этих checkpoint не признан готовым для демо.

Дополнительно выполнены физические пробы корреляции шума, реакции на разные
команды из общего префикса и трёх декодеров действия. Смена декодера не дала
устойчивого управления. Отчёты и снимки скриптов находятся в ignored `runs/`.
Старые демонстрационные веса не заменялись; GUI/Unreal не проверялись.

Побитово проверены общие начальные тензоры обычных вариантов, пары unit/mixed,
восстановление весов/Adam в продолжении. Между двумя продолжениями до обучения
различается только `log_std`; Adam совпадает полностью. Физический SHA не изменён.
Unit-checkpoint загружается через `myo.runtime.load_controller`, выдаёт 6 действий.
Неверный и отсутствующий SHA исходника exploration отвергаются. Старый runner
`myo.continue_compact` теперь отвергает reward_scale≠1 вместо молчаливой потери
масштаба награды; для таких опытов используется runner с восстановлением настроек.

Фактически выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_compact_protocol.py
.venv/bin/python3 -m pytest -q
git diff --check
```

Результат целевого набора — **7 passed in 6.39 s**; полного — **79 passed,
2 warnings in 57.73 s**, с разрешённым локальным UDP loopback. Предупреждения
SB3 о Box прежние. Добавлены регрессии сохранения амплитуды/выборки/likelihood
при масштабировании latent и запрета терять reward_scale при resume.
Диагностические серии завершены по бюджету сравнения, не по критерию сходимости.

## Контролируемая диагностика PPO — 2026-11-02

Выполнены `scripts/diagnose_compact_ppo.py` (сбор 14720 шагов без обновлений,
обучение critic на фиксированных целях, измерение градиентов), две серии
`--phase online --case baseline/scaled` по 14720 шагов и исследование
`--phase exploration`, `exploration-wide`, `exploration-fast-wide`.
Это один seed 0 и прежняя физика, без teacher-меток.
Команды, методика, версии и результаты — в [ppo-diagnosis.md](ppo-diagnosis.md).

На одинаковых данных после 200 обновлений EV critic на отложенных целых
эпизодах равна 0.008 у исходного варианта и 0.836 при масштабе целей 0.01.
Контрольный PPO точно воспроизвёл все веса прежнего smoke checkpoint.
Масштабирование награды/value уменьшило насыщение critic со 100% до 10.86%,
медианная EV последних 20 rollout выросла с ≈0 до 0.222. При этом подъём
20→75° всё ещё не освоен. Общий gradient clipping на первом пакете не
оказался единственной доказанной причиной; исследование углов начальным
Gaussian-actor оказалось очень слабым. С σ≈0.135 проход доходит лишь до 18–20°.
Увеличение одной длительности или одной амплитуды шума почти не расширило
проход; при σ≈0.541 и сохранении случайной компоненты на 200 ms тот же
необученный actor достигает 146.01°. Это охват состояний, не успешное tracking.
Старые checkpoints не менялись.

Артефакты — `runs/d1_ppo_diagnosis/`, диагностические веса без v2 metadata
не предлагаются для демо. Полный набор `.venv/bin/python3 -m pytest -q`:
**77 passed, 2 warnings in 49.90 s**, с разрешённым локальным UDP loopback.
Предупреждения SB3 о диапазоне Box прежние. Тесты не устанавливают качество
управления; для него выполнены отдельные физические прогоны, описанные выше.

## Продолжение компактного PPO до результата или плато — 2026-11-02

Добавлен `myo.continue_compact`: продолжение полного PPO checkpoint с actor,
critic, состоянием Adam и счётчиком шагов, проверками после каждых двух циклов,
сохранением каждого блока и лучшего оценённого варианта. Награда, физика,
гиперпараметры и фиксированный набор упражнений этой серии не менялись.
Seed остаётся 0; обучение локальное, headless, CPU, один поток PyTorch.
Критерии готовности/плато приведены в [evaluation.md](evaluation.md).

Фактически запущены:

```bash
.venv/bin/python3 -m myo.continue_compact \
  --controller runs/d1_compact_ppo_smoke.zip \
  --output-dir runs/d1_compact_continued --block-cycles 2 --patience 3
.venv/bin/python3 -m myo.continue_compact \
  --controller runs/d1_compact_continued/block_001.zip \
  --output-dir runs/d1_compact_resumed --block-cycles 2 --patience 3
.venv/bin/python3 -m pytest -q
```

Второй запуск — восстановление после прерывания рабочей сессии. В первом
сохранён и оценён checkpoint на 44160 шагах; лог оборвался на 69376 шагах
внутри следующего блока, который не успел сохраниться. Эти несохранённые
25216 шагов не входят в восстановленную модель. Старые веса/логи/отчёты
оставлены в `runs/d1_compact_continued`, его summary отмечен `interrupted`.
Второй запуск восстановил веса и оптимизатор с 44160, начал новый физический
эпизод с seed 0; это не побитовое продолжение потерянного RNG/состояния среды.
Между последующими блоками состояние обучения сохраняется.

Отдельно проверена загрузка исходного optimizer: 13 состояний параметров,
Adam step=638, сумма норм `exp_avg` ≈0.54648, то есть накопленные моменты
не обнулены. При первом пробном старте проверка metadata остановила процесс
до обучения из-за сравнения JSON-списков с Python-кортежами; сравнение приведено
к единому JSON-представлению без ослабления проверки содержимого протокола.

Серия завершилась автоматически со статусом **`plateau`** на **161920 шагах**
(около 11 циклов набора в сохранённой цепочке весов). Три блока после 73600
не дали накопленного улучшения хотя бы 2% от опорной оценки 43.467.
Процесс обучения завершился с кодом 0; дальнейшие обновления не запускались.

Итоговые результаты:

| Шагов в checkpoint | Оценка, меньше лучше | Одиночные движения | Проходы |
| ---: | ---: | ---: | ---: |
| 14720, исходный | 81.564 | 0/12 | 0/6 |
| 44160 | 78.945 | 0/12 | 0/6 |
| 73600 | 43.467 | 0/12 | 0/6 |
| 103040 | 43.677 | 0/12 | 0/6 |
| 132480, лучший | 43.429 | 0/12 | 0/6 |
| 161920, последний | 43.482 | 0/12 | 0/6 |
| Эвристика, та же физика и упражнения | 5.791 | 12/12 | 6/6 |

Снижение средней ошибки на 73600 не означает освоение команды: при подъёме
и опускании рука заканчивает около 14.85°, возле нижнего упора. На 44160 подъём
с trigger=1/capacity=1 заканчивался на 21.33°, опускание — на 143.71°.
У лучшего варианта оба движения заканчиваются на 14.894°, у последнего —
на 14.835°. Все оценённые эпизоды завершены, но это не успешное управление:
в последней оценке пик реакции нижнего joint limit достиг 91.93 Nm.

Лучший checkpoint — `runs/d1_compact_resumed/best.zip`, копия `block_003.zip`,
в паре с `.zip.metadata.json`; SHA:
`dee59144ff0cbfb3ab849ae93eec666b81efc518f1323bc53e4bfcb70841b57b`.
Последний `block_004.zip` имеет SHA:
`054a61ecbcf3ee25f75334ff5b85503d2278882861cd1a9c95bd67b9b34df71b`.
Оба проверены через `myo.runtime.load_controller`: hash/контракт совместимы,
обычный actor выдаёт шесть возбуждений. Это проверка загрузки, не качества
поведения. Все веса и отчёты остаются локальными в ignored `runs/`.
`runs/d1_compact_resumed/summary.json` содержит критерии, историю и причину
остановки; `evaluation_000.json`…`evaluation_004.json` — полные сценарии.

Для диагностики без обновлений весов выполнены локальные скрипты:

```bash
.venv/bin/python3 /tmp/myo_probe_compact_policy.py \
  runs/d1_compact_ppo_smoke.zip runs/d1_compact_continued/policy_probe_parent.json
.venv/bin/python3 /tmp/myo_probe_compact_policy.py \
  runs/d1_compact_continued/block_001.zip runs/d1_compact_continued/policy_probe_001.json
.venv/bin/python3 /tmp/myo_probe_compact_policy.py \
  runs/d1_compact_resumed/block_001.zip runs/d1_compact_resumed/policy_probe_001.json
.venv/bin/python3 /tmp/myo_probe_compact_policy.py \
  runs/d1_compact_resumed/best.zip runs/d1_compact_resumed/policy_probe_best.json
.venv/bin/python3 /tmp/myo_compare_compact_rewards.py
```

Копии этих экспериментальных скриптов сохранены в ignored-каталоге
`runs/d1_compact_resumed/`. Первый собирает все 2450 наблюдений первых трёх
упражнений (trigger=0.3, capacity=1), измеряет скрытые слои/выходы сохранённой
сети и отдельно сравнивает команды 20°/75°/125° при одинаковой начальной позе.
Второй сравнивает фактические слагаемые reward actor и эвристики на этих же
трёх упражнениях; он не использует действия эвристики как обучающие метки.

Измеренные признаки проблемы:

- Уже у исходного checkpoint весь второй Tanh-слой critic имеет `abs(output)>0.99`.
  На 2450 состояниях предсказанная ценность меняется лишь от −33.19603 до
  −33.19402. На 44160 — от −81.01779 до −81.01753, на 73600 — от −99.20367
  до −99.20338. В журнале PPO `explained_variance` близка к нулю.
  У выбранного лучшего checkpoint на 132480 этот признак сохраняется:
  99.85% значений первого скрытого слоя critic и 100% второго имеют
  `abs(output)>0.99`, ценность лежит в диапазоне −147.69704…−147.69688.
- Во всех 916 записях `explained_variance` возобновлённой серии абсолютное
  значение <0.001. Из 920 PPO rollout в 877 обновления закончились раньше
  десяти эпох из-за ограничения KL. Это остановка отдельного обновления,
  не причина завершения всего процесса: вся серия остановилась по оценке поведения.
- На 44160 детерминированные возбуждения BICshort и всех трёх трицепсов
  обрезаются до нуля на всём измеренном участке. На 73600 режим изменился:
  BIClong/BRA обнулены, TRImed обрезается до 1 примерно на 97.5% наблюдений.
  Это режимы почти постоянного управления, а не успешное слежение за целью.
  У лучшего checkpoint BIClong и TRImed равны 1 на всём измеренном участке,
  BRA равна 0, TRIlat обрезается до 1 примерно на 91.9% наблюдений.
- На 73600 средняя награда actor за шаг равна −2.614/−2.410/−0.715 для
  прохода/подъёма/опускания, у эвристики +0.093/+0.648/+0.655 соответственно.
  Следовательно, на этих упражнениях текущая награда предпочитает правильное
  движение упору. Это не доказывает оптимальность самой функции награды.

Насыщение critic и обрезание выходов измерены; их роль в срыве оптимизации,
масштаб returns и соотношение обновлений actor/critic требуют отдельного
контролируемого опыта. Из этих данных нельзя заключать, что проблема в силе
мышц, нехватке числа нейронов или принципиальной неспособности PPO учиться.
Следующий предмет разбора — масштаб целей critic и его оптимизация, а также
параметризация распределения действий до обрезания в допустимые возбуждения.
Новые настройки в этой серии не проверялись. **Нового пригодного PPO-контроллера
для демонстрации не получено**; продолжать те же обновления после плато не стали.

Полный набор после изменения продолжения/сериализации:
**77 passed, 2 warnings in 34.30 s**, с разрешённым локальным UDP loopback.
Два предупреждения SB3 о несимметричном диапазоне Box сохранены.
Новые регрессии проверяют накопление небольших улучшений при обнаружении
плато и отказ считать готовым демо с одним проваленным направлением движения.
Прохождение тестов не заменяет оценку обученного управления.

## Компактные упражнения и награда за результат — 2026-11-02

По решению владельца добавлены `myo.train --protocol compact` и
`myo.evaluate --suite compact`: один seed 0, груз 1 kg, trigger 0.3/0.6/1.0,
начальная capacity всех мышц 1.0/0.8. Для каждого сочетания — непрерывный
проход 15°,25°,…,145°,150°,145°,…,15° (29 s) и два отдельных движения
20→75° / 75→20° (по 10 s). Всего 18 эпизодов / 294 s / 14700 шагов на цикл.
В этом запуске нет пяти минут удержания, перебора seeds или учительских меток.
Спецификация награды, допусков и команды запуска — в [evaluation.md](evaluation.md).

Физика и её hash не менялись:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Сценарий управляет командами и reward; начальная масса/capacity задаются только
при reset. Сглаженная команда и её история в начале согласуются с позой.
Первая пробная серия выявила сохранение цели 75° при старте руки с 20°;
три пробных процесса остановлены до завершения, их логи сохранены как
`runs/d1_compact_*.initialization_trial.log`. После исправления вся серия
запущена заново. Эти прерванные попытки не входят в результаты ниже.

Фактически выполнены:

```bash
.venv/bin/python3 -m pytest -q tests/test_compact_protocol.py tests/test_evaluate.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --protocol compact --steps 14700 --seed 0 --threads 1 \
  --log-std-init -2 --target-kl 0.02 --output runs/d1_compact_ppo_smoke.zip
.venv/bin/python3 -m myo.evaluate --controller heuristic \
  --config configs/d1_train.json --suite compact --seed 0 \
  --output runs/d1_compact_heuristic.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite compact --seed 0 --output runs/d1_compact_previous_actor.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_compact_ppo_smoke.zip \
  --suite compact --seed 0 --output runs/d1_compact_ppo_evaluation.json
```

Целевые проверки — **5 passed in 1.44 s**; полный набор —
**75 passed, 2 warnings in 38.11 s** с разрешённым локальным UDP loopback.
Предупреждения SB3 о диапазоне Box прежние. Новые регрессии проверяют
начальную команду/историю, физическую непрерывность через смену цели и учебный
лимит, отсутствие teacher-вызовов, предпочтение раннего точного достижения,
различие пересечения цели и установления, отказ считать прерванное окно успехом.

Короткий PPO-прогон завершён: **14720 шагов** (округление SB3 до 128),
**18 завершённых эпизодов** и начало следующего цикла. MLP 128×128,
без imitation и обученного normalizer; параметры и порядок наблюдений сохранены
в sidecar. SHA checkpoint:
`c7d282b88de4314439ccfa77572c6dcff1c79a6eb29223bbd9ed2ed00769fad0`.
SHA исходника протокола:
`2ea2b971dabb3e97056972f3d70566e11a27dbdea4deac6106ca859f52312776`.
Это проверка работающего обучения по reward, не подтверждение сходимости.

Эвристика и прежний imitation actor завершили все 18 сценариев без физических
или численных срывов. Условие установления: ±3°, скорость ≤5°/s, удержание до
конца текущей команды минимум 0.3 s. Отсчёт — от выдачи команды, не от достижения
сглаженной целью конечного угла. Это оценка на фиксированном учебном наборе.

| Проверка | Эвристика | Прежний `contact_weighted` |
| --- | --- | --- |
| Подъём 20→75°, trigger 1, capacity 1 | 75.00°, установление 1.44 s | 21.52°, установления нет |
| Опускание 75→20°, trigger 1, capacity 1 | 20.00°, установление 1.38 s | 17.17°, внутри допуска ±3°, но ошибка −2.83° |
| Проход вверх-вниз, trigger 1, capacity 1 | Установление на 19/29 командах | На 1/29 командах |
| Команда 150° в этом проходе | 141.75° к концу окна, контакт | 20.85°, до контакта не доходит |

Для эвристики подъёмы во всех шести сочетаниях установились за 1.44–1.46 s,
опускания — за 1.38 s. В коротком проходе некоторым доступным точкам не хватает
односекундного окна для полного установления; это измерение быстроты, не вывод
о недостижимости. Контактные 145°/150° сохраняются в отчёте вместе с нагрузками.
Прежняя сеть провалила подъём из 20° во всех шести сочетаниях; её хорошие
результаты из стартовой позы 75° не переносились на это упражнение.
Полный круг оценки занял 144.8 s у heuristic и 148.9 s у прежнего actor
при одновременном локальном выполнении с обучением; это не изолированный benchmark.

Оценка нового PPO завершена: все 18 сценариев прошли без численных/физических
срывов, но управление **не освоено**. При свежей capacity оба одиночных движения
заканчиваются около 143.3–143.4° в контакте вместо заданной цели. При capacity
0.8 подъём остаётся около 20.5°, опускание заканчивается около 143.1°.
Ни одно из 12 одиночных движений не установилось в целевом положении.
Полный круг занял 100.2 s; это один короткий опыт с seed 0, не сравнение seeds
и не доказательство невозможности обучения PPO. Checkpoint оставлен как smoke
в игнорируемом `runs/`; в демо по умолчанию он не включён. Награда прошла
поведенческие проверки раннего/точного достижения, однако её достаточность
для сходимости PPO данным коротким опытом не подтверждена.

`git diff --check` прошёл. Старый `d1_actor_contact_weighted.zip` и его
sidecar не менялись; текущий physical fingerprint по-прежнему совместим.
Следующие прогоны могут повторять тот же компактный набор с тем же seed;
никаких фоновых обучений или пяти­минутных проверок после этой серии не оставлено.

## Обучение контроллера под профильный контакт — 2026-11-01–02

По новой команде владельца начато обучение с нуля под текущую физику.
Старый `d1_actor_calibrated_transitions.zip` и его sidecar сохранены без изменений.
Первый этап — imitation того же нейросетевого actor, без обновлений PPO:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 101 --threads 1 --warm-start-steps 60000 \
  --command-imitation --imitation-rounds 3 --log-std-init -4 \
  --output runs/d1_actor_contact_initial.zip > runs/d1_actor_contact_initial.log 2>&1
.venv/bin/python3 -m myo.evaluate --controller heuristic \
  --config configs/d1_train.json --suite contact \
  --output runs/d1_contact_heuristic_contact.json
.venv/bin/python3 -m pytest -q
```

Сбор начинается в позах не выше 135°, чтобы не создавать глубокое пересечение
оболочек при reset. Это только распределение начальных состояний, не новый
предел движения или команды. Высокие цели достигаются обычными мышечными
возбуждениями. Механика, teacher, задержки и состав наблюдений не изменены;
`dynamics_sha256` сохраняется равным `bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
В конфигурации обучения явно записаны стандартные параметры контакта.

Добавлен `--suite contact`: достижимая цель 138°, команда 175° с возвратом
к 125°/45°, release и forced zero после высокой команды из идентичного состояния.
Эвристика завершила все четыре сценария: 138° без контакта; возврат к 44.996°;
после отпускания — 17.167°. Максимальная контактная сила в маршруте возврата
69.23 N, проникновение 4.062 mm. Сравниваемый снимок до release/forced zero
совпал. Эти результаты относятся к teacher, не к обучаемой сети.

После изменения сбора начальных состояний и сценариев оценки полный набор:
**72 passed, 2 warnings in 27.45 s**, с разрешённым локальным UDP loopback.
Первый этап завершён: 60 тыс. переходов, 66 обучающих и 7 отдельных
validation-эпизодов (6300 переходов). RMSE возбуждений по раундам:
0.00999 / 0.01974 / 0.02053; выбраны эпохи 15 / 19 / 1. Физических срывов
и выходов за учебный диапазон в сборе не было. Checkpoint:
`runs/d1_actor_contact_initial.zip`, SHA
`2654057df9764f6093a756a8b1ec37036625a3b578f025a34aeb0549c913ad63`.

Самостоятельные проверки первого checkpoint выявили неприемлемые ошибки:

| Проверка | Результат первого actor |
| --- | --- |
| 30 s, цели 75° / 120° / 125° | Конечные углы 76.10° / 117.58° / 122.76° |
| Контакт → release | К 24 s остаётся на 121.44°, возбуждение сгибателей ≈8.6% |
| То же состояние → forced zero | 17.167°; одинаковый снимок перед ветвлением |
| 300 s, цель 75° | 91.676°, capacity сгибателей ≈78.4% |
| 300 s, цель 125° | 119.781°, capacity ≈79.7% |
| Ещё 120 s после release с цели 125° | 98.706°, возбуждения ≈12.3%, capacity продолжает снижаться |

Файлы: `runs/d1_actor_contact_initial_{commands,holds,contact,endurance}.json`.
Это промежуточный неудачный actor; отсутствие численных срывов не делает его
пригодным контроллером. После этого запущено исправление:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 111 --threads 1 --warm-start-steps 32000 \
  --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_contact_initial.zip \
  --imitation-curriculum endurance_contact \
  --output runs/d1_actor_contact_refined.zip > runs/d1_actor_contact_refined.log 2>&1
```

Новый набор `endurance_contact` содержит 20 семейств: прежние удержания,
асимметричную capacity, отпускание и покой, плюс release после команд
155°/175°, возврат 175° → 125° → 45° и удержание 138° со сниженной capacity.
Высокие позы достигаются движением; состояние во время эпизода не исправляется.
Отдельные 16 тыс. validation-переходов покрывают все семейства. Отбор весов
сравнивает parent и кандидатов по удержанию, отпусканию и возврату;
точность достижения возле контакта оценивается при доступных 138°.
Награды за достижение недоступного угла через продавливание оболочек в отборе нет.
Контактные сценарии отбора частично совпадают по командам с итоговой suite;
они не являются независимой проверкой обобщения. Для дополнительной диагностики
подготовлены отдельные последовательности с массой 0.8/1.25 kg и другими целями.
После добавления набора полный тест: **72 passed, 2 warnings in 27.24 s**.
Второй этап завершён: 32 тыс. переходов, 46 train / 23 validation-эпизода.
Выбран первый раунд, эпоха 80; второй раунд ухудшил поведение и не заменил веса.
SHA `d1_actor_contact_refined.zip`:
`c6e323edd788332508231b891d0fb35211f31495660a9d1bd1f852a6c247ca1e`.
Сбор не имел физических срывов или выходов за учебный диапазон.
При этом отбор на массе 0.95 kg пропустил ошибку возврата при номинальных 1 kg.

| Проверка | Refined |
| --- | --- |
| 30 s, цели 75° / 120° / 125° | 75.909° / 118.274° / 124.470° |
| Команда 175° → 125° → 45°, 1 kg | Конечные 35.280°, tail RMSE 11.399° |
| Контакт → release | 17.167°, установившиеся возбуждения всех мышц — 0 |
| Удержание 300 s, цели 75° / 125° | 73.970° / 126.236° |
| 120 s отдыха после обоих удержаний | 17.167°, возбуждения — 0 |
| Слабый триггер 0.1, цель 105° | 17.167°; поведение не освоено |

Затем увеличен вес слабого триггера в supervised loss:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 121 --threads 1 --warm-start-steps 16000 \
  --command-imitation --imitation-rounds 1 \
  --resume-imitation runs/d1_actor_contact_refined.zip \
  --imitation-curriculum endurance_contact --imitation-weak-weight 6 \
  --output runs/d1_actor_contact_weighted.zip > runs/d1_actor_contact_weighted.log 2>&1
```

16 тыс. переходов, 23 train / 23 validation-эпизода. Выбрана эпоха 35.
SHA `280f68770913f73002e8f8913dd02d25de09e5f396dbb90677ef66045909836c`.
Сила, утомление, teacher и runtime не менялись. Полный тест после добавления
весов: **72 passed, 2 warnings in 28.92 s**.

| Проверка | Weighted |
| --- | --- |
| 30 s, цели 75° / 120° / 125° | 75.593° / 104.870° / 121.438° |
| Команда 175° → 125° → 45°, 1 kg | 142.82° / 121.30° / 46.31° в моменты 10/20/30 s |
| Обычное опускание к 45° | 45.184° |
| Слабый триггер 0.1, цель 105° | 89.026°; улучшение, но цель не достигнута |
| Удержание 300 s, цели 75° / 125° | 74.541° / 123.495° |
| Release после контакта и после обоих удержаний | 17.167°, установившиеся возбуждения — 0 |

Оба checkpoint проверены `myo.evaluate` с suites `holds`, `commands`,
`extension`, `contact`, `endurance`; JSON и логи лежат под соответствующим
префиксом `runs/d1_actor_contact_{refined,weighted}_*`.
Диагностика `runs/check_contact_novel_commands.py` с массами 0.8/1.25 kg выявила
крупные ошибки промежуточных целей при обоих actor, хотя отпускание сработало.
Это не контроллер произвольной нагрузки или начальной позы.

Для `weighted` также выполнен offscreen-прогон:

```bash
MUJOCO_GL=egl .venv/bin/python3 runs/render_contact_actor.py \
  --controller runs/d1_actor_contact_weighted.zip --output runs/contact_weighted_viewer_qa
```

Просмотрены четыре кадра: удержания 125°/138°, контакт при команде 155° и
расслабленная рука. Все позы получены действием сети. Полное интеграционное
состояние MuJoCo и телеметрия до/после каждого рендера совпали.
Отчёт — `runs/contact_weighted_viewer_qa/report.json`. У нижней позы кисть
слегка перекрывает первую строку экранной подсказки; интерактивный GLFW-сеанс
и темп реального времени этой проверкой не подтверждены.

Исторически второй этап использовал равные веса примеров; поддержка
`--imitation-weak-weight` для контактного набора появилась на третьем этапе.
Кроме того, ниже исправлено распределение начальных поз и отбор. Поэтому
повтор прежних команд на новом коде не обязан воспроизводить прежние веса.
Индивидуальные настройки и результаты каждого запуска записаны в sidecar.

После регрессии цели 120° в контактный набор добавлены 30-секундные подъёмы
75° → 120°/125° в каждом цикле вместо старта сразу в конечной позе.
Отбор теперь также проверяет эти подъёмы и возврат из контакта при 1 kg,
сохраняя проверку возврата при 0.95 kg. Это диагностические сценарии отбора,
не независимый тест обобщения. Четвёртый этап:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 131 --threads 1 --warm-start-steps 36000 \
  --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_contact_weighted.zip \
  --imitation-curriculum endurance_contact --imitation-weak-weight 2 \
  --output runs/d1_actor_contact_balanced.zip > runs/d1_actor_contact_balanced.log 2>&1
```

После изменения свежих подъёмов и отбора выполнен полный
`.venv/bin/python3 -m pytest -q`: **72 passed, 2 warnings in 24.42 s**,
с разрешённым локальным UDP loopback. Предупреждения SB3 о диапазоне Box
прежние.

Четвёртый процесс завершился с кодом **143** до сохранения checkpoint;
причина по логу не установлена. Первый раунд собрал 18 тыс. переходов и
проверил кандидатов. Подъёмы 120°/125° улучшились примерно до 119.6°/124.9°,
слабый триггер — до 101.5°, но возврат к 45° заканчивался около 50.2°/50.7°.
Из-за двух превышений порога 5° критерий отбора сохранил parent, несмотря
на его гораздо большую ошибку подъёма к 120°. Это ограничение нынешнего
порогового отбора; пригодность нового распределения данных не доказана.
Второй раунд не завершён, `runs/d1_actor_contact_balanced.zip` не создан.
Исправленный сбор и отбор остаются в коде, но успешного обучения с ними
не заявляем. Запущенных фоновых обучений к завершению работы нет.

Для исследования оставлен **`runs/d1_actor_contact_weighted.zip`** со своим
sidecar, SHA указан выше. Это третий завершённый этап, не результат четвёртого.
Все три завершённых этапа собрали 108 тыс. обучающих переходов; не каждый
раунд вошёл в выбранные веса. Веса не включены в git и не заменяют старую
отслеживаемую пару. Эвристика остаётся запуском по умолчанию.

Фактически выполненные проверки `weighted` (для `refined` использован тот же
набор suites с соответствующими именами файлов):

```bash
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite holds --output runs/d1_actor_contact_weighted_holds.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite commands --output runs/d1_actor_contact_weighted_commands.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite contact --output runs/d1_actor_contact_weighted_contact.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite extension --output runs/d1_actor_contact_weighted_extension.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_contact_weighted.zip \
  --suite endurance --output runs/d1_actor_contact_weighted_endurance.json
.venv/bin/python3 runs/check_contact_novel_commands.py \
  --controller runs/d1_actor_contact_weighted.zip \
  --output runs/d1_actor_contact_weighted_novel.json
```

Первые четыре suite вызывались последовательно через `myo.evaluate.main` в
одном Python-процессе с ровно этими аргументами; endurance и отдельная диагностика
— указанными CLI. Все 21 сценарий `weighted` завершились без физических и
численных срывов. Это не значит, что все команды выполнены: ошибки приведены
выше. Снимки ветвления совпали в `commands`, `contact`, `extension`.
За последние 5 s трёх обычных удержаний std угла — 0.0252°/0.0226°/0.0217°;
малый разброс вокруг неверной цели 120° не означает точного управления.
В пятиминутных опытах capacity сгибателей снизилась до 77.24%/79.95%,
после ещё 120 s отдыха — 95.73%/96.27%; возбуждения всех мышц равны нулю.
Это результаты нашей capacity proxy, не подтверждение человеческой физиологии.
Пик силы контакта в возврате — 66.64 N, проникновение — 3.93 mm.
В `extension_release` есть пик реакции нижнего ограничения 8.89 Nm;
даже успешное расслабление не является доказательством безударного торможения.

Проверены четыре рендера, загрузка checkpoint с текущим fingerprint и
`git diff --check`. Старый отслеживаемый actor сохранил SHA
`816cad5d63ba518d0f4e4771bc199e13897de2ecc10100739845080c9ef18399`.
Произвольные грузы, другие наклоны стенда и полная D1-приёмка этой серией
обучения не закрыты.

## Профили контактных оболочек и настройка мягкости — 2026-11-01

Два прежних эллипсоида заменены непрерывными выпуклыми профилями: 7 сечений
плеча и 6 предплечья, по 16 вершин в каждом. Продольные размеры опираются
на положения локтя и запястья MyoArm; поперечные размеры — инженерные оценки.
Есть утолщение плеча, сужение у локтя и к запястью. Область общего шарнира
исключена из контактного объёма. Это собственная процедурная форма, без
импорта BodyParts3D. Параметры записаны в локальный manifest.
Одна пара мешей может дать несколько точек контакта; телеметрия суммирует
нормальные силы и отдельно считает момент относительно локтя.

Мягкость задают `tissue_contact_time_constant=0.03 s` и
`tissue_contact_transition_depth=0.015 m`. В `d1_myoarm_soft.json` первое
значение увеличено до 0.05 s, остальное совпадает. Импеданс контакта
возрастает от 0.1 до 0.95 по мере проникновения. Это податливость решателя,
зависящая от геометрии и эффективной инерции, а не измеренный материал тканей.
Меши допускают пересечение, но визуально не сплющиваются. Активация их форму
или мягкость пока не меняет; верхний joint limit остаётся `+inf`.

Контроллер не адаптировали. Новый `dynamics_sha256`:
`bc7cacd13f9bbe8dc777919fdd018a3e96a12ced614b3850f996c18af953e8e3`.
Сохранённый actor и sidecar не менялись, SHA весов остаётся
`816cad5d63ba518d0f4e4771bc199e13897de2ecc10100739845080c9ef18399`;
загрузка отклонена проверкой несовместимой физики. Во всех опытах ниже
использована прежняя эвристика либо явно заданное диагностическое воздействие.

Фактически выполнены:

```bash
.venv/bin/python3 scripts/prepare_myoarm.py
.venv/bin/python3 -m pytest -q tests/test_myoarm_geometry.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 scripts/audit_tissue_contact.py --output runs/profile_contact_response.json
.venv/bin/python3 scripts/audit_tissue_contact.py --config configs/d1_myoarm_soft.json --output runs/profile_contact_response_soft.json
.venv/bin/python3 runs/probe_profile_contact_geometry.py
.venv/bin/python3 runs/check_profile_contacts.py
MUJOCO_GL=egl .venv/bin/python3 runs/render_profile_contacts.py
git diff --check
```

Assets пересобраны из 39 проверенных локальных файлов без загрузки.
Геометрические проверки: **10 passed in 0.99 s**. Первый полный запуск
в sandbox дал 71 passed и отказ существующего UDP-теста открыть сокет;
повтор с разрешённым loopback: **72 passed, 2 warnings in 18.05 s**.
Предупреждения SB3 о диапазоне действий прежние. Проверены отсутствие добавленной
массы/инерции, свободные позы 15–135°, предотвращение прежнего проворота,
отдельная телеметрия контакта и влияние обоих параметров мягкости.

Первое касание — **139.9289°**, одинаковое в стандартном и мягком вариантах.
В `audit_tissue_contact.py` фиксируются поза и скорость, отключены гравитация,
приложенные силы и собственное демпфирование сустава; мышцы и интегрирование
не вызываются. Это мгновенный отклик решателя, не равновесие удержания:

| Максимальное проникновение | Сила при нулевой скорости, стандарт | Более мягкий вариант |
| --- | ---: | ---: |
| 0.302 mm | 0.34 N | 0.12 N |
| 2.412 mm | 6.50 N | 2.34 N |
| 4.980 mm | 37.96 N | 13.66 N |
| 7.692 mm | 132.11 N | 47.56 N |

При той же глубине 4.980 mm и скорости сгибания локтя 0.5/2 rad/s
стандартный вариант дал 95.12/266.62 N, более мягкий — 47.96/150.86 N.
Это угловая скорость, не линейная скорость каждой точки контактного пятна.
Сила возрастает с глубиной и скоростью сближения; 15 mm — масштаб перехода,
а не запрет на большее проникновение.

Механическое воздействие +100 N·m в течение 3 s от 125° дало максимум
**153.482°**, итог **146.479°**, пик проникновения 18.20 mm и суммарной силы
3370 N. Без оболочек тот же скелет в регрессии проходит за 180°.
Внешний момент используется только в тестовом стенде, не в runtime-контроллере.

Восемь непрерывных 16 s сценариев с 1 kg (`profile_contact_behavior.json`)
завершились без физического или численного сбоя: удержание и маршрут
75° → 175° → 75° → release для обычного, горизонтального, перевёрнутого
и более мягкого вариантов. Обычный/горизонтальный удержали 125°,
перевёрнутый — 75°. В контактной фазе обычный вариант установился на
142.875° с 3.557 mm и 35.09 N, более мягкий — на 143.787° с 4.788 mm
и 33.97 N. После обратной команды в 12 s углы всех вариантов лежали
в 74.976–75.523°, контакта не было. После release в 16 s обычный/мягкий
оказались около 17.167°, горизонтальный — 16.172°, перевёрнутый — 121.378°
из-за другого направления тяжести. Достижение запрошенных 175° не заявляется.

Максимальное возбуждение сгибателей `[1,1,1,0,0,0]` на 3 s от 125°
проверено с обычной моторной задержкой, при одинаковом периоде управления 20 ms:

| Контакт | dt | Максимальный угол, выборка 50 Hz | Конечный угол | Пик силы по подшагам | Пик проникновения |
| --- | ---: | ---: | ---: | ---: | ---: |
| Стандартный | 1 ms | 147.338° | 145.280367° | 774.30 N | 9.668 mm |
| Стандартный | 0.5 ms | 147.384° | 145.280373° | 775.25 N | 9.753 mm |
| Более мягкий | 1 ms | 150.375° | 146.287505° | 628.18 N | 13.756 mm |
| Более мягкий | 0.5 ms | 150.439° | 146.287511° | 627.58 N | 13.842 mm |

Реакция joint limit во всех четырёх опытах нулевая. Эти близкие результаты
подтверждают проверенные режимы, не произвольные нагрузки и шаги интегрирования.

EGL сохранил десять кадров трёх ориентаций и двух вариантов контакта,
с оболочками и без: `runs/profile_contact_viewer_qa/report.json`.
Дополнительный inline EGL-прогон сохранил позы 15/75/135° и
`pose-checks.json`. Визуально проверены форма и совмещение оболочек, обычный
и мягкий контакт, три ориентации и дополнительные позы. Во всех 13 рендерах
интеграционное состояние и телеметрия совпали до/после изображения.
В позе 15° кисть частично заходит под нижнюю подсказку управления;
реальное GLFW-окно и пользовательский ввод этим offscreen-прогоном не проверены.

## Первые эллипсоидные оболочки и ориентация плеча — историческая проверка

В предыдущую механику были добавлены две фиксированные контактные оболочки плеча
и предплечья. Существующие кости и направляющие сухожилий остаются неконтактными;
одна явно заданная пара эллипсоидов создаёт нормальную податливую реакцию MuJoCo.
Массы и инерции исходных сегментов не изменились. Предел локтя сверху остаётся
`+inf`, команды не обрезаются. Размеры и жёсткость оболочек — инженерные
приближения, пока без зависимости от активации/длины мышц и без подгонки к человеку.

По указанию владельца **контроллер не адаптировался и обучение не выполнялось**.
Все прогоны этого раздела используют прежнюю эвристику либо явно обозначенный
механический стресс-тест. Нейросетевые результаты следующих разделов относятся
к прежней физике без контактных оболочек.
Новый `dynamics_sha256`:
`b461fd6ae194e3c815721d480ac5034235b8d0160bd8582f085d30d044e2daf1`.
Сохранённые веса `d1_actor_calibrated_transitions.zip` не изменены (SHA
`816cad5d63ba518d0f4e4771bc199e13897de2ecc10100739845080c9ef18399`);
их загрузка проверена и отклонена с `Policy dynamics source/model fingerprint
does not match this installation.` Метаданные не переписаны для обхода проверки.

Фактические команды:

```bash
.venv/bin/python3 scripts/prepare_myoarm.py
.venv/bin/python3 -m pytest -q tests/test_myoarm_geometry.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 runs/probe_tissue_contact_geometry.py
.venv/bin/python3 runs/check_contact_mounts.py
MUJOCO_GL=egl .venv/bin/python3 runs/render_contact_mounts.py
git diff --check
```

Assets пересобраны из 39 локальных проверенных файлов без загрузки.
Геометрические регрессии: **9 passed in 0.78 s**; полный набор:
**71 passed, 2 warnings in 14.90 s**. Для существующей UDP-проверки полному
набору разрешён локальный loopback. Дополнительный тест покрывает прежнее
сквозное прохождение, нулевое добавление массы/инерции, свободные позы до 140°,
разделение контакта и joint limit. В существующую проверку путей добавлена
инверсия крепления: локальные длины/плечи силы сохраняются, гравитационный
момент меняет знак. Переключение C проверено без изменения физического состояния.

Геометрический отчёт `runs/tissue_contact_geometry.json`: первый контакт
**144.8021°**. Механический стресс-тест подаёт постоянные +100 N·m от 125°
на 3 s только для проверки коллизии, это не обход мышц в runtime-контроллере.
С контактом максимум **155.879°**, итог **147.236°**; без оболочек тот же
скелет проходит за 180°. Ударный пик проникновения 23.87 mm, нормальной силы
2452 N; установившееся проникновение менее 10 mm. Эти числа характеризуют
выбранную мягкость solver, не измеренную компрессию или пределы тканей человека.

`runs/contact_mount_behavior.json` содержит шесть непрерывных 16 s опытов
с 1 kg и свежей исходной capacity. Для удержаний цель меняется с 2 s:

| Крепление | Цель | Угол в 16 s | Активация трицепса в 16 s | Контакт |
| --- | ---: | ---: | ---: | --- |
| Обычное, 30° | 125° | 124.9971° | практически 0 | Нет |
| Горизонтальное, 90° | 125° | 125.0009° | 8.755% | Нет |
| Перевёрнутое, 210° | 75° | 75.0061° | 14.807% | Нет |

В контактных опытах задавались 75° → 175° с 2 s → 75° с 8 s → trigger=0
с 12 s. Максимальные углы обычного/горизонтального/перевёрнутого вариантов —
145.619°/145.973°/145.510°. При удерживаемой высокой команде в 8 s контакт
даёт около 19.96 N и 0.174 mm проникновения; конечные углы удержания около
144.887°. В 12 s после обратной команды получены 75.506°/74.972°/75.539°
без контакта. После отпускания в 16 s — 17.167°/16.172°/121.378°;
в перевёрнутой постановке тяжесть сгибает руку, поэтому расслабление
не приводит к обычному нижнему покою. Все шесть опытов завершены без
численных/физических сбоев; достижение недоступных 175° не заявляется.

Отдельно выполнены 3 s максимального возбуждения сгибателей `[1,1,1,0,0,0]`
от 125° с обычными моторной задержкой и активацией. При dt=1/0.5 ms и одном
периоде управления 20 ms максимумы угла **149.5951°/149.6721°**, итоговые
**145.825050°/145.825056°**. Пики нормальной силы **800.86/800.92 N**,
проникновения **10.351/10.601 mm**. Joint-limit reaction равна нулю;
контактный момент регистрируется отдельно. Это проверка двух конкретных
шагов/воздействий, не гарантия устойчивости при любом ударе или любой нагрузке.

Исходные прикрепления проверены отдельно: все шесть путей, sites, wraps
и sidesite совпадают с pinned upstream. Исходная 38-DOF цепь при остальных
`q=0` и производная 1-DOF дали расхождения длин не более 2.22e−16 m,
плеч силы 1.11e−16 m; численная производная `−dL/dq` согласуется до
7.41e−11 m. Аудиты: `runs/attachment_audit_angles.json` и
`runs/mount_orientation_audit.json`. Исчезновение рычага трицепса на
155–162° присутствует в самом исходнике вне его диапазона 0–130.004°.
Подробная интерпретация — [calibration.md](calibration.md).

EGL-проверка сохранила и визуально проверила восемь кадров трёх ориентаций
и контакта, с оболочками и без них: `runs/contact_mount_viewer_qa/report.json`.
Камера охватывает руку/груз, оболочки совмещены с сегментами. Для каждого кадра
интеграционное состояние и телеметрия до/после рендера совпали.
После обнаруженного перекрытия подписи грузом контактный HUD сокращён,
кадры повторно отрисованы. Это offscreen-проверка: реальные GLFW-события
и интерактивное окно не проверялись. Кожа, Flesh и деформируемые контактные
оболочки пока не реализованы.

## Снятие верхнего предела и предварительная калибровка — 2026-11-01

Следующий раздел описывает физику до добавления контакта тканей. Все результаты ниже раздела
«Исправление нейросетевого демо» исторические: checkpoints `d1_actor_initial.zip`
и `d1_actor_corrected.zip` с ней несовместимы и отвергаются по fingerprint.
Первый новый checkpoint — `runs/d1_actor_calibrated.zip`; его обучение
завершено, но проверка обнаружила срыв при 155° (подробности ниже).
Итоговый локальный checkpoint — `runs/d1_actor_calibrated_transitions.zip`:
проверены удержания 75°/125° по 300 s, отпускание после них и отдельный проход
к 155° с возвращением. Резкий переход 125° → 155° остаётся неустойчивым.
Ниже сохранены результаты промежуточных этапов и итоговые измерения.

У MyoArm сохранён нижний предел 15°, верхний диапазон MuJoCo теперь действительно
`inf`. Верхняя мягкая пружина, damping и соответствующий защитный guard не
действуют. Команды 175° и 200° не обрезаются; конечная область тренировочных
целей до 158° не является ограничителем физики. Телеметрия сериализует
отсутствующую верхнюю границу как `null`, а разворот мышечных путей отмечает
предупреждением без изменения движения.

```bash
.venv/bin/python3 scripts/prepare_myoarm.py
.venv/bin/python3 -m myo.calibration --fit-source-width \
  --fit-reference configs/adult_male_strength_reference.json \
  --output runs/arm_calibration_fit.json
.venv/bin/python3 -m myo.calibration --config configs/d1_myoarm.json \
  --output runs/arm_calibration.json
.venv/bin/python3 -m myo.fatigue_calibration --output runs/fatigue_calibration.json
.venv/bin/python3 -m myo.evaluate --controller heuristic --suite extension \
  --output runs/calibrated_heuristic_extension.json
.venv/bin/python3 -m myo.evaluate --controller heuristic --suite vertical \
  --output runs/calibrated_heuristic_vertical.json
```

Assets пересобраны из 39 уже проверенных локальных файлов. Статическая настройка
дала ширину force–length **0.7949002963** и масштаб активной силы сгибателей
**1.3692387128**. Отложенные ошибки относительно исходной кривой MyoArm:
0.440/0.903 N·m для сгибания/разгибания. Мужской ориентир 64.3 N·m при 90°
использован только для предварительного масштаба: это средний момент 10 s MVC
из несовпадающего по позе протокола, а не подтверждённая антропометрия.
Масштаб не меняет пассивную упругость и жёсткость сухожилия.

Коэффициенты утомления F=0.00912 s⁻¹, R=0.00094 s⁻¹ и множитель восстановления
в покое 15 перенесены из литературы. Отдельный идеальный тест даёт времена
565.4/115.7/27.77 s для 20/50/80% MVC. На отложенной сетке опубликованной
кривой MAPE=28.69%; ошибки особенно велики около максимальной нагрузки.
Это редуцированный proxy с прежней активацией, не полная модель 3CC-r и
не индивидуальная человеческая валидация. Источники и допущения:
[calibration.md](calibration.md).

Старая сеть при release сохраняла около 8% возбуждения сгибателей в покое.
При этом точные 15° с полным триггером требуют активного момента против
нижней пассивной опоры. Поэтому отпускание и точная команда оцениваются отдельно.
У teacher убрана постоянная коактивация командного режима; торможение у нижней
границы масштабируется по доступному мышечному моменту. Демпфирование tracking
увеличено с 9 до 14, что устранило перелёт при отдельном подъёме от 75° к 155°.
Это не устраняет описанный ниже срыв при смене цели 125° → 155°.
Все команды проходят прежние 40 ms задержки и динамику активации.

Heuristic, 1 kg, начальная capacity=1, непрерывные 30 s:

| Сценарий | Конечный угол | Возбуждение последних 5 s |
| --- | ---: | --- |
| Точная команда 15°, g=1 | 15.001° | Трицепсы 6.21%, сгибатели 0 |
| Отпускание g=0 | 17.167° | Все мышцы 0 |
| Принудительный ноль | 17.167° | Все мышцы 0 |
| Цель 140° | 139.999° | Сгибатели 5.95%, трицепсы 0 |
| Цель 150° | 150.000° | Сгибатели 2.14%, трицепсы 0 |
| Цель 155° | 155.000° | Сгибатели 0, трицепсы 11.62% |
| Цель 175° — экстраполяция | 188.941° | Разворот путей; цель не удерживается |

Гравитационный момент меняет знак при **146.113°**, необходимый активный
момент с учётом пассивных мышц — при **153.490°**. Плечи трицепса меняют
знак при **161.546°**: за этой точкой нельзя интерпретировать движение как
анатомически правильное. При 160° уже не хватает разгибающего момента даже
для статического удержания 1 kg. Это ограничение исходной геометрии, не новый
программный предел. Дополнительный stress-прогон teacher: 155° удерживаются
при 1 kg/capacity=0.5, но при 2 kg происходит перелёт даже со свежими мышцами.
Отпускание при 2 kg/capacity=0.5 задействует нижний численный упор.

```bash
MUJOCO_GL=egl .venv/bin/python3 runs/render_extended_rom_qa.py
```

Проверены семь EGL-кадров в `runs/extended_rom_viewer_qa`: фиксированные
140°/150°/155°/175° и фактические удержания 140°/150°/155°. Пути конечны,
нативные кости и процедурные ткани отображаются; при 175° видны складывание
за область исходной анатомии и предупреждение. При 155° в движении получены
нулевые сгибатели и 11.38% активации трицепса. На больших углах кисть и груз
частично перекрывают левую панель. Кожа и реальное GLFW-окно здесь не проверялись.

```bash
.venv/bin/python3 -m myo.evaluate --controller heuristic --suite endurance \
  --output runs/calibrated_heuristic_endurance.json
.venv/bin/python3 -m pytest -q
```

Оба опыта удержания 1 kg завершили 300 s без срыва, затем продолжили ещё
120 s после отпускания без reset. Heuristic:

| Цель | Угол в 300 s | Capacity сгибателей в 300 s | После 120 s отдыха |
| --- | ---: | ---: | ---: |
| 75° | 74.9958° | 77.39% | 95.79% |
| 125° | 124.9973° | 80.37% | 96.34% |

В конце отдыха оба опыта имеют угол 17.1674° и нулевое возбуждение всех мышц.
Это проверка связанной симуляции и teacher; она не заменяет отдельного опыта
с нейросетью или независимой проверки человеческой выносливости.

Полный pytest после изменений физики и телеметрии: **68 passed, 1 warning
in 28.31 s**. Для UDP-теста был разрешён только необходимый локальный loopback;
предупреждение SB3 о диапазоне действий прежнее. Проверены отсутствие верхнего
упора и обрезания команды, конечный учебный диапазон, JSON `null`, разворот
путей, статический баланс, независимость пассивных тканей от масштаба активной
силы, сохранение задержки перед ускоренным восстановлением. Прямой запуск
загрузчика подтвердил отказ для обоих старых checkpoints. Текущий
`dynamics_sha256`: `23f8a1313177949964d42521e2fa721a0500a5cc733d92a551c77ed4ff143fa8`.

### Первый actor на новой физике: обнаруженный срыв

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 7 --warm-start-steps 60000 \
  --command-imitation --imitation-rounds 3 --log-std-init -4 \
  --output runs/d1_actor_calibrated.zip > runs/d1_actor_calibrated.log
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated.zip \
  --output runs/d1_actor_calibrated_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated.zip \
  --suite holds --output runs/d1_actor_calibrated_holds.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated.zip \
  --suite extension --output runs/d1_actor_calibrated_extension.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated.zip \
  --suite vertical --output runs/d1_actor_calibrated_vertical.json
```

60 тыс. переходов, 85 обучающих и 9 отдельных validation-эпизодов;
6300 validation-переходов, без обновлений PPO. Normalizer заморожен после
первого раунда. RMSE возбуждения по раундам 0.01330 → 0.01190 → 0.01128.
Сбор завершил 7/5/8 тренировочных и 2 validation-эпизода при выходе за область
160°; физической остановки в runtime это не добавляет. Для нулевых teacher-label
использован raw target −0.03: точный ноль получается прежним clipping PPO,
без нового runtime-порога или умножения на триггер.

Отпускание и пассивный покой заканчиваются на 17.16744° с точным нулём
возбуждения. Обычные 30 s удержания заканчиваются на 78.52°/120.51°/125.94°
для целей 75°/120°/125°. Но точные 15° дают 20.08° с лишней активацией
сгибателей, а trigger=0.1 не поднимает руку. При 155° сеть сначала оказывается
на 153–154°, затем раскачивается и проходит через область разворота путей:
максимум около 371°. Это **не успешный нейросетевой проход вертикали**,
несмотря на малую ошибку на validation и успех teacher.

`MUJOCO_GL=egl .venv/bin/python3 runs/render_calibrated_actor.py` воспроизвёл
срыв на 10 s: 208.66°, максимум 370.50°. Кадр и след лежат в
`runs/extended_rom_viewer_qa/actor-155.*`; рендер показывает фактическое состояние
и предупреждение, а не фиксирует позу. Длительная оценка первого кандидата
прервалась с кодом 143 без итогового отчёта и не считается выполненной.

### Второй actor: короткие проверки проходят, длительное удержание — нет

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 17 --warm-start-steps 20000 --command-imitation \
  --imitation-rounds 2 --resume-imitation runs/d1_actor_calibrated.zip \
  --output runs/d1_actor_calibrated_refined.zip
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated_refined.zip \
  --suite endurance --output runs/d1_actor_calibrated_refined_endurance.json
```

Дополнительно выполнены suites `commands`, `holds`, `extension`, `vertical`
и соседние цели 154°/156°. Продолжение обучения проверяет контракт родительского
checkpoint, сохраняет normalizer и записывает SHA родителя; физика не меняется.
20 тыс. новых переходов, 22 обучающих и 13 validation-эпизодов; выбор снимков
actor по отдельным замкнутым сценариям, выбранные эпохи 90/60.
RMSE возбуждения 0.006732/0.005841. Отрицательная raw-метка −0.03 применяется
только к строкам, где teacher расслабляет все мышцы. Runtime остаётся одной сетью
с прежним clipping выходов и обычной задержкой команд.

На 30 s цель 155° достигается: итог 155.456°, максимум 156.744°, RMS ошибки
последних 5 s 0.734°. Среднее возбуждение сгибателей в этом окне около 0.002,
трицепсов 0.146. Цель 156° уже срывается; это ошибка controller до разворота
геометрии при 161.55°, а не свидетельство успешного контроля всего диапазона.
Команда 15° и отпускание заканчиваются в пассивном положении 17.167° с нулевым
возбуждением. При отпускании максимум proxy реакции сустава 2.02 N·m против
41.23 N·m при принудительном нуле, но максимум силы сухожилия выше:
430.6 против 147.2 N. Это сравнение конкретного опыта, не гарантия защиты.

Непрерывная проверка 420 s выявила регрессию, отсутствовавшую в коротких тестах:

| Цель | Угол в 300 s | Capacity сгибателей | Capacity после 120 s release |
| --- | ---: | ---: | ---: |
| 75° | 77.488° | 77.81% | 95.87% |
| 125° | 104.039° | 79.29% | 72.74% |

Второй опыт после release сохраняет около 11% возбуждения сгибателей;
мышцы продолжают утомляться. Этот checkpoint не является исправлением
длительного удержания и расслабления после высокой цели.

Причина подтверждена контрфактическими пробами
`runs/probe_refined_fatigue_shortcut.py`: при одинаковой позе 125°, capacity
сгибателей 0.8, одинаковых силах и нулевой активации трицепсов изменение только
их capacity 0.8 → 1 снижает команду сгибателям 0.09632 → 0.08596, тогда как
teacher сохраняет 0.10263. Ранее все мышцы начинали учебный эпизод с одинаковой
capacity; длительное удержание создаёт не представленный в обучении профиль.
Отдельно, в покое 18.64° с trigger=0 смена сохранённой цели 75° → 125° даёт
команду 0 → 0.08437 при неизменном физическом состоянии; teacher выдаёт ноль.
Нужны примеры как раздельного утомления, так и покоя после высоких целей.

После добавления продолжения imitation: `.venv/bin/python3 -m pytest -q` —
**68 passed, 2 warnings in 22.79 s**; предупреждения SB3 о диапазоне действий.
SHA второго checkpoint:
`7d50bc93a505fadf4a43a47c7fe0a13f2a5961344d6417d8696763d529d5112f`.

### Асимметричное утомление: исправление выборки

```bash
.venv/bin/python3 -m myo.train --steps 0 --seed 27 --threads 1 \
  --warm-start-steps 20000 --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_calibrated_refined.zip \
  --imitation-curriculum endurance --output runs/d1_actor_calibrated_balanced.zip
```

16 систематических семейств включают удержания 75°/120°/125° с capacity
сгибателей 0.75/0.85 при свежих разгибателях, отпускание после 125° и покой
с сохранёнными высокими целями. Профиль задаётся только перед первым шагом:
пересчитываются равновесие мышц и начальная сенсорная история, задержки
сохраняются. При проверке максимальная невязка равновесия 3.64×10⁻⁸ N.
В работающем эпизоде такая инициализация запрещена. Физический fingerprint
не менялся; в runtime нет подмены команды эвристикой.

36 обучающих и 18 отдельных validation-эпизодов, 10 тыс. validation-переходов.
Выбраны эпохи 80/120, RMSE возбуждения 0.003608/0.002836. В отдельных замкнутых
проверках используется промежуточный профиль 0.8/1, которого нет среди начальных
обучающих профилей. Удержание 125° и покой со старой целью исправились,
однако номинальный 30 s опыт с целью 155° вновь срывается: максимум 365.69°
(`runs/d1_actor_calibrated_balanced_nominal155.json`). Этот промежуточный
checkpoint также не подходит для итогового демо.

`.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated_balanced.zip
--suite endurance --output runs/d1_actor_calibrated_balanced_endurance.json`
завершился без физических и численных срывов. В 300 s углы 75.0765°/125.0305°,
capacity сгибателей 77.14%/80.33%. Удержание исправлено, но после 120 s release
осталось возбуждение сгибателей 1.157%/1.032%; capacity восстановилась лишь
до 87.35%/85.54%. Остаток около инженерного порога покоя 1% мешает ускоренному
восстановлению. Это ещё одна причина включать свежий покой после высоких целей.

После добавления инициализации профилей `.venv/bin/python3 -m pytest -q`:
**69 passed, 2 warnings in 23.36 s**. SHA этого checkpoint:
`6150038ddcae86c043d3089fa56d88be69cd6916be7eb9f3fd5808de153fcb1a`.

### Дополнительные состояния возле вертикали

```bash
.venv/bin/python3 -m myo.train --steps 0 --seed 37 --threads 1 \
  --warm-start-steps 30000 --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_calibrated_balanced.zip \
  --imitation-curriculum endurance_vertical \
  --output runs/d1_actor_calibrated_balanced_vertical.zip
```

24 семейства: сохранены предыдущие удержания/отпускания, добавлены состояния
148–157° с целями 150°/154°/155°, вариацией массы/начальной скорости/capacity
и свежий покой после целей 125°/155°. Бюджет 15 тыс. переходов на раунд позволяет
охватить все 24 семейства. Loss весит состояния выше 140° в 4 раза сильнее,
слабый триггер — в 2 раза. Это веса обучения, не изменение физической силы.

64 обучающих и 32 validation-эпизода; 15 тыс. validation-переходов.
Выбраны эпохи 80/80, RMSE возбуждения 0.003828/0.004045. Во втором раунде
проверка 155° с 1.05 kg на 12 s достигает 154.99°, но номинальная проверка
1 kg на 30 s срывается до 235.45°. Остаток возбуждения при release исчезает.
Из-за срыва 155° дальнейшие suites для этого промежуточного checkpoint
не запускались. SHA:
`bc3d8aa3d9e5dd67866f0341203b7895fa9efd4b20457522523e946159937334`.

Подробная проба предыдущего `balanced` на одинаковых физических состояниях
объясняет чувствительность: в 4.5 s при 155.528° и скорости 0.082 rad/s сеть
выдаёт сгибателям 0.0140, трицепсам 0.1036, а teacher — 0 и 0.2333. После этого
ускорение ведёт в область исчезающего плеча трицепса. Небольшая ошибка
возбуждения сильных сгибателей здесь имеет большой механический эффект.
Кроме того, положительно обрезанный шум 0.012 в teacher-rollouts систематически
возбуждает даже неактивные сгибатели; это отдельная проблема выборки возле
верхней вертикальной позы.

```bash
.venv/bin/python3 -m myo.train --steps 0 --seed 47 --threads 1 \
  --warm-start-steps 30000 --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_calibrated_balanced_vertical.zip \
  --imitation-curriculum endurance_vertical --imitation-vertical-noise 0 \
  --imitation-inactive-flexor-margin 0.01 --imitation-weak-weight 6 \
  --output runs/d1_actor_calibrated_control.zip
```

В этом опыте шум teacher при высоком угле отключён. Для неактивных сгибателей
на строках с работающими разгибателями raw target смещается до −0.01,
плавно от нуля при росте команды разгибателей до 0.05. Начало включения
трицепса не получает отрицательной метки; runtime-маски по углу/триггеру нет.
60 обучающих и 31 validation-эпизод, 15 тыс. validation-переходов;
выбраны эпохи 120/40, RMSE 0.004288/0.005870. Номинальный 30 s проход
155° завершается на 154.849°, но полное отпускание после удержания даёт
сильную коактивацию около 0.4. Инициализированный низкий покой при этом
выдаёт ноль: одного такого теста недостаточно. Этот вариант также не принят.
SHA: `b8ae84b339576682c46fa69459f76caa0bdf95f1f79f3ef3b42c2b5eb6744804`.

Независимая проба `runs/probe_teacher_cold_vertical.py` обнаружила ошибку
подготовки высоких начальных поз: `reset(target_angle=q)` задаёт запрошенную
цель, но сглаженная цель остаётся 75°. Все восемь noiseless teacher-опытов
с q=153°/155°/156°/157° и двумя профилями capacity покидают область 160°.
Например, старт 153° сначала опускается до 118.56°, затем разгоняется обратно.
Обычный физический подъём 75° → 155° проходит успешно: 155.00029° через 12 s.
Это проблема учебных начальных условий, а не доказательство невозможности
удержания 155° или недостаточной силы.

После последних параметров обучения `.venv/bin/python3 -m pytest -q`:
**69 passed, 2 warnings in 22.40 s**; `git diff --check` без замечаний.

### Достижимые начальные состояния возле вертикали

В `endurance_reachable` высокие начальные состояния получаются после 8 s
обычного подъёма teacher от 75°. При передаче управления сохраняются поза,
скорость, силы, утомление, очередь задержки и вся история. Это только подготовка
учебных эпизодов; runtime по-прежнему управляется одной сетью. Два номинальных
прохода к 155° продлены до 30 s; добавлены отпускания после 75° со свежими
и отдельно утомлёнными сгибателями. Всего 26 семейств.

Предварительная проверка `runs/probe_teacher_reachable_families.py` завершила
12/12 опытов: шесть подготовленных состояний при 1 и 1.05 kg, по 20 s
непрерывной физики. Максимум 157.8505°, конечная ошибка ≤0.00034°.
Дополнительное удержание 155° на 30 s с исходной capacity трицепсов 0.95
также прошло: максимум 155.00065°, итог 155.00029°. Эти результаты относятся
к teacher, а не к обученной сети.

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 57 --threads 1 --warm-start-steps 60000 \
  --command-imitation --imitation-rounds 3 \
  --resume-imitation runs/d1_actor_calibrated_control.zip \
  --imitation-curriculum endurance_reachable --imitation-vertical-noise 0 \
  --imitation-inactive-flexor-margin 0.01 --imitation-weak-weight 6 \
  --output runs/d1_actor_calibrated_reachable.zip
```

Запуск завершён: 60 тыс. новых переходов, 103 обучающих и 31 отдельный
validation-эпизод, 20 тыс. validation-переходов, без PPO. Выбраны эпохи
106/40/120; RMSE возбуждения 0.001620/0.005315/0.002104. Первый раунд
имел меньшую ошибку действий, но срывался в движении; после двух раундов
исправлений closed-loop score снизился с 18326.12 до 3.47.
Подготовка teacher не сорвалась ни разу; сбор на состояниях сети во втором
и третьем раундах завершил по пять эпизодов при выходе за учебные 160°.
Веса: `d716b86b5c02ca05204885c99f5f9b2fd6d0e7ef71c9738c51f52b72d1f6abd3`.
Суммарно цепочка шести этапов использовала 220 тыс. обучающих переходов;
валидация и физическая подготовка высоких поз в этот бюджет не входят.

Отдельный `--suite vertical` с обычным начальным углом 75° завершён:

| Цель | Угол в 30 s | RMS ошибки последних 5 s |
| --- | ---: | ---: |
| 140° | 139.3149° | 0.6858° |
| 150° | 149.8483° | 0.1482° |
| 155° | 155.5000° | 0.4661° |
| 175° | 230.9664° | 55.8287° |

Для 155° максимальный угол 155.8918°, возбуждение всех сгибателей в последнем
окне точно нулевое, среднее возбуждение трицепсов 15.588%. Для 175° максимум
364.8995°: опыт завершил заданное время без численного сбоя, но **удержание
провалено**, пути меняют роли за областью исходной анатомии. Само
`completed_duration=true` не означает успешного управления.

`--suite extension`: отпускание, принудительный ноль и пассивный отдых
заканчиваются на 17.16744° с нулевым возбуждением. Точная команда 15° с полным
триггером пока даёт 17.6229° и лишние 2.871% возбуждения сгибателей:
это остаточная ошибка actor, её нельзя объяснять только пассивным равновесием.
При отпускании proxy реакции нижнего ограничения 0 против 40.56 N·m
при forced zero, но пик силы сухожилия выше: 560.36 против 150.90 N.
Торможение уменьшает удар в этом опыте, не даёт общего доказательства защиты.

Полный прогон `.venv/bin/python3 -m myo.evaluate --controller
runs/d1_actor_calibrated_reachable.zip --suite endurance --output
runs/d1_actor_calibrated_reachable_endurance.json` завершился с кодом 0:

| Цель | Угол в 300 s | Capacity сгибателей в 300 s | Capacity после 120 s release | Возбуждение в конце отдыха |
| --- | ---: | ---: | ---: | ---: |
| 75° | 74.4835° | 77.30% | 95.78% | 0 |
| 125° | 124.7557° | 80.33% | 94.74% | 1.0004% |

Удержание работает, но при восстановлении до capacity около 0.95 после высокой
цели вновь появляется небольшой остаток возбуждения. Короткие release-проверки
с начальным профилем 0.8/1 этого не обнаружили. Wall time двух опытов
234.66/162.63 s; среднее время физического шага управления 10.19/7.09 ms,
policy 0.69/0.45 ms. Прогоны шли параллельно с другой оценкой, поэтому это
наблюдение текущей нагрузки ноутбука, а не отдельный аппаратный benchmark.

Пробы `runs/probe_rest_excitation_history.json` и `_02.json` не подтвердили,
что постоянная недавняя история возбуждения сама по себе достаточна для этого
остатка: после 8 s физического возбуждения сгибателей 0.01 или 0.02 сеть
сразу выдавала ноль и сохраняла его 12 s, как и teacher из идентичного состояния.
Конечный угол 17.16744°. Точная зависимость остатка от траектории не установлена;
короткий покой не заменяет длительный непрерывный опыт.

`--suite holds` даёт 74.3981°/119.7252°/124.6873° через 30 s; RMS ошибки
последнего окна 0.6042°/0.2828°/0.2966°. Отдельная цель 156° тоже удержана:
итог 156.063°, максимум 157.195°, RMS ошибки 0.543°; это одиночный опыт.
Однако `--suite commands` обнаружил существенную регрессию опускания:
при 75° → 45° рука сначала достигает 45.12°, затем сползает до 18.37°;
при 105° → 45° итог 18.23°. В обучении этот режим был представлен только
с capacity сгибателей 0.85. Поэтому даже этот checkpoint ещё нельзя считать
универсально исправленным демо.

Рендер реального движения `MUJOCO_GL=egl .venv/bin/python3
runs/render_final_actor_qa.py --controller runs/d1_actor_calibrated_reachable.zip
--output runs/final_actor_qa/actor-155.json` сохранил три просмотренных кадра.
На 147.276° активация сгибателей 5.075%, трицепсов практически нулевая;
на 154.205° — 0.097% и 9.216%; в 30 s на 155.50° — практически ноль и 18.516%.
Пути конечны, разворота их направления нет. Это фактические состояния сети,
не постановочные позы; GLFW-взаимодействие и кожа здесь не проверялись.

Дополнительная последовательность 75° → 120° → 60° → 125° → 155° обнаружила
границу, которой не видно в отдельном старте 75° → 155°: после команды
125° → 155° в 23 s получено 160.88° и 0.730 rad/s, затем выход в область
разворота путей. Последующие команды уже не дают проверки обычного движения;
отпускание выше 130° в этом диагностическом сценарии не выполнялось.
Отчёт — `runs/final_actor_qa/command-sequence.json`.

`runs/probe_teacher_125_to_155.json` воспроизводит ту же проблему у teacher:
после 8 s физического достижения 125° новая цель 155° за секунду приводит
к 160.616° и 0.630 rad/s. Такие демонстрации не используются как образец
успешного движения. Это известное ограничение резкой смены высокой цели
у существующего command/teacher, а не устраняемый увеличением imitation-budget
недостаток сети. Физический ограничитель для скрытия срыва не добавлялся.
Обратные teacher-переходы с сохранением истории проходят:
155° → 145° даёт 144.99947°, 145° → 60° — 59.99583° после 12 s;
максимумы 155.00064°/144.99947°. Результат —
`runs/probe_teacher_reverse_vertical.json`.

После добавления этой подготовки `.venv/bin/python3 -m pytest -q`:
**69 passed, 2 warnings in 35.90 s**. Физический fingerprint не изменился.
В логе текущего опыта поле `warmup_physical_steps` содержит число шагов
управления по 0.02 s, а не физических подшагов. В коде следующих запусков
оно переименовано в `warmup_control_steps` с явным `warmup_control_dt_s`.

### Сохранение освоенного поведения и переходы между целями

Выбор весов исправлен после подтверждённой регрессии: в `balanced` первый
раунд имел closed-loop score 27.66, второй — 2079.28, однако раньше сохранялся
второй. Теперь исходный checkpoint и лучшие кандидаты всех раундов сравниваются
на одном наборе сценариев. Метаданные сохраняют выбранный раунд, эпоху и score;
неудачный следующий fit не перезаписывает победителя.

`endurance_transitions` сохраняет предыдущие 26 семейств и добавляет шесть:
свежее опускание 75° → 45°, физически подготовленное 105° → 45°,
155° → 145°, 145° → 60° и покой с сохранёнными целями 125°/155° при capacity
сгибателей 0.90–0.98 и свежих разгибателях. Начальные высокие позы достигаются
обычным 8 s движением teacher. Полный цикл содержит 21 тыс. меток;
бюджет 22 тыс. на раунд и validation покрывает все 32 семейства.
Девять подготовительных проходов добавляют 3600 шагов управления вне бюджета
меток. Физика и преобразование входа сети не изменились.

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 67 --threads 1 --warm-start-steps 44000 \
  --command-imitation --imitation-rounds 2 \
  --resume-imitation runs/d1_actor_calibrated_reachable.zip \
  --imitation-curriculum endurance_transitions --imitation-vertical-noise 0 \
  --imitation-inactive-flexor-margin 0.01 --imitation-weak-weight 6 \
  --output runs/d1_actor_calibrated_transitions.zip
```

Этап завершён: 44 тыс. новых переходов, 70 обучающих и 34 отдельных
validation-эпизода, 22 тыс. validation-переходов. Выбраны эпохи 80/80;
RMSE возбуждения 0.001974/0.002245. Score исходного checkpoint 10060.36,
после раундов 5097.76/3.00616. В первом раунде свежие опускания уже исправились,
но высокая цель колебалась; второй раунд исправлений на состояниях сети
восстановил её удержание. Все 32 семейства представлены в каждом раунде.
Сбор на actor завершил два эпизода при выходе за учебные 160°;
физических срывов и неудачных подготовительных проходов не было.
Финальный SHA:
`816cad5d63ba518d0f4e4771bc199e13897de2ecc10100739845080c9ef18399`.
Суммарно семь этапов использовали 264 тыс. обучающих переходов. Это imitation
с исправлениями на собственных состояниях, без последующих обновлений PPO.

После исправления отбора `.venv/bin/python3 -m pytest -q`:
**70 passed, 2 warnings in 26.37 s**. Первый запуск в ограниченном sandbox
завершился как 69 passed/1 failed из-за запрета локального UDP-сокета;
повтор с разрешённым loopback прошёл без изменения теста.
После добавления уже согласованного обратного маршрута в официальный
`--suite vertical`: `.venv/bin/python3 -m pytest -q tests/test_evaluate.py` —
**2 passed in 0.69 s**. Это сценарий, также используемый для выбора весов,
а не независимый holdout.

### Итоговые проверки сохранённого actor

Проверялся `runs/d1_actor_calibrated_transitions.zip` с указанным выше SHA,
без дообучения между сценариями. Физический fingerprint всех прогонов:
`23f8a1313177949964d42521e2fa721a0500a5cc733d92a551c77ed4ff143fa8`.
Фактические команды:

```bash
.venv/bin/python3 runs/evaluate_transitions_suites.py
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_calibrated_transitions.zip \
  --suite endurance --output runs/d1_actor_calibrated_transitions_endurance.json
.venv/bin/python3 runs/evaluate_transitions_jump.py
MUJOCO_GL=egl .venv/bin/python3 runs/render_final_actor_qa.py \
  --controller runs/d1_actor_calibrated_transitions.zip \
  --output runs/transitions_actor_qa/actor-155.json
```

Первый локальный helper последовательно вызывает официальный `myo.evaluate`
с `--suite vertical`, `extension`, `holds`, `commands`, затем дополнительный
30 s опыт с целью 156°. Отчёты:
`runs/d1_actor_calibrated_transitions_{vertical,extension,holds,commands,156}.json`.
Все процессы завершились с кодом 0; это само по себе не критерий успеха движения.

При массе 1 kg, свежих мышцах, старте с 75° и новой цели с 2 s:

| Цель | Угол в 30 s | RMS ошибки последних 5 s |
| --- | ---: | ---: |
| 75° | 74.5251° | 0.4801° |
| 120° | 119.8423° | 0.1439° |
| 125° | 125.4142° | 0.4127° |
| 140° | 139.7798° | 0.2381° |
| 150° | 149.9282° | 0.0701° |
| 155° | 155.2041° | 0.1363° |
| 156° | 155.175° | 0.6473° |

При цели 155° максимум 155.4630°, стандартное отклонение угла последних
5 s — 0.0611°. Возбуждения всех сгибателей в этом окне равны нулю,
среднее возбуждение трицепсов 12.66%, средняя активация 12.79%.
Обратный маршрут 75° → 155° → 145° → 60° завершился на 60.1028°,
RMS последнего удержания 0.1008°. Этот маршрут участвовал в выборе весов;
его успешное повторение не является независимой оценкой обобщения.

Команда удерживать 15° с полным триггером даёт 14.999934°: сгибатели выключены,
возбуждение трицепсов 6.2314%. Оно нужно против пассивного сопротивления модели.
Отпускание, принудительное обнуление и пассивный покой дают одинаковые 17.16744°
с нулевыми возбуждениями всех шести мышц в последнем окне. Runtime не маскирует
выход actor при trigger=0; транспортная задержка и активация сохранены.

В `commands` свежее опускание к 45° завершается на 44.6599°, сценарий
подъём–удержание–опускание — на 44.6006°. При trigger=0.1 цель 105° даёт
103.7504° за 6 s. Обычное отпускание и отпускание с исходной capacity 0.7
заканчиваются в пассивном покое с нулевыми возбуждениями. Однако до отпускания
в последнем сценарии RMS tracking составляет 20.3189°: уверенное управление
при одновременном сильном снижении capacity всех мышц не подтверждено.

Два непрерывных опыта `endurance` длятся по 420 s: команда удержания до 300 s,
затем 120 s trigger=0. Масса остаётся 1 kg, сбросов состояния и восстановления
в обход закона утомления нет.

| Цель | Угол перед отпусканием, 300 s | Capacity сгибателей, 300 s | Capacity сгибателей, 420 s |
| --- | ---: | ---: | ---: |
| 75° | 74.6471° | 77.2980% | 95.7727% |
| 125° | 125.9469° | 80.4010% | 96.3499% |

Оба опыта завершили всю длительность без физических/численных сбоев.
В 420 s угол 17.16744°, все возбуждения последнего окна равны нулю.
Восстановление — результат текущего capacity proxy; эти числа не устанавливают
время восстановления человека. Wall time 158.13/134.63 s, среднее время
шага управления физикой 6.918/5.884 ms, сети 0.413/0.358 ms; одновременно
выполнялись другие локальные проверки, поэтому это не изолированный benchmark.

EGL сохранил три реально просмотренных кадра финальных весов:
при 147.55° активация сгибателей 4.56%, трицепсов практически нулевая;
при 154.07° — 0.053%/0.657%; в 30 s при 155.20° — практически ноль/14.26%.
Все пути конечны, разворота плеч в этих кадрах нет. Это исходные кости и
процедурные ткани; проверка не включает кожу, UE или ввод в настоящем GLFW-окне.
Небольшое перекрытие подписи груза/кисти на высоких углах сохраняется.

Оставшиеся неудачные опыты записаны явно:

- При цели 175° максимум 365.26°, итог 233.47°. Отсутствие numerical failure
  не означает успешное управление: модель попадает за область исходных путей.
- Прямой переход 125° → 155° после 8 s удержания повторно проверен на итоговых
  весах (`runs/transitions_125_to155.json`): в 9 s угол 176.75°, скорость
  3.761 rad/s; максимум 365.37°, итог 237.07°, RMS последнего окна 81.99°.
  Аналогичный срыв teacher описан выше. Для таких переходов текущий контроллер
  не готов; скрытого верхнего ограничителя или спасательного сброса не добавлено.

## Исправление нейросетевого демо — 2026-11-01

Найдена ошибка начальных условий: `demo --controller runs/d1_actor_initial.zip`
с seed 0 использовало учебную рандомизацию checkpoint (`task_mode=curriculum`).
Получались **1.4554 kg и capacity=0.78094**, хотя обычное interactive-демо
начиналось с 1 kg и capacity=1. Теперь только `demo` при старте и явном **R**
передаёт номинальную массу конфигурации и capacity=1; обучение и headless-rollout
сохраняют рандомизацию. Во время движения состояние не сбрасывается.

Отдельно воспроизведена ошибка самого старого actor на равных условиях:
1 kg, capacity=1, начальный угол 75°, полный триггер, новая цель с 2 s,
непрерывный прогон 30 s. Физика, утомление, задержка и мягкий ограничитель
совпадают с checkpoint; `dynamics_sha256` не менялся.

```bash
.venv/bin/python3 runs/policy_repair_metrics.py --controller runs/d1_actor_initial.zip --output runs/policy_old_metrics.json
.venv/bin/python3 runs/policy_repair_metrics.py --controller heuristic --output runs/policy_teacher_metrics.json
.venv/bin/python3 runs/policy_repair_sequence.py --controller runs/d1_actor_initial.zip --output runs/policy_old_sequence.json
.venv/bin/python3 runs/policy_repair_sequence.py --controller heuristic --output runs/policy_teacher_sequence.json
```

| Цель | Старый actor: угол в 30 s | Heuristic: угол в 30 s |
| --- | ---: | ---: |
| 75° | 57.90° | 74.95° |
| 120° | 102.52° | 119.94° |
| 125° | 105.28° | 124.87° |

У старого actor при удержании 75° к концу осталось 70.19% capacity сгибателей,
у heuristic — 73.62%. При цели 125° сеть достигла максимум 117.73° и затем
сползала при недостаточном возбуждении. В старых условиях окна (1.4554 kg,
capacity=0.78094) максимумы для целей 120°/125° — только 102.56°/105.24°.
Это не подтверждает гипотезу, что вся ошибка объясняется утомлением.

В отдельной последовательности 75° → 120° → 60° → 125° (34 s) средние углы
старого actor в последних 3 s каждой команды — 64.08°/110.26°/50.28°/104.18°.
После удаления линейного дрейфа стандартное отклонение угла 0.001–0.005°;
смен знака скорости нет. **Устойчивое угловое дрожание этим опытом не
воспроизведено**; проверка настоящего GLFW-окна по-прежнему не выполнена.

`.venv/bin/python3 -m pytest -q`: **62 passed, 1 warning in 22.78 s**.
Запуск разрешал локальный loopback для UDP-теста. Добавлены проверки номинальных
условий при старте/reset демо и переноса нормализации вместе с PPO ZIP; изменение
кода преобразования признаков отвергается по fingerprint. Прежние checkpoints
без преобразования признаков сохраняют совместимость.

### Исправленный imitation actor

Фактически выполнено локально на CPU:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 7 --warm-start-steps 45000 \
  --command-imitation --imitation-rounds 3 --log-std-init -4 \
  --output runs/d1_actor_corrected.zip > runs/d1_actor_corrected.log
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_corrected.zip \
  --output runs/d1_actor_corrected_evaluation.json
.venv/bin/python3 -m myo.evaluate --suite holds --controller runs/d1_actor_initial.zip \
  --output runs/d1_actor_initial_holds.json
.venv/bin/python3 -m myo.evaluate --suite holds --controller runs/d1_actor_corrected.zip \
  --output runs/d1_actor_corrected_holds.json
.venv/bin/python3 runs/policy_repair_metrics.py --controller runs/d1_actor_corrected.zip \
  --output runs/policy_corrected_metrics.json
.venv/bin/python3 runs/policy_repair_sequence.py --controller runs/d1_actor_corrected.zip \
  --output runs/policy_corrected_sequence.json
.venv/bin/python3 runs/policy_repair_metrics.py --controller runs/d1_actor_corrected.zip \
  --targets 45 90 110 130 --output runs/policy_corrected_extra_metrics.json
```

MLP 128×128 получает все прежние причинные наблюдения с историей. Нормализация
вычислена только по первому тренировочному набору и затем заморожена; buffers
переезжают вместе с ZIP. Три раунда по 15 тыс. переходов, всего 60 эпизодов;
вероятность выполнения teacher-action 1.0 → 0.3 → 0.0. Во всех раундах label —
heuristic на **текущем** состоянии; небольшие возмущения teacher-action при
сборе данных не попадают в label. Оптимизация — 180 эпох на раунд с выбором
по отдельным validation-эпизодам. В runtime остаётся только один actor без
подмешивания heuristic, прямого момента или изменения мышечной механики.

Validation: 4000 переходов, 5 отдельных эпизодов, seed 110007; RMSE возбуждений
по раундам 0.2163 → 0.1965 → 0.1705. Это небольшой и неравномерный набор:
55% переходов относятся к удержаниям 128–130°. Поэтому само уменьшение этой
ошибки не считается доказательством управления; ниже отдельные замкнутые опыты.

| Цель, непрерывно 30 s | Старый actor: конечный угол | Новый actor: конечный угол | Новый: RMSE последних 5 s |
| --- | ---: | ---: | ---: |
| 75° | 57.90° | 74.18° | 0.99° |
| 120° | 102.52° | 115.41° | 4.62° |
| 125° | 105.28° | 123.75° | 1.02° |

При цели 125° максимум нового actor **125.54°**. При удержании 75° конечная
capacity сгибателей **73.38%**, близко к heuristic **73.62%**. Модель утомления
не ослаблялась; это инженерный proxy, а не физиологически откалиброванный темп.
Для дополнительных целей 45°/90°/110° конечные углы 43.25°/86.13°/105.12°:
остаточная ошибка обратной связи заметна и в середине диапазона.
При цели 130° достигнут максимум 129.57°, затем угол снижается до 124.81°
при полном возбуждении сгибателей и capacity 0.280. Здесь сохраняется
физическое ограничение утомлённой модели, описанное ниже для heuristic.

Три основных удержания дополнительно воспроизведены через сохранённый в коде
`myo.evaluate --suite holds`: все шесть сравнительных прогонов старого и нового
actor завершили 30 s без срыва и подтвердили конечные углы таблицы. Режим
продолжает учебный time limit без сброса физического состояния, как `demo`;
обычные шесть сценариев оценки сохраняют прежнее ограничение эпизода.
Итоговый `.venv/bin/python3 -m pytest -q`: **63 passed, 1 warning in 14.12 s**;
предупреждение SB3 о диапазоне действий прежнее. `git diff --check` — без ошибок.

При смене 75° → 120° → 60° → 125° новый actor имеет средние углы в последних
3 s удержания 73.08°/118.68°/56.45°/124.24°. Остаточные изменения — преимущественно
медленный дрейф; после его удаления STD угла не превышает 0.012°.
В дополнительных тяжёлых условиях (1.455 kg, начальная capacity 0.781, 20 s)
цели 110°/125° заканчиваются на 108.63°/122.45°, RMSE последних 5 s 0.69°/1.99°.
Отчёты: `runs/review_corrected_heavyweak.json`, `runs/review_teacher_heavyweak.json`.
Все перечисленные прогоны завершились без численного/физического срыва.

Стандартный подъём–удержание–опускание: RMSE **5.35°** вместо прежних **9.73°**;
управляемое опускание — **4.79°**. Все шесть сценариев завершены; состояния
перед ветвлением controlled lower/release/forced zero совпадают.
После release скорость движения к пределу **1.48 rad/s** против **4.30 rad/s**
при forced zero; реакция жёсткого ограничителя **0 против 40.29 Nm**.
При этом пик силы сухожилия **823 N против 166 N**: снижение скорости удара
не означает улучшения всех нагрузочных метрик. После release tracking-ошибка
не учитывается, потому что нулевой триггер снимает задачу удержания угла.

Это улучшенная imitation-policy, **не успешная PPO-policy и не гарантия защиты**.
Компенсация утомления остаётся неточной, особенно при малой capacity и высоких
углах. Новые веса сохранены отдельно; прежние не перезаписывались. Настоящее
GLFW-окно, субъективная плавность и произвольные команды пользователя здесь
не проверены. `runs/` содержит локальные артефакты и не включается в репозиторий.

## Диагностика сгибания около 125° — 2026-11-01

По наблюдению пользователя выполнены headless-сравнения при цели 130°, старте
75°, грузе 1 kg и исходной capacity=1. Производственные настройки и веса не
менялись; варианты без утомления/пассивного ограничителя созданы только для
сравнения в памяти. Лимит эпизода продолжен так же, как в интерактивном окне.

```bash
.venv/bin/python3 runs/upper_angle_qa/heuristic.py > runs/upper_angle_qa/heuristic.log
```

| Heuristic, длительность 30 s | Максимальный угол | Угол в 30 s | Capacity сгибателей в 30 s |
| --- | ---: | ---: | ---: |
| Обычные настройки, trigger=1 | 129.47° | 124.45° | 0.267 |
| Без утомления, trigger=1 | 130.00° | 130.00° | 1.000 |
| Без мягкого ограничителя, trigger=1 | 129.93° | 129.93° | 0.562 |
| Обычные настройки, trigger=0.5 | 128.01° | 122.94° | 0.457 |

В обычном варианте на 25 s угол **125.62°**, возбуждение сгибателей **1.0**,
capacity **0.311**. Четыре прогона завершились без физического termination.
Подробности сил/моментов/длин каждые 5 s: `runs/upper_angle_qa/heuristic.json`.

Мягкая пружина ограничителя начинается при 120°; её сопротивление при нулевой
скорости равно **1.52 Nm** на 125° и **6.09 Nm** на 130°. Это выбранный
инженерный параметр, не откалиброванное сопротивление локтя человека.
Гравитационный момент на этих углах уменьшается: **2.17 → 1.67 Nm**.
Сгибатели при этом укорачиваются и теряют силовую эффективность; растянутые
разгибатели создают пассивный разгибающий момент.

Отдельно решено статическое мышечно-сухожильное равновесие в фиксированных позах
с активацией сгибателей 1 и разгибателей 0. Ни фиксация позы, ни мгновенная
активация из этого диагностического расчёта не перенесены в runtime:

| Угол | Требуемый мышечный момент, Nm | Доступный при capacity=1 | При capacity=0.3 |
| --- | ---: | ---: | ---: |
| 120° | 2.655 | 21.977 | 5.657 |
| 125° | 3.693 | 17.318 | 4.169 |
| 130° | 7.761 | 12.656 | 2.718 |

Доступный момент учитывает пассивное противодействие разгибателей.
Это статические значения данного приближения, не обещание достижимости позы
при задержках, движении и накоплении утомления. Файл: `runs/upper_angle_static.json`.

`d1_actor_initial.zip` в отдельном 20 s опыте с той же командой достигает
**120.61° на 2 s**, при capacity **0.970** и возбуждении сгибателей около
**0.206**; к 20 s угол **112.83°**, capacity **0.755**. Здесь недостаточная
команда actor видна до значимого утомления. Файл: `runs/upper_angle_actor.json`.
Предел 125° не зашит в код: верхняя граница диапазона 130°, а конкретная
недостижимая поза зависит от настроек сопротивления, состояния и контроллера.

## Непрерывное демо и раздельные ткани — 2026-11-01

Исправлен автоматический reset окна по лимиту обучающего эпизода: раньше он
происходил каждые 20 s для interactive-конфига или 10 s для текущих весов.
`demo` и `rollout --viewer` продолжают отсчёт времени, мышечное состояние,
утомление, задержанные команды и историю. Конфигурация checkpoint не меняется.
Физический guard останавливает окно до **R**, **Space** его не обходит.
Headless-rollout, обучение и оценка сохраняют прежние границы эпизодов.

В режиме **1 / tissues** одновременно показаны активация брюшка и натяжение
сухожилия. Раздельные длины волокна и сухожилия определяют границы тканей;
сокращение утолщает брюшко, растяжение утончает. Для сухожилия утончение действует
сверх slack length; нулевая длина не создаёт бесконечного радиуса. Геометрия
сохраняет нативные огибания MuJoCo. Это процедурная диагностическая форма,
не BodyParts3D-поверхности, Flesh или кожа. Суммарное сухожилие поделено между
концами поровну — явное визуальное допущение.

Фактически выполнено:

```bash
.venv/bin/python3 -m pytest -q tests/test_demo.py -k 'cli or horizon or physical_failure'
.venv/bin/python3 -m pytest -q tests/test_demo.py
.venv/bin/python3 -m pytest -q
MUJOCO_GL=egl .venv/bin/python3 runs/render_tissue_qa.py
git diff --check
```

Проверка цикла: **6 passed**; целевая проверка окна/геометрии: **14 passed**;
итоговый полный набор после исправления нулевой длины: **60 passed, 1 warning
in 13.58 s**. Прежнее предупреждение SB3 о диапазоне действий `[0,1]`.
Для полного набора разрешены локальные UDP-сокеты. `git diff --check` чист.

Дополнительно через настоящий CLI/физику MyoArm, с подменённым окном и без
ожидания wall clock, выполнены **42 s heuristic** и **22 s imitation actor**.
В обоих случаях один эпизод, ноль физических срывов, монотонное время пакетов;
пройдены по два прежних лимита без reset. Артефакты:
`runs/continuous_demo_qa/`. Это проверка цикла и загрузки прежних весов,
не проверка настоящих событий GLFW или качества длительного управления.

Через EGL отрисованы девять кадров: 15°, 45°, 75°, 105°, 129°, сокращение
при фиксированных 75° и три дополнительных цветовых режима. Проверены крайние
позы и различие расслабленной/напряжённой ткани, читаемость двух легенд;
камера сдвинута, чтобы уменьшить перекрытие кисти подсказками. Кадры и измерения:
`runs/tissue_viewer_qa/`. При фиксированных костях и возбуждении 0.8 на 300
мышечных подшагах у BIClong длина волокна изменилась **128.01 → 119.73 mm**,
сухожилия **277.04 → 285.31 mm**, радиус брюшка **10.07 → 10.41 mm**.
Это изометрический проверочный стенд мышцы; прикладывать скрытый момент
фиксации в интерактивную физику он не добавляет. Рендер не меняет физическое
состояние, что проверяется снимками до/после.

Настоящее GLFW-окно в текущем окружении без дисплея не запускалось. Физический
fingerprint не менялся; ранее сохранённый imitation actor совместим.
Две постоянные цветовые полосы кешируются, чтобы не вычислять их каждый кадр.

## Linux-этап D1 — 2026-11-01

Реализованы и проверены MyoArm с одним подвижным локтем, шесть внешних
мышечно-сухожильных приводов, команды угла/триггера, 200 ms истории,
сценарная оценка, MuJoCo-изображение и Python-канал локальных команд.
UE, Flesh, BodyParts3D-поверхности мышц, подкожный объём и кожа не создавались.
Кожа остаётся обязательным критерием полного D1.

Окружение: Linux, Python **3.12.16**, MuJoCo **3.17.0**, Gymnasium **1.4.0**,
NumPy **2.5.4**, PyTorch **2.15.0+cpu**, Stable-Baselines3 **2.9.2**,
pytest **9.2.0**. Полный проверенный список — `requirements-verified.txt`.
Шаг физики 1 ms, управление 20 ms, моторная задержка 40 ms.
Измерения относятся к текущему Linux-окружению; это не результат Windows/UE.

### Установка и импорт

Фактически выполнено:

```bash
UV_CACHE_DIR=/tmp/myo-uv-cache PATH="$HOME/.local/bin:$PATH" bash scripts/setup.sh
UV_CACHE_DIR=/tmp/myo-uv-cache "$HOME/.local/bin/uv" pip install \
  --python .venv/bin/python3 torch --index-url https://download.pytorch.org/whl/cpu
UV_CACHE_DIR=/tmp/myo-uv-cache "$HOME/.local/bin/uv" pip install \
  --python .venv/bin/python3 --editable '.[train]'
.venv/bin/python3 scripts/prepare_myoarm.py
```

`setup.sh` завершился успешно, `pip check` не нашёл несовместимостей.
Для установки потребовалось разрешение sandbox на сеть; для cache использован
записываемый `/tmp`. Облачные сервисы обучения не подключались.
MyoArm закреплена на `93b0ca8f4ec90c9899ee7f05fee561e9911da91b`: 39 проверенных
исходных файлов, 33 mesh assets, 1 DOF, 0 встроенных actuators, 6 пространственных
путей. Исходные и производные файлы находятся в игнорируемом `data/myoarm`.
Происхождение и ограничения — [myoarm.md](myoarm.md).

### Автоматические проверки

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_demo.py tests/test_commands.py
git diff --check
```

Итоговый полный набор после добавления imitation initialization и CLI:
**55 passed, 1 warning in 21.72 s**. Предупреждение SB3 рекомендует
симметричный action space; наш `[0,1]` сохраняет явную семантику возбуждения.
После исправления учёта текущего trigger в CLI и выбора ручного режима для
внешнего ввода целевая повторная проверка: **13 passed in 1.50 s**.
`git diff --check` — без замечаний. Полный набор запускался с разрешением
локальных сокетов: без него UDP-тест блокируется sandbox до отправки пакета.

### Механика и изображение

Проверены равенство `r=-dL/dq`, совпадение концов отображаемых путей с физическими
sites, отсутствие нативной мышечной/сухожильной силы, крепление груза к кисти,
независимость отрисовки от состояния физики. На дополнительной сетке из 101 позы
максимальное расхождение плеча и конечной разности — **1.22e-10 m**.

Два 10 s опыта toy-геометрии при шагах 1/0.5/0.25 ms показывают сходимость первого
порядка. Максимальное расхождение приложенной силы на паре 1/0.5 ms — **0.141 N**;
силы снимка конечной позы — **1.430 N**, при следующем делении шага — **0.719 N**.
Снимок и приложенная сила намеренно различаются: повторного шага ткани нет.
При прогоне всех шести мышц по реальным путям MyoArm, 4 s, 15–130°, 0.5 Hz,
с возбуждением 0 и 1 максимальная невязка решения **1.17e-7 N**, не более
6 итераций решателя. Это ограниченные численные проверки, не анатомическая
валидация или доказательство устойчивости для любых параметров.

Через `MUJOCO_GL=egl` и `myo.demo.render_frame()` отрисованы и просмотрены
45°, 75°, 105°, 129° при 960×720, режимы активации, силы и strain. Кадры:
`runs/viewer_qa/`. Камера исправлена против перекрытия кисти числовой панелью.
На изображении кости и пути мышц; объёмные мышечные брюшки и кожа отсутствуют.
События клавиатурной очереди проверены тестом; настоящее GLFW-окно с мышью
в этом окружении не проверялось.

Для самой MyoArm дополнительно выполнен `python3 runs/qa_timestep.py`:
6 s удержания/отпускания heuristic при шагах 1 и 0.5 ms с неизменными периодом
управления 20 ms и задержкой 40 ms. Максимальные расхождения: угол **0.00799 rad**,
скорость **0.0793 rad/s**, активация **0.0200**, приложенная сила **16.95 N**.
Контроллер с пороговым торможением выбирает разные команды на немного различных
траекториях; это измерение чувствительности замкнутого контура, не утверждение
об эквивалентности бэкендов. Результат: `runs/timestep_qa.json`.

### Сценарии и обмен

```bash
.venv/bin/python3 -m myo.evaluate --controller heuristic --seed 101 \
  --output runs/d1_heuristic_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller zero --seed 101 \
  --output runs/d1_zero_evaluation.json
.venv/bin/python3 runs/qa_loopback.py
```

Оба набора из шести сценариев завершены без численного сбоя или выхода за
аварийные границы. Ветви controlled_lower/release/forced_zero имеют одинаковый
hash состояния перед разделением **внутри каждого контроллера**.
Heuristic в подъёме–удержании–опускании: **RMSE 5.58°**, конечный угол **44.93°**.
Слабый триггер 0.1 не поднимает груз 1 kg к 105°: конечный угол **17.79°**.

Сравнение после 2 s одинакового удержания heuristic:

| Метрика после отпускания | Heuristic с торможением | Принудительное нулевое возбуждение |
| --- | ---: | ---: |
| Пик скорости к нижнему пределу | 1.90 rad/s | 4.34 rad/s |
| Пик реакции численного joint limit | 0 Nm | 40.85 Nm |
| Пик отдельной сухожильной силы | 857.49 N | 164.75 N |

Торможение уменьшает удар, но увеличивает натяжение. Это результат эвристики,
не доказательство обученной защиты; нагрузки названы инженерными прокси.
У `zero` подъём–удержание–опускание даёт RMSE **63.78°**.

`runs/qa_loopback.py` — локальный проверочный сценарий CLI: получен 51 пакет
V2 за 1 s симуляции, команда trigger=0.7 принята, устаревший sequence отвергнут,
после timeout trigger стал 0; масса сохранилась, физического срыва не было.
Результат — `runs/loopback_qa.json`. Сокеты использовали только `127.0.0.1`;
для проверки понадобилось разрешение sandbox на локальные сокеты.

### Обучение: проверка поведения, включая неудачные опыты

Фактически выполнены следующие локальные CPU-опыты без predictor:

```bash
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 100000 --seed 0 --output runs/d1_ppo.zip
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 10000 --seed 1 --warm-start-steps 10000 --log-std-init -2 \
  --output runs/d1_ppo_warm.zip
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 0 --seed 1 --warm-start-steps 10000 --log-std-init -2 \
  --output runs/d1_actor_initial.zip
.venv/bin/python3 -m myo.train --config configs/d1_train.json \
  --steps 5000 --seed 1 --warm-start-steps 10000 --log-std-init -4 \
  --learning-rate 0.0001 --target-kl 0.01 --output runs/d1_ppo_low_noise.zip
.venv/bin/python3 -m myo.evaluate --controller runs/d1_ppo.zip \
  --seed 101 --output runs/d1_ppo_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_ppo_warm.zip \
  --seed 101 --output runs/d1_ppo_warm_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_actor_initial.zip \
  --seed 101 --output runs/d1_actor_initial_evaluation.json
.venv/bin/python3 -m myo.evaluate --controller runs/d1_ppo_low_noise.zip \
  --seed 101 --output runs/d1_ppo_low_noise_evaluation.json
```

| Контроллер | Демонстрации / PPO transitions | RMSE подъём–удержание–опускание | Итог |
| --- | ---: | ---: | --- |
| Heuristic | — | 5.58° | Диагностический ориентир |
| PPO с нуля | 0 / 100096 | 63.75° | Почти нулевые возбуждения, груз внизу |
| Imitation → PPO | 10000 / 10112 | 63.12° | Дообучение разрушило полезную инициализацию |
| Только imitation | 10000 / 0 | 9.73° | Полезное, но неточное выполнение команд |
| Imitation → PPO, меньшие шум и learning rate | 10000 / 5120 | 46.37° | Избыточное сгибание, команда release не выполняется |

Обучение с нуля завершилось примерно за 629 s, но **не дало рабочей policy**.
Низкие нагрузки после release у провалившихся PPO не доказывают торможения:
они не удержали исходный угол ещё до отпускания.
Последний короткий опыт с `std≈0.0183`, ограничением KL и меньшим learning rate
тоже ухудшил actor: после release рука осталась на **123.39°**. Он не выбран для
демо. Изменение этих параметров само по себе не исправило обучение; необходима
дальнейшая работа над PPO и reward, а не увеличение бюджета вслепую.

Imitation обучает тот же MLP actor `[64,64]` на причинных демонстрациях
диагностического heuristic. Seed демонстраций 10001; 18 эпизодов для обучения,
2 целиком отделённых эпизода для выбора весов; 100 epochs. RMSE возбуждения
на этих validation-эпизодах **0.01465**. Это другая метрика, не ошибка движения.
В runtime действует только actor; нет переключения на teacher, отдельной
защитной сети или недоступных будущих команд. Результат получен имитацией
инженерной эвристики, а не самостоятельным открытием защитного поведения PPO.

Для imitation-only все шесть стандартных сценариев завершились без численного
сбоя или аварийного выхода; состояния перед разделением ветвей идентичны.
После подъёма и опускания итоговый угол **36.59°** при цели 45° — заметная
неточность остаётся. Слабый триггер 0.1 не поднял груз, итог **17.95°**.
Сравнение release после одинаковых 2 s удержания actor:

| Метрика после отпускания | Actor | Принудительный ноль после того же actor |
| --- | ---: | ---: |
| Пик скорости к нижнему пределу | 1.23 rad/s | 4.10 rad/s |
| Пик реакции численного joint limit | 0 Nm | 37.53 Nm |
| Пик отдельной сухожильной силы | 675.14 N | 180.22 N |
| Среднее превышение trigger по мышцам и времени | 0.0281 | 0 |

Торможение здесь уменьшило скорость/удар, но увеличило натяжение; нулевая реакция
численного ограничителя не означает отсутствия пассивного сопротивления.
Этого опыта недостаточно для общей гарантии защиты или принятия полного D1.

Дополнительно выполнен 10 s rollout сохранённого actor в его curriculum:

```bash
.venv/bin/python3 -m myo rollout --controller runs/d1_actor_initial.zip \
  --seconds 10 --output runs/d1_actor_rollout.jsonl
```

RMSE **10.51°** на 405 кадрах с trigger > 0, физических срывов 0.
500 control steps: среднее `env.step` **8.31 ms**, p95 **8.97 ms**;
среднее исполнение policy **0.418 ms**, p95 **0.593 ms**. Время симуляции 10 s,
wall time **4.84 s** с записью JSONL. Параллельно выполнялись другие CPU-проверки;
это измерение данного запуска без окна, не FPS графики или UE.
Физический fingerprint всех этих весов:
`844ab19ae6e64fba812243c727d525dcca01de30d70ec559afe26016a38a938c`.

### Отложенные условия для imitation actor

После фиксации `d1_actor_initial.zip` отдельно выполнено:

```bash
.venv/bin/python3 runs/d1_holdout_audit.py > runs/d1_holdout_audit.log
```

Четыре сценария выбраны до просмотра их результатов. Они не использовались
для подбора гиперпараметров actor; содержат другие условия, а не только другой
seed стандартной фиксированной оценки. Начальный угол 75°, trigger=1;
неуказанные масса/capacity/скорость равны 1 kg / 1 / 0 rad/s.

| Сценарий, seed | Условия и команды от начала опыта |
| --- | --- |
| `light_lift_release`, 4201 | 0.5 kg; 105° в 0.8 s, release в 2.4 s; длительность 6 s |
| `heavy_fatigued_release`, 4202 | 2 kg, capacity=0.7; release в 2.4 s; 6 s |
| `moving_early_release`, 4203 | Начальная скорость −1 rad/s; release в 0.4 s; 4 s |
| `reversal_release_repress`, 4204 | 105° в 0.6 s, 45° в 1.6 s, release в 2.3 s, 90°/trigger=1 в 3.7 s; 7 s |

Каждый выполнен с actor, heuristic и принудительным нулём после того же actor.
Все 12 прогонов дошли до заданной длительности без численного сбоя и срабатывания
грубого аварийного guard. Начальные состояния совпадают; во всех четырёх парах
actor/forced-zero совпадают также состояния перед отпусканием.

| Метрика по четырём сценариям | Actor | Heuristic | Ноль после actor |
| --- | ---: | ---: | ---: |
| Tracking RMSE при trigger > 0 | 12.08° | 7.88° | 38.18° |
| Максимальная скорость разгибания после release, на control frames | 4.27 rad/s | 4.39 rad/s | 5.09 rad/s |
| Пик реакции joint limit после release | 38.80 Nm | 31.19 Nm | 117.68 Nm |
| Пик отдельной сухожильной силы после release | 726.55 N | 871.45 N | 250.20 N |
| Среднее возбуждение после release | 0.0368 | 0.0377 | 0 |

Метрики release используют только кадры с trigger=0; пики сил — физические
подшаги. Forced-zero остаётся выключенным после повторного нажатия, поэтому
его общий tracking RMSE включает намеренный отказ от этой команды.
Heuristic и actor имеют разные траектории до release; их ветви напрямую
не являются опытом из одного физического состояния.

**Тяжёлый груз со сниженной capacity всё же достигает ограничителя:** у actor
минимум угла 14.36° при номинальном нижнем пределе 15° и ненулевая реакция joint
limit. Отсутствие аварийного termination не означает успешной защиты.
Результаты: `runs/d1_holdout_audit.json`, трассы: `runs/d1_holdout_traces.jsonl`.
Имитация полезна для исследования, но поведенческая приёмка полного D1 не закрыта.

---

# Историческая проверка V0

Дата: **2026-10-29**. Проверки выполнены локально в headless Linux-окружении.
Это отчёт о реализации и ограниченных экспериментах, не валидация биомеханики
человека и не измерение будущей UE-сцены.

## Окружение

- Python 3.12.14.
- MuJoCo 3.17.0, Gymnasium 1.4.0, NumPy 2.5.4.
- PyTorch 2.15.0+cpu, Stable-Baselines3 2.9.2, pytest 9.2.0.
- Полный список установленного окружения: [requirements-verified.txt](../requirements-verified.txt).
- Шаг физики 1 ms, период управления 20 ms, моторная задержка 40 ms.
- Собственная модель: 1 DOF, четыре мышцы, nominal payload 1 kg.

GPU, Unreal Engine, графический дисплей и анатомические datasets для этих
проверок не использовались. Данные и веса опытов записывались в игнорируемый
`runs/`; в репозитории остаются код, конфигурации, тесты и этот отчёт.

## Автоматические тесты

```bash
OPENBLAS_NUM_THREADS=1 python3 -m pytest -q
```

**76 passed**, одно предупреждение SB3, время данного запуска 7.85 s.
Предупреждение рекомендует симметричный диапазон actions; в V0 намеренно
используется физический контракт excitation `[0,1]`.

Проверены:

- точная задержка и её отличие от фильтра активации;
- натяжение, slack, равновесие, изометрическое укорочение волокна и энергия;
- fatigue/recovery, локальная устойчивость и изменение шага интегрирования;
- знак мышечного момента, гравитация, закреплённое плечо, reset и seed;
- отдельные ROM/load/stretch penalties и coactivation при неизменной позе;
- признаки очереди задержки и совместимость observation/action contract;
- причинность predictor, разделение эпизодов и train-only normalization;
- сохранение/загрузка predictor и отклонение несовместимых артефактов;
- JSON/SI, отсутствие NaN/Infinity и разделение activation/force;
- перенос PPO + metadata + bundled predictor в новую папку и последующий запуск.

Тест PPO условный: если train extra не установлен, он пропускается. Остальные
проверки не требуют PyTorch. Workflow GitHub Actions устанавливает base/dev и
проверяет CPU-среду; факт локального прохождения не подменяет его отдельный статус.

Первый CI-прогон выявил различие около `6.94e-18` между одиночным и пакетным
матричным вычислением на другой BLAS/CPU сборке. Тест исправлен: JSON roundtrip
по-прежнему проверяет точное совпадение при одинаковой форме входа, а сравнение
GEMV/GEMM использует `rtol=1e-14, atol=1e-15`. Физика и predictor не изменялись.

## Повторная проверка установки после ошибки ensurepip

После сообщения пользователя о системном Python 3.10 проверен новый
`scripts/setup.sh` в отдельной копии репозитория, начиная с неполной `.venv`:

- uv 0.13.4 скачал managed CPython **3.12.15** и создал окружение с pip **26.2.2**;
- editable-установка `.[dev]` завершилась; `pip check` не нашёл конфликтов;
- marker из старой `.venv` сохранился в уникальном backup;
- повторный запуск использовал исправную `.venv`, сохранил marker внутри неё
  и не создал дополнительного backup;
- `OPENBLAS_NUM_THREADS=1 .venv/bin/python3 -m pytest -q`: **75 passed, 1 skipped**,
  4.89 s; PPO-тест пропущен, поскольку train extra не устанавливался;
- 10 s heuristic rollout: RMSE **1.998°**, физических срывов **0**.

Это повторная проверка установки base/dev на Linux с новой patch-версией Python,
а не повторное обучение PPO. Первоначальное окружение 3.12.14 и результаты
обучения ниже сохранены как отдельный проведённый эксперимент. В CI также
добавлено создание неполной `.venv` и проверка её сохранения перед установкой.

## Проверка связи тканей с механикой

Два 10-секундных сценария сравнивались при dt=1 ms и 0.5 ms, с неизменными
20 ms control period, 40 ms delay, seed и начальными условиями.

| Максимальное различие | Heuristic controller | Постоянное excitation |
|---|---:|---:|
| Угол | 0.00137 rad | 0.000914 rad |
| Угловая скорость | 0.00921 rad/s | 0.00579 rad/s |
| Сила одного сухожилия | 0.110 N | 0.0635 N |

Постоянная команда: `[0.15, 0.15, 0.15, 0.04]`. Все четыре прогона дошли до
time limit без физического termination. Проверены знак мощности по virtual work,
локальный residual и неотрицательность упругих энергий/диссипации.

Это проверка двух сценариев; она не доказывает сходимость или устойчивость для
произвольной жёсткости, груза и шага. First-order split оставляет небольшое
различие времени геометрии и последней рассчитанной силы; см. [model.md](model.md).

## Диагностический контроллер

```bash
python3 -m myo rollout --seconds 10 --controller heuristic --seed 0 \
  --output runs/curl-smoke.jsonl
```

Результат этого запуска:

- RMSE угла **1.998°**;
- RMSE угловой скорости **0.08335 rad/s**;
- физических срывов **0**;
- mean reward **0.9830**.

Это результат heuristic с preview известной команды, а не обученной сети.
Он подтверждает, что упрощённой системой можно выполнить исходную задачу.
Первоначальные дополнительные прогоны seed 1/2 дали около 3.10°/2.79° без срыва.

Зафиксированное wall time headless-прогона — около 0.86 s на 10 s симуляции.
Mean `env.step` около 1.54 ms, p95 около 2.23 ms; один вызов включает 20
физических подшагов. Это наблюдение в текущем окружении без целевого аппаратного
профиля. Оно не является обещанием FPS, точным бюджетом одного `mj_step` или
производительностью полного тела/Unreal. CLI сообщает состав измерения.

## Предиктор

```bash
python3 -m myo.predictor collect --episodes 8 --horizon 0.1 \
  --controller heuristic --output runs/predictor-data-smoke.npz
OPENBLAS_NUM_THREADS=1 python3 -m myo.predictor train \
  --data runs/predictor-data-smoke.npz --epochs 100 \
  --output runs/predictor-smoke.json
```

Получено 3968 пар, 2976 train samples и 992 validation samples. Train episodes:
`0,1,3,5,6,7`; validation episodes: `2,4`. Сеть: 185 входов → 32 tanh units →
два выхода. Горизонт 100 ms, или пять шагов контроллера.

| Прогноз | Validation RMSE ошибки угла, rad | Validation RMSE ошибки скорости, rad/s |
|---|---:|---:|
| Ошибка равна нулю | 0.055267 | 0.132163 |
| Текущая ошибка сохранится | 0.015765 | 0.167786 |
| Обученный predictor | **0.008595** | **0.029475** |

Лучший epoch — 100; validation использовалась для выбора весов. Независимого
test set в этом smoke-опыте нет. Эти результаты относятся к heuristic policy,
которая собрала данные. Они **не доказывают**, что добавление predictor улучшает
PPO, компенсирует все задержки или переносится на другую задачу.

Wrapper проверен в реальном цикле env. С данным обученным predictor выполнен
отдельный PPO smoke на 128 переходов, сохранение артефактов и 2-секундный rollout
загруженной политики. Это проверка совместного пути, а не сравнение качества:
длительность, seed и объём обучения отличаются от остальных опытов.

## PPO: короткий smoke и стандартный бюджет

```bash
python3 -m myo.train --steps 4096 --seed 0 --threads 1 \
  --output runs/ppo-smoke.zip
python3 -m myo rollout --controller runs/ppo-smoke.zip --seconds 10 --seed 100
```

После 4096 transitions checkpoint успешно загрузился. На одном 10-секундном
эпизоде seed 100: RMSE **53.07°**, mean reward **0.1557**, физических срывов 0.
**Этот короткий запуск не освоил движение.** Отсутствие аварийного termination
не считается успехом tracking; сравнение с heuristic выше это показывает.

Затем выполнен стандартный бюджет из README:

```bash
python3 -m myo.train --steps 100000 --seed 0 --threads 1 \
  --output runs/ppo-100k.zip
python3 -m myo rollout --controller runs/ppo-100k.zip --seconds 10 --seed 100
```

Фактически выполнено **100096 transitions** (782 полных PPO rollout chunks).
Политика без predictor оценена детерминированно на трёх 10-секундных эпизодах;
для сравнения heuristic проверен на тех же seed и конфигурации.

| Seed | PPO RMSE угла | Heuristic RMSE угла | PPO mean reward | Физические срывы PPO |
|---|---:|---:|---:|---:|
| 100 | 6.97° | 2.79° | 0.8255 | 0 |
| 101 | 7.52° | 3.12° | 0.8048 | 0 |
| 102 | 8.38° | 3.30° | 0.7731 | 0 |

Контроллер научился выполнять tracking в этом ограниченном опыте и улучшился
относительно короткого запуска. Heuristic остаётся точнее. Три эпизода не
устанавливают статистическую надёжность, естественность движения или перенос
на другой груз/жёсткость. Для приёмки D1 нужен более широкий заранее заданный
test set; predictor здесь не использовался, поэтому сравнение его пользы ещё впереди.

## Простое окно демо и схема активаций

После добавления `python3 -m myo demo` выполнен полный локальный набор:
`OPENBLAS_NUM_THREADS=1 .venv/bin/python3 -m pytest -q` — **80 passed**, одно
прежнее предупреждение SB3, 7.64 s. Четыре новые проверки покрывают:

- неизменность физической model/data и мышечных состояний при построении сцены;
- изменение только цвета при изменении активаций в фиксированной позе;
- отсутствие шагов физики и вызовов policy на паузе, полный reset и остановку
  цикла после закрытия;
- закрытие до первого шага с корректным JSON без NaN/Infinity.

Последние две проверки используют настоящий env/controller и подменяют только
окно. Геометрия проверена на настоящих `MjvScene`. Кости и мышцы нарисованы для
нескольких углов, в том числе 45°, 75° и 105°. Через `MUJOCO_GL=egl` отрисован
и визуально просмотрен кадр 960×720 с теми же геометрией, цветовой шкалой и
текстом, что использует новое окно. При отрисовке снимок телеметрии не изменился.
EGL здесь использует программный Mesa; это проверка изображения, не GPU/FPS.

Исходники физики и XML не изменены; `dynamics_sha256` остался
`5e2f6d93f18abb3a4c4bf24b5da110f15d9f1a9c2160ecf6301ea5a58d8e98ea`.
Ранее обученный `ppo-100k.zip` загружен и прошёл короткий 0.1 s rollout без срыва.

**Настоящее GLFW-окно и реальные события мыши/клавиатуры здесь не проверены:**
дисплей отсутствует, а попытка получить Xvfb через зеркало пакетов завершилась
HTTP 503 до загрузки. Headless EGL и проверки цикла не подменяют эту проверку.

Описание нового вида и управления: [demo.md](demo.md).

## Исправление крепления brachialis и проверка активаций

В первой схеме дистальный маркер brachialis находился на расстоянии 16.769 mm
от оси локтевой кости. При радиусах стержня 7.5 mm и маркера 4.5 mm между
поверхностями оставался зазор около **4.77 mm**. Теперь точка крепления
вычисляется на поверхности именованной `ulna`; отрисовка кости и вычисление
крепления используют общее описание её оси.

`OPENBLAS_NUM_THREADS=1 .venv/bin/python3 -m pytest -q`: **83 passed**, прежнее
предупреждение SB3, 7.76 s. Новый параметризованный тест при 45°, 75° и 105°
измеряет расстояние между реальными геометриями маркера и кости в `MjvScene`,
а не повторяет вычисление вспомогательной функции крепления. Кадры этих трёх
поз через EGL просмотрены; часть соединения при 45° перекрывается шарниром
и проксимальной частью кости, но разрыва больше нет.

Заново отрисован `render_frame()` после 100 шагов стандартного heuristic,
`seed=0`, t=2 s: угол 61.196°; снимок телеметрии при отрисовке не изменяется.
Обновлён `docs/images/arm-demo.png`. Физическая модель и контроллер не изменены;
`dynamics_sha256` совпадает с указанным выше.

Отдельный 10 s прогон `PreacherCurlEnv()` с `reset(seed=0)` и
`step(env.baseline_action())` подтвердил причину одинаковых цветов:
возбуждения и активации трёх сгибателей совпадают на всех 500 шагах, а их силы
различаются. Снимок того же прогона при t=2 s:

| Мышца | Активация | Сила сухожилия |
| --- | ---: | ---: |
| `biceps_long` | 12.9187% | 48.8606 N |
| `biceps_short` | 12.9187% | 41.0423 N |
| `brachialis` | 12.9187% | 61.6282 N |
| `triceps` | 1.5000% | 10.4062 N |

На всех 500 шагах этого эпизода возбуждение трицепса оставалось 0.015 —
это заданный фон в heuristic. Его ненулевую активность в данном прогоне
нельзя приписывать обученной стабилизации или отдельному импульсу торможения.
Это наблюдение относится к конкретной конфигурации и seed; в коде есть ветка
увеличения команды разгибателя при отрицательном остаточном требуемом моменте.

## Ревизия тестов — 2026-10-30

По запросу владельца набор сокращён с 83 до **38 тестовых случаев**
(53 → 36 функций). Изменение: `23162e641b737766770d0cda69704770b059c4f5`.
Удалены преимущественно матрицы ошибочных входов и отдельные проверки
копирования; связанные проверки включены в существующие сценарии.
Код `src/`, физическая модель и защитные проверки входов не менялись.
Обоснование отбора и дальнейшие правила — [tests/README.md](../tests/README.md)
и раздел Proportionate testing в [AGENTS.md](../AGENTS.md).

[GitHub Actions, run 41079583728](https://github.com/boris-shurygin/myo/actions/runs/41079583728)
успешно выполнил установку с восстановлением неполной `.venv`, затем:

```bash
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m myo rollout --seconds 1 --controller heuristic
```

Результат CI: **37 passed, 1 skipped in 4.31 s**. PPO-проверка пропущена,
поскольку CI устанавливает base/dev без train extra. Односекундный headless
rollout завершился без физических срывов; RMSE угла 1.542935°.
Окружение этого запуска: Ubuntu 26.04.1, Python 3.12.16, MuJoCo 3.17.0,
Gymnasium 1.4.0, NumPy 2.5.4. Этот запуск не повторяет обучение PPO и не проверяет
настоящее графическое окно. Локально проверены разбор и компиляция пяти
изменённых тестовых модулей; runtime-проверку выполнил CI, а не локальный sandbox.

Сокращение уменьшает покрытие ошибочных входов; оно не объявляется сохранением
полного прежнего покрытия. Числа 76/80/83 выше относятся к историческим запускам.

## Что ещё не проверено

- Польза predictor для качества/устойчивости обученной policy при сопоставимом бюджете.
- Перенос на MyoSuite/MuscleMimic, GPU backend и анатомические модели.
- Native GLFW ввод остальных viewer в окружениях без дисплея;новый вертикальный
  hierarchy viewer проверен реальным X11-вводом16 ноября,см.начало документа.
- UE receiver, active Flesh assets, обученный ML Deformer и executable UE build.
- Обмен по UDP с реальным Unreal-получателем; проверены encoder/контракт.
- Full-body движение, естественность и несколько одновременных задач.
- Физиологическая калибровка параметров и любых нагрузочных/болевых proxies.

Демо 1 целиком пока не завершено. Критерии перехода к приседу определены в
[roadmap.md](roadmap.md); текущий отчёт не снимает эти критерии.

## Расширенный репертуар50 — preflight, 2026-11-28

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 -m pytest -q \
  tests/test_vertical_calm_expanded.py
```

2 passed,4,01 с. Проверены аналитическая скорость, moving initial condition
и точный следующий физический переход после reload при заполненной FIFO.
Отдельный native upper smoke:128 решений, один PPO update принят,
все9 старых canonical codes реконструируются PCA-chart с точностью1e−6,
mean action и следующий native шаг совпадают после reload.
Это plumbing, не освоение50 навыков или улучшение task policy.
Полный `.venv/bin/python3 -m pytest -q` под тем же resource prefix:
281 passed,1 skipped,1 failed,6 warnings,325,39 с. Единственный failure —
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`:
sandbox запрещает создание UDP socket, `PermissionError` до проверки поведения.
Отдельный повтор этого теста вне sandbox:1 passed,0,19 с.
Итого все282 непропущенных проверки прошли с учётом отдельного UDP-повтора.
После уточнения независимых комбинаций скорости/дистанции торможения
повторён новый focused модуль:2 passed,4,05 с.
Четыре новых runtime/runner файла также прошли `python3 -m py_compile`.

До запуска верхних PCA-интерфейс заменён выбором готового кода; прежний
PCA smoke выше относится только к отброшенному прототипу интерфейса.
Актуальная проверка:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 -m pytest -q \
  tests/test_vertical_repertoire_upper.py
```

1 passed,11,21 с. Все50 категорий выдают существующий код без интерполяции;
реальный categorical PPO update принят, следующий rollout/log_prob/GAE/update
совпадает после strict resume, lower frozen. Это проверка механизма, не
подтверждение обученного upper. Финальный полный pytest будет повторён
после завершения опытов.

После добавления случая настоящего раннего workspace failure (только начальные
q/v, без подмены физического step) upper focused:2 passed,9,42 с.
До scoring window результат явно failed, fraction0; конечный RMSE штраф0,3 м
помечен как penalty, не как измеренная ошибка движения.

Исправление prior/padding положительных D окон:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 -m pytest -q \
  tests/test_vertical_calm_uniform.py tests/test_vertical_repertoire_upper.py
```

3 passed,11,78 с. Все окна canonical/warm сверены со сдвигающейся каузальной
историей; канонические клипы E неизменны. Upper strict resume проверен уже с
исправленным lower contract. Отдельный smoke `/tmp/check_uniform_resume.py`:
следующий native delayed transition после reload совпал точно; warm D достиг
QA за512 updates, hash motor policy до/после D-only одинаков.
Это проверка данных и plumbing, не причинное доказательство улучшения policy.


Повтор moving reset/resume для обоих runtime после исправления:
`python3 -m pytest -q tests/test_vertical_calm_expanded.py` под тем же prefix —
3 passed,4,56 с. Исторический pilot loader и новый causal-uniform loader проверены.

Второе исправление — exact real/fake code marginal при частичном репертуаре:
`python3 -m pytest -q tests/test_vertical_calm_balanced.py tests/test_vertical_calm_expanded.py tests/test_vertical_repertoire_upper.py`
под прежним resource prefix:7 passed,11,09 с. Сильно перекошенный recent/replay
с идеальными историями больше не даёт разной marginal кода в positive/fake.
Next native transition проверен отдельно для всех трёх source-pinned вариантов;
upper rollout/update resume проверен с новым balanced lower contract.

Полный reference охват D после изменения E:
`python3 -m pytest -q tests/test_vertical_calm_covered.py tests/test_vertical_calm_expanded.py tests/test_vertical_repertoire_upper.py`
под тем же prefix:8 passed,13,33 с. D с replay только двух кодов всё равно
обновляет независимые uniform conditional соответствия остальных эталонов;
policy hash неизменен. Native resume проверен для четырёх pinned runtime;
upper continuation — с актуальным covered lower.

Aggregate plateau regression:
`python3 -m pytest -q tests/test_repertoire_plateau.py` под тем же prefix —
1 passed,1,45 с. Улучшение одного случая с компенсирующим забыванием другого
не сбрасывает plateau; рост общего pass сбрасывает. Миграция с233472
сохранила hash motor weights, native state и value count; parent ZIP проверен
SHA256 перед остановкой процесса. Это не изменение reward или динамики.


## Экспорт native верхнего — исправление после полного обучения

Upper50 завершил155648 решений по `all_train_development_twice`, но запись
`selected_evaluation.json` упала: `numpy.float32` excitation в native samples
не сериализовался стандартным JSON. Исправлен только `write_json`:
NumPy scalar→Python scalar, array→list; `allow_nan=False` сохранён.
Source-pinned controller runtime и веса не изменены.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 -m pytest -q \
  tests/test_vertical_repertoire_upper.py
```

2 passed,8,39 с. В существующий ранний native failure добавлена запись и
чтение настоящих recorded samples, воспроизводивших failure экспортёра.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 \
  scripts/finalize_repertoire_upper.py --run runs/calm_aggregate/upper_study/expanded50
```

Без SGD выбранный151552 checkpoint повторно оценён:8/8 train/dev/test,
scored RMSE0,582/0,488/0,517 мм. Hash upper/lower weights до/после совпал.
Автоматический полный pytest, начавшийся на ошибке экспорта, прерван до
завершения и не засчитывается; лог `/tmp/calm_aggregate_full_pytest_interrupted.log`.
Сравнение продолжено `finish_calm_expanded_study.py --resume-study`:
готовый upper50 пропущен, upper9 начинает fresh. Полный pytest поставлен
после обоих завершённых запусков с исправлением экспортёра.

## Завершение опыта50 — 29 ноября 2026

Нижний `runs/calm_aggregate/seed0` остановлен по aggregate plateau на401408
native transitions; selected344064:22/50 train,20/50 dev/test.
Upper50 остановлен по двум8/8 train/dev на155648 решениях; selected151552,
8/8 train/dev/test, test q RMSE0,517 мм. Matched categorical upper9 завершён
по plateau на282624 решениях; selected258048:4/8 train/dev,2/8 test,
test RMSE1,764 мм. Физика/delay/action mapping одинаковы; lower/E/predictor
заморожены в обоих верхних. Это не сравнение с историческим continuous chart3.

После обоих обучений выполнен полный набор:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 \
  .venv/bin/python3 -m pytest -q
```

290 passed,1 skipped,1 failed,6 warnings за298,80 с.
Единственный failure:
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation` —
`PermissionError: Operation not permitted` на создании UDP socket в sandbox,
до проверки поведения. Повтор вне sandbox:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

1 passed,0,20 с. В итоге прошла291 проверка, одна пропущена;
полный pytest целиком без sandbox не запускался. Лог:
`/tmp/calm_aggregate_full_pytest.log`, результат wrapper:
`runs/calm_aggregate/full_validation.json`.

Затем последовательно, с тем же resource prefix, выполнены:

```bash
.venv/bin/python3 scripts/audit_calm_expanded.py \
  --checkpoint runs/calm_aggregate/seed0/best.zip \
  --evaluation runs/calm_aggregate/seed0/selected_evaluation.json \
  --output runs/calm_aggregate/lower_audit.json
.venv/bin/python3 scripts/audit_repertoire_usage.py \
  --output runs/calm_aggregate/code_usage.json
.venv/bin/python3 scripts/evaluate_repertoire_sampled.py \
  --output runs/calm_aggregate/sampled_evaluation.json
.venv/bin/python3 scripts/evaluate_repertoire_zero_shot.py \
  --output runs/calm_aggregate/zero_shot_lower.json
.venv/bin/python3 scripts/report_calm_expanded_study.py \
  --output runs/calm_aggregate/report.md
```

Все exit0; `audit_status.json` —complete. Policy/D hash неизменны в аудите
нижнего; upper/lower hash неизменны при sampled-оценке; frozen hash старого
нижнего совпал при zero-shot. Usage проверяет SHA checkpoint и принадлежность
записанных команд существующим canonical кодам; неоднозначных совпадений нет.
Верхний использует4/50 новых и3/9 старых кодов.

Выборка настоящей upper categorical, три seed исполнения одних весов:
новый lower22/24 train,23/24 dev; старый16/24 оба. Средний dev q RMSE
0,693 против1,217 мм. Это диагностика после выбора, не три обучения.
Zero-shot старого lower на новых TRAIN50:15/50, failures0, q RMSE3,297 мм;
моторные веса не дообучались. Static D probe использует штатный preload
и200 мс нативной физики:9/10 hold reward peaks совпали с целью на1-мм сетке,
один смещён на+3 мм. Коды не схлопнулись; это не доказательство достаточной
ёмкости сетей или естественности движения.

Отчёт и ограничения: [calm-expanded-repertoire.md](calm-expanded-repertoire.md).
Generated weights/data остаются ignored, прежний interactive demo не заменён.

## 2026-11-29: профили ускорений с фазой, новый lower CALM

Новый модуль `vertical_acceleration_calm.py`, не изменяющий source-pinned
исторические runtime. Реализованы профили a, фаза/темп, каузальная история
интервальных ускорений для D, перенос между начальными q/v, normalized value,
exact Beta KL rollback и отдельный checkpoint contract.

Команды выполнялись с `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`,
`nice -n19 ionice -c3 taskset -c12,13`, Python из `.venv`:

```bash
.venv/bin/python3 -m pytest -q tests/test_vertical_acceleration_calm.py
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
.venv/bin/python3 scripts/train_acceleration_calm.py --output runs/acceleration_calm/pilot_fixed --smoke
.venv/bin/python3 scripts/train_acceleration_calm.py --output runs/acceleration_calm/seed0
```

Первый targeted прогон:3 passed за3,70 с. Полный после уточнений:
293 passed,1 failed,1 skipped,6 warnings за385,45 с. Единственный failure —
создание локального UDP socket запрещено sandbox. Изолированный повтор этого
теста вне sandbox:1 passed за0,21 с. Полный прогон одним вызовом не был зелёным.
Лог полного прогона:`/tmp/acceleration_calm_pytest.log`.

Smoke: D прошёл initial QA за128 updates;1024 native transitions,0/9 train/dev,
a RMSE0,596/0,594 м/с². Это только проверка pipeline; выполнение профилей
не выучено. В первой попытке smoke обнаружено сохранение до reset без поля
phase; исправлено начальной полной инициализацией среды и добавлена регрессия.
`pilot` сохраняет этот сбой; `pilot_fixed` —законченный smoke до последнего
уточнения критерия активной части. Эти веса не продолжаем.

Штатный fresh запуск `seed0` начат после тестов; результаты будут записаны в
[calm-acceleration-phase.md](calm-acceleration-phase.md). Checkpoints/data ignored.

Продолжение этой проверки:обнаружены узкая область D-награды, пропущенный
стандартный LR backoff в новом runner и недостаточность aggregate D gate.
Добавлены отдельные версии T20, balanced initialization и active-profile D;
исторические baseline runtime не менялись. Подробная последовательность,
диагностические остановки **без объявления plateau**, migration на39936 и
замороженные аудиты —в `calm-acceleration-phase.md`.

Targeted после добавления проверки инициализации и conditional gate:
3 passed за4,26 с. В том же сценарии искусственный unconditional D,
всегда предпочитающий a=0, проходит старую aggregate QA и проваливает
проверку активных fast профилей. Это регрессия найденного дефекта.
Проверены также несовместимость T1/T20 checkpoint contracts и сохранение
provenance инициализации.

Окончательный повтор полного `.venv/bin/python3 -m pytest -q`:
293 passed,1 failed,1 skipped,6 warnings за318,76 с.
Снова только sandbox socket PermissionError у указанного UDP-теста;
изолированный повтор с разрешением локального socket —1 passed за0,19 с.
Лог:`/tmp/acceleration_calm_final_pytest.log`. Это не один полностью зелёный
прогон вне sandbox. Новая регрессия по каждому активному профилю прошла.

После тестов начат fresh запуск:

```bash
.venv/bin/python3 scripts/train_acceleration_conditioned.py \
  --output runs/acceleration_calm/conditioned_seed0
```

С тем же ограничением CPU/потоков и приоритетом. Он требует пригодной conditional
D-награды до первого motor rollout; наличие runner не означает освоение навыков.

Conditional bootstrap завершён:4992 updates D, `development_plateau`, выбран896;
0 motor transitions, test не открыт. Fresh policy/E остаются исходными, рабочий
набор новых навыков не получен. Frozen audit checkpoint подтвердил отсутствие
совпадающих кодов (min distance0,5626) и недостаточную награду на активных
профилях; policy/D hash неизменны. QA недостаточно, а не подтверждённый
результат неудачного PPO с пригодной наградой.

Дополнительные выполненные команды с прежним CPU prefix:

```bash
.venv/bin/python3 scripts/audit_acceleration_calm.py \
  --checkpoint runs/acceleration_calm/conditioned_seed0/last.zip \
  --output runs/acceleration_calm/conditioned_seed0/reward_audit.json
.venv/bin/python3 scripts/probe_acceleration_decoder.py \
  --checkpoint runs/acceleration_calm/conditioned_seed0/last.zip \
  --output runs/acceleration_calm/conditioned_seed0/decoder_9.json
.venv/bin/python3 scripts/probe_acceleration_decoder.py \
  --checkpoint runs/acceleration_calm/conditioned_seed0/last.zip \
  --output runs/acceleration_calm/conditioned_seed0/decoder_73.json \
  --expanded-reference-bank
```

Все exit0. Декодеры получают только фиксированный reference code/phase context;
никакого моторного обучения или rollout физики в probe нет. На общей точке7168
updates:dev mean per-profile a RMSE0,05751 с9 эталонами и0,03164 с73.
Первый probe завершён по plateau7168, второй по диагностическому потолку8192;
это не два сравнения plateau и не результаты PPO. Исходные E/policy/D hash
проверены неизменными; test не открывался.

`.venv/bin/python3 -m py_compile` для четырёх новых acceleration runtime,
четырёх runner, двух audit/probe scripts и тестового файла —exit0;
`git diff --check` —exit0. Физика и прежний interactive demo сохранены.

Последняя синтаксическая проверка: `.venv/bin/python3 -m py_compile` для19
runtime/runner/audit/report файлов —exit0; точный список записан в
`full_validation.json` в `syntax_checked_files`. `git diff --check` —exit0.

## 2026-11-30: изолированная диагностика D на девяти профилях

Отчёт: [calm-acceleration-discriminator.md](calm-acceleration-discriminator.md).
Новые скрипты исследуют D; runtime физики, policy, награды PPO и checkpoint
контрактов прежних опытов не менялся. Историческая проверка с73 эталонами
отделена от текущей задачи: train/dev здесь содержат одни и те же девять.

Все обучающие команды запущены последовательно с prefix:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3
```

Завершённые команды после этого prefix:

```bash
scripts/diagnose_acceleration_discriminator.py --updates 4096 \
  --output runs/acceleration_calm/d_fixed9_diagnosis
scripts/diagnose_acceleration_discriminator.py --updates 4096 \
  --only global_phase_r1_0 relative_phase_r1_.05 relative_phase_r1_5 target_context_r1_5 \
  --output runs/acceleration_calm/d_fixed9_controls
scripts/audit_acceleration_d_fields.py runs/acceleration_calm/d_fixed9_diagnosis
scripts/audit_acceleration_d_fields.py runs/acceleration_calm/d_fixed9_controls
```

Все exit0:шесть и четыре matched D-only варианта соответственно, каждый
по4096 updates. Policy/E/исходный D hash неизменны; test не открыт,
моторных переходов0. Сохранены JSON с историей и исходник скрипта с SHA.
Первый запуск использовал первоначальную версию с шестью default arms;
её точный исходник — `d_fixed9_diagnosis/source.py`. В актуальной версии
default включает все десять условий; `--only` выбирает нужное подмножество.
Frozen audit отдельно проверяет zero/reverse classification и локальный
порядок наград при ошибках0/0,05/0,20 м/с² обоих знаков.

Проверка векторизованного генератора:128 сочетаний q-независимых профилей,
фаз, rates и длины padding совпали с runtime `real_history`, max error0.
Targeted с тем же ограничением потоков/CPU:
`.venv/bin/python3 -m pytest -q tests/test_vertical_acceleration_calm.py` —
**3 passed за4,58 с**. Синтаксическая проверка обоих новых scripts —exit0.

Первый frozen audit с необязательным `--figure` завершился после записи JSON
с `ModuleNotFoundError:matplotlib`. Неиспользуемый plotting-path удалён;
повтор обоих аудитов без новых зависимостей завершился exit0.

Продолжение D-диагностики, тот же CPU prefix, все exit0:

```bash
scripts/diagnose_acceleration_discriminator.py --updates 16384 \
  --only original_r1_5 r1_0 relative_phase_r1_0 \
  --output runs/acceleration_calm/d_fixed9_budget
scripts/diagnose_acceleration_discriminator.py --updates 8192 \
  --only relative_phase_r1_0 \
  --output runs/acceleration_calm/d_fixed9_baseline8k
scripts/diagnose_acceleration_d_near_errors.py --updates 8192
scripts/audit_acceleration_d_fields.py runs/acceleration_calm/d_fixed9_budget
scripts/audit_acceleration_d_fields.py runs/acceleration_calm/d_fixed9_baseline8k
scripts/audit_acceleration_d_fields.py runs/acceleration_calm/d_fixed9_near_errors
```

Два8192-запуска выполнены последовательно одним subprocess-runner с
унаследованными nice/ionice/affinity/env; дополнительных параллельных
длительных обучений не было. Все закончились по заданным диагностическим
бюджетам, не по доказанному plateau. Итого15 запусков D, включая повтор
baseline для frozen audit,106496 D optimizer updates; ноль motor transitions.

Проверены384 точных совпадения scalar train/dev метрик в общих4096-prefix
трёх расширенных запусков. Повтор8192 baseline точно воспроизвёл всю
train/dev историю соответствующего prefix длинного запуска. Архивные
`source.py`/`near_source.py` SHA совпадают с отчётами во всех пяти каталогах;
исходные policy/E/D hash неизменны. Targeted-тесты повторно не требовались:
после их прогона менялись только диагностические scripts и документы.

Больший бюджет поднял coarse ranking, но два D, прошедших active QA,
дали около50–60% fine ordering на худшем профиле. Sampling-контроль:
8192 updates, coarse98,1→81,5%, worst fine44,6→40,8% по last weights;
исправления не получено. Таблицы и оговорки —в основном отчёте.

## 2026-11-30: нормированная фаза актора, критика и D

[Описание интерфейса](calm-acceleration-fraction.md). Отдельные runtime
`vertical_acceleration_fraction.py` и entry point
`scripts/train_acceleration_fraction.py`; исторические seconds-runtime
и их checkpoint-контракты не менялись.

С прежним ограничением нагрузки:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 \
  -m pytest -q tests/test_vertical_acceleration_fraction.py \
  tests/test_vertical_acceleration_calm.py
```

**6 passed за 11,51 с**. Проверены девять одинаковых эталонов во всех split,
φ/ν на входе актора и критика, совпадение native состояний со старой средой
при тех же командах, интегрирование ускорения по фактическому интервалу,
укороченный terminal step, native PPO128/replay и замороженный body encoder.
Новый/старый checkpoint отвергаются при смешении единиц; после training reload
совпадают следующая случайная команда и следующее физическое состояние.
Искусственный D, проходящий coarse QA с плоской наградой между ошибками,
отвергается новой проверкой локального порядка.

Полный набор с тем же CPU prefix:

```bash
.venv/bin/python3 -m pytest -q > /tmp/acceleration_fraction_pytest.log 2>&1
```

**296 passed, 1 failed, 1 skipped, 6 warnings за 342,01 с**.
Единственный failure — существующий UDP-тест при создании socket:
`PermissionError: Operation not permitted` в sandbox. Точечный повтор
вне ограничения socket с тем же CPU prefix:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed за 0,20 с**. Все 297 непропущенных проверок прошли с учётом
отдельного повтора; единого полного прогона вне sandbox не заявляем.

После полного набора изменено только накопление небольших улучшений
в patience D: база BCE/score обновляется при пересечении порога прогресса,
а не при каждом малом улучшении. Физика, observations, reward mapping
и сериализация после полного набора не менялись. Повтор тех же шести
targeted-проверок после этой правки: **6 passed за 11,56 с**.

`.venv/bin/python3 scripts/train_acceleration_fraction.py --help`,
`py_compile` нового runtime/runner/test и `git diff --check` прошли, exit0.

Короткая подготовка D с настоящим прежним body predictor и тем же CPU prefix:

```bash
.venv/bin/python3 scripts/train_acceleration_fraction.py \
  --output runs/acceleration_fraction/smoke_seed0 \
  --smoke --d-updates 4096 > /tmp/acceleration_fraction_smoke.log 2>&1
```

Exit0, **4096 D updates за 109,14 с**, `discriminator_maximum_updates`.
Gate не пройден: worst dev fine ordering 0,526923, reference>reverse 0,723077,
наименьший active-profile median T20 margin 0,003067 вместо 0,02.
Моторных переходов 0, test не открыт; actor/E в D-fitting неизменны
(проверяется hash внутри runtime). Это ограниченная проверка pipeline,
не plateau и не результат обучения моторной политики.

Отдельный read-only `vertical_acceleration_fraction.load(last.zip, resume=True)`
прошёл проверку source/file/parameter contracts и точно воспроизвёл весь
`quality()` выбранного D (update4096). Сохранены 0 trained steps и часы
φ=−0,25, ν=1,25 доли/с. Повтор `py_compile` трёх новых Python-файлов
и `git diff --check` после проверки запуска — exit0. Все jobs завершены.

## 2026-11-30: полное продолжение нормированного нижнего

По запросу владельца запущено продолжение предыдущего checkpoint, а не
новый короткий D-only эксперимент. Runtime, observations, physics, награда
и thresholds после описанных выше тестов не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12,13 .venv/bin/python3 \
  scripts/train_acceleration_fraction.py \
  --resume runs/acceleration_fraction/smoke_seed0/last.zip \
  --output runs/acceleration_fraction/full_seed0 --d-updates 65536 \
  > runs/acceleration_fraction_full_seed0.log 2>&1
```

`--smoke` и `--maximum-steps` не используются. D-fit cap сам по себе
не завершает полный runner; motor PPO выполняется после пройденного gate.
Команда запущена, результат ещё не установлен. Source/runtime повторно
не тестировались: после последнего полного/targeted прогона они не менялись.
Parent hash и параметры запуска сохранены в ignored `launch.json`.

Первый полный D-fit завершился на **65536 дополнительных updates**
с `maximum_updates`; полный runner автоматически продолжил следующий fit.
С учётом предшествующих4096 суммарно69632 D updates. Полный gate ещё
не пройден; native transitions0, test не открыт. У сохранённого D
(локальный update64256) BCE0,138096, worst dev active fine0,838462,
все active reference>zero/reverse1,0. Последний8192-prefix по last weights
снижает BCE0,148447→0,135765; остановку по plateau не заявляем.

Read-only загрузка `full_seed0/last.zip` и пересчёт whole-episode QA:
exit0; source/checkpoint/parameter hashes проверены loader. Единственные
whole-episode нарушения — far-negative classification0,75 у fast transfer−1
на train/dev; fine ordering там0,895833/0,90625. Active нарушения перечислены
в [основном отчёте](calm-acceleration-fraction.md). Аудит сохранён в ignored
`first_fit_audit.json`; обучения на test не было.

Проверка процесса вне PID sandbox: один Python, CPU99,9%, nice19 — exit0.
Попытка прочитать счётчик через GDB не дала метрик: недоступны executable
symbols/Python helpers между PID namespaces; отладчик подтвердил detach.
Команд изменения состояния в GDB не выполнялось. Это не отказ автоматической
проверки разрешения и не остановка обучения. Продолжение остаётся активным.

Второй fit завершился `development_plateau` на10112 дополнительных updates:
итого79744 D updates, native0. В trace BCE примерно0,139→0,130, но
32 проверки128 после последнего значимого рекорда завершили локальный fit.
Выбранный checkpoint: local6016, worst score0,906863, BCE0,134170,
worst dev fine0,823077. Отдельные last weights достигали fine0,853846.
Это разные веса; результат выбранного checkpoint не заменяется рекордом
другого критерия. Полный gate не пройден, test не открыт.

Добавлен внешний контроль `scripts/continue_acceleration_fraction.py` и
`RecoveryMonitor`, не меняющие native runtime/обучающую награду/QA/checkpoint.
Расширенный контроль и команда запуска описаны в основном отчёте.
Проверки с прежним CPU prefix:

```bash
.venv/bin/python3 -m pytest -q tests/test_acceleration_fraction_recovery.py \
  tests/test_vertical_acceleration_fraction.py tests/test_vertical_acceleration_calm.py
```

**8 passed за 11,50 с**. Новые два поведенческих сценария защищают минимум
бюджета, несколько подтверждений застоя и суммирование малых улучшений BCE.
Шесть прежних native/PPO/reload сценариев также прошли. Полный pytest после
последнего полного прогона не повторялся: native dynamics, timing,
observations, reward mapping и формат сериализации не менялись; новый код
управляет продолжением законченных CLI-запусков.

`--help`, `py_compile` трёх новых Python-файлов и `git diff --check` — exit0.
Полное продолжение запущено в `full_continued_seed0` от проверенного
`full_seed0/last.zip`, prior D updates79744. Root progress хранит настоящий
статус всей серии; локальный `summary.json` сообщает итог отдельного runner.
Код контроллера/монитора и native CLI скопирован в ignored `sources/` с SHA.
Результат продолжения ещё не установлен.

### Диагностическая остановка строгой серии и допуск по фактической награде

Завершены дополнительные20480/7680/4992 D updates; суммарно112896 известных
завершённых updates, native0. Прогон `segment_003` диагностически прерван
SIGINT только у проверенного нашего child-процесса; его частичные updates
не подсчитаны и не объявлены сохранёнными. Все готовые checkpoints оставлены.
Причина записана отдельно в `diagnostic_stop.json`: это не глобальное плато
и не неизвестная ошибка процесса (локальный runner закономерно получил−2).

У выбранных D ordinal reward уже проходит проверку, absolute classification
ещё нет. Read-only probe `segment_000`: новый score1,027896/pass против
старого fail; parameter hashes policy/D неизменны. Подготовлен отдельный
source-pinned runtime/schema `vertical_acceleration_reward_ready.py`.
Новые два теста: **2 passed за21,79 с** — положительные logits ошибочных
окон при полезном reward ordering, отвержение одинаковой clipped reward,
явная миграция и exact next sampled action/native observation.

Полный набор с прежним one-thread/affinity/nice prefix:

```bash
.venv/bin/python3 -m pytest -q > /tmp/acceleration_reward_ready_pytest.log 2>&1
```

**300 passed,1 failed,1 skipped,6 warnings за369,83 с**. Только прежний UDP
socket PermissionError. Изолированный повтор вне sandbox с тем же prefix:

```bash
.venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed за0,20 с**. Все301 непропущенная проверка прошли с учётом
повтора; единого полного запуска вне sandbox не заявляем.

После этих проверок Python source нового runtime/CLI/контроллера не менялся.
Full controller поддерживает явный `--trainer`, выбор final best среди
сегментов и существующий NumPy-aware `write_json` для samples.
Старые native runtimes/контракты сохранены.

Выбор D среди `segment_000..002` использует только train/dev reward-readiness
key. Все три проходят; выбран001 (score1,036992, BCE0,120898).
`migrate` сохранил его policy/D/optimizer/value/physical/FIFO/RNG в
`runs/acceleration_reward_ready/prepared/start.zip`; provenance и selection.json
записаны. Test не участвовал в выборе.

Команда полного контроллера с `--trainer scripts/train_acceleration_reward_ready.py`
приведена в основном отчёте. Новый D fit прошёл за128 дополнительных updates,
затем начались настоящие PPO rollouts: первые1024 transitions/80 accepted
minibatch updates/KL rejects0. На32768 warm ещё1/9, RMSE0,06116 м/с²;
learning не остановлен, продолжаются последующие стадии и внешний physical QA.

Дополнительный bounded numeric probe на копии D: subnormal values в weights
и Adam states0; четыре updates с flush-off/on дали одинаковые параметры
(max diff0), времена2,11/1,78 с. Из такого короткого прогона не делаем вывода
о причине замедления. В настоящем обучении численный режим не менялся.
Повторная системная ps-проверка однажды истекла в automatic approval review;
последующий разрешённый read-only check и адресный SIGINT выполнены успешно.

### Отдельные probes во время полного lower PPO

```bash
.venv/bin/python3 scripts/probe_acceleration_reward_contrast.py \
  --checkpoint runs/acceleration_reward_ready/full_seed0/segment_000/warm_end.zip \
  --output runs/acceleration_reward_ready/full_seed0/warm_reward_contrast.json
.venv/bin/python3 scripts/probe_acceleration_actor_features.py \
  --checkpoint runs/acceleration_reward_ready/full_seed0/segment_000/shape_end.zip \
  --output runs/acceleration_reward_ready/full_seed0/shape_actor_feature_probe.json
```

Оба exit0 с прежними one-thread/nice19/idle IO/CPU12 ограничениями.
Первый проверяет synthetic shifts сохранённых acceleration windows, не
выполняет контрфактические физические движения. Второй учит только отдельный
линейный readout frozen features на известных целевых командах; physical
predictor/policy не обновляются. Числа и ограничения — в основном отчёте.
Reports сохраняют SHA исходника и checkpoint. `py_compile` обоих scripts
и `git diff --check` — exit0. Runtime действующего обучения не изменялся.

### Завершение полной нижней PPO-схемы

Команда `scripts/continue_acceleration_fraction.py` с
`--trainer scripts/train_acceleration_reward_ready.py`,
`--resume runs/acceleration_reward_ready/prepared/start.zip`,
`--output runs/acceleration_reward_ready/full_seed0`,
`--prior-d-updates 112896 --d-updates 65536 --minimum-d-updates 32768 --patience 6`
(полный shell prefix и redirect —в основном отчёте) завершилась **exit0**.
Root status `complete`, reason `train_development_plateau`, native393216,
additional D65664, elapsed9375,50 с. Native runner также завершён штатно.
Не `smoke_only` и не `explicit_debug_budget`.

384 D fits прошли reward-readiness gate; все30720 PPO minibatch updates
приняты, KL rejects0. Последние шесть оценок завершающего этапа не дали нового
прохода или2% снижения RMSE после344064. Минимальные длительности стадий
выполнены; best по dev остался на114688.

Best, загруженный строгим loader: train8/45, dev6/27, test6/27;
RMSE0,06388845/0,06266012/0,06235757 м/с², workspace failures0.
Ненулевые задания вне q=v=0:0/32 train,0/16 dev,0/16 test. Полный репертуар
не освоен; общий счёт включает нулевое ускорение и общий neutral контроль.
Внешний controller повторно загрузил выбранный best; все поля
`selected_evaluation.json`, включая samples всех99 траекторий,
**точно совпали** с результатом дочернего runner. Test не использован для
выбора/остановки. Last393216:7/45 train,3/27 dev, RMSE0,07512692/0,07810712.

Read-only post-run: `probe_acceleration_actor_features.run(SimpleNamespace(...))`
последовательно для `segment_000/best.zip` и `last.zip` с выводом в root
`{best,last}_actor_feature_probe.json`; затем strict load и `model.quality()`
в `{best,last}_discriminator_quality.json`. Один Torch thread, прежний CPU
prefix, **exit0**. Лучший линейный readout RMSE0,069676/0,069580 м/с²;
D QA pass/score1,024864 и pass/score1,111111 соответственно. Это отдельные
функциональные probes, не новые обучающие данные, не обновления policy.

Source hash check13 верхних contract files —совпадение; текущий checkpoint
SHA совпал с metadata. Native runtime/runner не менялись после полного
набора300 passed/UDP failure/1 skipped и разрешённого UDP retry1 passed.
Дополнительно `py_compile` восьми новых runtime/helper/probe/test файлов и
`git diff --check` —exit0. Повторного полного pytest для одних итоговых docs
и read-only reports не выполнялось. Веса/rollouts не добавлены в tracking.

### Детализация neutral приёмки после вопроса владельца

Из `full_seed0/selected_evaluation.json` извлечены9 случаев best при q=v=0,
tempo=1. Без новых rollouts/updates вычислены фактические q/v к t=0,2+T и
аналитические q/v известного задания; отчёт `neutral_reproduction_audit.json`.
Проверена вся история48 оценок: максимальный formal neutral pass4/9 на114688.
Fast velocity-change вниз/вверх: −24,80/+24,65 мм/с вместо−30/+30; fraction
0,879/0,901 при пороге0,9 объясняет разный pass у похожих движений.
Fast transfers −20/+20 мм: +4,92/+5,51 мм к сроку; здесь проблема не граничная.

С прежним one-thread/nice19/idle IO/affinity12–13 prefix вызван
`vertical_acceleration_reward_ready.load('.../segment_000/last.zip')`, затем
`evaluate(model, 'validation', False, samples=True)` и `write_json` в
`full_seed0/last_neutral_evaluation.json`: **exit0**,9 trajectories,
1 formal pass, workspace failures0. Обучения/подбора порогов не выполнялось.
Новые q/v метрики диагностические, в reward не добавлены.
`git diff --check` —exit0; native runtime не изменён, полный pytest не повторялся.

### Подготовка одиночного fast-up дообучения

Добавлены отдельные sampler/runtime/schema и CLI без изменения родительских
source-pinned modules. С прежним one-thread/nice19/idle IO/CPU12–13 prefix:

```bash
.venv/bin/python3 -m pytest -q tests/test_acceleration_single.py
```

Первоначально2 passed/11,43 с. Первый CLI smoke выявил IndexError в новом
audit: SB3 train flatten меняет форму buffer. Исправлено чтение черезreshape;
регрессия проверяется тем же настоящим PPO-сценарием. Повтор: **2 passed
за11,21 с**. Native physics/reward/formula не менялись.

```bash
.venv/bin/python3 scripts/train_acceleration_single.py \
  --output runs/acceleration_single/smoke_fixed_seed0 --smoke \
  > runs/acceleration_single_smoke_fixed_seed0.log 2>&1
```

**Exit0**,1024 fresh/80 PPO updates, D128 quality reached1,0271;
stop `smoke_only`. Поведение не освоено: aRMSE0,16587 м/с²,
q_end6,09 мм, v_end16,59 мм/с. Погрешность pre-update likelihood и реальные
episode rank diagnostics сохранены, выводы ограничены10 episodes.
Полный `python3 -m pytest -q` запущен в `/tmp/myo_acceleration_single_pytest.log`;
его результат и итог длинного обучения будут записаны после завершения.

Полный прогон завершён: **302 passed,1 failed,1 skipped,6 warnings за374,77 с**.
Единственный failure —прежний socket PermissionError в
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
Повтор того же теста вне sandbox с прежним CPU prefix: **1 passed за0,23 с**.
Все303 непропущенные проверки прошли с учётом повтора. `py_compile` трёх новых
файлов и `git diff --check` —exit0. После проверок runtime/CLI не изменялись.
Полная одиночная серия запущена приведённой в основном отчёте командой,
из original best (smoke weights не использованы). Контракт и исходники
архивируются в ignored `full_seed0/sources/`; дальше выполняется мониторинг.

### Одиночный lower: отдельные диагностические probes

Обучение остаётся отдельным процессом с прежним CPU prefix. Ни один probe
не меняет его данные/веса. Проверено на Python3.12.16, Torch2.15.0+cpu,
SciPy1.18.1. SciPy `betaincinv` используется только для парных условных
Beta samples; зависимости нативной физики не менялись.

```bash
.venv/bin/python3 scripts/audit_acceleration_single.py \
  --checkpoint runs/acceleration_single/full_seed0/snapshots/fresh_0016384.zip \
  --rollout runs/acceleration_single/full_seed0/audit/rollout_0016384.npz \
  --physical --kernel --output /tmp/single_physical_credit.json
.venv/bin/python3 scripts/probe_acceleration_single_capacity.py \
  --checkpoint runs/acceleration_single/full_seed0/snapshots/fresh_0016384.zip \
  --output runs/acceleration_single/full_seed0/capacity_probe_0016384.json
.venv/bin/python3 scripts/probe_acceleration_single_credit.py \
  --checkpoint runs/acceleration_single/full_seed0/snapshots/fresh_0032768.zip \
  --seeds 128 --times .44 \
  --output runs/acceleration_single/full_seed0/paired_credit_0032768_phase44_seeds128.json
```

Physical/credit/kernel запускались раздельно, сохранены исходные команды и
результаты в `runs/acceleration_single_*log`; первая команда выше объединяет
те же режимы для воспроизведения. Все probes —exit0. Найдено физически
выполнимое исполнение aRMSE0,01983 м/с²; reward от frozen D выше стояния.
Реконструкция native D windows на49152 даёт максимум ошибки reward
7,15e−7 (в коде assert<1e−5). Kernel проверен и при fixed physical state,
и вдоль реального mean-policy исполнения.

В парных продолжениях проверено телескопическое равенство GAE λ=1 и
bootstrapped return−V(s) с error<1e−8. На32768/t0,44/128 пар raw return
предпочитает усиление (+0,18309±SE0,03667), текущий GAE0,95 —ослабление
(−0,08970±SE0,00753); при0,99 знак правильный. Это диагностический λ sweep
на одинаковых физических данных, не обучение нового controller.

Supervised capacity probe на копиях уменьшает pointwise command RMSE,
но обе копии неустойчивы closed-loop; успешным навыком не считаются.
Дополнительный evaluation-only noise sweep:16 episodes на каждый из4
множителей concentration,0 practical passes; обучение не выполнялось.

`python3 -m py_compile` трёх новых diagnostic scripts и `git diff --check`
—exit0. Production runtime/CLI после полного pytest выше не менялись;
повтор полного suite для read-only diagnostic scripts не выполнялся.

Поздний повтор paired-credit на76800,128 seeds/t0,44: raw return
−0,14960±SE0,03916, GAE0,95−0,07676±SE0,01083 —знаки согласованы.
Раннее искажение не объявляется единственной причиной несходимости.

```bash
.venv/bin/python3 scripts/audit_acceleration_single.py \
  --checkpoint runs/acceleration_single/full_seed0/snapshots/fresh_0076800.zip \
  --controller-seeds 64 --controller-seed-start 701 \
  --output runs/acceleration_single/full_seed0/stochastic_controllers_0076800_holdout64.json
```

С тем же CPU prefix —**exit0**,192 физических stochastic episodes,
64 новых seed-пары на три контроллера. Эвристика25/64 practical passes и
52/64 endpoint q/v против0/64 у policy. Mean aRMSE0,15213 против0,21081;
raw reward93,02 против95,12. Discounted difference teacher−policy
−0,639±SE0,416 (95% interval включает0); с critic bootstrap
−1,541±SE0,417. Отдельно проверены три mean исполнения тем же D —эвристика
проходит и имеет большую reward. Не утверждаем, что реальное discounted
предпочтение плохой policy установлено на этих64 seeds без неопределённости.

Первый диагностический32-seed запуск имел alias ошибки: присваивание шумной
команды меняло постоянный preload mean. Его результаты переименованы в
`invalid_preload_alias_*` и исключены. Исправление `.copy()` защищено assert
неизменности fixed preload, после него32 и64 запущены заново. Main PPO,
проверки GAE и остальные probes ошибки не содержали и не перезапускались.
Финальные `py_compile` трёх diagnostic scripts и `git diff --check` —exit0.

### Итог полного одиночного запуска

`scripts/train_acceleration_single.py`, main session завершена **exit0**:
**131072 fresh**,245760 с parent counter; stop
`single_task_development_plateau`, stale14 при patience12 и выполненном
minimum131072. Maximum-steps cap не задан. Учёт wall-clock2627,7 с до
финальной evaluation. Все128 D fits допущены (16640 updates),10240 PPO
minibatch updates приняты, KL rejects0. Small aRMSE records появились и
в конце; plateau означает отсутствие2% рекорда по протоколу, не нулевой
градиент. Best по aRMSE совпал с last.

Mean: aRMSE0,16336 м/с², active NRMSE0,9823; q у срока7,62 мм при20,
v15,30 мм/с при0; q к2 с30,72 мм, v23,57 мм/с.0 practical/formal pass.
Финальные16 новых sampled seeds201…216:0 practical и0 endpoint q/v.
В1188 episodes, целиком записанных внутри одного rollout,0 endpoint q/v
passes; частичные episodes между rollout boundaries в это число не входят.

Strict load `best.zip` + настоящее mean исполнение и sampled seed201:
**максимальная разница всех сохранённых samples0 и0**. D QA best:
passed,score1,1111. Проверены все20 source archive files —hashes совпали;
отдельно заархивированы3 текущих diagnostic scripts. Proof:
`runs/acceleration_single/full_seed0/final_audit.json`.
Ни новый default demo, ни успешный навык не объявлены. Все checkpoints,
NPZ и generated probe data остались в ignored runs/.

## 2026-11-30 — аудит награды single-skill lower

Отчёт: [проверка награды ускорений](calm-acceleration-reward-audit.md).
Production dynamics/PPO/serialization не изменены; добавлены offline
readouts, настоящая native-панель контроллеров и D-only ablation.

Запуски: локально Python3.12.16/Torch2.15 CPU, OMP/OpenBLAS/MKL=1,
nice19, ionice idle, affinity12/13; Torch1 поток. Одновременно используются
не более двух логических CPU, одна экспериментальная D training job.

- `scripts/audit_acceleration_reward.py --checkpoint
  runs/acceleration_single/full_seed0/snapshots/fresh_0076800.zip
  --trajectories runs/acceleration_single/full_seed0/stochastic_controllers_0076800_holdout64.json
  --output runs/acceleration_single/full_seed0/reward_audit_0076800_holdout64.json`:
  exit0,192 сохранённых физических эпизода; native reward reconstruction
  max error8,35e−7. Перепроверены padding/фазы, разложение ошибки истории,
  температуры, reference-centering и баланс длительностей.
- `scripts/probe_acceleration_reward_holdout.py --checkpoint
  runs/acceleration_single/full_seed0/last.zip --seed-start 801 --seeds 64
  --output runs/acceleration_single/full_seed0/reward_holdout_final_seed801.json`:
  exit0,320 новых полных эпизодов, физических срывов0,140,66 с.
  Все native rewards воспроизводятся до1e−5. Practical passes:
  полная эвристика31/64, остальные четыре контроллера0/64.
  D/T20 предпочитает худшую policy: paired discounted difference
  эвристика−policy−1,839, приблизительный95% CI[−2,615; −1,063].
  T5 исправляет это сравнение, но не предпочтение перед50%-контроллером.
- Контроль без исследования на том же финальном checkpoint: policy /
  50%-контроллер /полная эвристика имеют aRMSE0,16336 /0,07762 /0,01983
  и discounted T20 return88,411 /91,723 /93,519. Правильный порядок
  без шума не переносится автоматически на actual sampled execution.
  Exit0,3 новых физических эпизода; полный trace:
  `runs/acceleration_single/full_seed0/reward_final_without_exploration.json`.
- `.venv/bin/python3 -m pytest -q tests/test_acceleration_reward_audit.py
  tests/test_acceleration_reward_ready.py tests/test_acceleration_single.py`:
  **5 passed in31,63 с**. Новая проверка сравнивает восстановленные истории
  непосредственно с входами D штатной механики, не только с формулой helper.
- `python3 -m py_compile` для пяти diagnostic scripts и `git diff --check`:
  exit0. Исходники шести относящихся к исследованию scripts/tests сохранены
  в `runs/acceleration_reward_replay_donly/sources/` с SHA256 manifest;
  hash D-only script совпадает с реально запущенным. Generated JSON/PT
  остаются в ignored runs/, что отдельно подтверждено `git check-ignore`.

Ни одна альтернативная награда или эвристическая команда из аудита
не подставлялась в production PPO buffer. Нового моторного обучения0.

Полный `.venv/bin/python3 -m pytest -q` с указанными ограничениями CPU:
**303 passed,1 failed,1 skipped,6 warnings за438,97 с**.
Единственный failure —известный запрет sandbox на UDP socket:
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`,
`PermissionError: [Errno1] Operation not permitted` при создании сокета.
Тот же отдельный тест вне запрета socket прошёл: **1 passed in0,20 с**.
Итого все 304 выполненные проверки прошли с учётом этого retry;
это не один полностью зелёный запуск всего набора вне sandbox.

D-only ablation: `scripts/probe_acceleration_reward_replay.py` с исходным
single checkpoint76800, прежними64-seed trajectories, seeds17/29,
4096 updates на ветвь с replay и без его нового подмешивания. **Exit0,
4 завершённых запуска,16384 D updates,748,73 с**. Во всех четырёх случаях
policy/E/critic/predictor hash сохранился; synthetic gate passed.
Ни одна ветвь не создала уверенного положительного физического reward gap.
`scripts/audit_acceleration_reward_replay.py` отдельно оценил все четыре
D и исходный D на320 новых native traces при frozen E76800: exit0,
проверены SHA весов; в каждой ветви T20 хуже ранжирует полную эвристику
по сравнению с policy, приблизительные95% CI целиком отрицательные.
Артефакты: `runs/acceleration_reward_replay_donly/{summary,native_holdout}.json`.
Это фиксированный диагностический бюджет, не motor plateau и не новые
веса контроллера. Старые production runtime/CLI sources не редактировались.

Финальный audit (`runs/acceleration_reward_replay_donly/final_audit.json`):
проверены SHA обоих исходных ZIP, все16 source hashes в каждом их contract,
все4 диагностических PT и6 архивированных scripts/tests. Всё совпало;
ни исходные checkpoints, ни их source-pinned runtimes не изменены.
Все jobs исследования завершены.

## 2026-12-01 — разделение целей уровней и аудит выбора checkpoint

[Постановка и результаты](acceleration-hierarchy-contract.md).
Изменены документация и отдельный read-only diagnostic script;
reward, dynamics, observations, serialization и исторические runner
не редактировались. Новых тренировок или физических прогонов нет.

`scripts/audit_acceleration_selection.py --study
runs/acceleration_single/full_seed0 --output
runs/acceleration_single/full_seed0/selection_acceleration_only.json`:
exit0, повтор32 исторических validation решений. Исходные best_key/stale
воспроизведены. Без q/v в pass/best/progress остаются тот же best131072
и stop131072; stale14→32. Исходные thresholds/budget/patience сохранены,
чтобы не смешивать эффект удаления q/v с изменением строгости приёмки.
Сохранены SHA исходных JSON и самого script. Перепроверены16 финальных
sampled cases и320 физических audit cases по записанным acceleration metrics.
Строгий исторический a-gate даёт0/64 даже для физической эвристики при
active NRMSE0,455; этот порог не принят как новая универсальная приёмка.

Команда проверки:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_selection_audit.py \
  tests/test_acceleration_single.py::test_reference_audit_distinguishes_motion_from_a_formal_acceleration_pass
```

Результат: **2 passed in1,39 с**. Новая регрессия защищает разделение
критериев best/plateau; существующая сохраняет q/v drift видимым даже
при правильном ускорении. Полный suite не повторялся: production runtime
не менялся, его последний результат записан выше.

## 2026-12-01 — результаты по самим эталонным ускорениям

Отчёт: [ускорительная форма нижнего](calm-acceleration-profile-results.md).
Только анализ сохранённых JSON; production dynamics/reward/observations/
serialization и исходные checkpoints не редактировались. Новых физических
прогонов или моторных updates0. Данные и новые таблицы остаются ignored.

Команда:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/audit_acceleration_profiles.py \
  --output runs/acceleration_profiles_audit
```

Exit0,0,34 с; Python3.12.16, NumPy2.5.4. Проверены99 сохранённых best9
контекстов,9 late neutral,32 mean среза single-обучения, его начало/конец,
финальные16 sampled и новая панель5×64. Это число обработанных записей,
не независимых новых испытаний. Повторно вычисленные active NRMSE совпадают
с сохранёнными до1e−8; clocks/reference labels внутри ensembles совпадают.
В каждой sampled группе проверено тождество MSE=bias²+variance до1e−12.

Выходы: `summary.json`, `profiles.csv`, `accelerations.csv` в указанном
каталоге. JSON содержит SHA256 всех входных файлов и источника script.
Отдельная копия source/tests сохраняется с manifest. Q/v и reward
не участвуют ни в одной вычисляемой метрике качества профиля.

Проверка:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_profile_audit.py \
  tests/test_acceleration_selection_audit.py \
  tests/test_acceleration_reward_audit.py
```

**4 passed in1,49 с.** Новые две проверки защищают независимость оценки
от task q/v, различие постоянного уровня/временной формы и bias/noise
decomposition. `py_compile` и `git diff --check` —exit0. Полный suite
не повторялся: изменения не затрагивают production runtime, его последний
полный результат записан выше.

Графики не строились. Попытка необязательной установки Matplotlib в /tmp
не прошла: автоматическая проверка разрешений отклонила скачивание как
ненужную для обязательной части зависимость. Зависимости проекта не менялись;
результат оформлен Markdown-таблицами и CSV, без обхода отклонённого действия.

## 2026-12-01 — проверка доминирования нулевого хвоста

Отчёт: [доля движения и хвоста](calm-acceleration-reward-audit.md#1-декабря-доминирование-нулевого-хвоста).
Анализ уже сохранённой панели5×64 seeds801…864 на финальном single-skill
checkpoint, без новых симуляций/PPO updates. Production dynamics, timing,
observations, reward и serialization не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/audit_acceleration_tail_balance.py \
  --output runs/acceleration_single/full_seed0/reward_tail_balance_final_seed801.json
```

Exit0,0,15 с. Проверены SHA256 checkpoint, одинаковые clocks и эталонные
ускорения всех панелей, полная длительность каждого исполнения, повторение
записанной discounted reward до1e−4. Корректное разделение физических
интервалов10/25/65: отсчёт конца0,2 с относится к подготовке. Исходные
данные/ZIP не записывались. JSON содержит SHA256 входа и script; source
скопирован в `reward_tail_balance_sources/` рядом с JSON, manifest проверен.
`git check-ignore` подтвердил, что оба новых артефакта ignored.

Разность эвристика−policy при γ0,99: подготовка−0,364, движение+2,391,
хвост−3,866; в сумме−1,839. Равная масса движения/хвоста меняет разность
на+1,264,95% парный интервал[0,376;2,151]. При этом балансировка не чинит
сравнение полной эвристики с промежуточной50%:−4,117. Это диагностика
фиксированных наград, не проверка сходимости нового PPO.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_profile_audit.py \
  tests/test_acceleration_selection_audit.py \
  tests/test_acceleration_reward_audit.py
```

**4 passed in1,60 с**. Это прежние проверки ускорительной диагностики,
новых unit tests не добавлено; реальные численные сверки выполняет сам
read-only audit. `python3 -m py_compile scripts/audit_acceleration_tail_balance.py`
и `git diff --check` —exit0. Полный suite не повторялся: production runtime
не менялся. Дополнительных зависимостей или тяжёлых рабочих процессов нет.

## 2026-12-01 — уточнение длительности ускорительных эталонов

Документирован [следующий короткий протокол](acceleration-hierarchy-contract.md#короткие-ускорительные-эталоны)
вместо моторного опыта по перевзвешиванию искусственного длинного хвоста.
Менялись только документы. Прежние эталоны, среды, веса и source-pinned
контракты не изменены; новый банк/runtime/PPO не объявляются готовыми.

Прочитаны `VerticalConfig`, интегратор активации `SeriesElasticMuscle.step`,
среда fraction и single runner. Параметры сверены импортом текущей среды:

```bash
env OPENBLAS_NUM_THREADS=1 .venv/bin/python3 - <<'PY'
import math
from myo.vertical_muscles import VerticalConfig
c = VerticalConfig(variant=4)
print(c.motor_delay_s, c.dt, c.activation_tau_s, c.deactivation_tau_s)
print(math.exp(-(.1-c.motor_delay_s)/c.deactivation_tau_s))
PY
```

Exit0: `0.04 0.02 0.015 0.05`, остаток активации`0.3011942119` после
100 мс от выдачи ступенчатой команды расслабления. Это аналитическая
оценка отдельной активационной динамики, не измерение времени установления
силы, волокна, сухожилия или всего стенда. Сам по себе ориентир100 мс
не объявлен гарантией полного затухания.

`git diff --check` —exit0. Pytest не повторялся: в этом уточнении нет
изменений Python/runtime или новых моторных прогонов.

## 2026-12-01 — реализация коротких ускорительных эталонов

Новый runtime `vertical_acceleration_short.py`, runner `train_acceleration_short.py`,
две поведенческие регрессии `test_acceleration_short.py`. Исторические
production runtime/weights не редактировались. Реализованы101 phase samples
без длинного zero padding,100-мс unscored подготовка,100-мс нулевой профиль,
100-мс хвост остальных профилей; окончание округляется на native20 мс.
Физика/архитектура/PPO математика сохранены, контракт новый и несовместимый.
Полный протокол и бюджеты записаны до запуска в
[calm-acceleration-short.md](calm-acceleration-short.md).

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m pytest -q tests/test_acceleration_short.py
```

**2 passed in5,83 с.** Проверены совпадение native физики, окна/маски/
парные интервальные labels, отсутствие q/v/reward в оценке lower;
реальные PPO/D updates, normalized value с первого rollout, frozen body
encoder и exact training resume следующего rollout, policy/D/RMSprop,
включая pending native D examples. Исторический loader отвергает новый ZIP.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/train_acceleration_short.py \
  --smoke --maximum-steps 1024 --output runs/acceleration_short/smoke_seed0
```

Exit0,52,67 с вместе с финальной mean/sample оценкой.1024 transitions,
2 D updates, остановка `smoke_only`. Готовность D намеренно не требуется
только в smoke;3/27 mean dev —только нулевой профиль. Это проверка
plumbing, не успешного lower.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q
```

В sandbox: **308 passed,1 failed,1 skipped,6 warnings in410,96 с**.
Единственный failure —известный запрет `socket(AF_INET, SOCK_DGRAM)` в
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`,
`PermissionError [Errno1] Operation not permitted`, до проверки поведения.
Тот же тест отдельно с разрешённым локальным сокетом:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in0,21 с.** Всего309 выполненных проверок прошли с этим
отдельным повтором, не единый полный unsandboxed прогон.
Дополнительные контрольные strict reload: single last245760 и historical
reward-ready best114688 —exit0, исходные SHA256 совпадают. Архивированные
sources нового основного запуска сверены с manifest.

Основной запуск:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/train_acceleration_short.py \
  --output runs/acceleration_short/full_seed0
```

На момент этой записи выполняется подготовка D; это ещё не результат PPO.
Основное обучение использует один logical CPU/Torch thread. Во время
полного suite временно был занят второй logical CPU. Данные и weights
сохраняются в ignored runs/, зависимости и cloud services не добавлены.

## 2026-12-01 — конечный навык без timeout-bootstrap

Первый short-run остановлен SIGINT, exit130, после обнаружения несоответствия
конечной задачи и `truncated=True`. Последний сохранённый checkpoint47104
motor transitions;129792 завершённых D updates в JSONL,128768 в checkpoint.
Причина и отброшенный несохранённый остаток записаны в `interruption.json`.
Это не остановка по plateau/budget и не итог корректного finite-run.
Исходники short.v1 и его ZIP не редактировались.

Новые файлы `vertical_acceleration_short_finite.py` и соответствующий runner
меняют только семантику конца задания: завершение фрагмента terminal,
не TimeLimit; native physics, D reward, диапазоны/длительности и PPO/GAE
внутри навыка прежние. Новый schema несовместим с short.v1. Manual evaluation
прежняя: физических отличий и обращения к terminal V в ней нет.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m pytest -q tests/test_acceleration_short.py
```

**5 passed in9,83 с.** Обе версии явно параметризованы для native timing/
paired acceleration labels и actual PPO/D/strict resume. Новая регрессия
использует настоящий SB3 rollout с принудительным V100: timeout вариант
имеет добавку99 на концах, finite —точно нулевую добавку на всех128
интервалах. Physical failure отсутствует и проверяется отдельно;
`skill_completed=True`, `TimeLimit.truncated=False` на конце нового задания.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/train_acceleration_short_finite.py \
  --output runs/acceleration_short_finite/full_seed0
```

Новый запуск с нуля начат. Сверены начальные policy/D SHA256 с первым
short-run: оба совпадают, trained_steps0, identity body encoder та же.
Никакие моторные веса/RMSprop/value statistics/D из прерванной ветки
не переносились. Все source copies сверены с новым manifest. Первые
D readiness точки до PPO воспроизводят прежнюю последовательность.

Полный pytest второй версии запущен на CPU13 одновременно с подготовкой
D на CPU12; результат будет записан после завершения. Основной процесс
по-прежнему один, Torch thread1, nice19, idle IO. `git diff --check` —exit0.

Результат второго полного прогона: **311 passed,1 failed,1 skipped,6 warnings
in479,66 с**. Единственный failure —тот же sandbox UDP socket PermissionError.
Первая auto-review попытка разрешённого локального повтора не успела
завершиться до deadline; исполнение не началось. Один разрешённый повтор
той же команды с локальным сокетом: **1 passed in0,24 с**. Итого312
выполненных проверок прошли с отдельным повтором, не единый полный
unsandboxed прогон. Лог полного прогона в ignored
`runs/acceleration_short_finite/pytest-full.log`.

Новый fresh policy SHA256
`f06dec6c0202d250d7993b51b1a2b319b7d7dccac3b594c5edeabf64c0304dfd`,
D SHA256 `b1571c30576f38ee15d54711ad3fe41a4f4a8349249b3f3a640feceb3374f44d`
совпадают с первым short start; trained_steps0, body predictor identity та же.
Подготовка D в finite ветке также прошла за35456 updates, readiness1,0437;
после этого началось моторное обучение. Все source copies соответствуют
manifest. Эти проверки не доказывают освоения ускорительных навыков.

### 1 декабря: refinement коротких ускорительных навыков

На 392 192 переходах finite-run продолжен с LR 7,5e−6. Обнаружен дефект
критерия прогресса runner: индивидуальные рекорды сбрасывали stale даже
при ухудшении общей ошибки и не давали перейти к меньшему LR. Новый runner
считает накопленное улучшение aggregate train/dev MSE минимум на 2%,
сохраняя минимум 131 072 свежих переходов и восемь проверок застоя.
Физика, reward, D fitting/gate, данные, концентрация Beta и runtime прежние.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_refine_progress.py tests/test_acceleration_short.py
```

**6 passed in 10,72 с.** Новая регрессия не позволяет улучшению одного
случая скрыть ухудшение среднего; прежние native/terminal/resume проверки
обеих версий сохранены. `scripts/train_acceleration_short_refine.py --help`
завершился с exit0.

Запуск:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/train_acceleration_short_refine.py \
  --parent runs/acceleration_short_finite/full_seed0/last.zip \
  --output runs/acceleration_short_finite/refine_seed0
```

Повторная строгая загрузка `refine_seed0/start.zip` прошла: 392 192 перехода,
schema `myo.acceleration_short_profiles.finite.v1`. Сверены сохранённые
миграционные хэши policy с value buffers, D и tensor states RMSprop/Adam;
все совпали с родителем. Все 20 архивных исходников совпали с manifest.
Родительский ZIP SHA256:
`f35784ad2d350779e43b28096484045e8e67fc3e34460cef37314a2ab5266bdb`.
Правило refinement и его runner SHA записаны в study/metadata отдельно;
старый runner не принимает этот training protocol для resume.

Полный suite после добавления регрессии запущен на CPU13 с тем же лимитом
потоков; лог `runs/acceleration_short_finite/refine_pytest-full.log`.
Этот прогон не завершился: лог обрывается после 86 проверок, процесса уже
нет, exit status не сохранён. Причина прекращения не установлена; этот
неполный прогон не учитывается как успешный suite.

Поэтому suite повторён полностью с сохранением exit receipt:
`runs/acceleration_short_finite/refine_pytest-full-repeat.log` и
`refine_pytest-full-repeat.exit.json`. Фактическая команда:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q
```

**312 passed, 1 failed, 1 skipped, 6 warnings in 416,39 с.** Единственный
failure — запрет локального UDP socket sandbox, до проверки логики теста.
Отдельный разрешённый повтор с локальным сокетом:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed in 0,20 с.** Итого 313 выполненных проверок прошли с отдельным
повтором UDP; один тест пропущен. Это не один целиком unsandboxed прогон.

### Итог короткого ускорительного lower и повторение исполнения

Finite parent контролируемо прерван для refinement; продолженный ZIP
содержит 392 192 перехода. PPO log успел записать ещё завершённый rollout
на 393 216: дополнительные 1024 перехода / 80 minibatch updates и 128
D updates не вошли в ZIP и отброшены. Хэши миграции выше относятся именно
к сохранённому состоянию. Это уточнение по полному финальному разбору логов.

Refinement завершён с **exit0**, `status=complete`,
`stop_reason=aggregate_acceleration_development_plateau`:
646 144 согласованных перехода, 253 952 свежих. Последний aggregate
train-рекорд на 580 608, затем восемь проверок застоя; верхний потолок
1 048 576 не достигнут. На этапе 248 rollout, 19 840 принятых updates,
KL rejects 0. В согласованном пути всего 50 480 принятых PPO updates и
193 280 D updates. Это успешное завершение процедуры, не освоение навыков.

После окончательного выбора по dev выполнены mean train/dev/test для
initial/global best, trained refinement best и last; для каждого —
108 sampled dev-эпизодов на seeds 701…704. Test ранее не использовался
для выбора. Trained refinement: mean test MSE 0,944018 против initial
0,942907, sampled dev 1/108 gates. Ускорительная форма быстрых transfer
почти не воспроизводится. Полные таблицы и ограничения вывода:
[calm-acceleration-short.md](calm-acceleration-short.md#итог-полного-обучения).

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 runs/acceleration_short_finite/final_report.py
```

**Exit0.** Strict load initial/trained/last прошёл. Все 18 нейтральных
физических рядов trained/last после reload побитово совпали с сохранёнными
во время обучения; проверена неизменность policy hash после evaluation.
Сводка с SHA256 моделей, метриками и счётчиками записана в
`runs/acceleration_short_finite/refine_seed0/final_report.json`.
Веса, данные и отчёты runs/ остаются ignored; нового default demo нет.

Финальная проверка: все 20 source SHA256 в архиве refinement совпадают
как с manifest, так и с текущими runtime/runner исходниками. Во всех
финальных mean/sample panels физических срывов 0. `git diff --check` —
exit0; `git check-ignore` подтвердил ignored для best/last ZIP и итоговой
JSON-сводки. Новых зависимостей, внешнего tracking и GUI-проверок не было.

### 1 декабря: один эталон из реального физического исполнения

Новый [санити-чек](acceleration-native-single-sanity.md) использует только
один профиль ускорений, полученный из native variant4 при плавном импульсе
возбуждения. Масса/задержка/активация/упругость прежние. Полный эпизод600мс,
100мс без награды, затем500мс оцениваемого профиля, один q=v=0 старт.
Код/веса прежних запусков не менялись. Все обучаемые сети начинаются с нуля,
фиксированный body encoder — тот же. Команды свидетеля не используются
как обучающие действия PPO или labels action head.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m pytest -q tests/test_acceleration_native_single.py
```

Первый прогон выявил обработку нулевой скорости фазы в masked padding
нового expected-history; для невалидных интервалов теперь подставляется
фиксированная скорость, результат всё равно маскируется. Фикстура callback
получила требуемое study. Повтор: **3 passed in6,63 с**. Это native replay
всех30 состояний/ускорений, paired interval labels и q/v-independent metrics,
реальные PPO/D и exact resume в обоих режимах награды, включая следующий
rollout/actions/веса/RMSprop/value/pending examples и состояние физики.

Повтор свидетеля: profile MSE2,874e−29, active NRMSE5,09e−15, k1.
Ускорения от−0,4754 до+0,3343 м/с²; q не выходит за0…3,563мм.
При16 sampled исполнениях с начальной суммарной концентрацией Beta7290:
MSE0,3562, active NRMSE0,5417, средний k0,9602. Это оценка эффекта данного
шума на этот open-loop witness, не нижняя граница ошибки feedback-policy.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/train_acceleration_native_single.py \
  --reward discriminator --output runs/acceleration_native_single/discriminator_seed0
```

Запуск начат; подготовка D до прежнего readiness заняла3712 updates.
Первое32768 motor transitions ещё не дали формы; итог будет записан после
завершения. Отдельный read-only native assay stage0_end.zip сохранил
`stage0_reward_audit.json`: mean policy MSE0,99794/return27,3019,
mean witness MSE≈0/return30,8812; при16 sampled seeds policy MSE1,45585/
return27,2380, witness MSE0,35624/return27,6321. Разница reward под шумом
заметно меньше, но по одним этим средним инверсия не установлена.
Никакие weights/physics/reward в этом assay не обучались и не менялись.

Полный suite параллельно на CPU13:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q
```

**315 passed,1 failed,1 skipped,6 warnings in421,26 с.** Единственный failure
— sandbox PermissionError при создании локального UDP socket. Отдельный
разрешённый повтор
`tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`:
**1 passed in0,22 с**. Итого316 выполненных проверок прошли с отдельным
повтором,1 skipped; это не единый unsandboxed прогон.
Лог и exit receipt: `runs/acceleration_native_single/pytest-full*`.

### Явные ускорительные цели из того же одиночного эталона

Два base запуска завершены по plateau на98 304 каждый, exit0. Best D
на65 536: MSE0,985074, active NRMSE0,990008, k0,013607; direct best45 056:
0,991790/0,995804/0,004258. Начальные policy/D/body identity двух ветвей
побитово совпали (policy f06dec6c…04dfd, D b1571c30…f44d). В D-ветке
7680 принятых PPO updates, KL rejects0,16 000 D updates; critic EV0,983
относится к возврату D, не ускорениям.

Read-only `runs/acceleration_native_single/audit_amplitude.py`, exit0,
сохранил `stage0_amplitude_audit.json`: семь вариантов **исполнения одного
неизменного задания**, не семь новых эталонов. Варьируется только амплитуда
исходного мышечного импульса. При шуме mean reward выше у75% импульса,
чем у100%, хотя MSE выше; это диагностика одного frozen D, не доказательство
единственной причины неуспеха. На малых амплитудах reward всё же растёт.

Добавлена отдельная opt-in preview-policy: тот же сырой вход115, из полного
заданного эталона/фазы вычисляются a_goal на0/40/80мс. В private actor/critic
добавлены три нулевых входных столбца; остальные weights скопированы из
свежей базовой инициализации. Это известное задание, не будущие реальные
ощущения. Новый schema исключает молчаливую загрузку прежним loader.

Целевой suite сначала дал4 passed,1 failed in12,59с: float32 interpolation
отличалась от double labels на3,02e−6 в масштабе/.1, превышая слишком
строгую tolerance2e−6. Допуск5e−6 соответствует <0,5micro-м/с².
Повтор конкретной проверки
`tests/test_acceleration_native_single.py::test_goal_preview_uses_only_existing_instruction_and_preserves_initial_policy`:
**1 passed in3,65с**. Остальные четыре, включая реальное preview PPO/D и
exact resume, прошли до изменения только этого допуска. Проверяются
совпадение initial mean/std≤3e−8,V≤1e−6 и независимость previews от physical input.

Повтор полного `python3 -m pytest -q` с прежним one-thread/nice19/CPU13:
**317 passed,1 failed,1 skipped,6 warnings in508,03с**. Единственный failure
— прежний sandbox UDP socket PermissionError. Разрешённый локальный повтор
того же telemetry теста: **1 passed in0,27с**. Итого318 выполненных проверок
прошли с отдельным повтором,1 skipped. Лог/receipt:
`runs/acceleration_native_single/pytest-preview-full*`.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/train_acceleration_native_preview.py \
  --reward direct --output runs/acceleration_native_single/preview_direct_seed0
```

**Exit0, success_three_times на32 768**, best/last: profile MSE0,050919,
active NRMSE0,221871,k0,930593. Успех повторён на24 576/28 672/32 768.
Физика прежняя; это первый успешный PPO-контроль одиночного физического
ускорительного профиля, без action-teacher и без q/v целей. При16 sampled
seeds MSE0,407386/NRMSE0,585942,k0,911211; это не утверждение о точном
noisy tracking. Начат последний matched D-preview контроль; его итог
записывается после фактического завершения.

### Итог четырёх одиночных ускорительных запусков

Последний запуск завершился с exit0: `single_explicit_motor_budget`,
262 144 физических перехода,2898,07с,36 480 обновлений D и20 480 принятых
PPO optimizer steps; KL rejects0. Это бюджетная остановка, не plateau.
Лучший checkpoint176 128: profile MSE0,081089, profile NRMSE0,284762,
active NRMSE0,281195,k0,788860,aRMSE0,066069м/с². Численные criteria
passed, но три последовательных checkpoints не прошли. Last:
MSE0,139317,active0,368811,k0,698200. Sampled16 выбранного:
MSE0,356789,active0,557688,k0,780809,0/16 строгих mean gates.
Ни у выбранных, ни у last моделей всех четырёх ветвей mean/sample
физических срывов нет. Direct-preview завершился по успеху, D-preview —
по бюджету; эти причины не подменяются друг другом.

Read-only аудит `runs/acceleration_native_single/audit_learned_reward.py`
завершился с exit0, снимок grader на143 360. При одном frozen D/E
собственная физическая mean-policy имеет MSE0,147126/return29,721594,
а более точная direct-policy0,050919/29,356951. Идеальный witness при этом
выше обоих:30,923577. Это фактический контрпример совпадению D reward
с ошибкой ускорений на нейросетевых исполнениях. Данные и frozen ZIP:
`runs/acceleration_native_single/reward_audit_0143360/`.

Финальная проверка:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 runs/acceleration_native_single/summarize.py \
  > runs/acceleration_native_single/summary_comparison.log 2>&1
git diff --check
git check-ignore runs/acceleration_native_single/discriminator_seed0/best.zip \
  runs/acceleration_native_single/direct_seed0/best.zip \
  runs/acceleration_native_single/preview_direct_seed0/best.zip \
  runs/acceleration_native_single/preview_discriminator_seed0/best.zip
```

Агрегатор exit0: strict reload и новая физическая симуляция **всех30 строк
каждой из восьми best/last моделей совпали побитово** с сохранённой оценкой,
включая команды/q/v/ускорения/reward. Hash policy после оценки неизменен.
Current/archive source SHA совпали для18 base и20 preview файлов;
единственный reference hash общий для всех ветвей; initial policy/D/body
identity внутри каждой reward-пары одинаковы. Сводка:
`runs/acceleration_native_single/summary_comparison.json`.
`git diff --check` прошёл, все четыре generated ZIP подтверждены ignored.
Ни один checkpoint или rollout не добавлен в git.

Версии: Python3.12.16, NumPy2.5.4, Torch2.15.0+cpu, MuJoCo3.17.0,
Stable-Baselines3 2.9.2. Все четыре training runs выполнялись последовательно
на CPU12 с nice19, idle I/O и одним Torch/BLAS thread; краткие проверки
и полный pytest использовали CPU13. GUI/Unreal и перенос на другие начальные
состояния этим опытом не проверялись. После последнего полного suite
(317 passed + отдельный успешный UDP retry,1 skipped) runtime не менялся;
добавлены итоговые отчёты и read-only проверки артефактов.

## Документирование общего протокола — 2026-12-02

Добавлены PPO-MUSCLE-1.0, шаблон исследования, ACC-LOWER-BASELINE-01 и
его журнал. Обновлены указатели README/status/history и правило AGENTS.md.
Это документация: dynamics/timing/observations/reward/serialization,
source-pinned trainers и checkpoints не менялись. Новый baseline не запускался;
автоматического наследования параметров существующими runners пока нет.

Выполнены `git diff --check` и inline проверка через `.venv/bin/python3`:
в документах ниже найдены Markdown-ссылки, для локальных целей без URL
и anchors проверено существование пути относительно документа.

```text
docs/training-protocol.md
docs/research-protocol-template.md
docs/acceleration-protocol-review.md
docs/acceleration-protocol-journal.md
README.md
docs/status.md
docs/experiment-history.md
docs/calm-staged-protocol.md
docs/acceleration-native-single-sanity.md
```

Результат: **365 локальных ссылок в9 документах корректны**, версия
PPO-MUSCLE-1.0 указана во всех четырёх новых документах, границы Markdown-таблиц
проверены; `git diff --check` прошёл. Полный pytest не повторялся:
исполняемый код в этой работе не менялся.

## Запуск ACC-B01 по PPO-MUSCLE-1.0 — 2026-12-02

Для [зафиксированного baseline](acceleration-protocol-review.md) добавлены
`vertical_acceleration_protocol.py` и `scripts/train_acceleration_protocol.py`.
Сохраняются прежние native-single физика/labels/E/actor/critic/D/reward;
меняются только предусмотренные опубликованным протоколом оптимизация и
ведение линии. Архивные20/18 source hashes четырёх native/preview ветвей
после добавления нового runtime перепроверены и совпали.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q tests/test_acceleration_protocol.py
```

**2 passed in4,61с.** Вариант после проверки pending-перехода стадии
повторён: **2 passed in4,67с**. Между ними новый и архивный native suite:
`tests/test_acceleration_protocol.py tests/test_acceleration_native_single.py` —
**7 passed in10,71с**. Проверены ровно одна exploration probe, общий
значимый рекорд без сброса на стадиях/resume, фактическое PPO/D k1→81,
strict next rollout/actions/weights/RMSprop/value/physical state и сохранение
границы стадии с применением перехода ровно один раз. CLI `--help` —exit0.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q \
  > runs/acceleration_protocol_baseline/pytest-full.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/train_acceleration_protocol.py \
  --output runs/acceleration_protocol_baseline/ACC-B01 \
  > runs/acceleration_protocol_baseline/ACC-B01.log 2>&1
```

Оба процесса ограничены одним потоком, разными CPU и nice19/idle I/O;
это один training process и один полный suite, без других тяжёлых запусков.
Полный suite пока выполняется. Training начал с0, fresh policy/critic/E/D,
равновесного prior, LR3e−4/k1. В protocol.json подтверждены реальные
rollout1024/batch128/epochs10/gamma0,99/lambda0,95/entropy0,001/value0,5/
grad norm0,5/KL0,03/advantage normalization. R1/QA/reward не менялись.

Начальная подготовка D прошла за3712 updates. Физические контроли одного
frozen D/E дали MSE/discounted reward: witness≈0/30,2400,
архивная preview-policy0,050919/29,5428, equilibrium1/28,7743.
В этом начальном сравнении порядок правильный; это не гарантия всей
градации награды и не дополнительный admission gate. Они не поступают
в PPO как обучающие действия. Данные в `ACC-B01/physical_controls.json`.
Веса и source snapshots/schema нового run сохраняются отдельно;
дополнительно архивирован неизменённый recovery monitor и версии среды.
Итог motor learning и полного suite добавляется после завершения.

Полный suite завершён: **319 passed,1 failed,1 skipped,6 warnings in445,13с**.
Единственный failure —прежний `PermissionError` создания локального UDP socket
в sandbox. Узкий разрешённый повтор
`tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`:
**1 passed in0,29с**. Итого320 проверок прошли с отдельным повтором,
1 skipped; это не единый unsandboxed прогон. Receipt:
`runs/acceleration_protocol_baseline/pytest-results.json`.
На27 648 произошёл предусмотренный whole-rollout KL-backoff3e−4→1,5e−4;
на32 768 —переход к consolidation с LR3e−5/k81. Они записаны в events,
веса/optimizer/value/RNG не сбрасывались. Научные параметры/исходники
после запуска не менялись, окончательный моторный результат ещё не получен.

### Завершение ACC-B01 и проверка исполнения протокола

Training **exit0**, `motor_plateau` на139 264 переходах,1463,38с.
Общий motor budget1 048 576 не исчерпан. Принято5214 PPO optimizer steps,
96 KL rejections,3 whole-rollout backoff. D:136/136 fits passed readiness,
21 120 updates, recovery не потребовался. Выполнены все обычные стадии и
единственная8192-step probe. Версия протокола/параметры науки не менялись.

**Ускорительный профиль не освоен**. Best —initial на0 с MSE1,000442,
active NRMSE1,000216. Last139 264: MSE1,152320, active1,066461,
waveform gain0,011963, aRMSE0,249058м/с². На16 sampled last:
MSE1,601039,active1,232357,gain−0,064304,0/16 success. Все mean/sample
best/last без физических failures. У initial выбранного best k1 шум очень
широкий; это необученный checkpoint, не пригодный новый контроллер.

Финальный read-only аудит:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 runs/acceleration_protocol_baseline/audit.py \
  > runs/acceleration_protocol_baseline/audit.log 2>&1
```

Повтор завершился **exit0**: monitor и best replay по17 проверкам совпали,
числа моторных/D updates и LR/k каждого rollout соответствуют протоколу;
20 runtime/source hashes, архив дополнительного recovery monitor и два
архивных документа совпали. Все34 best/last mean+16sampled физических
исполнения после strict reload повторились точно, включая команды,
q/v/ускорения/reward; веса от проверки не меняются.

Первый аудит выполнил эти проверки и записал audit.json, но завершился
exit1 на финальном диагностическом `print(json.dumps(...))`: float32
не сериализуется стандартным encoder. Исправлен только вывод ignored
read-only скрипта: он читает JSON, уже записанный штатным writer.
Полный аудит повторён с exit0; training/runtime/checkpoints не менялись.

Финальный frozen D ранжирует реальные mean-контроли так:
witness≈0/return31,7956, preview0,050919/30,4220, equilibrium1/24,4265,
собственная last1,152320/20,6183. Однако sampled last имеет выше return24,2387
при худшей MSE1,601039. Это диагностика награды, не новая формула/гейт и
не доказательство её полной правильности. Отчёт:
[acceleration-protocol-baseline-results.md](acceleration-protocol-baseline-results.md).

Версии записаны в `ACC-B01/environment.json`: Python3.12.16, NumPy2.5.4,
Torch2.15.0+cpu, MuJoCo3.17.0, Stable-Baselines3 2.9.2. После полного suite
исходники runtime не менялись; последующие изменения —документация и
ignored read-only audit. Generated веса/роллауты остаются ignored.

## 2 декабря: ACC-TRANSITION-AUDIT-01 — переходы, likelihood и weights

[Протокол, журнал и результаты](acceleration-transition-audit.md).
Новые диагностические scripts; source-pinned physics/observations/reward/
serialization/PPO runtime не менялись. Полный suite повторно не запускался.

Фактические команды с Torch/OMP/OpenBLAS/MKL1:

```bash
taskset -c 13 nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m pytest -q tests/test_acceleration_protocol.py tests/test_acceleration_native_single.py
taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/audit_acceleration_transitions.py --output runs/acceleration_transition_audit/ACC-T01
taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/audit_acceleration_transition_precision.py --output runs/acceleration_transition_audit/ACC-T02
taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 scripts/audit_acceleration_transition_replay.py --output runs/acceleration_transition_audit/reproduced
.venv/bin/python3 -m py_compile scripts/audit_acceleration_transitions.py scripts/audit_acceleration_transition_precision.py scripts/audit_acceleration_transition_replay.py
git diff --check
```

Результат: **7 tests passed за12,41с**, все три audit commands и compile
завершены сexit0, diff check чист. ACC-T01:82,6с, ACC-T02:3,9с,
повтор дополнительных frozen проверок:16,6с. Только три native PPO train
на копиях,3072 новых diagnostic перехода; основная линия обучения не
продолжалась.624 основные физические ветки, terminal probes и9 sampled
forks не поступали в PPO buffer. Новые checkpoints-кандидаты не сохранялись.

Независимый replay всех3072 записанных команд дал **нулевые различия**
observations/rewards/advantages, включая final bootstrap. Ready rollout
SHA и update metrics совпали с первым исходным ACC-B01. На completed
episodes дополнительный float64 GAE пересчёт отличался не более7,24e−6;
λ1 credit равен discounted return−V(initial) до1e−8. Все три parent ZIP
SHA256 сохранены; strict loads проверили runtime contract.

В numerical probe при k729 обнаружено ложное отличие ratio без weight
update до6,45%/9,83% на acquisition/refinement. На тех же float32 alpha/beta
float64 Beta log_prob уменьшает single/batch разницу до2,22e−5/4,35e−5.
Это диагностика дефекта, не внесённое исправление. Physical reward probes
показали неправильный порядок D даже для ошибки его трёхточечного окна.
Weight norms/log_prob changes подтверждают реальные PPO updates.

Проверены assertion-ами artifact identities, source SHA diagnostic script,
обе contrast precision проверки и все локальные ссылки затронутых документов.
Артефакты и копии diagnostic sources находятся в ignored
`runs/acceleration_transition_audit/`; generated данные не добавлены в Git.

## Квадратичная ошибка D ускорительного lower — 2026-12-02

[Протокол ACC-D-LS-01 v1.0](acceleration-least-squares.md).
Отдельные runtime/runner с неизменными физикой, входами, reward mapping,
PPO и D QA исходного ACC-B01. Старые source-pinned файлы не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_least_squares.py tests/test_acceleration_protocol.py
```

**4 passed,7,74с.** BCE adapter воспроизводит исходные PPO/D weights,
optimizer moments и реальные replay histories. LS targets±1/градиент
проверены вместе с настоящими PPO/D updates, frozen predictor и точным
продолжением после strict reload. В первой попытке test fixture не
восстанавливала общий sampling RNG между двумя сравниваемыми моделями;
исправлен только fixture, runtime из-за этого не менялся.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m scripts.train_acceleration_least_squares \
  --output runs/acceleration_least_squares/ACC-LS01 \
  > runs/acceleration_least_squares/ACC-LS01.log 2>&1
```

Начальные policy/D tensors и исходный contract точно совпали с ACC-B01.
Python3.12.16, Torch2.15.0+cpu, NumPy2.5.4, MuJoCo3.17.0,
SB3 2.9.2 совпали с окружением контроля. Training exit0:188 416 переходов,
30 976 D updates,14 720 принятых PPO updates/0 rejects. Stop `motor_plateau`,
1896,09с. Best на114 688: MSE0,599836/active NRMSE0,672573; профиль не освоен.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 -m scripts.audit_acceleration_least_squares \
  --output runs/acceleration_least_squares/audit \
  > runs/acceleration_least_squares/audit.log 2>&1
```

Audit exit0:64 фиксированные физические пары, same-state/same-future
±0,003 команды; forward на двух общих архивных sampled панелях с группировкой
по фазам. Policy/D hashes до/после совпали, checkpoint SHA записаны.
Оба last D ранжируют8/16 физических пар правильно; LS initial уменьшает
долю reward<0,01 на850 ready окнах86,6%→0,94%, но не улучшает window rank.
Источники audit/helper скопированы и сверены в ignored `audit/sources/`.

Дополнительная inline-проверка Python3 подтвердила budgets/184 rollouts/
184 D fits, выбор best,22 runtime source hashes и3 document snapshots.
Mean best/last после strict reload полностью равны исходным evaluation
JSON114688/188416, включая команды, состояния и награды. Результат:
`runs/acceleration_least_squares/ACC-LS01/artifact_audit.json`.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q \
  > runs/acceleration_least_squares/pytest-full.log 2>&1
```

Полный набор: **321 passed,1 skipped,1 failed,6 warnings за358,64с**.
Единственный failure — существующий UDP-тест с `PermissionError` при
`socket.socket` из-за sandbox. Выполнен отдельный узкий повтор вне sandbox:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 13 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > runs/acceleration_least_squares/pytest-udp.log 2>&1
```

**1 passed,0,20с**. Все322 непропущенных проверки прошли с учётом этого
отдельного повтора,1 skipped. Единого полного прогона без sandbox не было.
Compile четырёх новых Python-файлов, локальные ссылки исследования и
`git diff --check` прошли. Новые generated weights/данные остаются ignored;
training, audit и test processes завершены. Исторический ACC-B01 и его
source-pinned код не переписывались.

## 3 декабря: frozen final D и физическое ранжирование

[ACC-LS-RANK-01 v1.0](acceleration-final-discriminator-ranking.md) зафиксирован
до запуска; D/encoder из strict-loaded ACC-LS01 last,0 PPO/D updates.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m scripts.audit_acceleration_final_ranking \
  --output runs/acceleration_least_squares/final_ranking_v1_checked
```

Exit0,11,65с.59 архивных физических проигрываний совпали точно по
time/q/v/a/target/u;70 новых физических исполнений,121 уникальное в общей
панели;16 локальных ветвей дают8 paired counterfactuals final mean.
Полный return правильно ранжирует6243/7260 пар; matched-window6188/7260.
Одинаковая фаза/близкие ошибки:8708/15693,mean-only574/1145.
Final-mean perturbation5/8. Hash policy/D/checkpoint и все архивные входные
файлы до/после совпали, last reward batch/serial error≤2,38e−7.

Первый вывод `final_ranking_v1/` сохраняется,11,55с: в отчёте family-grid
исключались дубли из других семейств. После исправления только агрегации
повторена та же фиксированная панель; общие121 и основные показатели
не изменились. Runtime/награда/физика не менялись, полный pytest заново
не требовался. Графики PNG/SVG построены из сохранённых JSON стандартным
Matplotlib; зависимости изолированы в `/tmp`, окружение проекта не менялось.

`.venv/bin/python3 -m py_compile scripts/audit_acceleration_final_ranking.py`
и `git diff --check` завершились exit0. Дополнительная inline-проверка
Python3 подтвердила SHA сохранённого/текущего audit source, всех входных
архивов и checkpoint; нулевые updates, frozen weights, dedup121/64,
16 ветвей/5 правильных пар, точный witness и обе метрики показанной
инверсии. Локальные ссылки и отсутствие trailing whitespace прошли.
График PNG визуально проверен; процессы завершены.

## 3 декабря: фиксация ACC-D-LS-02 v1.0

Создан [протокол следующей серии](acceleration-discriminator-training-protocol.md):
LS loss сохраняется, изменяется подготовка/дообучение D. До полного PPO
запланированы две D-only проверки без обновления actor/E.
В этой задаче изменена только документация; новый runner не реализован,
обучение/оценка новых весов не запускались, runtime contracts прежние.

`git diff --check` —exit0. Inline-проверка через `.venv/bin/python3`
подтвердила локальные ссылки четырёх документов и отсутствие trailing
whitespace. По архивному `discriminator.jsonl` подтверждены4352 initial,
3328 второй fit, далее182×128, всего30976 D updates. Исправлена опечатка
3200→3328 в описании ACC-LS01 с датированной пометкой; исходный лог сохранён.
Pytest для изменения документации не запускался.

## 3 декабря: реализация D-only продолжения ACC-D-LS-02

Новый opt-in runtime `acceleration_discriminator_training.py` и runner
`scripts/train_acceleration_discriminator_only.py` не меняют исходники
ACC-LS01/ACC-B01. Строгий D-only checkpoint хранит parent identity,
monitor, NumPy RNG и состояние Adam. Parent actor/E/replay сохраняются.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_discriminator_training.py \
  tests/test_acceleration_least_squares.py
```

**4 passed за8,08с**. Проверены точные первые updates против прежнего D fit,
неизменные pending/replay/actor и точное продолжение после serialization.
Полный набор и научный результат записываются после фактического завершения.

### Фактические D-only запуски

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m scripts.train_acceleration_discriminator_only \
  --parent runs/acceleration_least_squares/ACC-LS01/ready.zip \
  --output runs/acceleration_discriminator_training/ACC-LS02-DREADY \
  > runs/acceleration_discriminator_training_ready.log 2>&1
```

Exit0,459,42с,32768 новых D updates. J0,390580→0,148041,
profile rank77,62%→64,97%, близкие окна56,71%→53,15%.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m scripts.train_acceleration_discriminator_only \
  --parent runs/acceleration_least_squares/ACC-LS01/last.zip \
  --output runs/acceleration_discriminator_training/ACC-LS02-DLAST \
  > runs/acceleration_discriminator_training_last.log 2>&1
```

Exit0,714,80с,32768 новых D updates. J0,186053→0,123066,
profile rank85,99%→85,18%, близкие окна55,49%→55,47%.
Обе остановки `diagnostic_budget_complete`, не plateau.0 PPO updates,
родительские motor counters0/188416 не изменились; replay/pending прежние.
Все шесть срезов каждой ветви сохранены, synthetic QA в конце пройден.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 \
  -m runs.acceleration_discriminator_training.verify_artifacts \
  > runs/acceleration_discriminator_training/artifact_audit.log 2>&1
```

Exit0: `artifact_audit.json` подтвердил exact monitor и полное физическое
ранжирование после strict reload final D-only, ровно32768 новых Adam steps,
неизменные parent/policy/replay и source/panel SHA обеих ветвей.
First/last готового ready также проверены отдельно до этого общего audit.
Первый прямой запуск файла `python3 runs/.../verify_artifacts.py` не нашёл
namespace `scripts`; правильный запуск как модуля выше прошёл без изменений
научной конфигурации или моделей. Финальные physical responses экспортированы.

Compile трёх новых Python-файлов и `git diff --check` прошли. PNG/SVG
собраны стандартным Matplotlib из сохранённых history и визуально проверены.
Новые веса/данные остаются ignored. Полный новый PPO не запускался:
проверяемое D-only вмешательство полезность дополнительной оптимизации
для физического ранжирования не подтвердило.

### Полный набор после новой сериализации

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  > runs/acceleration_discriminator_training/pytest-full.log 2>&1
```

**323 passed,1 skipped,1 failed,6 warnings за458,17с.** Единственный
failure — существующий UDP-тест с `PermissionError: Operation not permitted`
при создании `socket.socket(AF_INET,SOCK_DGRAM)` внутри sandbox.
С разрешённым доступом выполнен отдельный узкий повтор:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > runs/acceleration_discriminator_training/pytest-udp.log 2>&1
```

**1 passed за0,21с.** Все324 непропущенных проверки прошли с учётом этого
отдельного повтора;1 skipped. Единого полного прогона без sandbox не было.
Проверка ссылок/whitespace протоколов и новый `git diff --check` прошли.
Training/test/audit processes завершены.

## Награда и реальные локальные PPO updates — 2026-12-03

[ACC-REWARD-UPDATE-01 v1.0](acceleration-reward-update-audit.md).
Новый diagnostic runner `scripts/audit_acceleration_reward_updates.py`;
старые source-pinned runtime/checkpoints не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_reward_updates.py
```

**2 passed,1 warning за2,61с.** Проверены finite MC boundaries и отсутствие
ложного terminal bootstrap у partial episode, независимый phase baseline,
сохранение frozen D/E reward при actor gradient/изменении actor encoder,
physical window label и failure penalty. Warning о преобразовании списка
NumPy arrays в tensor в тестовом fixture — предупреждение производительности,
не несовпадение чисел.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m scripts.audit_acceleration_reward_updates \
  --output runs/acceleration_reward_updates/ACC-RU01 \
  > /tmp/myo-acc-ru01.log 2>&1
```

**Завершён за195,12с**, stop `diagnostic_budget_complete`.
Лог скопирован в `runs/acceleration_reward_updates/ACC-RU01/run.log`.
8192 новых моторных перехода,8160 полных для MC,32 diagnostic rounds,
2560 accepted minibatch updates,0 KL rejects, max KL0,018236,
0 D updates и0 физических срывов. Фиксированные parent LR/k/optimizer,
полные source/protocol snapshots и parent identity сохранены.
578 оценочных эпизодов/17340 оценочных control intervals учитываются
отдельно от training transitions. Каждая ветвь оценивается mean +16 seeds;
родители — так же. Результат физического контроля —8/8 sampled улучшений,
D-MC4/8, штатный PPO4/8 и ухудшение в среднем; это не полный успех навыка.

Дополнительный независимый artifact audit сначала был вызван прямым
путём без root в Python path и завершился `ModuleNotFoundError: scripts`.
Это ошибка команды проверки, не опыта. Исправленная команда:

```bash
env PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  runs/acceleration_reward_updates/ACC-RU01/analysis/verify.py \
  > runs/acceleration_reward_updates/ACC-RU01/analysis/verification-retry.log 2>&1
```

**Завершён за29,32с.** Parent/schema/source identities, все rewards и
MC labels совпали.32/32 mean episodes после загрузки совпадают по всем
samples точно;8 optimizer rounds на сохранённых панелях повторили все
policy tensors и RMSprop states. Замороженные body/D не менялись,
actor-only ветви не меняли critic. Новых training rollouts или D updates0;
в проверке отдельно32 mean episodes/960 физических интервалов.
Read-only сводка4080 полных шагов на родителя пересчитала общий MC baseline
и gradients; это дополнительные метрики, не изменение training протокола.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  > runs/acceleration_reward_updates/ACC-RU01/pytest-full.log 2>&1
```

**325 passed,1 skipped,1 failed,7 warnings за417,29с.** Единственный failure —
прежний UDP-тест с `PermissionError: [Errno1] Operation not permitted` при
`socket.socket` в sandbox. Остальные проверки, включая два новых, прошли.
Отдельный разрешённый повтор:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > runs/acceleration_reward_updates/ACC-RU01/pytest-udp.log 2>&1
```

**1 passed за0,21с.** Все326 непропущенных проверок прошли с учётом этого
отдельного повтора;1 skipped. Единого полного прогона без sandbox не было.
`py_compile` двух новых Python-файлов, `git diff --check` и проверка локальных
ссылок прошли. График PNG/SVG создан стандартным Matplotlib из ранее
установленного `/tmp/myo-reward-plot-deps` (system Python3 только для plot),
проверен визуально; project Python3.12.16/Torch2.15.0+cpu/NumPy2.5.4 не менялся.
Все training/audit/test/plot jobs завершены.

## 2026-12-04: фиксированная фаза против формы ускорительного движения

Протокол [ACC-TIME-ALIGN-01 v1.0](acceleration-time-alignment-audit.md)
зафиксирован до запуска. Новые runner и2 behavioral tests; прежние source-pinned
runtime, physics/timing/reward/serialization не редактировались. Это оценка
frozen D/E, не обучение PPO и не новый моторный контроллер.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_time_alignment.py
```

**2 passed за1,44с.** Проверены восстановление полного задержанного профиля,
невозможность выровнять нуль в точный reference и масштабирование a в1/k².

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_time_alignment \
  --output runs/acceleration_time_alignment/ACC-TA01 \
  > /tmp/myo-acc-ta01.log 2>&1
```

**Exit0,3,31с.** Сохранены10 сигналов и10 настоящих физических контролей,
сетка28 полных affine отображений на случай;0 PPO/D updates. Исходный
run сохранён. Строгий `<` при подсчёте окон ниже нуля включал float32
roundoff≤1e−6; до повтора записана численная поправка1.0. Основные MSE/
returns/сетка не менялись:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_time_alignment \
  --output runs/acceleration_time_alignment/ACC-TA01-checked \
  > /tmp/myo-acc-ta01-checked.log 2>&1
```

**Exit0,2,96с.** На каждый run610 новых контрольных физических интервалов
по20мс, отдельно30 генерации witness и30 сравнения с native runtime.
Physical failures0. Strict parent load/weights hashes прежние; native
histories max error1,53e−16, rewards точно. Архивные best/last velocity
replay error0. Задержка120мс: M3,06185→≈0 после выравнивания; нуль M1.
D-return28,67733 остаётся выше неподвижности28,53673: глобальное предпочтение
неподвижности на этой панели не обнаружено. Best/last не восстановились
одним временным выравниванием. Полные таблицы и ограничения — в протоколе.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_time_alignment.py \
  tests/test_acceleration_least_squares.py \
  tests/test_acceleration_native_single.py \
  tests/test_acceleration_reward_updates.py \
  > /tmp/myo-acc-ta01-pytest.log 2>&1
```

**11 passed,1 warning за12,61с.** Warning прежнего RU01 fixture:
создание tensor из списка NumPy arrays; численных сбоев нет. Полный suite
не повторяли: изменения ограничены новым offline diagnostic runner и
документацией, production dynamics/timing/observation/reward/serialization
прежние. Последний полный результат326 passed с отдельным UDP retry,
1 skipped выше относится к предыдущей проверке, не новому full run.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m runs.acceleration_time_alignment.ACC-TA01-checked.analysis.verify \
  > /tmp/myo-acc-ta01-verify.log 2>&1
```

**Exit0:**10/10 физических controls повторены из сохранённых commands,
все times/velocities/state arrays совпали точно. MSE/D/rewards при повторе
отличаются на0, alignment selection совпал. Ещё610 replay интервалов,
0 PPO/D updates; reference при strict load генерируется отдельно.
`verification.json`, logs, protocol/source snapshots, CSV, physical arrays
и графики PNG/SVG лежат в ignored run. Plot — обычный Matplotlib из
прежнего `/tmp/myo-reward-plot-deps` под system Python3.10 только для рисунка;
основной Python3.12.16 environment не менялся. График проверен визуально.

Финальные `python3 -m py_compile scripts/audit_acceleration_time_alignment.py
tests/test_acceleration_time_alignment.py`, `git diff --check` и проверка
локальных ссылок/наличия артефактов прошли. Все процессы аудита/тестов/plot
завершены; новые weights не создавались.

## 2026-12-05: закрытие phase-conditioned линии и новый window-протокол

Изменена только документация: создан
[итог предыдущей линии](acceleration-phase-study-conclusion.md) и
[ACC-WINDOW-01 v1.0](acceleration-window-protocol.md). Обновлены указатели,
статус, журнал и граница уровней. Незапущенный полный PPO ACC-LS02-PPO
снят с плана; старые фактические stop reasons/результаты сохранены.
Протокол задаёт будущую реализацию, а не working runtime.

Новых PPO/D updates, обучения predictor или policy evaluation нет.
Прочитаны текущие training defaults/template и соответствующие реализации
входов/initialization. Read-only проверка прежнего witness:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 - <<'PY'
import numpy as np
from myo.vertical_acceleration_native_single import witness
w = witness()
s, v = w['states'], w['velocities']
a = np.diff(v)/.02
print('reference final q/v', s[-1,:2].tolist(), 'baseline', w['baseline'].tolist())
print('reference windows RMS', [round(float(np.sqrt(np.mean(a[i:i+15]**2))),4)
                                for i in range(5,16)])
PY
```

**Exit0:** прежний generator даёт11 полных300-мс окон; RMS0,2571…0,2883м/с².
Равновесные средние commands≈0,185126/0,0625000. Это проверка содержания
ссылочного reference, не новая data augmentation или моторный результат.
Новая схема143-входов, D15, window metric, float64 likelihood и time-limit
bootstrap ещё не реализованы/не проверены; новые tests не запускались.
Полный pytest для документационных изменений не повторялся.
`git diff --check`, проверка локальных ссылок в9 затронутых документах,
whitespace двух новых файлов и наличия bootstrap-источника прошли.

## 2026-12-05: реализация и запуск ACC-WINDOW-01

Новые opt-in файлы `src/myo/vertical_acceleration_window.py` и
`scripts/train_acceleration_window.py` реализуют1.0; старые source-pinned
Python runtimes не менялись. Env143/D15, история300мс, независимое sampling
real/fake окон, физический replay/anchor и raw time-limit bootstrap.
Сохранены freeze D/E для reward, separate actor/critic, value normalization,
плановый KL/backoff и расписание LR/k. Float32 параметры сохраняются,
forward/Beta/actions/log_probs считаются вfloat64.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_window.py > /tmp/myo-acc-window-tests.log 2>&1
```

Первый прогон: **4 failed за6,95с**. Исправлен конфликт metadata `episode`
с зарезервированным SB3 Monitor ключом: новый ключ `physical_episode_id`.
Два неверных предположения fixture исправлены без изменения runtime физики
или критериев: максимальная команда не обязана вывести систему за workspace
(пассивная упругость может остановить её); повтор одного фрагмента создаёт
новые перекрывающиеся окна и не равен одному изолированному окну.
Для failure используется явно заданное начальное пограничное состояние;
для неполного coverage —один measured15-отсчётный фрагмент.

Повтор с тем же env/resources и выводом в
`/tmp/myo-acc-window-tests-retry.log`: **4 passed за9,76с**.
Проверены causal full history/46 scored intervals из60, reset,
physical terminal/time-limit, window M/coverage/order, scalar/batch
float64 likelihood и peripheral finite gradients, frozen reward при
изменении actor E, точное повторение следующих PPO/D weights/optimizers/
replay/физики после strict resume. Это test fixtures, не обучение study.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.train_acceleration_window \
  --output runs/acceleration_window/ACC-WIN-PREFLIGHT --preflight \
  > /tmp/myo-acc-window-preflight.log 2>&1
```

**Exit0, study motor/PPO/D updates0.** Actual predictor strict-loaded.
По600 реальным sensor observations/контрольным интервалам scalar и batched
likelihood согласованы; max|ratio−1|3,55e−15/1,82e−12/7,28e−12 при k1/81/729.
Все архивные control velocities повторены точно, ошибки0.
Initial mean M0,998744,coverage0; новый обученный контроллер не объявлен.
Sources, document snapshots, expanded config, bootstrap SHA и fresh
checkpoints сохранены; источники/данные не стали новыми supervised actions.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  > runs/acceleration_window/ACC-WIN-PREFLIGHT/pytest-full.log 2>&1
```

Полный набор запущен; итог записывается после завершения. Пока выполнялись
прежние проверки, дополнительно исправлены две локальные граничные
ситуации нового evaluation/monitor: неполный terminal physical interval
не считается20-мс окном; отсутствие valid M не является улучшением
относительно отсутствующего initial рекорда. Численные допуски/приёмка/
бюджеты не менялись. Добавлен guard неизменности source/reference/dataset
при persist. После этих правок новый targeted набор повторяется отдельно.

Полный suite завершён: **331 passed,1 skipped,1 failed,7 warnings за366,06с**.
Единственный failure — прежний UDP socket `PermissionError` sandbox.
Отдельный разрешённый повтор той же командой с выбором
`tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`
и выводом в `ACC-WIN-PREFLIGHT/pytest-udp.log`: **1 passed за0,21с**.
Итого332 непропущенных проверки прошли с учётом отдельного UDP-повтора;
единого полного прогона без sandbox не было.

Финальный `python3 -m pytest -q tests/test_acceleration_window.py` после
описанных локальных исправлений, CPU12/nice19/idle I/O/threads1:
**4 passed за9,81с**, `pytest-targeted-final.log`. Full suite был начат до
этих последних правок, их проверяет этот отдельный финальный targeted run.
`py_compile` трёх новых Python-файлов и `git diff --check` прошли.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.train_acceleration_window \
  --output runs/acceleration_window/ACC-WIN01 \
  > /tmp/myo-acc-win01.log 2>&1
```

ACC-WIN01 запущен с нуля, не из preflight weights. Его собственный preflight
повторил gate до7,28e−12 и физические скорости точно. Первый D-fit:
15232 updates, `ready`, J6,617e−5,rank_zero100%,median margin0,099965.
Первые whole-rollout KL rejections привели к штатному LR-backoff.
Итог полного запуска приведён ниже; протокол/бюджеты/сети/reward во время
run не менялись.

## 2026-12-05: ACC-WIN01 завершён, проверка финальных артефактов

Приведённая выше полная train-команда завершилась **exit0**,
`motor_plateau`,139264 перехода/330624 D updates,5390,42с. Выполнены все
предписанные стадии и одна probe; глобальные бюджеты не исчерпаны.
136 motor rounds,9357 принятых minibatch updates,29 отклонённых KL
proposals,3 whole-rollout backoff. Все136 D fits прошли `ready`.
Max scalar/batch unchanged-policy |ratio−1|3,64e−11, ниже gate1e−8.
20 runtime source hashes и reference/bootstrap identity оставались
неизменными; final strict loads это подтвердили.

Best65536 mean M0,564941/coverage36,36%, last139264 M93,693177/0%.
По16 sampled эпизодов: best M11,775887/coverage0%, last228,544343/0%,
успех0/16 в обеих панелях. Physical failures0 во всех final панелях.
Это partial motor progress, не освоенный lower. Все best/last mean
rollouts при двух последовательных strict-loaded оценках runner
совпали точно. [Таблицы и диагноз](acceleration-window-protocol.md).

После окончания основного процесса выполнен отдельный audit:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  /tmp/myo_acc_window_final_audit.py \
  > /tmp/myo-acc-window-final-audit.log 2>&1
```

Helper и его итоговый log сохранены как
`runs/acceleration_window/ACC-WIN01/analysis/final_audit.py` и
`analysis/audit-final.log`. Первая версия helper дошла до одного
1024-step/128-D раунда на временной копии, но упала при JSON fingerprint
объекта `SeriesElasticMuscle`. Это ошибка сериализации отчёта, не runtime
обучения. Физические объекты раскрыты в поля; первый log сохранён как
`analysis/audit-first.log`. Повтор завершился **exit0**.

Повтор создал две независимо strict-loaded копии actual last checkpoint
с восстановленными RNG/env/optimizer. Каждая выполнила ровно следующие
1024 motor transitions и128 D updates. Точно совпали policy/D hashes,
RMSprop/Adam state, replay, physical/FIFO state, train audit и D trace.
Это диагностические updates на копиях; основной study остался139264/
330624, best/last не перезаписывались. Итог —`actual_resume_audit.json`.

Отдельные mean-rollouts6 сохранённых checkpoints для raw V/reward не
содержали новых PPO/D updates. Истинная сумма style reward остаётся
около61,5…63,7, а final terminal V=1,9911e12, γV=1,9711e12 при верхней
границе возможной discounted отдачи2000. Данные в
`analysis/critic_evolution.json`. В float32 buffer шаг представления raw V
на mean-состояниях last достигает131072; это отдельный численный эффект
после расходимости критика. Нормировка value и высокий EV не гарантируют
правильных targets. Причина требует нового контроля boundary/bootstrap;
исправление и новый train здесь не объявляются проверенными.

Scientific plots построены из сохранённых JSON, без training imports:

```bash
env PYTHONPATH=/tmp/myo-reward-plot-deps \
  MPLCONFIGDIR=/tmp/myo-reward-matplotlib OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 taskset -c 13 nice -n 19 \
  python3 /tmp/myo_acc_window_plots.py
```

Exit0; PNG/SVG `results` и `critic-bootstrap` в каталоге run. Matplotlib
использован из прежнего временного plot-окружения; project .venv не менялся.
Plots helper скопирован в `analysis/plots.py`. Все generated artifacts
остаются ignored. После train runtime Python не редактировался; прежние
331 passed+отдельный UDP1 passed/1 skipped и4 финальных targeted tests
не перезапускались после документации/plots-only работы.

Финальная read-only сверка SHA20 source snapshots с `protocol.json`, SHA
best/last ZIP с sidecars, main summary counters и actual resume audit
прошла. `git diff --check` —exit0. Отрисованные PNG просмотрены; raw V plot
показывает положительные значения без лишних отрицательных логарифмических
декад. Повторный export после этой поправки изменяет только ignored plots.

## 2026-12-05: ACC-WIN-DEBUG-01 —изоляция bootstrap feedback

Протоколы1.0/1.1 зафиксированы до своих запусков в
[acceleration-window-debug.md](acceleration-window-debug.md); в run сохранены
их исходные snapshots/SHA. Новые отдельные entry points:
`scripts/audit_acceleration_window_bootstrap.py` и
`scripts/audit_acceleration_window_continuation.py`. Исторические runtime
Python sources и motor checkpoints не изменялись. Обновлялись диагностика,
один behavioural test и документация. Не запускался новый полный motor PPO.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_window.py > /tmp/myo-window-debug-targeted.log 2>&1
```

Первый targeted run:4 passed/1 failed за16,88с —новый fixture забыл явный
`reset()` перед первым step, как требует прежний env. Исправлен только
fixture; repeat **5 passed за17,11с**, exit0. Проверены независимая GAE
recurrence с reset boundary и65 физических команд через1,2с без сброса
MuJoCo integration/мышечной активации/истории. Новые scripts прошли py_compile.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_window_bootstrap \
  --output runs/acceleration_window_debug/AWD01-retry1 \
  > /tmp/myo-awd01-retry1.log 2>&1
```

До repeat была попытка `--output runs/acceleration_window_debug/AWD01`:
1024 sampled commands/0 optimizer updates. Audit-helper сконструировал
final V tensor как float32 вместо native float64 и не прошёл требование
побитового replay GAE. Исправлен dtype helper, не native алгоритм;
первая папка/traceback сохранены со статусом `failed_plumbing`.
Retry1 **exit0,100,21с**. На обоих parents rewards/GAE совпали побитово,
bootstrap добавлен один раз из terminal observation. Сам actor/E/D не
обновлялся; collected2048 commands, отдельно реальные продолжения. Две
critic-only ветви из best выполнили по2560 updates на одних данных:
mean terminal V417,25→24040,59 при native bootstrap и→12,49 при terminal0.
Полные curves, sources, parent identities, NPZ и diagnostic states сохранены.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_window_continuation \
  --output runs/acceleration_window_debug/AWD02 \
  > /tmp/myo-awd02.log 2>&1
```

**Exit0,74,98с.**1024 physical replay commands совпали точно; из17 полных
terminal muscle/FIFO/history states получены8704 continuation commands.
Новых actor/E/D updates0. Третья critic-only ветвь2560 updates использует
наблюдённые512-step returns как timeout labels. Mean terminal V144,12,
train raw V max144,39. В другом mean-terminal состоянии V142,70, физический
MC mean132,81; final native critic в том же состоянии9177,89. Это поддерживает
механизм ошибочного boundary feedback, сохраняя continuing objective;
не доказывает сходимости моторной политики или точного V во всём пространстве.

Read-only reward probe на сохранённых actual windows: std reward best
0,000234/last0,000115;0 окон выше equilibrium+0,02. Данные в
`AWD01-retry1/reward_signal.json`. Advantage-разложение отделяет почти
постоянную style reward/прогрев истории от полезных различий D. Native64
против32 не меняет знаков centered advantage; normalization preservation
имеет relative max error≈1,8e−8. Это не новые rewards и не новые PPO updates.

```bash
env PYTHONPATH=/tmp/myo-reward-plot-deps \
  MPLCONFIGDIR=/tmp/myo-reward-matplotlib OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 taskset -c 13 nice -n 19 \
  python3 /tmp/myo_awd_plot.py
```

Exit0, scientific PNG/SVG `AWD02/diagnosis`, helper `AWD02/plots.py`;
изображение просмотрено. Project .venv/зависимости не менялись.
Полные логи скопированы в `AWD01-retry1/run.log` и `AWD02/run.log`.
Original best/last ZIP hashes и основные counters139264/330624 сохранены.
Все generated weights/data/plots остаются ignored; `critic_only.pt` не
выдаётся за motor controller.

Полный набор тестов запущен после обоих опытов, одним процессом, без
одновременного тяжёлого обучения. Запуск вне sandbox нужен для прежней
проверки локального UDP:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  > /tmp/myo-awd-pytest-full.log 2>&1
```

Полный набор завершён **exit0:333 passed,1 skipped,7 warnings за433,89с**.
Проверка локального UDP включена в этот единый успешный прогон. Лог
сохранён в `AWD02/pytest-full.log`. После опытов отдельно сверены SHA
source snapshots обеих ревизий; actual package versions записаны в
`environment_checked_after.json`. `git diff --check` прошёл, повторён
после документации. Полные PPO/D runtimes остались source-compatible
с исходными motor checkpoints; новая политика не заявляется.
# ACC-WINDOW-02: continuous training collection, 2026-12-05

Новый протокол: [acceleration-window-continuous-protocol.md](acceleration-window-continuous-protocol.md).
Исторические source-pinned runtime/runner не изменены. Добавлены два
behavioral regression теста: продолжение1025 команд без reset при сохранении
настоящего terminal; точное продолжение PPO/D после strict reload, включая
weights/optimizers, мышцы/FIFO/историю/replay и отсутствие timeout reward.
Первые две попытки нового теста выявили сравнение Python-объектов snapshot
по identity в test helper; исправлено рекурсивное сравнение их состояний.
Физика/алгоритм обучения по этому поводу не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_window_continuous.py tests/test_acceleration_window.py
```

**7 passed за17,64с.**

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  > /tmp/myo-acc-win02-pytest-full.log 2>&1
```

**335 passed,1 skipped,7 warnings за410,71с, exit0.** Полный локальный прогон
выполнен вне sandbox из-за запрета локального UDP-сокета в нём; тест не исключён.
`python3 -m py_compile` для новых runtime/runner и `git diff --check` —exit0.
Это проверка реализации; освоение lower должно оцениваться отдельным PPO run.


## ACC-WIN02 остановлен владельцем; AWC01/AWC02 offline диагностика —2026-12-05

`pkill -INT` по точному command line только ACC-WIN02 завершил training
с exit130. Последний атомарный checkpoint45056 motor/133888 D сохранён
без изменения ZIP/sidecar. Summary/interruption event помечены interrupted,
не plateau; исходный summary сохранён отдельно. Других motor/D jobs нет.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_window_continuous \
  --output runs/acceleration_window_debug/AWC01
```

Exit0,95,27с. Frozen best/last: по1536 физических команд без motor/D updates;
ещё4×512 last continuations. SB3 rewards/GAE точно восстановлены, timeout0,
physical failure0, float64 recurrence не переворачивает centered signs.
Три critic-only arms по2560 updates с фиксированными actor/E/D: moving GAE,
fixed GAE targets, observed MC targets. Artifact/source hashes сохранены;
таблица результатов в [отчёте](acceleration-window-continuous-debug.md).
Первый прямой CLI вызов прервался на import `scripts`, до создания run;
рабочая команда использует `python3 -m`.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_window_kl_coupling \
  --output runs/acceleration_window_debug/AWC02-retry1
```

Exit0. Actual advantages точно перенесены в PPO buffer. Native KL stop
после1/28 accepted minibatches best/last; critic-only продолжение до80,
actor hash неизменен и KL=0. Подгонка fixed targets улучшается, калибровка
к observed return в best ухудшается. Первый AWC02 сохранён как failed_plumbing:
critic-only helper оставил нулевые advantages; его выводы не используются.
Это разовые offline updates копий, не возобновление motor study.

Read-only best/last evaluation: строгая загрузка, два точных mean replay,
sampled801…816. Best M0,986189/last0,985928, coverage0; sampled mean M3,310/3,277,
успех0/16, без physical failure. `report_acceleration_window_continuous.py`
exit0; historical source hashes unchanged, начальные веса matched,
timeouts/failures0 во всём исходном train,2588 accepted updates.

Scientific PNG/SVG из JSON/NPZ AWC01 построены отдельным
`PYTHONPATH=/tmp/myo-reward-plot-deps` окружением, без изменения project .venv.
Первый report вызов остановился на отсутствии matplotlib; plotting вынесен
из metrics script. Helper сохранён как AWC01/plots.py, график просмотрен.
`python3 -m py_compile` audit/report scripts и `git diff --check` —exit0.
После полного335 passed/1 skipped менялись только диагностические scripts
и документы; production physics/reward/serialization не менялись.

## AWD-SEPARATION-01: actual D separation, 2026-12-05

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 \
  scripts/audit_acceleration_window_separation.py \
  --output runs/acceleration_window_debug/AWD-SEPARATION-01
```

Exit0. Strict best/last load; отдельно frozen reward D/E и live D/E.
На11 известных real и1024 новых физических policy windows каждого parent
получены100% balanced accuracy/AUC1 во всех4 вариантах. Для frozen D reward
реплицирует actual reward с max error1,19e−7. LS score не вероятность;
физические окна перекрываются и не являются независимыми эпизодами.
Это не проверка ранжирования physical error и не новые motor/D updates.
Источник/hashes и числовой отчёт сохранены в ignored run.
`python3 -m py_compile scripts/audit_acceleration_window_separation.py` и
`git diff --check` —exit0. Production dynamics/reward не менялись.

## ACC-WINDOW-03: квадратичная награда PPO —2026-12-05

Реализация в отдельном runtime/runner; старые source-pinned файлы не менялись.
Targeted `.venv/bin/python3 -m pytest -q tests/test_acceleration_window_amp.py`
на CPU13/nice19/threads1: **2 passed за6,53с**. Проверены опорные точки
AMP reward/clipped tails, gradients и реальные environment/evaluation/PPO
buffer rewards, strict save/load и следующие PPO/D updates.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  > /tmp/myo-acc-win03-pytest-full.log 2>&1
```

**337 passed,1 skipped,7 warnings за384,90с, exit0.** Полный локальный suite
вне sandbox для UDP loopback-теста; он не исключён. `python3 -m py_compile`
новых runtime/runner/report scripts и `git diff --check` —exit0.
Протокол: [ACC-WINDOW-03 v1.0](acceleration-window-amp-protocol.md).
Это проверка реализации; освоение lower должно показать отдельное обучение.

## ACC-WIN03: полный PPO и итоговый audit —2026-12-06

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  scripts/train_acceleration_window_amp.py \
  --output runs/acceleration_window/ACC-WIN03 \
  > /tmp/myo-acc-win03-training.log 2>&1
```

Exit0,4799,67с; stop `motor_plateau` на139264 motor/275968 D updates,
не бюджет/аварийная остановка. Discovery/consolidation/acquisition/refinement
и одна probe пройдены без изменения научных параметров. Initial weights,
initial D fit15232 updates и ready weights совпали с ACC-WIN02.
Best57344 M0,958793, last0,959465; coverage0, sampled0/16 у обоих.
Это отрицательный результат обучения, несмотря на проходящие проверки кода.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  scripts/report_acceleration_window_amp.py --resume-audit \
  > /tmp/myo-acc-win03-report.log 2>&1
```

Exit0. Strict best/last load и два mean replay runner совпали точно.
На двух копиях actual last совпали следующие1024 motor commands/128 D
updates, weights/optimizers, environment/FIFO/history/replay и audit.
Оригинальные ZIP/sidecar и counters не продолжались. Source manifests
ACC-WIN02/03 неизменны. Все136 D fits ready; likelihood ratio max error
5,82e−11. Timeouts/physical failures0; scored139250, нулевых reward48,10%.
Read-only comparison на общем40960-step срезе сохранён в `analysis/report.json`.

```bash
env PYTHONPATH=/tmp/myo-reward-plot-deps \
  MPLCONFIGDIR=/tmp/myo-reward-matplotlib OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 taskset -c 13 nice -n 19 \
  python3 runs/acceleration_window/ACC-WIN03/analysis/plots.py
```

Exit0. PNG/SVG из JSON без импорта project/Torch и изменения .venv;
итоговый PNG просмотрен. Training/full-suite logs и helper скопированы в
ignored run. После полного337 passed/1 skipped менялись только документы
и диагностический report script; training runtime/runner не менялись.
Результаты и границы вывода —в [ACC-WINDOW-03](acceleration-window-amp-protocol.md).
Повторные `.venv/bin/python3 -m py_compile` для новых runtime/runner/report
и `git diff --check` завершились с exit0 после подготовки итогового отчёта.

## ACC-WIN03-DEBUG-01 v1.0–1.4: AWA01–05 —2026-12-06

Отдельные диагностические scripts; исходные24 runtime/runner source hashes,
ZIP/sidecar, rollout/snapshot parents сохранены. Основной ACC-WIN03 не
возобновлялся. До каждого расширения создана запись в
[протоколе](acceleration-window-amp-debug.md).

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_window_amp_audit.py
```

**1 passed за1,38с.** Конкретная regression: offline PPO buffer сохраняет
настоящие advantages/returns и float64 commands; раньше уже встречалась
ошибка с нулевыми advantages в диагностике AWC02.

Все пять запусков выполнены последовательно с одинаковым resource prefix:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_window_amp \
  --output runs/acceleration_window_debug/AWA01 \
  > /tmp/myo-awa01.log 2>&1
```

В остальных командах изменены только module/output/log по таблице:

| Run | Module после `-m` | Output suffix | Exit / elapsed |
|---|---|---|---|
| AWA01 | scripts.audit_acceleration_window_amp | acceleration_window_debug/AWA01 | 0 /72,81с |
| AWA02 | scripts.audit_acceleration_window_amp_noise | acceleration_window_debug/AWA02 | 0 /8,27с |
| AWA03 | scripts.audit_acceleration_window_amp_advantage | acceleration_window_debug/AWA03 | 0 /118,95с |
| AWA04 | scripts.audit_acceleration_window_amp_feedback | acceleration_window_debug/AWA04 | 0 /14,90с |
| AWA05 | scripts.audit_acceleration_window_amp_lineage | acceleration_window_debug/AWA05 | 0 /10,50с |

AWA01: все10 физических архивов replay<1e−9; scalar/batched reward≤3,58e−7,
GAE replica совпала с SB3, float64 recurrence не меняет centered signs.
First action effect на40–60мс. На копиях native10/80 и80/80 updates;
90 accepted суммарно,0 D updates. Калибровка4×2048 sampled futures сохранена.

AWA02: одинаковые Beta marginals при independent/correlated diagnostics;
inverse-CDF roundtrip max error2,06e−13. Правильный mean при k729 получает
mean reward0,9713; noise не делает его принципиально неразличимым.

AWA03: native audit точно повторил AWA01. Четыре actor-label arms каждого
parent,519 accepted updates на отдельных копиях,0 D updates. Critic targets
одинаковы. Mean и4 sampled seeds из8 фактических states, failures0.
Это local direction audit, не обучение нового lower до сходимости.

AWA04/05: физика/FIFO/activation сохранены; 0 PPO/0 D updates. Mean feedback
поддерживает колебания, постоянные команды гасят их. Начальная policy
гасит те же perturbations; на доступных weights режим появляется в
consolidation между32768 и57344. Это не изменение q/v приёмки задним числом.

Последующая проверка hashes:14 original ZIP/sidecars, parent/data references
каждого run,7 diagnostic Python sources и все24 original runtime sources
неизменны. Protocol docs сверены со снимками соответствующей версии, а не
с позднее дополненным итоговым документом. Артефакт `AWA01/analysis/integrity.json`.

PNG/SVG построены JSON/NPZ-only helper через существующее отдельное plotting
окружение; все три итоговых изображения просмотрены. Project .venv не менялась:

```bash
env PYTHONPATH=/tmp/myo-reward-plot-deps \
  MPLCONFIGDIR=/tmp/myo-reward-matplotlib OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 taskset -c 13 nice -n 19 \
  python3 /tmp/myo_awa_plot.py
```

Полный последний suite337 passed/1 skipped относится к неизменному training
runtime перед ACC-WIN03; дополнительно выполнен указанный regression test.
Новые изменения —диагностика/документация, production dynamics/reward/
serialization не менялись. Команды/outputs и versioned source snapshots
сохранены в ignored AWA01…AWA05, helper —в AWA01/analysis/plots.py.
Финальные `python3 -m py_compile` всех пяти новых diagnostic scripts и
regression test, а также `git diff --check` завершились с exit0.

## 2026-12-06 — Аудит геометрии D, VDB и continuous reference support

Протоколы до запусков:
[ACC-D-GEOMETRY-01 v1.0](acceleration-discriminator-geometry-audit.md),
[ACC-D-STATIONARITY-01 v1.0](acceleration-discriminator-stationarity-audit.md).
Новых PPO updates0; production physics/reward/serialization не менялись.
Все тяжёлые процессы выполнялись последовательно на CPU12/nice19/idle I/O,
Torch/OMP/OpenBLAS/MKL threads1.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.audit_acceleration_discriminator_geometry \
  --output runs/acceleration_discriminator_geometry/AWR01 \
  > /tmp/myo-awr01.log 2>&1
```

Остальные команды имеют тот же prefix, module/output/log по таблице:

| Run | Module после `-m` | Output suffix | Exit / elapsed | Updates |
|---|---|---|---|---|
| AWR01 | scripts.audit_acceleration_discriminator_geometry | acceleration_discriminator_geometry/AWR01 | 0 /12,23с | PPO0 /D0 |
| AWR02 | scripts.audit_acceleration_discriminator_vdb | acceleration_discriminator_geometry/AWR02 | 0 /132,19с | PPO0 /D16384, по8192 на копию |
| AWR03 | scripts.audit_acceleration_discriminator_stationarity | acceleration_discriminator_geometry/AWR03 | 0 /6,05с | PPO0 /D0 |

AWR01: manual forward, causal reconstruction, единицы и scalar reward
воспроизводятся. Reward error≤2,39e−7; float32/64 score error≤3,22e−7,
local fork ranking неизменен36/80 best,35/80 last. Frozen Gaussian
convolution не даёт устойчивого улучшения и не является VDB.

AWR02: shared initial weights и все training batches native/VDB совпали
по hashes. Дополнительная численная проверка matched native diagnostic
objective относительно production `d_objective`: loss error0, parameter
gradient max error0. D-only source snapshots и optimizer checkpoints
сохранены на512/2048/4096/8192. Final VDB KL1,394>target0,5; конечный
local rank31/80 против42/80 native. Больше reward не стало доказательством
лучшего порядка. Полный PPO с VDB не запускался.

AWR03: независимо проверены reference frame multiplicity и overlap graph.
Все11 positive window means отрицательны. Без reset физически выполнены
50×600мс и5-preroll+50×500мс commands; failures0. Last1,2с M0,2037/0,2309,
coverage100%. Dataset bias не объявляется единственной причиной PPO failure:
прежние мягкие критерии достижимы, D выдаёт хорошим циклам reward0,481/0,576.
`metric_panels.json` добавлен read-only анализом NPZ через неизменный
`window_metrics`; training labels/acceptance не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  tests/test_acceleration_window_amp.py tests/test_acceleration_window_amp_audit.py
```

**3 passed за6,61с.** Проверены настоящий environment reward path, strict
motor/D resume, настоящее содержимое offline PPO buffer. Новые generic
unit tests для diagnostic helpers не добавлялись. `py_compile` трёх новых
scripts и `git diff --check` прошли. Полный suite не повторяли:24 training
runtime/runner sources совпадают с hashes прежнего проверенного контракта;
последний полный результат337 passed/1 skipped относится к ACC-WIN03.

Финальная проверка:14 original ZIP/sidecars,24 pinned production sources,
inputs всех3 runs и Python sources неизменны; protocol documents сверены
с сохранёнными pre-run snapshots, поздние результаты добавлены отдельно.
`runs/acceleration_discriminator_geometry/analysis/integrity.json`.

График PNG/SVG построен JSON/NPZ-only helper через существующее отдельное
plotting окружение, просмотрен; project .venv не менялась:

```bash
env PYTHONPATH=/tmp/myo-reward-plot-deps \
  MPLCONFIGDIR=/tmp/myo-reward-matplotlib OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 taskset -c 13 nice -n 19 \
  python3 /tmp/myo_awr_plot.py
```

Helper сохранён вместе с графиками в ignored `analysis/plots.py`.

## ACC-REWARD-PLAN-01: отдельные факторы награды и PPO, 6 декабря2026

Программа и ссылки на каждый pre-run protocol:
[acceleration-reward-research-plan.md](acceleration-reward-research-plan.md).
Сводка с ограничениями сравнений:
[acceleration-reward-study-results.md](acceleration-reward-study-results.md).
Все тяжёлые процессы выполнялись последовательно на CPU12, nice19,
idle I/O, Torch/OMP/OpenBLAS/MKL threads1. Общий префикс команд:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m MODULE \
  --output runs/acceleration_reward_studies/RUN
```

Фактически выполненные модули и результаты:

| MODULE /RUN | Проверка | Результат |
|---|---|---|
| `scripts.study_acceleration_reward_data` /ARD01 | Единственный фактор: positive corpus, совпадение initial weights и fake batches | Exit0;113,76с;16384 D updates;0 PPO |
| `scripts.study_acceleration_reward_fit` /ARF01 | Выбор срезов по заранее записанному dev rule | Exit0;0 updates; finite128/continuous512 |
| `scripts.study_acceleration_reward_regularization` /ARR01 | Native/noise/VDB, одинаковые данные и старт | Exit0;753,82с;90112 новых D updates;0 PPO; VDB KL0,518 при target0,5 |
| `scripts.study_acceleration_reward_updates` /ARU01 | Реальное matched PPO обновление, новый test после выбора | Exit0;186,35с;640 accepted PPO minibatches; выбран finite128; test−3,43%/−2,80% mean/sample |
| `scripts.study_acceleration_reward_vdb_updates` /ARU02 | Реальное обновление с active VDB, отдельный test | Exit0;92,35с;160 accepted PPO minibatches; VDB ухудшает, finite128 test−3,10%/−3,00% |
| `scripts.study_acceleration_reward_value` /ARV01 | Critic-only prefit, затем matched GAE contrast | Exit0;356,39с;16384 critic-only и424 accepted PPO minibatches; calibrated GAE test−4,30%/−3,84% |
| `scripts.train_acceleration_reward_recipe --preflight` /APF01-preflight | Полный3072-command блок и strict reload | Exit0;19,47с; smoke, не обученный навык |
| Тот же preflight /APF01-preflight-final | После metadata-only уточнения source/context contract | Exit0;19,52с; strict reload mean; первая audit строка полного APF01 совпала точно |

Для ARF01 использован CPU13: только анализ уже сохранённых JSON/weights,
не второй тренировочный процесс. Generated outputs/logs/checkpoints остаются
ignored. Локальные actor updates не являются доказательством освоенного skill.

Перед полным PPO:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m pytest -q tests/test_acceleration_reward_recipe.py
```

Итог2 passed за5,79с. На предварительных запусках обнаружены duplicate
`reward_mean` в audit dict и отсутствие обязательного `study.events` в
fixture; исправлены до полного обучения. Проверяются terminal-aware MC
returns и отсутствие изменений actor GAE при добавлении будущих labels,
точное продолжение после save/load (физика/FIFO/RNG/optimizer/следующий
PPO block), отказ старого loader читать новый schema.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q \
  > /tmp/myo-reward-full-suite.log 2>&1
```

**340 passed,1 skipped,7 warnings за386,36с**. `py_compile` новых scripts/test
и `git diff --check` прошли. Проверенные версии: Python3.12.16,
Torch2.15.0+cpu,NumPy2.5.4,MuJoCo3.17.0,SB3 2.9.2. Project environment
и original runtime/checkpoint contracts не менялись.

Полный APF01 выполнен той же командой с
`MODULE=scripts.train_acceleration_reward_recipe`, без `--preflight`:
exit0,`motor_plateau`,116736 физических команд (38912 actor samples и77824
future labels),2449 accepted PPO minibatches,0 новых D updates,627,47с
до final replay. Strict reload best/last, mean и16 sampled seeds из q0/actual
прошли без physical failures. Best M42,2435/last97,2816; coverage0.
Это отрицательный результат обучения, не успешный acceleration skill.

После него создан отдельный
[ONLINE-01](acceleration-reward-online-protocol.md): единственный фактор —
малый D refresh после PPO. Targeted `tests/test_acceleration_reward_recipe.py`
с новым concrete regression check:3 passed за6,66с. Доказаны сохранение
actor/reward E/global RNG и точное продолжение D optimizer/sampler после
checkpoint reload. Original APF01 runner не менялся; явный diff нового
runner сохранён в ignored `analysis/online_vs_frozen_runner.diff`.

Для нового reward schedule полный suite повторяется той же командой в
`/tmp/myo-reward-online-full-suite.log` до APF02. Это новый opt-in schema,
не незаметная замена уже проверенного APF01.

Итог повторного suite: **341 passed,1 skipped,7 warnings за387,40с**.
`py_compile` online runner, отдельного read-only panel helper и нового
regression test прошёл. Preflight APF02:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.train_acceleration_reward_online \
  --output runs/acceleration_reward_studies/APF02-preflight --preflight
```

Exit0;3072 commands,80 accepted PPO и80 D minibatches,19,96с. Strict reload
прошёл; `first_block_before_refresh.json` точно совпал с первым PPO audit
APF01, включая MC/GAE/KL/weights update diagnostics. Полный APF02 стартовал
заново от initial actor/V/D/physics, без `--preflight` и с output`APF02`;
preflight weights не используются в качестве warm start.

Полный APF02 той же командой, output`APF02`, без `--preflight`:
exit0,`motor_plateau`,175104 physical commands (58368 actor/116736 future),
3930 accepted PPO и3930 новых D minibatches,979,51с до final replay.
Первый PPO audit APF02 совпал с APF01; policy/critic SHA после первого
update в двух preflights совпал побайтно. Strict reload best/last и mean+
16 sampled seeds из q0/actual прошёл без failures. Best132096 actual
M0,25598/C100%,q0 M0,93606/C0; last actual26,5632. Полного success нет.

После завершения full runs выполнены отдельные predeclared read-only
протоколы. Команды с тем же resource prefix:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.evaluate_acceleration_reward_recipes
```

APC01 exit0,123,43с,0 updates. Starts networks совпали; inputs/networks
не изменились. Общие16 snapshots ARU02,mean+4 sampled seeds/state;
native k и общий multiplier729, mean совпадает в tolerance1e−6. Mean M:
start95,445/frozen best84,673/frozen last118,917/online best102,215/
online last133,694,coverage0 иfailures0. Это известная заранее общая
панель, не новый blind test. k не полная concentration: learned α/β
сохраняют возможность менять variance; выровнен только внешний multiplier.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  -m scripts.replay_acceleration_reward_recipes
```

APR01 exit0,13,96с,0 updates:3 policies×2 states×10с и native oracle.
Все replays без failures, hashes неизменны. Первые60 команд APF02 повторили
final mean panel в tolerance1e−6. Online best actual проходит M/C все8
последовательных блоков1,2с; q0 best/last начинают проходить в8,4–9,6с /
3,6–4,8с. Это устойчивый частичный навык со slow startup, не общий success.
Из иных actual states сохраняются большие колебания; см. APC01.

После этих read-only additions повторён `py_compile` helpers,без изменения
physics/reward/serialization после341 passed/1 skipped. Plotting выполнен
JSON-only helper `/tmp/myo_reward_series_plot.py` в прежнем отдельном
matplotlib environment; PNG/SVG и helper сохранены в ignored analysis.
Числа и plotted trajectories сверены с JSON; изображения просмотрены.

Финальная проверка `analysis/integrity.json`:485 checks,0 failures;
14 original checkpoint/sidecar artifacts и24 pinned production sources
сохранены. Inputs новых studies, initial reward/V/parent identities и
Python sources совпадают; protocol documents сверены с **pre-run copies**,
поскольку в рабочие документы затем добавлены результаты. Явное исключение:
ранний APF01-preflight до metadata-only amendment сохраняет старую source
copy; основной run и final preflight используют проверенную final version.
Логи, helper integrity check и explicit runner diff сохранены в ignored
`runs/acceleration_reward_studies/analysis`. `git diff --check` прошёл;
generated weights/rollouts не добавлялись в git.

## 2026-12-06 — ACC-CODE-DECODE-01: frozen code/phase readout

[Протокол](acceleration-code-decoding-protocol.md),
[результаты](acceleration-code-decoding-results.md). Production dynamics,
observations/reward и исторические source-pinned runtimes не менялись.
Добавлены отдельный supervised runner, read-only report и два timing/control
regression checks. Это не новое обучение моторной policy.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 .venv/bin/python3 -m pytest -q tests/test_acceleration_code_decoder.py
```

**2 passed за1,44с.** Независимая разность скоростей witness подтверждает
interval labels на0/40/80мс, в том числе за концом профиля. Phase-only
вход одинаков у разнонаправленных профилей при противоположных labels.
Оба новых scripts проходят `python3 -m py_compile`.

Preflight: тот же runner с
`--output runs/acceleration_code_decoding/preflight_ACD01 --maximum-updates 2`;
6×2 supervised updates, отдельные fresh weights. Save/reload и original
identities прошли. Это проверка соединений, не точности decoder.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/study_acceleration_code_decoder.py

env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 .venv/bin/python3 scripts/report_acceleration_code_decoder.py
```

Полный ACD01: **6 ветвей,99840 supervised updates,≈380,93с** собственно
шести fit/evaluation ветвей. Single phase6656,failed/success code5632 каждая:
две успешные dev проверки. Nine phase16384: plateau после LR refinement.
Nine code/ID32768 каждая: budget, не plateau. Test macro NRMSE:
native phase0,03222 /failed code0,03199 /success code0,03069;
nine phase0,93308 /code0,03909 /ID0,03745. Best ID31232, у остальных
best совпал с последним update. Входящие E/actor/V/D не обновлялись,
обучающих motor/PPO/D updates0. Строгий5% порог каждого профиля×горизонта
у nine code/ID не пройден; это не объявлено моторным success.

Оригинальные ZIP/metadata/source и in-memory E/actor/V/D hashes сохранены.
Все12 best/last decoder заново загружены;18 dev/test панелей повторяют
labels/metrics, best predictions совпали точно. Проверка повторена после
добавления закрывающего журнала: исходный текст протокола проверяется по
неизменному pre-run snapshot, журнал не переписывает постановку задним числом.
`audit.json`,CSV,predictions.npz,contracts,trace и source snapshot находятся
в ignored `runs/acceleration_code_decoding/ACD01/`.

PNG/SVG получены отдельно из JSON/NPZ, без импорта проекта или policy:

```bash
env PYTHONPATH=/tmp/myo-reward-plot-deps MPLCONFIGDIR=/tmp/myo-reward-matplotlib \
  taskset -c 13 /usr/bin/python3 scripts/report_acceleration_code_decoder.py --plot-only
```

Только этот export использовал уже существующие standalone plotting deps
Python3.10.12/Matplotlib3.10.9. Всё обучение/labels/reload/pytest —проектный
Python3.12.16; окружение проекта не изменялось. Learning и nine-profile
графики просмотрены: код и one-hot воспроизводят форму/знак, phase-only
близок к нулю; ошибки остаются около конца профиля. Это числа decoder,
не новые физические траектории. Generated weights/data/plots не коммитятся.

Полный `python3 -m pytest -q`, CPU12/nice19/threads1: **342 passed,
1 failed,1 skipped,7 warnings за471,10с**. Единственный failure —
`test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`:
sandbox запретил создание локального UDP socket (`PermissionError: EPERM`).
Тот же тест повторён вне sandbox, без изменения кода:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed за0,21с.** Итого343 выполненные проверки прошли с отдельным
повтором UDP,1 skipped. Это не заявление о прохождении всего набора в
sandbox. Логи full/UDP/training/report/preflight сохранены в ignored run.
Финальные `py_compile` и `git diff --check` прошли. Новых регрессий в
выполненных проверках не обнаружено; моторный навык здесь не обучался.

## 2026-12-07 — direct acceleration lower / ADS01, preflight

Новый протокол: [ACC-DIRECT-STYLE-01](direct-acceleration-style-protocol.md).
Отдельный runtime, исторические source-pinned модели не редактировались.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 taskset -c 13 .venv/bin/python3 -m pytest -q \
  tests/test_direct_acceleration_style.py tests/test_acceleration_native_single.py
```

**8 passed за10,67с.** Прямой interval reward, независимость goal features
от будущей физики, native witness, snapshot и реальный PPO/next-update reload
проверены. Первый preflight выявил reserved info['episode'] conflict с SB3;
исправлен physical_episode_id. Узкий k729 resume-check использует явный
test LR1e−6, основной training schedule от этого не меняется.
Нулевая попытка ADS01-L0 завершилась до PPO на initial snapshot без skill_id;
инициализация исправлена, source/config/log сохранены; основной run новый.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 \
  -m scripts.train_direct_acceleration_style \
  --output runs/direct_acceleration_style/ADS01-L0-run1
```

Финальные результаты записаны ниже; preflight сам по себе не подтверждает
освоение ускорений.

## 2026-12-08 — ACC-DIRECT-STYLE-01, завершение L0/L1

[Протокол](direct-acceleration-style-protocol.md),
[отчёт, таблицы и графики](direct-acceleration-style-results.md).
L0 success622592 перехода, best614400 NRMSE0,2663. L1 motor_plateau843776
(221184 новых), best770048 dev/test1 из27,train0/45; D/upper не запускались.
Средняя policy одного эталона освоена, переносимый репертуар —нет.

Плановый L1 выполнен командой:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 \
  -m scripts.train_direct_acceleration_bank \
  --parent runs/direct_acceleration_style/ADS01-L0-run1/best.zip \
  --output runs/direct_acceleration_style/ADS01-L1
```

Расширенный metadata overlay содержит нормировку15 входов, float32
physical state до нормировки, версии пакетов и SHA транзитивных зависимостей.
Metadata захвачены позднее старта и явно так помечены; source-pinned основные
runtime/runner по ходу run не редактировались. Checked loader сверяет обе
части контракта. Изменённый источник labels отвергается до rollout.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 taskset -c 13 .venv/bin/python3 -m pytest -q \
  tests/test_direct_acceleration_style.py
```

**5 passed за8,98с** после финальных правок overlay. Реальные PPO/resume,
frozen body, один фактор noise-only adapter, правильный счётчик затрат при
warm start из более ранних weights и input transform проверены.
Расхождение описанной нормировки с float32 арифметикой state было выявлено
тестом и исправлено в metadata; training inputs/physics от этого не менялись.

Для каждого из двух roots ADS01-L0-run1 и ADS01-L1 выполнены:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 taskset -c 13 .venv/bin/python3 \
  -m myo.direct_acceleration_manifest \
  --root runs/direct_acceleration_style/ADS01-L1 --seal
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 taskset -c 13 .venv/bin/python3 \
  -m scripts.report_direct_acceleration_style \
  --root runs/direct_acceleration_style/ADS01-L1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 taskset -c 13 .venv/bin/python3 \
  -m scripts.report_direct_acceleration_style --check-next-update \
  --root runs/direct_acceleration_style/ADS01-L1
```

**2 native и54 bank mean replays совпали точно** с сохранёнными JSON;
Δv/Δt и interval labels проверены независимо. Следующие1024 PPO перехода
на двух копиях каждого actual last совпали по observations/actions/rewards/
advantages/returns, policy weights, RMSprop, value, физическому state и
sampler/RNG. SHA оригиналов не менялись. Диагностические updates копий не
являются продолжением основной моторной линии. Аудиты, CSV и JSON в roots.

Графики PNG/SVG построены без переобучения из сохранённых JSON;9-панельный
график визуально проверен. Использован отдельный прежний plotting environment:

```bash
env PYTHONPATH=/tmp/myo-reward-plot-deps MPLCONFIGDIR=/tmp/myo-reward-matplotlib \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 taskset -c 13 /usr/bin/python3 \
  -m scripts.report_direct_acceleration_style --plot-only \
  --root runs/direct_acceleration_style/ADS01-L1
```

Training/test Python3.12.16; NumPy2.5.4; Torch2.15.0+cpu; MuJoCo3.17.0;
Gymnasium1.4.0; Stable-Baselines3 2.9.2. Plot-only системный Python читает
JSON и не участвует в обучении/проверке dynamics.

Полный suite после завершения training:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 -m pytest -q
```

**347 passed,1 failed,1 skipped за387,79с.** Единственный failed —
test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation:
sandbox запретил socket(AF_INET,SOCK_DGRAM), EPERM. Без правок кода повторён
вне sandbox только локальный loopback тест:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed за0,20с.** Итого348 различных тестов прошли,1 пропущен.
git diff --check по изменённым tracked документации/README/tests README чист.
Прохождение suite не означает освоение lower репертуара или готовый upper.

## 9 декабря2026 — CALM-FULL-BATCH-01, подготовка и завершение

Новые opt-in runtime/runner сохраняют историческую физику и PPO; только
большой rollout получает гарантированную последовательность50 будущих
эпизодов. Исторические source-pinned реализации не редактировались.

```bash
taskset -c 13 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_vertical_calm_full_batch.py
taskset -c 13 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q tests/test_calm_full_batch_protocol.py
```

**2 passed за174,56с;4 passed за4,41с.** Проверены настоящее покрытие50
при5120 переходах, отсутствие reset на границе, учёт раннего срыва,
точное продолжение физики/GAE/весов/optimizer после reload, успех по двум
подтверждениям, агрегатное плато и независимые рекорды D recovery.
Последующее уточнение evaluator задаёт compatibility0 для physical failure
до начала scored window вместо historical mean(empty)=NaN.
Training smoke/QA D не означают освоение репертуара; моторные результаты —
в [отдельном журнале](calm-full-batch-results.md).

Полный прогон завершён: **354 passed,1 skipped,1 failed за982,37с**.
Единственный failure — прежний sandbox EPERM на UDP socket в
`test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
Без изменения кода повторён вне sandbox:

```bash
taskset -c 13 nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed за0,39с.** Отдельно после уточнения evaluator:
`tests/test_vertical_calm_full_batch.py::test_early_native_failure_has_serializable_evaluation`
— **1 passed за10,44с**: реальный native срыв до0,2с сохраняется как failed,
compatibility0 и конечный JSON. Первичный физический D audit210 статических
исполнений выполнен без изменения весов; результаты в журнале FB01.

Два штатных обучения выполнены последовательно на CPU12, nice19, idle I/O,
Torch/BLAS threads1:

```bash
taskset -c 12 nice -n 19 ionice -c 3 \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m scripts.train_calm_full_batch --variant covered \
  --output runs/calm_full_batch/covered
taskset -c 12 nice -n 19 ionice -c 3 \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m scripts.train_calm_full_batch --variant control \
  --output runs/calm_full_batch/control
```

**Оба exit0, final_evaluation_complete=true.** Covered остановлен на675840,
control на501760, оба с `motor_plateau`, не по общему бюджету. Проверены
132 полных блока50/50 и490 контрольных с7–10 завершёнными эталонами.
Начальные policy/D hashes совпали, source-pinned загрузка best/best-pass/last
прошла; итоговые mean train/dev/test и по16 sampled dev/test seeds для
best/last каждой ветки завершены. Runner подтвердил неизменность policy weights
после оценок. Независимый пересчёт67/50 контрольных панелей подтвердил стадии,
выбор checkpoints, накопительный порог плато и обе причины остановки.
Это не освоение50 навыков: основные best дают16/50 и17/50 test соответственно.

```bash
MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 scripts/report_calm_full_batch.py
```

Отчёт собран из JSON без исполнения политик, warnings отсутствуют. Все четыре
sampled-серии содержат ровно16 различных seeds801…816; агрегаты сверены с
исходными журналами. График `runs/calm_full_batch/report/progress.png`
визуально проверен. Конечные таблицы и ограничения:
[calm-full-batch-results.md](calm-full-batch-results.md).

## 9 декабря2026 — CALM-INCREMENTAL-01 v1.1, подготовка

Добавлены отдельные runtime/runner для активного банка5→10 и независимого
контроля10. Исторические реализации не менялись. До тренировки выявлены
несовместимость выбранного hold4 с conditional-negative QA малого банка,
а затем две ошибки strict load: tuple/list и повторная установка полного
банка50 унаследованным `_setup_model`. Hold заменён на hold2 до запуска,
в протоколе1.1; loader восстанавливает derived данные активного банка.

Адресные команды, CPU13/threads1:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_calm_incremental.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_calm_incremental_protocol.py
```

Результаты:2 passed за23,75с и6 passed за1,46с. Проверены active-only E/D,
различимость conditional-пар, расширение без изменения physics/FIFO/RNG/
optimizer/value, побитовое повторение следующего PPO блока после reload,
stage/lifetime counters и запрет resume из будущих строк журнала.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q
```

**364 passed,1 skipped,1 failed за623,21с.** Единственный failure — sandbox
`PermissionError: EPERM` создания локального UDP socket. Без изменения кода
вне sandbox повторена только эта проверка:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed за0,24с.** Итого365 непропущенных проверок прошли с отдельным UDP
повтором; не утверждаем прохождение всего набора внутри sandbox. Логи:
`runs/calm_incremental/pytest.log`, `pytest_udp.log`. Проверки не означают
успешного освоения навыков. Обучение и независимое исполнение записываются
в [журнале](calm-incremental-results.md).

## 9 декабря 2026 — CALM-INCREMENTAL-01 v1.2, CPU numerics

После наблюдавшегося замедления MKL на subnormal-операндах добавлены
отдельные wrapper/runner с закреплённым `flush_denormal=True`. Код 1.1
не менялся. Адресные проверки новой ревизии:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_calm_incremental_cpu.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_calm_incremental_protocol.py
```

**1 passed за 4,69 с; 7 passed за 1,47 с.** Режим восстанавливается после
загрузки и включается до финальной оценки; несовместимый контракт отклоняется.
512 D updates из одного исходного checkpoint в разных процессах с off/on
дали одинаковые веса, optimizer moments, QA и RNG, без изменения actor.
Это ранний отрезок, не доказательство эквивалентности полного обучения.
Матричный benchmark подтвердил замедление на subnormal operands: 58,826 мс
против 0,120 мс с flush, при одинаковой скорости на обычных числах.
Результаты: `runs/calm_incremental/numerics_preflight/`.

## 9 декабря 2026 — CALM-INCREMENTAL-01 v1.3, постоянный D-bank

Новый wrapper отделяет банк моторных эпизодов/E (5→10) от банка D (10).
Исторический runtime и работающий control10 не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_calm_incremental_fixed_d.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_calm_incremental_protocol.py
```

**2 passed за 43,92 с; 8 passed за 1,65 с.** Проверены разделение банков,
strict load, восстановление scope после исключения и совпадение полного
короткого цикла с v1.2. Regression использует fixture predictor / одну epoch.

Отдельный production-prefix аудит с настоящим `runs/body_predictor/best.pt`
и 10 epochs: два последовательных CPU13 процесса выполнили D 256 updates,
начальную train/dev оценку, PPO 1024 transitions / 80 accepted updates,
затем D 256 updates. Полностью совпали policy, D, оба optimizer, RNG,
физика, coverage, rollout и QA. Начальная оценка сохранила RNG/физику.
Начальные ready hashes и панели совпали с существующим control10 v1.2.
Время 30,21/26,65 с; обучение control не затрагивалось.
Скрипт и результаты:
`runs/calm_incremental_fixed_d/preflight/production_prefix.py`,
`production_comparison.json`. Это основание переиспользовать один общий
контроль, не новая независимая реплика и не проверка моторного успеха.


Reporting-only проверка provenance: временный root
`/tmp/myo-calm-report-provenance-k5i2sp1d` содержал symlink на настоящий
control10 и не содержал incremental. Команда:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 13 nice -n 19 .venv/bin/python3 scripts/report_calm_incremental.py --root /tmp/myo-calm-report-provenance-k5i2sp1d
```

Exit 0, warnings []. Проверены resolved directory, признак symlink,
версия протокола 1.2 и optional common_control.json. Отсутствующая ветка
помечена not_started без выдуманной retention-статистики. Обучение и
критерии не менялись.

## 10 декабря 2026 — завершение CALM-INCREMENTAL-01

Control v1.2 завершён на 425 984 переходах / 56 192 D updates, fresh A5 v1.3
на 319 488 / 45 184. Оба `motor_plateau`, `final_evaluation_complete=true`,
exit 0; общего лимита моторного бюджета не было. A5 не дошла до добавления B5.
Финальные результаты и ограничения приёмки — в
[журнале](calm-incremental-results.md), успех curriculum не заявляется.

Фактическая команда v1.3 (полный argv, UTC начала/конца и exit code сохранены
в `runs/calm_incremental_fixed_d/manager.json`):

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -u scripts/train_calm_incremental_fixed_d.py --variant incremental --output runs/calm_incremental_fixed_d/incremental
```

Последовательное исполнение: control закончил финальную проверку
20:38:20 UTC, A5 стартовала 20:38:23 UTC и закончила 21:31:17 UTC 9 декабря
(00:31:17 MSK 10 декабря). Одновременно двух тяжёлых тренеров не запускали.
Общий control переиспользован через symlink с проверенным происхождением,
не выдан за независимое повторение.

Финальные отчёты, CPU13/threads1, только чтение JSON и построение графиков:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 13 nice -n 19 .venv/bin/python3 scripts/report_calm_incremental.py --root runs/calm_incremental
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 13 nice -n 19 .venv/bin/python3 scripts/report_calm_incremental.py --root runs/calm_incremental_fixed_d
taskset -c 13 nice -n 19 .venv/bin/python3 runs/calm_incremental/analysis/audit_results.py runs/calm_incremental_fixed_d/incremental --output runs/calm_incremental_fixed_d/analysis/incremental_final.json
taskset -c 13 nice -n 19 .venv/bin/python3 runs/calm_incremental/analysis/compare_a5.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 13 nice -n 19 .venv/bin/python3 runs/calm_incremental/analysis/plot_a5_comparison.py
```

Все exit 0, `warnings=[]` у анализаторов. Просмотрены итоговые графики test
для A5 и control, сравнения при равных общих переходах и при сопоставимой
практике A5. Числа таблиц сверены с сохранёнными JSON; новых физических
переходов для отчёта не собирали. Sampled16 выполнены только для control10,
как предусмотрено протоколом; у A5 нет выдуманной оценки сохранения B5.

Canonical D-аудит каждого best/last выполнялся командой вида:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 runs/calm_incremental_fixed_d/preflight/d_cross_panel.py --checkpoint runs/calm_incremental_fixed_d/incremental/stage_a5/best.zip --runtime fixed_d --output runs/calm_incremental_fixed_d/analysis/final_d_best.json --recalibrate-train
```

Для control использован `--runtime cpu` и его checkpoint. Аудиты best/last
обеих линий exit 0, без updates/эпизодов; policy/D, optimizers, RNG и SHA
файлов не изменены. Это проверка эталонных пар, не доказательство полезности
награды для близких физических ошибок. Итоговый source audit:
180 файлов control и 181 A5 совпали со своими зафиксированными SHA;
`runs/calm_incremental_fixed_d/analysis/final_source_hash_check.json`.

После завершения обучения повторён полный набор:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q
```

**369 passed, 1 skipped, 1 failed, 7 warnings за 519,19 с.** Единственный
failure снова относится к запрету создания loopback UDP socket sandbox
(`PermissionError: EPERM`), до выполнения логики теста. Без изменения кода
вне sandbox повторена только эта проверка:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

**1 passed за 0,20 с.** Итого 370 непропущенных проверок прошли с отдельным
UDP повтором, 1 skipped. Полный suite внутри sandbox целиком не прошёл.
Логи: `runs/calm_incremental_fixed_d/pytest_final.log`, `pytest_udp_final.log`.
`git diff --check` для затронутых tracked README/validation/tests README —
exit 0; ссылки нового протокола и отчёта разрешаются в существующие файлы.

## 10 декабря 2026 — подготовка отдельного ASE-REPRO-01

Новая схема не использует CALM actor/E/D или frozen predictor. Статья ASE
и16 файлов official commit `6f9b4f1f289603eee6a4f45d082bc6e6d83fecec`
сохранены только как ignored read-only references. Новые runtime/runner
следуют [отдельному протоколу](ase-reproduction-protocol.md).

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_ase.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 scripts/audit_ase_reference.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -u scripts/train_vertical_ase.py --generate-data
```

Адресные2 passed за3,38с; с дополнительной регрессией fixed dev threshold
для test —2 passed за3,57с. Проверены reward, raw Gaussian likelihood до
clipping, различение terminal/time-limit bootstrap, реальные muscle/FIFO
состояния, epsilon mask и точные следующие rollout/Adam weights/moments
после reload. Это fixture с малыми сетями, не заявка моторного успеха.

Formula audit exit0: полные D loss/encoder reward/diversity/GAE совпали
с извлечёнными чистыми методами pinned source. Stable softplus против
sigmoid/log float32: max difference0,0001202 на logits−20…20. Проверены SHA
16 reference files. Аудит использует AST выбранных методов; Isaac Gym и
rl_games не импортируются. `runs/ase_repro/reference_audit.json`.

Датасет:12 train/3 dev/3 test clips по12с;7212/1803/1803 кадров.
Фактические записи с исходной native механикой, collection exit0 без
RuntimeError, q train−61,490…+60,554мм. Snapshots служат только causal reset;
teacher actions не подаются как targets. SHA256 motions.pt:
`f688448fab2717417fc269730ce66c558316ac1873205e05721f8a8eed9ee0b1`.

Один discarded plumbing block с полными5 114 244 параметрами:
1024 transitions/48 joint updates, loss/gradients finite. CPU13/threads1:
collect2,31с/update10,01с/evaluation4,98с. Старые checkpoints не менялись;
этот benchmark не используется как parent основного обучения.

Полный набор после реализации:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q
```

**371 passed,1 skipped,1 failed,7 warnings за599,17с.** Единственный failure —
прежний `EPERM` на создании локального UDP socket sandbox. Без изменений кода
вне sandbox повторена только проверка
`tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`:
**1 passed за0,25с**. Итого372 непропущенных проверки прошли с отдельным
повтором UDP,1 skipped; не заявляем весь suite прошедшим внутри sandbox.
Логи `runs/ase_repro/pytest.log`, `pytest_udp.log`.

Основной ASE fresh run запущен после suite последовательно на CPU12,1thread,
nice19/idle I/O. Точные исходники и protocol snapshot сохранены рядом с
`runs/ase_repro/main/protocol.json`. Сам запуск не является результатом
обучения; текущие измерения — в [журнале](ase-reproduction-results.md).

## 10 декабря 2026 — fidelity ASE и точная rl-games1.1.4

Первый ASE1.0 run прерван SIGINT после113664 transitions/5294 joint updates:
обнаружены расхождения с нормировками точной зависимости. Причина,
полный последний проверенный checkpoint98304, sources и история сохранены
в `runs/ase_repro/main/methodology_v1_0/`; это не моторное плато. Source1.0
не менялся. Новый [протокол1.1](ase-reference-protocol.md) оформлен до PPO.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_ase.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 scripts/audit_ase_reference.py
```

**4 passed за4,21с**, exact next rollout/joint update для каждого backend,
value clamp и unbiased masked SD. Audit exit0: полные D/q/diversity/GAE
формулы по-прежнему совпали; дополнительно **побитово** совпали
RunningMeanStd mean/variance/normalized outputs, clamp/unnormalize,
masked advantage и последовательности replay samples с выбранными
исполняемыми классами/функциями из pinned sources. Checked16 ASE files
и4 dependency files. Это проверка конкретных операций, не побитовое равенство
всего trainer Isaac Gym/rl_games. `runs/ase_repro/reference_audit.json`.

Wheel `rl-games==1.1.4` прочитан без установки; SHA
`25a4442b1c2059316a685e51d1d7417ba3ab3fe74a661dafec774d54f918b6ff`.
Файлы/manifest только в ignored `data/ase_reference/rl_games_1_1_4/`.

Discarded plumbing1.1:1024 transitions/48joint updates, finite losses/grads,
collect2,36с/update9,84с. Счётчики после блока: observation6145,
motion4609,value2049 — соответствуют minibatch current→replay→demo и двум
value passes. Источник `runs/ase_repro/reference_plumbing.json`; веса пробы
не продолжаются в основном run.

Общий suite reference1.1 завершён10 декабря:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q
```

**373 passed,1 skipped,1 failed,7 warnings за662,63с**. Единственный failure —
прежний `EPERM` создания loopback UDP socket sandbox.12 декабря без изменения
кода вне sandbox повторена только проверка
`tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`:
**1 passed за0,31с**. Итого374 непропущенных проверки прошли с отдельным
повтором UDP,1 skipped; не заявляем прохождение всего suite внутри sandbox.
Логи `runs/ase_repro/pytest_reference.log`, `pytest_reference_udp.log`.

12 декабря запущен основной fresh reference1.1 по сохранённому протоколу;
веса1.0 не продолжаются. Артефакты `runs/ase_repro/reference/`, stdout
`runs/ase_repro/reference.log`. Конкретный run результатом пока не объявляется.

## 12 декабря2026 — завершение ASE-REPRO-01 v1.1 и frozen audits

Fresh seed0, прежние физические записи, полные5 114 244 параметра.
Обучение штатно остановилось по `motor_plateau` на589824 переходах,
27648 joint updates,7217,76с на CPU12/threads1/nice19/idle I/O.
Шесть проверок без2% улучшения M от393216; это не budget stop и не
подтверждение плато всех других метрик. История/сравнения —
[ase-reproduction-results.md](ase-reproduction-results.md).

После остановки на CPU13/threads1/nice19 выполнены для best и last:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 scripts/audit_vertical_ase.py --root runs/ase_repro/reference --checkpoint best
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 scripts/audit_ase_frozen_rollout.py --root runs/ase_repro/reference --checkpoint best
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 scripts/audit_ase_continuation.py --root runs/ase_repro/reference --checkpoint best
```

Те же три команды с `--checkpoint last`: все6 завершились exit0.
D/q audits читают1968 ранее полученных окон,0 новых физических переходов.
Frozen V/q —1024 на checkpoint,0 updates/terminals; raw V→GAE-target EV
best0,888/last0,739. Это bootstrap self-consistency, не independent MC.
Continuations —14400 на checkpoint,0 updates/failures; первые50 кадров
всех48 случаев совпали с основной оценкой **точно**. Итого30848 новых
диагностических физических переходов, отдельно от PPO и финальных test
оценок. SHA weights до/после неизменны, strict loaders пройдены.
Предыдущая continuation131072 (14400) остаётся отдельной сохранённой записью.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 scripts/audit_ase_code_batch.py
```

Exit0; `code_batch_bias_reproduced.json` точно совпал с исходным
`code_batch_bias.json` во всех5 строках и metadata. Первая проба отличалась
только последним разрядом аналитического `1/sqrt(N)` из-за power vs sqrt;
её JSON сохранён отдельно, формула исправлена, Monte Carlo samples прежние.
Нейросетевых/физических updates нет. Это иллюстрация возможного batch shortcut,
не установленная причина исхода PPO.

Компиляция6 analysis scripts (`python3 -m py_compile`), ссылки/отсутствие
trailing whitespace новых4 документов и scoped `git diff --check` прошли.
После полного pytest runtime/runner/physics **не менялись**.9 identity checks
(6 modules, runner, protocol snapshot, dataset) совпали с manifest основного
run; `reference/source_integrity.json`. Analysis sources с SHA отдельно
сохранены в `reference/analysis_sources/`. Поздние правки статуса live docs
не меняют frozen protocol snapshots. Веса/data по-прежнему ignored.

Основной процесс завершился **exit0**, `summary.final_evaluation_complete=true`.
Финальные mean validation/test и по16 sampled seeds на split для каждого
best/last завершены: всего68 панелей, во всех failures0/48, success gate
не пройден. Best mean test M0,192824,precision52,998%/coverage46,680%;
sampled test M0,276602±0,004951,precision3,582±0,672%/coverage12,335±1,733%.
Это16 реализаций моторного шума одних весов, не training replicates.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 13 nice -n 19 .venv/bin/python3 scripts/report_vertical_ase.py --root runs/ase_repro/reference
```

Exit0, `final_checkpoints=[best,last]`, warnings пусты. Просмотрены
`learning.png`, `best_codes.png`, `last_codes.png` и финальные
`continuation_{393216,589824}_codes.png`. На6с видны code-dependent
равновесия из трёх стартов; устойчивых циклических режимов на этой панели
не обнаружено. Шестьсекундные результаты не подменяют основную приёмку.

Заключительная проверка `reference/final_integrity.json`: **25 checks passed**
(runtime/data/snapshot/analysis hashes, неизменность весов после аудитов,
полнота финальных панелей и отсутствие физических failures).
Scoped diff check и ссылки4 ASE документов повторно прошли;
`git check-ignore` подтвердил исключение обоих checkpoints и dataset.

## Сравнение сохранённых траекторий —12 декабря2026

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 13 nice -n 19 .venv/bin/python3 scripts/plot_method_trajectories.py
.venv/bin/python3 -m py_compile scripts/plot_method_trajectories.py
git check-ignore runs/method_trajectory_comparison/manifest.json runs/method_trajectory_comparison/lower_common_1.png
```

Все команды exit0. Получены7 пар PNG/SVG, CSV16783 строки и manifest11
источников с SHA-256. Автоматически совпали задания/времена/эталоны q/v
в общих CALM-панелях, первые50 кадров ASE6с с основной оценкой, все SHA
входных файлов до/после. Все7 PNG просмотрены: подписи, легенды, единицы и
кривые читаются. Для ASE нет искусственного соответствия код–эталон;
mean6с и sampled1с подписаны отдельно.0 новых физических переходов,
0 updates; веса и runtime не менялись. Полный pytest не запускался для
этого read-only построения изображений. Итог: [сводка](trajectory-comparison.md).

## MUSCLE-LENGTH-PPO-01 — реализация и проверки12 декабря2026

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 scripts/train_vertical_length.py --prepare-only
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_length_ppo.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q
```

Dataset20 записей готов;20 native replays точно совпали по длинам/скоростям,
фиксированная исходная команда существенно хуже на движениях. Новые2 теста
проходят; финальная v1.1 с critic-only clock —2 passed in12,24s, включая
неизменность actor от clock и точный next-update resume при k729.
Общий suite:375 passed,1 skipped, один UDP-тест упал на создании сокета
из-за sandbox `PermissionError`;600,16s, один CPU13/nice19/threads1.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

Повтор только UDP-теста вне sandbox:1 passed in0,23s. Код теста/receiver
не менялся. Smoke128 шагов:1 accepted PPO update, KL0,000275,
unchanged-ratio error7,1e−15; это plumbing, не успешный навык.
`py_compile` новых runtime/trainer/report и scoped diff check прошли.
Основной fresh run1.1 запускается отдельно от smoke:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/train_vertical_length.py --output runs/muscle_length_ppo/ML01-fresh
```

Ресурсы фактически записаны в summary:CPU[12],nice19,Torch threads1.
Итог поведения обновляется в [журнале](muscle-length-ppo-results.md).

Основной ML01-fresh завершён: 311296 переходов, `success` по двум dev8/8;
best303104. Strict reload best/last выполнил mean train/dev/test и
sampled test seeds801…816. Best: train18/24,dev8/8,test7/8; это не полное
освоение всего банка. Оба sampled112/128, failures0. Evaluation77760
переходов учтены отдельно от PPO; общий основной runtime1390 с.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 13 nice -n 19 .venv/bin/python3 scripts/report_vertical_length.py --root runs/muscle_length_ppo/ML01-fresh
.venv/bin/python3 -m py_compile scripts/report_vertical_length.py
git check-ignore runs/muscle_length_ppo/dataset.pt runs/muscle_length_ppo/ML01-fresh/best.zip
```

Exit0. Созданы3 пары PNG/SVG, таблицы случаев и телеметрии; все3 PNG
просмотрены, единицы и легенды читаются. Read-only аудит
`runs/muscle_length_ppo/ML01-fresh/final_integrity.json`:147 проверок прошли.
Проверены SHA источников/snapshot/data/weights, все80 mean-траекторий
повторно дали записанные RMSE/M/pass; sampled-панели полны, unchanged-ratio
error≤5,82e−11, checkpoint/data не менялись при анализе. Физических
переходов и обновлений весов в отчёте/аудите нет. Произвольные цели,
возмущения, другие массы и верхняя политика этим не проверялись.
## MUSCLE-LENGTH-ABLATION-01 — проверки13 декабря2026

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_length_ablation.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/audit_vertical_length_ablation.py
```

Новые проверки:5 passed in5,02s. Общий suite с разрешённым localhost UDP:
381 passed,1 skipped,7 warnings in623,56s. Исторический runtime не менялся.
Проверены битовый full40,10-мс FIFO на1-мс подшагах, activation15/50мс при
rigid/elastic, отсутствие пассивной пружины и независимого series state в
rigid, причинность obs/history, exact next-update resume.
Compatibility22 checks passed:20 native clips, initial weights, следующий
1024 rollout/10 epochs/RMSprop/physical state точно как у ML01.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/train_vertical_length_ablation.py --condition full40 --prepare-only
```

Та же команда поочерёдно с rigid40/elastic0/elastic10:exit0, все80 native
replays точно совпали. Три отдельных `--smoke --output .../smoke`:128 шагов
каждый,1 accepted update,ratio error≤5,33e−15; не доказательство навыка.
`py_compile` пяти новых runtime/scripts и scoped diff check прошли.
Основная последовательная серия запускается с OMP/BLAS threads1,
`ionice -c 3 taskset -c 12 nice -n 19`; итог в
[журнале](muscle-length-ablation-results.md).

Серия завершена: rigid40 и elastic0 — success65536, elastic10 —
motor_plateau139264, best24576. Во всех трёх случаях завершены strict reload
best/last, mean train/dev/test и sampled test16 seeds. Main270336 переходов,
evaluation155520 — отдельный счётчик. Физических срывов на финальных панелях0.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 13 nice -n 19 .venv/bin/python3 scripts/report_vertical_length_ablation.py
env OPENBLAS_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 /tmp/myo-length-ablation-final-audit.py
.venv/bin/python3 -m py_compile scripts/report_vertical_length_ablation.py
```

Exit0. Read-only аудит `runs/muscle_length_ablation/final_integrity.json`:
601 проверка SHA sources/snapshots/data/weights,320 mean-траекторий
с повторным расчётом RMSE/M/gate/action bounds, полноты sampled-панелей,
initial weights и likelihood прошла. Веса/data не изменены; новых физических
переходов или updates при анализе нет. Ratio error≤5,82e−11.
Сгенерированы11 пар PNG/SVG: два общих сравнения и три панели каждого
нового условия. Просмотрены оба общих графика, все3 test_start_120 и кривая
elastic10; общие полный и ранний срезы экспортируются из отдельных figure.
Это проверка графиков/данных, не работающая GUI или перенос на всю руку/тело.



## MUSCLE-LENGTH-SIZE-01 и conditional frequency probe —13 декабря2026

До main: `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_length_size.py tests/test_vertical_length_ppo.py` — **3 passed in6,29s**. Проверены начальные critic/value/RNG/physical state и точное продолжение PPO с малым actor после strict reload.

`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q` — **382 passed,1 skipped,7 warnings за575,83s**. Включает localhost UDP вне sandbox. Main actor2×32 начат после прохождения этого suite.

`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_length_frequency.py` — **2 passed in2,33s**:20/10/5мс при одинаковом excitation повторяют physical trajectory; target held20мс, transport40мс и sliding sensor window20мс сохранены. Эти проверки подтверждают adapter, не пользу частоты. После добавления adapter запущен повторный полный suite.

`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/train_vertical_length_size.py --smoke --output runs/muscle_length_size/smoke` —128 переходов,1 accepted update, max unchanged-ratio error3,55e−15; smoke weights не используются в main.

Предварительный аудит: свежий baseline точно совпал с историческим start; новый actor2180 параметров, critic53761; начальный critic, observations, physical state и rollout RNG совпали с baseline. Исходный dataset SHA и baseline checkpoint/panels SHA сохранены в `runs/muscle_length_size/comparison_gate.json` до main.

Повторный полный `.venv/bin/python3 -m pytest -q` с теми же env/taskset/nice и localhost UDP вне sandbox — **384 passed,1 skipped,7 warnings за773,46s**. Включает обе новые behavioral проверки frequency adapter; завершён до основной frozen-frequency оценки.

Main: `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/train_vertical_length_size.py --output runs/muscle_length_size/small20/fresh` — success57344, best=last57344; train18/24,dev8/8,test8/8. Фактическое обучение и ограничения описаны в `muscle-length-size-results.md`; smoke не выдаётся за этот результат.

Frozen frequency: `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/evaluate_vertical_length_frequency.py` — завершён за52,69s,0 optimizer updates;20-мс адаптер точно повторил все40 исходных mean trajectories/actions/M/pass.10/5мс сохранили test8/8; результаты и ограничения в `muscle-length-frequency-results.md`.

`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 .venv/bin/python3 scripts/report_vertical_length_size.py` — готовые таблицы, gate и графики.

`env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/audit_vertical_length_size.py` — **passed**:4 strict checkpoints,160 mean-траекторий размера и120 частоты, повторный расчёт RMSE/M/pass и проверка fine-телеметрии; исходный dataset, sources и веса не изменены. Пять PNG графиков обучения/траекторий просмотрены. `py_compile`, проверки whitespace/EOF новых файлов и scoped `git diff --check` прошли.

## MUSCLE-LENGTH-FAST-PPO-01, 14 декабря2026

Новая изолированная5-мс среда и trainer; старые source-pinned runtimes не менялись.

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_length_fast.py`
  — **3 passed**,1 warning,4,30с. Проверены равенство с frozen5 при одинаковой
  policy, причинный target20мс, sensor20мс/history80мс, fresh-веса/RNG,
  точное продолжение PPO с checkpoint между macro-границами,2,4с/480 решений
  и120 reward boundaries, физические длительности monitor.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q`
  — **387 passed,1 skipped,8 warnings**,604,37с. Запущено с разрешённым
  localhost UDP для существующего transport-теста. Полный suite выполнен
  после упорядочивания imports/contract и до main PPO.
- `.venv/bin/python3 scripts/train_vertical_length_fast.py --smoke --output runs/muscle_length_fast/smoke`
  (с threads1/CPU12/nice19/idle I/O) —128 решений,1 принятый update,
  KL0,000457, ratio recompute error7,11e−15; smoke-веса отброшены.
- Preflight финального source: exact fresh actor/critic weights и RNG против
  small20;4096/512/10, gamma0,9974905699336811, lambda0,9872585449014338,
 2180 actor/53761 critic параметров. `runs/muscle_length_fast/preflight.json`.

Smoke и тесты не устанавливают качество обученного контроллера; фактическое
обучение и финальные проверки отдельно в [журнале](muscle-length-fast-ppo-results.md).

Финал ML-FP1-fresh5:

- Main завершён `success` на196608 решениях5мс, best=last; dev8/8 дважды.
  Best/last mean train20/24,dev8/8,test8/8; sampled test127/128,0 срывов.
  Принято3840 updates, KL-отказов/backoff0.823,09с включая финальные оценки.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/report_vertical_length_fast.py`
  — таблица3 режимов + best/last и3 пары PNG/SVG. Графики обучения,
  train version2 и test просмотрены; эталон/единицы/подписи различимы.
  Matplotlib использовал временный cache в `/tmp` после отказа записи
  в read-only home; повторный запуск можно делать с `MPLCONFIGDIR=/tmp/myo-mpl`.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/audit_vertical_length_fast.py`
  — **passed**:80 mean-траекторий best/last повторно исполнены после strict
  load, все samples/метрики совпали точно; RMSE/M/pass пересчитаны независимо,
  проверены временная сетка20мс,480 решений/случай, диапазоны action/activation,
  силы≥0, неизменность sources и dataset. `final_integrity.json`.
- Generated checkpoints, traces, datasets и графики остаются ignored;
  в исходниках/документации сохранены protocol, runner, audit/report и выводы.

## MUSCLE-LENGTH-FAST-PPO-01 v1.1 — продолжение, 14 декабря2026

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_length_fast_continue.py`
  — **2 passed**,4,17с. Проверены отключение success-stop, унаследованный
  остаток consolidation, переходы стадий и terminal plateau, сохранение
  parent weights/optimizer/RNG/monitor и точное продолжение PPO.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/train_vertical_length_fast_continue.py --parent runs/muscle_length_fast/fresh5/last.zip --smoke --output runs/muscle_length_fast/continuation_smoke`
  —128 новых решений,1 принятый update, exact KL0,00037873,
  recompute ratio error1,82e−12. Smoke128/128/1, веса отброшены.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/audit_vertical_length_fast_continue.py --output runs/muscle_length_fast/continuation_smoke --preflight-only`
  — **passed**:actual parent↔start точное равенство weights, RMSprop states,
  runtime snapshot/RNG/FIFO/sensors, last observation и monitor;
  общий counter196608. SHA parent не изменился. Parent validation M
  воспроизведён точно; новый strict contract содержит v1.1 и новые sources.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q`
  — **389 passed,1 skipped,8 warnings**,604,53с, до main продолжения.
  Для существующего UDP-теста разрешён localhost вне сетевого sandbox.

Финал ML-FP2-plateau:

- Main завершён `motor_plateau` на общем557056 решениях,360448 новых;
 7040 принятых updates,0 KL-rejected rollouts/88,0backoff.
  Last mean train23/24,dev8/8,test8/8; sampled test116/128,0срывов.
  Best остался parent196608 (mean20/24,8/8,8/8;sampled127/128).
  Wall1374,25с с финальными оценками, parent отдельно823,09с.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-mpl ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/report_vertical_length_fast_continue.py`
  — сравнительная таблица parent/best/last,11 регулярных контролей,
  четыре исходных пропуска,2 пары PNG/SVG. Графики просмотрены.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 12 nice -n 19 .venv/bin/python3 scripts/audit_vertical_length_fast_continue.py`
  — **passed**:80 mean-траекторий best/last после strict load совпали
  со samples/метриками точно; независимый пересчёт RMSE/M/pass,
 20-мс сетка/480 команд, action/activation bounds,силы≥0.
  Parent/runtime identity сохранена на переходе, dataset/source SHA неизменны.
  Phase checkpoints согласуют LR/k/monitor; replay всего monitor подтвердил
  transitions262144/393216/524288 и `motor_plateau`, без success-stop.

## SKILL-SERVO-ASE-01 v1.0 — двухуровневый стык

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 .venv/bin/python3 -m pytest -q tests/test_vertical_servo_skills.py`
  — **2 passed**,3,49с. Проверены causal lower interface,4×5мс на один
  middle шаг, неизменность frozen весов и точный следующий joint PPO update
  после resume. Тест использует маленький физический fixture, не обученную policy.
- Изолированный smoke:1024 middle решений,48 joint updates; reward/loss
  конечны, физических terminal0. Это не результат моторного обучения.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ionice -c 3 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q`
  — **391 passed,1 skipped,8 warnings**,602,36с, перед main SS-ASE1.
  Existing UDP localhost-тест исполнен вне сетевого sandbox.
- Проверка resolved configs для SS-ASE1/SS-ASE2: единственный diff
  `{'latent_dim': [8,2]}`. Общий runtime не менялся; новая CLI-версия1.1
  использует отдельный протокол/каталог и fresh middle, не resume1.0.
- Эта metadata-проверка оказалась недостаточна: runner1.1 не передавал config
  конструктору, поэтому фактически повторял8D. Запуск interrupted19456
  сохранён отдельно и не является сравнением2D. В1.2 добавлены явная передача
  CONFIG, pre-rollout assert и regression test фактической сети.
- Повтор `tests/test_vertical_servo_skills.py` после этого исправления:
  **3 passed**,4,06с; включая actual codes(8,2), Q width2 и contract dim2.
- SS-ASE1 strict audit: **passed**,192 mean случаев best/last dev/test
  после load совпали точно; lower SHA неизменен, source/protocol identity,
  best selection и весь monitor/stop воспроизведены.

## SKILL-SERVO-CALM-01 v1.0

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 .venv/bin/python3 -m pytest -q tests/test_vertical_servo_calm.py`
  — **2 passed**,6,22с. Causal task/reference boundary,4×5мс, encoder actor-only
  gradients,4 Beta actions и exact next-update resume. D readiness в fixture
  не проверяется (QA mocked); native-bank D проверяется самостоятельным запуском.
- Полный `python3 -m pytest -q` с thread1,CPU13,nice19,idle I/O:
  **394 passed,1 skipped,8 warnings**,818,90с; существующий UDP localhost
  разрешён вне сетевого sandbox. Перед основным CALM PPO.
- Повтор CALM-tests с дополненной проверкой реальных Adam moments D:
  **2 passed**,6,43с. После strict load совпал следующий PPO update и следующий
  шаг D с сохранённым optimizer. D readiness остаётся отдельной native проверкой.
- Повтор тех же CALM-tests после добавления отдельного интерфейса исполнения
  по коду: **2 passed**,5,59с. `muscle_task_from_code` даёт те же SI-задания,
  что полный actor с кодом от E; интерфейс не требует эталона при исполнении.
- SS-CALM1 motor: `motor_plateau`,139264 middle решений,557056 lower,
  lower неизменен. Полная best оценка: train2/24,dev4/8,test2/8;
  noisy dev/test0/128,failures0. Финальная last-панель остановлена пользователем
  SIGINT/exit130; `final_evaluation_complete=false`. Post-hoc audit/diagnosis
  не исполнены; эти проверки не объявляем пройденными.
- После вопроса о покрытии lower: `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/audit_vertical_servo_support.py`
  — exit0, read-only replay всех40 CALM-случаев с native fiber-goals.
  Кинематическая приёмка CALM:24/24 train,8/8 dev,8/8 test; собственная
  мышечная:23/24,8/8,8/8; failures0, frozen lower SHA неизменен.
  У CALM best100% пар target lengths вне native train диапазона их суммы,
  при0% выходов отдельных каналов. Это support audit, не обучение и не
  доказательство причинности. Полный final replay audit CALM остаётся незавершённым.

## MUSCLE-KINEMATIC-PPO-01 v1.0

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_vertical_kinematic_servo.py`
  — **2 passed**,6,03с. Новый q/v contract, причинность входов,20мс=4×5мс,
  физический native witness и q/v reward;28-input actor2116 parameters,
  critic-only clock, exact next PPO update/physical state после strict load,
  несовместимые метаданные отклоняются.
- `... .venv/bin/python3 -u scripts/train_vertical_kinematic_servo.py --smoke --output runs/muscle_kinematic/smoke`
  — exit0,128 решений,1 принятый update, exact KL0,00032165,
  recompute ratio error7,11e−15. Это plumbing; smoke weights не продолжаются.
- Полный `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q`
  — **396 passed,1 skipped,8 warnings**,1066,95с. Существующий localhost UDP
  тест выполнен вне сетевого sandbox. Основной MKP1 начат после этого прохода.
- Подготовка условного KSC1: `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_vertical_kinematic_skills.py`
  — **2 passed**,7,55с. Exact q/v bridge4×5мс, frozen lower, shape/gradient routing,
  next PPO и реальный Adam(D) update после resume. D/physical QA gates в fixture
  mocked; KSC1 study не запускался. Основное lower обучение не изменялось.
- Подготовка условного MKE1 и обоих lower goal-views в KSC:
  `... .venv/bin/python3 -m pytest -q tests/test_vertical_kinematic_error.py tests/test_vertical_kinematic_skills.py`
  — **5 passed**,10,83с,CPU13,nice19,threads1. Те же fresh веса/физика и optimizer
  states, error-view/causality, exact next-update load, отказ wrong-view loader;
  оба goal-view физически совпадают с отдельным нижним4×5мс, code inference
  совпадает с полной policy. Native MKE/KSC studies не запускались.

- MKP1: `... .venv/bin/python3 -u scripts/train_vertical_kinematic_servo.py`
  — exit0,motor_plateau589824,best425984,final_evaluation_complete=true.
  Best train16/24,dev4/8,test6/8; sampled test84/128; transfer25/40,failures0.
- `... .venv/bin/python3 scripts/report_vertical_kinematic_servo.py --run runs/muscle_kinematic/fresh5`
  — exit0,PNG/SVG learning/train/test и comparison.json; test график просмотрен.
- `... .venv/bin/python3 scripts/audit_vertical_kinematic_servo.py --run runs/muscle_kinematic/fresh5`
  — exit0,120 mean случаев после strict load совпали точно; независимый q/v
  RMSE,source identity,выбор best и stop/monitor прошли.
- `... .venv/bin/python3 scripts/probe_vertical_kinematic_servo.py --controller runs/muscle_kinematic/fresh5/best.zip`
  — exit0,read-only16 local probes:6/16,failures0,weights unchanged.
- Повтор `... .venv/bin/python3 -m pytest -q tests/test_vertical_kinematic_error.py tests/test_vertical_kinematic_skills.py`
  — **6 passed**,7,13с,CPU12,nice19,threads1. Включая запрет продолжать CALM
  при wrong-code-ready, но неверном ранжировании реальных физических окон D.
  Это mock QA regression, не native validation D. KSC1 ещё не запускался.
  Общая физика MKP1 не менялась; полный suite396/1 выше, повторён здесь только
  относящийся к отдельным новым study modules набор проверок.


## MUSCLE-KINEMATIC-ERROR-01 v1.0

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -u scripts/train_vertical_kinematic_error.py --smoke --output runs/muscle_kinematic/error_smoke`
  — exit0,128decisions/1accepted,KL0,0002740464,ratio error5,33e−15;
  initial8/32,M3,16476. Только plumbing; основной MKE1 стартует с нуля.

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -u scripts/train_vertical_kinematic_error.py`
  — exit0,motor_plateau557056,best196608,final_evaluation_complete=true.
  Best train19/24,validation7/8,test6/8,sampled test95/128,transfer32/40;
  last18/24,5/8,8/8,sampled110/128. Физических failures0.
  10880 accepted updates,KL rejections0,maxKL0,0084395,ratio error≤5,83e−11.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-mpl taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/report_vertical_kinematic_servo.py --run runs/muscle_kinematic/error5`
  — exit0,PNG/SVG learning/train/test и comparison.json; train-график просмотрен.
  Промежуточный dev196608 также отдельно построен из JSON и просмотрен.
- `... .venv/bin/python3 scripts/audit_vertical_kinematic_servo.py --run runs/muscle_kinematic/error5`
  — exit0,120 mean случаев после strict load совпали точно, независимые q/v
  RMSE/source identity/best selection/stop/monitor passed.
- `... .venv/bin/python3 scripts/probe_vertical_kinematic_servo.py --controller runs/muscle_kinematic/error5/best.zip`
  — exit0,read-only16 local probes:13/16,failures0,q3,595мм,v5,703мм/с;
  checkpoint/policy SHA и неизменность весов записаны в local_transfer_probe.json.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/audit_vertical_kinematic_support.py`
  — exit0,source-signed coverage_audit.json. Native CALM guard отверг MKP1/MKE1,
  admission_matches_results=true. Raw train hold q≈±18мм, движения до+45,05мм;
  q>30мм556frames,из них abs(v)<2мм/с44. Это read-only анализ данных,
  не изменение протокола и не доказательство причинности. KSC1 не запускался.
- `git diff --check -- README.md docs/status.md docs/experiment-history.md docs/validation.md tests/README.md`
  — exit0; generated checkpoints/data не добавлялись в Git.


## Read-only уточнение эквивалентности fiber-goals и q/v

- Сверены `vertical_length_ppo.py:record_dataset/tracking_cost`,
  `vertical_length_fast.py:step`, `vertical_kinematic_servo.py:tracking_cost`
  и независимый tendon state в `vertical_muscles.py`/`muscle.py`.
  MT-path определяется q, fiber length дополнительно зависит от tendon state.
  Скоростные масштабы reward50 и10мм/с подтверждены кодом.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -`:
  inline static check для q=0,MT=.6м и пар сил(14.81,5)/(24.81,15)Н;
  tendon law→fiber lengths, muscle law→activations, затем `Muscle.reset`.
  Net force9,81Н с отклонением<1,5e−8Н; fiber lengths отличаются на0,6мм
  при одинаковом q/v. Без изменения физики/весов, PPO updates0.
  Это static law audit, не динамический тест контроллера. Изменена только
  документация; новые обучающие runs и полный pytest не запускались.


## MUSCLE-KINEMATIC-REWARD-01 v1.0

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_vertical_kinematic_servo.py tests/test_vertical_kinematic_error.py tests/test_vertical_kinematic_reward.py tests/test_vertical_kinematic_skills.py`
  — **10 passed**,11,29с. Для новой ветки проверены одинаковые fresh веса,
  optimizer/inputs/physical trajectories, неизменная metric_cost и отдельная
  reward_cost; одинаковый fixed physical pass/evaluation при тех же weights;
  точный следующий PPO/physical/rollout после strict resume и отказ old loader.
  Это связанные behavioral проверки, не повтор полного suite.

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -u scripts/train_vertical_kinematic_reward.py --smoke --output runs/muscle_kinematic/speed50_smoke`
  — exit0,128decisions/1accepted,KL0,0001214613,ratio error5,33e−15;
  initialM3,164760509147696/8из32 ровно совпала с MKE1.
  Основной MKR1 стартует с нуля, smoke не продолжается.

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -u scripts/train_vertical_kinematic_reward.py`
  — exit0,success229376,32/32 twice196608/229376,best=last229376.
  Final train24/24,validation8/8,test8/8,sampled test128/128,transfer40/40,
  failures0,final_evaluation_complete=true.4480 accepted updates,KL rejects0,
  maxKL0,01138. Полный native start policy SHA совпал с MKE1.
- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-mpl taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/report_vertical_kinematic_servo.py --run runs/muscle_kinematic/speed50`
  — exit0,learning/train/test PNG/SVG и comparison.json; train graph просмотрен.
- `... .venv/bin/python3 scripts/audit_vertical_kinematic_servo.py --run runs/muscle_kinematic/speed50`
  — exit0,strict120/120 mean replays совпали, independent RMSE/source identity/
  best selection/monitor/stop passed.
- `... .venv/bin/python3 scripts/probe_vertical_kinematic_servo.py --controller runs/muscle_kinematic/speed50/best.zip`
  — exit0,local dev q*±5мм16/16,q1,664мм/v6,916мм/с,failures0,
  frozen policy SHA неизменен.
- `... .venv/bin/python3 scripts/report_vertical_kinematic_reward.py`
  — exit0,сравнительные PNG/SVG просмотрены; common_counter_comparison.json
  содержит M10,M50,q/v RMSE и passes на одинаковых счётчиках. Последний229376:
  controlM10=0,52571/25из32,variantM10=0,07405/32из32.
- `... .venv/bin/python3 -m pytest -q tests/test_vertical_kinematic_skills.py`
  — **5 passed**,4,28с после adapter revision1.2: третий реальный lower format
  reward50, exact4×5мс/frozen policies и next PPO/D resume. Native KSC1 ещё
  не запускался; D QA fixture mocked, не объявляется проверенным native D.

- `env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/audit_kinematic_servo_bridge.py`
  — exit0,actual frozen CALM adapter40/40,4800boundary physical states и raw
  histories совпали с отдельным lower; policy SHA неизменен.0PPO/0D updates.
  KSC1 v1.2 подготовлен, native обучение навыков не запускалось.

## Native CALM над frozen q/v lower — 2026-12-15

[Протокол SKILL-KINEMATIC-CALM-01 v1.2](kinematic-skills-calm-protocol.md),
[отчёт и графики](kinematic-skills-calm-results.md). Запуск после всех lower gates;
без изменения зарегистрированных исходников/протокола и без дополнительных
вариантов награды, сети или расписания внутри исследования.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -u scripts/train_vertical_kinematic_skills.py \
  > runs/kinematic_skills_calm_main.log 2>&1
```

**Exit0, motor_plateau139264**,557056 lower decisions,1411,11с до остановки PPO
с регулярными controls; затем завершены все финальные mean/sampled оценки.
D1912/PPO9680 accepted/24 KL rejected, source/lower SHA unchanged.
Best98304:train4/24,validation0/8,test2/8; sampled dev0/128,test32/128.
Last139264 имеет те же pass counts; failures0 на всех финальных панелях.
`final_evaluation_complete=true`. Это не освоенный репертуар навыков.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/report_vertical_kinematic_skills.py \
  > runs/kinematic_skills_calm_report.log 2>&1
```

**Exit0:** независимо пересчитаны80 mean q/v RMSE/M, best selection совпал
с evaluation history. Проверены8 source hashes и protocol snapshot.
PNG/SVG learning/validation/test, PNG raw D reward/critic EV, `report.json`.
Validation plot просмотрен: общий стартовый рывок и большое положительное
смещение; best/last близки. Для D plot используются raw physical rewards,
не PPO buffer `reward_mean`, содержащий timeout value bootstrap.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/audit_vertical_kinematic_skills.py \
  > runs/kinematic_skills_calm_audit.log 2>&1
```

**Exit0:**16 exact native validation replays best/last;1920 external
state+code decisions в точности совпали с полным actor. Policy/D/lower
weights unchanged; monitor/stage/plateau replay совпал. Без обучения проверены
грубые native/actual history пары при одном reference/code: best860пар,
native reward выше99,884%,margin0,2892;last859пар,99,767%,margin0,3178.
Это posthoc physical QA, не доказательство ранжирования близких действий.

`python3 -m py_compile` двух новых postprocessing scripts и scoped
`git diff --check` прошли. Новых изменений физики, timing, observations,
reward или checkpoint contract в этом запуске нет; ранее зарегистрированные
5 behavioral tests не запускались повторно. Full suite заново не заявляется.
Все процессы обучения, финальной оценки, построения графиков и audit завершены.
Weights, datasets и generated rollouts остаются ignored.

## Диагностика команд CALM на удержании — 2026-12-15

[План до проб, результаты и ограничения](kinematic-skills-hold-debug.md).
Новых PPO studies/updates нет; source-pinned KSC1 и lower не менялись.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -u scripts/debug_kinematic_skill_holds.py \
  > runs/kinematic_skills_hold_debug.log 2>&1
```

**Exit0,40/40 diagnostic episodes complete**,5 holds×starts0/90×4 variants.
10 exact replays исходных saved hold traces. Проверены4800 action↔SI
roundtrips и lower observation `(target−actual)/scale`; identical initial
observations/physical states для каждого варианта. Learned4/10,
только proxy q*10/10,только v*=0 4/10,proxy q*/v*10/10.
Macro q/v RMSEмм/мм_с:12,213/17,520;0,476/0,837;12,214/17,483;0,618/1,017.
Новые варианты — явная диагностическая подмена, не обученные политики;
baseline counters не менялись. Source checkpoint SHA и lower/E/actor/D
parameter SHA неизменны. Пять codes различимы; code-swap в одинаковых
состояниях меняет q*/v*, но не восстанавливает правильные цели.
PNG/SVG commands/proxy plot просмотрен; SI traces/matrices в ignored results.json.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/score_kinematic_hold_reward.py \
  > runs/kinematic_skills_hold_reward.log 2>&1
```

**Exit0**,5×201 synthetic stationary q/v histories,тот же frozen best D,
weights unchanged. Это не physical rollout и не PPO gradient.
Показаны dead reward0 для hold−18/actual+10,9мм и ненулевой правильный
наклон для hold−9; PNG график просмотрен. Формула wrong-reference filter
в исходнике не менялась: для v=0 его MSE>.05 означает |Δq|>15,81мм.

`.venv/bin/python3 -m py_compile scripts/debug_kinematic_skill_holds.py scripts/score_kinematic_hold_reward.py`
и scoped `git diff --check` прошли. Новых изменений dynamics/timing/observation/
reward/serialization нет; полный pytest повторно не запускался. Все diagnostic
процессы завершены, исходные модели и зарегистрированные протоколы сохранены.

## Прямая q/v награда среднему уровню — 2026-12-15

[SKILL-KINEMATIC-DIRECT-01 v1.0](kinematic-skills-direct-protocol.md),
[итог и сравнительные графики](kinematic-skills-direct-results.md).
Только motor reward D→прямая квадратичная q/v reward; новый strict schema,
исторические KSC1 и MKR1 сохранены. Ниже фактически выполненные проверки.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q tests/test_vertical_kinematic_skills_direct.py \
  > runs/kinematic_skills_direct_unit.log 2>&1
```

**2 passed, 7,46с.** Проверены совпадение fresh weights/optimizers,
physics/observations при одинаковых командах, новая reward независимо от D,
следующий настоящий PPO rollout/update и observer Adam update после strict
reload, отказ KSC1 loader от нового schema. Bootstrap QA в unit fixture
mocked; native качество D проверяется отдельно.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q > runs/kinematic_skills_direct_pytest.log 2>&1
```

**406 passed, 1 failed, 1 skipped, 8 warnings, 593,53с.** Единственный failure:
`tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`,
`PermissionError` создания UDP socket внутри sandbox. Отдельная проверка
на CPU13 в sandbox воспроизвела то же ограничение
(`runs/kinematic_skills_direct_udp_sandbox.log`). Повтор вне sandbox:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > runs/kinematic_skills_direct_udp.log 2>&1
```

**1 passed, 0,24с.** Все 407 непропущенных сценариев покрыты с учётом
изолированного повтора; единого full pass вне sandbox не заявляем.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/audit_kinematic_skills_initial.py \
  > runs/kinematic_skills_direct_initial.log 2>&1
```

**Exit0.** Native fresh policy/D/optimizers/Torch RNG совпали с KSC1;
8 initial validation traces равны сохранённым KSC1, 16 одинаковых middle
команд дали побитно равные physical state/history/obs, формула новой reward
пересчитана отдельно. Lower unchanged. `direct1/initial_match.json`.
Fresh policy SHA `48140b607d7962168ecab8d8c2a18a73bb33918f6498553d168711a73757f247`;
fresh D SHA `208467d2afba7020bda6229bb60cf4100f1140c31cf6107be73a676cdeb8dd3d`.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -u scripts/train_vertical_kinematic_skills_direct.py \
  > runs/kinematic_skills_direct_main.log 2>&1
```

**Exit0, final_evaluation_complete=true.** 204800 middle/819200 lower решений,
15375 accepted PPO/12 rejected KL, 2232 D updates. Stop `success` означает
дважды dev8/8; полного train-успеха или его plateau не установлено.
Best188416:train0/24,dev7/8,test0/8; last204800:train0/24,dev8/8,test0/8.
Best noisy dev106/128,test32/128; last109/128 и8/128. Physical failures0.
Нижний неизменен. Сохранены обе финальные панели и отдельная неизменённая
копия первого validation8/8 checkpoint196608 с metadata; она не выбиралась
по test и отдельно на test не оценивалась.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/report_vertical_kinematic_skills.py \
  --run runs/kinematic_skills/direct1 > runs/kinematic_skills_direct_report.log 2>&1
```

**Exit0.** Независимо пересчитаны80 mean-метрик, best selection совпал с
историей controls, проверены11 source hashes и protocol snapshot.
PNG/SVG validation/test и learning, PNG training signals, `report.json`.
Test plot просмотрен: начальный уход вниз и отрицательное смещение положений,
форма скорости после старта ближе к эталону; best/last почти совпадают.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/audit_vertical_kinematic_skills.py \
  --run runs/kinematic_skills/direct1 > runs/kinematic_skills_direct_audit.log 2>&1
```

**Exit0.** 16 exact native validation replays best/last, 1920 state+external
code решений равны полной policy; policy/E/D/lower неизменны. Monitor,
стадии и stop воспроизведены. Read-only D coarse QA:44/43 пар, native win100%,
margin0,1168/0,1215; это не ранжирование близких ошибок и не motor reward.
Общий audit helper выбирает runtime по schema; source-pinned learning core
и historical KSC1 не менялись.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/compare_kinematic_skill_rewards.py \
  > runs/kinematic_skills_direct_comparison.log 2>&1
```

**Exit0.** Common-counter и final best/last таблицы, raw direct reward из
q/v traces, таблица hold-команд; `reward_comparison.json`, PNG/SVG кривых,
PNG траекторий. Оба сравнительных графика просмотрены. На общем139264 dev M
6,65994→0,42110. Best train M лучше, test хуже; полного репертуара нет.
PPO buffer `reward_mean` содержит timeout bootstrap, raw tracking reward
считается отдельно. Все процессы завершены; generated данные и веса ignored.

Финальный `.venv/bin/python3 -m py_compile` нового runtime/runner, initial
аудита, общего native audit, сравнения и двух новых behavioral tests прошёл.
Scoped `git diff --check` прошёл; у новых файлов отдельно проверены trailing
whitespace и существование локальных ссылок отчёта. Повторно сверены8/11
зарегистрированных source SHA для KSC1/direct1 и zip SHA обоих best/last:
все совпали. После завершения обучения learning core не редактировался;
повтор полного pytest после одних doc/postprocessing изменений не выполнялся.

## Продолжение среднего уровня с train+validation — 2026-12-15

[SKILL-KINEMATIC-DIRECT-01 v1.1](kinematic-skills-full-bank-protocol.md),
[журнал](kinematic-skills-full-bank-results.md). Parent — last204800 v1.0;
меняется область мониторинга/selection/success/plateau, не моторное обучение.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q tests/test_vertical_kinematic_skills_full_bank.py \
  > runs/kinematic_skills_full_bank_unit.log 2>&1
```

**2 passed, 4,15с.** Dev8/8 при train0/24 не даёт false success;
равный вес каждого случая32; нужные success confirmations. Миграция monitor
сохраняет phase/phase_start/events и архивирует старую study. Следующий
PPO rollout/update и настоящий D Adam update совпали после strict reload;
старый loader отвергает новый schema. Unit bootstrap D QA mocked.
Первый unit запуск выявил неполную mock-метку `pairs`; fixture исправлена,
runtime не менялся по этой причине.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/audit_kinematic_skills_full_bank_initial.py \
  > runs/kinematic_skills_full_bank_initial.log 2>&1
```

**Exit0.** Native32 train/dev traces в точности равны parent final traces.
На disposable копиях parent и migrated schema побитно совпали следующий
1024-step rollout, E/actor/critic/D weights после настоящих PPO/D updates,
физическое состояние, observations/actions/rewards/returns/advantages/log_probs/V.
После update205824 accepted15455/rejected12/D2240; bootstrap повторно не запускался.
Эти диагностические updates не переносятся в основную линию. Lower/parent
weights unchanged,11 historical source SHA и parent zip SHA совпали.
Initial M32=2,645519829719795; monitor post_probe/start147456, stale0/confirmations0.
`runs/kinematic_skills/fullbank_preflight/audit.json`.

Полный прогон перед native продолжением:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q > runs/kinematic_skills_full_bank_pytest.log 2>&1
```

**408 passed,1 failed,1 skipped,8 warnings,565,54с.** Единственный failure —
тот же `tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`,
UDP socket `PermissionError` sandbox. Изолированный повтор вне sandbox:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > runs/kinematic_skills_full_bank_udp.log 2>&1
```

**1 passed,0,24с.** Все409 непропущенных сценариев покрыты с учётом повтора;
единого full pass вне sandbox не заявляем. Основное обучение запущено
последовательно после pytest.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -u scripts/train_vertical_kinematic_skills_full_bank.py \
  > runs/kinematic_skills_full_bank_main.log 2>&1
```

Native PPO завершён по **motor_plateau237568**, не по бюджету и не по dev success.
Добавлено32768 middle/131072 lower решений,2560 accepted PPO/0 новых rejected;
D+256→2488. Все прежние counters и probe history сохранены. Четыре полных
controls не улучшили anchor на2%; stale4/confirmations0. Best initial204800
M32=2,645519829719795, last2,9031033404480207. Train0/24 у обоих;
validation8/8→7/8. Новый training+controls395,79с, cumulative2404,92с.
Final mean/noisy панели ещё выполняются; postprocessing будет указан отдельно.

Native runner **exit0, final_evaluation_complete=true**. Best204800 полностью
повторил parent final mean/noisy панели, включая traces. Last237568:
train0/24,M3,745667,q/v9,736мм/13,613мм/с;validation7/8,M0,375411;
test0/8,M3,273173,q/v10,484мм/12,813мм/с. Sampled dev100/128,test0/128.
Physical failures0 во всех панелях. Учебный репертуар не освоен.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/report_vertical_kinematic_skills.py \
  --run runs/kinematic_skills/fullbank1 > runs/kinematic_skills_full_bank_report.log 2>&1
```

**Exit0.** 80 mean q/v/M metrics пересчитаны независимо из traces,
best selection совпал с controls;14 source SHA и protocol snapshot сохранены.
Построены learning, validation/test trajectories и training signals.
Общий report helper теперь обозначает фактический scope/total, не dev8
по умолчанию для train+dev32. Training runtime не менялся.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/audit_vertical_kinematic_skills.py \
  --run runs/kinematic_skills/fullbank1 > runs/kinematic_skills_full_bank_audit.log 2>&1
```

**Exit0.** 16 exact validation replays best/last,1920 external state+code
решений в точности равны полной policy. Policy/E/D/lower неизменны после
read-only replay; frozen lower unchanged во время обучения. Monitor со
scope migration и четыре controls воспроизведены, остановка/phase history
совпали. Observer D coarse QA:best43/last75 пар, native win100%,
margin0,12149/0,07556. Это не ранжирование близких ошибок и не motor reward.
Общий audit helper поддерживает full-bank schema и исходный monitor
из protocol.parent, не переигрывает continuation как fresh discovery.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/compare_kinematic_skills_full_bank.py \
  > runs/kinematic_skills_full_bank_comparison.log 2>&1
```

**Exit0.** Общая M32, отдельные train/dev curves/pass, таблицы по семействам,
q*/v* на удержаниях и train parent/last trajectories против эталона.
На первом просмотре обнаружено, что график сравнивал parent с identical best;
подпись/выбор сравнения исправлены на parent против last, данные обучения
не менялись, postprocessing повторён. Финальные графики просмотрены.
Все процессы обучения, final evaluation и postprocessing завершены.

Финальный `.venv/bin/python3 -m py_compile` нового runtime/runner, preflight,
общих report/audit, сравнения и новых tests прошёл; scoped `git diff --check`
прошёл. У новых файлов отдельно проверены trailing whitespace и локальные
ссылки отчёта. Повторно совпали8/11/14 source SHA, protocol snapshots и
best/last zip SHA для calm1/direct1/fullbank1; parent zip неизменен.
После полного pytest learning core и зарегистрированный протокол не менялись;
повтор полного suite после одних doc/postprocessing изменений не выполнялся.

## Декодирование кинематического кода — 2026-12-15

[KINEMATIC-CODE-DECODE-01 v1.0](kinematic-code-decoding-protocol.md),
[результаты и графики](kinematic-code-decoding-results.md). Frozen E best204800
и last237568,0 motor/0 D updates. Это supervised readout, не новый PPO.
Рабочие dynamics/timing/observation/reward/serialization не менялись;
полный pytest повторно не запускался.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q tests/test_kinematic_code_probe.py \
  > runs/kinematic_code_probe_unit.log 2>&1
```

**1 passed,1,40с.** Конкретная защита временного смещения labels:
reference перед командой, targets0/20/60мс (frame/frame+1/frame+3),
текущий q/v в raw-window и непересекающиеся целые clips между splits.
Проверены единицы M/RMSE и positive-control interpolation на линейной траектории.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -u scripts/study_kinematic_code_decode.py \
  > runs/kinematic_code_decode_main.log 2>&1
```

**Exit0, все5 head fits завершены.** 43008 supervised updates,109,87с суммарно
fitting/controls/reload; native загрузка/подготовка/запись/plots дополнительно.
Best E raw8192/plateau(best512),normalized13568/plateau(best13568);
last E raw8192/plateau(best512),normalized12288/plateau(best11520);
raw42 MLP768/success. Controller counters и source ZIP/metadata unchanged.

На4200 reference кадров каждого E production encode(obs60) в точности равен
encoder(raw42). Label t+20 в80 прежних mean motor episodes best/last в
точности совпал с saved q_ref/v_ref в конце интервала. Все5 сохранённых
MLP после reload дали побитно те же train/dev/test predictions.
Результаты best-E normalized:train q/v0,129мм/0,281мм/с на текущем кадре,
dev1,457/0,785,test1,142/0,923; stringent three-horizon gate12/12,0/4,3/4.
Это точность цели, не физического исполнения. Исходные E/actor/critic/D/lower
заморожены; исходные checkpoints и counters сохранены.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/audit_kinematic_code_decode.py \
  > runs/kinematic_code_decode_audit.log 2>&1
```

**Exit0.** Независимо пересчитаны220 clip metrics,660 clip/horizon pairs:
q/v RMSE/M,pass counts и aggregate. Linear fits воспроизведены побитно,
коэффициенты сохранены. На первом replay raw42 linear control audit не
учёл float64 cast исходного fitting и получил расхождение≈1e−8SI. Исправлен
только cast в audit, не learning source/weights/labels; повтор exact.
Все3 зарегистрированных diagnostic source SHA и origin ZIP/metadata/source
contracts совпали. Source copies архивированы по совпавшим до-run SHA;
protocol snapshot сохранён. Generated artifacts ignored.

На общих4096 updates, одинаковом LR3e−4/batches/initial weights M raw→norm:
best0,674439→0,049123(13,7×),last0,758227→0,058427(13,0×). Финальные
разные длительности не использованы как строго matched causal comparison.
Построены readout_comparison,learning,decoded_trajectories PNG; все просмотрены.
Видны точные train движения и остаточные смещения на dev/test удержаниях.
Польза нормировки для PPO в этом опыте не проверялась.

Финальный `py_compile` diagnostic module/runner/audit/test и scoped
`git diff --check` прошли. Новые файлы отдельно проверены на trailing
whitespace и существование локальных ссылок отчёта. Все3 diagnostic source
SHA/protocol snapshot/origin ZIP+metadata совпали; повторно сохранены8/11/14
historical source SHA calm1/direct1/fullbank1. Два generated примера(.pt/.npz)
проверены `git check-ignore`, оба ignored. Сохранён manifest35 артефактов,
включая5 heads. Python3.12.16/NumPy2.5.4/Torch2.15.0+cpu — текущая локальная
среда; environment.json честно помечен recorded_after_run. Torch threads1
зафиксирован до fitting в protocol.json. После training source не менялся;
исправление dtype касалось только отдельного read-only audit.

## 16 декабря 2026 — KS-REWARD-AUDIT-01 v1.0

[Протокол](kinematic-skills-reward-audit-protocol.md),
[результат](kinematic-skills-reward-audit-results.md).
Production dynamics/timing/observation/reward/serialization не изменялись;
добавлены отдельные диагностические module/runner/verifier и одна regression.

```bash
.venv/bin/python3 -m pytest -q tests/test_kinematic_reward_audit.py
.venv/bin/python3 -m py_compile src/myo/kinematic_reward_audit.py \
  scripts/audit_kinematic_skills_reward.py scripts/resume_kinematic_reward_audit_native.py \
  scripts/analyze_kinematic_skills_reward.py tests/test_kinematic_reward_audit.py
```

**1passed (финальный повтор0,07с), py_compile exit0.** Regression проверяет
finite-return/GAE decomposition и timeout bootstrap без утечки reset-эпизода.
Full suite не запускалась: production code не менялся. Проверки нативного
исполнения и настоящего обновления выполнены отдельно ниже.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/audit_kinematic_skills_reward.py > /tmp/ksra01.log 2>&1
```

Frozen stage:324 paired episodes/19440 middle steps,36 native mean trace
segments exact,72 stochastic first-action probes. На native-copy stage
independent timeout assert поймал1 float32 ULP (1,907e−6): NumPy2 weak
scalar promotion в verifier округлял gamma*V перед сложением, native Torch
округляет после double сложения. До optimizer update выполнение остановлено.
Сохранены runner_first_attempt.py и его до-run SHA; изменён только audit
cast. Frozen traces сохранены, production не правился.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/resume_kinematic_reward_audit_native.py > /tmp/ksra01-native.log 2>&1
```

**Exit0, successful native phase30,92с** (не время всех frozen probes).
Строгий reload best204800 с RNG/optimizers/value/counters;1024 native samples,
9 timeout bootstraps пересчитаны точно, GAE независимая float64 рекурсия
maxdiff2,327e−4 при std A34,57 (atol2e−4/rtol2e−5 passed).
80 accepted motor minibatches/0 rejected, max KL0,010089, ratio drift2,73e−12.
Инструментированная копия без Dfit и unmodified native learn(1024)+8Dfit
дали точный policy SHA `642cb54e303476d47c2ba70d9c98457cd47226393326300219e5f77629d65826`
и buffer. Повторный native control — проверка того же шага, не дополнительное
обучение основного checkpoint. Все origin ZIP и frozen lower weights сохранены.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/analyze_kinematic_skills_reward.py > /tmp/ksra01-analysis.log 2>&1
```

**Exit0.** Независимые reward/physical M/648 GAE checks. Первый verifier
требовал bitwise reward equality и поймал2,22e−16 от vectorized arithmetic;
установлен tolerance1e−12, motor source/data не менялись. Пересчитаны
парные CI и изменения настоящего PPO. Четыре PNG построены и просмотрены:
reward_credit,hold_reward,local_credit,native_update. Награда различает
локальные физические улучшения; у best/last24/72 ±1мм сравнений имеют
инверсию ΔG/ΔA из-за V. Sampled8seeds подтвердили знак. Native122/1024 V>100
при r<=1/gamma.99; EV0,986 относится к bootstrapped targets, не real returns.
Это обнаруженная ошибка обучающего сигнала, не доказанная единственная
причина плато всего репертуара. Нормировка кода не вводилась.

Финальный integrity audit подтвердил8/11/14 исторических source hashes и
ZIP calm1/direct1/fullbank1; оба исследованных origin ZIP неизменны.
Сохранены final_integrity.json и manifest15 артефактов. Локальная среда:
Python3.12.16/NumPy2.5.4/Torch2.15.0+cpu/MuJoCo3.17.0/SB3 2.9.2;
environment snapshot честно recorded_after_run. Финальные scoped
`git diff --check`, whitespace новых файлов и `git check-ignore` NPZ/JSON
прошли. Никаких generated weights/data не добавлено в tracked files.

## 16 декабря2026 — KS-CODE-NORM-01 v1.0, подготовка

[Протокол](kinematic-skills-code-normalization-protocol.md). Новый strict
learned-code preprocessing/checkpoint contract, исторические runtime/runner
не менялись. Полная физика и motor reward прежние; сравнивается fixed
train-only standardization z8 перед actor/critic.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q tests/test_kinematic_code_norm.py > /tmp/kcn-unit.log 2>&1
```

**2passed,4,84с.** Initial mean/V сохранены; external code API совпал;
real tiny PPO после strict reload повторяет weights, buffer и physical state
в обеих ветках. Общий новый RMSprop — явный warm restart, не обычный resume.
QA mocked только для tiny fixture; native preflight выполняется отдельно.
`py_compile` новых runtime/runner/preflight/analysis —exit0.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q > /tmp/kcn-full-pytest.log 2>&1
```

Полный набор запущен; итог записывается после фактического завершения.

Full run завершён: **412passed/1failed/1skipped/8warnings,611,43с**.
Единственное падение — прежний UDP socket PermissionError sandbox,
`tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`.
Локальный loopback-only повтор вне sandbox:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > /tmp/kcn-udp.log 2>&1
```

**1passed,0,25с.** Все413 непропущенных сценариев покрыты с учётом этого
изолированного повтора; единого full pass вне sandbox не заявляем.
До запуска native preflight в новом runner уточнено хранение parent study:
используется отдельное normalization_parent_study, исходная ancestor_study
сохраняется. Это подготовка нового runner, не изменение старой истории.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/preflight_kinematic_code_normalization.py > /tmp/kcn-preflight.log 2>&1
```

Команда запущена после полного pytest; raw/standardized motor запуск
последовательно зависит от успешного exit0 native preflight.

Native preflight **exit0**: raw/standardized initial32-case M32 одинаковая
2,645519829719795, trace/command/V сохранены (max mean2,22e−16,
raw V3,41e−13). Train sigma0,29443…0,39258; processed mean≈0,std≈1.
Каждая ветка после strict reload побитно повторила следующий native1024
rollout/80 PPO updates и8 observer D updates, policy/D hash, physical state,
внешний code API. Source/normalizer contract сохранён в preflight checkpoint.
Эти discarded preflight updates не входят в новую моторную линию.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/train_kinematic_code_normalization.py --variant raw > /tmp/kcn-raw.log 2>&1
# После завершения raw, последовательно на том же CPU:
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/train_kinematic_code_normalization.py --variant standardized > /tmp/kcn-standardized.log 2>&1
```

Начат зарегистрированный main A/B; итог заполняется после остановки
и финальных физических панелей, не по preflight/smoke метрикам.

Основные raw и standardized запуски **exit0**, финальные mean/noisy панели
готовы. Оба motor_plateau237568 (+32768), по2560 accepted PPO/0 новых
rejected, +256D, LR backoff0. Raw last M32 2,9280295,standardized2,9007033
при общем initial2,6455198; best initial обеих, train0/24,test0/8,
sampled best test8/128. Нормировка не дала нового лучшего контроллера.
Training+controls432,64/444,44с; final evaluation отдельно.
Resolved config подтвердил affinity[12]/nice19/threads1. По содержимому
initial ZIP обеих веток проверено точное сохранение normalization_parent_study,
более ранней ancestor_study и num_timesteps/accepted/rejected/disc counters.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/analyze_kinematic_code_normalization.py > /tmp/kcn-analysis.log 2>&1
```

**Exit0.** Независимо пересчитаны160 final physical case metrics/pass,
32 native validation replays побитно совпали со stored traces. Mu/sigma
независимо восстановлены из parent E по2520 train references0…209,
NumPy population stats совпали с metadata до1e−14; dev/test не используются.
Strict loader проверил identity/source/normalizer buffers всех best/last;
origin ZIP/lower policy SHA неизменны. Построены и просмотрены learning,
holds,motions PNG. Last trajectories почти совпадают; initial best не улучшен.
Новые protocol/runner/runtime sources после main launch не менялись.
Результат не доказывает отсутствие пользы normalization при обучении с нуля.

Финальный integrity audit подтвердил17 source SHA каждой новой ветки,
все6 initial/best/last ZIP digests,8/11/14 исторических source hashes и
старые checkpoint digests calm1/direct1/fullbank1. Зафиксирован manifest85
артефактов и копии фактических logs; current environment записана после run
с явным recorded_after_run. Python3.12.16/NumPy2.5.4/Torch2.15.0+cpu/
MuJoCo3.17.0/SB3 2.9.2. Финальные py_compile, scoped git diff --check,
whitespace новых файлов и локальные ссылки отчёта прошли; generated ZIP/
comparison.json проверены git check-ignore. Исходные learning sources,
normalizer statistics и рабочие parent/lower checkpoints сохранены.

## KS-LAMBDA-01 v1.0: GAE lambda.95/1,16 декабря2026

Новые runtime/runner/протокол изолированы от source-pinned fullbank/KCN01;
изменяется только GAE lambda model+buffer, raw code/optimizer moments прежние.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q tests/test_kinematic_lambda.py > /tmp/kl-unit.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/preflight_kinematic_lambda.py > /tmp/kl-preflight.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q > /tmp/kl-full-pytest.log 2>&1
```

Unit **2passed,5,32с**. Первый preflight ошибся в helper fingerprint:
repr физических Python-объектов содержал адреса памяти. Сохранены первый log/
копии checkpoint в `preflight_initial_fingerprint_bug/`; исправлен только
read-only helper на рекурсивные поля/dataclasses, повтор полного preflight
**exit0**. Learning sources/физика не менялись. Initial32 cases каждой ветки
совпали с parent traces, M32=2,645519829719795. Исходные policy/D, RMSprop/
Adam, ValueHead, physical/FIFO/history/sampler и RNG fingerprints идентичны.
Первый1024 rollout идентичен по observations/actions/rewards/rawV/logp.
Независимая GAE: max abs error.0002327/.0005398 для lambda.95/1 при
atol3e−4/rtol2e−5; lambda1 telescoping max.0005393. У обеих веток strict
reload побитно повторяет следующий genuine1024/80PPO+8D update, optimizer
и buffer arrays/финальное физическое состояние. Preflight discarded.

Full suite: **414passed/1failed/1skipped,8warnings,713,62с**. Единственное
падение — старый UDP telemetry test с PermissionError socket в sandbox.
Отдельная краткая проверка с разрешённым local loopback (вне sandbox):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 13 nice -n 19 ionice -c 3 \
  .venv/bin/python3 -m pytest -q \
  tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation \
  > /tmp/kl-udp-test.log 2>&1
```

**1passed,0,39с**. Это полный sandbox run плюс изолированный repeat,
не единый успешный full run вне sandbox. Mainline запускается после этих
проверок, последовательно CPU12/Torch+BLAS1/nice19/idleIO.

Основное matched сравнение (последовательно, exit0):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/train_kinematic_lambda.py --variant lambda095 > /tmp/kl-lambda095.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/train_kinematic_lambda.py --variant lambda1 > /tmp/kl-lambda1.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-lambda-mpl \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/analyze_kinematic_lambda.py > /tmp/kl-analysis.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 \
  .venv/bin/python3 scripts/audit_kinematic_lambda_credit.py > /tmp/kl-credit.log 2>&1
```

Обе mainline **motor_plateau237568,+32768** новых middle решений, min32768,
четыре controls без2% прогресса; cap1048576 не достигнут. Last M32
2,903103/2,810077 против initial2,645520; best204800/212992. Train0/24,
mean test0/8 обеих. Noisy best test8/128/14/128. Полный репертуар не освоен.
По2560 новых принятых PPO/+256D,0 новых KL rollback/backoffs;
trainer elapsed511,71/533,46с без initial/final evaluation. Контроль last
policy/D hashes точь-в-точь как у исторического fullbank last237568.

Первый read-only analyzer прошёл все физические checks и сохранил comparison,
затем упал на старой plot label `raw`. Исправлен только plot key, log
сохранён как `analysis_initial_plot_key_bug.log`; повтор analyzer **exit0**.
Независимо пересчитаны160 final physical case metrics/pass;32 genuine
validation traces точь-в-точь совпали с сохранёнными. Графики learning,
holds,motions построены и просмотрены. Все обучающие sources неизменны
после main launch; readonly corrections не меняют checkpoint contracts.

Credit audit **exit0**:144 fork rollouts×60 плюс360 warmup steps=9000
physical middle intervals,0 новых optimizer updates. На трёх train holds,
start90/offset60,8 pairedseeds actual ΔGAE/ΔG знаки согласованы4/6 уλ.95,
6/6 уλ1 (условные средние, не независимые задачи/точное Q∞). На+18мм λ1
ΔG(+1мм)=+0,285381,ΔA1=+0,285095; тот же critic с A95 даёт−0,055910.
Terminal bootstrap difference−0,000286. При λ.95 ΔG+0,281338 иΔA95−0,083652.
Исправление локального сигнала не дало освоения train. Lower hash unchanged.

В успешном preflight выше учтено4 native rollout/update; с первой попыткой,
остановленной helper assertion, реально выполнены **8** discarded genuine
1024/80PPO+8D rounds и128 initial native cases. Они не входят в mainline
counters; logs/копии первой попытки сохранены. Это не скрытый resume/reset.

Финальный integrity check:34 registered current/snapshot source hash checks
(17/ветку),6 новых initial/best/last ZIP digests; старые calm1/direct1/fullbank1
source contracts и best/last ZIP digests неизменны. Parent zip SHA и
исторический control last policy/D совпали. В ignored runroot сохранены
resolved protocol/source snapshots, сравнение/credit, логи и manifest.

После отчёта выполнены `.venv/bin/python3 -m py_compile` для пяти новых
runtime/runner/analysis scripts; whitespace/local-link checks новых файлов,
scoped `git diff --check` для индексов и `git check-ignore` generated ZIP/
comparison/credit — passed. Фиксированный frozen lower ZIP SHA также
совпал. Финальный manifest90 артефактов и воспроизводимый ignored
`integrity_check.py` сохранены. Среда: Python3.12.16/NumPy2.5.4/
Torch2.15.0+cpu/MuJoCo3.17.0/SB3 2.9.2/Gymnasium1.4.0;
versions записаны после run с recorded_after_run. Повторных mainline
обновлений или изменения learning sources после остановки нет.

## 2026-12-16 — KEA01: исследование и закрепление действий

[Протокол](kinematic-skills-exploration-audit-protocol.md),
[численное уточнение v1.1](kinematic-skills-exploration-audit-protocol-v1.1.md),
[результат](kinematic-skills-exploration-audit-results.md).
Менялись только диагностическая запись/анализ и документация; dynamics,
timing, observations, learning reward, native PPO и checkpoint serialization
не менялись. Full pytest повторно не запускался; выполнены exact native
replay и независимые физические проверки, предусмотренные протоколом.

Фактические команды успешных replay, последовательно, на disposable copies:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/audit_kinematic_exploration.py --variant lambda095 > /tmp/kea-lambda095.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/audit_kinematic_exploration.py --variant lambda1 --revision 1.1 > /tmp/kea-lambda1.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-exploration-mpl taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/analyze_kinematic_exploration.py > /tmp/kea-analysis.log 2>&1
.venv/bin/python3 runs/kinematic_exploration_audit/KEA01/integrity_check.py
.venv/bin/python3 -m py_compile scripts/audit_kinematic_exploration.py scripts/analyze_kinematic_exploration.py
git diff --check -- README.md docs/status.md docs/experiment-history.md docs/validation.md
git check-ignore runs/kinematic_exploration_audit/KEA01/analysis.json runs/kinematic_exploration_audit/KEA01/lambda095/rollout_00.npz runs/kinematic_exploration_audit/KEA01/exploration.png
```

Обе ветки повторили все 32 native1024/80PPO+8D rounds до237568 без расхождений
в native update audit, first preflight и last policy/D hashes. У λ1 совпал
best212992. Исторический +8192 checkpoint λ095 отсутствует, его hash не
проверялся. 272 полных и 2 partial эпизода/ветку; все 272 initial observations
и идентификаторы/starts между ветками совпали. Sampled/paired mean gate:
19/272 против3/272 и20/272 против1/272. По24 эпизода с C50 improvement≥10%;
это не доказательство точного освоения движений. По6 final-mean witnesses
каждой ветки не прошли старый gate. 1096 q/v RMSE/C50/M10 наборов независимо
пересчитаны из traces; callback проверил raw reward, независимую GAE/timeout,
native action logp и8-step exact shadow physical replay. Mainline/lower
неизменны; integrity.json содержит45 source/snapshot/originalZIP checks,
64 native rounds,2 first/2 last/1 best проверку и lower digest.

Сохранён первый неудачный λ1 diagnostic run: 2 полных раунда (+2048 genuine
transitions/+160PPO/+16D), третий collected1024 без update. Причина — слишком
узкий independent float64 GAE vs native float32 tolerance:2/1024 элемента
вне3e−4/2e−5, максимальное абсолютное расхождение0,000684. После регистрации
v1.1 изменён только проверочный atol до2e−3; native обучение прежнее. Повтор
снова начал с original initial204800, не скрытый resume/reset. Первая попытка
и source/log сохранены в `lambda1_first_gae_tolerance/` и не входят в итоговую
выборку. Финальные replay заняли647,3/545,3 с, по одному процессу CPU12,
nice19/ionice idle/threads1. Read-only analysis сначала исправил NumPy int64
JSON serialization; успешный анализ затем повторён только для подписи графика.

Ignored root `runs/kinematic_exploration_audit/KEA01/` содержит protocol/source
snapshots,64 NPZ, episodes/examples/plots,logs,analysis/integrity/versions и
manifest. Python3.12.16/NumPy2.5.4/Torch2.15.0+cpu/MuJoCo3.17.0/
SB3 2.9.2/Gymnasium1.4.0/SciPy1.18.1/Matplotlib3.10.7; версии дополнительно
записаны после run. Оба графика траекторий и сводная диаграмма просмотрены.
Новые learning checkpoints, cloud tracking и дополнительные training seeds
не создавались. Диагностические updates не добавлены к mainline counters.

## 2026-12-16 — KS-SINGLE-01: обучение одного кинематического эталона

[Протокол v1.0](kinematic-skills-single-protocol.md),
[v1.1 empty wrong-QA](kinematic-skills-single-protocol-v1.1.md),
[итог](kinematic-skills-single-results.md). Новый отдельный single runtime,
исторические pinned источники не менялись. Основной опыт fresh, не resume
warm λ1. Все heavy действия последовательно CPU12/nice19/ionice idle/threads1.

Фактические команды:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_kinematic_single.py > /tmp/ks-single-test.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-single-mpl taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > /tmp/ks-single-pytest.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation > /tmp/ks-single-udp.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/train_kinematic_single.py --preflight --output runs/kinematic_single/KS01/preflight > /tmp/ks-single-preflight.log 2>&1
```

Новая single-index/bank/PPO/D resume regression1 passed(4,88с). Полный suite
v1.0:415 passed/1 skipped/1 failed(591,37с); единственная ошибка — запрещённое
sandbox создание AF_INET/SOCK_DGRAM в telemetry receiver. Отдельная команда
UDP выше выполнена require_escalated и прошла1 passed(0,24с); остальные
тесты повторно не запускались из-за одного socket restriction.

Native preflight v1.0: oracle frozen lower3/3, native-index bridge3; затем
bootstrap D показал0 eligible wrong-reference QA pairs, mean(empty)→NaN.
Это не motor failure: PPO updates ещё0, sampled transitions1024.
Остановлено SIGINT,exit130. Последний напечатанный D counter1536, реальное
число перед interrupt чуть выше и неизвестно. Старый directory переименован
в `runs/kinematic_single/KS01/preflight_v1.0_undefined_wrong_QA/`,log/source/
protocol сохранены; checkpoint не успел создаться. До повтора зарегистрирована
v1.1: пустой wrong QA=`not_applicable`, accuracy/margin=null; остальные
thresholds и inherited D loss не меняются. D — observer без motor reward.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_kinematic_single.py > /tmp/ks-single-test-v1.1.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/train_kinematic_single.py --preflight --output runs/kinematic_single/KS01/preflight > /tmp/ks-single-preflight-v1.1.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/train_kinematic_single.py > /tmp/ks-single-training.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-single-mpl taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/analyze_kinematic_single.py > /tmp/ks-single-analysis.log 2>&1
.venv/bin/python3 runs/kinematic_single/KS01/integrity_check.py
.venv/bin/python3 -m py_compile src/myo/vertical_kinematic_single.py scripts/train_kinematic_single.py scripts/analyze_kinematic_single.py tests/test_kinematic_single.py
```

После локального v1.1 readiness fix regression с empty-QA case1 passed(4,27с),
точный native preflight passed. Общий suite повторно не запускался: physical
runtime/reward не менялись; применена зарегистрированная проверка изменённого
QA/single serialization и реального next-update. Preflight oracle0/45/90:
3/3,qRMSE1,002мм/v2,346мм_с. У single env и исходной среды при clip7 совпали
obs/state/reward на трёх native starts и одинаковых командах. Checkpoint2048
содержит80 PPO; следующий1024 дал160 накопленно/D336. Restored copy без
recording повторила block1024 с recording: observations/actions/rewards/
GAE/returns/policy/D/physical state точно совпали. Preflight:3072 уникальных
transitions плюс1024 повторения; это не основной motor experience.

Main первые3072 audit fields совпали с preflight. На16384/24576 mean2/2→
`success`,обучение остановлено24576,до consolidation. Best16384:
M10=0,35277,qRMSE2,031мм/v6,819мм_с;initial M10=1,97522. Last M10=0,39295.
Дополнительный start45 passed обеих policies. При training noise k1 обе0/32,
vRMSE28,471/25,582мм_с; это mean memorization success, не noisy precision.
Main1783 acceptedPPO/2 partial KL rollback,D504,whole-rollout backoff0,
raw rollout V>100 count0. Training+controls246,03с;final panels после stop
отдельно. Lower неизменен; никаких parent counters/ZIP не переписано.

Independent analysis пересчитал70 наборов q/v/M10/C50/raw reward/gate и
четыре strict native mean replays; все passed. Графики trajectories/learning
просмотрены: форма движения есть, смещение и стартовый рывок остаются.
Integrity:39 source/snapshot/originalZIP checks, в том числе6 старых λ ZIP,
frozen lower SHA;24 genuine rollout NPZ и совпавший main3072/preflight.
Документы/локальные ссылки/whitespace, py_compile и scoped git diff --check
проверены; generated checkpoints/traces/plots ignored. Logs/source snapshots,
resolved protocol/actual versions,integrity/manifest в ignored KS01 root.
Python3.12.16/NumPy2.5.4/Torch2.15.0+cpu/MuJoCo3.17.0/SB3 2.9.2/
Gymnasium1.4.0/SciPy1.18.1/Matplotlib3.10.7; versions дополнительно записаны
после run. Обобщение новых движений и причинный matched one-vs-many опыт
не выполнялись.

## KS-SINGLE-BURNIN-01 v1.0: чистый100мс прогрев

17 декабря2026. [Протокол](kinematic-skills-burnin-protocol.md),
[журнал](kinematic-skills-burnin-results.md). Новый отдельный runtime/runner,
старый source-pinned KS01 не менялся. До первого run зарегистрированы5
unscored решений,120 scored,continuous reference/native physics,bank1…215
одного clip7 и отдельные physical/scored counters. PPO/GAE и D не получают
самих prefix transitions; нет скрытого переноса delayed reward на prefix.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_kinematic_burnin.py > /tmp/kinematic-burnin-test.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/train_kinematic_burnin.py --preflight --output runs/kinematic_burnin/KB01/preflight > /tmp/kinematic-burnin-preflight.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > /tmp/kinematic-burnin-full-pytest.log 2>&1
```

Regression1 passed(7,07с); первая попытка теста сравнивала `repr` snapshot
и упала на разных адресах двух эквивалентных объектов, исправлен только
assertion на pickle полных snapshots. Проверены native continuity,FIFO,
истории,120 scored после5 prefix, отсутствие prefix в buffer/pending D,
auto-reset и exact fixture resume.

Native preflight oracle3/3,q1,022мм/v2,319мм_с; original clip7 сохраняется.
Exact checkpoint2048→next1024 с recording/без recording: policy,D,
observations/actions/rewards/values/advantages/returns/physical state совпали.
Счётчики после3072 scored:160 accepted PPO,D336,130 unscored/26 эпизодов.
Lower неизменен. Logger учитывает, что auto-reset прогрева меняет cached
policy distribution; mean/std повторно вычисляются из старого obs без sampling.

Full suite:416 passed/1 skipped, единственный failure —
`tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`,
`socket(AF_INET, SOCK_DGRAM)` запрещён sandbox;667,71с. Отдельный повтор с
локальным socket вне sandbox прошёл1 passed(0,29с), без изменения кода:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation > /tmp/kinematic-burnin-udp-pytest.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/train_kinematic_burnin.py > /tmp/kinematic-burnin-training.log 2>&1
```

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-burnin-mpl taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/analyze_kinematic_burnin.py > /tmp/kinematic-burnin-analysis.log 2>&1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 runs/kinematic_burnin/KB01/integrity_check.py
.venv/bin/python3 -m py_compile src/myo/vertical_kinematic_burnin.py scripts/train_kinematic_burnin.py scripts/analyze_kinematic_burnin.py tests/test_kinematic_burnin.py
```

Main success24576 scored,1025 warmup/205эпизодов,всего25601 физических решений.
Best16384 mean2/2,q1,895мм/v4,403мм_с,M10=0,20196;last2/2,q3,054/v5,958,M0,37676.
Extra45 обе1/1; sampled k1 обе0/32,без физических срывов. Best/last loaded
strictly,финальные панели завершены. Initial policy SHA точно равен fresh
initial KS01. Старый best с новым прогревом:M0,22834 на основных0/90;
новая best лучше на11,55%. Исторические0,35277 нельзя напрямую сравнивать
с новой cropped оценкой. Start0 при100мс всё ещё v54,548 вместо1,356мм_с:
pure burn-in не устранил рывок. Все полные trajectories показаны вместе с prefix.

Main1817 acceptedPPO/1 partial KL rollback,max acceptedKL0,02940935,
whole-rollout LR-backoff0,rawV>100 count0,D568,lower unchanged. Остановка
ещё в discovery LR3e−4/k1,training+controls287,47с CPU12/nice19/threads1;
финальные sampled панели после stop. Source/config/protocol сохранены до learning.

Независимый final анализ:70 физических reward/metric/gate checks,4 exact
native replays с prefix; все24576 rollout rows имеют episode_step6…125.
Raw cost rewards пересчитаны; сравнение с native buffer отдельно учитывает
унаследованный SB3 timeout bootstrap `gamma*V(terminal_observation)` после
callback. Terminal observation принадлежит старому эпизоду; новое warmed
reset не входит в эту GAE. Прежняя best физически точно повторила первые120
кадров старого evaluation и продолжилась ещё5. Main первые3072 audit точно
совпали с preflight. Integrity85 source/snapshot/checkpoint checks,все205
уникальных prefix/1025 warmup шагов,8 historical source/ZIP hashes unchanged.
Plots просмотрены;стартовый рывок/сжатая амплитуда и ухудшение last видны.
Generated ZIP/NPZ/PNG/data остаются ignored;локальные links/whitespace/py_compile
проверены,новых optimizer/reward/бюджетов/порогов в ходе run не вводилось.

## KS-FIXED-CYCLE-01 v1.0 — 17 декабря 2026

Один неизменный native M, автономная conditional LS D-награда, без внешней
фазы/часов. Исторические rolling KS01/KB01 runtimes и протоколы сохранены.

Выполнены:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_kinematic_fixed_cycle.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/train_kinematic_fixed_cycle.py --preflight --output runs/kinematic_fixed_cycle/KF01/preflight
.venv/bin/python3 -m py_compile src/myo/vertical_kinematic_fixed_cycle.py scripts/train_kinematic_fixed_cycle.py scripts/analyze_kinematic_fixed_cycle.py tests/test_kinematic_fixed_cycle.py
```

Scoped regression2 passed (до начала native preflight). Предварительные две
ошибки самой fixture исправлены до runs: старая observation не позволяла
late native reset; сравнение полных runtime snapshots учитывало разное число
reset, вместо physical/FIFO/history. Native preflight:oracle4/4,q0,257мм/v0,777мм_с,
period ratio0,996…1,005;3 exact physical bridge cases,160 PPO updates,D144,
exact next1024 PPO+D включая distributions logger без влияния на RNG.
Для immutable raw M устранено предупреждение writable NumPy при передаче D.

Preflight не устанавливает освоение навыка. Итоги main,final independent
analysis и полной regression suite записаны ниже.

Main и независимый анализ завершены:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/train_kinematic_fixed_cycle.py
MPLCONFIGDIR=/tmp/myo-mpl-cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/analyze_kinematic_fixed_cycle.py
```

Stop motor_plateau139264,5805 warmup/1161эпизод,145069 физических решений.
Все18 controls (initial включён)0/2,best=initial0,last M2,92911/q10,756мм/v11,024мм_с.
Final mean/extra/sampledbest и last:0/2,0/2,0/32;физических срывов нет.
9886 acceptedPPO,20 partial KL,maxKL0,02995692,whole-rollout LR-backoff0,
D1208,rawV>100 count0.1679,87с training+regular controls,CPU12/nice19/threads1.

Analysis:72 independent metric/reward/gate cases,4 exact final native replays,
constant M во всех139264 scored inputs и constant z при фиксированных весах,
5805 unique warmup rows,40 source/snapshot checks,6 historical ZIP/source checks.
Прежние checkpoints/sources и lower unchanged. Ранее independent period check
был слишком строг к float32 константам: при почти стоячем движении разница
периода8,8e−7 (relative1,5e−8). Для независимого пересчёта установлена tolerance
rtol5e−7/atol1e−8; reward/acceptance/runtime и результаты run не менялись.

Read-only reward probe зарегистрирован до выполнения:trained final D native
real reward0,809174,settled center hold0,812162,minimum hold0,811054,
maximum hold0,781745;holds externally fail. Actual last mean D reward0,727143.
Награда почти не штрафует исчезновение цикла;это не доказывает единственную
причину всего провала PPO. Никаких дополнительных training updates в анализе.
PNG trajectory/phase portrait/learning просмотрены;23 local links и
`git diff --check` прошли. Все generated ZIP/NPZ/PNG/data ignored.


Полный набор и изолированный повтор завершены:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation
```

Full suite:418 passed,1 skipped,1 failed,8 warnings,831,93с.
Единственный failure — `PermissionError: [Errno1] Operation not permitted`
на `socket(AF_INET,SOCK_DGRAM)` в `test_command_receiver...`; sandbox запрещает
создание сетевых сокетов. Этот же тест отдельно вне sandbox с разрешением
локального socket:1 passed. Новые fixed-cycle tests прошли внутри полного
набора. Логи:`runs/kinematic_fixed_cycle/KF01/pytest.log`,`pytest_udp.log`.
Финальные py_compile,локальные links и whitespace checks прошли.

## KF-D-AUDIT-01 v1.0 — 17 декабря 2026

D-only исследование;production mechanics,observations,reward mapping,
serialization и старые source-pinned runtimes не менялись. PPO updates0.
До fitting зарегистрирован [протокол](fixed-cycle-discriminator-audit-protocol.md),
сохранены resolved config/source snapshots/parent SHA и Adam moments.

Выполнены:

```bash
MPLCONFIGDIR=/tmp/myo-mpl-cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 scripts/audit_fixed_cycle_discriminator.py
MPLCONFIGDIR=/tmp/myo-mpl-cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 scripts/plot_fixed_cycle_discriminator_audit.py
MPLCONFIGDIR=/tmp/myo-mpl-cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 runs/kinematic_fixed_cycle/KD01/verify_checkpoints.py
.venv/bin/python3 -m py_compile scripts/audit_fixed_cycle_discriminator.py scripts/plot_fixed_cycle_discriminator_audit.py
```

Loss и один Adam update исходной формулы **точно** совпали на двух копиях,
включая optimizer moments.7157 доступных replay histories независимо
восстановлены из raw q/v NPZ и совпали точно;physical hold episodes из двух
native starts прошли без failure.44 reward panel means пересчитаны из raw
D scores;88 best/last score panels точно воспроизведены после reload.
Parent ZIP,исходный D,E/actor/critic/lower и source hashes не изменились.
Readiness counterexample D=0,01 даёт positive100% иreward0,754975.

Факторный план выполнен:A4096/B4096/C1024/D4096 новых D-only updates;
срез1024 общий,дальнейшие best/last и stop reasons разделены. A/B/D остановлены
по diagnostic budget,C по фиксированному data plateau. Fit wall149,21с,
CPU12/nice19/threads1. Не объявляем budget plateau или моторным успехом.
Best D3968 (parent1208+3968=5176 D updates вдоль этой ветки) проходит QA,
последний4096 (total5304) — нет:real signs25/28 вместо26/28. Physical oracle
reward best0,94738,holds0,34549/0,12670/0,60848. Два последовательных QA passes
были3456/3584 и3840/3968. У всех parent/моторных политик веса прежние.

Исходный D имеет real100%/replay97,14% correct signs,AUC1;одна fake accuracy
не обнаружила бы ошибку на удержаниях. На одном фиксированном batch нормы
LS/R1 parameter gradients2,55194/2,02691,cosine−0,99604. Снятие только R1
улучшило old replay fit,но не исправило all-positive holds. Самое сильное
разделение получилось при R1=0 и дополнении physical negatives. Полное
удаление R1 остаётся диагностикой,не новым default для adversarial PPO.

Learning/CDF PNG просмотрены. Per-family density гистограммы неудобны из-за
узких пиков постоянных holds;они сохранены,добавлен отдельный CDF по тем же
raw scores без повторного fitting. Новые артефакты/веса ignored. Полный suite
не повторялся:production dynamics/timing/observation/reward/serialization
не менялись;проверены новая диагностическая процедура и точное воспроизведение.

## KFD-CRITIC-MC-01 v1.0 — 18–19 декабря 2026

Read-only MC-аудит frozen KFD01 last, без PPO/D updates и без изменений
production dynamics/timing/observation/reward/serialization. До измерений
зарегистрирован [протокол](fixed-code-critic-mc-protocol.md), сохранены
source/protocol/parent SHA и полные физические snapshots.
[Результаты и график](fixed-code-critic-mc-results.md).

Выполнены:

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_fixed_code_critic_mc > runs/kinematic_fixed_direct_critic_mc.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 runs/kinematic_fixed_direct/KFD01/verify_critic_mc.py
.venv/bin/python3 -m py_compile scripts/audit_fixed_code_critic_mc.py runs/kinematic_fixed_direct/KFD01/verify_critic_mc.py
```

Основной процесс exit0, 396,01с, CPU12/nice19/threads1. До него прошли
exact restore/replay16 и alias-pair parity16. Завершены 64×1000 stochastic
решений, физических отказов0. Критик не использовался для bootstrap G;
20с продолжения дают bound остаточного хвоста0,146783. Веса policy/D/lower
и родительский ZIP неизменны, optimizer updates0.

Независимый verifier exit0:64000 наград/64 discounted returns/8 MC CI и bias;
max ошибки reward2,22e−16, return6,04e−14;все artifact/source/parent SHA
проверены,8 alias-пар физических трасс/actions/activation совпали точно.
Первая попытка verifier с побитовым scalar/vector сравнением reward exit1
на2,22e−16;повтор с исходным протокольным atol1e−12 прошёл. Изменён только
независимый checker, исходный pinned runtime и артефакты MC сохранены.
PNG calibration просмотрен. Full pytest не повторялся: нет изменений
рабочей физики/наград/наблюдений/checkpoints; проверены новые read-only
расчёты и исходный протокол измерений. Generated данные остаются ignored.

Финальные `py_compile` и `git diff --check` прошли;17 локальных ссылок в
четырёх связанных отчётах/протоколе разрешаются. Повторный SHA-проход по
integrity.json после редактирования документации прошёл. `git check-ignore`
подтвердил игнорирование states.pt,calibration.png,raw trace NPZ и независимого
verification JSON. Закреплённый protocol v1.0 после запуска не редактировался.

## KS-FIVE-TRANSFER-01 v1.1 — 19 декабря 2026, предварительная проверка

До data/PPO зарегистрирован [протокол](five-transferable-skills-protocol.md),
[журнал](five-transferable-skills-results.md). Исторические pinned runtimes
не редактировались. Реализация в новых vertical_five_skills/train_five_skills.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills --data > runs/five_skills_data_v11.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q tests/test_vertical_five_skills.py > runs/five_skills_tests.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills --preflight --output runs/five_skills/K5T01/preflight > runs/five_skills_preflight.log 2>&1
```

Data v1.0 до завершения остановлена assert workspace;corpus отсутствовал,
PPO/D0. До повтора v1.1 сократила oracle до.9с, как45 physical middle steps;
ошибка и изменение записаны,старый протокол сохранён отдельным файлом.
Data v1.1 exit0,oracle15/15 train,10/10 dev,test метрики не вычислялись.
Scoped2 passed in6,46s. Native preflight exit0:initial D1088/stable QA,
160 accepted PPO minibatches,D2000,next1024 exact PPO+D resume,
включая physical/FIFO/history,оба optimizer effects иRNG. Код5 identities
постоянен по начальным положениям,lower SHA прежний. Это plumbing/preflight,
не доказательство освоения навыков. Полный suite идёт отдельно,результат ниже
будет записан после завершения.

Полный suite завершён:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > runs/five_skills_full_pytest.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation > runs/five_skills_udp_pytest.log 2>&1
```

423 passed,1 skipped,1 failed,8 warnings,573,24с. Единственный failure —
существующий UDP socket test (`PermissionError` sandbox),изолированный повтор
вне sandbox с разрешением локального socket:1 passed in0,21s.
Основной K5T01/main запущен после полного набора;preflight моторные веса
не переносились. Generated data/checkpoints ignored,`git diff --check` прошёл.

K5T01/main выполнен следующей командой:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills --output runs/five_skills/K5T01/main > runs/five_skills_main.log 2>&1
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.analyze_five_skills --run runs/five_skills/K5T01/main > runs/five_skills_analysis.log 2>&1
```

Main exit0,registered stop `discriminator_plateau`118784,не моторное плато.
PPO accepted8246,D93152,34,18мин train wall. Best65536 train1/15,dev1/10,
test0/10,sampled0/160;last train1/15,dev2/10,test0/10,sampled0/160.
Нижний oracle25/25 до обучения и10/10 test после выбора best. Independent
analysis exit0:390 physical cases,15600 frozen D rewards,10 exact native mean
replays;max metric error0,max reward error2,07e−14,lower SHA прежний.
ТриPNG просмотрены,PNG/SVG иintegrity сохранены. Последний1024 actor update
выполнен передfailed D fit и сохранён вlast ZIP,но не имеет отдельногоrawNPZ:
логирование raw rollout расположено после успешногоD fit. Реальные counters
проверены поZIP;анализ не объявляется полным replay всего train buffer.
Read-only additional D scores поtrain/dev/pending hold:0updates,CPU13;
JSON внеmain integrity. Dev+2,348мм получаетD−.122,reward.685,signs0%,
остальные4 types проходятQA;это ограничение переноса D,не нулевая награда.

Дополнительная frozen last E/D проверка,CPU13/threads1,0updates:
5 unique unit codes,min distance1,07675;полная5×5 dev matrix (не только
циклическиеQA пары) отвергает все20 wrong identities,wrong reward mean≤.05341.
Четыре движущихся правильных сочетания reward≥.9988. Артефакты
`K5T01/full_D_matrix.json`,`K5T01/hold_D_diagnostic.json` хранятся отдельно
от исходногоmain integrity;исходныеmodel/source/data не менялись.

## KS-FIVE-RELATIVE-01 v1.0 — 19 декабря2026,перед основной линией

Заранее зарегистрирован [протокол](five-relative-goal-protocol.md),условие
старта —завершённый неуспешный baseline. Коды/корпус/lower/физика/D/PPO теже;
единственный фактор —mapping q*. Старые pinned K5T01 sources не менялись.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_five_skills.py > runs/five_skills_relative_scoped.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_five_skills.py::test_relative_commands_match_absolute_lower_execution_and_keep_actual_history > runs/five_skills_relative_bridge.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > runs/five_skills_relative_full_pytest.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills_relative --preflight --output runs/five_skills/K5R01/preflight > runs/five_skills_relative_preflight.log 2>&1
```

Scoped4 passed in10,86s. После добавления code→SI-target helper отдельный
bridge test1 passed in3,43s. Full425 passed,1 skipped,1 sandboxUDPfailure,
585,89с. UDP implementation не менялся,изолированный повтор ранее наэтом
workspace1 passed in0,21s. Проверены одинаковые5codes поq,точный следующий
PPO/D обоихmappings,равенство physicalexecution при передаче одинаковой
абсолютнойq*/v* вlower иabsolute issuedhistory приrelativeactions.
Nativepreflight запущен после fullsuite;результат будет записан отдельно.

Native relative preflight exit0:initial actor/E/critic/D params,Python/
NumPy/Torch RNG,optimizer states иvalue initialization совпали сabsolute
control. Initial D1088 identical,lower oracle25/25,160 accepted PPO,
D2448,next1024 exact PPO+D after strict reload. Incompatible absolute/
relative checkpoints отвергнуты обоими loaders. Main fresh запущен командой:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills_relative --output runs/five_skills/K5R01/main > runs/five_skills_relative_main.log 2>&1
```

K5R01/main завершён exit0 по motor_plateau на 139 264 переходах.
Best 57 344: train 11/15, dev 7/10, test 5/10, sampled 118/160.
Last: 12/15, 8/10, 8/10, 128/160; четыре навыка проходят все положения,
fast_up не проходит ни одного. M best 1,4956, last 2,1947; выбор best по M
не подменён числом успешных случаев. 10 821 принятое PPO-обновление,
D 72 384, train wall 2 081,89 с. Последний lower oracle test 10/10.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.analyze_five_skills_relative --run runs/five_skills/K5R01/main > runs/five_skills_relative_analysis.log 2>&1
```

Анализ exit0: 390 физических случаев, 15 600 наград D, 10 точных native
mean replays; max metric error 0, reward error 9,66·10⁻¹⁵; lower неизменен.
PNG скорости/положения/обучения просмотрены. Все 136 raw rollouts сохранены.
Read-only дополнительные расчёты (0 optimizer updates): первые 819 полных
noisy эпизодов — ни одного успешного; последние восемь блоков fast_up D reward
0,0198 против 0,666…0,790 у остальных. Три коротких lower-only gain probes
и раздельные по кодам V/GAE EV сохранены вне исходного main integrity.

## KS-FIVE-REFERENCE-START-01 v1.1 — 19 декабря 2026, подготовка

[Отдельный протокол](five-reference-start-protocol.md) наследует K5R01.
Только пакет reference/rest initialization и длины оставшегося фрагмента;
приёмка по-прежнему из покоя. После неуспеха K5R01 условие запуска выполнено.
Generation v1.0 сохранена с собственным архивным протоколом; до любого native
fitting/PPO версия обучения v1.1 убрала лишний policy warmup из уже прогретого
reference состояния, сохранив rest warmup и общую длину физических эталонов.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills_reference_start --data > runs/five_skills_reference_data.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_vertical_five_skills.py > runs/five_skills_reference_v11_scoped.log 2>&1
```

Подготовлены 15 полных физических snapshots на frame 20 исходных эталонов,
300 offline middle commands; q/v и вся 16-парная история совпадают точно.
FIFO/активации/series-elastic state сохраняются, скорости вручную не менялись.
Это подготовка данных, не новые PPO/D updates. Scoped 5 passed in 14,15 s.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > runs/five_skills_reference_full_pytest.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills_reference_start --preflight --output runs/five_skills/K5S01/preflight > runs/five_skills_reference_preflight.log 2>&1
```

Full suite: 426 passed, 1 skipped, 1 known sandbox UDP failure, 573,02 s.
Прежний UDP тест и его реализация не менялись; его отдельный повтор вне sandbox
ранее прошёл в этом workspace (см. K5T01). Новый native preflight запущен
после полного набора; это ещё не результат обучения навыкам.

Native preflight exit0: fresh actor/E/critic/D/RNG/RMSprop/value statistics
совпали с контролем до reset; initial D1 088; lower oracle train15/15/dev10/10;
160 принятых PPO updates, Dtotal2 704, 29 reference episodes. Следующий блок
1 024 PPO+D после strict reload совпал точно по buffers, weights, D, audit
и физике. Разные reference/relative contracts отвергнуты обоими loaders.
Frozen lower неизменен. Основной запуск — fresh, без preflight weights:

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills_reference_start --output runs/five_skills/K5S01/main > runs/five_skills_reference_main.log 2>&1
```

K5S01/main exit0, motor_plateau188416, после полного расписания и probe.
Best=Last188416: train13/15, dev9/10, test8/10, sampled135/160, M25=0,221751.
Четыре навыка5/5, fast_up2/5; успех25/25 не заявляется. 14 424 принятых PPO
updates,D100928,54,43мин main wall. Reference72 696/188 416 переходов,
2 908 начатых reference episodes;458 clipped scored targets; lower неизменен.
На одинаковом бюджете139264 M0,237792/22 из25 против2,194678/20 у K5R01.

```bash
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.analyze_five_skills_reference_start --run runs/five_skills/K5S01/main > runs/five_skills_reference_analysis.log 2>&1
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.compare_five_skills --runs runs/five_skills/K5T01/main runs/five_skills/K5R01/main runs/five_skills/K5S01/main --labels 'Абсолютная цель' 'Относительная цель' 'Относительная + RSI' --output runs/five_skills/comparison > runs/five_skills_comparison.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.diagnose_five_reference_starts --checkpoint runs/five_skills/K5S01/main/last.zip --output runs/five_skills/K5S01/prepared_diagnostic.json > runs/five_skills_prepared_diagnostic.log 2>&1
```

Все три команды exit0. Независимый анализ:390 физических случаев,15600
наград D,10 точных native mean replays; max metric error0,reward error
1,22·10⁻¹⁴; все184 raw rollouts сохранены. Lower test oracle10/10.
Три PNG последней линии и сравнительный PNG просмотрены; PNG/SVG,
verification.json/integrity.json сохранены. Comparison — только postprocess
сохранённых final panels,0 simulations/optimizer updates; источник SHA записан.

Отдельная запланированная read-only prepared-start диагностика:13/15,
fast_up1/3,остальные3/3;500мс,скоростные метрики после200мс. Это не rest
acceptance и не выбор best. Policy/D/lower hashes прежние,0optimizer updates.
Дополнительный post-hoc разбор final saved rows показывает ухудшение fast_up
с координатой: mean v10,40→7,98→4,99мм/с,mean q*−q1,659→0,859→0,139мм.
Не доказывает конкретной причины в D/critic; источники обучения не менялись.
Сводка и ограничения — [five-skills-study-results.md](five-skills-study-results.md).

Завершающая проверка20 декабря: текущие и сохранённые source SHA совпали
во всех трёх линиях (11/14/18 pinned sources), integrity.json совпали для
146/170/222 артефактов. Все ссылки девяти новых five-*.md разрешаются;
py_compile11 runtime/runner/analysis файлов прошёл, git diff --check прошёл.
Data/motion starts/weights/plots остаются ignored (git check-ignore).
Процессы обучения и анализа завершены; commit/push в этом запросе не выполнялись.

## Силы при fast_up K5S01 —21 декабря2026

[План и результат](five-skills-force-audit.md): read-only observer при штатных
20-мс шагах, без смены dynamics/timing/reward/observations/serialization,
без отключения антагониста и без нового PPO.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.analyze_five_skill_forces --output runs/five_skills/K5S01/force_audit.json > runs/five_skills_force_audit.log 2>&1
```

Exit0:14 исполнений (7 learned+7oracle),7 точных learned replays сsaved
samples/burnin и2 точных oracle test replays. Policy/D/lower hashes прежние,
0optimizer updates. Наблюдатель читает отдельные excitation/delivered/activation,
post-pose tendon force иlast-applied force, capacity, active/passive fiber force.
Наtrain learned верхняя≈19,3%, нижняя≈6,7%, приложенные силы≈15,3/5,5 Н.
Oracle выполняет12мм/с при верхней<20% ипримерно такойже нижней. Это не
causal antagonist ablation и не полный microstep анализ пиков.

Дополнительно: py_compile нового analysis script иgit diff --check exit0;
все18 pinned source hashes основногоK5S01 по-прежнему совпали. Full pytest
заново не запускался: физика/обучение не менялись, выполнялась read-only
диагностика сточным native replay. JSON остаётсяignored.

## Уточнение приёмки удержания K5S01 —21 декабря2026

Read-only разбор last train/dev/test в runs/five_skills/K5S01/main/final.json
через `.venv/bin/python3` (stdlib json/math), без симуляции или обновлений.
Независимо пересчитаны RMSE v, конечный drift, span и исходный hold gate
для7 сохранённых случаев: все результаты совпали, отклонение метрик<1e−10.
Результат сохранён отдельно: runs/five_skills/K5S01/hold_acceptance_audit.json.

Старый gate разрешает RMSE3мм/с, drift/span3мм за0,9с; после300мс остаётся
скорость−0,13…−0,95мм/с на основной панели. Все7 формально passed, но
длительная стабилизация не доказана. Уточнены README/status/итоговые отчёты;
протокол, thresholds, native results иcheckpoints не менялись. Новая оценка
по изменённым правилам не выдаётся за результат старого опыта.
`git diff --check` прошёл; full pytest не повторялся (только документация
иread-only пересчёт сохранённых метрик, без изменений runtime).

## FIVE-HOLD-REWARD-AUDIT-01 / CREDIT-01 / UPDATE-01 —21 декабря2026

Протоколы зарегистрированы до каждой затронутой стадии:
[frozen audit](five-hold-reward-audit-protocol.md),
[single-command credit](five-hold-credit-protocol.md),
[one native update on copy](five-hold-update-protocol.md).
Первый аудит иcredit имеют0PPO/Dupdates;отдельныйUPDATE разрешает один
native раунд только диагностическойкопии,неизменяет исходныйparent.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_five_hold_reward --output runs/five_hold_audit/H01 > runs/five_hold_audit_H01.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_five_hold_reward --reuse-physical runs/five_hold_audit/H01 --output runs/five_hold_audit/H01b > runs/five_hold_audit_H01b.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_five_hold_reward --reuse-physical runs/five_hold_audit/H01 --output runs/five_hold_audit/H01c > runs/five_hold_audit_H01c.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_five_hold_credit --output runs/five_hold_audit/CREDIT01 > runs/five_hold_credit01.log 2>&1
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_five_hold_update --output runs/five_hold_audit/UPDATE01 > runs/five_hold_update01.log 2>&1
env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.plot_five_hold_audit > runs/five_hold_audit_plots.log 2>&1
```

H01:стадииD/physical завершены,77 ветвей/2310переходов,7 exact zero replays.
Анализатор C exit1:too-tight1e−8 compare float32 buffer reward сdouble D.
ИсправлениеC записано доH01b;тот переиспользовал A/B сSHA provenance,ноего
локальная проверкаGAE изокруглённых saved advantages ожидала1e−10 иостановилась.
Это ошибки reader,не изменение/ошибка обучения. Всеfailed sources/logs/output
сохранены. H01c exit0:GAE пересчитана отизвестных episode boundaries сnative
array arithmetic иunrounded carry;8031/8192элементов проверены точно,maxerror0;
161неполный край не заполнялся фиктивными нулями.243timeout-bootstrap строки
отделены отфизическойstyle reward. Frozen policy/D/lower hashes прежние.

CREDIT01 exit0:48пар/96ветвей/2880переходов,3exact baselineprefix,16seeds,
common inverseCDF uniforms сactual условнойBeta.0clips/failures/updates.
Парные ΔA0:+0,332/+0,166/+0,411;95%tCI втаблицеотчёта. Forward/backward
TD-lambda sums совпали≤1e−10. Всеfrozen hashes прежние.

UPDATE01 exit0:strict resumecopy,дообновления7nativehold trajectory совпали
сsaved physical samples/burnin точно (D reward вobserver невычислялась).
1 новыйrollout1024,80 acceptedPPO,456D,KLmax0,004157,0rejects;
likelihood recomputeerror2,73e−12. Before/after физическаяhold ошибка
уменьшилась7/7;fixed-state q*+0,0046…0,0075мм. ПослеPPO observer сохранял
RNG иневносилpending;Dfit не изменилactor hash. Parent ZIP/lower сохранены.
Этоне полнаяpolicy acceptance;остальные4skills послеэтогораунда неоценивались.

Plots exit0:2PNG/SVG+summaryJSON,обаPNG просмотрены. Derived summary нашёл46
полныхholdepisodes в8savedблоках,0сRMS≤0,5мм/с,14≤1мм/с. Training metrics
непересчитаны сновымипорогами:это отдельныйdiagnostic. Старыеprotocol/physics/
reward/serialization sources не менялись. Generated толькоignored runs.

Завершающая проверкааудитов: py_compile4 новыхscripts иgit diff --check
exit0;H01c/CREDIT01/UPDATE01 integrity hashes совпали;reusedH01inputs SHA
совпали;18pinned training sources иparentZIP SHA прежние. Ссылки4новых
протоколов/отчёта разрешаются;plots manifestсохранён,generated ignored.
Full pytest не повторялся: core dynamics/timing/observation/reward/serialization
не менялись,исполнялись новые диагностическиеscripts. Вместо claim нового
обученного навыка — exact native replay,paired checks,GAE reconstruction
иодин bounded nativePPO+D раунд наотдельнойкопии.

## 21 декабря 2026: K5C01, протокол продолжения среднего

До запуска зарегистрирован FIVE-SKILLS-CONTINUATION-01 v1.0 в
`docs/five-skills-continuation-protocol.md`: family-aware progress,
обязательное narrow закрепление после probe, два failed cycles,
защита родительских passed случаев при выборе best. Reward/физика/
наблюдения/архитектура/старый native serialization contract неизменны.

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 .venv/bin/python3 -m pytest -q tests/test_five_skill_continuation.py`
  — **2 passed**, 0,05 с. Накопленные family records, абсолютный floor,
  потеря passed, dataclass resume, обязательные narrow и два failed cycles.
- `.venv/bin/python3 -m py_compile src/myo/five_skill_continuation.py scripts/train_five_skills_continuation.py scripts/analyze_five_skills_continuation.py`
  и `git diff --check` — успешно.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills_continuation --preflight --output runs/five_skills/K5C01/preflight`
  — **успешно**. Настоящие1024 PPO+D после checkpoint совпали точно по
  всем8 rollout arrays, actor/E/critic/D hashes, last_audit, счётчикам и
  физике. По2048 новых переходов в исходной и проверочной ветвях;
  исходная ветвь160 accepted PPO и912 D updates. k729, lower неизменен.
  Это preflight, не доказательство улучшения навыков. Parent last не изменён.
- Полный `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q`
  — **428 passed, 1 skipped, 1 failed**, 811,12 с. Единственный fail:
  `test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`,
  PermissionError при `socket.socket(AF_INET, SOCK_DGRAM)` в sandbox;
  этот UDP код не менялся, внешний повтор в текущем опыте не заявляется.
  Все новые и native PPO tests прошли.
- Запущен `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_five_skills_continuation`
  — K5C01/main из исходного188416, после завершения тестов; результаты ниже
  будут внесены после фактического завершения. Единственный heavy процесс.

## 22 декабря 2026: итог K5C01/main и независимая проверка

Main завершён **motor_plateau524288**, после двух подряд безуспешных полных
probe+narrow циклов. Всего4 цикла; +335872 decisions,26240 accepted PPO,
149696 D updates,106,49мин основного обучения. Общие counters с parent:
40664 PPO,250624 D. Ноль KL rejections, max accepted KL0,020144<0,03,
LR7,5e−6 всё продолжение. Остановка не по бюджету1048576.

Best237568: train14/15,dev9/10,test9/10,noisy143/160; M25=0,195684.
Last524288: train12/15,dev8/10,test8/10,noisy128/160; M25=0,561296.
Новые main/test passes близки к границам: fast_up RMSE3,9995 при4;
ordinary up test gain0,51045 при0,5. Noisy parent k81 против k729 у
best/last — сравнение не изолирует качество среднего поведения.
Финальный lower oracle10/10; lower/parent hashes сохранены.
[Полный журнал](five-skills-continuation-results.md).

Команды:

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.analyze_five_skills_continuation --run runs/five_skills/K5C01/main`
  — **успешно**:390 физических случаев,15600 пересчитанных D rewards,
  10 exact native mean replays, max metric error0, reward error1,02e−14.
  Lower unchanged. Созданы position/velocity/learning PNG/SVG.
  Matplotlib не смог создать cache в read-only ~/.config и автоматически
  использовал /tmp; это предупреждение не повлияло на проверку.
- `MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.plot_five_skills_continuation`
  — **успешно**:cycles иparent/best/last comparison PNG/SVG. Время относительно
  reset, одинаковые шкалы внутри строки. Обе PNG визуально просмотрены.
- `.venv/bin/python3 -m scripts.audit_five_skills_continuation_log`
  — **успешно**:41 evaluation послеinitial,328 updates, exact monitor
  anchors/stale/phases/noise/best/counters;21 current/snapshot SHA иparent
  неизменны. Все328 raw rollouts на месте.
- `.venv/bin/python3 -m py_compile src/myo/five_skill_continuation.py scripts/train_five_skills_continuation.py scripts/analyze_five_skills_continuation.py scripts/plot_five_skills_continuation.py scripts/audit_five_skills_continuation_log.py`
  и `git diff --check` — успешно.

Одно промежуточное ad-hoc чтение KL статистики ошибочно считало
`rejected_kl` числом, хотя это список, и завершилось TypeError.
Повтор с `sum(len(row['rejected_kl'])...)` подтвердил0 rejected. Это ошибка
читателя, не PPO; weights/RNG/counters не менялись. Полная suite после
read-only plot/log analysis не повторялась: runtime/reward/serialization
после428 passed не менялись. Новая helper schema monitor проверена full
suite и настоящим exact-resume preflight до main.

## 2026-12-23 — FIVE-D-DEGRADATION-01: frozen D, без обучения

[Протокол v1.1](five-discriminator-degradation-protocol.md),
[отчёт](five-discriminator-degradation-results.md).
Runtime, physics, reward mapping иcheckpoint contracts не изменялись.
Новые файлы —только диагностические scripts идокументация.

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 .venv/bin/python3 - <<'PY'`
  с вызовом `scripts.audit_five_discriminator_degradation.mathematical_checks()`
  — **успешно**:3425 target derivative checks и137 compact-pulse checks.
  Отдельный перебор6075 центральных q*/v* v1.1 —все внутри native bounds;
  maximum normalized magnitude0,940655. Вmain дополнительно проверены
  targets каждого физического состояния до передачи нижнему.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_five_discriminator_degradation > runs/five_D_degradation_FD01.log 2>&1`
  — **неуспешно**, v1.0: assertion границv* приfast_down+ripple6мм/с.
  Невалидная команда не передана, clipping не добавлялся. НеполныеFD01
  source/config/protocol/progress илог сохранены; для итогов не используются.
  ДоFD02 зарегистрированаv1.1: ripple6→2мм/с вsynthetic/physical.
- Та же команда с новым default outputFD02 и
  `> runs/five_D_degradation_FD02.log 2>&1` — **успешно**,168,56с main.
  1755 synthetic curve points,675 физических ветвей×45=30 375 переходов,
  50 saved actual executions. Всего2480 records/65 180 окон для каждогоD.
  75 zero-distortion native replays точны;0 failures; все source/data/
  checkpoint/sidecar иpolicy/D/lower hashes прежние;0 optimizer updates.
  Все собственные saved rewards совпали:maxerror1,0214·10⁻¹⁴.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.verify_five_discriminator_degradation > runs/five_D_degradation_FD02_verify.log 2>&1`
  — **успешно**:независимо восстановлены675 history blocks по raw physics,
  velocity RMSE и75 native replay;300 individual native style_reward calls
  совпали с batched scores,maxerror4,21885·10⁻¹⁵; hashes прежние.
- `MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m scripts.plot_five_discriminator_degradation > runs/five_D_degradation_FD02_plot.log 2>&1`
  — **успешно**:physical/synthetic curves,fast_up ranking,translation control,
  четыре PNG/SVG. Все четыре PNG визуально просмотрены.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python3 -m scripts.summarize_five_discriminator_degradation`
  — **успешно**:отдельная posthoc разбивка raw D иclipped per-window reward,
  без измененияmapping. На39 physical fast_up slowdown пар:best reward
  20/18/1,last18/7/14;raw D20/19/0 и22/17/0. Сохраненоinterpretation.json.
- `.venv/bin/python3 -m py_compile scripts/audit_five_discriminator_degradation.py scripts/plot_five_discriminator_degradation.py scripts/verify_five_discriminator_degradation.py scripts/summarize_five_discriminator_degradation.py`,
  `git diff --check`, `git check-ignore runs/five_D_degradation/FD02/protocol.json runs/five_D_degradation_FD02.log`
  — **успешно**. Полная pytest suite повторно не запускалась: изменены
  диагностические readers/probes, а не dynamics/timing/observations/reward/
  serialization runtime. Согласованность проб проверена производными,
  native replay и независимым пересчётом на реальных артефактах.

FD02 main artifacts имеют integrity.json;после plots/verification создан
дополнительный complete_integrity.json со snapshots analysis scripts.
Generated data/plots остались ignored;моторные иD веса не сохранялись заново.

## 2026-12-23 — FIVE-D-WASSERSTEIN-01, изолированный D-only loss

[Протокол](five-discriminator-wasserstein-protocol.md),
[отчёт](five-discriminator-wasserstein-results.md),
[уточнение семантической оценки](five-discriminator-wasserstein-semantics-protocol.md).
Новые modules/scripts реализуют отдельный experimental D-only schema;
native dynamics/timing/observation/reward/checkpoint contracts не менялись.

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 .venv/bin/python3 -m pytest -q tests/test_five_discriminator_wasserstein.py`
  — сначала **2 passed/1,41с**, после добавления проверки b(z)
  **3 passed/1,53с**. Защищены направление W update приLS labels,
  affine ordering заAMP cutoff иинвариантность fixed-code motion preferences.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.study_five_discriminator_wasserstein --mode preflight --output runs/five_D_wasserstein/preflight > runs/five_D_wasserstein_preflight.log 2>&1`
  — **неуспешно** после2 D update накопиях:неbitwise LS противnative
  из-за порядка построения графа/суммирования. Исправлен только порядок
  до main;формулы/параметры/бюджет прежние. Snapshot/log сохранены.
- Та же команда с`--output runs/five_D_wasserstein/preflight02` и
  `> runs/five_D_wasserstein_preflight02.log 2>&1` — **успешно**:
  8 D update накопиях,exact native LS loss/update иexact next LS/W update
  послеreload вместе сAdam/sampler RNG. Родительские веса прежние.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.study_five_discriminator_wasserstein --mode main > runs/five_D_wasserstein_W01.log 2>&1`
  — **успешно**,1223,17с (20,39мин),4×32768=131072 новыхD updates.
  Увсех ветвей stop`comparison_budget`,PPO0. Source/data/panel/native
  policy/D/E/lower hashes прежние. Два parent —не2 независимыхtraining seed.
  Fast_up slow raw order:LS21/39,31/39;W37/39,37/39.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m scripts.verify_five_discriminator_wasserstein > runs/five_D_wasserstein_verify.log 2>&1`
  — **успешно**:strict reload28 D-only states,равные initialD/Adam,
  14 matched sampler states. Независимо пересчитаны4×65180=260720 final
  окон сдругим batch257. Max rawD error2,9104·10⁻¹¹ при масштабах10⁵;
  max affine error5,9953·10⁻¹⁵. Original parents/lower неизменны.
- После просмотраранних W зарегистрирован W01-SEMANTICS-01;короткий
  frozen probe best_w8192 наCPU13 показал,что cross-code top1=0 может
  сосуществовать сполностью правильным предпочтением движения подfixed z.
  Probe provenance сохранён в`runs/five_D_wasserstein/semantics_probe.json`.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m scripts.analyze_five_wasserstein_semantics > runs/five_D_wasserstein_semantics.log 2>&1`
  — **успешно**:все7 snapshots×4 arms,0updates;own-motion top1 finalLS
  100% всех5,finalW100%hold/fast_up/fast_down и0%up/down (выбираютfast).
  Межкодовая долядисперсииW99,34/98,17%;saved source/protocol SHA.
  Старый prospective gate сохранён,его code-компонента невыдаётся за
  обоснованный W readiness. Новый удобный порог PPO не подбирался.
- `MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m scripts.plot_five_discriminator_wasserstein > runs/five_D_wasserstein_plot_final.log 2>&1`
  — **успешно**:четыреPNG/SVG. Впервом rendering autoscale показывал
  отрицательную часть symlog оси updates;границаисправлена на0 иplots
  пересозданы (fitting/scores прежние). Все4 PNG просмотрены,
  финальная исправленная progress PNG просмотрена повторно.
- `MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > runs/five_D_wasserstein_full_tests.log 2>&1`
  — **431 passed, 1 skipped, 1 failed / 709,58 с**. Единственный failed:
  `test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`,
  `PermissionError: [Errno 1] Operation not permitted` при создании UDP-сокета
  в sandbox. Остальные проверки, включая новые тесты, прошли.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation > runs/five_D_wasserstein_udp_test.log 2>&1`
  — **1 passed / 0,21 с** вне sandbox, с разрешённым локальным UDP-сокетом.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest --collect-only -q > runs/five_D_wasserstein_test_collection.log 2>&1`
  —433 tests collected/3,20с. Во время длинного native full-reference
  resume case уточнён текущий участок suite;исполнение тестов не повторялось.
- `.venv/bin/python3 -m py_compile src/myo/five_discriminator_wasserstein.py src/myo/five_wasserstein_semantics.py scripts/study_five_discriminator_wasserstein.py scripts/verify_five_discriminator_wasserstein.py scripts/analyze_five_wasserstein_semantics.py scripts/plot_five_discriminator_wasserstein.py`
  и `git diff --check` — **успешно** после финальных правок документации.
  Checkpoint, PNG и test log проверены `git check-ignore`: generated outputs
  остаются ignored.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 runs/five_D_wasserstein/W01/archive_study.py`
  — **успешно**: повторно сверены исходный manifest основного fitting,
  pinned inputs и sources семантического анализа; сохранены копии отчёта,
  проверок и логов. Итоговый `complete_integrity.json` проверен по всем файлам.
  Первый запуск архиватора завершился до копирования файлов: корень проекта
  отсутствовал в `sys.path` для скрипта внутри `runs/`. Исправлен только путь
  импорта архиватора; fitting, оценки и протоколы не менялись.

## 2026-12-24 — MOTION-SIMILARITY-RANKING-01

[Протокол v1.0](motion-similarity-ranking-protocol.md),
[журнал и результаты](motion-similarity-ranking-results.md).
Новый reference-conditioned оценщик S; native motor/D/W код не меняется.
Проверяется supervised ranking, PPO и новых физических переходов нет.

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 .venv/bin/python3 -m pytest -q tests/test_motion_similarity.py`
  — **2 passed / 1,29 с**: отличие family loss от identity labels, отсутствие
  фиктивного семейства у hold, position invariance с сохранением скорости,
  self similarity и диапазон score.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.study_motion_similarity --mode preflight --output runs/motion_similarity/preflight > runs/motion_similarity_preflight.log 2>&1`
  — **успешно**: 6 optimizer calls на копиях, exact next update/Adam/sampler
  после reload обеих objectives, одинаковый sampler, train/dev contexts
  disjoint; train 5×3×26×32, dev 5×2×26×32, 25 968 параметров.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity.py scripts/study_motion_similarity.py scripts/plot_motion_similarity.py`
  и `git diff --check` — **успешно** до основного fitting.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.study_motion_similarity --mode main > runs/motion_similarity_MS01.log 2>&1`
  — **успешно / 455,12 с**. Пары seed0/1 остановлены по
  `paired_dev_plateau`, 13312/11264 updates на arm, всего49152.
  Dev family relations100% у treatment против84,46/83,49% у control.
  Physical best509–514/518; primary identity38/39, family37/39, initial37/39.
  Родство выучено, преимущество по primary не установлено. Новых PPO/physics0.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m scripts.summarize_motion_similarity > runs/motion_similarity_summary.log 2>&1`
  — **успешно**: registered prospective gate выполнен обоими seed.
  Gate не требует выигрыша над initial/control; его прохождение не объявлено
  motor success или доказательством пользы родства для PPO.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.study_motion_similarity --mode verify > runs/motion_similarity_verify.log 2>&1`
  — **успешно**: strict reload12 состояний,782160 окон другим batch257,
  max error2,3842·10⁻⁷ (float32).8 temporary optimizer calls на копиях
  подтвердили exact next update/Adam/sampler всех4 final моделей.
  Initial matched weights/sampler совпадают, main source/data hashes прежние.
- `MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m scripts.plot_motion_similarity > runs/motion_similarity_plot.log 2>&1`
  — **успешно**: learning/transfer, dev similarity matrix, все physical curves
  в PNG/SVG. Все3 PNG просмотрены. Нулевой dev M показан на floor1e−8
  только на логарифмическом графике; исходные JSON содержат0.
- По сохранённым scores отдельно описаны величины S для fast_up alpha0→1:
  slow≈0,994→0,33, ripple≈0,994→0,99, pause≈0,994→0,951. Это posthoc
  диагностика зарегистрированной шкалы, не новое fitting/порог приёмки.
- Та же plot-команда с логом `runs/motion_similarity_plot_v2.log`:
  на learning/transfer добавлен initial контроль. Исходные3 PNG/SVG,
  source и plot-source hashes сохранены в `plots_v1`; новая learning PNG
  просмотрена. По тем же saved scores контраст fast_up alpha0/1 вырос
  initial0,104/0,195→identity0,559/0,597→family0,664/0,667.
  Fitting/приёмка не менялись; это posthoc описание величины score gap.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity.py scripts/study_motion_similarity.py scripts/plot_motion_similarity.py scripts/summarize_motion_similarity.py`,
  `git diff --check`, `git check-ignore` для checkpoint/plot/log — **успешно**.
- `MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q > runs/motion_similarity_full_tests.log 2>&1`
  — **433 passed, 1 skipped, 1 failed / 727,24 с**. Единственный failed:
  `test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation`,
  `PermissionError: [Errno 1] Operation not permitted` при создании UDP-сокета
  в sandbox. Новые motion similarity tests прошли вместе с остальными.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q tests/test_telemetry.py::test_command_receiver_ignores_old_episode_and_timeout_only_requests_relaxation > runs/motion_similarity_udp_test.log 2>&1`
  — **1 passed / 0,21 с** вне sandbox, с доступом к локальному UDP-сокету.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 runs/motion_similarity/MS01/archive_study.py`
  — **успешно**: main inputs/source manifest сверены повторно, старый
  W01 complete manifest сохранён. Источники, отчёты и завершённые логи
  скопированы в ignored run, итоговый complete_integrity проверен целиком.
  Финальные `py_compile` и `git diff --check` прошли.


## 2026-12-24 — сокращение регулярного набора тестов

По запросу владельца удалён 391 из 435 pytest-случаев (89,9%),
151 из 168 тестовых файлов. Осталось 44 случая в 17 файлах;
[состав набора](../tests/README.md). Production-код и правила discovery
не менялись, параметризация оставшихся проверок сохранена целиком.
Общая физическая фикстура вынесена в `tests/servo_fixture.py`.

- `.venv/bin/python3 -m pytest --collect-only -q`
  — **44 tests collected / 1,59 с** после удаления.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q --durations=8 > runs/test_reduction_full_tests.log 2>&1`
  — **44 passed / 8,14 с**.
- Сравнение AST с точной локальной копией до удаления: все 40 сохранённых
  тестовых функций, их декораторы и тело перенесённой фикстуры прежние.
  SHA256 всех исходных файлов в резервном архиве проверены.
- `git diff --check` — **успешно** после удаления лишних пустых строк в EOF.

Резервная копия до удаления: ignored
`runs/test_reduction/TR01/original_tests.tar.gz`, SHA256
`f9f9a6ba6c9b29f4a3aec5fe2dc8322fb41091bbe9606df1f73e01c01b0e7cde`.
Список выбора и результаты сверки сохранены рядом. Старые отчёты и их
архивные исходники не переписаны; прежние количества тестов исторические.

## 2026-12-24 — MOTION-SIMILARITY-PPO-01

[Протокол v1.0](motion-similarity-ppo-protocol.md),
[журнал](motion-similarity-ppo-results.md). Три stationary reward ветви
LS / identity S / family S; общий warm actor/E, fresh critic/RMSprop.

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q > runs/motion_similarity_ppo_tests.log 2>&1`
  — **44 passed / 12,69 с**. Новых тестовых модулей не добавлено.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_ppo.py scripts/train_motion_similarity_ppo.py scripts/report_motion_similarity_ppo.py`
  — **успешно**.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_motion_similarity_ppo --mode preflight --output runs/motion_similarity_ppo/preflight_v4 > runs/motion_similarity_ppo_preflight_v4.log 2>&1`
  — **успешно**, 9216 временных middle переходов, по80 accepted PPO updates
  на независимую линию в2048 решений; третий rollout повторяет второй после
  strict reload. Совпали буфер/policy/RMSprop/full physical state, frozen
  reward/lower; initial policy/first obs/actions одинаковы. Oracle25/25.
  Неподходящий schema отвергнут. Проверен monitor adaptation→narrow→две
  полные пробы с закреплением→plateau. Временные веса не используются main.
- Предыдущие `preflight`, `preflight_v2/v3` не считаются успешными: сначала
  служебная проверка не учитывала разрешённый KL backoff; затем comparer
  полного snapshot не обрабатывал identity объектов и deque из массивов.
  Исправления и артефакты перечислены в журнале. Motor learning/reward
  protocol не менялся, все попытки сохранены.
- Frozen physical reward probe на25 исходных физических исполнениях:
  окна300мс после заполнения истории, без новых PPO. У fast_up средние
  rewards LS0,00034 / identity0,756 / family0,771. JSON в preflight_v4.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_motion_similarity_ppo --mode main > runs/motion_similarity_ppo_MP01.log 2>&1`
  — **запущено**, результат будет записан после фактического завершения.

- MP01 прервался после LS8192 при записи EVAL (`TypeError` из-за двух
  ключей steps). Частичные результаты не объявлены сравнением rewards;
  MP01/aborted.json фиксирует22528 выполненных решений и last7168×3.
  Logger исправлен; новая версия протокола1.1 зарегистрирована до MP02.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m pytest -q > runs/motion_similarity_ppo_v11_tests.log 2>&1`
  — **44 passed / 20,21 с** после исправления.
- Та же preflight-команда с output `runs/motion_similarity_ppo/preflight_v5`
  и логом `runs/motion_similarity_ppo_preflight_v5.log` — **успешно**,
  повтор9216 временных переходов, все три strict next PPO updates совпали.
- До MP02 отдельной fresh копией без motor update сохранён
  `resolved_parameters.json`: фактические PPO/RMSprop/value settings,
  policy63629 / S25968 параметров, value count0, optimizer states0.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_motion_similarity_ppo --mode main --output runs/motion_similarity_ppo/MP02 > runs/motion_similarity_ppo_MP02.log 2>&1`
  — **запущено**, версия1.1, fresh restart прежней warm постановки.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_motion_similarity_ppo_signal > runs/motion_similarity_ppo_signal_audit.log 2>&1`
  — **успешно / 21,27с**: отдельный предварительно записанный frozen audit,
  2205 evaluation решений с preparation/replays,0 optimizer updates.
  Family best32768,54 ветви,18 exact zero replays, frozen hashes прежние.
  R/bootstrapped return/GAE ранжируют16/16 одиночных и18/18 sequence пар;
  две физически неоднозначные одиночные пары пропущены по порогу0,02мм/с.
  Это локальная диагностика, не результат освоения новых навыков.
- `PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 runs/motion_similarity_ppo/MP02/audit_last_signal.py > runs/motion_similarity_ppo_signal_last_audit.log 2>&1`
  — **успешно /15,99с**. Отдельно зарегистрирован frozen last139264 audit:
  2205 evaluation решений,18 exact zero replays,0 updates.
  S-return35/35 правильных порядков, GAE35/35 инверсий; reward-only часть
  GAE35/35 правильных. Протокол/код/snapshot и полные ветви сохранены.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_motion_similarity_long_return > runs/motion_similarity_ppo_long_return_audit.log 2>&1`
  — **успешно /211,88с**, отдельно зарегистрированный read-only long-return
  audit на том же одном CPU12.14415 evaluation решений,0 updates;
  первые30 состояний/rewards/actions/V совпали в12 продолжениях,
  3 zero replays точны. Все6 длинных return differences сохранили знак
  краткой награды и противоположны GAE; остаток после24с≤0,001273.
  Все прогоны без physical failure, frozen hashes прежние.
- Offline пересчёты сохранённых eval/rollout arrays: reward alignment и
  разложение GAE в MP02. Новых симуляций/optimizer calls в пересчётах0.
- Replay трёх первых команд из frozen late-аудита:18 дополнительных
  evaluation решений,0 updates. В actor/critic observation отличается
  только индекс16 (`issued_qv/oldest_first/2/q`), физические q/v и текущая
  reward совпали. Парное V(next) имеет противоположный знак измеренному
  long continuation во всех6 центральных сравнениях; JSON сохранены.
- 25 декабря: после прерывания сеанса процессы не сохранились. Сверены
  last zip / metadata / state / journal / rollout tails: LS174080,
  identity173056, family155648, orphan rows/rollouts0, best согласованы.
  `... scripts.train_motion_similarity_ppo --mode main --output runs/motion_similarity_ppo/MP02 --resume > runs/motion_similarity_ppo_MP02_resume.log 2>&1`
  с прежними OMP/BLAS threads1 / CPU12 /nice19/ionice idle — **возобновлено**
  по strict v1.1 contract. LR/optimizer/RNG/monitor/counters не сброшены,
  family с сохранённым motor_plateau пропускается. MP02/session_resume.json.
- Общая155648 проверка raw V / physical reward bound: `value_bound_common155648.json`.
  При gamma.99 / r≤1 корректный V≤100. Max V LS118,895 / identity194,517 /
  family198,045; EV0,9967/0,9935/0,9935 против bootstrapped targets не
  устанавливает точность настоящего return.
- Повторная проверка saved arrays:0 ошибок episode boundary masks,
  0 bootstrap augmentation вне timeout, max GAE recurrence error≤1,91e−6.
  Исходник установленного SB3 collect_rollouts и PreciseBuffer проверен:
  один terminal bootstrap, стандартная маскированная рекурсия.

### 2026-12-25 — завершение MP02 и итоговая приёмка

- Main/resume завершился с exit0, `FINALIZE COMPLETE`. Все три stop
  motor_plateau: LS581632 / identity204800 / family155648, суммарно942080
  новых PPO решений,73158 accepted minibatch updates; D/S updates0.
  Best LS286720:25/25,M0.072656; identity/family32768:20/25,
  M0.337349/0.348641. Last20/7/10 успешных случаев из25 соответственно.
- Finalizer strict reload всех best/last:1170 policy эпизодов
  (train15+dev10+test10+sampled160 на checkpoint) плюс10 oracle.
  Best test9/8/8 из10; sampled144/128/128 из160. Last test8/2/5,
  sampled128/32/87. Physical failures0, нижний oracle10/10, hash прежний.
  Test не использовался для выбора best. Все saved k729.
- `MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 -m scripts.report_motion_similarity_ppo > runs/motion_similarity_ppo_report.log 2>&1`
  — **exit0**. Общий155648 пересчитан отдельно от собственных best/last;
  analysis.json, learning/best_velocities/best_positions/critic_counterfactual
  в PNG/SVG. Все четыре PNG просмотрены; графики соответствуют данным.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 .venv/bin/python3 runs/motion_similarity_ppo/verify_completion.py > runs/motion_similarity_ppo_completion_verification.log 2>&1`
  — **exit0**, дополнительной симуляции/updates0.150 mean train/dev случаев
  совпали с записанными при обучении: физические q/v, excitation/activation,
  reward и pass/failure точно; q*/v* delta≤5.21e−18, atol1e−12 SI.
  Исходная array_equal проверка остановилась на target float roundoff;
  её код/лог сохранены как attempt1.920 rollout файлов согласованы с
  counters, frozen reward hashes прежние; completion_verification.json.
- `... .venv/bin/python3 runs/motion_similarity_ppo/prepare_reproduction.py`
  с CPU13/nice19/threads1 — **exit0**, проверены все зарегистрированные
  source hashes;66 неизменных inputs/sources скопированы локально
  (31236901 байт), исходные исследования не переписаны.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_ppo.py scripts/train_motion_similarity_ppo.py scripts/report_motion_similarity_ppo.py scripts/audit_motion_similarity_ppo_signal.py scripts/audit_motion_similarity_long_return.py`
  — **успешно** после финального отчёта. Production training/reward sources
  с начала v1.1 не менялись; компактные44 tests ранее прошли20.21с.
  Новых тестовых модулей не добавлено.

[Итоговый отчёт](motion-similarity-ppo-results.md),
[хронология](motion-similarity-ppo-journal.md). S не превзошёл LS;
контрпримеры GAE локальные, не доказательство причины всего плато.

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 13 nice -n 19 ionice -c 3 .venv/bin/python3 runs/motion_similarity_ppo/archive_completion.py > runs/motion_similarity_ppo_archive.log 2>&1`
  — **exit0**. Локальный архив `runs/motion_similarity_ppo_MP02_complete.tar.gz`,
  207931675 байт;2315 member hashes сверены при повторном чтении tar.
  SHA256 `175cd6de11fd32242ea2ca49c7ce76cede7dcb9a815152a7e6291864f7604d39`;
  sidecar `.metadata.json`, полный manifest в `complete_integrity.json`.
  Содержит MP01/MP02/preflight попытки, inputs, исходники/документы/логи и
  frozen audits; архив сохраняет документацию на момент упаковки до этой
  записи о проверке самого архива. Все generated checkpoints/archive ignored.
- `git diff --check` — **успешно** после итоговой документации.

## 2026-12-25 — MOTION-SIMILARITY-CRITIC-01

[Протокол v1.0](motion-similarity-critic-protocol.md),
[отчёт/журнал](motion-similarity-critic-results.md). Диагностический critic-only
опыт; исходные MP02 и его sources/checkpoints не изменены.

- `.venv/bin/python3 -m py_compile scripts/audit_motion_similarity_critic.py`
  — **успешно**.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.audit_motion_similarity_critic > runs/motion_similarity_critic_C01.log 2>&1`
  — **exit0 /12.73с**, C01 v1.0.285 replay decisions,0 новых PPO/длинных
  симуляций,4096 critic minibatch updates и1 временный trainability step.
  Все6 critic tensors trainable/in_optimizer; RMSprop10734 steps на late139264,
  ненулевые grads/изменения всех6 tensors. Initial critic fresh и одинаковый
  между arms; actor/E/reward/lower originals не изменены.
- Пересчитаны все920 saved MP02 rollouts, новых симуляций0. Первые raw V>100
  на LS68608 / identity68608 / family67584. Training physical failures0.
- 270 replay transitions совпали по actions/rewards/q/v с прежними24с ветвями;
  ещё15 preparation. Входы восстановлены причинно; actual future только labels.
  MC tail bound≤0.000852. Train174/dev87 samples, разделение по stochastic
  future seeds, общий исходный state: это локальная калибровка, не новый test.
- Два fixed-label fit по2048 updates: обе остановки critic_budget, не plateau.
  Dev MC RMSE initial12.59262→TD10.12962 / MC0.99357; native-label MSE≈1
  в обеих копиях. Неправильный next-state pair order сохранился после обоих.
  Само снижение bias не объявлено исправлением PPO.
- PNG `runs/motion_similarity_critic/C01/critic_audit.png` просмотрен;
  SVG и все fixed labels/истории/копии весов сохранены. Новых unit tests0;
  dynamics/timing/observation/reward/serialization исходного run не менялись.

### C02: диагностическое continuation до плато

- До запуска зарегистрирован отдельный
  [MOTION-SIMILARITY-CRITIC-CONTINUE-01 v1.0](motion-similarity-critic-continuation-protocol.md).
  Меняется только cap2048→32768; исходные C01 файлы сохранены.
- `.venv/bin/python3 -m py_compile scripts/continue_motion_similarity_critic.py`
  — **успешно**.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.continue_motion_similarity_critic > runs/motion_similarity_critic_C02.log 2>&1`
  — **exit0**. Critic policy+RMSprop/counters/best/history/sampler stream
  восстановлены с2048. TD stop critic_plateau6784, MC critic_plateau16512;
  best6656/16000, dev MC RMSE10.11331/0.35411.19200 новых critic updates,
  четыре временных next-update проверки на копиях. Значения original
  actor/E/lower/reward hashes и value stats прежние. Новых симуляций/PPO0.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 .venv/bin/python3 runs/motion_similarity_critic/report_continuation.py > runs/motion_similarity_critic_C02_report.log 2>&1`
  — **exit0**, read-only posthoc GAE29 пересчёт/plots. На одинаковых29
  переходах у всех initial/C01/C02 best/last0/6 правильных GAE порядков.
  Никакого нового fitting/simulation. PNG continuation просмотрен;
  SVG, GAE29_posthoc.json и два fit histories сохранены. Это локальные
  coupled comparisons, не точное ожидание Q и не новый motor test.
- `git diff --check` — **успешно** после отчёта C01/C02.

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 .venv/bin/python3 runs/motion_similarity_critic/closeout.py > runs/motion_similarity_critic_archive.log 2>&1`
  — **exit0**. Source pins C01/C02 совпали, обе continuation остановки
  подтверждены как critic_plateau до cap32768. Локальный архив
  `runs/motion_similarity_critic_complete.tar.gz`:3756565 байт,36 member
  hashes повторно проверены; SHA256
  `22bdd8b94e688ad0bebc74102123087646e8498b241eb71ea7af58eb12bd0354`.
  Sidecar metadata/manifest сохранены, веса и архив ignored. Архив содержит
  документацию до этой записи о проверке самого архива. Предыдущий MP02
  complete archive не изменён. Production training/dynamics/reward sources
  не менялись; новых тестов не добавлено.

## 25 декабря: fresh средний PPO на family S

- До запуска зарегистрирован [MOTION-SIMILARITY-FRESH-01 v1.0](motion-similarity-fresh-protocol.md).
  Fresh actor/E/critic/RMSprop, discovery3e−4/k1; один family S вариант,
  контроль не повторяется. Старые protocol/source contracts не менялись.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_fresh.py scripts/train_motion_similarity_fresh.py scripts/report_motion_similarity_fresh.py`
  — **успешно**, Python3.12.16/Torch2.15.0+cpu.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_motion_similarity_fresh --mode preflight`
  — **exit0**. Fresh repeated initialization идентична, parent_sha=None,
  critic6/6 trainable/optimized, initial value count0 и optimizer empty.
  Oracle train15/15/dev10/10; две настоящие PPO итерации и exact повтор
  второй после checkpoint, совпали weights/optimizer/rollout/полная физика.
  S/lower неизменны, incompatible schema отвергается.3072 temporary
  decisions/160 accepted updates у двух-rollout policy, main отдельно.
  Все стадии monitor и stop после двух failed probe+narrow cycles проверены.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m pytest -q`
  — **44 passed in13.44s**. Тестовые модули не добавлены.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_motion_similarity_fresh --mode main > runs/motion_similarity_fresh_MF01.log 2>&1`
  — **exit0, FINALIZE COMPLETE**. MF01 не resume и не preflight weights;
  fresh initialization policy SHA совпал с независимым preflight initial.
  Stop motor_plateau319488, два полных failed probe+narrow cycles до cap1048576.
  Best81920:train9/15,dev6/10,M0,8675363,test5/10,sampled77/160 приk729;
  last10/25,M0,9959840,test3/10,sampled48/160. Lower oracle test10/10,
  lower/reward hashes прежние.23666 accepted/32 rejected minibatch proposals,
  whole-rollout rejected0/backoff0, физические training failures0.
 312 rollout NPZ и40 evaluations с initial сохранены; отдельная финализация
 390 policy episodes+10 lower oracle. Ни D, ни S не обучались.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.report_motion_similarity_fresh > runs/motion_similarity_fresh_report.log 2>&1`
  — **exit0**. Learning/velocity/position/targets/activation/critic plots,
  PNG+SVG; learning/velocities/training_diagnostics просмотрены. Исторические
  fresh LS и warm LS/S JSON скопированы с SHA, не запускались заново.
  Report не изменяет policy или source-pinned training modules.
- Read-only проверка final.json против best_monitor.json: **25/25 exact**
  physical trajectories, burnin и M/pass/failure совпали. Critic weights audit
  initial→last: **6/6 tensors изменились**, value count319488; сохранён
  `runs/motion_similarity_fresh/MF01/critic_weights_audit.json`. PPO updates0.
  Raw V max101,270,target max100,623, первые превышения100,001 на90112/129024;
  это диагностика диапазона, не доказательство GAE инверсии нового запуска.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_fresh.py scripts/train_motion_similarity_fresh.py scripts/report_motion_similarity_fresh.py`
  и `git diff --check` — **успешно** после отчёта. Повторный pytest после
  изменений только report/docs не запускался; новый набор тестов не добавлен.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 runs/motion_similarity_fresh/closeout.py > runs/motion_similarity_fresh_archive.log 2>&1`
  — **exit0**. Source pins/копии совпали, все312 rollout сохранены,
  counters accepted/rejected согласованы, best25/25 повторён точно.
  Локальный ignored архив `runs/motion_similarity_fresh_complete.tar.gz`:
  71853621 байт,433 member hashes проверены, SHA256
  `8f6f81b427980aa77107cdcc2dd175a80f7bbbbdcdddec7ae443b1a68db1a3f6`.
  Sidecar содержит manifest. Документация в архиве — до этой записи об архиве;
  внешние frozen lower/данные по-прежнему идентифицированы исходными SHA.
  Старые MP02/C01/C02 архивы не изменялись.

## 25 декабря: аудит fresh family S, critic/GAE и забывания

- До новых физических проверок создан
  [MOTION-SIMILARITY-FRESH-AUDIT-01 v1.0](motion-similarity-fresh-audit-protocol.md).
  v1.1 до long намеренно заменил канал q на v по короткой диагностике;
  v1.2 зарегистрировал read-only λ, critic backward без step и физическую
  верификацию replay. Снимки первых двух protocol/source versions сохранены
  по SHA в `runs/motion_similarity_fresh_audit/MFA01/sources/`.
- Следующие команды выполнены через `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`:
  - `.venv/bin/python3 -m scripts.audit_motion_similarity_fresh offline`
    — **exit0**:30 000 S values пересчитаны, max error4,77e−7;
   312 buffers, GAE recurrence max error8,56e−6.19959 зависимых физических
    пар,19467 correct/430 inverted/62 flat;5 максимумов constant-speed S
    точно на0/±5/±12мм/с. Нового fitting или физики нет.
  - `.venv/bin/python3 -m scripts.audit_motion_similarity_fresh short`
    — **exit0**:27 000 физических решений+450 подготовки;best/last,
   5 навыков,3 контекста,3 seed,prefix1/4,q±/v±. Frozen hashes прежние,
    optimizer updates0;256,46с.
  - `.venv/bin/python3 -m scripts.replay_motion_similarity_fresh`
    — **exit0**:exact replay stored buffers0→32768;все32 recorded audits
    совпали,2560 принятых старых minibatch updates;физика0;67,38с.
    Это воспроизведение старых обновлений, не новое самостоятельное обучение.
  - `.venv/bin/python3 -m scripts.audit_motion_similarity_fresh long --long-channel v`
    — **exit0**:43 200 физических решений+60 подготовки;24с проверки
    continuation, S window остаётся300мс.22/24 return gaps больше
    консервативного tail bound0,001273. GAE согласен с true sampled return
    в8/22, противоположен в14/22. Все6 значимых last fast_up пар инвертированы.
    Frozen policy/reward/lower hashes прежние;297,59с;PPO/D/S updates0.
  - `.venv/bin/python3 -m scripts.evaluate_motion_similarity_fresh_replay`
    — **exit0**:reconstructed24576 и32768 воспроизвели исходные25 cases
    каждый, все physical samples/burnin/M/pass совпали точно.2250 физических
    проверочных решений, новых optimizer updates0.
- `taskset -c 13 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.report_motion_similarity_fresh_audit`
  — **exit0**:reward_audit/credit_assignment/horizon_audit PNG+SVG,
  read-only λ0,9/0,95/0,98/1 и critic trainability. Все6 critic tensors
  в RMSprop,23666 steps, ненулевые gradients при backward без optimizer.step.
  Horizon/reward figures просмотрены. Не все короткие inversions являются
  ошибками длинного Q; этот контрпример сохранён в отчёте.
- `.venv/bin/python3 -m py_compile scripts/audit_motion_similarity_fresh.py scripts/replay_motion_similarity_fresh.py scripts/evaluate_motion_similarity_fresh_replay.py scripts/report_motion_similarity_fresh_audit.py`
  и `git diff --check` — **успешно**. Dynamics/timing/observation/reward/
  serialization и pinned trainers не менялись; новый pytest не запускался,
  тестовых модулей не добавлено. Фактические проверки поведения перечислены выше.

## 27 декабря: содержательные интервалы пяти текущих эталонов

- `taskset -c 13 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.audit_five_skill_reference_timing`
  — **exit0**. Проверены25 сохранённых train/dev демонстраций: target q/v
  совпадают с profile,45 кадров/900мс, последние700мс moving targets имеют
  постоянные±5/±12мм/с. Canonical E21×q/v400мс и S16×q/v300мс проверены.
  Новых физических переходов и PPO/S updates0. Сохранены hashes/JSON и
  trajectories.png/svg, график просмотрен. Заданный200мс разгон отделён
  от первого фактического пересечения95% скорости и устойчивого установления.
- `.venv/bin/python3 -m py_compile scripts/audit_five_skill_reference_timing.py`
  и `git diff --check` — **успешно**. Только диагностический script/docs,
  training/reward/timing/serialization не менялись, pytest не повторялся.
  [Записка](five-skills-reference-timing.md) различает длительность всего
  оцениваемого исполнения и окно входа S. Переменные окна не реализованы;
  новое обучение и протокол PPO в этом read-only разборе не запускались.

## 27 декабря: finite-window среднее S

- До запуска зарегистрирован [MOTION-SIMILARITY-WINDOW-01 v1.0](motion-similarity-window-protocol.md):
  индивидуальная таблица окон400–900мс, S300мс прежний, r=S/25 на25 шагах,
  gamma1 для конечного среднего, lambda0,95 прежняя, terminal без timeout V.
  Remaining seconds доступен только critic; fresh actor/E/critic/RMSprop.
  Новый вариант не объявляется matched gamma-only сравнением с MF01.
- `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.train_motion_similarity_window --mode preflight`
  — первый запуск остановлен до PPO: evaluator ошибочно считал skill terminal
  physical failure. Артефакты и source copies сохранены в preflight_attempt1.
  Исправлен только evaluator; повторный fresh preflight — **exit0**.
  Oracle train15/15/dev10/10;10 реальных эпизодов с концами600…1000мс,
  активных шагов10…30. Суммы rewards точно равны среднему S, clock не меняет
  actor output.3072 temporary PPO decisions/240 фактически исполненных
  accepted minibatch updates; второй rollout точно повторён после reload:
  arrays/weights/optimizer/полная физика/RNG. Lower/reward frozen.
  В31/30 terminal samples первых buffers returns равны r_terminal;
  reward не содержит timeout augmentation. Незавершённый rollout cut
  сохраняет правильный bootstrap. Old continuing schema отвергается.
- С теми же CPU/nice/threads `.venv/bin/python3 -m pytest -q`
  — **44 passed in7.87s**. Тестовые модули не добавлены.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_window.py scripts/train_motion_similarity_window.py scripts/report_motion_similarity_window.py`
  и `git diff --check` — **успешно**.
- С теми же ресурсами `python3 -m scripts.train_motion_similarity_window --mode main`
  — начат независимый fresh MW01, не preflight checkpoint; основной результат
  записывается после фактического завершения в отдельном отчёте.

### MW01: завершение и итоговый аудит

- `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.train_motion_similarity_window --mode main`
  — **exit0**, `FINALIZE COMPLETE`. Stop `motor_budget`, 1 048 576 новых
  решений, 81 905 accepted minibatch updates, один KL rollback; D/S updates0.
  Best на1 032 192: train12/15, dev8/10, test9/10, sampled test144/160.
  Last: те же pass counts. Физических срывов0; oracle test10/10,
  lower unchanged. Средний уровень обучен с нуля, preflight weights не взяты.
- С теми же CPU/nice/threads
  `.venv/bin/python3 -m scripts.report_motion_similarity_window`
  — **exit0**. Проверены1 048 576 rewards,32 244 terminal targets и1024 cut
  bootstrap. Максимумы ошибок:1,79e−9/1,31e−8/5,97e−8 соответственно.
  Сохранены analysis.json/return_diagnostics.json и learning/velocities/critic
  PNG+SVG; графики просмотрены. Старые MF01 trajectories пересчитаны на
  то же400–900мс окно; это не gamma-only причинное сравнение.
- С теми же ресурсами
  `.venv/bin/python3 -m scripts.audit_motion_similarity_window_signal`
  — **exit0**,5400 проверочных решений +90 подготовительных, optimizer updates0.
  Up/down/fast_up, best/last,3 seeds, prefixes20/80мс, mean и±2std q*/v*.
  Из72 пар best56 совпадают со знаком конечного S-return,16 инвертированы;
  last58/12/2 flat. Frozen identities не изменились. Протокол с hash script
  и checkpoints сохранён до этого posthoc аудита. Это локальная связанная
  выборка, не точное ожидание Q и не доказательство общего исправления critic.
- С теми же ресурсами `.venv/bin/python3` (heredoc) со строгим `c.load(best.zip)`
  и `c.monitor_panel(...)`, затем `assert actual == expected best_monitor.json`
  — **exit0**. Все поля25 train/dev случаев совпали точно, включая burnin,
  physical samples, rewards/M/pass.1125 проверочных решений с прогревом,
  новых updates0. Сохранён `MW01/strict_replay.json`; source contract и
  lower/reward identities проверены. Лог: `runs/motion_similarity_window_replay.log`.
- Итог — [отчёт MW01](motion-similarity-window-results.md). Это20/25 приёмки
  навыков в400–900мс окне, не полный репертуар и не подтверждение качества
  начального разгона. Обычный спуск остаётся слишком быстрым.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_window.py scripts/train_motion_similarity_window.py scripts/report_motion_similarity_window.py scripts/audit_motion_similarity_window_signal.py`
  и `git diff --check` — **успешно** после итогового отчёта. После44 passed
  менялись только posthoc reporting/QA и документация; PPO sources в ходе
  main не менялись, полный suite повторно не запускался. Новых тестов нет.

## 27 декабря: начальное широкое исследование до застоя, MD01

- До первого PPO rollout зарегистрирован
  [MOTION-SIMILARITY-DISCOVERY-01 v1.0](motion-similarity-discovery-protocol.md),
  база PPO-MUSCLE-1.0 с точным наследованием MW01. Меняется только выход
  из discovery: minimum32768 AND stale4 вместо fixed32768. Consolidation,
  последующие probes, LR ceilings/k, reward/окна/физика/сети/приёмка неизменны.
  Отдельный fresh seed0; cap1048576 прежний, source-pinned MW01 не меняется.
- `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.train_motion_similarity_discovery --mode preflight`
  — **exit0**, `DISCOVERY PREFLIGHT COMPLETE`. Monitor synthetic QA:
  при продолжающемся прогрессе discovery сохраняется после32768;
  четыре stale дают переход на73728; при застое с начала — на32768.
  Family-only progress и новый pass продлевают discovery; после resume
  counters сохранены, все поздние стадии точно совпадают с Monitor MW01.
  Начальный policy hash и все поля первого1024-step rollout точно совпали
  с сохранённым MW01. Старые schemas MF01/MW01 отклонены.
  Native finite-window QA: oracle train15/15/dev10/10, actor игнорирует clock,
  разные реальные окна, корректные reward sums/terminal/cut bootstrap;
  3072 temporary PPO decisions/240 фактически исполненных minibatch updates,
  точный resume второго rollout с optimizer/RNG/полной физикой. Lower/S frozen.
  Эти веса не используются основным MD01.
- С теми же CPU/nice/threads `.venv/bin/python3 -m pytest -q`
  — **44 passed in8.02s**. Тестовые модули не добавлены.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_discovery.py scripts/train_motion_similarity_discovery.py scripts/report_motion_similarity_discovery.py`
  и `git diff --check` — **успешно** до основного запуска.
- С теми же ресурсами `python3 -m scripts.train_motion_similarity_discovery --mode main`
  — начат независимый fresh MD01. Initial совпал с MW01:7/25,
  M2,983446968823826, S0,5418125981330871. Итог и фактический момент первого
  сужения записываются после завершения; запуск не объявляется успехом.
- Read-only `taskset -c 13 ... .venv/bin/python3` (heredoc) с
  `np.testing.assert_array_equal` для всех полей32 первых rollout MD01/MW01
  и полным равенством первых5 JSON evaluation panels — **exit0**.
  Первые32 768 решений точно совпали. Resolved MW01 contract равен
  сохранённому контролю. Update33792 остаётся LR3e−4/k1, discovery.
  Новых optimizer updates0; сохранён `MD01/shared_prefix.json`.
- 28 декабря: read-only проверка `monitor.jsonl`/phase events — **exit0**.
  Discovery MD01 завершён212992, последние4 проверки188416/196608/204800/212992
  имеют пустой progress, stale1/2/3/переход. LR после перехода3e−5/k81,
  minimum выполнен; длительность в6,5 раза больше MW01. Артефакт
  `MD01/discovery_exit_audit.json`, новых optimizer updates0.
- `taskset -c 13 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.report_motion_similarity_discovery`
  — промежуточный read-only отчёт **exit0**,219136 rewards/6751 terminal
  targets/214 cuts проверены; сохранены learning/schedule/critic PNG+SVG,
  schedule просмотрен. Финальная приёмка этим промежуточным отчётом не заменяется.

### 28 декабря: MD01 завершён, итоговая проверка

- Основной `python3 -m scripts.train_motion_similarity_discovery --mode main`
  с указанными выше CPU/nice/threads — **exit0**, `FINALIZE COMPLETE`.
  Stop `motor_plateau` на393216, failed_cycles2/stale4; не бюджет.
  Discovery212992; далее consolidation245760, acquisition278528,
  refinement311296, probe+narrow311296–352256 и352256–393216.
  Best139264:train14/15,dev9/10,test9/10; last393216:10/15,8/10,6/10.
  Best sampled test20/160 приk1, last96/160 приk729: разные распределения
  исследования, не равное по шуму сравнение весов. Oracle test10/10,
  lower неизменен, physical failures0.30507 accepted minibatch updates,
  8 KL rollback, whole-rollout LR-backoff не понадобился; D/S updates0.
- `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.report_motion_similarity_discovery`
  — финальный отчёт **exit0**,393216 rewards/12084 terminal targets/384 cuts
  проверены; максимальные ошибки1,79e−9/1,31e−8/5,97e−8.
  Сохранены analysis/paired_panels/return_diagnostics и learning/schedule/
  critic/velocities PNG+SVG. После обнаружения различий test добавлен
  read-only test_comparison PNG+SVG; итоговый reporter повторён **exit0**.
  Learning, schedule и test comparison просмотрены. Приёмка не менялась.
- С теми же CPU/nice/threads `.venv/bin/python3` (heredoc) со строгим
  `c.load(best.zip/last.zip)` и `c.monitor_panel(...)`, затем полное
  равенство с best_monitor / последней evaluations panel — **exit0**.
  Все поля50 случаев best/last, включая burnin/physical samples/rewards/
  M/pass, совпали точно.2250 проверочных решений, optimizer updates0;
  source/data/нижний/reward identities проверены, frozen hashes не менялись.
  Артефакт `MD01/strict_replay.json`, лог `runs/motion_similarity_discovery_replay.log`.
- Итог — [отчёт MD01](motion-similarity-discovery-results.md):best23/25
  лучше контроля, test9/10 тот же, test M0,261 хуже0,166. Последующее
  обучение теряет часть найденного. Это один парный seed0, не доказанный
  универсальный протокол. Старые source contracts и артефакты сохранены.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_discovery.py scripts/train_motion_similarity_discovery.py scripts/report_motion_similarity_discovery.py`
  и `git diff --check` — **успешно** после итоговой документации.
  После44 passed менялись только posthoc reporter/docs; pinned PPO module,
  runner и протокол во время main не менялись. Полный suite не повторялся,
  новых тестов нет.

### 28 декабря: read-only хронология потерь MD01

- `taskset -c 13 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.audit_motion_similarity_retention`
  — **exit0**. Из49 сохранённых mean-policy панелей пересчитаны1225
  физических M/pass: полное совпадение с журналом. Первый откат после
  best139264 обнаружен147456; на интервале640 accepted updates,
  KL rollback0, LR3e−4/k1 неизменны. Переход LR/k только после212992.
  Сохранены `MD01/retention_audit/audit.json`, `timeline.csv`,
  `retention.png/svg`; график просмотрен. Новых симуляций/PPO updates0,
  pinned modules/runner/protocol, weights и исходные журналы не менялись.
- `.venv/bin/python3 -m py_compile scripts/audit_motion_similarity_retention.py`
  и `git diff --check` — **exit0**. Изменены только read-only audit и
  документация; полный suite после прежних44 passed не повторялся.
  Хронология, изменения навыков и ограничения добавлены в
  [результаты MD01](motion-similarity-discovery-results.md#когда-началась-потеря-результата).

### 28 декабря: траектории и команды потерянных случаев MD01

- `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.audit_motion_similarity_skill_loss`
  — **exit0**. Из23 pass best17 сохраняются во всех последующих панелях;
  6 случаев хотя бы раз теряются,5 не восстановлены вlast.
  Проверены45 последовательных20мс кадров всех использованных trace;
  Δq* вычисляется относительно pre-step координаты. Во всех панелях шести
  случаев clipping цели0. Графики `case_history`, `velocity_summary`,
  `down_profiles`, `fast_profiles` PNG/SVG сохранены и просмотрены.
- В том же аудите strict load best/last; обе policy получили одинаковые
  полные observations из двух сохранённых1024-step rollout. Для каждого
  кода оценён сдвиг q*/v* в активном окне. Проверена инвариантность mean
  actions к смене концентрации наk1,atol1e−14. Policy hashes, frozen lower
  иSHA входных evaluation/checkpoint/rollout файлов до/после совпали.
  Новых физических rollout, PPO updates и изменений pins/protocol0.
- `.venv/bin/python3 -m py_compile scripts/audit_motion_similarity_skill_loss.py`
  и `git diff --check` — **exit0**. Добавлены только read-only audit и
  [отчёт о механике потерь](motion-similarity-skill-loss-audit.md);
  training/dynamics/reward/serialization не менялись, suite не повторялся.
  Средние активации не названы силами; промежуточные веса отсутствуют,
  причины обновлений actor/E/critic отдельно не установлены.

### 28 декабря: чувствительность S к темпу

- `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.audit_motion_similarity_tempo`
  — **exit0**. Frozen family seed0 S:30625 окон из1225 случаев MD01
  оценены относительно всех пяти эталонов; максимальное расхождение
  собственной S с сохранённой наградой3,10e−7. Last ordinary down ближе
  кfast_down, last fast_up ближе кup. Веса S иSHA исходных файлов неизменны.
- В том же аудите подготовлены60 аналитических согласованных q/v окон
  (15 темпов×4 движущихся навыка),400 упорядоченных отношений с критерием
  абсолютной относительной ошибки скорости. Correct376/inverted23/flat1;
  все224 пары с одной стороны эталона правильны. Это коррелированные
  diagnostic probes, не независимый train/dev корпус. Hold retiming
  не назначался отрицательным. S/PPO updates0, новых физических rollout0.
  Сохранены `MD01/tempo_audit/audit.json`, `actual_case_scores.json`,
  `speed_sweep.npz`, `tempo_probes.npz`, `known_order_pairs.json`,
  `tempo_scores.png/svg`; график просмотрен.
- `.venv/bin/python3 -m py_compile scripts/audit_motion_similarity_tempo.py`
  и `git diff --check` — **exit0**. Только read-only audit/docs;
  reward/training/serialization не менялись, suite не повторялся.
  [Выводы и предложение отдельного S-only опыта](motion-similarity-tempo-audit.md).

### 28 декабря: MT01, подготовка и запуск S-only

- До fitting зарегистрирован [MOTION-SIMILARITY-TEMPO-01 v1.0](motion-similarity-tempo-protocol.md).
  Fresh paired seeds0/1, family control против family+ordinal tempo.
  Архитектура/нормировки S прежние; новых clocks/PPO/физических rollout0.
  Наследование S-only отMS01, все отличия loss/data/общего dev selection
  перечислены. Системы памяти обсуждаются отдельно и не входят в study.
- `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.study_motion_similarity_tempo --mode preflight`
  — **exit0**, `TEMPO_STUDY_COMPLETE`. Аналитический контроль retiming
  сохраняетdq/dt=v и масштабирует скорость; ordinal gradient имеет нужный
  знак; пара8,4/16,8 для цели12 размечена по измеренной ошибке.
  Control update иAdam state точно совпали с исходным S.update на том же
  batch. Для обоих arms save/reload воспроизвёл следующий update, optimizer
  и оба sampler RNG точно.8 временных S updates, не используемых вmain.
  Данные:1517 физических train пар/12 источников,100 ideal train пар,
  1060 dev пар/8 других физических источников; manifests сохранены.
- С теми же CPU/nice/threads `.venv/bin/python3 -m pytest -q`
  — **44 passed in7.87s**. Новых тестовых модулей нет.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_tempo.py scripts/study_motion_similarity_tempo.py`
  и `git diff --check` — **exit0** перед main.
- С теми же ресурсами `python3 -m scripts.study_motion_similarity_tempo --mode main`
  — начат fresh MT01 после preflight. Журнал
  `runs/motion_similarity_tempo_MT01.log`, checkpoints/data/source copies
  в ignored `runs/motion_similarity_tempo/MT01`. Итоговая независимая
  оценка выполняется только после выбора best/last, успех ещё не заявлен.

### 28 декабря: MT01 завершён и независимо проверен

- Основной `python3 -m scripts.study_motion_similarity_tempo --mode main`
  с указанными CPU/nice/threads — **exit0**, `TEMPO_STUDY_COMPLETE`.
  Seed0:21504 updates/arm, seed1:19456, обе причиныpaired_dev_plateau.
  Всего81920 S updates,818,45с вместе с внешними оценками. PPO/новых
  физических transitions0. Best tempo20480/17408:1059/1060 dev отношений
  против1029/1025 уcontrol, family/own-top1 всех identity100%.
  На FD02 best tempo516/517 из518, control508/512. Registered gates
  перспективности пройдены в обоих seed; это не motor success.
- `taskset -c 12 nice -n 19 ionice -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib .venv/bin/python3 -m scripts.report_motion_similarity_tempo`
  — **exit0**. Строго загружены8 best/last, повторные dev M/tempo метрики
  совпали (M atol1e−10, tempo dict exactly). Семейные control панели точно
  совпали с MS01:14 до13312 вseed0,12 до11264 вseed1.
  Сохранены analysis/shared_control_prefix/speed_curves иlearning/speed_curves
  PNG/SVG; графики просмотрены. Historical S используется как отдельная
  reference, а не matched arm.
- В уже рассчитанных dense curves обнаружен регресс: S-hold для−24мм/с
  около0,909/0,910 уtempo best, против0,331/0,286 для−12мм/с.
  Дополнительный read-only hold_tail plot/числа добавлены вreporter,
  затем reporter повторён **exit0**, график просмотрен. Fitting/протокол
  не менялись, исходный gate не переопределён задним числом.
  Новая S не устанавливается вPPO: требуются hold-drift контрпримеры
  и отдельная проверка общей метрики. Это ограничение записано в
  [результаты MT01](motion-similarity-tempo-results.md).
- Read-only проверка всех48 SHA изmain `integrity.json` — **exit0**:
  исходные main artifacts не изменились после reports. Runtime:
  Python3.12.16,Torch2.15.0+cpu,NumPy2.5.4,SciPy1.18.1.
- `.venv/bin/python3 -m py_compile src/myo/motion_similarity_tempo.py scripts/study_motion_similarity_tempo.py scripts/report_motion_similarity_tempo.py`
  и `git diff --check` — **exit0**. После44 passed менялись только
  reporter/docs; pinned fitting code/protocol во времяmain не менялись.
  [Временные входы](temporal-context-for-skills.md) описаны как предложения,
  с первичными источниками; clock/EMA/GRU в сети не добавлены.

## 28 декабря2026 — MH01, упорядоченные hold-примеры (начало)

- Прочитаны training-protocol.md/PPO-MUSCLE-1.0 и шаблон; до fitting
  созданы [S-only протокол](motion-similarity-hold-protocol.md) и отдельный
  [PPO протокол](motion-similarity-hold-ppo-protocol.md). Исторические pinned
  MT01/MD01 sources и protocol не менялись.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.study_motion_similarity_hold --mode preflight`
  — exit0, coherent q/v drift, episode split, точный MT01 control update,
  exact next update/Adam/трёх RNG после strict reload. Восемь temporary S
  updates,0 PPO. Артефакты runs/motion_similarity_hold/preflight/.
- `.venv/bin/python3 -m pytest -q` с теми же ограничениями — **44 passed
  in8.03s**, exit0; log runs/motion_similarity_hold_pytest.log.
- Первый main v1.0: KeyError в проверке matched initial (старый ключ tempo
  вместо hold), **0 optimizer updates**. Артефакты сохранены отдельно,
  исправление v1.0.1 записано до повторного preflight/main; numerical/data/
  optimizer настройки не менялись. Новый preflight exit0.
- `python3 -m scripts.study_motion_similarity_hold --mode main` запущен
  после preflight по v1.0.1, один CPU12/1thread/nice19/idle I/O.
  Статус запуска не считается результатом; итоги будут дополнены ниже.

### MH01 — завершение S-only

- Main v1.0.1: exit0,45056 optimizer updates,589,53с, обе пары
  paired_dev_plateau на10240/12288 updates/arm. Два fresh matched seed,
  никаких PPO updates/новых plant transitions.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.report_motion_similarity_hold`
  — exit0. Все best/last строго загружены, recomputed dev metrics точно
  совпали с сохранёнными. Control family/tempo metrics точно MT01 на24
  общих evaluation. Hold correct1008/1008 для обеих best, tempo1058/1060
  и1060/1060. Два gate passed, включая весь заявленный диапазон дрейфа,
  семьи и FD02 preservation. Seed0 best9216 зафиксирован для PPO заранее.
- Ограничение: FD02 относительно старой MT01 tempo best немного ниже
  (516→513,517→512), не все ранжирования улучшились. Полные таблицы,
  графики и tradeoff в [отчёте](motion-similarity-hold-results.md).

### MHP01 — preflight и запуск

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_motion_similarity_hold_ppo --mode preflight`
  — exit0. Fresh initial policy точно MD01, первые1024 observations/actions/
  log_probs/episode starts и plant/command поля совпадают, reward отличается.
  Oracle25/25, actor без clock, разные scoring windows, reward sum,
  terminal/cut, exact resume после update, incompatible schemas rejected,
  frozen lower unchanged. Temporary3072 PPO решений не входят в main.
- Fresh RMSprop empty, value count0; critic parameters trainable и вoptimizer.
  При чтении frozen S используется isolated RNG context: contract checks и
  сохранение checkpoints не сдвигают sampling RNG актора.
- Повтор full suite после PPO bindings: **44 passed in7.85s**, exit0,
  runs/motion_similarity_hold_ppo_pytest.log.
- `python3 -m scripts.train_motion_similarity_hold_ppo --mode main` запущен
  после всех проверок, новый независимый fresh seed0. Sources/параметры
  фиксированы в runs/motion_similarity_hold_ppo/MHP01/protocol.json.

## 29 декабря2026 — MHP01 завершён по success

- Main `python3 -m scripts.train_motion_similarity_hold_ppo --mode main`
  с зарегистрированнымиCPU12/nice19/idle I/O/1thread — **exit0**.
  Success139264:131072 и139264 последовательно25/25 train+dev.
  Best131072 M0,074745;test10/10,M0,139671. Last также25/25,test10/10.
  Вся линия discovery3e−4/k1,1655,51с основного обучения,
  10840 принятых minibatches,1KL rejection,0whole-rollout backoff.
  Стадии закрепления/пробы не запускались: success разрешает раннюю остановку.
- Fresh init/first rollout физически matched с MD01; новый frozen S —
  единый фактор PPO. Вклад tempo/hold отдельно в motor outcome не разделён.
  Новые actor clocks/phase, модель/нижний/окна/критерии не менялись.
- Best/last строгим loader повторно физически исполнены наtrain/dev/test
  и sampledtest801..816; oracletest10/10, нижние weights неизменны.
  **Ограничение:** k1 sampled best12/160,last8/160, MD01 best20/160:
  широкий stochastic control не освоен, успех относится к mean-policy.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.report_motion_similarity_hold_ppo`
  — **exit0**. Аудит всех139264 transitions/136rollout/4294terminals:
  reward error≤1,79e−9; terminal target≤7,45e−9;
  technical-cut bootstrap≤5,96e−8. Сравнение наобщем139264 срезе и
  финальные графики в [отчёте](motion-similarity-hold-results.md).
- Визуально проверены hold_learning.png/all_skill_curves.png S и
  test_comparison.png PPO: остаточный hold drift, ошибки темпа и
  снижение скорости у края физического диапазона видны; формальная
  короткая приёмка не объявляется идеальным/неограниченным исполнением.
- Read-only SHA проверка:49 исходныхMH01 main artifacts и48MT01
  не изменились после reports. Source-pinned trainers/protocols не
  правились во время fitting/PPO. Новые веса/rollouts остаются ignored.
- Временной интерфейс верхнего200мс/среднего20мс остаётся отдельным
  дизайном: command age/intent age, причинная память и переходные окна
  S300мс описаны вtemporal-context-for-skills.md; код runtime не менялся.
- Финальные `python3 -m py_compile` шести новых modules/runners/reporters
  и `git diff --check` — exit0. Повторно проверены SHA initial/best/last,
  всех их top-level sources и frozen S/gate; exit0. Результат сохранён
  вruns/motion_similarity_hold_ppo/MHP01/final_integrity_verification.json.
  `git check-ignore` подтвердил ignored новый S best и PPO best; generated
  artifacts не добавлялись вGit. После44 passed менялись только reports/docs.

## 29 декабря2026 — видимый эталон на графиках MHP01

- В posthoc reporter эталонная скорость0/±5/±12мм/с выделена красным
  пунктиром и подписью Reference на каждом panel velocities/test_comparison.
  Ранее это была тонкая чёрная линия без legend label. Данные и training
  sources/weights/criteria не менялись; нового обучения не было.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.report_motion_similarity_hold_ppo`
  — exit0, лог runs/motion_similarity_hold_ppo_reference_plot.log.
  Повторный аудит тех же139264 transitions дал прежние результаты.
  Обновлённый test_comparison.png визуально просмотрен: все десять эталонных
  линий видны и подписаны. `python3 -m py_compile` reporter и
  `git diff --check` — exit0. Полный suite не повторялся: только plot/docs.
- В начале отчёта явно зафиксирован успешный основной результат35/35
  train/validation/test. Sampled k1 остаётся дополнительной диагностикой,
  а не новым требованием к уже завершённому success.

## 29 декабря2026 — отдельные графики четырёх движений MHP01

- Reporter дополнительно экспортирует test_up/test_down/test_fast_up/
  test_fast_down.png и.svg: по два test-положения, старый MD01 и новый
  MHP01 best, красный эталон скорости и интервал400–900мс. Все четыре PNG
  визуально проверены; это прежние финальные rollouts, нового обучения нет.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.report_motion_similarity_hold_ppo`
  — exit0; log runs/motion_similarity_hold_ppo_movement_plots.log. Аудит
  139264 transitions остаётся прежним. Compile reporter и diff check — exit0.

## 29 декабря2026 — координаты движений q(t), не скорости

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.plot_motion_similarity_positions`
  — exit0; log runs/motion_similarity_hold_ppo_positions.log. Восемь прежних
  test-исполнений best:up/down/fast_up/fast_down × два начальных положения.
  Только чтение final.json,0 simulation/training steps.
- По осиY физическая координата trace[:,1] ×1000мм/м, не скорость изколонки2.
  Время — episode step изколонки13 ×20мс, не absolute world time колонки0;
  добавлена исходная точкаt0/q0. Проверены шаги1..45 и совпадение исходных
  координат четырёх навыков каждого контекста. SHA/числа сохранены в
  movement_positions.json.
- Визуально проверен test_movement_positions.png: четыре расходящиеся q(t)
  для движущих кодов из−8,67/+7,72мм, без удержания/скоростей. Экспортированы
  также четыре отдельные q(t) comparisons MD01/MHP01 вPNG/SVG. Номинальную
  абсолютную q-цель не придумывали. Compile нового plot script и diff check
  — exit0. Полный suite не повторялся: изменения только в графиках/docs.

## 29 декабря2026 — эталоны на графиках координат

- В plot_motion_similarity_positions.py добавлены канонические reference
  q(t) из сохранённого K5T01/data.pt['references'], не произвольные линии.
  Проверено постоянство v и линейность q на всех21 кадрах0..0,4с
  (atol1e−9м). Сегменты продолжены с той же скоростью до0,9с и перенесены
  в q0 конкретного test исполнения; новых физических rollout0.
- На общем графике пунктир того же цвета означает эталон, сплошная — сеть.
  В отдельных сравнениях также добавлен подписанный reference. Absolute
  q matching не становится новым требованием: reward S центрирует q.
  Source SHA/скорости/все reference coordinates записаны вmovement_positions.json.
- Повтор `python3 -m scripts.plot_motion_similarity_positions` с прежним
  CPU12/nice19/1thread — exit0; log positions_references.log вruns.
  test_movement_positions.png визуально просмотрен: все восемь эталонов
  видны. Дополнительно экспортирован новый путь
  test_movement_positions_with_references.png/svg. Compile и diff check — exit0.

## 29 декабря2026 — TM01, причинные временные следы

- До PPO прочитаны training-protocol.md/PPO-MUSCLE-1.0 и шаблон; создан
  [TEMPORAL-MEMORY-01 v1.0](temporal-memory-protocol.md). Один фактор —
  EMA50/150/500мс поq/v/issuedq/issuedv,12входов actor/critic. S/lower/
  данные/награда/протокол прежниеMHP01. Все historical pinned sources сохранены.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_temporal_memory --mode preflight`
  — **exit0**. EMA analytic response/idempotent observations, warmup5updates,
  RSI20past frames без future data, physical RSI snapshot unchanged; common
  initial weights/distribution/V точно MHP01, новые3072weights0.
- First1024 rollout полностью совпал с MHP01 пообщим observations/actions/
  rewards/values/returns/advantages/log_probs/episode starts/plant rows.
  Для992 последовательных пар память пересчитана независимо из наблюдений
  и прошлого физического шага. Обе новые input projections учатся.
- Native finite-window QA:oracle25/25, actor ignores remainingtime,
  variable windows/reward sum/terminal/cut; exact next rollout/update/
  optimizer/RNG/полное environment после strict resume. Incompatible
  schemas rejected, lower/S unchanged. Temporary3072 PPO решений не main.
- Полный компактный suite `.venv/bin/python3 -m pytest -q` сCPU12/1thread/
  nice19/idle I/O — **44 passed in7.72s**, exit0; temporal_memory_pytest.log.
- Отдельная plumbing проверка stress evaluator — exit0:
  MuJoCo xfrc_applied ±0,2Н ровно2×20мс, до импульса траектории совпадают,
  знак силы правильно меняет физическую скорость; никакого resetq/v.
  Long hold3000мс содержит150шагов. Temporary265 дополнительных решений,
  обучения0. Артефактыpreflight/stress_verification.json, лог
  runs/temporal_memory_stress_preflight.log.
- Main `python3 -m scripts.train_temporal_memory --mode main` запущен
  после проверок, fresh seed0. Sources/параметры фиксируются в
  runs/temporal_memory/TM01/protocol.json. Новых часов/верхнего нет.

## 30 декабря2026 — TM01 завершён и проверен

- Main, команда с тем же CPU12/nice19/idle I/O/threads1 prefix:
  `.venv/bin/python3 -m scripts.train_temporal_memory --mode main`
  — **exit0**, success на352256, две последние mean train/dev панели25/25
  на344064/352256. Best139264:train15/15,dev10/10,test9/10;
  last352256:15/15,10/10,9/10. Oracle test10/10, lower unchanged.
  Ни критерии, ни budget/source/config по ходу не менялись.
  Лог:runs/temporal_memory_TM01.log, progress/final_summary.json.
- `.venv/bin/python3 -m scripts.evaluate_temporal_memory` с тем же prefix
  — **exit0**,88 frozen случаев best/last TM01 и MHP01, физических срывов0.
  Hold3s:control best2/2,last1/2;TM01 best1/2,last2/2.
  Pulse±0,2Н40мс:control best19/20,last18/20;TM01 best18/20,last17/20.
  После импульса устойчивый возврат скорости в допуск:18/20,18/20,
  18/20,20/20 соответственно; это отдельная метрика, не RMSE-pass.
  Лог:runs/temporal_memory_stress.log; stress.json, lower unchanged.
- `.venv/bin/python3 -m scripts.report_temporal_memory` — **exit0**.
  Независимый аудит всех352256 решений/344rollouts/10826terminals:
  max reward error1,79e−9,terminal target error7,45e−9,
  technical-cut target error5,96e−8. Проверки награды/terminal/bootstrap
  пройдены; analysis.json, return_diagnostics.json и сравнительные графики.
  Лог:runs/temporal_memory_report.log.
- `.venv/bin/python3 -m scripts.plot_temporal_memory_positions` и
  `.venv/bin/python3 -m scripts.report_temporal_memory_stress` — **exit0**,
  последовательные процессы с тем же ресурсным prefix. q берётся из
  физического column1, время изepisode_step13×20мс; канонические q/v
  проверены на постоянную скорость. PNG/SVG и manifest сохранены.
  test_movement_positions_with_references.png и stress_hold_positions.png
  визуально просмотрены:четыре moving кода с видимыми эталонами, отдельное
  удержание всехbest/last; только координаты во времени.
- Проверка zip SHA и всех source SHA — **passed** для initial/best/last
  TM01(по26sources) и best/last MHP01(по22sources). integrity.json.
  Strict loaders в main/final/stress прошли; S/lower identity сохранены.
- `.venv/bin/python3 -m py_compile src/myo/temporal_memory.py scripts/train_temporal_memory.py scripts/evaluate_temporal_memory.py scripts/report_temporal_memory.py scripts/report_temporal_memory_stress.py scripts/plot_temporal_memory_positions.py`
  и `git diff --check` — **exit0**. Generated checkpoints/data/plots
  остаются ignored (`git check-ignore` подтверждён). Полный suite44passed
  выполнен перед main; после него policy/dynamics/reward/timing sources
  не менялись. Позднее изменён только posthoc hold plot для показаbest/last.
- Итог и ограничения — [temporal-memory-results.md](temporal-memory-results.md).
  Основная train/dev приёмка пройдена; held-out test9/10 и отсутствие общего
  выигрыша EMA явно сохранены в отчёте. Возраст команды верхнего не реализован.

## 30 декабря2026 — верхний GSU01 над MHP01 без памяти

- Прочитаны README/roadmap/PPO-MUSCLE-1.0/template, до PPO создан
  [GOAL-SKILL-UPPER-01 v1.0](goal-skill-upper-protocol.md). Новый baseline
  трёх уровней: upper100мс/middle20мс/lower5мс, frozen MHP01best131072,
  lower speed50 и S/MH01. TM01 не используется. Прежние8 compact целей,
  categorical5, fresh actor/critic2×128SiLU/RMSprop/normalizedV.
- Preflight attempt1 остановился **до PPO**: comparison helper считал
  deep-copied мышцы/очереди разными по identity. Исправлен структурный
  comparator; реальные состояния не менялись. Лог сохранён.
- Preflight02 v1.0:1024 temporary PPO решений; strict reload остановил
  tuples-vs-lists contract mismatch. Checkpoint/metadata и27 исходников
  сохранены вruns/goal_skill_upper/preflight02/source_bundle. Main не было.
- До main зарегистрирована [v1.1](goal-skill-upper-protocol-v1.1.md):
  при отрицательной стоимости terminal penalty покрывает пропущенную
  capped cost оставшегося эпизода; ранний guard не становится выгодным
  способом избежать штрафов. Остальные параметры прежние. Contract
  расписания канонизирован к JSON lists. Это не сравнение PPO A/B сv1.0.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -m scripts.train_goal_skill_upper --mode preflight --output runs/goal_skill_upper/preflight03`
  — **exit0**.3072 temporary upper решений; настоящие PPO updates;
  actor игнорирует critic-only clock; categorical sampling/log_prob/entropy
  согласованы; rewards/terminal/cut проверены независимо.
  Native middle target error≤2,61e−18м,40 middle интервалов смены кодов;
  без подмены возбуждений или очередей. Exact next rollout/plant/weights/
  optimizer/RNG после strict resume; frozen identities unchanged.
- Diagnostic heuristic selection пяти тех же навыков, без обучения:
  train8/8 M0,044998,dev8/8 M0,040711, включая style≥0,80. Это не учитель PPO
  и не обученный верхний. Артефактыpreflight03/verification.json иheuristic.json;
  лог runs/goal_skill_upper_preflight03.log.
- `.venv/bin/python3 -m pytest -q` с прежним resource prefix —
  **44 passed in8.15s**, exit0; runs/goal_skill_upper_pytest.log.
  Новые test-модули не добавлялись. Compile трёх новых module/runner/reporter
  и `git diff --check` — exit0.
- Main `.venv/bin/python3 -m scripts.train_goal_skill_upper --mode main`
  с прежним resource prefix начат с **fresh seed0**, временные веса не
  перенесены. protocol.json фиксируетv1.1/sources/frozen identities/splits;
  resolved_training.json независимо извлечён изinitial.zip:1024/128/10,
  RMSprop(.99,1e−5),gamma0,9509900499/lambda.95, LR3e−4/epsilon.2,
  value coefficient.5/entropy.001/gradnorm.5/KL.03. Зафиксированы версии
  Torch2.15.0+cpu/NumPy2.5.4/MuJoCo3.17.0/Gymnasium1.4.0/SB3 2.9.2.
  Статус и последующие фактические результаты —
  [goal-skill-upper-results.md](goal-skill-upper-results.md).
- Main завершён **exit0**, stop=`success`, на **147456 upper решений**:
  train/dev16/16 подряд на139264 и147456. Best122880 сохранён по меньшей M.
  Выполнены144 rollout блока и11520 принятых minibatch updates; KL rollback0.
  Счётчики:737278 middle /2949112 lower /14745560 physics шагов;
  подготовка отдельно12545 middle интервалов. Остановка не по cap/plateau.
- Ресурсное изменение записано **до применения** в
  [goal-skill-upper-resource-addendum.md](goal-skill-upper-resource-addendum.md).
  По явному выбору пользователя `renice -n 0 -p 980601` успешно перевёл
  работающий процесс19→0 без restart. `ps -p 980601 -o pid=,ni=,psr=,nlwp=`
  подтвердил0/CPU12/1 поток; `taskset -pc 980601` — толькоCPU12;
  `ionice -p 980601` — idle. Functional sources/SHA не менялись,
  counters и RNG не сбрасывались. Запись — `GSU01/resource_events.jsonl`.
  Новый режим одного ядра с обычным CPU-приоритетом сохранён в workflow.
- Автоматическая заключительная оценка main: **best и last train8/8,
  validation8/8, test8/8**, без отказов, включая per-case S≥0,80.
  Best test M0,050526, last0,061673. Test открыт после остановки/выбора;
  он не управлял выбором checkpoint. Sampling с epsilon0,20 и seeds801…816:
  best67/128, last72/128, отказов0. Это не независимые training seeds.
  Полные результаты — `final.json` и `final_summary.json`.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 ionice -c 3 .venv/bin/python3 -m scripts.report_goal_skill_upper`
  — **exit0**, лог `runs/goal_skill_upper_report.log`. Независимый пересчёт
  на14400 frame best/last train/dev/test: goal error0, cost/reward error
  ≤1,39e−17. Проверены ZIP SHA initial/best/last,28 source SHA каждого,
  совпадение frozen identities и исходный MHP01 zip. `analysis.json`.
- Визуально просмотрены `test_step_positions.png`, `test_hold_positions.png`
  и `learning.png`: цели видимы чёрным пунктиром, best/last обозначены;
  заметные дрейф/коррекции и узкий допуск не скрыты. Три PNG скопированы
  из ignored run в `docs/images/goal-skill-upper-*.png` для постоянного
  отчёта. Полные rollouts, checkpoint и остальные plots остаются ignored;
  `git check-ignore` для best.zip и run PNG подтвердил это.
- `.venv/bin/python3 -m py_compile src/myo/goal_skill_upper.py scripts/train_goal_skill_upper.py scripts/report_goal_skill_upper.py`
  и `git diff --check` для изменённых документов — **exit0**.
  После main менялись только posthoc reporter/документация/иллюстрации;
  проверенные перед main functional sources не изменялись, повторный
  полный pytest не требовался. Результат полного suite выше:44 passed.


## 31 декабря 2026 — восстановление GSD01 без переобучения

- До первого запуска создан [GOAL-SKILL-DISTURBANCE-01 v1.0](goal-skill-disturbance-protocol.md)
  по research template с отдельным журналом. Дата30 декабря в шапке
  протокола устарела; фактический main старт31 декабря10:31 MSK записан
  в environment.json. Исходный протокол/source SHA не переписывались.
- Frozen GSU01/best122880 + MHP01/best без EMA + speed50/best. Только
  argmax/mean,0 updates PPO/D, без случайного исследования. Факторная
  сетка силы0,2/1/5/10Н × длительности10/40/200/800мс × вверх/вниз ×
  начало800/3000мс ×8 исходных целей:512 эпизодов и8 matched контролей.
- Транспорт, активационные константы, упругость, масса и периоды прежние.
  Сила через MuJoCo xfrc_applied вдольZ, без момента; qfrc мышц не подменён.
  Обёртка задаёт силу на существующем5мс интервале и сохраняет1мс подшаги.
  Никаких reset q/v, мгновенных активаций или rescue после воздействия.
- Восстановление оценивается по всем отсчётам последних500мс в2мм/10мм·с⁻¹.
  Исходная90%-приёмка/S и выходы±18мм записываются отдельно. За±18мм
  продолжается исполнение, чтобы увидеть возврат; native±250/280мм
  ограничения сохранены. Это явно зарегистрированное отличие оценки,
  не изменение GSU01 training или его прежних результатов.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/myo-matplotlib taskset -c 12 ionice -c 3 .venv/bin/python3 -m scripts.evaluate_goal_skill_disturbance --mode preflight`
  — **exit0**,23,72с,12 временных эпизодов. Сила±1Н даёт delta qacc±1м/с²,
  muscle qfrc неизменён, torque0. Все8 нулевых trace совпали побитно
  с сохранённым GSU01 best; проходят и исходный, и новый критерий.
  Доставлены+1Н×10мс и−1Н×40мс, J0,010/−0,040Н·с. Префиксные snapshots
  дают побитное совпадение20мс trace, fine5мс error≤2,86e−13; силы сняты.
  Все weights/buffers/optimizer/counters прежние. verification.json и
  source_bundle сохранены в runs/goal_skill_disturbance/preflight01;
  лог runs/goal_skill_disturbance_preflight01.log.
- `.venv/bin/python3 -m pytest -q` с тем же resource prefix —
  **44 passed in9.30s**, exit0; runs/goal_skill_disturbance_pytest.log.
  Новых тестовых модулей не добавлялось.
- `.venv/bin/python3 -m scripts.evaluate_goal_skill_disturbance --mode main`
  с тем же prefix начат после проверок: один CPU12, nice0, threads1,
  idle I/O. Протокол/parent/frozen/source hashes и версии пакетов
  записаны в GSD01; compressed traces и поэпизодные JSON в ignored runs.
  Итог после завершения — [goal-skill-disturbance-results.md](goal-skill-disturbance-results.md).

- GSD01 main завершён **exit0**,647,01с:478/512 возвратов к6с,
  native failures0, coverage exits112, все512 импульсов доставлены полностью.
  8/8 нулевых контролей проходят. Все38 source SHA, learned identities,
  optimizer и PPO counters неизменны. Main stop — полный план, не плато.
- До продления зарегистрирован [TAIL-01 v1.0](goal-skill-disturbance-tail-protocol.md):
  проверяется только дополнительное время6→12с для34 неуспехов без native
  failure, плюс8 matched контролей. Цели/силы/сети/команды прежние;6с результаты
  не заменяются поздним успехом. Повторный `.venv/bin/python3 -m pytest -q`
  с прежним prefix — **44 passed in7.89s**, exit0;
  runs/goal_skill_disturbance_tail_pytest.log.
- `.venv/bin/python3 -m scripts.evaluate_goal_skill_disturbance_tail --mode preflight`
  с прежним resource prefix — **exit0**,6,25с. Контроль и первый6с неуспех
  непрерывно исполнены до12с; совпали первые6с trace, проверены600 middle /
  2400 lower интервалов,5 кадров среднего на каждое100мс решение верхнего,
  без reset/FIFO rescue; все learned identities/optimizer/counters прежние.
- `.venv/bin/python3 -m scripts.evaluate_goal_skill_disturbance_tail --mode main`
  с тем же prefix — **exit0**,118,14с. **34/34** прежних неуспехов проходят12с,
  контроль8/8, native failures0. Это диагностическая подгруппа, не повтор
  всех512 до12с. Первые6с каждого случая совпали побитно с GSD01.
- `.venv/bin/python3 -m scripts.report_goal_skill_disturbance` с тем же prefix
  — **exit0**. Аудит520 trace:156000 отсчётов20мс и624000 отсчётов5мс;
  goal error0, cost≤1,43e−14, reward≤1,78e−15, J error0. Проверены38 source SHA,
  выбранный checkpoint SHA и все trace SHA. analysis.json, tables.md,
  четыре карты/графика. Повторён только posthoc report после улучшения
  контраста подписей и выбора иллюстрации; симуляции не повторялись.
- `.venv/bin/python3 -m scripts.report_goal_skill_disturbance_tail` с тем же
  prefix — **exit0**. Дополнительно проверены parent result SHA,40 source SHA,
  trace SHA и все префиксы6с. comparison.csv и analysis.json отдельно
  показывают34 случая. Общая первая500-мс стабилизация по512 воздействиям:
  median0,28с/max3,30с после конца силы; последнее подтверждение7,60с
  от начала задачи. Это не latency нейронной реакции.
- Визуально просмотрены force_duration_success.png, examples.png,
  tail12/continuation_positions.png: чёрная цель, парный контроль,
  интервал силы и границы6с видимы. Три PNG скопированы в
  docs/images/goal-skill-disturbance-{map,examples,tail}.png для отчёта.
  Compressed rollouts, snapshots и model weights остаются ignored.

- Финальные compile всех пяти новых Python файлов и `git diff --check`
  — **exit0**. Для новых untracked файлов дополнительно проверен
  `git diff --no-index --check /dev/null <file>`: сообщений whitespace нет
  (exit1 здесь означает наличие нового содержимого, не ошибку пробелов).
  Повторная проверка38/40 source SHA и frozen GSU01 zip — passed.
  `git check-ignore` подтвердил controls.pt, NPZ traces и tail12/final.json.
  После физических запусков менялись только posthoc plots/report и документы;
  functional/evaluation sources и приёмка сохранили зафиксированные SHA.

## Сводная методология трёх уровней — 31 декабря 2026

Добавлен [единый документ](three-level-control-methodology.md) по фактической
цепочке MKR1-speed50 → MH01/MHP01 без EMA → GSU01 и GSD01. README содержит
ссылку. Сверены протоколы, отчёты, реализация входов/action mapping, обучение
E/S, временные окна и метаданные выбранных checkpoints. Это документирование
существующих результатов; обучение, физические прогоны и pytest не запускались.

- `.venv/bin/python3` с read-only inline-проверкой Markdown и SHA:
  **41 ссылка**, включая внутренние anchors, разрешается; ошибок0.
  Проверены **4 выбранных checkpoint SHA256** из таблицы документа,
  наличие RSI-артефакта и неизменность всех **38/40 source SHA** из
  GSD01/TAIL-01 manifests. Исходники и закреплённые протоколы не менялись.
- `git diff --check -- README.md docs/validation.md` — **exit0**.
- `git diff --no-index --check /dev/null docs/three-level-control-methodology.md`
  — **exit1 без сообщений**: новый файл отличается от пустого, нарушений
  whitespace нет. Проверки не изменяли модели, optimizer или счётчики.

## Подготовка публикации исследований — 31 декабря 2026

Перед коммитом накопленной ноутбучной серии исследований:

- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 12
  ionice -c 3 .venv/bin/python3 -m pytest -q` — **44 passed in 7.82s**.
- Read-only AST/проверка состава через `.venv/bin/python3`: **496 Python
  файлов** без синтаксических ошибок; в 776 подготовленных изменениях нет
  файлов весов/rollouts/анатомии и совпадений проверенных форматов credentials.
  Шесть PNG — собственные графики верхнего и возмущений. `Untitled.ipynb`
  оставлен локальным черновиком, вне коммита; generated `runs/` ignored.
- `git diff --check` — **exit0**. Изменения компактного pytest-набора включают
  ранее порученное сокращение; в этой публикации тесты дополнительно не удалялись.
- `git fetch origin` — **exit0**, получены четыре десктопных коммита до
  `85d3ed0`. Локальная серия сохраняется отдельно перед объединением историй;
  итоговая проверка объединённого состояния записывается ниже.
- После добавления новых файлов `git diff --cached --check` сообщил только
  шесть исторических пустых строк в конце файлов (exit2); исходные байты
  сохранены, чтобы не менять архивные SHA ради форматирования.
  `git -c core.whitespace=-blank-at-eof diff --cached --check` — **exit0**.
  Состав index точно совпал с 776 выбранными путями; веса, datasets,
  notebook и generated `runs/` отсутствуют.
