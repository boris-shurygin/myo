# ASE: точная семантика зависимости rl-games 1.1.4

## Паспорт

| Поле | Значение |
|---|---|
| Study / версия / дата | ASE-REPRO-01 v1.1, 10 декабря 2026 |
| Статус | Fresh run12 декабря завершён по M-plateau589824; best393216, success gate не пройден |
| База | PPO-MUSCLE-1.0; [ASE-REPRO-01 v1.0](ase-reproduction-protocol.md) |
| Журнал | [ase-reproduction-results.md](ase-reproduction-results.md) |
| Вопрос | Проверка ASE с поведением нормировок/выборки как в pinned авторском стеке |
| Характер изменения | Совместное исправление fidelity, не причинная абляция отдельных нормировок |
| Начало | Все веса/Adam/RMS fresh seed0, прежние motion records |

Сохраняются все формулы, архитектуры, Gaussian/epsilon/latent schedule,
физика, данные, окна, rollout1024/minibatch128/aux32/epochs6, LR2e−5,
online joint update, критерии M/успеха/плато и ресурсы **версии1.0**.
Не меняются 32 CPU среды,20мс вместо30Hz и адаптация muscle dynamics.
Неизменяемая база1.0: `runs/ase_repro/main/protocol.snapshot.md`, SHA256
`09d6d0e6c77190e3fd24a670cf132441ded712d561e5b4b894a14d91454c79da`.
Ограничения интерпретации прежние: это перенос алгоритма на другой стенд,
не воспроизведение результатов humanoid с10 миллиардами переходов.

Авторский requirements закрепляет `rl-games==1.1.4`. Wheel SHA256:
`25a4442b1c2059316a685e51d1d7417ba3ab3fe74a661dafec774d54f918b6ff`.
Четыре исходных файла прочитаны из wheel **без установки** в среду;
они в ignored `data/ase_reference/rl_games_1_1_4/`, с manifest/URL/SHA.
`network_builder.py` подтверждает: initializer `default` — identity,
поэтому PyTorch default Linear из1.0 не заменяется другой инициализацией.

## Зафиксированные изменения до запуска

| Поле | v1.0 | v1.1 по rl-games1.1.4 |
|---|---|---|
| Running moments initial count | 1e−4 | 1 |
| Batch variance moments | population / unbiased=False | unbiased=True, как `input.var(axis)` |
| Промежуточные mean/variance | float64 samples | float32 batch moments, затем float64 merge |
| Нормировка input | В double, затем float | mean/var приводятся в float32, как upstream |
| Value normalization | Targets без clipping | Clip normalized targets до±5 |
| Value denormalization | Без clipping | Clip network V до±5, затем unnormalize |
| Value statistic update | Только returns | Сначала old raw V, затем returns |
| Input stats | Раз за rollout, после PPO | На каждом PPO minibatch до forward |
| D/q stats | Раз за rollout, после PPO | Current→replay→demo на каждой minibatch |
| Masked advantage SD | population | Unbiased masked SD, точная формула `normalization_with_masks` |
| Demo/replay sample | Uniform iid | Перемешанная перестановка с циклом, как ReplayBuffer |

Нормировки во время rollout остаются frozen (`set_eval` upstream);
во время optimizer updates их статистика изменяется (`set_train`). Смена
координат может влиять на PPO ratio; мы её не исправляем внутри этого
воспроизведения. KL диагностируется, автоматического rollback нет.

Это устранение расхождений с точной реализацией, не доказательство того,
что именно они вызвали плохие движения1.0. Для отдельной причинной проверки
понадобится другой протокол. v1.0 сохранён как самостоятельный interrupted
run; из его весов обучение не продолжается. Последний полный checkpoint
до SIGINT, журналы и исходники архивированы в
`runs/ase_repro/main/methodology_v1_0/`.

## Контракты и проверка

Новые отдельные runtime/runner: `vertical_ase_reference.py` и
`scripts/train_vertical_ase_reference.py`. v1.0 runtime не редактируется.
Source/dataset/physics/protocol identity проверяются strict loader.
Тест exact next rollout/update после resume применяется к обоим backend.
До PPO проверяем RunningMeanStd (update, clamp, unnormalize) и masked
advantage против исполняемых чистых классов/методов точного wheel.
Сети, losses и GAE сохраняют прежнюю formula parity проверку.

Все остальные поля, включая dataset SHA, направления/precision/coverage,
порог dev,16 fixed evaluation codes, final sampled seeds801…816,
minimum262144, patience6, significant2%, отсутствие общего cap,
наследуются из v1.0 буквально. Данные не перегенерируются, критерии не
подстраиваются под наблюдения. Upper не запускается до результата lower.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 -u scripts/train_vertical_ase_reference.py
```

Артефакты новой линии: `runs/ase_repro/reference/`, stdout
`runs/ase_repro/reference.log`. Конфигурация/источники/snapshot фиксируются
runner до первого PPO перехода. Ревизия записана до нового обучения.

## Журнал изменений

| Дата / версия | Изменение | Основание | С какого запуска |
|---|---|---|---|
|10 декабря /1.1|Нормировки и sampling по pinned зависимости|Сверка wheel выявила расхождения1.0|Fresh ASE01-reference,0 PPO; не продолжение1.0 |
