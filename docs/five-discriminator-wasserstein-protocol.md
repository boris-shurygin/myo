# FIVE-D-WASSERSTEIN-01 v1.0

23 декабря 2026. Зарегистрирован до fitting.
База: [PPO-MUSCLE-1.0](training-protocol.md), источники:
[K5C01](five-skills-continuation-results.md),
[FD02](five-discriminator-degradation-results.md),
[WASABI, §§3.1–3.3/4.1](https://proceedings.mlr.press/v205/li23b/li23b.pdf).
[Журнал и результаты](five-discriminator-wasserstein-results.md).
Статус при регистрации: подготовлен. Это **D-only** исследование.

## Вопрос, фактор, ограничения

Улучшает ли Wasserstein loss физический порядок награды при тех же
весах на старте, кодировщике, training data, Adam state и регуляризации?
Единственный fitting фактор —LS против Wasserstein. Дополнительный
аналитический фактор —AMP mapping против affine-normalized raw score;
для него fitting повторно не выполняется.

Это WASABI-inspired постановка, **не точная репликация**. Сохраняем
наши Adam/R1/сети/conditional codes вместо совместной замены на параметры
статьи. Native R1=0,005 и weight penalties —практическая регуляризация,
не строгая гарантия1-Lipschitz. Нельзя приписывать результат всему WASABI.
PPO/actor/critic/E/lower updates=0. Шум, новые negatives и ranking labels
не добавляются. Приёмка моторных политик не меняется.

## Фиксированная постановка

- Parent:`runs/five_skills/K5C01/main/{best,last}.zip`,237568/524288
  middle transitions. Два разных frozen состояния, **не два training seed**.
  Native loader проверяет прежние source/data/physics/checkpoint contracts.
- В каждом parent два clone D с одинаковыми весами и скопированным native
  Adam состоянием. Нет сброса moments/counters. Результаты сохраняются
  отдельным D-only schema, несовместимым со старым motor loader.
- D32+z8→2×128SiLU→linear; E42→2×128SiLU→unit8 fixed; actor/critic2×128,
  lower2×32, входы/action mapping/истории прежние. D видит16 newest-first
  q/v кадров/300мс, масштабы0,05м/0,1м·с⁻¹ иодин fixed canonical z наidentity.
- Стенд1кг/2×80Н, physics1мс/lower5мс/middle20мс, transport40мс,
  activation15/50мс, независимая series elasticity, fatigueoff.
  Вэтом опыте новой физики не исполняем: используем проверенные FD02 окна.
- Training positives —native train bank390 окон (5 навыков×3 контекста×26).
  Generated negatives —только saved parent replay8192 (pending пустой).
  Wrong-code negatives —те же реальные окна сдругим из4 кодов.
  Dev bank260 окон никогда не участвует вgradient updates.
  FD02 synthetic/physical/actual окна не входят вfitting иликалибровку.
- Sampler:128 positive сreplacement,128 wrong-code наэтихже h,64 replay.
  Локальный CPU Torch generator seed4103;для LS/W одногоparent одинаковые
  индексы/кодовые перестановки накаждом update. Parent replay разный,
  поэтому сравниваем loss причинно внутриparent, ане дваparent между собой.

## Loss, optimizer иreward

Обозначения:p=D(real,z),w=D(real,wrong_z),g=D(replay,replay_z).

```
LS: 0.5*(mean((p-1)^2) + 0.5*(mean((w+1)^2)+mean((g+1)^2)))
W:  0.5*(-mean(p) + 0.5*(mean(w)+mean(g)))
regularizer, одинаковый:
  0.005*mean(||∂p/∂h||²)
  +0.01*||D.head.weight||²
  +1e-4*sum(||weight_matrix||²)
```

Adam native lr3e−4/betas0,9/0,999/eps1e−8/weight_decay0;
gradient norm clip5. LR-backoff/расписаниеPPO/entropy/k отсутствуют.
Native parent D/PPO counters сохраняются вprovenance; новые D updates
считаются отдельно. Loss finite иweights finite проверяются каждыйupdate;
численная ошибка останавливает отдельную ветвь сявной причиной.

Для каждого D, включая исходный, два способа оценки техже окон:

1. Исторический AMP:`max(0,1-(D-1)^2/4)` —диагностический контроль.
2. `r=(D-mu)/max(std,1e-6)`,гдеmu/std вычисляются только наfixed parent
   replay8192 при данныхвесахD. Калибровка фиксируется для всей панели.
   Это offline аналог running reward normalization, **не** нормировкаV.

W scores не привязаны к±1, поэтому AMP(W) не является рекомендованной
награды; нужен для демонстрации эффектаmapping. Динамические mu/std
поPPO rollout здесь не внедряются. Не интерпретировать reward каквероятность
иликаждыйD score какрасстояние доэталона.

## Бюджет, контроль ивыбор результата

По32768 новыхD updates наветвь;4 ветви последовательно,всего131072.
Одинаковый фиксированный бюджет —явное отличие отранней остановки
native readiness QA:иначе сравнение loss смешалосьбы сразным fitting.
Остановка `comparison_budget`, **не** plateau ине motor success.
Recovery/новые LR/R1/шум после cap вэтойверсии не предусмотрены.
Стандартные PPO budgets/stages неиспользуются,т.к.PPO=0.

Оценки на0/256/1024/4096/8192/16384/32768 updates. Сохраняем каждое
состояние D/Adam/sampler RNG/count иметрики,не выбираем случайный удачный
checkpoint поизвестной physical панели. Primary сравнение —**последние32768**;
кривая обучения показывает устойчивость/неустойчивость промежуточного эффекта.

## Оценка игипотезы

Те же FD02 полные675 physical branches,1755 synthetic points и50 actual
executions;65 180 окон. Сравнение соседних уровней —внутриskill/context/
kind/phase,velocity RMSE gap≥0,1мм/с. Для affine reward tolerance1e−4;
дополнительно raw D порядок сtolerance1e−8,чтобы калибровка невыдавала
искусственную смену порядка. AMP порядок —прежний tolerance1e−4.

Primary:fast_up slowdown,39 допустимых физическихпар. Показываем
correct/inverted/flat ивсе5 context curves. Secondary —теже показатели
длявсех5 навыков/трёх типов искажений,нулевые reward,масштабD иgradients.
Правильные коды:top1 score своегоz противвсех4wrong_z накаждомdev окне;
показываем accuracy помимоdev family иscore gaps вreplay std единицах.
Нативные QA signs ±1/W не сравниваются какобщий readiness gate.

Признакперспективности дляследующегоPPO исследования (не motor success):
уW final ≥80% correct fast_up slowdown пар,≤10% inversions;
вкаждомdev навыке correct-code top1≥90%;physical correct rate ниодной
семьи нехуже matched LS affine больше чемна10 процентныхпунктов.
Показываем также сравнение сисходнымD,чтобы улучшение отдополнительных
updates невыдать заэффект W loss. Успех в1parent непереносим автоматически
на2й;неудача неявляется доказательством невозможности WASABI.

## Проверки иресурсы

Preflight:один LS update совпадает своспроизведённым native loss/update;
дляLS/W save/reload сохраняетD/Adam/RNG иточныйследующийupdate;
изменяется толькоD,родительскиеweights/E/lower иисходные файлы прежние.
Короткие behavioral tests защищают направлениеW gradient иисчезновение
AMP clipping безинверсии affine порядка. Новое full-suite выполнение
фиксируется вvalidation.md,включая известные sandbox ограничения.

Один headless process CPU12/nice19/ionice idle/threads1;короткие probesCPU13.
Generated outputs только ignored `runs/five_D_wasserstein/W01`,безоблака.
Строгий reload D-only checkpoints иповторныйпересчёт final scores обязательны.
Source/protocol/parent/data/panel SHA,versions,optimizerstate/RNG,hashes
до/после иactual commands сохраняются. Никаких замен native checkpoints.

## План ижурнал

| Run/arm | Версия | Parent | Fitting loss | Новых D updates |
|---|---|---|---|---:|
|W01/best_ls|1.0|K5C01 best|LS|32768|
|W01/best_w|1.0|тотже|Wasserstein|32768|
|W01/last_ls|1.0|K5C01 last|LS|32768|
|W01/last_w|1.0|тотже|Wasserstein|32768|

Журнал фактических запусков —в[отчёте](five-discriminator-wasserstein-results.md).
Изменения:v1.0 —новое matched D-only исследование;все overrides выше
зарегистрированы доfitting. Дальнейшие изменения требуют новойверсии.
