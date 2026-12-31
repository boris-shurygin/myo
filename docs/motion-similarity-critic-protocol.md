# MOTION-SIMILARITY-CRITIC-01 v1.0

25 декабря2026. Зарегистрирован до новых gradient/simulation probes.
База PPO-MUSCLE-1.0 и шаблон research-protocol-template.md.
[Результаты/журнал](motion-similarity-critic-results.md).

## Вопрос

Был ли critic MP02 заморожен/перенесён из прежнего обучения? Если он
обновлялся, может ли тот же critic учиться на измеренных returns, и какие
labels ему давало bootstrapping? Это диагностическое critic-only исследование,
не новый PPO motor run и не изменение завершённого MP02.

## Неизменные условия и входы

Физика/lower/E/actor/reward — strict frozen family MP02 late139264,
runs/motion_similarity_ppo/MP02/signal_audit_last/family_best.zip.
Подробный контракт — MOTION-SIMILARITY-PPO-01 v1.1. Две мышцы80Н,1кг,
series elasticity,physics1мс/lower5мс/middle20мс,transport40мс,
activation15/50мс. Critic state18+detached code8→2×128SiLU→raw V;
нет clocks, новых observations, future outcomes на входе.
Future реальные rewards разрешены только как offline critic labels.

Используются ранее исполненные24с returns (long_return_audit/results.json):
контекст fast_up train1, q-команда−2σ/mean/+2σ один раз, затем frozen stochastic
policy, seeds9001…9003. Это локальные пробы, не новый test всего репертуара.
Ранее MC данные здесь не независимый prospective test, а диагностический
контрпример. Новых длинных симуляций не требуется.

## Порядок проверок

1. Initial/best/last веса трёх arms и parent: hash/deltas critic и actor;
   свежий critic совпадает между arms, отличается от parent. Runtime
   requires_grad/optimizer membership/RMSprop state и ненулевой value-only
   gradient. На копии один optimizer step; actor/E/reward/lower неизменны.
   Проверить, что detach z не отсоединяет value trunk/head.
2. Offline динамика всех saved rollout: raw V, return targets, bootstrap
   вклад на timeout, first bound violations при r≤1/gamma.99, explained
   variance относительно собственных labels. Не приписывать EV качеству MC.
3. Replay первых30 переходов каждой из9 прошлых long branches, чтобы собрать
   causal observations. Должны совпасть actions/rewards/q/v; исходные24с
   rewards не меняются. Всего270 replay+15 preparation decisions,0 PPO.
4. Для состояний после первых1…29 действий сформировать два вида labels:
   **TDλ30** — прежние rewards+frozen raw V, gamma.99/lambda.95, bootstrap
   на старом конце окна; **MC24** — оставшаяся сумма реально исполненных
   rewards до24с без V. Общие observations/actions/политика.
   Tail абсолютного return≤110*gamma^(1200−29)<0.001; учесть его при выводах.
   После первой команды будущие действия выбирались из frozen policy,
   поэтому не путать forced-first Q с V следующего состояния.
5. Два critic-only fits от одной late сети и её RMSprop states.
   Единственный сравнительный фактор — labels. Train seeds9001/9002,
   dev9003; все три offsets, episode groups раздельны по stochastic future.
   Эти группы имеют общий исходный state: это проверка локальной калибровки,
   не обобщение на новые физические положения.

## Отличия от PPO default

| Параметр | Значение и причина |
|---|---|
| Actor/E/lower/S/D | Frozen; motor PPO updates0 |
| Optimizer | Существующий late RMSprop critic state, alpha.99/eps1e−5/momentum0 |
| LR |7.5e−6 фиксирован; проверка label пригодности, не LR sweep |
| Loss |.5*mean((V−label)²)/parent value_scale², градиент norm≤.5 |
| Value stats | Не меняются; общие late scale/mean, чтобы изолировать labels |
| Minibatch |64, permutation seed7100, одинаковая последовательность для arms |
| Максимум |2048 critic minibatch updates/arm, minimum512 |
| Контроль |initial и каждые128 updates; dev native-label MSE и MC RMSE отдельно |
| Plateau |4 контроля без накопленного1% улучшения собственного dev label MSE послеminimum512 |
| Best |Минимум собственного dev label MSE, первый при равенстве |
| Success |Заранее не объявляется полным motor success; показать абсолютную MC ошибку и paired order |
| Sampling |Новых action distribution/noise schedule нет; replay старых actions |
| Ресурсы |Один heavy CPU12,nice19,threads1; headless/local |

Критерии label order измерять по одному и тому же next state для±2σ/0
(до физического эффекта40мс), а не только по общему offset V.
Показать initial/best/last, gradients/изменения весов, fixed labels и MC
ошибки обоих fits. Правильный local fit не считается исправлением PPO.
Любое изменение плана — новая версия до затронутого действия.

## Журнал запусков

C01 — код/runtime/weights/labels audit и две critic-only копии; не запущен.
Все исходные MP02/MC/S/lower артефакты только читаются. Новый output:
ignored runs/motion_similarity_critic/C01. protocol.json хранит источники,
хэши parents/data и параметры. После run — validation.md и отчёт.
