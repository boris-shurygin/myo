# Квадратичная награда AMP для ускорительного lower

**ACC-WINDOW-03 v1.0, 5 декабря2026. Run ACC-WIN03.**
База: [PPO-MUSCLE-1.0](training-protocol.md);
parent: [ACC-WINDOW-02 v1.0](acceleration-window-continuous-protocol.md).
Протокол фиксируется до запуска; прежние source-pinned файлы/результаты сохраняются.

## Паспорт

| Поле | Значение |
|---|---|
| Вопрос | Улучшит ли замена softplus reward на квадратичную AMP reward освоение ускорительных окон и калибровку V? |
| Единственный исследуемый фактор | Отображение score D в награду PPO |
| Контроль | ACC-WIN02, совпадающий cold start seed0; доступно45056 переходов до остановки владельцем |
| Новый run | С нуля, seed0; обученные actor/E/critic/D и optimizer не переносятся |
| Задача | Один lower, один прежний физический ускорительный эталон; no reference phase |
| Ограничение | Нет верхнего, нового репертуара, переноса стартов и доказательства метода для всего тела |
| Журнал | Раздел ниже и resolved configs/source snapshots в ignored runs |

## Изменение награды

Было: `min(20, 2 softplus(D/20))`.

Стало:

\[
r_{style}=\max\left(0,1-\tfrac14(D-1)^2\right).
\]

Это [AMP, уравнение7](https://arxiv.org/html/2104.02180#S5.E7), вместе с
уже используемыми LS targets real+1/fake−1. Никаких sigmoid/softmax/softplus
в **наградном пути PPO**. D−1→reward0, D0→0,75, D1→1; D≥3 тоже0.
Reward∈[0,1]. При γ0,99 верхняя граница raw V теперь100, а не2000.
Первые14 неполных окон после настоящего reset дают0, failure вычитает10.
Множители/дополнительные бонусы, цели q/v и экономия усилий не добавляются.

Гипотеза: исчезает большой постоянный reward baseline≈1,337 на fake;
меняется чувствительность награды к score около−1. Это **не гарантия**
правильного ранжирования physical error: сильно отрицательные score
клипуются в0. Журналируем долю нулевых reward и их разброс.

### D fitting/readiness сохраняются буквально

D optimizer Adam3e−4, batch128, LS loss с множителем0,5, R1=5, L2=0,01,
real11, fake7/8 replay+1/8 equilibrium, replay8192 и episode-uniform sampler
без изменений. Warmup D, budgets и plateau те же.

Чтобы изменить **только награду PPO**, readiness оставляем прежним:
reference выше equilibrium в≥90%, legacy contrast≥0,02, min1024 updates,
check128, patience6, relative objective progress0,5%. Его служебный contrast
внутри parent `quality()` вычисляется прежним softplus-преобразованием.
Это **диагностика готовности D, не награда среды/буфера/PPO**.
Замена этого QA одновременно изменила бы моменты допуска к PPO.
Новые thresholds/gates не вводим. Проверяем совпадение initial D fit
и его weights с ACC-WIN02 до начала motor updates.

## Зафиксированная постановка и сети

Полностью наследуем ACC-WINDOW-02:

- Variant4, масса1кг; physics1мс, control20мс, transport40мс,
  activation/deactivation15/50мс, series elasticity, workspace±0,28м;
  без fatigue, rescue forces и правки q/v.
- Один25-отсчётный native reference,11 упорядоченных15-интервальных окон
  по300мс; E получает прежний R101. Новых профилей/фазы/tempo нет.
- Старт q=v=0, прежние equilibrium muscle/FIFO states.
  Training продолжается через1024-командные rollout без administrative reset;
  reset только при physical failure. Mean evaluation1,2с независима от train.
- Observation143: s12+h15/0,1+valid15+R101; E/actor/critic/D и frozen body
  encoder, gradient routing и action mapping без изменений.
  Параметры32бит, forward/Beta/action/log_prob64бит.
- D/E награды заморожены во время collection/PPO; после каждого rollout
  прежний D fit. Critic/private branches, общий optimizer/KL guard и value
  normalization не меняются несмотря на выявленные ограничения.

## PPO, бюджеты и остановка

RMSprop(alpha0,99,eps1e−5,momentum0,weight decay0), rollout1024,
batch128,epochs10; γ0,99/λ0,95, clip0,2/entropy0,001/value0,5/gradnorm0,5.
Advantage/value normalization, raw V для GAE, exact Beta KL0,03 с откатом
weights+optimizer. Полностью отклонённый rollout: LR/2 до floor1e−7.

| Стадия | LR cap | k | Минимум новых переходов |
|---|---:|---:|---:|
| discovery | 3e−4 | 1 | 32768 |
| consolidation | 3e−5 | 81 | 32768 |
| acquisition | 1,5e−5 | 729 | 32768, далее до плато |
| refinement | 7,5e−6 | 729 | 32768, далее до плато |
| единственная probe | 7,5e−6 | 81 | 8192 |
| post_probe при значимом успехе пробы | 7,5e−6 | 81 | 32768, далее до плато |

Контроль каждые8192 перехода. Значимый прогресс: накопленное снижение M на2%;
плато:4 проверки без него после минимума стадии. Probe без прогресса
завершает run; повторных проб нет. Motor budget1048576, D budget1048576,
один fit32768, recovery131072 и прежние recovery rules. При смене стадии
LR не повышается; сохраняются weights/moments/RNG/value stats/global best.
Resume сохраняет все counters и plateau history, не начинает стадии заново.

M/coverage/selection неизменны: symmetric nearest-window error относительно
zero acceleration; coverage по11 reference окнам с distance≤0,5.
Успех M≤0,5, coverage≥70%, no failure, два регулярных контроля подряд.
Best: сначала меньше failure, затем M, earliest tie. Q/v не цели приёмки.
В финале strict best/last reload, два mean replay и sampled801…816.
Общий бюджет и правила не сокращаем по первому плохому контролю.

## Проверки и ресурсы

Новый opt-in module/runner и schema `myo.acceleration_window_amp.v1`;
все прежние source hashes плюс новые source snapshots. Старые checkpoints
не смешиваются с новым reward contract. Подтверждаем реальные environment
и buffer reward, freeze D/E, отсутствие timeout, strict next PPO/D resume.
Проверяем отображение−1/0/1 и clipped tails, finite gradients и Beta ratio.
Перед запуском полный pytest по AGENTS.md; команды в validation.md.

Один тяжёлый процесс: CPU12/nice19/idle I/O, Torch/BLAS threads1.
Изменения только в новых файлах. Точный resolved config/dataset identity,
версии Python/packages, RNG/FIFO/muscle states и hashes сохраняются в run.
Logger дополнительно пишет scored reward mean/std и zero fraction.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 12 nice -n 19 ionice -c 3 .venv/bin/python3 \
  scripts/train_acceleration_window_amp.py \
  --output runs/acceleration_window/ACC-WIN03
```

## Журнал

| Дата / версия | Изменение / запуск | Статус |
|---|---|---|
| 2026-12-05 /1.0 | PPO reward softplus→AMP quadratic; остальные параметры и D readiness прежние | Зафиксировано до реализации/запуска |
| 2026-12-05 /1.0 | Проверки реализации перед cold start | Targeted2 passed за6,53с; полный337 passed,1 skipped,7 warnings за384,90с; reward path/strict resume проверены |
| 2026-12-05 /1.0, ACC-WIN03 | Cold start запущен | Начальные policy/D/predictor identity совпали с ACC-WIN02; preflight1025 команд без reset, physical replay error0, Beta ratio error≤7,28e−12; initial D fitting |
| 2026-12-05 /1.0, ACC-WIN03 | Initial D fitting завершён | 15232 D updates; ready D и policy побитно совпали с контрольным ACC-WIN02 |
| 2026-12-05 /1.0, ACC-WIN03 | Общий регулярный срез40960 | M0,964187 против0,986189 у ACC-WIN02; coverage0 в обоих. Это небольшой прогресс, не освоение эталона; запуск продолжается без изменения протокола |
| 2026-12-06 /1.0, ACC-WIN03 | Полный протокол завершён | Exit0, motor_plateau на139264 motor/275968 D, около80мин; best57344 M0,958793/coverage0. Успех не получен |
| 2026-12-06 /1.0, ACC-WIN03 | Итоговая проверка | Strict mean replay и следующие1024 motor/128 D updates на двух копиях last совпали; historical source hashes неизменны. Отдельные проверочные updates не входят в обучение ACC-WIN03 |

## Итог ACC-WIN03 —6 декабря2026

Запуск завершён **по motor_plateau**, после всех четырёх основных стадий и
единственной пробы. Бюджет1048576 motor/1048576 D не исчерпан; ограничения
и критерии во время run не менялись. Фактически139264 физических перехода,
275968 D updates,4799,67с на одном CPU. Ускорительный эталон **не освоен**.

| Завершённая стадия | Motor transitions суммарно | LR в конце стадии | k | M без шума | Coverage |
|---|---:|---:|---:|---:|---:|
| discovery | 32768 | 3,75e−5 | 1 | 0,966482 | 0% |
| consolidation | 65536 | 1,5e−5 | 81 | 0,959556 | 0% |
| acquisition | 98304 | 7,5e−6 | 729 | 0,959649 | 0% |
| refinement | 131072 | 7,5e−6 | 729 | 0,960367 | 0% |
| probe | 139264 | 7,5e−6 | 81 | 0,959465 | 0% |

Фактические LR ниже caps из-за плановых whole-rollout KL backoff; при
переходе к следующей стадии rate не повышался. Принято5978 PPO minibatch
updates, зарегистрировано78 KL rejections. На acquisition/refinement
принято395/721 из максимально возможных2560 на каждой; KL stop прекращает
оставшиеся minibatches, а не означает, что все они были проверены и отклонены.
В probe принято640/640, но значимого улучшения M не произошло.

### Сравнение с softplus

Одинаковые initial weights/seed0, body predictor, reference и правила
протокола; initial D fit15232 updates и ready weights совпали побитно.
Реализованное число обновлений и backoff могут различаться как следствие
разных reward/траекторий. Последний **общий регулярный** бюджет —40960:
ACC-WIN02 был остановлен владельцем на45056, а не доведён до плато.

| PPO reward | M на40960 | Coverage на40960 |
|---|---:|---:|
| Прежняя softplus, ACC-WIN02 | 0,986189 | 0% |
| Квадратичная AMP, ACC-WIN03 | 0,964187 | 0% |

На общем срезе M ниже примерно на2,23%, но освоения нет в обоих случаях.
Результат ACC-WIN03 после139264 нельзя приписывать формуле как matched
сравнение с остановленным на45056 контролем. Это один seed/один профиль,
не оценка устойчивости метода на множестве запусков или на всём теле.

| ACC-WIN03 checkpoint | Шаг | Mean M | Mean coverage | Sampled M, seeds801…816 | Sampled успех |
|---|---:|---:|---:|---:|---:|
| Selected best | 57344 | 0,958793 | 0% | 4,028941 | 0/16 |
| Last | 139264 | 0,959465 | 0% | 3,697633 | 0/16 |

Средняя sampled coverage1,14% у обоих; physical failures0. M=1 соответствует
нулевому ускорению в принятой нормировке. Итог остаётся близким к этому
ориентиру; требуемые M≤0,5 и coverage≥70% не достигнуты. Q/v по-прежнему
не входят в reward, selection или приёмку нижнего.

### Что произошло с наградой и критиком

| Стадия | Mean scored reward | Std | Доля нулей |
|---|---:|---:|---:|
| discovery | 0,006362 | 0,052028 | 50,02% |
| consolidation | 0,022694 | 0,135268 | 49,09% |
| acquisition | 0,000300 | 0,000630 | 46,69% |
| refinement | 0,000406 | 0,001397 | 45,58% |
| probe | 0,002105 | 0,012109 | 52,23% |

Всего139250 scored окон: mean0,007126, std0,070935, нулевых48,10%,
диапазон0…0,999988. Общая средняя скрывает короткие всплески: первый
rollout после перехода к k81 дал mean0,703737, последующие вернулись
к гораздо меньшим значениям. Это не устойчивое освоение движения.
Переходы к другому k и последующие D/actor updates не разделены отдельным
причинным опытом; конкретный механизм всплесков этим run не установлен.

Raw V во всём run−40,22…17,13, на стадии acquisition —примерно
−0,22…0,30, в refinement−0,18…0,26. Прежнего взрыва V нет; верхняя граница
допустимого return100 не нарушалась. **Малый масштаб V не доказывает его
калибровку**: отдельного измерения длинного observed return новым отчётом
не проводили. Обновлённая формула убрала большой постоянный reward baseline,
но одной этой замены в данном опыте оказалось недостаточно для навыка.

Все136 D fits прошли прежний readiness. Это подтверждает исполнение
протокола подготовки D, но не правильное ранжирование физических ошибок.
На scored окнах около половины reward клипуется в ноль; полезность оставшейся
вариации для policy gradient требует отдельной проверки. Ни «PPO вообще
не способен», ни «вся причина только в D» этим результатом не доказано.

![Обучение: M, coverage, raw V и награда AMP](../runs/acceleration_window/ACC-WIN03/analysis/training_comparison.png)

Raw V разных runs показан вместе для масштаба; награды/границы return у них
разные. Пунктир100 относится только к AMP. График не является проверкой
точности V относительно наблюдённой будущей отдачи.

### Проверки и артефакты

- Сбор139264 команд прошёл без timeouts, resets или physical failures;
  одна физическая episode длительностью2785,28с. Только первые14 окон
  неполны и не оцениваются. Evaluation остаётся отдельной пробой1,2с.
- Strict reload best/last и два mean replay совпали точно; sampled панель
  сохранена отдельно. Maximum scalar/batch likelihood ratio error5,82e−11.
- На двух копиях actual last совпали следующие1024 PPO/128 D updates:
  weights, оба optimizers, физика/FIFO/history/replay и audit. Оригинальные
  checkpoints/счётчики ACC-WIN03 не продолжались и не перезаписывались.
- Historical source manifests ACC-WIN02 и ACC-WIN03 совпали с файлами;
  снимки initial protocol/config/packages/RNG сохранены в run. Полный suite
  перед запуском:337 passed,1 skipped; после него runtime не менялся.

Ignored `runs/acceleration_window/ACC-WIN03/`: `summary.json`,
`updates.jsonl`, `discriminator.jsonl`, checkpoints/metadata, source snapshots,
mean/sample evaluations, `training.log`, `pytest-full.log`,
`analysis/report.json`, PNG/SVG и helper `analysis/plots.py`.
Команды финальных проверок —в [validation](validation.md).
