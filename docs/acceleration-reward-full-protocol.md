# PPO-RECIPE-01: полный прогон выбранной неподвижной награды

**ACC-REWARD-PPO-01 v1.0, 6 декабря2026.** База PPO-MUSCLE-1.0;
parents DATA/FIT/REG/UPDATE/VALUE-01. Протокол до APF01.
Запуск разрешён только после пройденного VALUE-01 gate.

## Вопрос и границы

Превратится ли локально полезная комбинация reward+калиброванный V в
выученное ускорительное поведение при длительном PPO? Это проверка
**совместного рецепта**, не one-factor causal сравнение с ACC-WIN03.
Кандидат выбран по отдельным исследованиям, scope —один native skill,
variant4 и прежний state/action интерфейс. Не заявляем полный ASE/CALM.

Новый изолируемый практический риск —насколько полезная фиксированная
reward переносит много последовательных actor updates. D **не** доучиваем:
ранний checkpoint нельзя незаметно превратить в тысячи warm-start fits.
Это статический learned reward, не полная adversarial alternation.
Если policy эксплуатирует D, это обнаруживается внешней acceleration M,
а не объявляется успехом по reward. Online refresh D —отдельный будущий
фактор. Не добавляем safety torques, q/v targets или reference phase.

## Initial state и сети

- Parent actor —ACC-WIN03 **last139264**, не выбираем самый удобный parent.
- Reward D/encoder —победитель UPDATE-VDB-01 с source/hash identity;
  ожидается finite128, фактическое значение фиксируется в resolved config.
  Используется весь frozen reward encoder, а не произвольный current code;
  его output сверяется с code, использованным в D pretraining.
- Critic —critic-only8192 checkpoint VALUE-01 для last. Actor hash обязан
  совпасть с parent; исходные actor optimizer moments сохранены. Ни один
  local PPO update из диагностик не выдаётся за начальную обученную policy.
- Физическое состояние/FIFO/activation —полный saved actual parent state;
  продолжаем его. Evaluation дополнительно из equilibrium, reset только
  физического probe не подменяет training state.
- Сети/наблюдения143, excitation2, beta64 likelihood и ValueHead —unchanged.
  Actor E может обучаться как раньше; frozen reward E остаётся неизменным.

## PPO и наблюдённые цели V

Actor GAE gamma=.99/lambda=.95; остальные PPO optimizer/batch/clip/entropy/
VF coefficient/grad norm/exact KL/backoff —PPO-MUSCLE-1.0.
Один блок:1024 команды с обычным rollout buffer, затем2048 **реальных**
sampled команд той же frozen policy для labels V. Actor advantages GAE
считаются стандартно при первом rollout, будущие actual outcomes не
входят в наблюдение. VF targets заменяются observed MC return первых1024,
без собственного V bootstrap; это соответствует matched VALUE-01 arms.
2048 команд не оптимизируются актором, но **полностью считаются** в
physical/motor budget и продолжают физику перед следующим блоком.
Policy обновляется только после всех3072 команд, D неподвижен.

Если случился настоящий physical terminal, reward−10 и discounted return
обрывается, следующий episode reset физический, без ложного time limit.
Missing positive MC tail≤100×gamma^2048. Каждый блок хранит фактические
done flags; нельзя распространять return через failure/reset.

## Warm-start schedule / бюджет / плато

Новый study начинается с acquisition, потому что actor уже обучался;
discovery/consolidation с широким k1 не повторяем. Это явный override
для warm start, а не заявление об обучении с нуля.

| Стадия | LR cap | k | Минимум новых physical transitions |
|---|---:|---:|---:|
| acquisition | 1,5e−5 | 729 | 32768 |
| refinement | 7,5e−6 | 729 | 32768 |
| exploration probe, один раз | 7,5e−6 | 81 | 8192 |
| recovery, только если probe помогла | 7,5e−6 | 81 | 32768, затем до плато/успеха/бюджета |

Начальный LR=`min(parent LR, phase cap)`, далее не повышаем. Если целый
PPO round rejected, LR/2 до floor1e−7. Все counters parent139264 и D275968
сохраняем отдельно от новых policy/physical/critic updates. Ранняя reward
имеет собственный pretraining count из source; не объявляем её обученной
на275968. Main actor num_timesteps не сбрасываем.

Cap новых physical commands1048576, включая lookahead; блоки3072 не
делим, поэтому остаток меньше блока разрешён. Evaluation nominal8192,
на ближайшей следующей границе полного блока (overshoot≤3071). Это
заранее заданное округление, а не скрытое изменение бюджета. Minimum
stages также пересекаются только на полном блоке.

2% cumulative progress,4 stale regular checks после minimum stage;
refinement→одна probe. Probe без≥2% progress заканчивает run по
motor_plateau. Успех на двух consecutive regular evaluations завершает
раньше. Budget не называется plateau; interrupt сохраняется отдельно.

## Внешняя приёмка и best

На каждой evaluation60 mean commands из **двух** состояний: equilibrium
и текущий saved actual train state. Второй обязателен после выявленной
AWA04 ошибки «из покоя нормально, из train states самоподдерживаемые
колебания». Это явное дополнение против конкретной регрессии, не требование
положения/скорости или новой точности ускорений.

Primary M —max прежней window M этих2 случаев; coverage —min. Порог M≤0,5,
coverage≥70%,physical failures0 в обоих. Best: сначала меньше failures,
затем меньше primary M,earliest tie. Дополнительно показываем оба M
отдельно: старый q0-M сопоставим с историей, новый max нельзя выдавать
за прежнюю метрику. Training reward/V и RMS a —диагностика, не приёмка.
Final best/last: strict reload/replay и sampled seeds801…816 из q0/actual.

## Воспроизводимость / проверка

Один CPU12/nice19/idle I/O/threads1. New opt-in runner
`scripts.train_acceleration_reward_recipe`; generated outputs ignored
`runs/acceleration_reward_studies/APF01`. Новый schema
`myo.acceleration_reward_recipe.v1`, сохраняются физика/history/FIFO,
оба optimizer, RNG, stage/plateau/relative counters, identities D/E/V,
source hashes. Старый loader обязан отвергнуть этот новый контракт.
Нельзя менять original runtime/runner hashes. До полного запуска:
behavioral smoke строгого save/load и terminal-aware MC targets,
затем полный pytest suite; команды/results в validation.md.
Дополнительный `--preflight` останавливает отдельный запуск после одного
полного3072-command блока с теми же параметрами. Его stop reason
`preflight_complete`, не success; финальная sampled16 панель не выполняется.
Основной APF01 снова стартует из указанных parent/V/D, а не из smoke weights.

## Журнал

| Run | PPO physical budget /D | Статус |
|---|---|---|
| APF01 | ≤1048576 /0 | Запуск после пройденного VALUE gate, smoke и полного pytest |
| Preflight1 | Fixture only | Найден duplicate `reward_mean` при сборке audit dict; исправлено до полного запуска, алгоритм/параметры не менялись |
| Preflight2 | Fixture only | Fixture не содержала обязательный `study.events`; добавлено как в настоящем runner, параметры не менялись |
| Preflight3 | Один полный блок,3072 commands | Запланирован до APF01; найденное при review дублирование `commands` в log dict устранено до запуска |
| Preflight3 result | 3072 /0 D | Завершён за19,47с, strict reload mean прошёл; это не рабочий lower |
| Preflight4 | Тот же блок после metadata-only уточнения | Contract явно хранит actual training context и hashes импортируемых diagnostic helpers; параметры не меняются |
| Preflight4 result | 3072 /0 D | Завершён за19,52с; final source version, strict load mean прошёл |
| Full pytest | — | 340 passed,1 skipped,7 warnings за386,36с; до APF01 |
| APF01 training stop | 116736 /0 D | `motor_plateau`,2449 accepted PPO minibatches,627,47с до финального replay; best M42,2435 на76800, last97,2816; coverage0. Фиксированная reward не дала освоения |
| Final strict replay | Best иlast; mean+16 sampled seeds,2 contexts | Load/hash/replay прошли, failures0; освоения нет в обоих режимах |

## Результат APF01

Actor обучался на38912 transitions; ещё77824 реальных команд нужны для
MC labels и включены в116736. Не исчерпан cap1048576: остановка по
заранее заданному motor plateau после refinement, полезной probe и
неудачного recovery. Probe на76800 уменьшила primary M с64,178 до42,243;
последующего≥2% cumulative прогресса не было.

| Policy | Mean q0 M | Mean actual M | Sampled q0 M, среднее16 | Sampled actual M, среднее16 | Coverage /failures |
|---|---:|---:|---:|---:|---|
| Start | 0,95946 | 64,1784 | Не измерялось этим final panel | Не измерялось | 0 /0 |
| Best76800 | 0,95681 | 42,2435 | 3,42490 | 45,2463 | 0 /0 |
| Last116736 | 0,95159 | 97,2816 | 3,38738 | 101,1254 | 0 /0 |

Из equilibrium mean policy почти стоит: RMS a≈0,010м/с². Из actual
состояния best/last поддерживают RMS a1,886/2,814м/с². Значит, это
не освоенный эталон, даже если отдельно снизились колебания или reward
в train выросла примерно0,06→0,49. Raw q0 reward включает14 warmup
нулевых шагов; её нельзя напрямую сравнивать с all-valid actual reward.

Локальная полезность раннего D и prefit V **не перенеслась** в успешный
длинный frozen-reward run. Для проверки одного оставшегося фактора создан
[ONLINE-01](acceleration-reward-online-protocol.md): малый D refresh между
PPO rounds, остальные initial conditions/параметры неизменны. Исторический
ACC-WIN03 не является matched control этой комбинации.

## Изменения

| Версия | Изменение | Намерение |
|---|---|---|
| 1.0 | Полная проверка комбинации | Проверить длительное обучение с неподвижной пригодной reward и observed VF targets |
