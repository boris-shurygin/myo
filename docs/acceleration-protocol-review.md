# Ускорительный lower: базовая серия по фиксированному протоколу

[ACC-POINTWISE-03 v1.0](acceleration-pointwise-protocol.md): новый отдельный
опыт по решению владельца — пошаговая нормировка ошибки на
`max(abs(a_ref),0,03м/с²)` одновременно в награде, M и приёмке.
Исторический ADS01-L1 пересчитывается той же метрикой; новый bank-stage
стартует из того же ADS01-L0 best. Прежние physics/data/architecture/PPO
не меняются. Завершён по плато на909312 total /286720 новых: mean dev2/27,
test1/27. Test M2,3715→0,8747 по общей новой метрике, абсолютный mean case
RMSE0,0754→0,0597м/с². Частичный прогресс, не готовый lower; D/upper не учили.
[Журнал и сравнение](acceleration-pointwise-results.md).

[Новая постановка,7 декабря: ACC-DIRECT-STYLE-01](direct-acceleration-style-protocol.md).
Завершена 8 декабря на L1 по плато: один native профиль освоен mean policy
(NRMSE0,266), девять профилей из разных состояний —нет, dev/test1 из27.
Без D проблема lower остаётся; D/upper этой ветки не запускались.
Lower получает прямую квадратичную a-error reward; q/v D за300мс относится
к следующему task+style upper. Отдельная ветка без latent encoder, с явными
заданными a-previews0/40/80мс. [Журнал и достигнутый этап](direct-acceleration-style-results.md).

[Отдельное декодирование code+phase, ACD01](acceleration-code-decoding-results.md):
из frozen кодов прежних policy удалось восстановить ускорительные задания.
Single NRMSE≈0,032; nine code0,039 /one-hot0,037 /без кода0,933.
Это supervised readout,0 новых PPO/D updates; не новый моторный lower
и не исправление phase-free policy. Протокол и полный журнал сохранены.

[Серия10 отдельных протоколов](acceleration-reward-study-results.md)
завершена: data, D fit, noise/VDB, actual actor updates, V calibration,
frozen/online PPO и независимые replays. Online refresh дал устойчивое
частичное исполнение; короткая1,2с оценка скрывала startup4–9с. Общая
панель16 states показывает отсутствие переноса. Ранний простой D и
prefit V полезны локально, но единого готового training protocol пока нет.
Прежние runs и критерии сохранены, итоги не переименованы в success.

[Проверка награды D и VDB, AWR01–03](acceleration-discriminator-geometry-audit.md):
вычислительной ошибки reward не нашли; локальный порядок не исправляется
float64. В данных есть отдельный дефект: real11 переоценивают середину
конечного clip и все имеют отрицательное mean a. Это несовместимо с exact
stationary matching непрерывной bounded физики. Но commanded physical
repeats проходят прежнюю M/coverage, поэтому невозможности задачи нет.
D-only VDB поднял reward без устойчивого улучшения local forks; target KL
не достигнут. В этом аудите полный PPO с VDB не запускался. На том этапе
следующим предлагался positive corpus непрерывных переходов; последующие
результаты DATA/REG и full PPO перечислены в новой сводке выше.

[Новый разбор ACC-WIN03, AWA01–05](acceleration-window-amp-debug.md#результаты-awa0105):
оценка из покоя скрывала самоподдерживаемые колебания из реальных training
states. Физика с постоянной командой затухает; с mean feedback —нет.
Отдельно подтверждены ошибки V и недостаток D reward на физических forks.
Сравнение GAE/MC/baselines/physical labels проведено локальными native PPO
updates; нового обученного lower не получено, исходный run не возобновлялся.
Initial weights гасят те же возмущения; режим локализован в consolidation,
между32768 и57344, при росте чувствительности к acceleration history.

[ACC-WINDOW-03: квадратичная награда AMP](acceleration-window-amp-protocol.md)
завершён6 декабря2026 по motor_plateau:139264 motor/275968 D updates.
Меняли только отображение score D в reward PPO; LS loss/readiness D прежние.
На общем40960-step срезе M0,964187 против0,986189 у softplus;
best нового run0,958793/coverage0. Эталон не освоен. Нулевых reward48,10%,
прежнего взрыва raw V нет. Полный ход, ограничения и проверки —по ссылке.

[ACC-WINDOW-02](acceleration-window-continuous-protocol.md) остановлен
владельцем на45056 переходах: best M0,986189, coverage0.
Убран только training reset1,2с; V не взрывается как раньше, но остаётся
завышенным относительно награды. [Следующий разбор](acceleration-window-continuous-debug.md)
проверяет калибровку V/GAE без возобновления motor/D обучения.

[Последующая диагностика расходимости](acceleration-window-debug.md)
изолировала feedback критика: на fixed data при неподвижных actor/E/D
собственный terminal V разгоняется417→24041. Подстановка наблюдённого
продолжения даёт144 против реальной отдачи≈133. Ни двойного bootstrap,
ни ошибки affine value normalization не найдено. Отдельно измерен почти
плоский D reward на on-policy окнах; таблицы/графики по ссылке.

**Линия с фиксированной фазой закрыта5 декабря2026 решением о смене
постановки.** [Итог исследования](acceleration-phase-study-conclusion.md)
сохраняет отрицательные и положительные результаты и их ограничения.
Следующий протокол — [ACC-WINDOW-01 v1.0](acceleration-window-protocol.md):
300-мс окна ускорений без reference phase. ACC-WIN01 завершён по motor_plateau
на139264: best M0,564941/coverage36,36%, успеха нет. Выявлена расходимость
raw V через time-limit bootstrap; графики и диагноз —в новом протоколе.
Незапущенный полный PPO ACC-D-LS-02 снят с плана; ниже исторические
протоколы и фактические результаты, без возобновления старой линии.

[Проверка фазового сдвига ACC-TIME-ALIGN-01](acceleration-time-alignment-audit.md):
временное несовпадение может сделать верную форму хуже неподвижности
по прямой acceleration MSE. Frozen D по суммарному return в проверенной
панели всё же предпочёл движение. Best/last не исправились одним
выравниванием; время не объясняет все проблемы. Нового обучения не было.

Проверка влияния награды на обучение:
[ACC-REWARD-UPDATE-01 v1.0](acceleration-reward-update-audit.md).
На одинаковых on-policy данных physical-MC улучшает sampled исполнение8/8,
D-MC4/8; штатный D+GAE4/8 и в среднем ухудшает. Есть локальное
свидетельство недостатка награды, но50% инверсий не означают случайность
всего policy gradient. Подготовка D до минимального loss не заменяет
проверки реальных updates; исторический baseline ниже сохранён.

Последнее запланированное продолжение старой серии: [ACC-D-LS-02 v1.0](acceleration-discriminator-training-protocol.md).
К исходному baseline добавлены LS loss и новый протокол подготовки/обновления
D. D-only шаг выполнен на ready/last: по32768 updates уменьшили J, но не
улучшили физическое ранжирование. Полный PPO по новому допуску не запускался;
историческая версия1.0 ниже сохранена.

**ACC-LOWER-BASELINE-01, версия1.0, 2 декабря 2026.**
Основа: [PPO-MUSCLE-1.0](training-protocol.md).
Статус: **ACC-B01 завершён по motor_plateau на139 264 переходах;
профиль не освоен**. [Результаты и проверки](acceleration-protocol-baseline-results.md).
Прежний одиночный runner имеет другие расписание, бюджеты и monitor;
для новой серии создан отдельный runner без изменения архивного runtime.
[Журнал экспериментов и изменений](acceleration-protocol-journal.md).

## Вопрос и границы

Проверяем, освоит ли нижний один достижимый ускорительный профиль через
код+фазу при едином поэтапном протоколе. Это исходная точка следующей серии,
не изолированный опыт «эффект одного LR» по сравнению с архивом.
Исторический LR3e−5/k729 с нуля не заменяет подготовку discovery/consolidation.
Менять одновременно архитектуру, reward и эталон в этой серии не будем.

Цель направления — два уровня управления с перспективой переноса на тело:
верхний выбирает ускорительное поведение для решения задачи, нижний
реализует его мышцами из разных состояний. Данный baseline пока проверяет
один профиль/старт, без upper. Следующие этапы — разные старты, затем банк
профилей и верхний — требуют следующей версии протокола с заданными случаями.
Один удачный baseline ещё не подтверждает эти этапы.

## Неизменные условия baseline

| Часть | Фиксированное значение |
|---|---|
| Физика | Vertical variant4, масса1кг; transport40мс; activation15/50мс; упругие мышцы/последовательные сухожилия |
| Шаги | Physics1мс, команда нижнего20мс |
| Эталон | Ровно один native bipolar witness из [санити-чека](acceleration-native-single-sanity.md), без новых эталонов |
| Эпизод | q=v=0, прежний equilibrium preload/FIFO;100мс unscored prep +500мс профиль, без длинного хвоста; finite terminal |
| Actor/critic | Прежний raw state12 +phase/rate +код8; **без** явных a-goals0/40/80мс |
| E | 101 отсчёт эталона →128→128→8 на сфере; SiLU; actor PPO gradients |
| Тело / private ветви | Тот же frozen physical8→4×128 из runs/body_predictor/best.pt; private22→128→128, fusion256→128→128 |
| Выход | Два возбуждения через Beta; прежнее action mapping |
| Инициализация | Seed0, fresh actor/critic/E/D, пустые optimizer/value stats; равновесные means0,18512599/0,06250004, базовая суммарная Beta concentration10 |
| Gradient routing | Frozen body; E через actor, critic/D получают detached код; один код — без multi-code diversity |
| D | 3 причинных ускорительных интервала +phase/rate/masks, всего12, и код8; q/v targets отсутствуют |

Полный источник физики, генератор эталона, порядок state12, архитектура
и independent-series state наследуются из
[native-single runtime](../src/myo/vertical_acceleration_native_single.py).
До запуска source/reference/body hashes должны попасть в resolved contract.
Изменение native runtime ради расписания недопустимо: сохраняем возможность
строго загрузить архивные результаты, новый runner делает opt-in вариант.

## Награда и D

Сохраняется acceleration D: BCE, R1=5, logit L2=0,01, Adam3e−4,batch128;
replay8192, только один reference. Synthetic фазы/темпы0,75/1/1,25 и
длины history1/2/3 прежние; это augmentation D, не новые задания PPO.
Основной темп физического исполнения2/с. Readiness: fine rank85%,
zero/reverse rank90%, median margin0,02. Mapping
`min(20,2*softplus(D/20))`, physical failure−10, unscored prep0.
Нет награды за q/v, экономию или воспроизведение возбуждений.

Перед запуском фиксируются read-only физические контроли: native witness,
постоянная equilibrium команда и архивная direct-preview policy.
Записываем их a-error и награду одного и того же D. В прошлых опытах
установлена возможность неправильного ранжирования; readiness не снимает
эту проблему. Проверка выполняется после первичной подготовки D до PPO.
В1.0 это диагностическая проверка, не новый численный порог допуска.
Нельзя скрыто поменять D/reward или пороги по её результату: изменение
оформляется новой версией с отдельной гипотезой.
Во время fitting сохраняется отдельный NumPy RNG D, как в санити-чеке.

## Оптимизация и оценка

**Отличий от PPO-MUSCLE-1.0 в параметрах оптимизации/остановки нет.**
LR/k:3e−4/1 →3e−5/81 →1,5e−5/729 →7,5e−6/729, затем одна k81-проба
при плато. Бюджет1 048 576 motor transitions и отдельно1 048 576 D updates;
оценка8192, минимум32 768 на обычной стадии, patience4, значимый прогресс2%,
две успешные регулярные проверки. Лимиты D/recovery и KL-backoff — из базы.
Один и тот же эталон/старт сохраняется на всех стадиях оптимизации.

Основной M — profile MSE, делённая на RMS эталонного ускорения²,
как в native-single; оцениваемые25 интервалов0,1…0,6с имеют одинаковый вес.
Best: физические срывы, затем M. Успех: profile и active NRMSE≤0,3,
коэффициент формы k∈[0,75;1,25], без срыва. Конечные q/v не входят.
Здесь k формы не является множителем Beta concentration.
Случай один: контроль mean — проверка освоения, не независимый test обобщения.
Финальные16 noisy seeds801…816 отчётные, строгий mean gate на них не переносим.

Контрольные кривые на общих срезах32 768/65 536/98 304 и далее каждые8192,
если запуск до них дошёл. Best/last и фактическую длину показываем отдельно.
Частота проверок отличается от архивного санити-чека; по числу прошедших
проверок разные протоколы напрямую не сравниваем.

## План и допустимый вывод

| Run ID | Условие | Статус |
|---|---|---|
| ACC-B01 | Baseline по настоящей версии, без goal preview | Завершён: motor_plateau,139 264; best initial |

Папка артефактов: `runs/acceleration_protocol_baseline/ACC-B01/`.
Runtime: [vertical_acceleration_protocol.py](../src/myo/vertical_acceleration_protocol.py),
runner: [train_acceleration_protocol.py](../scripts/train_acceleration_protocol.py).
Отдельная schema `myo.acceleration_protocol_baseline.v1` сохраняет старые
loaders и исходники. В `protocol.json` записываются все развёрнутые параметры,
проверенные фактические настройки PPO, source/reference hashes и снимки
документов. Checkpoints сохраняют pending-переход стадии: после resume
он применяется ровно один раз до нового rollout, без обнуления статистик.

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 \
  .venv/bin/python3 scripts/train_acceleration_protocol.py \
  --output runs/acceleration_protocol_baseline/ACC-B01 \
  > runs/acceleration_protocol_baseline/ACC-B01.log 2>&1
```

CLI не предлагает менять LR, шум, patience или budget: такие изменения
нуждаются в новой версии протокола, а не случайном флаге запуска.

Фактический итог: все стадии и единственная k81-проба выполнены; три
KL-backoff записаны как плановые события. Последний обученный checkpoint:
MSE1,152320, active NRMSE1,066461,k формы0,011963. Best остался на0.
Все136 D fits прошли QA; основной бюджет не исчерпан. Это отрицательный
моторный результат при подтверждённом исполнении протокола, не успех lower.
34 mean/sample исполнения best/last после strict reload совпали точно;
320 проверок кода прошли с отдельным UDP retry,1 skipped.

Если baseline улучшится относительно старой линии, это результат всего
зафиксированного маршрута. Изменились расписание LR/шума, бюджет и monitor:
приписывать разницу только LR или только шуму нельзя. Для разделения причин
нужно отдельное **исследование изменения протокола**: matched контроль,
один заранее выбранный фактор и остальные условия данной версии без изменений.
Ни такой A/B, ни запуск upper этим документом не объявляются выполненными.

Продолжение серии: [ACC-D-LS-01](acceleration-least-squares.md) отдельно
проверяет BCE→least-squares loss D при прежних reward/сетях/данных и тех же
правилах PPO-MUSCLE-1.0. На общих139 264 переходах MSE0,628 против1,152;
best LS0,599836, но профиль не освоен и локальное физическое ранжирование
не улучшилось. Новый runtime имеет собственный contract; baseline выше
и его source-pinned артефакты не переписаны.

[Дополнительная диагностика final D](acceleration-final-discriminator-ranking.md)
зафиксировала грубое ранжирование на121 физическом исполнении и частые
инверсии между близкими ошибками в одинаковой фазе. Это read-only проверка,
не новая версия PPO-протокола и не возобновление остановленного обучения.
