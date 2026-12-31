# Журнал ускорительного исследования

Study: [ACC-LOWER-BASELINE-01](acceleration-protocol-review.md).
База: [PPO-MUSCLE-1.0](training-protocol.md). Начат2 декабря 2026.

**5 декабря2026:** phase-conditioned линия закрыта решением владельца,
не новым motor plateau. [Итог](acceleration-phase-study-conclusion.md)
объединяет фактические результаты; неизрасходованный/незапущенный PPO
ACC-LS02-PPO снят с плана без выдуманного результата. Новая задача и журнал
отделены: [ACC-WINDOW-01 v1.0](acceleration-window-protocol.md).
Само закрытие не содержало PPO/D updates. Затем новый runtime реализован,
ACC-WIN01 завершён по motor_plateau на139264/330624 motor transitions/D
updates. Best M0,564941/coverage36,36%, успеха нет; выявлен рост raw V
через bootstrap до1,99e12 при reward≈61,5 за эпизод. Полные таблицы,
plots и отдельный журнал нового run находятся по указанной ссылке.

4 декабря проведён отдельный read-only
[ACC-TIME-ALIGN-01 v1.0](acceleration-time-alignment-audit.md), frozen LS last D/E.
Протокол/сетка28 affine отображений записаны до запуска.10 сигналов и10
физических контролей;0 PPO/D updates. Два запуска по610 контрольных
интервалов, второй исправляет только ложные reward preferences из roundoff.
Временной сдвиг объясняет высокую MSE правильного движения, но по полному
return D предпочёл движение нулю. Выравнивание не решило ошибку существующих
best/last.10 physical replays и пересчёт scores точны;11 targeted tests passed.

После завершения ACC-B01 проведён отдельный
[ACC-TRANSITION-AUDIT-01](acceleration-transition-audit.md): исходные параметры
не менялись, по одному диагностическому train на трёх копиях checkpoint.
Найдены физические контрпримеры D ranking и потеря точности float32
likelihood при узкой Beta; observations/rewards/GAE при replay совпали.
Эти результаты не являются изменением протокола или исправлением ACC-B01.

3 декабря зафиксирована [следующая серия ACC-D-LS-02 v1.0](acceleration-discriminator-training-protocol.md):
два накопленных отличия от ACC-B01 —LS loss и подготовка/дообучение D
до стабилизации objective, с сохранением прежней награды контроллера.
Сначала отдельные D-only продолжения ready/last. Новых обучающих запусков
на момент фиксации протокола не было; история ACC-B01 и ACC-LS01 сохранена.
Позднее3 декабря шаг A завершён:2×32768 D updates/0 PPO updates;
J уменьшился на62,1%/33,9%, физическое ранжирование не улучшилось.
Strict D-only reload воспроизводит monitor/ранжирование точно. Полный
PPO новой серии не выполнялся; таблицы/графики — в протоколе ACC-D-LS-02.

Позднее3 декабря проведён отдельный
[ACC-REWARD-UPDATE-01 v1.0](acceleration-reward-update-audit.md).
Протокол/отличия зафиксированы до запуска. Восемь on-policy панелей
(8192 перехода),32 локальных PPO rounds,0 D updates,195,12с.
Matched physical-MC улучшает sampled profile/window ошибку8/8,
D-MC4/8; штатный PPO4/8 и в среднем ухудшает. Сигнал D полезен, но
менее надёжен; близкое ранжирование не объявляется обязательным gate.
32 mean reloads и8 повторов optimizer точны. Это диагностический бюджет,
не plateau/полное обучение; источники/родители старых линий сохранены.

## Изменения протокола

| Дата / запись | Версия | Изменение и намерение | Применение / сопоставимость |
|---|---|---|---|
| 2026-12-02 / P01 | База1.0; study1.0 | Введён общий протокол для будущих запусков: LR/шум со стадиями, бюджет, плато по совокупной метрике и журналирование | Только будущие запуски; старым запускам новая версия не приписывается |
| 2026-12-02 / I01 | Версии без изменений | Реализован opt-in runner, проверка фактических PPO settings, strict resume и сохранение границ стадий | Подготовка ACC-B01; архитектура/данные/reward прежние, научные параметры протокола не менялись |

По сравнению с прежним native-single: старт LR3e−5/k729 заменён на
discovery3e−4/k1 и дальнейшие стадии; motor cap262144→1048576,
eval4096→8192, patience8→4, success confirmations3→2;
лимиты D и общий его бюджет теперь заданы базой. Это **несколько** изменений,
а не изолированный тест LR. Сначала устанавливаем записанный baseline;
для причинного сравнения нужен отдельный matched опыт.

Изменения после начала этой серии добавляются новой строкой до применения;
прежние строки и resolved configs неизменны. Плановые стадии и backoff
записываются как события run, без изменения версии.

## Запуски новой серии

| Run ID | Версия | Motor transitions / D updates | Best / last | Остановка | Статус |
|---|---|---|---|---|---|
| ACC-B01 | study1.0 +base1.0 | 139 264 /21 120 | Best initial0: MSE1,000442; last1,152320 | motor_plateau | Завершён, профиль не освоен; CPU12/nice19/threads1 |

Запуск2 декабря2026, без изменения версии/параметров. Команда и реализация —
в [протоколе](acceleration-protocol-review.md), лог:
`runs/acceleration_protocol_baseline/ACC-B01.log`. В папке run сохранены
`protocol.json` с фактической проверкой PPO settings и source manifest20 файлов,
снимки документов, initial/best/start/last checkpoints. Первичные7 тестов
по новому/архивному native PPO/resume прошли; после проверки границы стадии
новые2 теста повторены:2 passed in4,67с. Полный suite запущен отдельно наCPU13.
Это проверки реализации, не результат обучения навыка.

### События ACC-B01

| Motor transitions | Событие | Фактические параметры / результат |
|---:|---|---|
| 0 | D готов; физическая проверка |3712 D updates; reward witness30,240 >preview29,543 >equilibrium28,774 |
| 27 648 | Плановый KL-backoff | Весь rollout отклонён, LR3e−4→1,5e−4; это правило базы, не изменение протокола |
| 32 768 | discovery→consolidation | LR3e−5/k81; перед переходом MSE2,790724, active NRMSE1,525277,k формы−0,107263; best пока initial |
| 34 816 | Плановый KL-backoff | LR3e−5→1,5e−5 после whole-rollout rejection |
| 65 536 | consolidation→acquisition | k729; MSE1,409352, active NRMSE1,150981,k формы0,020751; рекорд initial не побит |
| 66 560 | Плановый KL-backoff | LR1,5e−5→7,5e−6 после whole-rollout rejection |
| 98 304 | acquisition→refinement | Фактически LR7,5e−6/k729; MSE1,345030, active1,132603,k формы0,019421 |
| 131 072 | refinement→probe | k729→81, LR7,5e−6; MSE1,309480, active1,121869,k формы0,015921 |
| 139 264 | Единственная probe завершена, stop | MSE1,152320, active1,066461,k формы0,011963; нет нового рекорда относительно initial1,000442 |

Полный suite завершён:319 passed,1 UDP socket failure,1 skipped за445,13с.
Разрешённый узкий UDP retry:1 passed за0,29с. Итого320 выполненных проверок
прошли с отдельным повтором,1 skipped. Scientific config/source не менялись.

### Итог ACC-B01

Exit0,24мин23с. Остановка **по опубликованному правилу motor_plateau**, не
по бюджету и не по D readiness. Проба улучшила результат относительно конца
refinement, но не относительно сохранённого глобального рекорда. Best —
initial, а не выученная новая policy. Принято5214 PPO optimizer updates,
96 KL rejections, из них3 whole-rollout. Все136 D fits готовы; D updates21 120.

[Отчёт](acceleration-protocol-baseline-results.md) содержит стадии,
фактические LR/k, mean/sample и физическое ранжирование D. Финальный D
предпочитает witness31,7956 и архивную preview30,4220 равновесию24,4265;
но noisy last имеет выше reward24,2387 при худшей MSE1,6010, чем mean
last20,6183/MSE1,1523. Одно грубое ранжирование не доказывает всю калибровку.

Read-only audit: replay monitor/best по17 проверкам и строгий replay34
физических best/last mean/sample исполнений точны. Runtime hashes20,
архив recovery monitor и два снимка документов совпали. Параметры науки,
пороги и бюджет в течение run не менялись. Следующий вариант требует
отдельного объявленного фактора/версии; автоматически он не запускался.

## Исторические опыты, не контроль по новому default

Ниже ретроспективный указатель, не журнал якобы проведённых ACC-B01 запусков.
Физика прежняя, но протоколы различаются. Полные результаты:
[санити-чек](acceleration-native-single-sanity.md),
[короткий набор](calm-acceleration-short.md).

| Run / версия источника | Motor transitions | Best active NRMSE | Остановка / ограничение |
|---|---:|---:|---|
| Native single, code+phase, D / native_single.v1 | 98 304 | 0,990008 | Plateau; старт LR3e−5/k729 |
| Native single, code+phase, direct / native_single.v1 | 98 304 | 0,995804 | Plateau; изменена награда |
| Native preview, direct / native_preview.v1 | 32 768 | 0,221871 | Три успешные проверки; изменены входы actor **и** critic |
| Native preview, D / native_preview.v1 | 262 144 | 0,281195 | Motor budget; best176128, подтверждения трижды нет |

Это один эталон/старт/темп. Переносимый code+phase lower из разных условий
не получен. Положительный preview sanity не заменяет эту цель.
Добавлять новые фактические результаты следует вместе с protocol version,
parent SHA, полным бюджетом, ресурсами и ссылкой на validation/артефакты.
