# Пошаговая нормировка ускорения: журнал

[Протокол ACC-POINTWISE-03 v1.0](acceleration-pointwise-protocol.md).
**Завершён8 декабря2026 по motor_plateau.** Согласованная пошаговая ошибка
заметно улучшила mean policy, но банк9 профилей не освоен: train1/45,
dev2/27,test1/27. Это частичный результат, не готовый lower. D/upper не учили.

## Формула и сохранённые условия

На каждом оцениваемом20-мс интервале `z=(a_actual-a_ref)/max(abs(a_ref),0.03)`.
Reward=`−z²`, case M=`mean(z²)`, gate=`sqrt(M)≤0.3` без physical failures;
best выбирается по failures, затем macro M. Gain — только диагностика.
Около нуля допуск RMSE0,009м/с².100мс preparation остаются unscored.
Положение/скорость не входят в reward или gate; D и BPTT отсутствуют.

Физика variant4,15-input architecture, frozen physical encoder, банк/контексты,
input scales, RMSprop/value normalization, KL guard, LR/noise schedule,
правила plateau и общий бюджет остались прежними. Начало — тот же ADS01-L0
best: weight step614400, consumed ledger622592, LR7,5e−6,k81.
Настоящая миграция дала точное совпадение всех27 начальных mean dev траекторий
с ADS01-L1, включая labels/actions/физику. Parent SHA:
`ff54edd9f80b8ac9a8aad2a9731c9b8f8e4de8242b0e36aa8515650a0fad78a9`.
Старые source contracts/runs/weights не изменены.

| Run | Версия | Опыт PPO / D | Результат | Stop |
|---|---|---|---|---|
| ADS03-L1 | 1.0 | 286720 новых,909312 total /0 | Best=last909312; dev M0,80127,2/27; test M0,87467,1/27 | motor_plateau |
| ADS01-L1-rescore | 1.0 | 0 /0 | Best dev M2,25884,0/27; test M2,37150,0/27 | complete |

## Сравнение по одинаковым метрикам

Ниже старый ADS01 **пересчитан** по новой формуле. Старый best был выбран
другой метрикой; это не ретроспективное изменение исторического результата
1/27 по прежнему gate. Новый run остановился позже старого:286720 новых
переходов против221184, поэтому финальная разница не изолирует reward от
дополнительного опыта и адаптивных переходов стадий.

| Панель mean policy | ADS01 best | ADS03 best=last |
|---|---:|---:|
| Train macro M | 2,58470 | 0,84228 |
| Train pass | 0/45 | 1/45 |
| Validation macro M | 2,25884 | 0,80127 |
| Validation pass | 0/27 | 2/27 |
| Validation mean case RMSE,м/с² | 0,07315 | 0,05882 |
| Test macro M | 2,37150 | 0,87467 |
| Test pass | 0/27 | 1/27 |
| Test mean case RMSE,м/с² | 0,07539 | 0,05966 |
| Test прежняя profile-normalized MSE | 0,87501 | 0,36160 |

Test M уменьшилась на63,1%, абсолютный mean case RMSE —на20,9%.
Улучшилась и прежняя profile-normalized метрика: эффект не сводится к
смене чисел на графике. Величина M — **квадрат** нормированной ошибки;
снижение M на63% не означает такое же снижение RMSE.

Есть общий срез **786432 total /163840 новых** до первого расхождения
расписаний: оба run до него имели одинаковые фактические LR/k и старт.
Там старый M2,09552→новый1,15908 (−44,7%); абсолютный mean case
RMSE0,07274→0,06007м/с² (−17,4%). Это наиболее прямое сравнение reward
на одном seed. Само по себе оно не доказывает устойчивость результата.

По новой метрике исторический last dev M2,18992/test2,24676,оба0/27.
Минимум старой кривой по новой M —2,09552 на786432; он тоже хуже нового
на том же срезе. Начальный общий M3,69192,0/27.

## Какие профили улучшились

Validation, три контекста на профиль. NRMSE в таблице=`sqrt(mean(case M))`.
Абсолютный RMSE —средний case RMSE. Во всех строках старый gate pass0/3.

| Профиль | Старый NRMSE | Новый NRMSE | Старый RMSE,м/с² | Новый RMSE,м/с² | Новый pass |
|---|---:|---:|---:|---:|---:|
| Нулевое a | 1,971 | 0,706 | 0,05683 | 0,01936 | 1/3 |
| Перенос ↓ обычный | 0,967 | 0,622 | 0,05486 | 0,03212 | 0/3 |
| Перенос ↑ обычный | 1,191 | 0,697 | 0,05386 | 0,03248 | 0/3 |
| Перенос ↓ быстрый | 2,017 | 1,393 | 0,17087 | 0,18779 | 0/3 |
| Перенос ↑ быстрый | 1,628 | 0,985 | 0,10931 | 0,10988 | 0/3 |
| Изменение скорости ↓ обычное | 1,398 | 0,727 | 0,04702 | 0,02421 | 0/3 |
| Изменение скорости ↑ обычное | 0,987 | 0,628 | 0,03049 | 0,01964 | 1/3 |
| Изменение скорости ↓ быстрое | 1,576 | 0,951 | 0,07475 | 0,05406 | 0/3 |
| Изменение скорости ↑ быстрое | 1,399 | 1,051 | 0,06033 | 0,04986 | 0/3 |

Слабые профили/zero заметно улучшились. У быстрого переноса вниз
абсолютная ошибка выросла примерно на10%, хотя новая взвешенная уменьшилась:
нормировка действительно меняет приоритет участков. Улучшение не универсально.
Графики сравнивают reference и mean acceleration при q=v=0,tempo1;
видны уменьшение общего нежелательного начального импульса и оставшиеся
ошибки амплитуды/времени. Один профиль движения не освоен во всех контекстах.

Dev прошли: zero из q=v=0 (NRMSE0,2974,RMSE0,00892м/с²) и обычное
увеличение скорости вверх из q=+10мм,v=+10мм/с,tempo1,15
(NRMSE0,2845,gain0,831). На test прошёл только первый. Train тоже1/45:
неудача не объясняется одним переносом с train на новые test contexts.

С действующим шумом seeds801…816 новый test M15,9974,0/432,
абсолютный RMSE0,17408м/с². У старого best M4,2754,0/432,RMSE0,09661.
**Ширина здесь различна:** старый best k729,новый k81 после удачной probe.
Это диагностика фактических политик, не изолированный A/B устойчивости к шуму.
Mean policy и noisy исполнение не смешиваем.

Исходный native witness не входил в новый9-profile банк. Его отдельный
retention-контроль ухудшился: прежняя global NRMSE0,266 у L0 parent→0,970
у нового bank best; новая pointwise M10,7495,0/1. Новый objective не сохранил
исключённый навык автоматически; это не добавленный задним числом gate.

## Как шло обучение и почему остановились

| Стадия | Новые переходы | k | Наблюдение |
|---|---:|---:|---|
| discovery | 32768 | 81 | M3,6919→3,1629 |
| consolidation | 32768 | 729 | M2,5405 к завершению |
| acquisition | 131072 | 729 | Best1,1591; четыре проверки без2% прогресса |
| refinement | 32768 | 729 | Новый значимый рекорд не найден |
| probe | 8192 | 81 | M1,1070: предусмотренная probe успешна |
| post_probe | 49152 | 81 | Best0,80127; остановка по plateau |

Фактический LR весь run7,5e−6, без повышения/backoff.280 rollout,
15250 принятых minibatch updates;143 rollout частично отклонены KL guard,
полностью отклонённых0. Опыт не «заморожен» постоянными откатами всех шагов.

На последней проверке M0,80295→0,80127 улучшилась лишь на0,21% относительно
предыдущего рекорда, меньше принятого порога2%. Четыре проверки не дали
значимого улучшения после минимального post-probe бюджета. Поэтому stop
**motor_plateau**, не исчерпание cap1048576. Рост pass1→2 сам по себе
не обнуляет aggregate plateau. Это инженерное правило, не доказанный
предел обучаемости или утверждение, что дальнейшее обучение бесполезно.

Median critic explained variance: acquisition−2,548,refinement−2,265,
probe+0,061,post_probe+0,213. Переход к более широкому шуму сопровождался
более быстрым прогрессом/лучшей EV, но это не отдельный causal noise A/B.
Нормировка помогла, однако неверно приписывать весь эффект только
близости к zero или объявлять критик единственной оставшейся причиной.

Run с финальными панелями занял2195,96с (36,6мин), CPU12/nice19/threads1.
Это не изолированный performance benchmark. Новых D updates0.
Зафиксированы Python3.12.16,NumPy2.5.4,PyTorch2.15.0+cpu,MuJoCo3.17.0,
Gymnasium1.4.0,Stable-Baselines3 2.9.2; GPU не использован.

## Команды, артефакты и проверки

```bash
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 -m scripts.train_acceleration_pointwise \
  --parent runs/direct_acceleration_style/ADS01-L0-run1/best.zip \
  --output runs/acceleration_pointwise/ADS03-L1

env MPLCONFIGDIR=/tmp/myo-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c 3 taskset -c 12 .venv/bin/python3 -m scripts.report_acceleration_pointwise \
  --run runs/acceleration_pointwise/ADS03-L1 --audit
```

Первоначальный read-only rescore сохранил JSON, но не построил графики:
в .venv отсутствовал matplotlib. Добавлен Matplotlib3.10.7 с зависимостями;
проверено точное сохранение всех зафиксированных physics/training package
versions. Это не изменение NumPy/PyTorch/MuJoCo или перезапуск обучения.
Повтор итогового report завершился exit0.

198 mean replays best/last train/dev/test совпали точно. Независимый расчёт
из delta-v подтвердил фактическое a; из сырых интервалов пересчитана M. На двух временных
копиях last выполнен одинаковый следующий1024-step rollout/PPO update:
weights/RMSprop/value/rollout/физика/sampler совпали, frozen predictor не
изменился. Эти2048 диагностических перехода не записаны в обученную policy
и учитываются отдельно от286720 переходов run; исходный checkpoint сохранён.

Ignored артефакты:

- [Кривая обучения](../runs/acceleration_pointwise/comparison/training.png)
  ([SVG](../runs/acceleration_pointwise/comparison/training.svg)).
- [Все9 профилей](../runs/acceleration_pointwise/comparison/profiles.png)
  ([SVG](../runs/acceleration_pointwise/comparison/profiles.svg)).
- [Таблица случаев](../runs/acceleration_pointwise/comparison/cases.csv),
  common_budgets.json,profile_summary.json,summary.json.
- `runs/acceleration_pointwise/ADS03-L1/`: protocol/source snapshots,
  best/last и metadata,280 update logs,35 регулярных dev panels,
  final train/dev/test/noisy/retention,independent_audit.json,next_update_audit.json.
- `runs/acceleration_pointwise/migration_audit.json`; stdout logs рядом с run.

Пересчёт: `python3 -m scripts.report_acceleration_pointwise`.
Generated comparison JSON/CSV/PNG/SVG и migration audit находятся в
`runs/acceleration_pointwise/`, checkpoints/исходные traces не изменялись.

## Проверки до обучения

Полный `python3 -m pytest -q`:349 passed,1 skipped,1 failed,499,22с.
Единственный failure — прежний UDP socket test, PermissionError в sandbox.
Его отдельный повтор вне sandbox прошёл:1 passed. Все350 непропущенных
сценариев проверены, единого полного прогона без sandbox не заявляем.
Логи: `runs/acceleration_pointwise{_focused,_udp,}_pytest.log`.
`py_compile` новых файлов и `git diff --check` прошли.

Следующий отдельный вопрос — проверить корректность/калибровку обучающего
сигнала PPO при уже согласованной ошибке. По этому run нельзя заключить,
что достаточно увеличить budget, ещё расширить шум или заменить critic:
эти факторы не были отдельно проверены. Новый protocol обязателен до их
изменения; этот run завершён и не продлевается молча.
