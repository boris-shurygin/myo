# KINEMATIC-CODE-DECODE-01 v1.0

Регистрация 15 декабря2026 до первого fitting. Основа правил исследования:
[PPO-MUSCLE-1.0](training-protocol.md), [шаблон](research-protocol-template.md).
Это supervised readout probe, **не PPO**, не предиктор физики и не обучение
рабочих E/actor/critic/D. [Журнал и результат](kinematic-code-decoding-results.md).
Регистрация immutable; актуальный статус хранится в журнале.

## Вопрос и источник

Можно ли из frozen z8 восстановить заданные q/v эталона, которые средний
контроллер пока использует плохо? Разделяем информацию E, её численную
доступность и RL-обучение её использованию. Проверяем две сохранённые сети
из [fullbank1](kinematic-skills-full-bank-results.md):

| E | Шаг | Checkpoint SHA |
|---|---:|---|
|best (parent last v1.0)|204800|daa43b46fe243818e7d80246582df12ba0dd41983942368836a2b21bf861327e|
|last v1.1|237568|6fab4bfdf086d77d8ab701c06accdff762ab534e648a26117d316586e959f3f7|

Строгий штатный loader; lower MKR1 только для загрузки, без физического
обучения/rollouts. Все ZIP/metadata/source SHA сверяются до/после; weights
E/actor/critic/D/lower заморожены. Никаких изменений historical source contracts.

## Данные и значения времени

Тот же native dataset SHA
`a6e56ce01791860c41edbd262e9d4f0b4597a7eafcfaeea8cd03fbe0860ed395`.
12 train/4 validation/4 test clips, по210 входных кадров0…209 каждого.
Это точный диапазон reference перед командой, встречающийся в прежних
эпизодах starts0…90,120 решений; временные соседи не смешиваются между splits.
Train labels только12 train clips, validation/test — отдельные целые clips.
Это знакомый ограниченный банк, не новый независимый набор движений.

Вход E — штатный `reference(clip,frame)`42 q/v через100мс от−300 до+1700мс.
На выходе z8 единичной сферы. В decoder нет сенсоров, номера клипа, отдельной
фазы, времени или raw reference (кроме явно названного контрольного варианта).
Label — recorded `pairs[frame+h]`, h=0/1/3, то есть q/v в моменты
**t, t+20мс, t+60мс**. Все шесть outputs имеют равные веса.
Это заданное будущее эталона, не неизвестное будущее student trajectory.
Текущий q/v прямо присутствует в raw42 на indices6/7; offsets20/60мс не
равны очередному100-мс кадру preview, временная индексация проверяется отдельно.

## Предварительно заданные сравнения

Для каждого frozen E:

1. Constant — среднее train labels, без кода.
2. Linear ridge z8→6: train-only μ/σ (floor1e−6), intercept без penalty,
   ridge1e−6 на нормированной train MSE. Это линейная доступность информации.
3. MLP raw z8→128SiLU→128SiLU→linear6.
4. Та же MLP, input `(z−μtrain)/max(σtrain,1e−6)`; те же fresh weights,
   seed0 и minibatch indices. Единственное отличие этой пары — нормировка.

Положительные контроли, независимые от E и общие для обеих сетей:
linear ridge и MLP по raw reference42 с train-only standardization, и
аналитическое извлечение/interpolation raw reference0/20/60мс. Они проверяют
доступность labels из исходного окна и достаточность головы. Constant/linear/
interpolation не используют neural optimizer. Всего5 новых MLP fits.
Сравнение E best/last наблюдательное: обе сети менялись во время PPO.

## Supervised fitting и остановка

Все decoder fresh seed0, float64, линейный выход без clipping.
Label scaling `[0.005м,0.01м/с]` для каждого horizon; loss обычная MSE6.
RMSprop(alpha.99,eps1e−5,momentum0,weight_decay0),batch128,grad norm.5.
Sampling равномерно по train frames; равное число кадров каждого clip.
Не наследуем малый LR7,5e−6 от доводки PPO: это **новая regression head**.
Шума действий/GAE/reward/D fitting здесь нет.

- StageA LR3e−4, minimum4096 updates, максимум8192 до плановой смены LR.
- Controls каждые256 updates, включая0. Совокупный прогресс2%,patience4.
- После minimum и plateau либо на8192 → StageB LR3e−5, moments сохраняются.
- StageB minimum4096, затем plateau либо общий cap16384. Никаких новых проб.
- Early success: у каждого train+validation clip на каждом горизонте
  qRMSE≤1мм и vRMSE≤2мм/с на двух controls подряд. Это диагностический порог
  (20% моторного допуска), **не новая моторная приёмка**.
- Best — минимальная macro normalized MSE train12+validation4 с равным весом
  каждого clip; initial включён, earliest tie. Train labels не расширяются
  validation. Показать splits отдельно, чтобы aggregate не скрыл переобучение.
- Test только после выбора best. Stop reason success / plateau / budget / numerical.
  Не объявлять достигнутую ошибку теоретическим пределом представления.

## Отчёт и проверка

RMSE q/v по clip/horizon и split, macro M, формы q/v на train/dev/test,
зависимость от norm/linear/MLP и константы, train-channel std кода.
На точных start0/90 последовательностях прежних mean motor traces сравнить
ошибку decoder(t+20) с ошибкой фактического q/v того же конца интервала.
Сравнение issued q*/v* с reference — лишь расстояние, **не loss корректности**:
actor вправе выдавать упреждающие/корректирующие цели вместо копирования reference.
Probe не доказывает, что его outputs автоматически дают правильное управление.

Приоритет вывода: если supervised readout точен, существенная информация
сохранилась, но PPO не научилось её использовать. Если raw fails, norm works —
численная доступность; если всё fails, проверить raw42 positive control и
ограничения decoder/budget, не объявлять E необратимо потерявшим информацию.
Успех на train и провал на новых clips отличать от отсутствия информации
на исходных обучавшихся контекстах.

До fitting сохраняются protocol.json/snapshot/source hashes, identities,
arrays с raw42/z8/labels/frame/name/split. Generated decoder artifacts хранят
input/output order, units/scales, μ/σ, origin identity; reload predictions
должны точно совпасть. Инференс E сравнивается с production encode на native
observation; labels проверяются независимой индексацией. Frozen hashes до/после.

Один CPU12,nice19,ionice3,Torch/BLAS1, headless/local, без облака.
Run `runs/kinematic_code_decode/KCD01`; runner
`scripts/study_kinematic_code_decode.py`. Generated weights/data/plots ignored.
Production dynamics/timing/observations/reward/serialization не меняются;
targeted regression + native read-only checks, без повторного полного pytest.

## Журнал изменений

| Версия | Изменение | До применения |
|---|---|---|
|1.0|Frozen-E supervised decoding, пять MLP и заранее заданные linear/raw controls; ноль motor/D updates|Первый fitting KCD01|
