# KS-FIVE-REFERENCE-START-01 v1.0

19 декабря2026. Зарегистрирован до подготовки новых snapshots/fitting/PPO.
Основа [PPO-MUSCLE-1.0](training-protocol.md);контроль
[KS-FIVE-RELATIVE-01 v1.0](five-relative-goal-protocol.md).
[Журнал](five-reference-start-results.md).

## Вопрос и условие запуска

Поможет ли reference-state initialization освоить5 фиксированных кодов,
включая недоисследованное быстрое движение,при сохранении приёмки из покоя?
Запускаем только после завершения K5R01 без25/25 подтверждённого success;
его работу не останавливаем досрочно. Это новый fresh seed0,не доводка его
четырёх выученных навыков с малым LR. Нейронные веса,optimizers,RNG до
первогоreset совпадают сfresh K5R01.

## Исследуемый пакет: sampler физических фрагментов

Контроль начинает всеэпизоды изrest snapshot. Новый sampler с вероятностью
.5 начинает из того жеrest,с.5 —изфизического состояния соответствующего
эталона на400мс. Навыки/исходные context−5/0/+5мм по-прежнему равномерный
shuffled deck15. Один M/z наidentity неизменен:фазы/времени/индексафрагмента
нет ни в E,ни вactor/critic. Скорости0/±5/±12мм/с прежние.

Motion snapshot создаётся replay20 **реальных**20-мс шагов frozenlower
с теми же q*/v* profile,что вK5T01/data.pt. Копируются всеq/v/elastic states,
активации,моторнаяFIFO иистории. Проверяем точное совпадение q/vhistory с
существующейphysical demonstration frame20,а не устанавливаем скорость
вручную. Ни одного учительского действия после начала policy warmup/PPO.
Offline preparation300 middle commands учитывается отдельно.

В исходном физическом эталоне только900мс. Поэтому дляrest сохраняем5
unscored warmup+40scored,дляreference frame400мс —5warmup+20scored,
чтобы не выйти заимеющийся физический фрагмент. Это **совместный пакет
выбора начального фрагмента иего оставшейся длины**,не чистый causal A/B
одной скорости или только одного episode horizon. Вся матрицаотличий
объявлена до запуска;длина command20мс не меняется.

Причина:в wide-noise discovery K5R01 ниодин819 полных эпизодов не прошёл
приёмку;это не доказывает отсутствия полезных локальных фрагментов. Самый
трудный код может получать очень мало подходящих motion windows изrest.
Подготовленная мышечнаяактивация/velocity дают проверку «сохранять движение»,
при этом половина rest trials и прежняяrest-приёмка требуют также его
самостоятельного начала. Успехтольконаподготовленных states не считается успехом.

## Без изменений

Физика1кг/2×80Н/physics1мс/lower5мс/middle20мс,transport40мс,
activation15/50мс,serieselasticity;frozenlowerpolicy SHA
`e6b40662fe3436129b5e142cfb41e0b2cd715039ca096614a040b0cd9519d61f`.
Данные E/D иoriginalcorpus SHA
`575373dd552acc4ec49a6a29b42d370d65224a4577c922de70e24acd60c00470` прежние.
Новыеmotionstarts только sampler,не новыеD positives/новыеM.

Actor/critic2×128SiLU,E42→2×128→unit8,D32+z8→2×128→linear1.
State18 прежний,3 past absolute q*/v*,без phase/time/start_kind.
Относительноеaction mapping K5R01 неизменно:q*=clip(q+(2a−1)*10мм),
v*=.0035+(2a_v−1)*.0185 SI. D300мсabsoluteq/v,scales[.05,.1],LS±1,
R1.005,Adam3e−4,conditional negativepool/replay8192/stableQA иDbudgets прежние.
Motor reward **толькоD**,нетBC/прямойvelocityerror/supervisedactorloss.

PPO/RMSprop alpha.99/eps1e−5/momentum0/decay0,1024/128/10,
gamma.99/GAEλ.95,clip.2/entropy.001/vf.5/gradnorm.5/exactBetaKL.03,
adv/value normalization,raw V GAE/bootstrap,timeout bootstrap.
Schedule32768 discovery3e−4/k1,32768 consolidation3e−5/k81,
acquisition≥32768 1.5e−5/k729,refinement≥32768 7.5e−6/k729,
probe8192 7.5e−6/k81;postprobe≥32768 при прогрессе.
Eval8192,cumulative significant2%,patience4 послеminimum32768,
success25/25 twice,cap1048576. Whole-rollout reject→LR/2,floor1e−7,
безповышения наphasechange. D min32768/fit131072/total1048576,
6checks without.5% devLSprogress,3last+6/8QA passes,каквконтроле.
Все counters/optimizers/RNG/remaining deck/startkind/scoredsteps вcheckpoint.

## Независимая приёмка

Главнаяпанель —теже **rest** train15/dev10 ито же M:
mean squaredvelocityerror/.005²,hold drift/.003²,100 заfailure.
После200мс scored:velocityRMSE≤3мм/с hold/ordinary,≤4мм/сfast,
holdspan/drift≤3мм,movinggain.5…1.5,правильныйзнак,failures0.
Никакихпослаблений/замены приёмки наRSI/denseDreturn.
Final best/last:rest test10 иsampled801…816×test10,какконтроль.
RSI trials отдельно диагностируются,не заменяют generalization изrest.

## План и журнал

|Run|Действие|Родитель|
|---|---|---|
|K5S01/data|Подготовка15 physical frame20 snapshots иnativehistory parity|Frozenlower,originalcorpus|
|K5S01/preflight|Freshparams/RNG equality,reference/rest resets,next1024 resume|Fresh|
|K5S01/main|Совместное обучение5skills сmixturestarts|Fresh,неpreflightweights|

Ресурсы:одинheavyCPU12/nice19/ioniceidle/threads1,короткиеCPU13 probes.
Старыеpinnedruntimes/protocols/corpus не менять. Новыйschema строгий;
source/protocol/olddata/motionstarts/lower SHA до обучения. Передmain
fullpytest,nativepreflight;финальноrestphysicalmetrics/Drewards/replay/plots.
Generatedsnapshots/checkpoints ignored,результаты в[validation.md](validation.md).
