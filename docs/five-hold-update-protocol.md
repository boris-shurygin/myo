# FIVE-HOLD-UPDATE-01 v1.0

21 декабря2026, до запуска. Подопыт после frozen reward/credit audits,
база[PPO-MUSCLE-1.0](training-protocol.md), источникK5S01/last.
[Журнал](five-hold-reward-audit-results.md).

Вопрос: как один реальный штатный PPO раунд меняет mean удержание?
Parent immutable;strict load resume=True на отдельнойкопии сего RNG/physical
runtime/optimizers/value statistics,LR7,5e−6,k81. Не менять source или replay.
Один1024-step rollout всех5skills,128/10,min80 minibatches доKL-stop,
native D-fit после PPO сисходными readiness/лимитами. Это **единственное
обновление на диагностической копии**,не долгий retry илиretuning протокола.
Стоп после одного rollout илиштатного failure;failure не перезапускать.
Новые параметры/weights не объявлять новым успешным навыком.

До/после —7 rest hold deterministic исполнений (45 шагов),всефизические
метрики прежние. Before должен точно повторить сохранённые samples/burnin.
Observer перед train записываетfactual новыйraw rollout/advantages/returns;
observer послеDirectPPO,но доD-fit,измеряетmean исполнение. Observer сохраняет
и возвращает Python/NumPy/Torch RNG,непишет вpending/replay,неизменяет optimizers.
ПослеD-fit убедиться,что actor hash иего физическое исполнение не меняются.
Также фиксированные7 observations после15 baselinecommands:comparemean q*/v*
при томже физическом состоянии,чтобы отличить сменуpolicy отизменениятраектории.

Sampling/logprob/GAE/KL/RMSprop/value normalization все native.
Показатьaccepted/rejected steps,policy/E/critic hashes до/после,D updates,
mean physical hold metrics/fixed-state tasks до/после. Один раунд может
показать направление локального закрепления,не объясняет весь training history
и не доказывает устойчивость будущего обучения. Оригинальные parent ZIP,
policy/D/lower,source/data SHAнеизменны.

Budget1 rollout1024;default Dfit min/check/recovery/total budgets наследуются
без изменения. Всеgenerated результатыignored runs/five_hold_audit/UPDATE01;
одинCPU12/nice19/threads1. Не заменятьready test илиoldbest новымcheckpoint.
