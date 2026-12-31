# SKILL-SERVO-ASE-01 v1.2 — размерность кода

14 декабря2026. База: **PPO-MUSCLE-1.0** и полностью
[SKILL-SERVO-ASE-01 v1.0](servo-skills-ase-protocol.md).
Отдельный fresh run SS-ASE2, не продолжение SS-ASE1. Ревизия1.2 исправляет
передачу config в конструктор и проверяет фактическую размерность до rollout.
Попытка1.1 остановлена как config mismatch: metadata писала2, но фактически
исполнялась8. Каталог `runs/servo_skills/ase2_config_mismatch/`, исходники и
прежний protocol snapshot сохранены; это не результат варианта2D.

## Гипотеза и единственное изменение

SS-ASE1 закончил моторную часть на139264 решениях с motor_plateau.
Лучший M достигнут на32768; позднее коды почти перестали различать движения.
До probe разброс center endpoints был около0,1мм, encoder reward нестабилен,
diversity loss остался около1. Это признаки слабого использования кода,
не доказательство недостатка/избытка его размерности.

Проверяем **latent_dim8→2**. Для одноосного стенда меньший код может оказаться
проще связать с физически различимым поведением через Q. Не утверждаем,
что2 — правильный размер для полного тела. Меняется размер входа style/actor/
critic и выхода Q; это один архитектурный фактор. Fresh seed0 сохраняется,
но изменение форм матриц меняет поток случайной инициализации; это не
проверка устойчивости по нескольким seeds.

Вся остальная конфигурация1.0 неизменна: frozen lower last, данные/splits,
обе частоты и физика,4 абсолютных setpoint,24 сенсорных значения,300мс D,
BCE/intrinsic reward/joint Adam/normalization, replay/epsilon, LR/noise stages,
rollout1024/minibatch128/epochs6,8192 check, minimum32768,patience4,2% progress,
один8192 probe, success2 checks, без motor cap, best/ranking/acceptance,
16 fixed probe codes и sampled seeds801…816, один низкоприоритетный CPU12.
Не меняем критерии из-за неуспеха1.0; train-bank/длинные rollouts — только
последующая диагностика, не переизбрание best.

## Воспроизводимость

Entry point `scripts/train_vertical_servo_skills_latent.py`, артефакты
`runs/servo_skills/ase2/`. Runner — отдельная копия1.0 с изменением только
конфигурации latent_dim и идентичностей/путей исследования. Runtime1.0
не редактируется; общий SkillTrainer уже поддерживает размер кода из config.
Resolved config/source/protocol SHA, best/last, optimizer/RNG/physical buffers
сохраняются по1.0. Gate адаптера можно переиспользовать при совпадении
dataset/lower/bridge source SHA: физический стык не изменён.

После окончания1.0 запускаем1.1 последовательно, без параллельного тяжёлого
обучения. Сравниваем initial/best/last, регулярные срезы и stop reason;
отдельно показываем физический разброс кодов и направления.
Обучение верхнего уровня целей по-прежнему не входит в опыт.

| Версия / дата | Override / намерение | Run |
|---|---|---|
|1.1 /2026-12-14|Намерение8→2; ошибка binding сохранила8; interrupted, исключён из сравнения|ase2_config_mismatch|
|1.2 /2026-12-14|Передать CONFIG явно, pre-rollout assert config/фактической Q width; fresh intended2D|SS-ASE2|

Журнал: [общий отчёт](servo-skills-ase-results.md).
