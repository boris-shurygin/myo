# MOTION-SIMILARITY-HOLD-01 v1.0.1

28 декабря2026, до fitting. База организации PPO-MUSCLE-1.0;
непосредственная S-only база [MT01 v1.0](motion-similarity-tempo-protocol.md).
Вопрос: устраняет ли ordinal разметка дрейфа заворот S-hold при сохранении
различения темпа? Единственный фактор: дополнительный hold loss с весом1.
Fresh matched seed0/1: control=family+tempo MT01; hold=control+hold.
Архитектура, нормировки, family/tempo данные и samplers, Adam3e−4,
clip5, reconstruction0,1, batch128 неизменны. PPO/физических переходов0.

## Данные и loss

Для hold-окон строим согласованный дрейф q'=q+u*(t−T), v'=v+u.
Reference — исходное hold-окно. Train: три физических hold эпизода K5T01,
endpoints0,66/0,72/0,78/0,84/0,9с; dev: два других эпизода,
endpoints0,65/0,73/0,81/0,89с. Плюс идеальный train-only hold.
Исходные q/v интерполируются CubicHermiteSpline как в MT01.
Train u,мм/с:0,±1,±3,±6,±9,±12,±18,±24,±30.
Dev u:0,±0,5,±2,±4,5,±7,5,±10,5,±15,±21,±27.
Все варианты одного физического эпизода остаются в исходном split.
Это кинематические примеры; их динамическая достижимость не утверждается.

Ошибка e=RMSE(v'−v)/12мм·с⁻¹=|u|/12мм·с⁻¹; пары с gap<0,05
и равные по модулю дрейфы не упорядочиваем. Loss как MT01:
mean(relu(0.1*min(e_bad−e_good,1)+d_good−d_bad)). Hold batch128:
64 физических+64 идеальных пары, RNG12103+seed отдельно от прежних RNG.
Все три batches одинаковы в arms; control игнорирует hold gradient.

## Выбор и остановка

Общий для arms dev M=family_hinge+tempo_hinge+hold_hinge.
Best минимумM, ранний при равенстве, initial участвует. Как MT01:
cap32768 updates/arm, minimum8192, evaluation1024, plateau6 проверок
без cumulative улучшения max(0,5%,1e−4). Остановка пары по plateau обеих
arms либо cap. Никаких изменений по результату диагностики задним числом.

Gate перед PPO: оба seed hold treatment dev hold и tempo correct≥95%,
family relations≥90%, own-top1≥95% в каждой identity; плотная аналитическая
hold-кривая в диапазоне±30мм/с не даёт инверсии>0,01 для разницы
модулей скоростей≥3мм/с (между знаками тоже); S(0)=1, S(±24)<S(±12).
Панели FD02/аналитический tempo показываем отдельно и требуем отсутствия
потери>10п.п. correct в каждой FD02 семье относительно matched control.
Не выбираем seed по test: при прохождении gate PPO использует seed0 best.
Gate не доказывает качества PPO и естественности для тела.

## Проверки и ресурсы

Preflight: coherent q/v, раздельные source episodes, направление градиента,
control update точно MT01, exact next update/optimizer/три RNG после reload.
Новые clocks/фаза/окна/физика не добавляются. Pytest полного компактного suite.
CPU12 nice19 ionice idle,1 thread Python3.12; две пары последовательно.
Entry: python3 -m scripts.study_motion_similarity_hold --mode preflight/main.
Source/protocol/data SHA фиксируются в runs/motion_similarity_hold/{preflight,MH01}.

|Run|Версия|Инициализация|Статус до запуска|
|---|---|---|---|
|preflight|1.0|temporary fresh|не запущен|
|MH01/seed0|1.0|fresh matched control/hold|не запущен|
|MH01/seed1|1.0|fresh matched control/hold|не запущен|

Журнал/фактические результаты: motion-similarity-hold-results.md.
Изменения протокола только новой версией до запуска; предыдущие MT01 неизменны.

## Исправление runner до первого обновления

v1.0.1: старт v1.0 прервался до fitting (0 updates), проверка initial
обращалась к прежнему имени arm tempo вместо hold. Исправлен только ключ
в проверке matched weights. Данные/алгоритм/параметры неизменны. Артефакты
сохранены в MH01_initialization_error и preflight_v1_0; свежий preflight и
main повторяются с новым source SHA.
