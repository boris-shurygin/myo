# MOTION-SIMILARITY-CRITIC-CONTINUE-01 v1.0

25 декабря2026. C02, зарегистрирован после C01, до continuation.
База PPO-MUSCLE-1.0; все поля/physics/сети/data/reward/labels наследуются
из MOTION-SIMILARITY-CRITIC-01 v1.0. Это не новое motor PPO.

## Вопрос и единственное изменение

C01 закончился по budget2048, не по плато. Проверяем, устраняется ли
неверный next-state pair order дальнейшим fitting тех же labels.
**Единственное изменение learning protocol — максимальное число critic
updates2048→32768 суммарно с C01.** Остальные LR7.5e−6/RMSprop/minibatch64,
interval128, minimum512, stale4, cumulative dev-label progress1%, best по
собственному dev label MSE, value stats frozen — прежние.

Две matched ветви TDlambda30 и MC24 сохраняют разные labels. Их различие
по-прежнему однофакторное; C02 не меняет observations, tuples или targets.
Train174/dev87, старые coupled future seeds9001/9002 и9003 соответственно.
Локальные данные/ограничения и MC tail bounds — прежние. Новых симуляций0.

## Resume и counters

Источник runs/motion_similarity_critic/C01/{TDlambda30,MC24}.pt:
last policy+last_optimizer, history JSON. Counters начинаются с2048,
не с0; best и accumulated progress/stale восстанавливаются по полной
history. RNG permutation seed7100 восстанавливается детерминированным
проходом исходного sampler за уже исполненные2048 minibatches; первая
следующая выборка/weights update проверяется двумя reload copies.
C01 файлы и исходный MP02 не меняются. Output ignored C02; его сохранения
включают policy/optimizer, actual RNG state и remaining sampler order.

## Приёмка и остановка

Те же label dev MSE и MC RMSE; отдельно raw next-state gap для±2σ/mean
на одинаковом physical state. Предварительно нужный порядок известен из
независимо исполненных rewards; не использовать его для выбора best.
Stop critic_plateau после четырёх контролей без накопленного1% label MSE
прогресса (minimum512 уже выполнен) либо critic_budget32768.
Даже правильный local pair order не считается обучением PPO или переносом
на новые физические положения. Все pretrained networks/физика исходного run
сохраняются. Ресурсы: один CPU12,nice19,threads1, локально/headless.

Журнал/итог — motion-similarity-critic-results.md, отдельный C02 раздел.
