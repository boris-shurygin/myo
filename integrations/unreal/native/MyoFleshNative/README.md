# Нативный контроль контактной матрицы Chaos

Это исходник отдельной диагностической пробы, **пока не собранный и не
включённый в viewer**. Он не меняет установленный движок и не исправляет
контакты автоматически.

В поставляемом C++ UE5.8.4 функция `ComputeCollisionWCDataSimplified`
использует для второй стороны связи `SingleWeights` первой стороны.
Для связи «треугольник — точка» это barycentric weight первого угла вместо
веса точки1. При stiffness1000 и первом barycentric weight0,5 получается
Hzz250 вместо производной остатка1000; при нулевом первом весе — Hzz0.
В `AddWCResidual` и обычном `UpdateNodalWeight` используется вес второй
стороны. Предложенная правка находится в
[patch](../../patches/ue-5.8-flesh-contact-hessian.patch).

`EmilNativeChecks.contact_hessian_audit()` должен проверить это через реальные
экспортированные функции Chaos: построить отдельный контакт, вызвать native
Hessian и сравнить с finite difference native residual. Здесь нет анатомии,
полного решателя или скопированного численного ядра. Это позволяет отличить
ошибку локального контактного вычисления от настроек рига.

Попытки сборки2026-12-06 сохранены в `.cache/unreal/rig-process-native-plugin-build-*`.
Обход вывода UBT trace через `-Session` не подходит: UBA не работает в таком
recursive вызове. Последняя сборка05 смогла запустить UBT, но Win64 SDK
отсутствует: `Sdk: not found. Required version10.0.19041.0`.
Наличие необходимого MSVC toolchain также не подтверждено.
Нельзя сообщать о выполненной native-пробе или исправленном бинарнике.

После установки подходящих средств сборки команда из корня проекта:

```powershell
python3 scripts/build_emil_native.py --stage editor --visible --seconds 0 --cores 4 --normal-priority --job-gib 8 --min-free-gib 6 --output D:/myo/.cache/unreal/native-plugin-build-next
```

Исходник копируется в собственный HostProject под `.cache/unreal/`;
скомпилированный модуль не устанавливается в sample-проект автоматически.
UBT создаёт служебный Trace.uba в AppData; такая сборка требует разрешения
на этот выход за пределы workspace. Ограничения ресурсов сохраняются.
