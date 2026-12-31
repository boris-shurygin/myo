# Компактный набор поведенческих проверок

24 декабря 2026 по запросу владельца набор сокращён с **435 до 44 случаев**
(удалён 391, или 89,9%), со 168 до 17 тестовых файлов. Удалены сами тесты,
а не их регистрация: `testpaths`, правила discovery и параметризация
оставшихся функций не изменены. Утверждения сохранённых тестов прежние.

Полный прогон после сокращения: **44 passed / 8,14 с**.

## Что сохраняем

| Область | Файлы | Что защищено |
|---|---|---|
| Мышца и физика | `test_muscle.py`, `test_delay.py`, `test_fatigue.py`, `test_env.py` | Transport отдельно от activation; независимое волокно/сухожилие; баланс сил и энергии; корректная передача момента; reset и truncation |
| Геометрия и отображение | `test_myoarm_geometry.py`, `test_demo.py`, `test_vertical_visualization.py` | Virtual work на пяти углах; отсутствие двойного силового пути; рендер не изменяет физику; разные состояния тканей при одинаковой позе |
| Команды и телеметрия | `test_commands.py`, `test_telemetry.py` | Причинная история; отпускание не стирает задержку; единицы SI и раздельные excitation/delayed/activation |
| Текущая иерархия | `test_vertical_kinematic_servo.py`, `test_vertical_kinematic_skills.py`, `test_vertical_five_skills.py`, `test_vertical_length_frequency.py` | q/v задания, быстрый feedback при прежней задержке, frozen lower, настоящий PPO update и exact resume, относительные задания и независимая приёмка |
| Исследование и остановка | `test_policy_beta.py`, `test_five_skill_continuation.py` | Физические границы/likelihood Beta; прогресс отдельного навыка; закрепление после проб и сохранение counters |
| Причинность данных и сходство | `test_predictor.py`, `test_motion_similarity.py` | Future labels не попадают во вход; train-only normalization и episode split; family ranking и position invariance |

Общая физическая фикстура `servo_fixture.py` перенесена без изменения из
удалённого `test_vertical_length_ppo.py`. Это данные для проверок, не
скрытые или переименованные тесты.

## Что удалено

Повторяющиеся smoke/update/resume проверки отдельных исторических вариантов
предиктора, PPO, CALM/ASE, наград, sampling, curriculum и гиперпараметров;
большинство частных тестов визуализации и экспериментальных диагностик.
Долгий full-reference PPO test больше не входит в регулярный набор.
Standalone training preflight/audit scripts в `scripts/` сохранены.
Удалён UDP integration test; проверка socket path больше не входит в pytest.

До удаления сохранена точная локальная копия исходных тестов и README:
ignored `runs/test_reduction/TR01/original_tests.tar.gz`, SHA и список
выбора — рядом. Это резервная копия, не дополнительный pytest-набор.
Старые исследовательские отчёты и их числа тестов остаются историческими.

## Запуск и дальнейшие изменения

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python3 -m pytest -q
```

Новый эксперимент не требует автоматически нового тестового модуля.
Сначала используем существующий поведенческий сценарий или native preflight
исследования. Новый regression добавляем для конкретной значимой ошибки;
не дублируем весь путь обучения для каждой комбинации параметров.
44 — результат этого сокращения, не постоянная квота или цель покрытия.
Прохождение pytest не доказывает качества policy, естественности движения
или анатомической точности.
