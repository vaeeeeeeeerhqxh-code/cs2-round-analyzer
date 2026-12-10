# Как читать основной код

В приложении три активные модели: **логистическая регрессия, HistGradientBoosting и MLP**, обученные на 76 матчах из набора 100 демо. Старые эксперименты вынесены в [archive/](../archive/README.md). Запуск: [START_PROJECT.cmd](../START_PROJECT.cmd).

## Начните с пяти частей

| Что понять | Основные файлы |
| --- | --- |
| Интерфейс и переходы | [app.py](../app.py), [replay_ui.html](../replay_ui.html) |
| Как обучаются три модели | [train_models_100.py](../train_models_100.py), [models_100_common.py](../models_100_common.py), [state_mlp.py](../state_mlp.py) |
| Как готовая модель выдаёт прогноз | [models_100_replay.py](../models_100_replay.py), [equipment_replay.py](../equipment_replay.py) |
| Как оцениваются результаты | [evaluate_models_100.py](../evaluate_models_100.py), [models_100_view.py](../models_100_view.py) |
| Вклад Аядиля: данные и ошибки | [analytics/](../analytics/), [описание](analytics_module.md) |

Общая цепочка: **демка → события и позиции → 136 признаков → модель → вероятность победы → разбор матча**.

## Остальные рабочие части

- **Признаки:** `position_features.py`, `equipment_features.py`, `tactical_features.py`, `mirage_zones.json`.
- **Своя демка:** `demo_import.py` выполняет локальную обработку, `demo_import_view.py` показывает прогресс. Импорт не меняет обучающий набор.
- **Повтор и эпизоды:** `match_review.py`, `match_review_view.py`, `replay_overlay.py`. Последний добавляет зоны и C4 на радар, не меняя прогнозы.
- **Сбор набора 100:** `run_collection_100.py` и вызываемые им `build_*`, `extract_*`, `prepare_*`, `prewarm_*`. Для обычного запуска приложения они не выполняются.
- **Воспроизводимость:** `verify_models_100.py`, `check_defense.py`, `probability_calibration.py`. Калибровка — преобразование вероятностей LR, а не четвёртая модель.
- **Тесты:** все актуальные проверки собраны в `tests/`. Архивные тесты автоматически не запускаются.

Общие функции из `event_*`, `train_position_model.py`, `tune_tactical_lr.py`, `tune_tactical_mlp.py`, `tuning_common.py` нужны текущему коду. Название файла не означает, что соответствующий старый эксперимент активен. 11 исходных файлов закреплены SHA-256 в плане обучения: при уборке их не меняли и не перемещали.

## Где находятся результаты

| Результат | Путь |
| --- | --- |
| Три актуальные модели и сравнение | `data/position_dataset_100/models/` |
| Таблица 136 признаков | `data/position_dataset_100/tactical/position_states.parquet` |
| Исторический анализ Аядиля | `data/position_states.parquet`, `data/player_positions.parquet`, `data/history/position_32/` |
| История всех экспериментов | `experiment_history.json`, `experiment_history.png` |
| Прежние результаты | `data/history/`, `data/position_dataset_50/`, `data/position_dataset_70/`, `reports/` |
| Материалы защиты | `reports/2026-12-09/defense_final/` |

Данные и модели оставлены по исходным путям: это сохраняет совместимость отчётов, контрольных сумм и исторического анализа. Сравнение 70 и 100 читает готовые результаты на одинаковых матчах.

## Проверки без обучения

```powershell
.\.venv\Scripts\python.exe check_defense.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe archive\verify_preservation.py
```

Полный набор тестов включает MLP и требует зависимостей из `requirements-neural.txt`. Тесты используют временные данные и демонстрационные матчи; обучение итоговых моделей и повторный подбор по контрольным матчам не запускаются.
