# Baseline: крупная форма и опорные высоты

Это отдельная постановка `heightmap_ml`. Вход — coarse heightmap и anchors, а не перспективное RGB. Ноутбуки не входят в основной маршрут 00–06.

1. Подготовь DTM через основной [00](../00_environment.ipynb) с `SOURCE_MODE="dem"` или `"mixed"`, затем [01](../01_prepare_dem.ipynb). Альтернатива — прежний `scripts/prepare_local_data.py` с `configs/kartverket.yaml`.
2. Открой [01_train_height_conditioned.ipynb](01_train_height_conditioned.ipynb) и включи нужный training-флаг.
3. Сравни и экспортируй результат в [02_evaluate_height_conditioned.ipynb](02_evaluate_height_conditioned.ipynb).

Обучение/генерация по умолчанию выключены явными флагами. Пути к данным и configs разрешаются относительно корня проекта, поэтому подпапка не меняет поведение.

Документация: [TRAINING.md](../../docs/TRAINING.md), [ARCHITECTURES.md](../../docs/ARCHITECTURES.md).
