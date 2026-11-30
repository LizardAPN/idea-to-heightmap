# CLI проекта

Запускайте скрипты из корня репозитория тем Python, которым открывается notebook. Скрипты добавляют `src/` в import path; editable-install самого проекта не обязателен, если зависимости уже установлены.

| Скрипт | Назначение |
|---|---|
| `check_environment.py` | Read-only проверка зависимостей и операции CUDA; ошибка при отсутствующей обязательной зависимости |
| `prepare_local_data.py` | Проверка и подготовка локальных Kartverket GeoTIFF; `--inspect` без записи, `--force` с backup |
| `train_heightmap.py` | Обучение одного YAML-эксперимента; `--resume` с границы эпохи |
| `evaluate_heightmap.py` | MAE/RMSE в метрах, уклоны, anchors/coarse, разнообразие; val или test |
| `generate_heightmap.py` | Checkpoint + условия → NPY, preview, Unity RAW и metadata |
| `smoke_heightmap.py` | Маленькая синтетическая CPU-проверка четырёх training/sampling-путей; нужен PyTorch |
| `test_training.py` | Все heightmap-тесты; обязательные skips считаются неуспехом |
| `test_data_pipeline.py` | Только тесты данных: analysis, download, geo, local; не проверяет нейросети |
| `data_pipeline.py` | Предыдущий downloader/prepare/analyze для Copernicus pilot |
| `execute_data_notebook.py` | Ограниченный последовательный runner обычных Python-ячеек без Jupyter kernel |

Каждый CLI имеет `--help`. Команды полного процесса и resume приведены в [TRAINING.md](../docs/TRAINING.md).

```bash
python scripts/check_environment.py --mode all
python scripts/test_training.py
python scripts/smoke_heightmap.py --output runs/smoke
python scripts/prepare_local_data.py --config configs/kartverket.yaml --inspect
python scripts/prepare_local_data.py --config configs/kartverket.yaml
python scripts/train_heightmap.py --config configs/experiments/unet.yaml
```

`test_training.py --allow-skips` позволяет ограниченную диагностику без PyTorch; вывод INCOMPLETE не подтверждает работоспособность моделей. Smoke завершится ошибкой до создания синтетических данных, если PyTorch не установлен.

Новые CLI не устанавливают ПО и не скачивают исходники/веса. Старый `setup_environment.sh` сохранён как явный установщик исходного шаблона; он может устанавливать uv и зависимости при самостоятельном запуске. Для нового workflow предпочтительны инструкции из корневого README и выбор нужной CPU/CUDA-сборки PyTorch.
