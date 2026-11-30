# CLI проекта

Запускайте скрипты тем Python, которым открывается notebook. Скрипты добавляют `src/` в import path; editable-install самого проекта не обязателен, если зависимости уже установлены. Новый RGB CLI разрешает пути от корня проекта независимо от cwd внутри него; `--project-root` задаёт корень явно. Старые самостоятельные CLI ниже по-прежнему удобнее вызывать из корня.

| Скрипт | Назначение |
|---|---|
| `image_pipeline.py` | RGB API: status, data, audit, train, evaluate, generate; пути относительно project root |
| `collect_run_report.py` | Собирает ограниченный ZIP отчётов текущего корпуса, версий среды и сводки notebooks; без данных, весов, исходных картинок и отправки в сеть |
| `test_image_pipeline.py` | Новые data/geometry/models/resume/inference tests; skips дают exit 2 без явного data-only флага |
| `smoke_image_pipeline.py` | Реальное маленькое CPU-обучение и экспорт четырёх RGB-моделей; требует PyTorch |
| `validate_image_notebooks.py` | Находит семь этапов по registry/metadata; проверяет схему/синтаксис. `--execute` запускает smoke в Jupyter из реальных папок ноутбуков, выключая установку/downloads в копиях |
| `build_image_notebooks.py` | Пересоздаёт авторские 00–06, сохраняя перенесённые расположения и стабильные cell IDs; пользователю для экспериментов не требуется |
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

Каждый CLI имеет `--help`. Последовательный RGB маршрут: [IMAGE_WORKFLOW.md](../docs/IMAGE_WORKFLOW.md). Команды отдельного coarse/anchor baseline: [TRAINING.md](../docs/TRAINING.md). Низкоуровневый `image_pipeline.py train --config ...` выполняет один standalone experiment; для автоматической регистрации набора и выбора следующего этапа используется notebook 04 / `train_suite`.

Первый локальный запуск и отправляемый отчёт описаны в [LOCAL_RUN_GUIDE.md](../docs/LOCAL_RUN_GUIDE.md). После запуска `python scripts/collect_run_report.py` выведет путь к ZIP в `outputs/run_reports/`; сборщик работает и после частичного сбоя, но не объявляет запуск успешным.

```bash
python scripts/check_environment.py --mode all
python scripts/test_training.py
python scripts/smoke_heightmap.py --output runs/smoke
python scripts/prepare_local_data.py --config configs/kartverket.yaml --inspect
python scripts/prepare_local_data.py --config configs/kartverket.yaml
python scripts/train_heightmap.py --config configs/experiments/unet.yaml
```

`test_training.py --allow-skips` позволяет ограниченную диагностику без PyTorch; вывод INCOMPLETE не подтверждает работоспособность моделей. Smoke завершится ошибкой до создания синтетических данных, если PyTorch не установлен.

CLI не устанавливают ПО. RGB-обучение может скачать закреплённые исходники/веса DINO только при явном `encoder.allow_download=true`; smoke этого не требует. Notebook 00 содержит отдельный явно включённый установщик. Старый `setup_environment.sh` сохранён как установщик исходного шаблона; для нового workflow предпочтителен 00 и [IMAGE_WORKFLOW.md](../docs/IMAGE_WORKFLOW.md).
