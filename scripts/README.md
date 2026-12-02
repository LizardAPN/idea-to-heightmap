# CLI проекта

Запускайте скрипты тем Python, которым открывается notebook. Скрипты добавляют `src/` в import path; editable-install самого проекта не обязателен, если зависимости уже установлены. Новый RGB CLI разрешает пути от корня проекта независимо от cwd внутри него; `--project-root` задаёт корень явно. Старые самостоятельные CLI ниже по-прежнему удобнее вызывать из корня.

| Скрипт | Назначение |
|---|---|
| `image_pipeline.py` | RGB API: status, data, audit, train, evaluate, generate; пути относительно project root |
| `collect_run_report.py` | Собирает ограниченный ZIP отчётов текущего корпуса и UNet studies; `--include-visuals` добавляет ограниченные prediction NPZ, сравнительные PNG и канонические RGB-копии; без весов, полного корпуса и отправки в сеть |
| `test_image_pipeline.py` | Новые data/geometry/models/resume/inference tests; skips дают exit 2 без явного data-only флага |
| `smoke_image_pipeline.py` | Отдельная техническая CPU-проверка четырёх сохранённых RGB-моделей; не является активным UNet study, требует PyTorch |
| `validate_image_notebooks.py` | Находит девять этапов 00–08 по registry/metadata; проверяет схему/синтаксис. `--execute` запускает зарегистрированный smoke-маршрут в Jupyter, выключая установку/downloads в копиях |
| `build_image_notebooks.py` | Пересоздаёт авторские 00–08, сохраняя перенесённые расположения и стабильные cell IDs; пользователю для экспериментов не требуется |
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

Первый baseline проходит notebooks 00–06 с UNet по умолчанию. Для следующего цикла готового baseline используется [07_refine_unet.ipynb](../notebooks/07_refine_unet.ipynb) и [UNET_REFINEMENT.md](../docs/UNET_REFINEMENT.md): два контролируемых варианта, общий validation и галерея из папки `data/references/images/` через фиксированный manifest. Study не меняет активную selection. DDPM/LDM/DiT сохраняются, но новые эксперименты по умолчанию их не запускают.

В 05 `MAX_EVAL_SAMPLES=None` означает весь pilot/full validation; test и domain opt-in. Проверенные результаты новой версии смотри в [IMAGE_VALIDATION.md](../docs/IMAGE_VALIDATION.md). Исторический master CI с 119 RGB/39 DEM тестами и семью kernels относится к версии до добавления 07.

Первый локальный запуск и отправляемый отчёт описаны в [LOCAL_RUN_GUIDE.md](../docs/LOCAL_RUN_GUIDE.md). После запуска `python scripts/collect_run_report.py` выведет путь к ZIP в `outputs/run_reports/`; сборщик работает и после частичного сбоя, но не объявляет запуск успешным.

В 07 `ALLOW_MODEL_DOWNLOAD=False` по умолчанию: требуются DINO, уже подготовленный для baseline, и его исходники в кэше. Сборка отчёта с `--include-visuals` локальная; перед передачей ZIP проверь manifest, поскольку в него входят копии пользовательских референсов.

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

## Geometry/detail study

[08_geometry_and_detail.ipynb](../notebooks/08_geometry_and_detail.ipynb) использует `heightmap_image.geometry_detail_study` и отдельный frozen benchmark. `python scripts/collect_run_report.py --geometry-detail --include-visuals` собирает только последний зарегистрированный study из `runs/geometry_detail/latest.json`, включая его новые корпуса. Численные метаданные имеют приоритет перед PNG/NPZ; веса и полный датасет исключены. Протокол: [UNET_GEOMETRY_DETAIL.md](../docs/UNET_GEOMETRY_DETAIL.md).
