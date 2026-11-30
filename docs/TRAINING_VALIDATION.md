# Статус проверки этапа обучения

Дата: **30 ноября 2026 года**. Относится к ветке `train/kartverket-models`; предыдущий Copernicus pilot описан отдельно в `docs/VALIDATION.md`.

**PR остаётся draft.** Код четырёх моделей и общего workflow реализован, но в среде подготовки PR отсутствует PyTorch. Обучение/forward/backward/sampling здесь не выполнялись; готовых весов и результатов качества нет. Реальные Kartverket GeoTIFF пользователь ещё не предоставил. Пропущенные проверки не представлены как пройденные.

## Фактическое окружение

| Компонент | Проверенная версия/статус |
|---|---|
| ОС | Linux |
| Python | 3.13.5 (`/usr/bin/python3`) |
| NumPy | 2.2.4 |
| SciPy | 1.15.3 |
| Matplotlib | 3.10.1+dfsg1 |
| PyYAML | 6.0.2 |
| GDAL | 3.10.3 |
| nbformat | 5.9.1 |
| PyTorch / CUDA | Отсутствует / не выполнялось |
| Rasterio | Отсутствует; проверен backend GDAL |
| Настоящие Kartverket GeoTIFF | Отсутствуют |

ПО при выполнении задачи не устанавливалось. Dependencies в pyproject задают допустимые диапазоны, а не проверенный lock-файл; фактические версии training-окружения записываются в `environment.json` каждого run.

## Что действительно выполнено

```bash
/usr/bin/python3 scripts/test_training.py --allow-skips
```

Результат: **62 теста обнаружено, 46 выполнены успешно, 16 явно пропущены**. Команда печатает `INCOMPLETE`; это ограниченный прогон, а не успешный полный model gate.

| Группа | Результат |
|---|---|
| Предыдущие download/geometry/analysis-инварианты | 25 PASS |
| Локальный GeoTIFF importer и мозаика | 14 PASS |
| Конфигурации, conditions, Unity RAW | 7 PASS |
| Формы/градиенты моделей, diffusion math/sampling, losses | 13 SKIP: нет PyTorch |
| End-to-end training/reload/evaluate/generate/resume | 3 SKIP: нет PyTorch |

Новые local-тесты создают небольшие явно синтетические GeoTIFF в временных каталогах. Проверены native VRT до warp, совпадение результата разрезанного и цельного UTM32-растра после перепроекции, физические уклоны, nodata и отрицательные/нулевые высоты, split buffer, train-only normalization, hashes/cache/backup, метры/datum и ограничения размеров. Регрессия с одинаковым нулевым морем в трёх split подтверждает, что default min-relief фильтрует плоские патчи до duplicate detection.

Отдельно выполнен синтетический GeoTIFF путь `prepare → HeightmapDataset → analyze`: аудит успешен, получены четыре диагностические фигуры с метаданными DTM/NN2000. Это проверка геометрии и соединения data-кода, не анализ реальных экспортов пользователя.

Проверены также:

- синтаксис новых Python-файлов и четырёх YAML-конфигураций;
- валидация nbformat и отсутствие error outputs в прежних notebook 02/03/04 на момент проверки; актуальные пути: `01_prepare_dem` и `notebooks/baselines/`;
- **21 выполненная безопасная Python-ячейка**: 6 в 02, 7 в 03, 8 в 04;
- создание восьми синтетических NPZ, их чтение/контрольные суммы и разделение;
- RAW round-trip: физический диапазон, ориентация, 16-bit quantization и размер между крайними отсчётами;
- отказ silent clipping и различие известного нуля/неизвестной высоты;
- отказ старой VAE-фазы при более новой train-фазе в истории (проверена чистая Python-функция, не Torch resume);
- `--help` шести CLI, Makefile dry run и `git diff --check`.

Notebook-ячейки выполнены `scripts/execute_data_notebook.py`: это ограниченный последовательный Python runner, **не полноценное Jupyter-ядро**. Ветви подготовки реальных данных и обучения выключены; отсутствие файлов/PyTorch/checkpoint отображается в outputs. Эти outputs не являются примерами обученной генерации.

## Ожидаемые отказы в текущем окружении

| Команда | Наблюдаемый результат |
|---|---|
| `check_environment.py --mode all` | exit 1, отсутствует PyTorch |
| `test_training.py` без `--allow-skips` | exit 2, полный gate не выполняется |
| `smoke_heightmap.py --output runs/verification_no_torch` | exit 2 `Smoke NOT run`, каталог данных не создан |
| `prepare_local_data.py --config configs/kartverket.yaml --inspect` | exit 2, исходные GeoTIFF отсутствуют |

## Что нужно выполнить перед снятием draft

После явной установки подходящей CPU/CUDA-сборки PyTorch и зависимостей в выбранное окружение:

```bash
python scripts/check_environment.py --mode all
python scripts/test_training.py
python scripts/smoke_heightmap.py --output runs/smoke_verified
```

Тестовый gate должен пройти **без skips**. Он проверяет реальные forward/backward, tiny training четырёх семейств, checkpoint round-trip, sampling, метрики, RAW, resume и совпадение прерванного/непрерывного CPU-прогона. В LDM дополнительно проверяется запрет возобновления старой VAE-фазы поверх уже начатой train-фазы.

Затем с реальными DTM:

```bash
python scripts/prepare_local_data.py --config configs/kartverket.yaml --inspect
python scripts/prepare_local_data.py --config configs/kartverket.yaml
python scripts/train_heightmap.py --config configs/experiments/unet.yaml
```

До длительного GPU-обучения выполнить ограниченный запуск на настоящих патчах в отдельном output_dir и сохранить реальное потребление VRAM, время и численную конечность loss/градиентов. Для LDM отдельно проверить reconstruction VAE. Rasterio, Windows, полноценный Jupyter kernel, CUDA/AMP и текущая GPU пользователя в этой сессии не проверялись.

Качество на val/test, достаточность данных, связность островов, гидрология, бесшовная генерация больших карт и перенос на фотографии/пользовательские рисунки остаются исследовательскими задачами. README и ARCHITECTURES не содержат выдуманных benchmark-результатов.
