# idea-to-heightmap

Управляемая генерация карт высот для Unity. **Текущий реализованный этап — реальные DEM: загрузка, подготовка и анализ.** Обучение четырёх архитектур и генерация по фотографии будут следующими этапами; готовых обученных моделей здесь пока нет.

## Первый запуск

Нужен Python 3.12+ и отдельное окружение. На Windows (PowerShell), если зависимости ещё не установлены:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[geo,notebook]"
.venv\Scripts\python.exe scripts/data_pipeline.py all --config configs/data.yaml
.venv\Scripts\python.exe -m jupyter lab notebooks/01_data_exploration.ipynb
```

Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[geo,notebook]'
.venv/bin/python scripts/data_pipeline.py all --config configs/data.yaml
.venv/bin/python -m jupyter lab notebooks/01_data_exploration.ipynb
```

Эти команды устанавливают зависимости только в выбранное окружение, когда **ты сам их запускаешь**. Код не устанавливает пакеты автоматически. GPU, AWS-аккаунт, ключи и MLflow на этапе данных не нужны. Для GeoTIFF используется Rasterio; если его нет, можно запустить код уже существующим Python с GDAL bindings. Обе ветки реализованы, фактически проверена GDAL-ветка. Windows и установка pip-пакетов в этой рабочей сессии не проверялись.

### Что выполнит `all`

1. Скачает **3 Copernicus DEM GeoTIFF** суммарно **16 634 424 байта / 15,86 MiB**. URL, ожидаемые размеры и SHA-256 зафиксированы в `configs/data.yaml`.
2. Переведёт координаты из градусов в UTM с шагом 30 м.
3. Нарежет неперекрывающиеся патчи 128×128 и сохранит высоты в метрах, маску валидности, уклоны и provenance.
4. Рассчитает нормализацию только по train.
5. Запишет статистику и четыре графика в `reports/data_pilot/`.

Повторный запуск проверяет контрольные суммы и использует готовые данные. Для намеренной пересборки после изменения конфигурации добавь `--force`: прежний каталог останется рядом с суффиксом `.backup-...`. Сырые DEM не перезаписываются, если проверка целостности не проходит.

```bash
python scripts/data_pipeline.py inspect --config configs/data.yaml
python scripts/data_pipeline.py download --config configs/data.yaml
python scripts/data_pipeline.py prepare --config configs/data.yaml
python scripts/data_pipeline.py analyze --config configs/data.yaml
python scripts/test_data_pipeline.py
```

Команды `scripts/...` работают из корня репозитория без editable-install самого проекта, если зависимости уже доступны. `make data` делает то же, что `all`; `make test` и `make data-test` запускают новые тесты данных. Интерпретатор для Makefile можно задать через `PYTHON=/путь/к/python`.

## Что получилось на реальных данных

| Географическая группа | Split | Принятых патчей |
|---|---|---:|
| Часть Лофотен | train | 51 |
| Часть Фарер | val | 68 |
| Запад Skye / Гебриды | test | 167 |
| **Всего** | | **286** |

Это **пилот для проверки пайплайна и анализа**, а не полноценный корпус обучения. Группы разделены до нарезки. Такой split проверяет перенос на другую географию (OOD); по одному региону в группе нельзя сделать вывод о качестве модели в целом.

Патч 128×128 при 30 м/пиксель имеет footprint 3,84×3,84 км, расстояние между центрами крайних отсчётов — 3,81 км. Для маленького игрового острова около 800 м на такой сетке получается всего примерно 27 отсчётов по стороне. Для детальных утёсов нужен следующий датасет — DTM с шагом 1–5 м. Увеличение картинки до 2049×2049 новых измерений не создаёт.

## Один ноутбук

[notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) содержит исходный код расчётов, готовые результаты и графики. Запускается сверху вниз после `all`. В ноутбуке можно отдельно включить загрузку; по умолчанию он анализирует уже подготовленный пилот.

Для среды без Jupyter предусмотрен **ограниченный исполнитель обычных Python-ячеек** `scripts/execute_data_notebook.py`. Он сохраняет outputs и валидирует `.ipynb`, но не имитирует полноценное Jupyter-ядро и не поддерживает магии. См. его `--help`; фактический режим проверки записан в [docs/VALIDATION.md](docs/VALIDATION.md).

## Структура текущего этапа

```text
configs/data.yaml                  # точные источники, split, масштаб и фильтры
data/README.md                     # происхождение и правила хранения
data/SOURCES.md                    # лицензия, разрешение, ограничения
src/heightmap_data/
    config.py                      # валидация конфигурации
    download.py                    # bounded HTTPS + SHA256 + atomic writes
    geo.py                         # Rasterio / GDAL, CRS, nodata, slope
    prepare.py                     # патчи, географические split, нормализация
    dataset.py                     # безопасное чтение NPZ, numpy интерфейс
    analysis.py                    # воспроизводимые метрики и графики
    __main__.py                    # CLI
notebooks/01_data_exploration.ipynb  # единственный notebook
scripts/data_pipeline.py            # вход без установки проекта
scripts/test_data_pipeline.py       # офлайн unittest
tests/test_heightmap_*.py           # проверки инвариантов данных
docs/DATASET.md                    # форматы, математика, решения и ограничения
```

`data/raw/`, `data/processed/` и сгенерированные отчёты исключены из Git. Версионируются код, конфигурация с checksum, документация и небольшой исполненный notebook. Никаких токенов в конфигурации не требуется.

## Чтение патчей перед будущим обучением

```python
from heightmap_data.dataset import HeightmapDataset

train = HeightmapDataset('data/processed/copdem30_pilot', split='train')
example = train[0]
print(example['height'].shape)  # (1, 128, 128), float32, global train z-score
print(example['metadata']['resolution_m'])  # 30.0

# Высоты в метрах остаются отдельно. В будущих loss обязательно учитывать valid_mask.
height_m = example['height_m']
valid = example['valid_mask']
```

`land_proxy` и `slope_deg` вычислены из целевой высоты и предназначены для QA/слабой разметки. Это ещё не независимые входы image-to-heightmap. Фото, корректные камеры и семантические рисунки предстоит подготовить отдельным этапом. Простое включение уклона исходного target во вход модели даст некорректный эксперимент.

## Важные ограничения источника

- Это **DSM**: здания и растительность могут влиять на высоту. DTM без растительности — другой продукт.
- Озёра и море представлены поверхностью воды, а не дном. Батиметрии нет.
- Нулевое значение — допустимая высота, не автоматический `nodata`.
- `land_proxy = valid & (height_m > 1)` — только эвристика; это не маска всех озёр и не точная береговая линия.
- Отрицательные исходные высоты сохраняются. Они не доказывают наличие измеренного морского дна.
- Патчи — фрагменты природного рельефа, не обязательно острова целиком.

Источники и обязательная атрибуция: [data/SOURCES.md](data/SOURCES.md). Подробное устройство подготовки: [docs/DATASET.md](docs/DATASET.md).

## Исходный шаблон репозитория

Старые `src/data/make_dataset.py`, `src/models/`, `src/api/`, `params.yaml` и `configs/config.yaml` пока сохранены. Они относятся к прежнему CSV/Random Forest шаблону, **не обучают генератор рельефа и не вызываются новым data pipeline**. Исходный README сохранён в `docs/legacy/README_template.md`; legacy-зависимости вынесены в optional extra `legacy`.

Для текущего этапа используй `configs/data.yaml` и `scripts/data_pipeline.py`. Следующие шаги: расширение набора независимых регионов, качественный DTM мелкого масштаба, условия управления и только затем общий benchmark четырёх моделей.
