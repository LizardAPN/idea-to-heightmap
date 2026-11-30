# Данные idea-to-heightmap

## Парные изображения и Terrain

Notebook 02 создаёт корпус `processed/image_<profile>_<source>_<tag>_<backend>/` по плану из 00.
В нём находятся `manifest.jsonl`, `dataset.json`, `normalization.json`, численные
геометрии, RGB и auxiliary depth/masks. Procedural-режим не требует скачанных
данных. Все ракурсы/стили одного Terrain остаются в одном split; нормализация
использует только уникальные train-геометрии.

Режим `mixed` или `dem` принимает уже подготовленный `processed/kartverket_dtm4`,
описанный ниже. Географические splits сохраняются; изменение физического
масштаба и вертикальной системы записывается в metadata. Backend `unity`
перерендеривает исходные геометрии настоящим Unity Editor в отдельном проекте.

Свои PNG/JPG можно держать в `references/` или передать по произвольному пути в
notebook 06; они не являются размеченным train dataset. Исходные изображения,
генерации, численные карты и weights в Git не добавляются. Полный контракт:
[IMAGE_WORKFLOW.md](../docs/IMAGE_WORKFLOW.md), [UNITY_DATASET.md](../docs/UNITY_DATASET.md).

## Основной локальный набор: Kartverket DTM

```text
raw/kartverket/
  train/region_train_a/*.tif
  val/region_val_a/*.tif
  test/region_test_a/*.tif
processed/kartverket_dtm4/
  projected/            # перепроецированные региональные мозаики
  patches/              # height_m, valid_mask, slope_deg, metadata в NPZ
  manifest.jsonl        # split, геопривязка и SHA каждого патча
  normalization.json    # mean/std только по принятым train-пикселям
  sources.json          # происхождение и hashes исходных TIFF
  summary.json          # принятые/отброшенные окна
```

До скачивания реальных данных основной raw-каталог отсутствует; notebook показывает это явно. Положите численные DTM GeoTIFF в папки регионов. Разные split должны содержать отдельные географические области. Внутри региона используйте одну native CRS и сетку; соседние тайлы объединяются до перепроекции и нарезки.

```bash
python scripts/prepare_local_data.py --config configs/kartverket.yaml --inspect
python scripts/prepare_local_data.py --config configs/kartverket.yaml
```

Метаданные экспорта определяют вертикальный datum, единицы и атрибуцию. Укажите точный datum в конфиге; pipeline не выполняет вертикальных преобразований. По умолчанию: 4 м/пиксель, 256×256, min relief 1 м, полностью валидные неперекрывающиеся патчи. Подробности и ограничения: [KARTVERKET.md](../docs/KARTVERKET.md).

## Условия для генерации

`conditions/*.npz` создаются через `heightmap_ml.conditioning.save_condition`. Высоты задаются в метрах; маска отличает неизвестное от известного нуля. Это отдельные пользовательские входы coarse/anchor baseline, не сырые DEM. Пример находится в `notebooks/baselines/02_evaluate_height_conditioned.ipynb`.

## Предыдущий пилот Copernicus

`configs/data.yaml` фиксирует три источника COG GeoTIFF: URL, SHA-256, размер, регион, split и CRS. Его файлы остаются в `raw/copdem30_pilot/` и `processed/copdem30_pilot/`. Повторное получение:

```bash
python scripts/data_pipeline.py all --config configs/data.yaml
```

Лицензия пилота: [SOURCES.md](SOURCES.md). Контракт прежнего pipeline: [DATASET.md](../docs/DATASET.md). DSM 30 м и DTM 4 м не объединяются в один training set автоматически.

Исходники, обработанные массивы и пользовательские условия исключены из Git. Повторная подготовка проверяет hashes; намеренная пересборка `--force` сохраняет предыдущий processed-каталог в backup.
