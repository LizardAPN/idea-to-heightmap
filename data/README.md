# Данные idea-to-heightmap

`configs/data.yaml` — версионируемый манифест трёх исходных COG GeoTIFF: URL, SHA-256, точный размер, географическая группа, split и целевая CRS. Файлы загружаются публичным HTTPS без credentials.

- `raw/copdem30_pilot/`: исходные DEM, `.download.json` рядом с каждым файлом, `downloads.json` с общим provenance.
- `processed/copdem30_pilot/projected/`: метрическая UTM-сетка с исходным вертикальным datum.
- `processed/copdem30_pilot/patches/`: NPZ с высотами в метрах и масками.
- `processed/copdem30_pilot/manifest.jsonl`: геопривязка, источники, checksums каждого патча.
- `processed/copdem30_pilot/normalization.json`: mean/std только по train.

Сырые и обработанные массивы не коммитятся. Повторно получить их можно командой `python scripts/data_pipeline.py all --config configs/data.yaml`.

Лицензия данных, ссылки и ограничения: [SOURCES.md](SOURCES.md). Технический контракт: [../docs/DATASET.md](../docs/DATASET.md).
