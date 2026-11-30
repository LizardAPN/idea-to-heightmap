# Конфигурации

| Путь | Назначение |
|---|---|
| `kartverket.yaml` | Локальные DTM GeoTIFF: paths, datum, CRS, шаг, окна, фильтры, географический buffer и лимиты |
| `experiments/unet.yaml` | Детерминированная U-Net |
| `experiments/ddpm.yaml` | Диффузия в пространстве высот |
| `experiments/ldm.yaml` | VAE, затем latent diffusion |
| `experiments/dit.yaml` | Диффузионный Transformer |
| `data.yaml` | Предыдущий Copernicus DEM pilot с URL, размерами и SHA-256 |
| `config.yaml` | Сохранённый legacy CSV/Random Forest шаблон; не используется новым обучением |

Эксперименты читаются через `heightmap_ml.config.load_experiment`. Проверяются ключи, значения и совместимость параметров. Конфиг содержит family, seed, data, conditioning, model, diffusion, vae, training и output_dir. Общие значения по умолчанию зафиксированы в `src/heightmap_ml/config.py`.

Для нового эксперимента скопируйте YAML и задайте отдельный output_dir. Обучение сохраняет развёрнутый конфиг и fingerprint. Resume допускает изменение пути данных/output, device и num_workers, но требует ту же семантику модели, schedule, conditioning и обучения, включая общее число epochs. Весь каталог run должен быть перенесён вместе с last/best checkpoints.

Не смешивайте prepared-наборы с разным resolution_m или vertical_datum. Изменение масштаба, split, raw-файлов или фильтров требует новой подготовки и новой train-нормализации. `vertical_datum` берётся из метаданных экспорта; значения NN2000:2018 и NN2000:2025 не взаимозаменяемы.

Подробные команды: [TRAINING.md](../docs/TRAINING.md). Математика и значения коэффициентов: [ARCHITECTURES.md](../docs/ARCHITECTURES.md).
