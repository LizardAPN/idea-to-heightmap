"""Auditable exploratory analysis of prepared, metric DEM patches.

No ML framework, private service, or extra download is needed. Histograms count
every retained pixel occurrence; invalid data never becomes sea-level terrain.
Slope distributions are restricted to the explicitly approximate land mask.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .download import sha256_file


SPLIT_ORDER = ("train", "val", "test")
COLORS = ("#246A73", "#C47B35", "#77558D", "#677D35", "#A24D55")


def load_manifest(processed_dir: str | Path) -> list[dict[str, Any]]:
    """Read the JSONL manifest and reject an empty or malformed dataset."""
    path = Path(processed_dir) / "manifest.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path}. Сначала выполните этап prepare.")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"{path} не содержит принятых патчей.")
    required = {"patch_id", "path", "source_id", "region", "split", "row", "col", "resolution_m", "sha256"}
    for record in records:
        missing = required.difference(record)
        if missing:
            raise ValueError(f"В manifest отсутствуют поля {sorted(missing)}.")
        if record["split"] not in SPLIT_ORDER:
            raise ValueError(f"Неизвестный split: {record['split']!r}")
    if len({record["patch_id"] for record in records}) != len(records):
        raise ValueError("В manifest повторяются patch_id.")
    return records


def load_patch(processed_dir: str | Path, record: dict[str, Any]) -> dict[str, Any]:
    """Verify and load an NPZ without pickle, only inside the dataset."""
    root = Path(processed_dir).resolve()
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Путь патча выходит за пределы processed_dir.")
    if not record.get("sha256") or sha256_file(path) != record["sha256"]:
        raise ValueError(f"{record['patch_id']}: SHA-256 не совпадает с manifest.")
    with np.load(path, allow_pickle=False) as source:
        data = {name: np.array(source[name]) for name in ("height_m", "valid_mask", "land_proxy", "slope_deg")}
        data["metadata"] = json.loads(str(source["metadata"].item())) if "metadata" in source else {}
    shape = data["height_m"].shape
    if len(shape) != 3 or shape[0] != 1 or any(data[key].shape != shape for key in ("valid_mask", "land_proxy", "slope_deg")):
        raise ValueError(f"{record['patch_id']}: ожидались одинаковые массивы (1,H,W), получено {shape}.")
    data["valid_mask"] = data["valid_mask"].astype(bool)
    data["land_proxy"] = data["land_proxy"].astype(bool)
    if not np.isfinite(data["height_m"][data["valid_mask"]]).all():
        raise ValueError(f"{record['patch_id']}: NaN/Inf в валидных высотах.")
    if np.any(data["land_proxy"] & ~data["valid_mask"]):
        raise ValueError(f"{record['patch_id']}: land_proxy выходит за valid_mask.")
    return data


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _pixel_digest(height: np.ndarray, valid: np.ndarray) -> str:
    canonical = np.where(valid, height, 0).astype("<f4", copy=False)
    canonical[canonical == 0] = 0  # Canonicalize signed zero.
    return hashlib.sha256(canonical.tobytes() + valid.astype(np.uint8).tobytes()).hexdigest()


def _weighted_moments(parts: list[dict[str, Any]], prefix: str, count_key: str) -> tuple[float | None, float | None]:
    count = sum(part[count_key] for part in parts)
    if not count:
        return None, None
    mean = sum(part[f"{prefix}_sum"] for part in parts) / count
    variance = max(0.0, sum(part[f"{prefix}_sumsq"] for part in parts) / count - mean**2)
    return float(mean), float(math.sqrt(variance))


def _hist_percentile(counts: np.ndarray, edges: np.ndarray, q: float) -> float | None:
    """Within-bin interpolation; explicitly an estimate, not an exact quantile."""
    n = int(counts.sum())
    if n == 0:
        return None
    cumsum = np.cumsum(counts)
    rank = q * n
    index = min(int(np.searchsorted(cumsum, rank, side="right")), len(counts) - 1)
    before = 0 if index == 0 else int(cumsum[index - 1])
    fraction = min(1.0, max(0.0, (rank - before) / max(1, counts[index])))
    return float(edges[index] + fraction * (edges[index + 1] - edges[index]))


def _source_bounds(record: dict[str, Any], preparation: dict[str, Any]) -> list[float] | None:
    if "source_bounds_wgs84" in record:
        return list(record["source_bounds_wgs84"])
    sources = preparation.get("sources", [])
    if isinstance(sources, dict):
        sources = [dict(value, source_id=key) for key, value in sources.items()]
    for source in sources:
        if source.get("source_id", source.get("id")) == record["source_id"]:
            bounds = source.get("bounds_wgs84", source.get("source_bounds_wgs84"))
            if bounds:
                return list(bounds)
    return None


def audit_splits(records: list[dict[str, Any]], preparation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Check source identities, hashes, and geographic footprint intersections.

    This proves separation for the selected sources, not representativeness or
    the absence of domain shift. A missing geographic footprint is unverified.
    """
    preparation = preparation or {}
    source_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    representatives: dict[str, dict[str, Any]] = {}
    for record in records:
        source_splits[record["source_id"]].add(record["split"])
        if record.get("source_sha256"):
            hash_splits[record["source_sha256"]].add(record["split"])
        representatives[record["source_id"]] = record
    reused_ids = {key: sorted(value) for key, value in source_splits.items() if len(value) > 1}
    reused_hashes = {key: sorted(value) for key, value in hash_splits.items() if len(value) > 1}
    bounds = {key: _source_bounds(record, preparation) for key, record in representatives.items()}
    missing_bounds = [key for key, value in bounds.items() if value is None]
    overlaps = []
    items = list(representatives.items())
    for i, (left_id, left) in enumerate(items):
        for right_id, right in items[i + 1 :]:
            if left["split"] == right["split"] or not bounds[left_id] or not bounds[right_id]:
                continue
            a, b = bounds[left_id], bounds[right_id]
            if min(a[2], b[2]) > max(a[0], b[0]) + 1e-8 and min(a[3], b[3]) > max(a[1], b[1]) + 1e-8:
                overlaps.append([left_id, right_id])
    return {
        "source_ids_crossing_splits": reused_ids,
        "source_hashes_crossing_splits": reused_hashes,
        "source_bounds_missing": missing_bounds,
        "cross_split_geographic_overlaps": overlaps,
        "geographic_separation_verified": not missing_bounds and not overlaps,
        "source_separation_passed": not reused_ids and not reused_hashes and not overlaps,
        "source_bounds_wgs84": bounds,
    }


def analyze_dataset(processed_dir: str | Path, report_dir: str | Path) -> dict[str, Any]:
    """Recompute data statistics, validation results, and four figure artifacts.

    Exact histograms use all retained pixel occurrences and bounded memory.
    Regional p02/p50/p98 are interpolated histogram estimates with a recorded
    bin width. Per-patch quantiles are exact. No data is normalized or modified.
    """
    processed_dir, report_dir = Path(processed_dir), Path(report_dir)
    records = load_manifest(processed_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = processed_dir / "summary.json"
    preparation = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    config_path = processed_dir / "config.snapshot.json"
    configuration = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    product = preparation.get("product", configuration.get("product", configuration.get("data_kind", "DEM")))
    product_kind = configuration.get("data_kind", "DSM" if "Copernicus" in product else product if product in ("DTM", "DSM") else "DEM")
    datums = sorted({record.get("vertical_datum", preparation.get("vertical_datum", "не указан")) for record in records})
    datum_label = ", ".join(datums)
    normalization_path = processed_dir / "normalization.json"
    normalization = json.loads(normalization_path.read_text(encoding="utf-8")) if normalization_path.exists() else {}

    # Bounds in the manifest are checked against actual data below. A second
    # streaming pass is unnecessary when preparation supplied these extrema.
    extrema = [(float(record["height_min_m"]), float(record["height_max_m"])) for record in records]
    hmin, hmax = min(item[0] for item in extrema), max(item[1] for item in extrema)
    if not np.isfinite([hmin, hmax]).all():
        raise ValueError("Некорректный диапазон высот manifest.")
    height_edges = np.linspace(hmin, max(hmax, hmin + 1e-6), 2049, dtype=np.float64)
    slope_edges = np.linspace(0.0, 90.0, 181, dtype=np.float64)
    group_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    internal: dict[str, list[dict[str, Any]]] = defaultdict(list)
    histograms: dict[str, dict[str, np.ndarray]] = {}
    patch_rows: list[dict[str, Any]] = []
    digest_records: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        data = load_patch(processed_dir, record)
        height, valid, land, slope = (data[name][0] for name in ("height_m", "valid_mask", "land_proxy", "slope_deg"))
        values = height[valid].astype(np.float64)
        if values.size == 0:
            raise ValueError(f"{record['patch_id']}: нет валидных пикселей.")
        if values.min() < hmin - 1e-5 or values.max() > hmax + 1e-5:
            raise ValueError(f"{record['patch_id']}: высоты не соответствуют manifest, запустите prepare заново.")
        land_valid = valid & land
        slope_valid = land_valid & np.isfinite(slope)
        land_slopes = slope[slope_valid].astype(np.float64)
        if land_slopes.size and (land_slopes.min() < 0 or land_slopes.max() > 90.0001):
            raise ValueError(f"{record['patch_id']}: уклон вне диапазона [0,90].")
        quantiles = np.percentile(values, [2, 50, 98])
        row = {
            "patch_id": record["patch_id"], "source_id": record["source_id"],
            "region": record["region"], "split": record["split"],
            "height_px": int(height.shape[0]), "width_px": int(height.shape[1]),
            "resolution_m": float(record["resolution_m"]),
            "footprint_width_m": float(height.shape[1] * record["resolution_m"]),
            "footprint_height_m": float(height.shape[0] * record["resolution_m"]),
            "valid_pixels": int(valid.sum()), "land_proxy_pixels": int(land_valid.sum()),
            "land_slope_pixels": int(slope_valid.sum()),
            "valid_fraction": float(valid.mean()),
            "land_proxy_fraction_of_valid": float(land_valid.sum() / valid.sum()),
            "height_min_m": float(values.min()), "height_max_m": float(values.max()),
            "height_mean_m": float(values.mean()), "height_std_m": float(values.std()),
            "height_p02_m": float(quantiles[0]), "height_p50_m": float(quantiles[1]),
            "height_p98_m": float(quantiles[2]), "relief_m": float(np.ptp(values)),
            "land_slope_mean_deg": float(land_slopes.mean()) if land_slopes.size else None,
            "land_slope_p95_deg": float(np.percentile(land_slopes, 95)) if land_slopes.size else None,
            "steep_land_fraction_gt30deg": float((land_slopes > 30).mean()) if land_slopes.size else None,
        }
        patch_rows.append(row)
        region_key = f"{record['split']} | {record['region']}"
        group_records[region_key].append(record)
        internal[region_key].append({
            **row,
            "height_sum": float(values.sum()), "height_sumsq": float(np.dot(values, values)),
            "slope_sum": float(land_slopes.sum()), "slope_sumsq": float(np.dot(land_slopes, land_slopes)),
            "steep_count": int((land_slopes > 30).sum()),
        })
        histograms.setdefault(region_key, {
            "height": np.zeros(len(height_edges) - 1, dtype=np.int64),
            "land_slope": np.zeros(len(slope_edges) - 1, dtype=np.int64),
        })
        histograms[region_key]["height"] += np.histogram(values, bins=height_edges)[0]
        histograms[region_key]["land_slope"] += np.histogram(land_slopes, bins=slope_edges)[0]
        digest_records[_pixel_digest(height, valid)].append({"patch_id": record["patch_id"], "split": record["split"]})

    region_rows = []
    for key in sorted(internal, key=lambda item: SPLIT_ORDER.index(item.split(" | ", 1)[0])):
        parts = internal[key]
        mean, std = _weighted_moments(parts, "height", "valid_pixels")
        slope_mean, slope_std = _weighted_moments(parts, "slope", "land_slope_pixels")
        valid_count = sum(item["valid_pixels"] for item in parts)
        land_count = sum(item["land_proxy_pixels"] for item in parts)
        slope_count = sum(item["land_slope_pixels"] for item in parts)
        region_rows.append({
            "region": parts[0]["region"], "split": parts[0]["split"],
            "sources": len({item["source_id"] for item in parts}), "patches": len(parts),
            "valid_pixels": valid_count, "land_proxy_pixels": land_count,
            "land_proxy_fraction_of_valid": float(land_count / valid_count),
            "height_min_m": min(item["height_min_m"] for item in parts),
            "height_max_m": max(item["height_max_m"] for item in parts),
            "height_mean_m": mean, "height_std_m": std,
            "height_p02_approx_m": _hist_percentile(histograms[key]["height"], height_edges, .02),
            "height_p50_approx_m": _hist_percentile(histograms[key]["height"], height_edges, .50),
            "height_p98_approx_m": _hist_percentile(histograms[key]["height"], height_edges, .98),
            "land_slope_mean_deg": slope_mean, "land_slope_std_deg": slope_std,
            "steep_land_fraction_gt30deg": sum(item["steep_count"] for item in parts) / slope_count if slope_count else None,
            "median_patch_relief_m": float(np.median([item["relief_m"] for item in parts])),
        })
    checks = audit_splits(records, preparation)
    duplicate_groups = [group for group in digest_records.values() if len({item["split"] for item in group}) > 1]
    checks["cross_split_identical_height_patches"] = duplicate_groups
    train_parts = [part for parts in internal.values() for part in parts if part["split"] == "train"]
    train_mean, train_std = _weighted_moments(train_parts, "height", "valid_pixels")
    train_sources = sorted({row["source_id"] for row in train_parts})
    train_pixels = sum(row["valid_pixels"] for row in train_parts)
    norm_check = (
        normalization.get("split") == "train"
        and sorted(normalization.get("source_ids", [])) == train_sources
        and normalization.get("pixel_count") == train_pixels
        and train_mean is not None and train_std is not None
        and math.isclose(float(normalization.get("mean_m", math.nan)), train_mean, rel_tol=1e-6, abs_tol=1e-6)
        and math.isclose(float(normalization.get("std_m", math.nan)), train_std, rel_tol=1e-6, abs_tol=1e-6)
    )
    checks["train_normalization_matches_recomputed_pixels"] = bool(norm_check)
    checks["all_required_checks_passed"] = bool(checks["source_separation_passed"] and checks["geographic_separation_verified"] and not duplicate_groups and norm_check)
    summary = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": preparation.get("dataset_id", processed_dir.name),
        "source_product": product,
        "data_kind": product_kind,
        "vertical_datums": datums,
        "vertical_datum_status": sorted({source.get("vertical_datum_status", "source_metadata")
                                          for source in preparation.get("raw_sources", [])}),
        "patch_count": len(records),
        "source_count": len({record["source_id"] for record in records}),
        "patch_counts_by_split": dict(Counter(record["split"] for record in records)),
        "valid_pixel_occurrences": sum(row["valid_pixels"] for row in patch_rows),
        "height_range_m": [hmin, hmax],
        "resolution_m": sorted({record["resolution_m"] for record in records}),
        "patch_sizes_px": sorted({f"{row['height_px']}x{row['width_px']}" for row in patch_rows}),
        "population": "Только принятые патчи; пиксели учитываются с повторениями при перекрывающемся stride.",
        "land_proxy_definition": "height_m > land_threshold_m из конфигурации, только valid; это не маска воды.",
        "slope_population": "Только finite slope_deg на valid land_proxy, море/низкая суша ниже порога исключены.",
        "histograms": "Точные counts по всем pixel occurrences, без случайной подвыборки.",
        "regional_height_quantiles": "Оценка из общей гистограммы с линейной интерполяцией внутри bin.",
        "regional_height_quantile_bin_width_m": float(height_edges[1] - height_edges[0]),
        "per_patch_quantiles": "Точные numpy.percentile по valid pixels каждого патча.",
        "regions": region_rows,
        "normalization": normalization,
        "checks": checks,
        "preparation": preparation,
        "limitations": [
            ("DSM описывает поверхность: деревья/постройки могут влиять на высоту." if product_kind == "DSM" else
             "DTM выбран как модель рельефа; продукт и вертикальный датум сверяются с метаданными экспорта." if product_kind == "DTM" else
             "Тип модели и вертикальный датум нужно проверить в метаданных источника."),
            "Это патчи поверхности; вода не предоставляет глубину озера или моря.",
            "Объём и представительность выбранных регионов требуют отдельной оценки до обучения генератора.",
            "Разделение по регионам предотвращает локальную утечку, но одновременно создаёт domain shift.",
            "Перепроекция не добавляет деталей к исходным измерениям; размер целевой ячейки указан в resolution_m.",
            "Footprint принятых патчей, м: " + "; ".join(sorted({f"{row['footprint_width_m']:g}×{row['footprint_height_m']:g}" for row in patch_rows})) + ". Это фрагменты территории, без гарантии целого острова.",
            "RGB-снимки, подписи, маски озёр и измеренная батиметрия в этом наборе отсутствуют.",
        ],
    }
    _write_csv(report_dir / "patch_statistics.csv", patch_rows)
    _write_csv(report_dir / "region_statistics.csv", region_rows)
    np.savez_compressed(report_dir / "histograms.npz", height_edges_m=height_edges, slope_edges_deg=slope_edges,
                        region_keys=np.array(list(histograms)),
                        height_counts=np.stack([item["height"] for item in histograms.values()]),
                        land_slope_counts=np.stack([item["land_slope"] for item in histograms.values()]))
    figures = _make_figures(processed_dir, report_dir, records, patch_rows, region_rows, histograms, height_edges, slope_edges,
                            product_kind=product_kind, vertical_datum=datum_label)
    summary["figures"] = figures
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def _make_figures(processed_dir: Path, report_dir: Path, records: list[dict[str, Any]],
                  patch_rows: list[dict[str, Any]], region_rows: list[dict[str, Any]],
                  histograms: dict[str, dict[str, np.ndarray]], height_edges: np.ndarray,
                  slope_edges: np.ndarray, product_kind: str = "DEM", vertical_datum: str = "не указан") -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "figure.facecolor": "white", "savefig.facecolor": "white"})
    source_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        source_records[record["source_id"]].append(record)
    source_ids = list(source_records)
    fig, axes = plt.subplots(1, len(source_ids), figsize=(5 * len(source_ids), 5.8), squeeze=False, constrained_layout=True)
    vmin, vmax = float(height_edges[0]), float(height_edges[-1])
    for axis, source_id in zip(axes[0], source_ids):
        subset = source_records[source_id]
        example = load_patch(processed_dir, subset[0])["height_m"][0]
        patch_h, patch_w = example.shape
        height = max(int(item["row"]) + patch_h for item in subset)
        width = max(int(item["col"]) + patch_w for item in subset)
        scale = 1
        while max(height, width) / scale > 900 and patch_h % (scale * 2) == 0:
            scale *= 2
        mosaic = np.full((math.ceil(height / scale), math.ceil(width / scale)), np.nan, dtype=np.float32)
        for item in subset:
            patch = load_patch(processed_dir, item)
            sampled = np.where(patch["valid_mask"][0], patch["height_m"][0], np.nan)[::scale, ::scale]
            row, col = int(item["row"]) // scale, int(item["col"]) // scale
            mosaic[row : row + sampled.shape[0], col : col + sampled.shape[1]] = sampled
        spacing = float(subset[0]["resolution_m"])
        image = axis.imshow(mosaic, cmap="terrain", vmin=vmin, vmax=vmax,
                            extent=(0, width * spacing / 1000, height * spacing / 1000, 0), interpolation="nearest")
        axis.set_facecolor("#E7E7E7")
        axis.set_title(f"{subset[0]['region']} · {subset[0]['split']}\n{len(subset)} патчей")
        axis.set_xlabel("Смещение к востоку, км")
        axis.set_ylabel("Смещение к югу, км")
        axis.set_aspect("equal")
    fig.colorbar(image, ax=list(axes[0]), label=f"{product_kind}-высота, м ({vertical_datum})", shrink=.7)
    fig.suptitle("Принятые патчи на метрической сетке\nСерые клетки — исключённые участки или отсутствие покрытия; это не море", fontsize=14)
    overview = "01_regions.png"
    fig.savefig(report_dir / overview, dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    sorted_keys = [f"{row['split']} | {row['region']}" for row in region_rows]
    for i, key in enumerate(sorted_keys):
        counts = histograms[key]
        color = COLORS[i % len(COLORS)]
        # Rebin only for display; the stored histogram keeps 2048 bins.
        h = counts["height"].reshape(-1, 16).sum(axis=1)
        edges = height_edges[::16]
        axes[0, 0].stairs(h / max(1, h.sum()), edges, label=key, color=color, linewidth=1.8)
        slopes = counts["land_slope"]
        axes[0, 1].stairs(slopes / max(1, slopes.sum()), slope_edges, label=key, color=color, linewidth=1.8)
    axes[0, 0].set(title="Распределение высот — все valid pixels", xlabel="Высота, м", ylabel="Доля пикселей в интервале")
    axes[0, 1].set(title="Уклоны — только land_proxy", xlabel="Уклон, градусы", ylabel="Доля пикселей в интервале", xlim=(0, 90))
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    relief_groups = [[row["relief_m"] for row in patch_rows if f"{row['split']} | {row['region']}" == key] for key in sorted_keys]
    axes[1, 0].boxplot(relief_groups, tick_labels=[key.replace(" | ", "\n") for key in sorted_keys], showmeans=True)
    axes[1, 0].set(title="Перепад высот внутри патча", ylabel="max − min, м")
    x = np.arange(len(region_rows))
    axes[1, 1].bar(x, [row["patches"] for row in region_rows], color=[COLORS[i % len(COLORS)] for i in x])
    axes[1, 1].set(xticks=x, xticklabels=[key.replace(" | ", "\n") for key in sorted_keys], title="Размеры групп после фильтрации", ylabel="Количество патчей")
    for i, row in enumerate(region_rows):
        axes[1, 1].text(i, row["patches"], str(row["patches"]), ha="center", va="bottom")
    for axis in axes.flat:
        axis.grid(axis="y", alpha=.18)
    fig.suptitle("Различия регионов: split по географии не устраняет domain shift", fontsize=14)
    distributions = "02_distributions.png"
    fig.savefig(report_dir / distributions, dpi=145)
    plt.close(fig)

    selected_id = max(patch_rows, key=lambda row: row["relief_m"])["patch_id"]
    selected = next(record for record in records if record["patch_id"] == selected_id)
    data = load_patch(processed_dir, selected)
    h = np.where(data["valid_mask"][0], data["height_m"][0], np.nan)
    res = float(selected["resolution_m"])
    extent = (0, h.shape[1] * res / 1000, h.shape[0] * res / 1000, 0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    image = axes[0, 0].imshow(h, cmap="terrain", extent=extent, interpolation="nearest")
    fig.colorbar(image, ax=axes[0, 0], label="Высота, м", shrink=.8)
    axes[0, 0].set_title(f"{product_kind}: высоты в метрах, {vertical_datum}")
    hillshade = LightSource(azdeg=315, altdeg=45).hillshade(np.nan_to_num(h), vert_exag=1, dx=res, dy=res)
    hillshade[~data["valid_mask"][0]] = np.nan
    axes[0, 1].imshow(hillshade, cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    axes[0, 1].set_title("Отмывка: реальный горизонтальный масштаб")
    image = axes[1, 0].imshow(data["slope_deg"][0], cmap="magma", vmin=0, vmax=75, extent=extent, interpolation="nearest")
    fig.colorbar(image, ax=axes[1, 0], label="Уклон, °", shrink=.8)
    axes[1, 0].set_title("Уклон: NaN там, где нельзя вычислить")
    image = axes[1, 1].imshow(data["land_proxy"][0], cmap="Blues", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    fig.colorbar(image, ax=axes[1, 1], label="0: ниже порога; 1: proxy суши", ticks=[0, 1], shrink=.8)
    axes[1, 1].set_title("Порог высоты: land_proxy, не маска воды")
    for axis in axes.flat:
        axis.set(xlabel="К востоку, км", ylabel="К югу, км")
    fig.suptitle(f"Диагностика наиболее контрастного патча\n{selected_id}", fontsize=13)
    diagnostics = "03_patch_diagnostics.png"
    fig.savefig(report_dir / diagnostics, dpi=145)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 7), constrained_layout=True)
    axis = fig.add_subplot(111, projection="3d")
    yy, xx = np.mgrid[: h.shape[0], : h.shape[1]]
    # Same units on all axes and matched box aspect: no hidden vertical exaggeration.
    axis.plot_surface(xx * res / 1000, yy * res / 1000, h / 1000, cmap="terrain", rcount=80, ccount=80, linewidth=0, antialiased=True)
    axis.set(xlabel="Восток, км", ylabel="Юг, км", zlabel="Высота, км",
             title=f"3D-проверка формы · {selected_id}\nВертикальный масштаб ×1; {product_kind}, фрагмент территории")
    z_extent = max(.05, float(np.nanmax(h) - np.nanmin(h)) / 1000)
    axis.set_box_aspect((max(.001, (h.shape[1] - 1) * res / 1000), max(.001, (h.shape[0] - 1) * res / 1000), z_extent))
    axis.view_init(elev=33, azim=-55)
    surface = "04_surface.png"
    fig.savefig(report_dir / surface, dpi=145)
    plt.close(fig)
    return [overview, distributions, diagnostics, surface]
