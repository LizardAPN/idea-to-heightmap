"""Portable notebook figures built from actual arrays and saved experiment logs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def set_plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": False, "figure.constrained_layout.use": True})


def plot_dataset(dataset_dir, *, count=4, split=None):
    import matplotlib.pyplot as plt
    from .data import load_records, load_numpy_sample
    rows = load_records(dataset_dir, split=split)
    selected, seen = [], set()
    for row in rows:
        if row["terrain_id"] not in seen:
            selected.append(row)
            seen.add(row["terrain_id"])
        if len(selected) == count:
            break
    fig, axes = plt.subplots(len(selected), 4, figsize=(14, 3.1 * len(selected)), squeeze=False)
    for axes_row, row in zip(axes, selected):
        sample = load_numpy_sample(dataset_dir, row)
        axes_row[0].imshow(sample["rgb"])
        axes_row[0].set_title(f"{row['split']} · {row['style_id']} · view {row['view_id']}")
        height = sample["height_m"].squeeze()
        extent = float(sample["extent_m"])
        image = axes_row[1].imshow(height, cmap="terrain", extent=(0, extent, extent, 0))
        fig.colorbar(image, ax=axes_row[1], label="Высота, м", shrink=.8)
        axes_row[1].set(title="Целевая heightmap", xlabel="X, м", ylabel="Расстояние от дальнего края, м")
        axes_row[2].imshow(sample["visible_mask"].squeeze(), cmap="gray", vmin=0, vmax=1)
        axes_row[2].set_title("Видимая земля: белым")
        depth = sample.get("scene_depth")
        if depth is not None:
            display = np.ma.masked_where(~np.isfinite(depth) | (depth <= 0), depth)
            image = axes_row[3].imshow(display, cmap="viridis")
            fig.colorbar(image, ax=axes_row[3], label="Optical-Z depth, м", shrink=.8)
            axes_row[3].set_title("Глубина финальной сцены")
        else:
            axes_row[3].text(.5, .5, "Depth отсутствует", ha="center", va="center")
        for index in (0, 2, 3):
            axes_row[index].set_axis_off()
    fig.suptitle("Обучающие пары: изображения, метры и наблюдаемая поверхность", fontsize=14)
    return fig


def plot_styles(dataset_dir):
    import matplotlib.pyplot as plt
    from .data import load_records, load_numpy_sample
    rows = load_records(dataset_dir)
    first = rows[0]
    selected = [r for r in rows if r["terrain_id"] == first["terrain_id"] and r["view_id"] == first["view_id"]]
    fig, axes = plt.subplots(1, len(selected), figsize=(4.3 * len(selected), 3.7), squeeze=False)
    for axis, row in zip(axes[0], selected):
        axis.imshow(load_numpy_sample(dataset_dir, row)["rgb"])
        axis.set_title(row["style_id"])
        axis.set_axis_off()
    fig.suptitle("Одна геометрия и камера, разные материалы", fontsize=13)
    return fig


def plot_history(run_dirs):
    import matplotlib.pyplot as plt
    run_dirs = list(run_dirs)
    fig, axes = plt.subplots(len(run_dirs), 1, figsize=(10, 2.8 * len(run_dirs)), squeeze=False)
    for axis, directory in zip(axes[:, 0], run_dirs):
        path = Path(directory)
        history = json.loads((path / "history.json").read_text(encoding="utf-8"))
        for phase, color in (("vae", "#c47a35"), ("train", "#287e86")):
            records = [row for row in history if row["phase"] == phase]
            if not records:
                continue
            axis.plot([r["epoch"] for r in records], [r["train_loss"] for r in records],
                      color=color, label=f"{phase}: train", marker="o", markersize=3)
            axis.plot([r["epoch"] for r in records], [r["val_loss"] for r in records],
                      color=color, linestyle="--", label=f"{phase}: val", marker="s", markersize=3)
        axis.set(title=path.name, xlabel="Эпоха внутри фазы", ylabel="Loss этой фазы")
        axis.legend(fontsize=8)
    fig.suptitle("История оптимизации; значения loss разных семейств не ранжируются", fontsize=13)
    return fig


def plot_predictions(report, max_rows=3):
    import matplotlib.pyplot as plt
    previews = report["previews"][:max_rows]
    if not previews:
        raise ValueError("Evaluation has no saved previews")
    fig, axes = plt.subplots(len(previews), 4, figsize=(14, 3.1 * len(previews)), squeeze=False)
    for axes_row, row in zip(axes, previews):
        with np.load(Path(report["output_dir"]) / row["prediction_path"], allow_pickle=False) as arrays:
            rgb = arrays["image"].transpose(1, 2, 0)
            true, predicted = arrays["target_m"], arrays["prediction_m"]
        low, high = min(float(true.min()), float(predicted.min())), max(float(true.max()), float(predicted.max()))
        axes_row[0].imshow(rgb)
        axes_row[0].set_title("Входное изображение")
        for axis, height, title in zip(axes_row[1:3], (true, predicted), ("Эталон, м", "Предсказание, м")):
            image = axis.imshow(height, cmap="terrain", vmin=low, vmax=high)
            axis.set_title(title)
            fig.colorbar(image, ax=axis, shrink=.8)
        image = axes_row[3].imshow(np.abs(true - predicted), cmap="magma", vmin=0)
        axes_row[3].set_title("Абсолютная ошибка, м")
        fig.colorbar(image, ax=axes_row[3], shrink=.8)
        for axis in axes_row:
            axis.set_axis_off()
    fig.suptitle(f"{report['family']} · {report['profile']} · {report['split']}", fontsize=14)
    return fig


def plot_leaderboard(rows):
    import matplotlib.pyplot as plt
    labels = [f"{Path(row['checkpoint']).parent.parent.name}\n{Path(row['checkpoint']).parent.parent.parent.name}" for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for axis, key, title in zip(axes, ("rmse_m", "normal_error_deg"), ("RMSE высоты, м", "Ошибка нормали, градусы")):
        values = [row[key] for row in rows]
        axis.bar(labels, values, color="#287e86")
        axis.set(title=title, ylabel=title, ylim=(0, None))
        for index, value in enumerate(values):
            if value is not None:
                axis.annotate(f"{value:.3g}", (index, value), xytext=(0, 4), textcoords="offset points", ha="center")
    fig.suptitle("Общие метрики на одинаковой отложенной выборке", fontsize=13)
    return fig
