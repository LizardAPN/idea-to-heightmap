"""Tiny, explicitly synthetic integration fixture. Never a quality benchmark."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from heightmap_data.download import sha256_file
from .config import validate_experiment


def create_synthetic_dataset(output: str | Path, size=32) -> Path:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Synthetic fixture directory is not empty: {output}")
    (output / "patches").mkdir(parents=True, exist_ok=True)
    rows, train_pixels = [], []
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / max(1, size - 1)
    for split_index, (split, count) in enumerate((("train", 4), ("val", 2), ("test", 2))):
        sid = "synthetic_" + split
        for index in range(count):
            height = (30 + 90 * xx + 25 * yy + (20 + index * 3) * np.sin((xx + .03 * index) * np.pi) * np.cos(yy * np.pi)
                      + split_index * 3).astype(np.float32)[None]
            valid = np.ones_like(height, dtype=bool)
            patch_id = f"{sid}_{index}"
            relative = f"patches/{patch_id}.npz"
            row = {"patch_id": patch_id, "path": relative, "source_id": sid, "region": sid, "split": split,
                   "row": 0, "col": index * size, "height": size, "width": size, "resolution_m": 4.0,
                   "valid_fraction": 1.0, "source_sha256": hashlib.sha256(sid.encode()).hexdigest(),
                   "source_bounds_wgs84": [10 + 5 * split_index, 60, 10.1 + 5 * split_index, 60.1],
                   "height_min_m": float(height.min()), "height_max_m": float(height.max()),
                   "vertical_datum": "synthetic_arbitrary", "source_type": "synthetic_test_fixture"}
            np.savez_compressed(output / relative, height_m=height, valid_mask=valid, land_proxy=valid,
                                slope_deg=np.full_like(height, np.nan), metadata=np.asarray(json.dumps(row)))
            row["sha256"] = sha256_file(output / relative)
            rows.append(row)
            if split == "train":
                train_pixels.append(height.reshape(-1).astype(np.float64))
    values = np.concatenate(train_pixels)
    normalization = {"method": "train_global_zscore", "split": "train", "mean_m": float(values.mean()),
                     "std_m": float(values.std()), "pixel_count": int(values.size), "source_ids": ["synthetic_train"]}
    (output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (output / "normalization.json").write_text(json.dumps(normalization, indent=2), encoding="utf-8")
    return output


def smoke_config(family, data, output, epochs=1):
    model = {"hidden_size": 32, "depth": 1, "num_heads": 4, "patch_size": 4} if family == "dit" else {"base_channels": 8, "channel_mults": [1, 2]}
    return validate_experiment({"family": family, "seed": 42, "model": model,
        "data": {"processed": str(data), "augment": True},
        "conditioning": {"coarse_factor": 4, "anchor_count": 4, "coarse_dropout": .1, "anchor_dropout": .1},
        "diffusion": {"timesteps": 8, "sampling_steps": 3, "guidance_scale": 1.0},
        "vae": {"epochs": 1, "latent_channels": 2, "base_channels": 8},
        "training": {"epochs": epochs, "batch_size": 2, "amp": False, "device": "cpu", "num_workers": 0,
                     "warmup_epochs": 0, "grad_accumulation": 2, "ema_decay": .9,
                     "limit_train_batches": 2, "limit_val_batches": 1},
        "output_dir": str(output)})


def run_smoke(output, families=("unet", "ddpm", "ldm", "dit")):
    import torch
    from .conditioning import save_condition
    from .training import train
    from .evaluation import evaluate
    from .inference import generate
    from .system import load_checkpoint
    output = Path(output).resolve()
    data = create_synthetic_dataset(output / "synthetic_data")
    control = save_condition(output / "coarse_control.npz", coarse_height_m=np.full((8, 8), 70, dtype=np.float32))
    results = []
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for family in families:
            config = smoke_config(family, data, output / family)
            trained = train(config, output)
            checkpoint = Path(trained["best_checkpoint"])
            saved = load_checkpoint(checkpoint)
            assert saved["global_step"] > 0 and saved["phase"] == "train"
            evaluation = evaluate(checkpoint, data, "val", output / family / "evaluation", max_samples=1,
                                  samples_per_condition=1 if family == "unet" else 2, device="cpu")
            generated = generate(checkpoint, output / family / "generated", control, seed=7, device="cpu")
            assert np.isfinite(np.load(output / family / "generated/height_m.npy", allow_pickle=False)).all()
            resumed = train(config, output, resume=Path(trained["last_checkpoint"]))
            assert Path(resumed["last_checkpoint"]).is_file()
            results.append({"family": family, "finite_validation_objective": np.isfinite(trained["best_val_loss"]).item(),
                            "sampled_metrics_finite": np.isfinite(evaluation["rmse_m"]).item(),
                            "checkpoint_reload": True, "resume_completed_run": True,
                            "raw_bytes": (output / family / "generated/heightmap.raw").stat().st_size,
                            "generation_output": generated["output_dir"]})
    finally:
        torch.set_num_threads(previous_threads)
    summary = {"scope": "Synthetic CPU integration smoke only; no real-data quality claim", "models": results}
    (output / "smoke_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
