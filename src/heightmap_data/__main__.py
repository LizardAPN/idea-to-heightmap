"""CLI; expensive dependencies are imported only for the selected action."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import load_config, resolve_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download, prepare and inspect a bounded DEM pilot")
    parser.add_argument("command", choices=["download", "prepare", "analyze", "all", "inspect"])
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--root", type=Path, default=None, help="Repository root (default: config parent parent)")
    parser.add_argument("--force", action="store_true", help="Rebuild processed data, preserving previous output in a backup")
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config = load_config(config_path)
    root = args.root.resolve() if args.root else config_path.parent.parent
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    results = {}
    if args.command == "inspect":
        print(json.dumps({
            "dataset": config["dataset_id"], "source_count": len(config["sources"]),
            "download_mib": sum(s["expected_bytes"] for s in config["sources"]) / 1024**2,
            "resolution_m": config["resolution_m"], "patch_size": config["patch_size"],
            "patch_footprint_m": config["patch_size"] * config["resolution_m"],
            "center_to_center_span_m": (config["patch_size"] - 1) * config["resolution_m"],
            "splits": {s["region"]: s["split"] for s in config["sources"]},
        }, indent=2, ensure_ascii=False))
        return 0
    if args.command in ("download", "all"):
        from .download import download_dataset
        results["download"] = download_dataset(config, root)
    if args.command in ("prepare", "all"):
        from .prepare import prepare_dataset
        results["prepare"] = prepare_dataset(config, root, force=args.force)
    if args.command in ("analyze", "all"):
        from .analysis import analyze_dataset
        results["analysis"] = analyze_dataset(resolve_path(root, config["paths"]["processed"]), resolve_path(root, config["paths"]["reports"]))
    print(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False))
    if "analysis" in results and not results["analysis"]["checks"]["all_required_checks_passed"]:
        logging.error("Dataset audit failed; inspect the saved analysis report.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
