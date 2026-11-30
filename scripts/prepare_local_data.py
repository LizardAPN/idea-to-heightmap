"""Prepare offline Kartverket DTM exports, or inspect them without writing data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml
from heightmap_data.local import inspect_local_sources, prepare_local_dataset


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "kartverket.yaml")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--inspect", action="store_true", help="Read and verify local source metadata; do not prepare outputs")
    parser.add_argument("--force", action="store_true", help="Rebuild into new staging and keep the previous output as backup")
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if args.inspect:
            sources = inspect_local_sources(config, args.root)
            report = [{key: source[key] for key in ("path", "region", "split", "width", "height", "dtype",
                                                   "native_pixel_size", "vertical_datum_status", "source_sha256", "projected")}
                      for source in sources]
        else:
            summary = prepare_local_dataset(config, args.root, force=args.force)
            report = {key: summary.get(key) for key in ("dataset_id", "total_patches", "split_counts", "resolution_m",
                                                       "patch_footprint_m", "truncated_by_explicit_cap", "reused")}
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, yaml.YAMLError) as error:
        print(f"Local dataset is not ready: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
