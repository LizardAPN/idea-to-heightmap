"""Exercise all four training/sampling paths on tiny synthetic CPU data."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/smoke")
    parser.add_argument("--models", nargs="+", choices=["unet", "ddpm", "ldm", "dit"], default=["unet", "ddpm", "ldm", "dit"])
    args = parser.parse_args()
    try:
        import torch  # Fail before creating a misleading successful fixture.
        from heightmap_ml.smoke import run_smoke
        result = run_smoke(args.output, args.models)
    except ModuleNotFoundError as error:
        parser.exit(2, f"Smoke NOT run: missing {error.name}. See docs/TRAINING.md for explicit installation instructions.\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
