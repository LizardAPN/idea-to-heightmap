"""Evaluate a checkpoint on the explicitly selected held-out split."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/kartverket_dtm4")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--samples-per-condition", type=int, default=1)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    try:
        from heightmap_ml.evaluation import evaluate
        result = evaluate(args.checkpoint, args.data, args.split, args.output, args.max_samples,
                          args.sampling_steps, args.samples_per_condition, args.seed, args.guidance_scale, args.device)
    except ModuleNotFoundError as error:
        parser.exit(2, f"Missing dependency: {error.name}. See docs/TRAINING.md\n")
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, str(error) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
