"""Generate one seeded map, physical-height NPY, preview and Unity RAW/JSON."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--condition", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--project-anchors", action="store_true", help="Explicitly replace sampled heights at supplied anchor pixels")
    parser.add_argument("--unity-size", type=int)
    parser.add_argument("--base-height-m", type=float)
    parser.add_argument("--terrain-height-m", type=float)
    args = parser.parse_args()
    try:
        from heightmap_ml.inference import generate
        result = generate(args.checkpoint, args.output, args.condition, args.seed, args.sampling_steps,
                          args.guidance_scale, args.device, args.project_anchors, args.unity_size,
                          args.base_height_m, args.terrain_height_m)
    except ModuleNotFoundError as error:
        parser.exit(2, f"Missing dependency: {error.name}. See docs/TRAINING.md\n")
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, str(error) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
