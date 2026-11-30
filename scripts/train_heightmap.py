"""Run or resume one configured experiment. Never installs dependencies."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    try:
        from heightmap_ml.config import load_experiment
        from heightmap_ml.training import train
        config = load_experiment(args.config)
        if args.device:
            config["training"]["device"] = args.device
        result = train(config, args.root, args.resume)
    except ModuleNotFoundError as error:
        parser.exit(2, f"Missing dependency: {error.name}. Run scripts/check_environment.py --mode train; setup instructions: docs/TRAINING.md\n")
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, str(error) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
