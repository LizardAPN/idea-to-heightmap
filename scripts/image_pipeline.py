"""Run RGB data/train/evaluate/generate commands from an uninstalled checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heightmap_image.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
