"""Repository entry point: python scripts/data_pipeline.py all --config configs/data.yaml."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heightmap_data.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
