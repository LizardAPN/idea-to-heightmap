"""Cross-platform data tests; no pytest, network, Torch or pip install required."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    suite = unittest.TestSuite(
        unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=f"test_heightmap_{part}.py")
        for part in ("analysis", "download", "geo", "local")
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.skipped:
        print(f"INCOMPLETE: {len(result.skipped)} data tests skipped because dependencies are missing.", file=sys.stderr)
    raise SystemExit(0 if result.wasSuccessful() else 1)
