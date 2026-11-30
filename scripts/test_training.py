"""Strict project test runner: skipped dependency tests are not a green gate."""

import argparse
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-skips", action="store_true", help="Allow explicit incomplete verification; never use as the release gate")
    args = parser.parse_args()
    if importlib.util.find_spec("torch") is None and not args.allow_skips:
        print("FAIL: PyTorch is missing. Training tests cannot run. See docs/TRAINING.md.", file=sys.stderr)
        return 2
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_heightmap_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.skipped:
        print(f"INCOMPLETE: {len(result.skipped)} tests skipped; this is not full model verification.", file=sys.stderr)
    return 0 if result.wasSuccessful() and (not result.skipped or args.allow_skips) else 1


if __name__ == "__main__":
    raise SystemExit(main())
