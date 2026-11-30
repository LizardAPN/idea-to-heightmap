"""Numerical tests are a required gate; missing Torch is not a successful run."""
import argparse
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-missing-torch", action="store_true",
                        help="Explicit data-only/static validation; skips remain printed")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_image*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if result.skipped and not args.allow_missing_torch:
        print("INCOMPLETE: model tests were skipped. Install the declared dependencies using notebook 00.", file=sys.stderr)
        return 2
    print(f"Executed: {result.testsRun-len(result.skipped)}; skipped: {len(result.skipped)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
