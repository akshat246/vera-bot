"""Minimal test runner (pytest-compatible tests; use this where pytest isn't installed).

    python -m tests.run            # all
    python -m tests.run contract   # files matching 'contract'
"""
import importlib
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT.parent))


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else ""
    passed = failed = 0
    t0 = time.time()
    for f in sorted(ROOT.glob("test_*.py")):
        if pat not in f.stem:
            continue
        mod = importlib.import_module(f"tests.{f.stem}")
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            fn = getattr(mod, name)
            st = time.time()
            try:
                fn()
                passed += 1
                print(f"  PASS {f.stem}::{name} ({time.time() - st:.2f}s)")
            except Exception:
                failed += 1
                print(f"  FAIL {f.stem}::{name}")
                traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed in {time.time() - t0:.1f}s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
