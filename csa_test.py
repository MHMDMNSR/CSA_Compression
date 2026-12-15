"""Testing CLI of the CSA compressor: runs the experiments on YOUR dataset and writes files + graphs.

The dataset is not generated here. Point --data at your folder:
    DATA/images/<id>.png     page images
    DATA/gt/<id>.txt         ground-truth text
    DATA/meta.csv            id, split (train|test), fields [, type, x_height_px]

Steps (run them separately or all together):
    grid       encode every (format x scale) candidate per budget, OCR each      -> grid.csv, originals.csv, estimates.csv
    analyze    compare methods, tune T on train, test statistics, figures        -> tables.md, summary.json, figures/*.png
    fastcheck  does the fast CSA search pick the same setting as the full one?   -> fast_validation.csv/.txt
    all        grid + analyze + fastcheck

Examples:
    python csa_test.py all --data D:\\my_dataset --budgets 128 256 512 --out results
    python csa_test.py grid --data D:\\my_dataset --budgets 150 300 --workers 4
    python csa_test.py analyze --data D:\\my_dataset --out results
    python csa_test.py all --data D:\\my_dataset --budgets 200 --limit 10      # quick trial on 10 pages
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="csa_test.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["grid", "analyze", "fastcheck", "all"], help="what to run")
    p.add_argument("--data", required=True, metavar="DIR", help="your dataset folder (images/, gt/, meta.csv)")
    p.add_argument("--out", default="results", metavar="DIR", help="output folder (default: results)")
    p.add_argument("--budgets", type=float, nargs="+", metavar="KB",
                   help="file-size limits in KB to test, e.g. --budgets 128 256 512 (required for grid / all)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="pages processed in parallel in the grid step (default: half the CPU cores)")
    p.add_argument("--limit", type=int, metavar="N", help="only the first N pages of meta.csv (quick trial)")
    p.add_argument("--lang", default="eng", help="Tesseract language (default eng)")
    p.add_argument("--no-native", action="store_true", help="use the NumPy fallback instead of the C++ module")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.no_native:
        os.environ["CSA_NO_NATIVE"] = "1"
    if not os.path.isdir(a.data):
        print(f"error: dataset folder not found: {a.data}", file=sys.stderr)
        return 2
    if a.step in ("grid", "all"):
        if not a.budgets:
            print("error: --budgets is required for this step (for example --budgets 128 256 512)", file=sys.stderr)
            return 2
        if any(b <= 0 for b in a.budgets):
            print("error: every budget must be positive", file=sys.stderr)
            return 2

    from cscompress import _fast, ocr
    from csatest import analyze, fastcheck, grid

    print(f"dataset {a.data} | output {a.out} | speed-ups: {'C++ module' if _fast.NATIVE else 'NumPy/OpenCV'}")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.step in ("grid", "all"):
        if not ocr.find_tesseract():
            print("error: Tesseract was not found (install it, or set the TESSERACT environment variable)", file=sys.stderr)
            return 2
        print(f"[grid] budgets {', '.join(f'{b:g}' for b in a.budgets)} KB, {a.workers} worker(s)")
        grid.run(a.data, a.out, a.budgets, a.workers, a.limit, a.lang)
    if a.step in ("analyze", "all"):
        if not os.path.isfile(os.path.join(a.out, "grid.csv")):
            print(f"error: {a.out}/grid.csv not found - run the grid step first", file=sys.stderr)
            return 2
        print("[analyze]")
        analyze.run(a.data, a.out)
    if a.step in ("fastcheck", "all"):
        if not os.path.isfile(os.path.join(a.out, "grid.csv")):
            print(f"error: {a.out}/grid.csv not found - run the grid step first", file=sys.stderr)
            return 2
        print("[fastcheck]")
        fastcheck.run(a.data, a.out)
    print(f"done in {time.time() - t0:.0f}s -> {a.out}/  (tables.md, summary.json, figures/)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
