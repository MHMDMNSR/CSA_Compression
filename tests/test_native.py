"""Check the C++ module against the NumPy versions, and time both.

    python tests/test_native.py

Exit code 0 = the module is built and gives the same numbers.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from cscompress import _fast, metrics  # noqa: E402


def numpy_ssim(a, b, mask):
    smap = metrics.ssim_map(a, b)
    g = float(smap[3:-3, 3:-3].mean())
    t = float(smap[mask > 0].mean()) if mask is not None and mask.any() else None
    return g, t


def numpy_levenshtein(a, b):
    _fast.use_native(False)
    try:
        return metrics.levenshtein(a, b)
    finally:
        _fast.use_native(True)


def main():
    if not _fast.NATIVE:
        print("The C++ module is NOT built (or CSA_NO_NATIVE is set). Run build_native.bat first.")
        return 1
    print("Module:", _fast._native.__file__)
    rng = np.random.default_rng(0)
    worst = 0.0
    for h, w in [(8, 8), (31, 47), (300, 211), (777, 1001)]:
        a = rng.integers(0, 256, (h, w), dtype=np.uint8)
        b = np.clip(a.astype(int) + rng.integers(-30, 30, (h, w)), 0, 255).astype(np.uint8)
        m = (rng.random((h, w)) < 0.3).astype(np.uint8) * 255
        g, t = numpy_ssim(a, b, m)
        gs, gc, ts, tc = _fast._native.ssim_sums(a, b, m, 0)
        worst = max(worst, abs(gs / gc - g), abs(ts / tc - t))
    print(f"SSIM          largest difference vs NumPy: {worst:.2e}  ->", "OK" if worst < 1e-9 else "WRONG")
    ok = worst < 1e-9

    pairs = [("", ""), ("kitten", "sitting"), ("ğüşöç İ", "gusoc I"), (list("abc"), list("abd"))]
    lev_ok = all(metrics.levenshtein(x, y) == numpy_levenshtein(x, y) for x, y in pairs)
    print("Levenshtein   same as NumPy:", "OK" if lev_ok else "WRONG")
    ok &= lev_ok

    boxes = np.array([[0, 0, 3, 2], [5, 5, 10, 10], [-2, -2, 4, 4]], np.int32)
    ref = np.zeros((12, 12), np.uint8)
    for x, y, w, h in boxes:
        ref[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 255
    rect_ok = np.array_equal(_fast._native.fill_rects(boxes, 12, 12), ref)
    print("Letter boxes  same as NumPy:", "OK" if rect_ok else "WRONG")
    ok &= rect_ok

    # speed on a 12-megapixel page
    a = rng.integers(200, 256, (3000, 4000), dtype=np.uint8)
    b = cv2.GaussianBlur(a, (3, 3), 0)
    m = (rng.random(a.shape) < 0.2).astype(np.uint8) * 255
    t = time.perf_counter(); numpy_ssim(a, b, m); tn = time.perf_counter() - t
    t = time.perf_counter(); _fast._native.ssim_sums(a, b, m, 0); tc = time.perf_counter() - t
    print(f"Speed (12 MP SSIM): NumPy {tn:.3f}s, C++ {tc:.3f}s -> {tn / tc:.1f}x faster")
    print("ALL OK" if ok else "SOMETHING IS WRONG")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
