"""Speed-critical helpers: the C++ module when it is built, NumPy/OpenCV otherwise.

Build the C++ module once with build_native.bat (Windows) or build_native.sh.
Set the environment variable CSA_NO_NATIVE=1 (or use --no-native in the CLI)
to force the NumPy versions, e.g. to compare speed.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_native = None
if os.environ.get("CSA_NO_NATIVE", "") not in ("1", "true", "yes"):
    try:
        from . import _csa_native as _native   # built by setup_native.py
    except ImportError:
        _native = None

NATIVE = _native is not None

# one shared pool for encoding / scoring candidates in parallel (OpenCV and the
# C++ module release the GIL, so threads really run at the same time)
_POOL = ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 2), thread_name_prefix="csa-search")


def use_native(flag: bool) -> None:
    """Switch the C++ module on/off at run time (if it was built)."""
    global NATIVE
    NATIVE = bool(flag) and _native is not None


def backend() -> str:
    return "C++ (pybind11)" if NATIVE else "NumPy/OpenCV (C++ module not built)"


def parallel_map(fn, items):
    """map() over a thread pool; keeps the order of the results."""
    items = list(items)
    if len(items) <= 1:
        return [fn(x) for x in items]
    return list(_POOL.map(fn, items))


# ---------------------------------------------------------------- SSIM

def ssim_sums(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None):
    """(global_sum, global_count, text_sum, text_count), or None if the C++ module is off."""
    if not NATIVE:
        return None
    m = None if mask is None or not mask.any() else mask
    return _native.ssim_sums(a, b, m, 0)


# ---------------------------------------------------------------- Levenshtein

def _codes(seq) -> np.ndarray | None:
    """Strings -> Unicode code points; lists of tokens -> small integer ids."""
    if isinstance(seq, str):
        return np.frombuffer(seq.encode("utf-32-le"), dtype="<u4").astype(np.int32)
    return None


def levenshtein(a, b) -> int | None:
    """Edit distance with the C++ module, or None if it is off (caller falls back)."""
    if not NATIVE:
        return None
    ca, cb = _codes(a), _codes(b)
    if ca is None or cb is None:                       # token lists (words)
        vocab: dict = {}
        ca = np.fromiter((vocab.setdefault(t, len(vocab)) for t in a), dtype=np.int32, count=len(a))
        cb = np.fromiter((vocab.setdefault(t, len(vocab)) for t in b), dtype=np.int32, count=len(b))
    return int(_native.levenshtein(ca, cb))


# ---------------------------------------------------------------- letter-box mask

def fill_rects(boxes: np.ndarray, height: int, width: int) -> np.ndarray:
    if NATIVE and len(boxes):
        return _native.fill_rects(np.ascontiguousarray(boxes[:, :4], dtype=np.int32), int(height), int(width))
    mask = np.zeros((height, width), np.uint8)
    for x, y, w, h in boxes[:, :4]:
        mask[y:y + h, x:x + w] = 255
    return mask
