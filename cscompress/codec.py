"""Encoding helpers: resize + JPEG/WebP encode, and quality search under a byte budget."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FORMATS = ("JPEG", "WEBP")
Q_MIN, Q_MAX = 5, 95


@dataclass
class Encoded:
    fmt: str
    scale: float
    quality: int
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data)

    @property
    def ext(self) -> str:
        return ".jpg" if self.fmt == "JPEG" else ".webp"


def resize(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return gray
    h, w = gray.shape[:2]
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)


def encode(img: np.ndarray, fmt: str, quality: int) -> bytes:
    if fmt == "JPEG":
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality), cv2.IMWRITE_JPEG_OPTIMIZE, 1]
        ok, buf = cv2.imencode(".jpg", img, params)
    elif fmt == "WEBP":
        ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, int(quality)])
    else:
        raise ValueError(fmt)
    if not ok:
        raise RuntimeError(f"encode failed: {fmt}")
    return buf.tobytes()


def decode(data: bytes, out_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Decode to grayscale; optionally resize back to (h, w) of the original."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if out_shape is not None and img.shape[:2] != tuple(out_shape):
        img = cv2.resize(img, (out_shape[1], out_shape[0]), interpolation=cv2.INTER_CUBIC)
    return img


def max_quality_under_budget(small: np.ndarray, fmt: str, budget: int) -> Encoded | None:
    """Binary-search the highest quality whose encoded size <= budget bytes.

    ``small`` is the already-resized grayscale image.  Returns None if even the
    lowest quality does not fit (the setting is infeasible for this budget).
    """
    lo_data = encode(small, fmt, Q_MIN)
    if len(lo_data) > budget:
        return None
    best_q, best = Q_MIN, lo_data
    lo, hi = Q_MIN + 1, Q_MAX
    while lo <= hi:
        mid = (lo + hi) // 2
        d = encode(small, fmt, mid)
        if len(d) <= budget:
            best_q, best = mid, d
            lo = mid + 1
        else:
            hi = mid - 1
    return Encoded(fmt, 1.0, best_q, best)


def encode_at(gray: np.ndarray, fmt: str, scale: float, budget: int) -> Encoded | None:
    enc = max_quality_under_budget(resize(gray, scale), fmt, budget)
    if enc is not None:
        enc.scale = scale
    return enc
