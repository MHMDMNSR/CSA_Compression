"""Quality metrics: OCR error rates (CER/WER), field accuracy, PSNR and SSIM."""
from __future__ import annotations

import re

import numpy as np
import cv2

from . import _fast


def levenshtein(a, b) -> int:
    """Edit distance between two sequences (strings or lists of words).

    Uses the C++ module when it is built, otherwise a NumPy row-vectorized version.
    """
    d = _fast.levenshtein(a, b)
    if d is not None:
        return d
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    # map tokens to ints so we can compare vectorially
    vocab = {}
    ia = np.array([vocab.setdefault(t, len(vocab)) for t in a])
    ib = np.array([vocab.setdefault(t, len(vocab)) for t in b])
    idx = np.arange(len(ib) + 1)
    prev = idx.copy()
    for i, ca in enumerate(ia, start=1):
        cost = (ib != ca).astype(np.int64)
        cand = np.empty_like(prev)
        cand[0] = i
        cand[1:] = np.minimum(prev[1:] + 1, prev[:-1] + cost)
        prev = np.minimum.accumulate(cand - idx) + idx
    return int(prev[-1])


def normalize(text: str) -> str:
    text = text.replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", text).strip()


def cer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    return min(1.0, levenshtein(r, h) / max(1, len(r)))


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref).split(), normalize(hyp).split()
    return min(1.0, levenshtein(r, h) / max(1, len(r)))


def field_accuracy(fields: list[str], hyp: str) -> float:
    """Share of critical fields (amounts, IDs, dates...) found verbatim in the OCR text."""
    if not fields:
        return float("nan")
    h = normalize(hyp)
    return sum(normalize(f) in h for f in fields) / len(fields)


def psnr(ref: np.ndarray, test: np.ndarray) -> float:
    mse = np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim_map(ref: np.ndarray, test: np.ndarray, win: int = 7, dtype=np.float64) -> np.ndarray:
    """Per-pixel SSIM map (Wang et al. 2004), 7x7 uniform window, sample covariance.

    Numerically identical to ``skimage.metrics.structural_similarity`` defaults,
    but implemented with OpenCV only so the desktop app stays small.
    """
    a, b = ref.astype(dtype), test.astype(dtype)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def f(x):
        return cv2.blur(x, (win, win), borderType=cv2.BORDER_REFLECT)

    ux, uy = f(a), f(b)
    n = win * win / (win * win - 1)
    vx, vy = n * (f(a * a) - ux * ux), n * (f(b * b) - uy * uy)
    vxy = n * (f(a * b) - ux * uy)
    return ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))


def ssim(ref: np.ndarray, test: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Global SSIM, or mean SSIM over the text mask when one is given."""
    s = _fast.ssim_sums(ref, test, mask)
    if s is not None:                                   # C++: one pass, no SSIM map in memory
        gsum, gcount, tsum, tcount = s
        return float(tsum / tcount) if tcount else float(gsum / max(gcount, 1))
    smap = ssim_map(ref, test)
    if mask is None or not mask.any():
        p = 3
        return float(smap[p:-p, p:-p].mean())
    return float(smap[mask > 0].mean())


def ssim_pair(ref: np.ndarray, test: np.ndarray, mask: np.ndarray | None = None):
    """(global SSIM, text-region SSIM) from ONE SSIM map (float32 in the NumPy version)."""
    s = _fast.ssim_sums(ref, test, mask)
    if s is not None:
        gsum, gcount, tsum, tcount = s
        return float(gsum / max(gcount, 1)), (float(tsum / tcount) if tcount else None)
    smap = ssim_map(ref, test, dtype=np.float32)
    g = float(smap[3:-3, 3:-3].mean())
    t = float(smap[mask > 0].mean()) if mask is not None and mask.any() else None
    return g, t
