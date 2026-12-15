"""Character-scale estimation.

Estimates how tall the characters in a document image are, directly from the
pixels, without knowing the text.  Pipeline:

    grayscale -> light denoise -> Otsu binarization (text = foreground)
    -> 8-connected components -> keep "letter-like" components
    -> robust statistics of component heights

The quantity used by the compression selector is ``small_height``: the 25th
percentile of letter-like component heights.  On typical documents this is
close to the x-height of the *smallest* body text, which is the text most at
risk when the image is shrunk or heavily compressed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import _fast


@dataclass
class ScaleEstimate:
    small_height: float          # px, 25th percentile of letter-like heights
    median_height: float         # px, median of letter-like heights
    n_components: int            # number of letter-like components kept
    text_mask: np.ndarray = field(repr=False)   # uint8 0/255, dilated text area
    boxes: np.ndarray = field(repr=False)       # (N,4) x,y,w,h of kept comps

    @property
    def ok(self) -> bool:
        return self.n_components >= 10


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:            # transparent pixels -> white paper, not black
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Return a 0/255 mask where dark ink is 255."""
    g = cv2.medianBlur(gray, 3)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return bw


def estimate_char_scale(img: np.ndarray) -> ScaleEstimate:
    gray = to_gray(img)
    H, W = gray.shape
    bw = binarize(gray)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    x, y, w, h, area = (stats[1:, i] for i in range(5))

    fill = area / np.maximum(w * h, 1)
    keep = (
        (h >= 4) & (area >= 8)
        & (h <= H / 6)                 # not a huge block / photo
        & (w <= 6 * h)                 # not a rule line / underline
        & (h <= 4 * np.maximum(w, 1))  # not a thin vertical border (allow 'l', '1')
        & (fill >= 0.08) & (fill <= 0.92)
    )
    heights = h[keep].astype(float)
    boxes = np.stack([x, y, w, h], axis=1)[keep]

    if heights.size == 0:
        return ScaleEstimate(0.0, 0.0, 0, np.zeros_like(gray), boxes)

    med = float(np.median(heights))
    # remove punctuation, dots, noise specks relative to the typical letter
    letters = heights[heights >= 0.35 * med]
    small = float(np.percentile(letters, 25)) if letters.size else med

    # text mask: boxes of letter-like components, dilated to cover the text line
    mask = _fast.fill_rects(boxes, gray.shape[0], gray.shape[1])
    k = max(3, int(round(0.6 * med)))
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8))

    return ScaleEstimate(small, med, int(letters.size), mask, boxes)
