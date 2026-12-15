"""Compression of one image: read -> letter height -> choose setting -> quality numbers.

No OCR here: OCR is slow on large images, so it runs separately in a background
thread (cscompress.ocr.OcrJob, used by jobs.py).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import codec, metrics, selector
from .estimate import ScaleEstimate, estimate_char_scale, to_gray

METHODS = {
    "csa": "CSA (proposed)",
    "ssim": "Best global SSIM",
    "fixed-jpeg": "Fixed JPEG (full size)",
    "fixed-webp": "Fixed WebP (full size)",
}


@dataclass
class Options:
    budget_kb: float                          # file-size limit in KB (required, no default)
    method: str = "csa"                       # a key of METHODS
    target_height: float = selector.DEFAULT_TARGET_HEIGHT
    formats: tuple = codec.FORMATS


@dataclass
class Result:
    name: str
    original: np.ndarray                      # grayscale original
    est: ScaleEstimate
    method: str
    budget: int                               # bytes
    original_bytes: int | None = None
    enc: codec.Encoded | None = None
    reconstructed: np.ndarray | None = None   # decoded, back at the original size
    note: str = ""
    psnr: float | None = None
    ssim: float | None = None
    text_ssim: float | None = None
    candidates: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.enc is not None


def read_image(source) -> tuple[np.ndarray, str, int | None]:
    """(image, name, size in bytes) from a path, raw file bytes, or a NumPy array."""
    if isinstance(source, np.ndarray):
        img, name, nbytes = source, "<array>", None
    elif isinstance(source, (bytes, bytearray, memoryview)):
        data = np.frombuffer(bytes(source), np.uint8)
        img, name, nbytes = cv2.imdecode(data, cv2.IMREAD_UNCHANGED), "<bytes>", len(data)
    else:
        path = os.fspath(source)
        # np.fromfile + imdecode works with non-ASCII Windows paths, cv2.imread does not
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        name, nbytes = path, os.path.getsize(path)
    if img is None:
        raise ValueError(f"Cannot read image: {name}")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img, name, nbytes


def process(source, opt: Options, est: ScaleEstimate | None = None) -> Result:
    """Compress one image under opt.budget_kb. source: path, bytes or array."""
    t0 = time.perf_counter()
    img, name, nbytes = read_image(source)
    gray = to_gray(img)
    budget = int(opt.budget_kb * 1024)
    if opt.method not in METHODS:
        raise ValueError(f"Unknown method {opt.method!r}; use one of {', '.join(METHODS)}")

    t = time.perf_counter()
    est = est if est is not None else estimate_char_scale(gray)
    res = Result(name, gray, est, opt.method, budget, original_bytes=nbytes)
    res.timings["estimate"] = time.perf_counter() - t

    t = time.perf_counter()
    if opt.method.startswith("fixed"):
        choice = selector.fixed(gray, budget, "JPEG" if opt.method == "fixed-jpeg" else "WEBP", 1.0)
    elif opt.method == "ssim":
        choice = selector.ssim_select(gray, budget, selector.candidate_grid(gray, budget, formats=opt.formats))
    else:   # fast CSA: encodes only the scales the character-scale rule allows
        choice = selector.csa_fast(gray, budget, opt.target_height, est=est, formats=opt.formats)
    res.timings["search"] = time.perf_counter() - t

    if choice is None:
        res.note = ("No setting fits this file-size limit, even the lowest quality at the smallest "
                    "scale." if opt.method in ("csa", "ssim") else
                    f"{METHODS[opt.method]} cannot reach this file-size limit even at the lowest quality.")
        res.timings["total"] = time.perf_counter() - t0
        return res

    res.enc, res.note = choice.enc, choice.note
    for e, score, allowed in choice.candidates:
        res.candidates.append(dict(format=e.fmt, scale=e.scale, quality=e.quality, bytes=e.size,
                                   score=score, allowed=allowed, chosen=e is choice.enc,
                                   letter_height=est.small_height * e.scale))

    t = time.perf_counter()
    rec = codec.decode(res.enc.data, gray.shape)
    res.reconstructed = rec
    res.psnr = metrics.psnr(gray, rec)
    res.ssim, res.text_ssim = metrics.ssim_pair(gray, rec, est.text_mask if est.ok else None)
    res.timings["measure"] = time.perf_counter() - t
    res.timings["total"] = time.perf_counter() - t0
    return res


def save(res: Result, out_path: str) -> str:
    """Write the compressed bytes; the extension is fixed to match the chosen format."""
    if res.enc is None:
        raise ValueError("No compressed image to save")
    out_path = os.path.splitext(out_path)[0] + res.enc.ext
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fh:
        fh.write(res.enc.data)
    return out_path


def draw_boxes(gray: np.ndarray, est: ScaleEstimate) -> np.ndarray:
    """Colour image with the detected letter boxes, for checking the detection."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    t = max(1, int(round(est.median_height / 12)))
    for x, y, w, h in est.boxes:
        cv2.rectangle(vis, (int(x), int(y)), (int(x + w - 1), int(y + h - 1)), (40, 160, 255), t)
    return vis
