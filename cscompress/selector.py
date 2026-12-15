"""Choosing a compression setting under a file-size limit.

Every method here returns an ``Encoded`` whose size is <= the budget.  The
methods differ only in *how* they pick (format, scale, quality):

* ``fixed``       - a fixed format and scale; only the quality is lowered to fit.
* ``ssim_select`` - try a grid of formats/scales, keep the one with best global SSIM
                    (adaptive, but blind to the size of the text).
* ``csa``         - the proposed Character-Scale-Aware method:
                    1. estimate the small-text character height h from the image;
                    2. allow only scales s with  T_MIN <= h*s <= T, i.e. keep the
                       small text at least T_MIN px tall (readable) but no larger
                       than the target T (resolution beyond that is wasted bytes
                       that are better spent on encoder quality);
                    3. among the allowed settings that fit the budget, keep the one
                       with the best SSIM measured on the text regions only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import _fast, codec, metrics
from .estimate import ScaleEstimate, estimate_char_scale, to_gray

SCALES = (1.0, 0.85, 0.7, 0.6, 0.5, 0.42, 0.35, 0.3, 0.25)
DEFAULT_TARGET_HEIGHT = 11.0  # T, px; tuned on the training split (experiments/analyze.py)
MIN_HEIGHT = 10.0             # T_MIN, px; fixed floor, not tuned: small letters are never shrunk below 10 px


@dataclass
class Choice:
    enc: codec.Encoded
    method: str
    est: ScaleEstimate | None = None
    candidates: list = field(default_factory=list)   # (Encoded, score, allowed)
    note: str = ""


def candidate_grid(gray: np.ndarray, budget: int, scales=SCALES, formats=codec.FORMATS):
    """Best quality under the budget for every (format, scale), searched in parallel threads."""
    jobs = [(fmt, s) for fmt in formats for s in scales]
    found = _fast.parallel_map(lambda j: codec.encode_at(gray, j[0], j[1], budget), jobs)
    return [e for e in found if e is not None]


def fixed(gray: np.ndarray, budget: int, fmt: str = "JPEG", scale: float = 1.0) -> Choice | None:
    e = codec.encode_at(to_gray(gray), fmt, scale, budget)
    return None if e is None else Choice(e, f"fixed-{fmt}-{scale:g}")


def _score(gray, e, mask=None):
    rec = codec.decode(e.data, gray.shape)
    return metrics.ssim(gray, rec, mask)


def ssim_select(gray: np.ndarray, budget: int, cands=None) -> Choice | None:
    gray = to_gray(gray)
    cands = cands if cands is not None else candidate_grid(gray, budget)
    if not cands:
        return None
    scores = _fast.parallel_map(lambda e: _score(gray, e), cands)
    scored = [(e, s, True) for e, s in zip(cands, scores)]
    best = max(scored, key=lambda t: t[1])
    return Choice(best[0], "ssim-select", candidates=scored)


def allowed_scales(h: float, scales, target_height: float, min_height: float = MIN_HEIGHT):
    """The character-scale rule.

    Returns the subset of ``scales`` that keeps the small text between
    ``min_height`` and ``target_height`` pixels (never upscaling), and a flag that
    is False when no scale falls inside that band; then the single scale closest to
    the band is returned (e.g. a very large print page whose smallest grid scale
    still leaves text taller than T, or a tight limit where only tiny scales fit).
    """
    s_max = min(1.0, target_height / max(h, 1e-6))
    s_min = min(1.0, min_height / max(h, 1e-6))
    band = [s for s in scales if s_min - 1e-9 <= s <= s_max + 1e-9]
    if band:
        return band, True
    if not scales:
        return [], False

    def dist(s):
        return np.log(s / s_max) if s > s_max else np.log(s_min / s)
    return [min(scales, key=dist)], False


def csa(gray: np.ndarray, budget: int, target_height: float = DEFAULT_TARGET_HEIGHT,
        cands=None, est: ScaleEstimate | None = None, min_height: float = MIN_HEIGHT) -> Choice | None:
    gray = to_gray(gray)
    est = est if est is not None else estimate_char_scale(gray)
    cands = cands if cands is not None else candidate_grid(gray, budget)
    if not cands:
        return None
    if not est.ok:   # no reliable text found -> behave like generic selection
        ch = ssim_select(gray, budget, cands)
        ch.method, ch.est, ch.note = "csa", est, "too few characters found; used global SSIM"
        return ch

    h = est.small_height
    band, inside = allowed_scales(h, sorted({e.scale for e in cands}), target_height, min_height)
    allowed = [e for e in cands if e.scale in band]
    note = f"h={h:.1f}px, allowed scales {min(band):.2f}-{max(band):.2f}"
    if not inside:
        note += " (no scale keeps the text inside the target band; used the closest one)"
    ids = {id(e) for e in allowed}
    scores = _fast.parallel_map(lambda e: _score(gray, e, est.text_mask), cands)
    scored = [(e, s, id(e) in ids) for e, s in zip(cands, scores)]
    best = max((t for t in scored if t[2]), key=lambda t: t[1])
    return Choice(best[0], "csa", est, scored, note)


def _band_limits(h, target_height, min_height):
    return min(1.0, min_height / max(h, 1e-6)), min(1.0, target_height / max(h, 1e-6))


def csa_fast(gray: np.ndarray, budget: int, target_height: float = DEFAULT_TARGET_HEIGHT,
             est: ScaleEstimate | None = None, min_height: float = MIN_HEIGHT,
             formats=codec.FORMATS, scales=SCALES, score_at: str = "band") -> Choice | None:
    """Same rule as ``csa`` but only does the work the rule needs.

    1. Only scales inside the character-scale band are encoded (the exhaustive
       version encodes all 18 and then discards the ones outside the band).
       If none of them fits, scales are tried in order of distance to the band,
       which reproduces the "closest feasible scale" fallback.
    2. Every allowed candidate is smaller than the largest allowed scale s_ref, so
       with ``score_at="band"`` the text-region SSIM is measured at s_ref resolution
       instead of the full original resolution.  On large photos this is 5-15x less
       work; validation on the 80-page dataset is in experiments/validate_fast.py.
    """
    gray = to_gray(gray)
    est = est if est is not None else estimate_char_scale(gray)
    if not est.ok:
        cands = candidate_grid(gray, budget, scales, formats)
        if not cands:
            return None
        ch = ssim_select(gray, budget, cands)
        ch.method, ch.est, ch.note = "csa", est, "too few characters found; used global SSIM"
        return ch

    h = est.small_height
    s_min, s_max = _band_limits(h, target_height, min_height)

    def dist(s):
        if s_min - 1e-9 <= s <= s_max + 1e-9:
            return 0.0
        return np.log(s / s_max) if s > s_max else np.log(s_min / s)

    cache: dict = {}

    def encode_scales(ss):
        """Best quality for every (scale, format) in ss that is not cached yet, all in parallel."""
        todo = [s for s in ss if s not in cache]
        smalls = dict(zip(todo, _fast.parallel_map(lambda s: codec.resize(gray, s), todo)))
        jobs = [(s, fmt) for s in todo for fmt in formats]
        found = _fast.parallel_map(lambda j: codec.max_quality_under_budget(smalls[j[0]], j[1], budget), jobs)
        for s in todo:
            cache[s] = []
        for (s, _), e in zip(jobs, found):
            if e is not None:
                e.scale = s
                cache[s].append(e)
        return [e for s in ss for e in cache[s]]

    def encode_scale(s):
        return encode_scales([s])

    band = sorted((s for s in scales if dist(s) == 0.0), reverse=True)
    inside = True
    # all band scales are encoded at once in parallel threads; a scale that does not fit
    # simply returns nothing (sizes shrink with the scale, so the result is the same as
    # trying the smallest first and stopping at the first one that does not fit)
    allowed = encode_scales(sorted(band))
    if not allowed:
        inside = False
        for s in sorted(scales, key=dist):
            got = encode_scale(s)
            if got:
                allowed = got
                break
    if not allowed:
        return None

    s_ref = max(e.scale for e in allowed) if score_at == "band" else 1.0
    ref = codec.resize(gray, s_ref)
    mask = est.text_mask
    if s_ref < 0.999:
        mask = cv2.resize(mask, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = mask if mask.any() else None
    scores = _fast.parallel_map(lambda e: metrics.ssim(ref, codec.decode(e.data, ref.shape), m), allowed)
    scored = [(e, s, True) for e, s in zip(allowed, scores)]
    best = max(scored, key=lambda t: t[1])
    tried = sorted(cache)
    note = (f"h={h:.1f}px, allowed scales {min(e.scale for e in allowed):.2f}-{s_ref if score_at == 'band' else max(e.scale for e in allowed):.2f}"
            f"; encoded {len(tried)} of {len(scales)} scales")
    if not inside:
        note += " (no scale keeps the text inside the target band; used the closest one that fits)"
    return Choice(best[0], "csa", est, scored, note)


def char_normalized_ssim(gray: np.ndarray, rec: np.ndarray, est: ScaleEstimate, target_height: float) -> float:
    """Explored alternative score (see report, Section 5.6): text-region SSIM measured
    after resizing both images so the small text is ``target_height`` px tall."""
    s_n = min(1.0, target_height / max(est.small_height, 1e-6))
    a, b = codec.resize(gray, s_n), codec.resize(rec, s_n)
    m = est.text_mask
    if s_n < 0.999:
        m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    return metrics.ssim(a, b, m if m.any() else None)
