"""Background jobs: compress on the calling thread, run OCR on worker threads, cancel on request.

Used by csa_cli.py. Not a public API: the budget is always passed explicitly.
"""
from __future__ import annotations

import os
import threading
import time
import weakref
from dataclasses import asdict, dataclass, field

import numpy as np

from . import _fast, codec, metrics, ocr as _ocr, pipeline, selector

__all__ = ["compress", "start", "Job", "CancelToken", "CompressionResult", "OcrResult", "OcrScore",
           "native_backend", "use_native", "METHODS", "DEFAULT_TARGET_HEIGHT"]

METHODS = tuple(pipeline.METHODS)              # "csa", "ssim", "fixed-jpeg", "fixed-webp"
DEFAULT_TARGET_HEIGHT = selector.DEFAULT_TARGET_HEIGHT
OCR_LETTER_HEIGHT = 24.0                       # OCR copies are resized so small letters are ~24 px
OCR_MAX_UPSCALE = 3.0


def native_backend() -> str:
    """Which implementation the speed-critical parts use."""
    return _fast.backend()


def use_native(flag: bool) -> None:
    """Turn the C++ module on/off (only matters if it was built)."""
    _fast.use_native(flag)


# ---------------------------------------------------------------- results

@dataclass
class CompressionResult:
    source: str
    ok: bool
    note: str
    method: str
    budget_bytes: int
    original_bytes: int | None
    width: int
    height: int
    letter_height: float | None          # small-letter height in the original, px (None = no text found)
    letters_found: int
    format: str | None = None            # "JPEG" / "WEBP"
    quality: int | None = None
    scale: float | None = None
    out_width: int | None = None
    out_height: int | None = None
    bytes: int | None = None
    letter_height_after: float | None = None
    psnr: float | None = None
    ssim: float | None = None
    text_ssim: float | None = None
    seconds: float = 0.0
    candidates: list = field(default_factory=list)
    data: bytes = field(default=b"", repr=False)          # the compressed file

    @property
    def extension(self) -> str:
        return ".jpg" if self.format == "JPEG" else ".webp"

    def save(self, path: str) -> str:
        """Write the compressed file; the extension is set to match the format. Returns the path."""
        if not self.ok:
            raise ValueError(f"nothing to save: {self.note}")
        path = os.path.splitext(os.fspath(path))[0] + self.extension
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(self.data)
        return path

    def to_dict(self, with_candidates: bool = False) -> dict:
        d = asdict(self)
        d.pop("data")
        if not with_candidates:
            d.pop("candidates")
        return d


@dataclass
class OcrScore:
    text: str
    cer: float | None = None             # character error rate vs the reference (0..1)
    wer: float | None = None             # word error rate vs the reference (0..1)


@dataclass
class OcrResult:
    status: str                          # "done" | "cancelled" | "failed" | "skipped"
    reference: str = ""                  # "ground truth" | "original"
    engine: str = ""
    seconds: float = 0.0
    original: OcrScore | None = None
    compressed: OcrScore | None = None
    baseline: OcrScore | None = None     # fixed full-size JPEG at the same limit (if asked for)
    baseline_desc: str = ""
    note: str = ""

    def to_dict(self, with_text: bool = False) -> dict:
        d = asdict(self)
        if not with_text:
            for k in ("original", "compressed", "baseline"):
                if d[k]:
                    d[k].pop("text")
        return d


# ---------------------------------------------------------------- stopping OCR from outside

class CancelToken:
    """Stops the OCR of every job started with it - also a job whose compression is still running.

        token = CancelToken()
        job = start(..., ocr=True, cancel_token=token)
        token.cancel()          # e.g. from a key handler or another thread
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = weakref.WeakSet()
        self.cancelled = False

    def register(self, ocr_job) -> None:
        with self._lock:
            if not self.cancelled:
                self._jobs.add(ocr_job)
                return
        ocr_job.cancel()                                # token already used: stop at once

    def cancel(self) -> int:
        """Force-stop all OCR started with this token (now and later). Returns how many were running."""
        with self._lock:
            self.cancelled = True
            jobs = [j for j in self._jobs if not j.finished]
        for j in jobs:
            j.cancel()
        return len(jobs)


# ---------------------------------------------------------------- job

class Job:
    """One image: compression result + an OCR check running in its own thread."""

    def __init__(self, result: CompressionResult, ocr_job: _ocr.OcrJob | None, scorer, skipped_note: str = ""):
        self.result = result
        self._ocr_job = ocr_job
        self._scorer = scorer
        self._skipped_note = skipped_note
        self._ocr_result: OcrResult | None = None

    @property
    def ocr_skipped(self) -> str:
        """Why no OCR check runs for this image ("" if it runs or was not asked for)."""
        return self._skipped_note

    @property
    def ocr_running(self) -> bool:
        return self._ocr_job is not None and not self._ocr_job.finished

    def cancel_ocr(self) -> None:
        """Force-stop the OCR (kills Tesseract). The OCR result becomes status 'cancelled', no text."""
        if self._ocr_job is not None:
            self._ocr_job.cancel()

    def wait_ocr(self, timeout: float | None = None) -> OcrResult | None:
        """Wait for the OCR check. None if it is still running after `timeout` seconds."""
        if self._ocr_result is not None:
            return self._ocr_result
        if self._ocr_job is None:
            self._ocr_result = OcrResult("skipped", note=self._skipped_note)
            return self._ocr_result
        if not self._ocr_job.wait(timeout):
            return None
        self._ocr_result = self._scorer(self._ocr_job)
        return self._ocr_result


# ---------------------------------------------------------------- main entry points

def start(image, budget_kb: float, *, target_height: float = DEFAULT_TARGET_HEIGHT, method: str = "csa",
          formats=("JPEG", "WEBP"), ocr: bool = False, ground_truth: str | None = None,
          baseline: bool = False, lang: str = _ocr.DEFAULT_LANG, ocr_config: str = _ocr.DEFAULT_CONFIG,
          tesseract: str | None = None, ocr_workers: int = 2, on_ocr_finished=None,
          cancel_token: CancelToken | None = None) -> Job:
    """Compress now; run the OCR check (if asked) in background threads. Returns a Job.

    image          path, image-file bytes, or NumPy array
    budget_kb      file-size limit in KB (1 KB = 1024 bytes), required
    ground_truth   correct text (a string) or the path of a .txt file; without it the
                   compressed image is compared with the OCR of the original
    baseline       also OCR a fixed full-size JPEG at the same limit, for comparison
    on_ocr_finished(job) is called from the OCR thread when the OCR check ends
    cancel_token   a CancelToken; token.cancel() force-stops this job's OCR at any moment
    """
    if budget_kb <= 0:
        raise ValueError("budget_kb must be positive")
    if method not in pipeline.METHODS:
        raise ValueError(f"method must be one of {', '.join(pipeline.METHODS)}")
    fmts = tuple(f.upper() for f in formats)
    t0 = time.perf_counter()

    img, name, nbytes = pipeline.read_image(image)
    gray = pipeline.to_gray(img)
    est = pipeline.estimate_char_scale(gray)

    # OCR of the original does not depend on the compression: start it right away
    ocr_job, skipped, s_ocr = None, "", 1.0
    gt_text = _read_ground_truth(ground_truth)
    if ocr:
        exe = _ocr.find_tesseract(tesseract)
        if exe is None:
            skipped = "Tesseract was not found (install it or pass its path)."
        else:
            s_ocr = _ocr_scale(est)
            ocr_job = _ocr.OcrJob(exe, lang, ocr_config, workers=ocr_workers)
            ocr_job.engine = _ocr.tesseract_version(exe)
            if cancel_token is not None:
                cancel_token.register(ocr_job)          # can be stopped even while compressing
            ocr_job.submit("original", codec.resize(gray, s_ocr))

    opt = pipeline.Options(budget_kb=budget_kb, method=method, target_height=target_height, formats=fmts)
    res = pipeline.process(gray, opt, est=est)
    res.original_bytes = nbytes
    result = _to_result(res, name, time.perf_counter() - t0)

    baseline_desc = ""
    if ocr_job is not None and not res.ok:              # nothing compressed: nothing to compare
        ocr_job.cancel()
        ocr_job, skipped = None, "No compressed image, so no OCR check."
    if ocr_job is not None:
        ocr_job.submit("compressed", codec.resize(res.reconstructed, s_ocr))
        if baseline:
            b = selector.fixed(gray, int(budget_kb * 1024), "JPEG", 1.0)
            if b is None:
                baseline_desc = "Fixed JPEG (full size) cannot reach this limit"
            else:
                ocr_job.submit("baseline", codec.resize(codec.decode(b.enc.data, gray.shape), s_ocr))
                baseline_desc = f"Fixed JPEG (full size), quality {b.enc.quality}, {b.enc.size / 1024:.1f} KB"

    job = Job(result, ocr_job, lambda j: _score(j, gt_text, baseline_desc), skipped)
    if ocr_job is not None:
        if on_ocr_finished is not None:
            fired = threading.Lock()

            def fire(_j=None):
                if fired.acquire(blocking=False):       # exactly once
                    on_ocr_finished(job)
            ocr_job.on_finish = fire
            ocr_job.close()
            if ocr_job.finished:
                fire()
        else:
            ocr_job.close()
    return job


def compress(image, budget_kb: float, **kwargs):
    """Compress and wait for the OCR check (if asked). Returns (CompressionResult, OcrResult | None)."""
    job = start(image, budget_kb, **kwargs)
    return job.result, (job.wait_ocr() if kwargs.get("ocr") else None)


# ---------------------------------------------------------------- helpers

def _ocr_scale(est) -> float:
    """One factor for every OCR copy, so small letters are about OCR_LETTER_HEIGHT px tall."""
    if not est.ok or est.small_height <= 0:
        return 1.0
    return float(np.clip(OCR_LETTER_HEIGHT / est.small_height, 0.05, OCR_MAX_UPSCALE))


def _read_ground_truth(gt) -> str | None:
    if gt is None:
        return None
    if isinstance(gt, os.PathLike) or (isinstance(gt, str) and "\n" not in gt and os.path.isfile(gt)):
        with open(gt, "r", encoding="utf-8-sig") as fh:
            gt = fh.read()
    return gt if gt.strip() else None


def _score(j: _ocr.OcrJob, gt_text: str | None, baseline_desc: str) -> OcrResult:
    out = OcrResult(j.status, engine=getattr(j, "engine", ""), seconds=j.seconds,
                    baseline_desc=baseline_desc, note=" ".join(j.notes))
    if j.status != "done":                          # cancelled or failed: no text, no numbers
        if j.status == "failed":
            out.note = (out.note + " " + j.error).strip()
        return out
    texts = j.texts
    original = texts.get("original", "")
    ref = gt_text if gt_text is not None else original
    out.reference = "ground truth" if gt_text is not None else "original"
    usable = bool(ref and ref.strip())

    def score(text):
        if text is None:
            return None
        if not usable:
            return OcrScore(text)
        return OcrScore(text, metrics.cer(ref, text), metrics.wer(ref, text))

    out.original = score(original) if gt_text is not None else OcrScore(original)
    out.compressed = score(texts.get("compressed"))
    out.baseline = score(texts.get("baseline"))
    if not usable:
        out.note = (out.note + " OCR found no text in the original, so no error rate was computed.").strip()
    return out


def _to_result(res: pipeline.Result, name: str, seconds: float) -> CompressionResult:
    h, w = res.original.shape[:2]
    est = res.est
    r = CompressionResult(
        source=name, ok=res.ok, note=res.note, method=res.method, budget_bytes=res.budget,
        original_bytes=res.original_bytes, width=w, height=h,
        letter_height=float(est.small_height) if est.ok else None, letters_found=int(est.n_components),
        seconds=seconds, candidates=res.candidates)
    if res.ok:
        e = res.enc
        r.format, r.quality, r.scale, r.bytes, r.data = e.fmt, int(e.quality), float(e.scale), e.size, e.data
        r.out_width = w if e.scale >= 0.999 else max(1, round(w * e.scale))
        r.out_height = h if e.scale >= 0.999 else max(1, round(h * e.scale))
        r.letter_height_after = float(est.small_height * e.scale) if est.ok else None
        r.psnr, r.ssim, r.text_ssim = res.psnr, res.ssim, res.text_ssim
    return r
