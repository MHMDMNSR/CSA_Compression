"""Step 1: encode every (format x scale) candidate for every page and budget and OCR each one.

Writes  OUT/grid.csv, OUT/originals.csv, OUT/estimates.csv  (everything later steps need).
"""
from __future__ import annotations

import csv
import hashlib
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

from cscompress import codec, metrics, ocr  # noqa: E402
from cscompress.estimate import estimate_char_scale  # noqa: E402
from cscompress.selector import SCALES  # noqa: E402

from . import dataset  # noqa: E402

_DATA = ""
_BUDGETS: tuple = ()
_LANG = "eng"


def _init(data, budgets, lang):
    global _DATA, _BUDGETS, _LANG
    _DATA, _BUDGETS, _LANG = data, budgets, lang


def _run_doc(row):
    did = row["id"]
    gray = dataset.read_gray(_DATA, did)
    gt = dataset.read_gt(_DATA, did)
    fields = dataset.read_fields(row)
    est = estimate_char_scale(gray)

    t0 = time.time()
    txt0 = ocr.ocr_text(gray, _LANG)
    orig = dict(id=did, cer=metrics.cer(gt, txt0), wer=metrics.wer(gt, txt0),
                field_acc=metrics.field_accuracy(fields, txt0), ocr_s=time.time() - t0)
    estr = dict(id=did, small_height=est.small_height, median_height=est.median_height,
                n_components=est.n_components, x_height_px=row.get("x_height_px", ""), em_px=row.get("em_px", ""))

    cache, out = {}, []
    for kb in _BUDGETS:
        budget = int(kb * 1024)
        for fmt in codec.FORMATS:
            for s in SCALES:
                e = codec.encode_at(gray, fmt, s, budget)
                base = dict(id=did, budget_kb=kb, fmt=fmt, scale=s)
                if e is None:
                    out.append({**base, "feasible": 0})
                    continue
                key = hashlib.md5(e.data).hexdigest()
                if key not in cache:
                    rec = codec.decode(e.data, gray.shape)
                    txt = ocr.ocr_text(rec, _LANG)
                    cache[key] = dict(
                        psnr=metrics.psnr(gray, rec), ssim=metrics.ssim(gray, rec),
                        text_ssim=metrics.ssim(gray, rec, est.text_mask),
                        cer=metrics.cer(gt, txt), wer=metrics.wer(gt, txt),
                        field_acc=metrics.field_accuracy(fields, txt))
                out.append({**base, "feasible": 1, "quality": e.quality, "size": e.size, **cache[key]})
    return orig, estr, out


def run(data: str, out: str, budgets, workers: int = 2, limit: int | None = None, lang: str = "eng") -> None:
    os.makedirs(out, exist_ok=True)
    rows = dataset.load_meta(data)
    if limit:
        rows = rows[:limit]
    grid_cols = ["id", "budget_kb", "fmt", "scale", "feasible", "quality", "size",
                 "psnr", "ssim", "text_ssim", "cer", "wer", "field_acc"]
    with open(f"{out}/grid.csv", "w", newline="") as fg, \
         open(f"{out}/originals.csv", "w", newline="") as fo, \
         open(f"{out}/estimates.csv", "w", newline="") as fe:
        wg = csv.DictWriter(fg, grid_cols)
        wo = csv.DictWriter(fo, ["id", "cer", "wer", "field_acc", "ocr_s"])
        we = csv.DictWriter(fe, ["id", "small_height", "median_height", "n_components", "x_height_px", "em_px"])
        for w in (wg, wo, we):
            w.writeheader()
        t0 = time.time()
        with Pool(workers, initializer=_init, initargs=(data, tuple(budgets), lang)) as pool:
            for i, (orig, estr, o) in enumerate(pool.imap_unordered(_run_doc, rows), 1):
                wo.writerow(orig)
                we.writerow(estr)
                wg.writerows(o)
                for f in (fg, fo, fe):
                    f.flush()
                print(f"[{i}/{len(rows)}] {orig['id']}  {time.time() - t0:.0f}s", flush=True)
