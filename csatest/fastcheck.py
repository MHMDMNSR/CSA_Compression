"""Check that the fast CSA search (encodes only the allowed scales) picks the same setting
as the exhaustive search over OUT/grid.csv.  No OCR is re-run: CER is looked up in the grid.

Writes OUT/fast_validation.csv and prints a summary.
"""
from __future__ import annotations

import time

import pandas as pd

from cscompress import selector
from cscompress.estimate import estimate_char_scale

from . import dataset


def run(data: str, out: str, target_height: float = selector.DEFAULT_TARGET_HEIGHT) -> None:
    grid = pd.read_csv(f"{out}/grid.csv")
    est = pd.read_csv(f"{out}/estimates.csv")
    meta = pd.DataFrame(dataset.load_meta(data))[["id", "split"]]
    meta = meta[meta.id.isin(est.id)]
    g = grid[grid.feasible == 1].merge(est[["id", "small_height"]], on="id")

    def exhaustive(sub):
        band, _ = selector.allowed_scales(sub.small_height.iloc[0], sorted(sub.scale.unique()), target_height)
        a = sub[sub.scale.isin(band)]
        return a.loc[a.text_ssim.idxmax()]

    rows = []
    for did, split in zip(meta.id, meta.split):
        gray = dataset.read_gray(data, did)
        e = estimate_char_scale(gray)
        for kb in sorted(grid.budget_kb.unique()):
            sub = g[(g.id == did) & (g.budget_kb == kb)]
            if not len(sub):
                continue
            ref = exhaustive(sub)
            r = dict(id=did, split=split, budget_kb=kb, exh_fmt=ref.fmt, exh_scale=ref.scale,
                     exh_q=int(ref.quality), exh_cer=ref.cer, exh_field=ref.field_acc)
            for mode in ("band", "full"):
                t0 = time.time()
                ch = selector.csa_fast(gray, int(kb * 1024), target_height, est=e, score_at=mode)
                dt = time.time() - t0
                hit = sub[(sub.fmt == ch.enc.fmt) & (sub.scale == ch.enc.scale)]
                r.update({f"{mode}_fmt": ch.enc.fmt, f"{mode}_scale": ch.enc.scale, f"{mode}_q": ch.enc.quality,
                          f"{mode}_cer": float(hit.cer.iloc[0]) if len(hit) else float("nan"),
                          f"{mode}_field": float(hit.field_acc.iloc[0]) if len(hit) else float("nan"),
                          f"{mode}_s": dt})
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/fast_validation.csv", index=False)
    lines = []
    for mode in ("full", "band"):
        same = ((df[f"{mode}_fmt"] == df.exh_fmt) & (df[f"{mode}_scale"] == df.exh_scale)).mean()
        te = df[df.split == "test"]
        lines.append(f"{mode}-resolution scoring: same choice as exhaustive {same:.1%} | test CER "
                     f"{te.exh_cer.mean():.4%} -> {te[f'{mode}_cer'].mean():.4%} | mean time {df[f'{mode}_s'].mean():.2f}s")
    print("\n".join(lines))
    with open(f"{out}/fast_validation.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
