"""Turn OUT/grid.csv into method comparisons, statistics and figures.

Every method is a rule that picks one row (one encoded file) from the candidate
grid of a (document, budget) pair.  The proposed method's single parameter, the
target character height T, is tuned on the TRAIN split only and reported on the
TEST split.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import cv2  # noqa: E402
from cscompress import codec  # noqa: E402
from cscompress.estimate import estimate_char_scale  # noqa: E402
from cscompress.selector import MIN_HEIGHT, allowed_scales  # noqa: E402

from . import dataset  # noqa: E402



def run(data: str, out: str) -> None:
    R = out
    F = os.path.join(out, "figures")
    os.makedirs(F, exist_ok=True)
    meta = pd.read_csv(f"{data}/meta.csv")
    if "type" not in meta:
        meta["type"] = "all"
    HAS_XH = "x_height_px" in meta and meta.x_height_px.notna().all()
    if not HAS_XH:
        meta["x_height_px"] = np.nan
    grid = pd.read_csv(f"{R}/grid.csv")
    est = pd.read_csv(f"{R}/estimates.csv")
    orig = pd.read_csv(f"{R}/originals.csv")
    grid = grid.merge(est[["id", "small_height"]], on="id").merge(meta[["id", "split", "x_height_px", "type"]], on="id")
    GROUP_COL = "x_height_px" if HAS_XH else "small_height"   # what the size groups are built from
    grid = grid[grid.id.isin(meta.id)]

    FAIL = dict(cer=1.0, wer=1.0, field_acc=0.0, psnr=np.nan, ssim=np.nan, text_ssim=np.nan,
                fmt="-", scale=np.nan, quality=np.nan, size=np.nan, failed=1)


    # ---------------------------------------------------------------- selection rules
    def pick_fixed(fmt, scale):
        def f(g):
            r = g[(g.fmt == fmt) & (np.isclose(g.scale, scale)) & (g.feasible == 1)]
            return r.iloc[0] if len(r) else None
        return f


    def pick_ladder(g, q_floor=30):
        """Common practice: lower JPEG quality down to q_floor, then shrink the image step by step."""
        j = g[(g.fmt == "JPEG") & (g.feasible == 1)]
        if not len(j):
            return None
        ok = j[j.quality >= q_floor]
        return (ok.loc[ok.scale.idxmax()] if len(ok) else j.loc[j.scale.idxmax()])


    def pick_ssim(g):
        f = g[g.feasible == 1]
        return f.loc[f.ssim.idxmax()] if len(f) else None


    def make_csa(T, score="text_ssim", t_min=MIN_HEIGHT):
        """Same rule as cscompress.selector.csa, applied to the precomputed grid rows."""
        def f(g):
            c = g[g.feasible == 1]
            if not len(c):
                return None
            band, _ = allowed_scales(c.small_height.iloc[0], sorted(c.scale.unique()), T, t_min)
            a = c[c.scale.isin(band)]
            return a.loc[a[score].idxmax()]
        return f


    def pick_oracle(g):
        f = g[g.feasible == 1]
        if not len(f):
            return None
        best = f.cer.min()
        return f[f.cer == best].sort_values("size").iloc[0]


    def evaluate(rule, sub):
        rows = []
        for (did, kb), g in sub.groupby(["id", "budget_kb"], sort=False):
            r = rule(g)
            base = dict(id=did, budget_kb=kb, split=g.split.iloc[0], x_height_px=g.x_height_px.iloc[0],
                        small_height=g.small_height.iloc[0], type=g.type.iloc[0])
            if r is None:
                rows.append({**base, **FAIL})
            else:
                rows.append({**base, "failed": 0, **{k: r[k] for k in
                             ["cer", "wer", "field_acc", "psnr", "ssim", "text_ssim", "fmt", "scale", "quality", "size"]}})
        return pd.DataFrame(rows)


    # ---------------------------------------------------------------- tune T on train
    Ts = np.arange(MIN_HEIGHT, 25, 1.0)   # T can not be below the 10 px floor
    train = grid[grid.split == "train"]
    test = grid[grid.split == "test"]
    tune = []
    for T in Ts:
        tr = evaluate(make_csa(T), train)
        te = evaluate(make_csa(T), test)
        tune.append(dict(target=T, train_cer=tr.cer.mean(), test_cer=te.cer.mean()))
    tune = pd.DataFrame(tune)
    T_best = float(tune.loc[tune.train_cer.idxmin(), "target"])
    print("tuned T =", T_best)

    METHODS = {
        "Fixed JPEG (full size)": pick_fixed("JPEG", 1.0),
        "Fixed WebP (full size)": pick_fixed("WEBP", 1.0),
        "Fixed JPEG (50% size)": pick_fixed("JPEG", 0.5),
        "Quality-then-resize ladder": pick_ladder,
        "Best global SSIM": pick_ssim,
        "CSA (proposed)": make_csa(T_best),
        "Oracle (OCR-tested best)": pick_oracle,
    }
    ABLATIONS = {
        "CSA (proposed)": make_csa(T_best),
        "Lower bound only (no target T)": make_csa(1e9),
        "Target T only (no lower bound)": make_csa(T_best, t_min=0.0),
        "CSA rule + global SSIM": make_csa(T_best, score="ssim"),
        "No scale rule (best text-SSIM)": make_csa(1e9, t_min=0.0),
        "Best global SSIM": pick_ssim,
    }
    res = {m: evaluate(f, test).assign(method=m) for m, f in METHODS.items()}
    abl = {m: evaluate(f, test).assign(method=m) for m, f in ABLATIONS.items()}
    allres = pd.concat(res.values())
    allres.to_csv(f"{R}/method_results_test.csv", index=False)


    def summarize(df):
        return df.groupby("method", sort=False).agg(
            CER=("cer", "mean"), WER=("wer", "mean"), FieldAcc=("field_acc", "mean"),
            PSNR=("psnr", "mean"), SSIM=("ssim", "mean"), FailRate=("failed", "mean"),
            MeanSizeKB=("size", lambda s: s.mean() / 1024))


    overall = summarize(allres)
    by_budget = allres.groupby(["budget_kb", "method"], sort=False).agg(
        CER=("cer", "mean"), WER=("wer", "mean"), FieldAcc=("field_acc", "mean"), FailRate=("failed", "mean"))
    # size groups = tertiles of the character size over the pages of the dataset (data-driven, no fixed px limits)
    _sz = (meta.x_height_px if HAS_XH else est.set_index("id").small_height.reindex(meta.id).reset_index(drop=True))
    _q1, _q2 = [float(v) for v in np.quantile(_sz.dropna(), [1 / 3, 2 / 3])]
    _nm = "x-height" if HAS_XH else "est. height"
    bins = [-np.inf, _q1, _q2, np.inf]
    labels = [f"small ({_nm} < {_q1:.1f} px)", f"medium ({_q1:.1f}-{_q2:.1f} px)", f"large (>= {_q2:.1f} px)"]
    allres["size_group"] = pd.cut(allres[GROUP_COL], bins=bins, right=False, labels=labels)
    by_group = allres.groupby(["size_group", "method"], sort=False, observed=True).agg(
        CER=("cer", "mean"), FieldAcc=("field_acc", "mean"), n=("cer", "size"))
    abl_summary = summarize(pd.concat(abl.values()))

    # paired statistics: CSA vs each baseline on (doc, budget) pairs
    csa_r = res["CSA (proposed)"].set_index(["id", "budget_kb"])
    stats = []
    for m, df in res.items():
        if m == "CSA (proposed)":
            continue
        b = df.set_index(["id", "budget_kb"]).loc[csa_r.index]
        d = b.cer - csa_r.cer
        wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        try:
            p = float(wilcoxon(b.cer, csa_r.cer, zero_method="wilcox").pvalue)
        except ValueError:
            p = float("nan")
        stats.append(dict(baseline=m, csa_better=wins, baseline_better=losses, ties=len(d) - wins - losses,
                          mean_cer_reduction=float(d.mean()), wilcoxon_p=p))
    stats = pd.DataFrame(stats)

    # estimator accuracy (needs the true x-height in meta.csv)
    e = est.merge(meta[["id", "x_height_px", "type"]], on="id", suffixes=("", "_m"))
    if HAS_XH:
        rel = (e.small_height - e.x_height_px) / e.x_height_px
        d_ = e.small_height - e.x_height_px
        est_stats = dict(pearson_r=float(np.corrcoef(e.small_height, e.x_height_px)[0, 1]),
                         rmse_px=float(np.sqrt((d_ ** 2).mean())), bias_px=float(d_.mean()),
                         mean_abs_rel_error=float(rel.abs().mean()), median_ratio=float((e.small_height / e.x_height_px).median()),
                         within_15pct=float((rel.abs() <= 0.15).mean()), n=len(e))
    else:
        est_stats = dict(note="meta.csv has no x_height_px: estimator accuracy not computed", n=len(e))

    o = orig.merge(meta[["id", "split"]], on="id")
    summary = dict(
        T_best=T_best, n_docs=len(meta), n_train=int((meta.split == "train").sum()), n_test=int((meta.split == "test").sum()),
        budgets_kb=sorted(grid.budget_kb.unique().tolist()), estimator=est_stats,
        uncompressed_test=dict(CER=float(o[o.split == "test"].cer.mean()), WER=float(o[o.split == "test"].wer.mean()),
                               FieldAcc=float(o[o.split == "test"].field_acc.mean()),
                               ocr_seconds=float(o.ocr_s.mean())),
        csa_choice=res["CSA (proposed)"].fmt.value_counts().to_dict(),
        csa_mean_scale=float(res["CSA (proposed)"].scale.mean()),
    )
    json.dump(summary, open(f"{R}/summary.json", "w"), indent=2)
    tune.to_csv(f"{R}/tuning.csv", index=False)
    with open(f"{R}/tables.md", "w") as fh:
        for name, t in [("Overall (test)", overall), ("By budget", by_budget), ("By character size", by_group),
                        ("Ablation", abl_summary), ("Paired stats vs CSA", stats.set_index("baseline"))]:
            fh.write(f"## {name}\n\n{t.round(4).to_markdown()}\n\n")
    print(open(f"{R}/tables.md").read())
    print(json.dumps(summary, indent=2))

    # ---------------------------------------------------------------- figures
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
    COL = {"Fixed JPEG (full size)": "#9aa5b1", "Fixed WebP (full size)": "#c5ccd3", "Fixed JPEG (50% size)": "#7b8794",
           "Quality-then-resize ladder": "#e3a35b", "Best global SSIM": "#6c8ebf", "CSA (proposed)": "#d1495b",
           "Oracle (OCR-tested best)": "#2e2e2e"}

    # 1. estimator
    if HAS_XH:
        fig, ax = plt.subplots(figsize=(4.6, 4))
        for t, g in e.groupby("type"):
            ax.scatter(g.x_height_px, g.small_height, s=22, label=t, alpha=0.85)
        lim = [0, e[["x_height_px", "small_height"]].values.max() * 1.08]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set(xlim=lim, ylim=lim, xlabel="True x-height of body font (px)", ylabel="Estimated small-text height (px)",
               title=f"Character-scale estimate (r = {est_stats['pearson_r']:.3f})")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(f"{F}/fig_estimator.png"); plt.close(fig)

    # 2. CER vs budget
    fig, ax = plt.subplots(figsize=(8.4, 4))
    bb = by_budget.reset_index()
    for m in METHODS:
        g = bb[bb.method == m]
        ax.plot(g.budget_kb, g.CER * 100, marker="o", color=COL[m], lw=2.4 if "CSA" in m else 1.4,
                ls="--" if "Oracle" in m else "-", label=m)
    ax.set(xlabel="File-size limit (KB)", ylabel="Mean CER (%)", title="OCR error vs file-size limit (test set)",
           xticks=summary["budgets_kb"])
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(f"{F}/fig_cer_vs_budget.png"); plt.close(fig)

    # 3. CER by character-size group
    fig, ax = plt.subplots(figsize=(7, 4))
    bg = by_group.reset_index()
    glabels = [l for l in labels if (bg.size_group == l).any()]   # groups with no test page are skipped
    bg = bg[bg.size_group.isin(glabels)]
    ms = list(METHODS)
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        g = bg[bg.method == m]
        ax.bar(np.arange(len(g)) + i * w - 0.4 + w / 2, g.CER * 100, w, color=COL[m], label=m)
    ax.set_xticks(range(len(glabels)), [f"{l}\n(n={int(bg[bg.size_group == l].n.iloc[0])})" for l in glabels])
    ax.set(ylabel="Mean CER (%)", title="OCR error by character size group (all budgets, test set)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(f"{F}/fig_cer_by_size.png"); plt.close(fig)

    # 4. tuning curve
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.plot(tune.target, tune.train_cer * 100, marker="o", label="train")
    ax.plot(tune.target, tune.test_cer * 100, marker="s", label="test")
    ax.axvline(T_best, color="#d1495b", ls=":", lw=1)
    ax.set(xlabel="Target small-text height T (px)", ylabel="Mean CER (%)", title="Sensitivity to T")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{F}/fig_tuning.png"); plt.close(fig)

    # 5. chosen scale vs character size
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    c = res["CSA (proposed)"]
    for kb, g in c.groupby("budget_kb"):
        ax.scatter(g.small_height, g.scale, s=20, label=f"{kb} KB", alpha=0.8)
    hh = np.linspace(c.small_height.min(), c.small_height.max(), 100)
    ax.plot(hh, np.minimum(1, T_best / hh), "k--", lw=0.8, label="largest allowed scale, T/h")
    ax.set(xlabel="Estimated small-text height h (px)", ylabel="Chosen scale", title="CSA never keeps the small text taller than T")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{F}/fig_scale_choice.png"); plt.close(fig)
    print("figures written")

    # 6. why a target height: effective small-text height chosen by OCR-oracle vs global SSIM (TRAIN split only)
    tr = grid[(grid.split == "train") & (grid.feasible == 1)].copy()
    tr["eff"] = tr.small_height * tr.scale
    pairs = []
    for _, g in tr.groupby(["id", "budget_kb"]):
        o = g[g.cer == g.cer.min()].sort_values("scale", ascending=False).iloc[0]
        s_ = g.loc[g.ssim.idxmax()]
        pairs.append(dict(h=g.small_height.iloc[0], oracle=o.eff, ssim=s_.eff, oq=o.quality, sq=s_.quality))
    pairs = pd.DataFrame(pairs)
    summary["train_oracle_vs_ssim"] = dict(
        median_eff_oracle=float(pairs.oracle.median()), median_eff_ssim=float(pairs.ssim.median()),
        median_q_oracle=float(pairs.oq.median()), median_q_ssim=float(pairs.sq.median()),
        share_oracle_smaller=float((pairs.oracle < pairs.ssim - 1e-9).mean()),
        share_oracle_larger=float((pairs.oracle > pairs.ssim + 1e-9).mean()))
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.scatter(pairs.h, pairs.ssim, s=22, color=COL["Best global SSIM"], label="best global SSIM", alpha=0.85)
    ax.scatter(pairs.h, pairs.oracle, s=22, color="#2e2e2e", marker="x", label="OCR oracle")
    ax.axhline(T_best, color=COL["CSA (proposed)"], ls="--", lw=1)
    ax.text(pairs.h.max(), T_best + 0.4, f"CSA target T = {T_best:g} px", ha="right", color=COL["CSA (proposed)"], fontsize=8)
    ax.set(xlabel="Estimated small-text height of the original h (px)", ylabel="Small-text height kept, h·s (px)",
           title="OCR prefers smaller, cleaner pages than SSIM picks (train)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f"{F}/fig_oracle_vs_ssim.png"); plt.close(fig)

    # 8. qualitative example: the test page/limit where CSA gains most over global SSIM
    ex = res["CSA (proposed)"].merge(
        res["Best global SSIM"][["id", "budget_kb", "cer", "scale", "quality", "fmt"]], on=["id", "budget_kb"], suffixes=("", "_ssim")
    ).merge(res["Quality-then-resize ladder"][["id", "budget_kb", "cer", "scale", "quality", "fmt"]].rename(
        columns={"cer": "cer_lad", "scale": "scale_lad", "quality": "quality_lad", "fmt": "fmt_lad"}), on=["id", "budget_kb"])
    pick = ex.loc[(ex.cer_ssim - ex.cer).idxmax()]
    summary["example"] = dict(id=pick.id, budget_kb=float(pick.budget_kb),
                              csa=dict(fmt=pick.fmt, scale=float(pick.scale), q=int(pick.quality), cer=float(pick.cer)),
                              ssim=dict(fmt=pick.fmt_ssim, scale=float(pick.scale_ssim), q=int(pick.quality_ssim), cer=float(pick.cer_ssim)),
                              ladder=dict(fmt=pick.fmt_lad, scale=float(pick.scale_lad), q=int(pick.quality_lad), cer=float(pick.cer_lad)))
    img = dataset.read_gray(data, pick.id)
    budget = int(pick.budget_kb * 1024)
    panels = [("Original (lossless PNG)", img)]
    for label, fmt, sc, c in [("Quality-then-resize ladder", pick.fmt_lad, pick.scale_lad, pick.cer_lad),
                              ("Best global SSIM", pick.fmt_ssim, pick.scale_ssim, pick.cer_ssim),
                              ("CSA (proposed)", pick.fmt, pick.scale, pick.cer)]:
        e = codec.encode_at(img, fmt, float(sc), budget)
        panels.append((f"{label}: {fmt} scale {sc:g}, q{e.quality}, {e.size / 1024:.1f} KB  ->  OCR CER {100 * c:.1f}%",
                       codec.decode(e.data, img.shape)))
    # crop the lower part of the text block (an A4 scan is mostly blank paper)
    from cscompress.estimate import estimate_char_scale  # noqa: E402
    ys, xs = np.nonzero(estimate_char_scale(img).text_mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = lambda a: a[int(y0 + 0.62 * (y1 - y0)):y1 + 1, x0:x0 + int(0.55 * (x1 - x0))]
    fig, axs = plt.subplots(len(panels), 1, figsize=(7.2, 7.4))
    for a_, (t, im) in zip(axs, panels):
        a_.imshow(crop(im), cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
        a_.set_title(t, fontsize=8.5, loc="left"); a_.axis("off")
    fig.suptitle(f"Test page {pick.id} at a {pick.budget_kb:g} KB limit (crop of lower part)", fontsize=10, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(f"{F}/fig_example.png"); plt.close(fig)
    json.dump(summary, open(f"{R}/summary.json", "w"), indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ("train_oracle_vs_ssim", "example")}, indent=2, default=str))
