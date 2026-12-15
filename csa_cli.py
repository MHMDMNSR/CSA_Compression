"""Command-line interface of the CSA compressor .

Examples
    python csa_cli.py invoice.png --budget 200
    python csa_cli.py scans/*.png --budget 200 --out compressed
    python csa_cli.py invoice.png --budget 200 --ocr --gt invoice.txt --baseline
    python csa_cli.py data/images --budget 200 --ocr --gt data/gt --json report.json

While OCR runs, press Ctrl+F to stop it (the OCR results are then discarded,
the compressed files are kept). Ctrl+C also stops OCR; press it again to quit.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import threading
import time

from cscompress import jobs as csa_jobs
from cscompress import keys

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="csa_cli.py",
        description="Character-scale-aware compression of document images under a file-size limit.",
        epilog="While OCR runs: Ctrl+F (or the --stop-key) force-stops it; Ctrl+C stops it too, twice quits.")
    p.add_argument("images", nargs="+", help="image files, folders or wildcards (e.g. scans/*.png)")
    p.add_argument("-b", "--budget", type=float, required=True, help="file-size limit in KB (required)")
    p.add_argument("-o", "--out", default="compressed", help="output folder (default: compressed)")
    p.add_argument("-m", "--method", default="csa", choices=csa_jobs.METHODS,
                   help="csa = proposed method (default); ssim, fixed-jpeg, fixed-webp = baselines")
    p.add_argument("-t", "--target-height", type=float, default=csa_jobs.DEFAULT_TARGET_HEIGHT,
                   help=f"target small-letter height in px (default {csa_jobs.DEFAULT_TARGET_HEIGHT:g})")
    p.add_argument("--formats", nargs="+", default=["jpeg", "webp"], choices=["jpeg", "webp"],
                   help="formats to try (default: both)")
    ocr = p.add_argument_group("OCR check (runs in background threads)")
    ocr.add_argument("--ocr", action="store_true", help="check the result with Tesseract OCR")
    ocr.add_argument("--gt", help="ground truth: a .txt file (one image) or a folder of <image name>.txt files")
    ocr.add_argument("--baseline", action="store_true", help="also OCR a fixed full-size JPEG at the same limit")
    ocr.add_argument("--lang", default="eng", help="Tesseract language(s), e.g. eng or tur+eng (default eng)")
    ocr.add_argument("--tesseract", help="full path of tesseract(.exe) if it is not found automatically")
    ocr.add_argument("--ocr-workers", type=int, default=2, help="Tesseract processes at the same time (default 2)")
    ocr.add_argument("--stop-key", default="ctrl+f", choices=list(keys.KEYS),
                     help="key that force-stops OCR (default ctrl+f)")
    p.add_argument("--json", help="also write all results to this JSON file")
    p.add_argument("--no-native", action="store_true", help="do not use the C++ module (for speed comparison)")
    p.add_argument("--dry-run", action="store_true", help="compress and report, but do not write image files")
    p.add_argument("-q", "--quiet", action="store_true", help="one line per image")
    a = p.parse_args(argv)
    if a.budget <= 0:
        p.error("--budget must be positive")
    if a.target_height <= 0:
        p.error("--target-height must be positive")
    if (a.gt or a.baseline) and not a.ocr:
        p.error("--gt and --baseline need --ocr")
    return a


def expand(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMAGE_EXT))
        else:
            files += sorted(glob.glob(p)) or [p]
    return files


def ground_truth_for(image, gt):
    """--gt folder -> <folder>/<image stem>.txt ; --gt file -> that file (single image only)."""
    if not gt:
        return None
    if os.path.isdir(gt):
        path = os.path.join(gt, os.path.splitext(os.path.basename(image))[0] + ".txt")
        return path if os.path.isfile(path) else None
    return gt


def pct(v):
    return "-" if v is None else f"{v * 100:.2f}%"


def kb(n):
    return f"{n / 1024:.1f} KB"


class Run:
    """Compress every image on the main thread; OCR runs in background threads meanwhile."""

    def __init__(self, a):
        self.a = a
        self.jobs: list[tuple[str, csa_jobs.Job]] = []
        self.ocr_enabled = a.ocr
        self.stopped = False
        self.print_lock = threading.Lock()
        self.summary = []
        self.next = 0                               # index of the next image (the loop can resume)
        self.token = csa_jobs.CancelToken()          # stops every OCR job, also one still starting

    def say(self, *lines):
        with self.print_lock:
            for line in lines:
                print(line, flush=True)

    # -------------------------------------------------------------- stop key
    def stop_ocr(self, why="Ctrl+F"):
        if self.stopped or not self.a.ocr:
            return
        self.stopped = True
        self.ocr_enabled = False                    # no OCR for the images that are still to come
        killed = self.token.cancel()                # kills Tesseract at once, results are dropped
        self.say(f"\n>> {why}: OCR force-stopped ({killed} running check(s) killed); "
                 "OCR results are discarded; the compressed files are kept.\n")

    # -------------------------------------------------------------- OCR finished (OCR thread)
    def ocr_done(self, name, job):
        o = job.wait_ocr(0)
        if self.stopped or o is None or o.status == "cancelled":
            return                                  # stopped on purpose: ignore whatever came back
        if o.status == "failed":
            self.say(f"   OCR {name}: failed - {o.note}")
            return
        if o.status != "done":
            return
        line = f"   OCR {name} ({o.seconds:.1f}s, vs {o.reference}):"
        if o.reference == "ground truth" and o.original and o.original.cer is not None:
            line += f" original CER {pct(o.original.cer)} |"
        if o.compressed:
            line += f" compressed CER {pct(o.compressed.cer)} WER {pct(o.compressed.wer)}"
        if o.baseline:
            line += f" | fixed JPEG CER {pct(o.baseline.cer)}"
        elif o.baseline_desc:
            line += f" | {o.baseline_desc}"
        if o.note:
            line += f"  ({o.note})"
        self.say(line)

    # -------------------------------------------------------------- main loop
    def run(self, files):
        a = self.a
        while self.next < len(files):
            i, f = self.next + 1, files[self.next]
            name = os.path.basename(f)
            try:
                job = csa_jobs.start(
                    f, a.budget, target_height=a.target_height, method=a.method, formats=a.formats,
                    ocr=self.ocr_enabled, ground_truth=ground_truth_for(f, a.gt) if self.ocr_enabled else None,
                    baseline=a.baseline, lang=a.lang, tesseract=a.tesseract, ocr_workers=a.ocr_workers,
                    on_ocr_finished=lambda j, n=name: self.ocr_done(n, j), cancel_token=self.token)
            except (ValueError, OSError) as exc:
                self.say(f"[{i}/{len(files)}] {name}: ERROR {exc}")
                self.summary.append({"source": f, "ok": False, "note": str(exc)})
                self.next += 1
                continue
            r = job.result
            self.jobs.append((name, job))
            self.next += 1
            if job.ocr_skipped and self.ocr_enabled:
                self.say(f"   OCR skipped: {job.ocr_skipped}")
                if "Tesseract" in job.ocr_skipped:
                    self.ocr_enabled = False            # not installed: no point trying again
            self.report(i, len(files), name, r)

    def report(self, i, n, name, r):
        a = self.a
        if not r.ok:
            self.say(f"[{i}/{n}] {name}: {r.note}")
            return
        out = "(not saved)" if a.dry_run else r.save(os.path.join(a.out, os.path.splitext(name)[0]))
        h = f"{r.letter_height:.1f}->{r.letter_height_after:.1f}px" if r.letter_height else "no text found"
        if a.quiet:
            self.say(f"[{i}/{n}] {name}: {r.format} q{r.quality} x{r.scale:.2f} {kb(r.bytes)} "
                     f"letters {h}  {r.seconds:.2f}s -> {out}")
            return
        orig = f"{r.width}x{r.height}" + (f", {kb(r.original_bytes)}" if r.original_bytes else "")
        self.say(f"[{i}/{n}] {name} ({orig})",
                 f"   letters {h} ({r.letters_found} found)",
                 f"   -> {r.format} quality {r.quality}, scale {r.scale:.2f} ({r.out_width}x{r.out_height}), "
                 f"{kb(r.bytes)} of {kb(r.budget_bytes)}",
                 f"   SSIM {r.ssim:.4f}, text SSIM {r.text_ssim if r.text_ssim is None else round(r.text_ssim, 4)}, "
                 f"PSNR {r.psnr:.2f} dB, {r.seconds:.2f}s -> {out}")

    def wait_for_ocr(self):
        """Wait for OCR still running in the background; Ctrl+F / Ctrl+C stop it."""
        pending = [(n, j) for n, j in self.jobs if j.ocr_running]
        if pending:
            self.say(f"\nWaiting for OCR of {len(pending)} image(s)... "
                     f"press {self.a.stop_key.upper()} to stop it.")
        while any(j.ocr_running for _, j in self.jobs):
            time.sleep(0.05)


def main(argv=None):
    a = parse_args(argv)
    if a.no_native:
        csa_jobs.use_native(False)
    a.formats = tuple(f.upper() for f in a.formats)
    files = expand(a.images)
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        print(f"Not found: {', '.join(missing[:5])}" + (" ..." if len(missing) > 5 else ""), file=sys.stderr)
        files = [f for f in files if os.path.isfile(f)]
    if not files:
        print("No images to process.", file=sys.stderr)
        return 2
    if a.gt and not os.path.isdir(a.gt) and len(files) > 1:
        print("--gt is a single file but there are several images; give a folder of .txt files.", file=sys.stderr)
        return 2

    print(f"CSA compressor: {len(files)} image(s), limit {a.budget:g} KB, method {a.method}, "
          f"speed-ups: {csa_jobs.native_backend()}")
    if a.ocr:
        print(f"OCR runs in background threads; press {a.stop_key.upper()} to force-stop it "
              "(Ctrl+C also stops it, twice quits).")
    run = Run(a)
    t0 = time.perf_counter()
    watcher = keys.KeyWatcher(a.stop_key, lambda: run.stop_ocr(a.stop_key.upper())) if a.ocr else None
    try:
        if watcher:
            watcher.start()
        while True:
            try:
                run.run(files)                          # resumes at the image it was on
                run.wait_for_ocr()
                break
            except KeyboardInterrupt:
                if not a.ocr or run.stopped:            # nothing to stop (or already stopped): quit
                    raise
                run.stop_ocr("Ctrl+C")                  # first Ctrl+C: stop OCR, keep compressing
    except KeyboardInterrupt:
        print("\nInterrupted.")
        for _, j in run.jobs:
            j.cancel_ocr()
        return 130
    finally:
        if watcher:
            watcher.stop()

    ok = sum(1 for _, j in run.jobs if j.result.ok)
    print(f"\nDone: {ok}/{len(files)} compressed in {time.perf_counter() - t0:.1f}s"
          + ("" if a.dry_run else f" -> {os.path.abspath(a.out)}")
          + (" (OCR was stopped; its results were discarded)" if run.stopped else ""))

    if a.json:
        rows = list(run.summary)
        for name, j in run.jobs:
            d = j.result.to_dict()
            o = j.wait_ocr(0)
            if run.stopped:                         # force-stopped: no OCR results are reported
                d["ocr"] = {"status": "cancelled"}
            elif o is None:
                d["ocr"] = None
            else:
                d["ocr"] = o.to_dict() if o.status in ("done", "failed") else {"status": o.status}
            rows.append(d)
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)
        print(f"Results written to {a.json}")
    return 0 if ok == len(files) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:                     # output piped into e.g. `head`, which closed early
        sys.exit(0)
