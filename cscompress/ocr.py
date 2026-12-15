"""Tesseract OCR in background threads, with a forced stop.

Tesseract runs as a separate process for every image (the image is sent through
stdin, the text comes back on stdout, no temporary files). Each process is watched
by a worker thread, never by the main thread. OcrJob.cancel() kills the running
processes at once; a cancelled job never returns text.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

DEFAULT_LANG = "eng"
DEFAULT_CONFIG = "--oem 1 --psm 6"     # psm 6: one block of text, keeps invoice columns in reading order

_WINDOWS_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


def find_tesseract(path: str | None = None) -> str | None:
    """The given path, tesseract on PATH, or the default Windows install folders."""
    candidates = [path] if path else [shutil.which("tesseract"), *_WINDOWS_CANDIDATES]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def tesseract_version(exe: str) -> str:
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10,
                             creationflags=_NO_WINDOW)
        return (out.stdout or out.stderr).splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        return ""


_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0     # CREATE_NO_WINDOW: no console pop-ups


class OcrCancelled(Exception):
    pass


def ocr_text(image: np.ndarray, lang: str = DEFAULT_LANG, config: str = DEFAULT_CONFIG,
             exe: str | None = None) -> str:
    """Blocking OCR of one image (used by the experiment scripts). Raises if Tesseract fails."""
    exe = exe or find_tesseract()
    if exe is None:
        raise RuntimeError("Tesseract was not found")
    job = OcrJob(exe, lang, config, workers=1)
    job.submit("image", image)
    job.close()
    job.wait()
    if job.status != "done":
        raise RuntimeError(f"OCR {job.status}: {job.error}")
    return job.texts["image"]


class OcrJob:
    """OCR of several images of one document, in background threads.

        job = OcrJob(exe, workers=2)
        job.submit("original", gray)          # starts at once
        job.submit("compressed", rec)
        job.close()                           # no more images
        job.wait(timeout)                     # True when finished (done, cancelled or failed)
        job.cancel()                          # kills Tesseract, discards everything
        job.status                            # "running" | "done" | "cancelled" | "failed"
        job.texts                             # {name: text}, only when status == "done"
    """

    def __init__(self, exe: str, lang: str = DEFAULT_LANG, config: str = DEFAULT_CONFIG,
                 workers: int = 2, on_finish=None):
        self.exe, self.lang, self.config = exe, lang, config
        self.on_finish = on_finish                     # called (from a worker thread) when finished
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="csa-ocr")
        self._futures: dict = {}
        self._procs: set = set()
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._finished = threading.Event()
        self._closed = False
        self._texts: dict = {}
        self.status = "running"
        self.error = ""
        self.notes: list[str] = []
        self.started = time.perf_counter()
        self.seconds = 0.0
        # Tesseract uses several cores per process by default; when several processes run at
        # once that over-subscribes the CPU, so each process gets one thread
        self._env = dict(os.environ)
        if workers > 1:
            self._env["OMP_THREAD_LIMIT"] = "1"

    # ------------------------------------------------------------ public
    def submit(self, name: str, image: np.ndarray) -> None:
        if self._cancel.is_set():                       # stopped: later images are ignored
            return
        if self._closed:
            raise RuntimeError("OcrJob is closed")
        fut = self._pool.submit(self._run, name, image)
        with self._lock:
            self._futures[name] = fut
        fut.add_done_callback(lambda f: self._check_finished())

    def close(self) -> None:
        """No more images will be submitted; the job finishes when the running ones do."""
        self._closed = True
        self._check_finished()

    def cancel(self) -> None:
        """Force-stop: kill every running Tesseract process and drop all results."""
        if self._finished.is_set():
            return
        self._cancel.set()
        with self._lock:
            procs = list(self._procs)
            futs = list(self._futures.values())
        for f in futs:
            f.cancel()                                  # not started yet -> never starts
        for p in procs:
            try:
                p.kill()
            except OSError:
                pass
        self._closed = True
        self._finish("cancelled")

    def wait(self, timeout: float | None = None) -> bool:
        return self._finished.wait(timeout)

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    @property
    def texts(self) -> dict:
        return dict(self._texts) if self.status == "done" else {}

    # ------------------------------------------------------------ internals
    def _run(self, name: str, image: np.ndarray) -> str:
        if self._cancel.is_set():
            raise OcrCancelled()
        ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError("could not prepare the image for OCR")
        text, err, rc = self._tesseract(png.tobytes(), self.lang)
        if rc != 0 and not self._cancel.is_set() and self.lang != "eng" and "language" in err.lower():
            self.notes.append(f"OCR language '{self.lang}' is not installed; used 'eng'.")
            text, err, rc = self._tesseract(png.tobytes(), "eng")
        if self._cancel.is_set():
            raise OcrCancelled()
        if rc != 0:
            raise RuntimeError(err.strip().splitlines()[-1] if err.strip() else f"tesseract exit code {rc}")
        with self._lock:
            self._texts[name] = text
        return text

    def _tesseract(self, png: bytes, lang: str):
        cmd = [self.exe, "stdin", "stdout", "-l", lang, *self.config.split()]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             env=self._env, creationflags=_NO_WINDOW)
        with self._lock:
            self._procs.add(p)
        try:
            if self._cancel.is_set():                   # cancelled while starting
                p.kill()
            out, err = p.communicate(png)               # returns at once when the process is killed
        except (BrokenPipeError, OSError):
            p.kill()
            out, err = p.communicate()
        finally:
            with self._lock:
                self._procs.discard(p)
        return out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), p.returncode

    def _check_finished(self) -> None:
        if self._finished.is_set() or not self._closed:
            return
        with self._lock:
            futs = list(self._futures.values())
        if any(not f.done() for f in futs):
            return
        for f in futs:
            if f.cancelled():
                continue
            exc = f.exception()
            if exc is not None and not isinstance(exc, OcrCancelled):
                self.error = str(exc)
                self._finish("failed")
                return
        self._finish("cancelled" if self._cancel.is_set() else "done")

    def _finish(self, status: str) -> None:
        with self._lock:
            if self._finished.is_set():
                return
            self.status = status
            self.seconds = time.perf_counter() - self.started
            if status != "done":
                self._texts = {}                        # a stopped job never returns text
            self._finished.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self.on_finish:
            try:
                self.on_finish(self)
            except Exception:  # noqa: BLE001
                pass
