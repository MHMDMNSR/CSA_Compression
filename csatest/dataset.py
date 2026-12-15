"""Reading the test dataset (it is NOT generated here).

Layout:
    DATA/images/<id>.<png|jpg|tif|bmp>   the page images
    DATA/gt/<id>.txt                     ground-truth text
    DATA/meta.csv                        columns: id, split (train|test), fields (JSON list of critical strings)
                                         optional: type, x_height_px, em_px, font, width, height
"""
from __future__ import annotations

import csv
import glob
import json
import os

import cv2
import numpy as np

EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


def load_meta(data: str) -> list[dict]:
    path = os.path.join(data, "meta.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"meta.csv not found in {data!r} (expected DATA/meta.csv, DATA/images, DATA/gt)")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        raise SystemExit("meta.csv is empty")
    need = {"id", "split", "fields"}
    miss = need - set(rows[0])
    if miss:
        raise SystemExit(f"meta.csv is missing column(s): {', '.join(sorted(miss))}")
    return rows


def image_path(data: str, did: str) -> str:
    for ext in EXTS:
        p = os.path.join(data, "images", did + ext)
        if os.path.isfile(p):
            return p
    hit = glob.glob(os.path.join(data, "images", did + ".*"))
    if hit:
        return hit[0]
    raise FileNotFoundError(f"no image for id {did!r} in {os.path.join(data, 'images')}")


def read_gray(data: str, did: str) -> np.ndarray:
    p = image_path(data, did)
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read {p}")
    return img


def read_gt(data: str, did: str) -> str:
    with open(os.path.join(data, "gt", did + ".txt"), encoding="utf-8") as fh:
        return fh.read()


def read_fields(row: dict) -> list:
    return json.loads(row["fields"]) if row.get("fields") else []
