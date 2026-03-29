#!/usr/bin/env python3
from __future__ import annotations

"""
Download FER-2013 via kagglehub (msambare/fer2013) and export only four classes
(angry, happy, sad, neutral) as 48x48 grayscale PNGs into a staging directory.

FER CSV emotion indices: 0 angry, 1 disgust, 2 fear, 3 happy, 4 sad, 5 surprise, 6 neutral.
"""

import argparse
import csv
import os
import sys

from PIL import Image

try:
    import kagglehub
except ImportError:
    kagglehub = None

_SRC = os.path.dirname(os.path.abspath(__file__))
_EXT_IMG = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# FER CSV index -> canonical folder name
FER_INDEX_TO_CLASS = {
    0: "angry",
    3: "happy",
    4: "sad",
    6: "neutral",
}

# Folder name on disk (case-insensitive) -> canonical
FOLDER_TO_CLASS = {
    "angry": "angry",
    "happiness": "happy",
    "happy": "happy",
    "sad": "sad",
    "sadness": "sad",
    "neutral": "neutral",
    "calm": "neutral",
}


def _ensure_dirs(out_root: str) -> None:
    for c in ("angry", "happy", "sad", "neutral"):
        os.makedirs(os.path.join(out_root, c), exist_ok=True)


def _pixels_row_to_png(pixels_str: str, out_path: str) -> None:
    parts = pixels_str.split()
    if len(parts) != 48 * 48:
        raise ValueError(f"expected 2304 pixels, got {len(parts)}")
    arr = bytearray(48 * 48)
    for i, p in enumerate(parts):
        arr[i] = min(255, max(0, int(p)))
    img = Image.frombytes("L", (48, 48), bytes(arr))
    img.save(out_path)


def _export_from_csv(csv_path: str, out_root: str) -> int:
    count = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = {h.strip().lower(): h for h in reader.fieldnames or []}
        em_key = fieldnames.get("emotion")
        px_key = fieldnames.get("pixels")
        if not em_key or not px_key:
            raise ValueError(f"CSV missing emotion/pixels columns: {reader.fieldnames}")
        for i, row in enumerate(reader):
            try:
                em = int(str(row[em_key]).strip())
            except (KeyError, ValueError):
                continue
            if em not in FER_INDEX_TO_CLASS:
                continue
            cls = FER_INDEX_TO_CLASS[em]
            out_path = os.path.join(out_root, cls, f"fer_csv_{i:06d}.png")
            try:
                _pixels_row_to_png(str(row[px_key]), out_path)
                count += 1
            except Exception:
                continue
    return count


def _export_from_image_tree(root: str, out_root: str) -> int:
    count = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root).replace("\\", "/")
        parts = rel.split("/") if rel != "." else []
        leaf = parts[-1].lower() if parts else ""
        cls = FOLDER_TO_CLASS.get(leaf)
        if not cls:
            continue
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if ext not in _EXT_IMG:
                continue
            src = os.path.join(dirpath, name)
            dst = os.path.join(out_root, cls, f"fer_img_{count:07d}.png")
            try:
                img = Image.open(src).convert("L").resize((48, 48), Image.Resampling.LANCZOS)
                img.save(dst)
                count += 1
            except Exception:
                continue
    return count


def _find_csv(root: str) -> str | None:
    candidates: list[str] = []
    for dirpath, _d, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower()
            if low in ("fer2013.csv", "icml_face_data.csv"):
                candidates.append(os.path.join(dirpath, fn))
    for c in candidates:
        if c.lower().endswith("fer2013.csv"):
            return c
    return candidates[0] if candidates else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare 4-class FER subset from Kaggle download.")
    parser.add_argument(
        "--out",
        default=os.path.join(_SRC, "staging", "fer"),
        help="Output staging root with angry/happy/sad/neutral subfolders",
    )
    parser.add_argument(
        "--dataset-path",
        default="",
        help="Optional path to already-downloaded dataset (skip kagglehub if set)",
    )
    args = parser.parse_args()
    out_root = os.path.abspath(args.out)
    _ensure_dirs(out_root)

    if args.dataset_path:
        root = os.path.abspath(args.dataset_path)
    else:
        if kagglehub is None:
            print("Install kagglehub: pip install kagglehub", file=sys.stderr)
            return 1
        print("Downloading msambare/fer2013 via kagglehub (may require Kaggle auth)...")
        root = kagglehub.dataset_download("msambare/fer2013")
        print("Dataset path:", root)

    csv_path = _find_csv(root)
    n = 0
    if csv_path:
        print("Exporting from CSV:", csv_path)
        n = _export_from_csv(csv_path, out_root)
    if n == 0:
        print("No CSV rows exported (or no CSV); trying image folder walk under:", root)
        n = _export_from_image_tree(root, out_root)

    if n == 0:
        print("ERROR: No FER images exported. Check dataset layout under:", root, file=sys.stderr)
        return 1
    print(f"Exported {n} images to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
