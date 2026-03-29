#!/usr/bin/env python3
from __future__ import annotations

"""
Normalize infant images from Data/ into staging/{angry,happy,sad,neutral}.
Source folder names are configurable (default: Angry, Laugh, Cry, Normal).
Output: 48x48 grayscale PNGs. Merge script performs train/val/eval split.
"""

import argparse
import os
import random
import sys

from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

_SRC = os.path.dirname(os.path.abspath(__file__))
_EXT_IMG = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def _list_images(root: str) -> list[str]:
    out = []
    for dirpath, _d, filenames in os.walk(root):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in _EXT_IMG:
                out.append(os.path.join(dirpath, name))
    return sorted(out)


def _resolve_canonical(folder_name: str, custom_map: dict[str, str]) -> str | None:
    key = folder_name.strip().lower().replace(" ", "_")
    if key in custom_map:
        return custom_map[key]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess infant images into 4-class staging.")
    parser.add_argument(
        "--input",
        default=os.path.abspath(os.path.join(_SRC, "..", "Data")),
        help="Root folder containing class subfolders (e.g. Data/Angry)",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(_SRC, "staging", "infant"),
        help="Output staging root with angry/happy/sad/neutral",
    )
    parser.add_argument(
        "--map-angry",
        default="Angry",
        help="Source folder name for angry (case-insensitive match on last path segment)",
    )
    parser.add_argument(
        "--map-laugh",
        default="Laugh",
        help="Source folder name mapped to happy",
    )
    parser.add_argument(
        "--map-cry",
        default="Cry",
        help="Source folder name mapped to sad",
    )
    parser.add_argument(
        "--map-normal",
        default="Normal",
        help="Source folder name mapped to neutral",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (unused for split; merge uses split)")
    args = parser.parse_args()

    custom = {
        args.map_angry.strip().lower(): "angry",
        args.map_laugh.strip().lower(): "happy",
        args.map_cry.strip().lower(): "sad",
        args.map_normal.strip().lower(): "neutral",
    }
    for k, v in list(custom.items()):
        custom[k.replace(" ", "_")] = v

    in_root = os.path.abspath(args.input)
    out_root = os.path.abspath(args.out)
    if not os.path.isdir(in_root):
        print(f"ERROR: Input not a directory: {in_root}", file=sys.stderr)
        return 1

    for c in ("angry", "happy", "sad", "neutral"):
        os.makedirs(os.path.join(out_root, c), exist_ok=True)

    random.seed(args.seed)
    counts: dict[str, int] = {c: 0 for c in ("angry", "happy", "sad", "neutral")}

    # Walk immediate subdirs of in_root (and one level of nesting) for class folders
    def process_dir(class_dir: str, canonical: str) -> None:
        nonlocal counts
        imgs = _list_images(class_dir)
        iterator = imgs
        if tqdm is not None:
            iterator = tqdm(imgs, desc=f"infant:{canonical}")
        for src in iterator:
            dst = os.path.join(out_root, canonical, f"infant_{canonical}_{counts[canonical]:06d}.png")
            try:
                img = Image.open(src).convert("L").resize((48, 48), Image.Resampling.LANCZOS)
                img.save(dst)
                counts[canonical] += 1
            except Exception as e:
                print(f"Skip {src}: {e}", file=sys.stderr)

    # Match subfolders by name
    for name in os.listdir(in_root):
        sub = os.path.join(in_root, name)
        if not os.path.isdir(sub):
            continue
        canon = _resolve_canonical(name, custom)
        if canon:
            process_dir(sub, canon)

    if sum(counts.values()) == 0:
        print(
            "No infant images found. Expected subfolders under",
            in_root,
            "named like:",
            list(custom.keys()),
            file=sys.stderr,
        )
        return 1

    print("Infant staging counts:", counts, "->", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
