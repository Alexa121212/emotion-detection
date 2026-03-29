#!/usr/bin/env python3
from __future__ import annotations

"""
Pool infant + FER staging folders and write stratified train/val/eval splits
under data/train, data/val, data/eval (four class subfolders each).
"""

import argparse
import os
import random
import shutil
import sys

_SRC = os.path.dirname(os.path.abspath(__file__))
CLASSES = ("angry", "happy", "neutral", "sad")  # alphabetical = Keras class_indices order
_EXT_IMG = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _list_class_images(class_dir: str) -> list[str]:
    if not os.path.isdir(class_dir):
        return []
    out = []
    for name in os.listdir(class_dir):
        if os.path.splitext(name)[1].lower() in _EXT_IMG:
            out.append(os.path.join(class_dir, name))
    return sorted(out)


def _pool_for_class(
    infant_root: str | None,
    fer_root: str | None,
    cls: str,
) -> list[str]:
    paths: list[str] = []
    for root in (infant_root, fer_root):
        if not root or not os.path.isdir(root):
            continue
        p = os.path.join(root, cls)
        paths.extend(_list_class_images(p))
    return paths


def _split_three_way(
    paths: list[str],
    eval_fraction: float,
    val_fraction: float,
    rng: random.Random,
) -> tuple[list[str], list[str], list[str]]:
    if not paths:
        return [], [], []
    paths = list(paths)
    rng.shuffle(paths)
    n = len(paths)
    n_eval = int(round(n * eval_fraction))
    n_val = int(round(n * val_fraction))
    n_eval = max(0, min(n_eval, n))
    n_val = max(0, min(n_val, n - n_eval))
    n_train = n - n_eval - n_val
    while n_train < 1 and (n_eval > 0 or n_val > 0):
        if n_eval >= n_val and n_eval > 0:
            n_eval -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break
        n_train = n - n_eval - n_val
    if n >= 2 and n_val < 1 and n_train > 1:
        n_val = 1
        n_train = n - n_eval - n_val
        while n_train < 1 and n_eval > 0:
            n_eval -= 1
            n_train = n - n_eval - n_val
    if n >= 2 and n_eval < 1 and eval_fraction > 0 and n_train > 1:
        n_eval = 1
        n_train = n - n_eval - n_val
        while n_train < 1 and n_val > 0:
            n_val -= 1
            n_train = n - n_eval - n_val

    ev = paths[:n_eval]
    val_set = paths[n_eval : n_eval + n_val]
    train_set = paths[n_eval + n_val :]
    return train_set, val_set, ev


def _validate_nonempty(data_root: str, splits: tuple[str, ...]) -> None:
    for sp in splits:
        for cls in CLASSES:
            d = os.path.join(data_root, sp, cls)
            if not os.path.isdir(d) or not os.listdir(d):
                raise SystemExit(
                    f"ERROR: {d} must exist and be non-empty. "
                    "Add more data or lower eval/val fractions."
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge staging into data/train, data/val, data/eval")
    parser.add_argument(
        "--infant-dir",
        default=os.path.join(_SRC, "staging", "infant"),
        help="Infant staging (four class subfolders); may be missing if empty",
    )
    parser.add_argument(
        "--fer-dir",
        default=os.path.join(_SRC, "staging", "fer"),
        help="FER staging (four class subfolders)",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(_SRC, "data"),
        help="Output root (creates train/val/eval)",
    )
    parser.add_argument("--eval-fraction", type=float, default=0.10, help="Holdout eval fraction per class")
    parser.add_argument("--val-fraction", type=float, default=0.10, help="Validation fraction of remainder")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not remove existing train/val/eval under --out before copying",
    )
    args = parser.parse_args()

    infant_root = os.path.abspath(args.infant_dir) if args.infant_dir else None
    fer_root = os.path.abspath(args.fer_dir) if args.fer_dir else None
    if infant_root and not os.path.isdir(infant_root):
        infant_root = None
    if fer_root and not os.path.isdir(fer_root):
        fer_root = None
    data_root = os.path.abspath(args.out)
    rng = random.Random(args.seed)

    if not args.no_clean:
        for sp in ("train", "val", "eval"):
            p = os.path.join(data_root, sp)
            if os.path.isdir(p):
                shutil.rmtree(p)

    for sp in ("train", "val", "eval"):
        for cls in CLASSES:
            os.makedirs(os.path.join(data_root, sp, cls), exist_ok=True)

    total_copied = 0
    for cls in CLASSES:
        pool = _pool_for_class(infant_root, fer_root, cls)
        train_p, val_p, eval_p = _split_three_way(pool, args.eval_fraction, args.val_fraction, rng)
        for dst_split, plist in (("train", train_p), ("val", val_p), ("eval", eval_p)):
            for i, src in enumerate(plist):
                ext = os.path.splitext(src)[1].lower() or ".png"
                dst = os.path.join(data_root, dst_split, cls, f"{cls}_{dst_split}_{i:06d}{ext}")
                shutil.copy2(src, dst)
                total_copied += 1
        print(f"{cls}: train={len(train_p)} val={len(val_p)} eval={len(eval_p)} (pooled {len(pool)})")

    if total_copied == 0:
        print("ERROR: No images pooled. Run prepare_fer_kaggle.py and/or preprocess_infant.py first.", file=sys.stderr)
        return 1

    try:
        _validate_nonempty(data_root, ("train", "val", "eval"))
    except SystemExit as e:
        print(e.args[0], file=sys.stderr)
        return 1

    print("Wrote merged dataset to", data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
