#!/usr/bin/env python3
"""
Evaluate saved weights on the held-out data/eval split (never used during training).
Prints accuracy, sklearn classification_report, and confusion matrix; optional PNG.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from cnn_model import build_emotion_model, load_weights_or_exit

_SRC = os.path.dirname(os.path.abspath(__file__))


def _ordered_class_names(class_indices: dict[str, int]) -> list[str]:
    return [name for name, _ in sorted(class_indices.items(), key=lambda kv: kv[1])]


def run_evaluation(
    weights_path: str | None = None,
    eval_dir: str | None = None,
    batch_size: int = 64,
    confusion_png: str | None = "eval_confusion_matrix.png",
) -> float:
    weights_path = weights_path or os.path.join(_SRC, "model.weights.h5")
    eval_dir = eval_dir or os.path.join(_SRC, "data", "eval")
    if not os.path.isdir(eval_dir):
        raise FileNotFoundError(f"Eval directory missing: {eval_dir}")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Weights missing: {weights_path}")

    model = build_emotion_model(4)
    load_weights_or_exit(model, weights_path)

    datagen = ImageDataGenerator(rescale=1.0 / 255)
    gen = datagen.flow_from_directory(
        eval_dir,
        target_size=(48, 48),
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode="categorical",
        shuffle=False,
    )
    names = _ordered_class_names(gen.class_indices)
    steps = max(1, math.ceil(gen.samples / batch_size))
    prob = model.predict(gen, steps=steps, verbose=1)
    n = gen.samples
    prob = prob[:n]
    y_true = gen.classes[:n]
    y_pred = np.argmax(prob, axis=1)

    acc = accuracy_score(y_true, y_pred)
    print(f"\nHoldout eval accuracy: {acc:.4f} ({n} samples)\n")
    print(classification_report(y_true, y_pred, target_names=names, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    if confusion_png:
        out = os.path.join(_SRC, confusion_png) if not os.path.isabs(confusion_png) else confusion_png
        try:
            import matplotlib

            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
            ax.figure.colorbar(im, ax=ax)
            ax.set(
                xticks=np.arange(cm.shape[1]),
                yticks=np.arange(cm.shape[0]),
                xticklabels=names,
                yticklabels=names,
                ylabel="True",
                xlabel="Predicted",
                title="Eval confusion matrix",
            )
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
            fig.tight_layout()
            fig.savefig(out, dpi=150)
            plt.close(fig)
            print(f"\nSaved confusion matrix to {out}")
        except Exception as e:
            print(f"(Skipping confusion matrix PNG: {e})", file=sys.stderr)

    return float(acc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate model on data/eval holdout.")
    parser.add_argument("--weights", default="", help="Path to model.weights.h5")
    parser.add_argument("--eval-dir", default="", help="Path to eval folder (default src/data/eval)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--no-confusion-png",
        action="store_true",
        help="Do not write eval_confusion_matrix.png",
    )
    args = parser.parse_args()
    try:
        run_evaluation(
            weights_path=args.weights or None,
            eval_dir=args.eval_dir or None,
            batch_size=args.batch_size,
            confusion_png=None if args.no_confusion_png else "eval_confusion_matrix.png",
        )
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
