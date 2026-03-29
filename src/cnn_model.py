"""Shared 4-class emotion CNN (48x48 grayscale input)."""
import os
import sys

from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential


def build_emotion_model(num_classes=4):
    # Keras 3 prefers Input() as the first layer instead of input_shape on Conv2D.
    model = Sequential(
        [
            Input(shape=(48, 48, 1)),
            Conv2D(32, kernel_size=(3, 3), activation="relu"),
            Conv2D(64, kernel_size=(3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            Conv2D(128, kernel_size=(3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(128, kernel_size=(3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            Flatten(),
            Dense(1024, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )
    return model


def load_weights_or_exit(model, path: str) -> None:
    """Load H5 weights; exit with instructions if file missing or 7-class vs 4-class mismatch."""
    if not os.path.isfile(path):
        print(
            f"No weights file at {path!r}.\n"
            "Train first after building data (see README):\n"
            "  python3 prepare_fer_kaggle.py\n"
            "  python3 merge_training_data.py\n"
            "  python3 emotions.py --mode train\n",
            file=sys.stderr,
        )
        raise SystemExit(1)
    try:
        model.load_weights(path)
    except ValueError as e:
        err = str(e).lower()
        if "shape" in err or "mismatch" in err:
            print(
                f"Could not load {path!r}: weights do not match this model.\n"
                "This project uses a 4-class head (angry, happy, neutral, sad).\n"
                "Older 7-class checkpoints (e.g. from the original FER repo) will not load.\n\n"
                "Fix: remove or rename the old weights, then train a new model.weights.h5:\n"
                "  rm model.weights.h5\n"
                "  python3 merge_training_data.py   # after staging FER (+ optional infant)\n"
                "  python3 emotions.py --mode train\n",
                file=sys.stderr,
            )
        else:
            print(f"Could not load weights: {e}", file=sys.stderr)
        raise SystemExit(1) from e
