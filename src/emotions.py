import itertools
import json
import math
import sys
import time
import numpy as np
import argparse
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import cv2
from collections import Counter, deque
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
# Keras 3 ModelCheckpoint(save_weights_only=True) requires a *.weights.h5 suffix.
_DEFAULT_WEIGHTS = os.path.join(_SRC_DIR, "model.weights.h5")
# Upper bound when training until Ctrl+C (Keras requires a numeric epochs=).
_EPOCHS_UNTIL_STOPPED = 1_000_000

from cnn_model import build_emotion_model, load_weights_or_exit

# command line argument
ap = argparse.ArgumentParser()
ap.add_argument(
    "--mode",
    required=True,
    choices=("train", "display", "evaluate"),
    help="train: fit on data/train+val; display: webcam; evaluate: holdout metrics on data/eval",
)
ap.add_argument(
    "--epochs",
    type=int,
    default=None,
    metavar="N",
    help=(
        "Train for exactly N epochs. "
        "If omitted, runs until you press Ctrl+C; weights are saved after every epoch."
    ),
)
ap.add_argument(
    "--emotion-log",
    default="",
    metavar="PATH",
    help="Display mode: append JSONL lines when a face track's shown emotion changes (session track_id).",
)
args = ap.parse_args()
mode = args.mode

# plots accuracy and loss curves
def plot_model_history(model_history):
    """
    Plot Accuracy and Loss curves given the model_history
    """
    n = len(model_history.history["accuracy"])
    epochs = np.arange(1, n + 1)
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    axs[0].plot(epochs, model_history.history["accuracy"])
    axs[0].plot(epochs, model_history.history["val_accuracy"])
    axs[0].set_title("Model Accuracy")
    axs[0].set_ylabel("Accuracy")
    axs[0].set_xlabel("Epoch")
    axs[0].xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    axs[0].legend(["train", "val"], loc="best")

    axs[1].plot(epochs, model_history.history["loss"])
    axs[1].plot(epochs, model_history.history["val_loss"])
    axs[1].set_title("Model Loss")
    axs[1].set_ylabel("Loss")
    axs[1].set_xlabel("Epoch")
    axs[1].xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    axs[1].legend(["train", "val"], loc="best")
    fig.tight_layout()
    plot_path = os.path.join(_SRC_DIR, "plot.png")
    fig.savefig(plot_path)
    plt.show()


def _split_emoji_and_word(label):
    """'😊 happy' -> ('😊', 'happy'). No space -> ('', full string)."""
    if not label:
        return "", ""
    idx = label.find(" ")
    if idx == -1:
        return "", label
    return label[:idx], label[idx + 1 :].strip()


def _load_pil_emoji_font(size):
    """Colored emoji on macOS need Apple Color Emoji, not Arial."""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    paths = (
        "/System/Library/Fonts/Apple Color Emoji.ttc",
        "/Library/Fonts/Apple Color Emoji.ttc",
    )
    for path in paths:
        for index in (0, 1):
            try:
                return ImageFont.truetype(path, size, index=index)
            except OSError:
                continue
    return None


def _load_pil_text_font(size):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size, index=0)
        except OSError:
            continue
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", size)
    except OSError:
        pass
    return ImageFont.load_default()


def _draw_emotion_labels_batch(frame_bgr, items, font_size=20):
    """Draw emoji (image overlay) + word on the frame.

    OpenCV font rendering for emoji is inconsistent; we use Twemoji PNGs instead.
    """
    if not items:
        return
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        for x, y, text, color_bgr in items:
            _, word = _split_emoji_and_word(text)
            show = word or text
            cv2.putText(
                frame_bgr,
                show,
                (int(x), int(y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color_bgr,
                2,
                cv2.LINE_AA,
            )
        return

    fh, fw = frame_bgr.shape[:2]
    text_font = _load_pil_text_font(font_size)

    # Where to cache downloaded emoji PNGs.
    cache_dir = os.path.join(os.path.dirname(__file__), "emoji_cache")
    os.makedirs(cache_dir, exist_ok=True)

    # Twemoji CDN provides consistent colored emoji images.
    def _emoji_hex(ch):
        return format(ord(ch), "x")

    def _twemoji_url(ch):
        # e.g. https://twemoji.maxcdn.com/v/latest/72x72/1f60a.png
        return f"https://twemoji.maxcdn.com/v/latest/72x72/{_emoji_hex(ch)}.png"

    def _ensure_emoji_png(ch):
        import urllib.request
        hex_code = _emoji_hex(ch)
        out_path = os.path.join(cache_dir, f"{hex_code}.png")
        if os.path.exists(out_path):
            return out_path
        urllib.request.urlretrieve(_twemoji_url(ch), out_path)
        return out_path

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    # Resize emoji to match the label size.
    emoji_size = int(max(18, min(34, font_size + 8)))

    for x, y, text, color_bgr in items:
        fill = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
        emoji_ch, word = _split_emoji_and_word(text)

        # Clamp to frame bounds; keep inside top band.
        tx = int(max(2, min(x, fw - 4)))
        ty = int(max(6, min(y, fh - 6)))

        # Draw emoji (if we can download it), then the word.
        cur_x = tx
        if emoji_ch:
            try:
                emoji_path = _ensure_emoji_png(emoji_ch)
                emoji_img = Image.open(emoji_path).convert("RGBA")
                if emoji_img.size[0] != emoji_size:
                    emoji_img = emoji_img.resize((emoji_size, emoji_size), Image.Resampling.LANCZOS)
                pil_img.paste(emoji_img, (cur_x, ty), emoji_img)
                cur_x = cur_x + emoji_size + 6
            except Exception:
                # If emoji image fails for any reason, just draw the word.
                cur_x = tx

        word_to_draw = (word or text).strip()
        # Draw the word with a consistent font.
        draw.text((cur_x, ty), word_to_draw, font=text_font, fill=fill)

    frame_bgr[:, :] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


class _FaceTrack:
    """One face in the scene with its own smoothing state (not shared with other faces)."""

    __slots__ = ("tid", "smooth", "cx", "cy", "window", "displayed", "miss", "last_logged")

    _next_id = itertools.count(1)

    def __init__(self, rect):
        x, y, w, h = rect
        self.tid = next(_FaceTrack._next_id)
        self.smooth = np.array([x, y, w, h], dtype=np.float64)
        self.cx = float(x + w / 2)
        self.cy = float(y + h / 2)
        self.window = deque(maxlen=15)
        self.displayed = None
        self.miss = 0
        self.last_logged = None


def _iou_xywh(a, b):
    """IoU for axis-aligned rectangles (x, y, w, h)."""
    ax, ay, aw, ah = (float(v) for v in a[:4])
    bx, by, bw, bh = (float(v) for v in b[:4])
    a2x, a2y = ax + aw, ay + ah
    b2x, b2y = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(a2x, b2x), min(a2y, b2y)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _nms_xywh(rects, iou_thresh=0.32):
    """Keep largest boxes; drop detections that mostly overlap a kept box (reduces Haar duplicates)."""
    if len(rects) <= 1:
        return list(rects)
    ordered = sorted(rects, key=lambda r: r[2] * r[3], reverse=True)
    keep = []
    for r in ordered:
        if all(_iou_xywh(r, k) < iou_thresh for k in keep):
            keep.append(r)
    return keep


def _overlaps_any_matched_track(rect, tracks, iou_thresh=0.22):
    """True if rect is likely the same face as an already-matched track (avoid duplicate tracks)."""
    for t in tracks:
        if t.miss != 0:
            continue
        if _iou_xywh(rect, t.smooth) >= iou_thresh:
            return True
    return False


def _assign_faces_to_tracks(tracks, rects, max_dist_px):
    """Greedy match previous tracks to new Haar boxes by centroid distance."""
    if not rects:
        for t in tracks:
            t.miss += 1
        return

    centers = [(r[0] + r[2] / 2, r[1] + r[3] / 2) for r in rects]
    pairs = []
    for ti, t in enumerate(tracks):
        for rj, (cx, cy) in enumerate(centers):
            d = math.hypot(cx - t.cx, cy - t.cy)
            if d <= max_dist_px:
                pairs.append((d, ti, rj))
    pairs.sort(key=lambda x: x[0])
    used_t, used_r = set(), set()
    matched_ti = {}
    for _d, ti, rj in pairs:
        if ti in used_t or rj in used_r:
            continue
        used_t.add(ti)
        used_r.add(rj)
        matched_ti[ti] = rj

    for ti, t in enumerate(tracks):
        if ti in matched_ti:
            t.miss = 0
            r = rects[matched_ti[ti]]
            x, y, w, h = r
            alpha = 0.35
            t.smooth[:] = alpha * np.array([x, y, w, h], dtype=np.float64) + (1 - alpha) * t.smooth
            t.cx = float(t.smooth[0] + t.smooth[2] / 2)
            t.cy = float(t.smooth[1] + t.smooth[3] / 2)
        else:
            t.miss += 1

    for rj, r in enumerate(rects):
        if rj not in used_r:
            if _overlaps_any_matched_track(r, tracks):
                continue
            tracks.append(_FaceTrack(r))


def _faces_from_gray_multiscale(gray, cascade, scale=0.55):
    """Run Haar on a smaller image for speed; scale boxes back to full resolution."""
    if scale >= 0.999:
        return cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    faces = cascade.detectMultiScale(small, scaleFactor=1.2, minNeighbors=5)
    inv = 1.0 / scale
    out = []
    for (x, y, fw, fh) in faces:
        out.append(
            (
                int(x * inv),
                int(y * inv),
                int(fw * inv),
                int(fh * inv),
            )
        )
    return out


model = build_emotion_model(4)

if mode == "train":
    train_dir = "data/train"
    val_dir = "data/val"
    batch_size = 64
    if args.epochs is not None:
        num_epoch = max(1, args.epochs)
    else:
        num_epoch = _EPOCHS_UNTIL_STOPPED
        print(
            "Training until you stop (Ctrl+C). Weights save every epoch to\n"
            f"  {_DEFAULT_WEIGHTS}\n"
            f"(up to {num_epoch} epochs if left running — use --epochs N for a fixed count.)\n",
            flush=True,
        )

    train_datagen = ImageDataGenerator(rescale=1.0 / 255)
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(48, 48),
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode="categorical",
    )

    validation_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(48, 48),
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode="categorical",
    )

    steps_per_epoch = max(1, math.ceil(train_generator.samples / batch_size))
    validation_steps = max(1, math.ceil(validation_generator.samples / batch_size))

    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=1e-4),
        metrics=["accuracy"],
    )
    # Save after every finished epoch so a crash or plot error never loses all progress.
    checkpoint_cb = ModelCheckpoint(
        _DEFAULT_WEIGHTS,
        save_weights_only=True,
        save_freq="epoch",
        verbose=1,
    )
    model_info = None
    try:
        model_info = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=num_epoch,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=[checkpoint_cb],
        )
    except KeyboardInterrupt:
        print(
            "\nStopped by user (Ctrl+C). Latest weights should already be in\n"
            f"  {_DEFAULT_WEIGHTS}\n"
            "(saved at the end of each completed epoch).",
            flush=True,
        )
    try:
        model.save_weights(_DEFAULT_WEIGHTS)
        print(f"Saved weights to {_DEFAULT_WEIGHTS}", flush=True)
    except Exception as e:
        print(f"Warning: final save_weights failed ({e}).", file=sys.stderr)

    if model_info is not None and getattr(model_info, "history", None):
        try:
            plot_model_history(model_info)
        except Exception as e:
            print(
                f"Warning: training plot failed ({e}). Weights are still saved at {_DEFAULT_WEIGHTS}.",
                file=sys.stderr,
            )

elif mode == "evaluate":
    from evaluate_model import run_evaluation

    run_evaluation()

elif mode == "display":
    load_weights_or_exit(model, _DEFAULT_WEIGHTS)

    cv2.ocl.setUseOpenCL(False)

    emotion_map = {
        0: "Angry",
        1: "Happy",
        2: "Neutral",
        3: "Sad",
    }

    emotion_colors = {
        "Happy": (0, 255, 0),
        "Sad": (255, 0, 0),
        "Angry": (0, 0, 255),
        "Neutral": (0, 255, 255),
    }

    emotion_display = {
        "Happy": "\U0001f60a Happy",
        "Sad": "\U0001f622 Sad",
        "Angry": "\U0001f620 Angry",
        "Neutral": "\U0001f610 Neutral",
    }

    cascade_path = os.path.join(_SRC_DIR, "haarcascade_frontalface_default.xml")
    facecasc = cv2.CascadeClassifier(cascade_path)
    if facecasc.empty():
        print(f"Failed to load cascade: {cascade_path}", file=sys.stderr)
        raise SystemExit(1)

    tracks = []
    # Drop a track after this many frames without a matching detection.
    prune_after_miss = 15
    detect_scale = 0.55
    preview_max_w = 1280

    log_fp = None
    if args.emotion_log:
        log_fp = open(os.path.abspath(args.emotion_log), "a", encoding="utf-8")

    cap = cv2.VideoCapture(0)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            fh, fw = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            raw_faces = _faces_from_gray_multiscale(gray, facecasc, scale=detect_scale)
            raw_faces = _nms_xywh(raw_faces, iou_thresh=0.32)
            # Larger radius when the head moves fast (fraction of frame diagonal, capped).
            diag = math.hypot(fw, fh)
            max_match_dist = min(280.0, max(165.0, 0.24 * diag))

            _assign_faces_to_tracks(tracks, list(raw_faces), max_match_dist)
            tracks[:] = [t for t in tracks if t.miss <= prune_after_miss]

            predict_tracks = [t for t in tracks if t.miss == 0]
            crops = []
            for t in predict_tracks:
                x, y, w, h = (int(round(v)) for v in t.smooth)
                x = max(0, min(x, fw - 1))
                y = max(0, min(y, fh - 1))
                w = max(1, min(w, fw - x))
                h = max(1, min(h, fh - y))
                roi = gray[y : y + h, x : x + w]
                if roi.size == 0:
                    crops.append(np.zeros((48, 48, 1), dtype=np.float32))
                else:
                    resized = cv2.resize(roi, (48, 48)).astype(np.float32) / 255.0
                    crops.append(np.expand_dims(resized, -1))

            if crops:
                batch = np.stack(crops, axis=0)
                preds = model.predict(batch, verbose=0)
                for t, pred in zip(predict_tracks, preds):
                    maxindex = int(np.argmax(pred))
                    current = emotion_map.get(maxindex, "Neutral")
                    t.window.append(current)
                    most_common, count = Counter(t.window).most_common(1)[0]
                    if t.displayed is None or (
                        most_common != t.displayed
                        and count >= max(5, int(0.6 * len(t.window)))
                    ):
                        t.displayed = most_common
                    if log_fp and t.displayed != t.last_logged:
                        log_fp.write(
                            json.dumps(
                                {
                                    "track_id": t.tid,
                                    "emotion": t.displayed,
                                    "ts": time.time(),
                                }
                            )
                            + "\n"
                        )
                        log_fp.flush()
                        t.last_logged = t.displayed

            label_items = []
            # Only draw faces matched this frame — avoids "trails" of stale boxes when
            # Haar briefly spawns duplicates or matching lags during fast motion.
            for t in tracks:
                if t.miss != 0:
                    continue
                x, y, w, h = (int(round(v)) for v in t.smooth)
                color = emotion_colors.get(t.displayed or "Neutral", (255, 255, 255))
                cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), color, 2)
                label = emotion_display.get(t.displayed or "Neutral", emotion_display["Neutral"])
                ly = max(28, y - 38)
                label_items.append((x + 12, ly, label, color))

            _draw_emotion_labels_batch(frame, label_items)

            cv2.putText(
                frame,
                "Emoticare",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            preview = frame
            if fw > preview_max_w:
                scale = preview_max_w / float(fw)
                preview = cv2.resize(
                    frame,
                    (int(fw * scale), int(fh * scale)),
                    interpolation=cv2.INTER_LINEAR,
                )
            cv2.imshow("Video", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if log_fp is not None:
            log_fp.close()
        cap.release()
        cv2.destroyAllWindows()