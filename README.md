# Emotion detection (4-class, infant + FER)

This project trains a small CNN on **four** expression classes — **angry, happy, sad, neutral** — using **FER-2013** (subset via [Kaggle `msambare/fer2013`](https://www.kaggle.com/datasets/msambare/fer2013)) and optional **infant** images ([Mendeley Data, DOI 10.17632/hy969mrx9p.1](https://data.mendeley.com/datasets/hy969mrx9p/1)). Webcam inference uses OpenCV Haar cascades; labels match Keras folder order: `angry`, `happy`, `neutral`, `sad`.

## Dependencies

- Python **3.9–3.12** (recommended) or **3.13** (uses **TensorFlow 2.20+** and **NumPy 2.x**; see `requirements.txt` markers), plus OpenCV, Pillow, kagglehub, scikit-learn, tqdm, matplotlib  
- **Kaggle:** configure credentials if `kagglehub` prompts you (e.g. `~/.kaggle/kaggle.json`).

Requirements use minimum versions that install on **Apple Silicon (arm64)** and current Python.

### Setup: use a virtual environment (required on many Macs)

Homebrew and other macOS Pythons are often **[PEP 668](https://peps.python.org/pep-0668/) “externally managed”**: `pip install` to the system interpreter fails with `externally-managed-environment`. **Create a venv in the project folder** (use your real path, not a placeholder):

```bash
cd /Users/konradtabay/Emotiondetection/Emotion-detection
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

After `source .venv/bin/activate`, every `python3` / `pip` in that terminal uses the venv. Then:

```bash
cd src
python3 emotions.py --mode display
```

Deactivate later with `deactivate`. If you open a **new** terminal, run `source .venv/bin/activate` again from the project root before using the app.

## Data layout after build

From the `src` directory:

- `data/train` — training images (four subfolders)  
- `data/val` — validation during `fit`  
- `data/eval` — **held-out** evaluation only (not used in training)  

Default split fractions in `merge_training_data.py`: **10% eval**, **10% val**, remainder **train**, stratified per class.

## Build the dataset

Run from the **repository root** or `src` as shown.

1. **FER (4 classes)** — downloads via kagglehub and writes `src/staging/fer/{angry,happy,sad,neutral}/`:

```bash
cd src
python3 prepare_fer_kaggle.py
```

2. **Infant (optional)** — place raw class folders under `Data/` (default names: `Angry`, `Laugh`, `Cry`, `Normal` → `angry`, `happy`, `sad`, `neutral`):

```bash
python3 preprocess_infant.py --input ../Data
```

3. **Merge** into `data/train`, `data/val`, `data/eval`:

```bash
python3 merge_training_data.py --eval-fraction 0.10 --val-fraction 0.10
```

Use `--no-clean` to append without wiping prior `data/`. If you have **only FER**, ensure `staging/infant` is empty or omit infant; the merge still pools FER-only per class.

## Train

```bash
cd src
python3 emotions.py --mode train
```

Weights are saved as `src/model.weights.h5` (Keras 3 naming). Training uses dynamic `steps_per_epoch` / `validation_steps` from generator sizes.

**Default:** `python3 emotions.py --mode train` runs **until you press Ctrl+C** (weights are written after **every** completed epoch, so you can stop anytime). Use **`--epochs N`** for a fixed number of epochs instead.

## Evaluate (holdout accuracy)

Uses **`data/eval` only**:

```bash
cd src
python3 emotions.py --mode evaluate
# or
python3 evaluate_model.py
```

This prints **overall accuracy**, **per-class precision/recall/F1** (`classification_report`), a **confusion matrix**, and saves **`eval_confusion_matrix.png`** in `src/` when matplotlib is available.

## Webcam display

```bash
cd src
python3 emotions.py --mode display
```

Press `q` to quit.

**Performance:** Detection runs on a **downscaled** grayscale image; **all faces in the frame are classified in one batched** `predict` call; boxes are **smoothed (EMA)** per person; the preview window is capped at **1280px** width (faster than forcing 1600×960). The camera buffer is set to **1** where supported to cut lag.

**Multiple people:** Each face gets its **own** temporal smoothing and label (tracks matched across frames by **centroid distance**). Session-only `track_id` values are stable while that face stays visible.

**Optional log (per track, session):** append JSONL when the **shown** emotion changes:

```bash
python3 emotions.py --mode display --emotion-log ./emotion_session.jsonl
```

**True “remember this person”** (same identity days later) needs **face recognition**: compute an **embedding** per face (e.g. InsightFace, FaceNet, or `face_recognition` dlib), store vectors in a small DB or on disk, and match new detections by **nearest neighbor** (cosine / L2) with a threshold—then attach your emotion history to that **identity id** instead of the short-lived Haar track id.

## Troubleshooting

**`Shape mismatch` / `(1024, 7)` vs `(1024, 4)` when loading weights**

The app only loads **4-class** weights. An older **7-class** checkpoint (from the original project or Google Drive) will always fail.

1. Remove or rename the old file: `rm src/model.weights.h5` (and any legacy `src/model.h5`).
2. Build `data/train`, `data/val`, `data/eval` with `prepare_fer_kaggle.py` + `merge_training_data.py` (and optional infant preprocessing).
3. Train: `cd src && python3 emotions.py --mode train`.

## Legacy: CSV to folders (7 classes)

If you use `fer2013.csv` manually, `dataset_prepare.py` now writes under `data/train` and `data/test`. The current **training path** expects the **4-class** merged layout and `data/val` / `data/eval`; use `prepare_fer_kaggle.py` + `merge_training_data.py` for the supported workflow.

## Algorithm

1. Haar cascade detects faces in each frame.  
2. Face ROI is resized to **48×48** grayscale and classified with a **4-way** softmax.  
3. Temporal smoothing reduces label flicker in display mode.

## References

- Goodfellow et al., "Challenges in Representation Learning…" (FER), 2013.  
- FER-2013 Kaggle: `msambare/fer2013`.  
- Infant dataset: Mendeley Data [hy969mrx9p](https://data.mendeley.com/datasets/hy969mrx9p/1) (CC BY 4.0; IRB/consent per publisher metadata).
