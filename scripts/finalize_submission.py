"""
Finalize the project for submission (run ONCE, after you retrained on your real data).

    python scripts/finalize_submission.py --name "Your Name"

It
  * reads the exported model (model/gesture_model.joblib) and your data (data/landmarks.csv),
  * re-computes the test metrics on the same split the notebook used,
  * writes README.md and CONTRIBUTIONS.md with the real numbers,
  * fixes the outdated "synthetic data" wording in the notebook's text cells
    (code cells and results are untouched; a backup is saved as notebooks/*.ipynb.bak).

Close the notebook in Jupyter (and stop Jupyter) before running this, then reopen it afterwards.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.preprocess import RAW_COLUMNS, extract_features_batch  # noqa: E402

NB_PATH = ROOT / "notebooks" / "gesture_recognition.ipynb"
EMOJI = {"fist": "✊", "open_palm": "🖐️", "thumbs_up": "👍", "thumbs_down": "👎",
         "peace": "✌️", "point": "☝️", "ok": "👌", "rock": "🤘"}


def lines(text):
    return text.strip("\n").splitlines(keepends=True)


def patch_notebook(acc, f1, size_txt, strict_acc):
    if not NB_PATH.exists():
        print("! notebook not found, skipped"); return
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    bak = NB_PATH.with_suffix(".ipynb.bak")
    if not bak.exists():
        shutil.copy(NB_PATH, bak)

    intro = """
# ✋ Hand Gesture Recognition — Experiments & Training
**Route Academy · AI/ML Final Project**

**Goal:** recognise static hand gestures (✊ 🖐️ 👍 👎 ✌️ ☝️ 👌 🤘) from a webcam.

**Approach:** instead of feeding raw pixels to a CNN, we use **MediaPipe Hands** to get 21 landmarks per hand and train a classical ML classifier on *geometric features* built from those landmarks. This is light enough to run in real time on a CPU, doesn't care about the background or skin tone, and is easy to explain.

**Pipeline:** landmarks → normalise → feature engineering → compare models → tune the best → evaluate → export.

> **About the data.** The dataset (`data/landmarks.csv`) was recorded by me with a webcam using `scripts/collect_data.py`:
> %s (21 MediaPipe landmarks × x, y, z per frame), from **one person** in one room and lighting setup.
>
> **Limitation:** the train/test split is random and neighbouring frames of the same recording look alike,
> so the test scores below are optimistic. Accuracy with other people, lighting or camera distances will likely be lower.
> (If `data/landmarks.csv` is missing, the notebook falls back to a synthetic generator, `model/synthetic.py`; synthetic scores are not real-world results.)
""" % size_txt

    limits = """
### 6.2 Honest limitations
* The data comes from **one person in one session**, and the split is random, so these scores are optimistic.
* Gestures with similar finger layouts (e.g. *point*, *peace*, *rock*, *ok* vs. *open_palm*) are the most likely to be confused, especially when the hand is tilted.
* Only one hand and static poses. Dynamic gestures (swipe, pinch) would need sequences + LSTM/3D-CNN.
"""

    conclusion = """
## Conclusion
Landmarks + geometric features + an RBF-SVM give a fast, explainable gesture classifier that runs in real time
(final model: random-split test accuracy **%.1f%%**, macro-F1 **%.3f**; stricter chronological split **%.1f%%**, on my own recordings).
**Next steps:** record more people, lighting conditions and camera distances, evaluate on a separate recording session
instead of a random split, and optionally add dynamic gestures with an LSTM over landmark sequences.
""" % (acc * 100, f1, strict_acc * 100)

    done = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        src = "".join(cell["source"])
        if src.lstrip().startswith("# ✋"):
            cell["source"] = lines(intro); done.append("intro")
        elif "Honest limitations" in src:
            cell["source"] = lines(limits); done.append("6.2")
        elif src.lstrip().startswith("## Conclusion"):
            cell["source"] = lines(conclusion); done.append("conclusion")
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Notebook text cells updated:", ", ".join(done) or "none found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="your name for CONTRIBUTIONS.md")
    ap.add_argument("--force", action="store_true", help="continue even if the model was trained on synthetic data")
    args = ap.parse_args()

    bundle = joblib.load(ROOT / "model" / "gesture_model.joblib")
    source = bundle.get("data_source", "")
    print("Model trained on:", source)
    if "synthetic" in source and not args.force:
        sys.exit("The exported model was trained on SYNTHETIC data. Retrain the notebook on your real "
                 "data/landmarks.csv first (or use --force).")

    data_path = ROOT / "data" / "landmarks.csv"
    if not data_path.exists():
        data_path = ROOT / "data" / "synthetic_landmarks.csv"
    df = pd.read_csv(data_path)
    X = extract_features_batch(df[RAW_COLUMNS].values)
    y = df["label"].values
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pred = bundle["pipeline"].predict(X_test)
    acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
    rep = classification_report(y_test, pred, output_dict=True, zero_division=0)
    counts = df["label"].value_counts()
    n_rows, lo, hi = len(df), int(counts.min()), int(counts.max())
    size_txt = (f"{counts.size} gestures × {lo} samples = {n_rows} samples" if lo == hi
                else f"{counts.size} gestures, {lo}–{hi} samples each ({n_rows} samples in total)")

    # stricter check: per gesture, first 80% of the recording (file order) for training, last 20% for testing
    tr_idx, te_idx = [], []
    for lab in counts.index:
        idx = np.where(y == lab)[0]
        cut = int(len(idx) * 0.8)
        tr_idx += list(idx[:cut]); te_idx += list(idx[cut:])
    strict = clone(bundle["pipeline"]).fit(X[tr_idx], y[tr_idx])
    sp = strict.predict(X[te_idx])
    strict_acc, strict_f1 = accuracy_score(y[te_idx], sp), f1_score(y[te_idx], sp, average="macro")
    print(f"Stricter chronological split: accuracy {strict_acc:.4f} | macro-F1 {strict_f1:.4f}")
    print(f"Rows: {n_rows} | test accuracy {acc:.4f} | macro-F1 {f1:.4f}")
    saved = bundle.get("test_accuracy")
    if saved is not None and abs(saved - acc) > 0.005:
        print(f"! WARNING: accuracy saved by the notebook ({saved:.4f}) differs from the recomputed one ({acc:.4f}). "
              "Make sure data/landmarks.csv is the same file the notebook was last run on.")

    rows = "\n".join(
        f"| {EMOJI.get(c, '')} {c} | {rep[c]['precision']:.2f} | {rep[c]['recall']:.2f} | {rep[c]['f1-score']:.2f} |"
        for c in bundle["classes"])

    readme = f"""# ✋ Hand Gesture Recognition

Recognise static hand gestures from a webcam, a photo or an uploaded image, with a Streamlit interface.
Built for the **Route Academy AI/ML Final Project** (Computer Vision).

**Gestures (8):** ✊ fist · 🖐️ open palm · 👍 thumbs up · 👎 thumbs down · ✌️ peace · ☝️ point · 👌 ok · 🤘 rock

🔗 **Live demo:** _not deployed yet — add the Streamlit Community Cloud link here if you deploy it_

## How it works
1. **MediaPipe Hands** detects 21 landmarks on the hand.
2. Landmarks are translated to the wrist, scaled by hand size and turned into **91 features**
   (15 joint angles, fingertip distances, thumb–index pinch distance, hand orientation) — `model/preprocess.py`.
3. An **RBF-SVM** (chosen among 5 models by 5-fold cross-validation, tuned with grid search) predicts the gesture and
   returns class probabilities, shown as the confidence score.
4. In the live-webcam tab, predictions are smoothed with a majority vote over the last 7 frames.

Why landmarks instead of a CNN on raw pixels? It is fast on CPU, independent of background and skin tone, and easy to explain.

## Project structure
```
app.py                       Streamlit UI (live webcam, photo, upload)
model/
  preprocess.py              landmark normalisation + feature engineering
  predict.py                 model loading, MediaPipe wrapper, inference(), smoothing
  synthetic.py               synthetic landmark generator (fallback only)
  gesture_model.joblib       exported model
notebooks/
  gesture_recognition.ipynb  EDA, preprocessing, model comparison, tuning, evaluation, export
scripts/
  collect_data.py            record your own landmarks from the webcam
  extract_from_images.py     build landmarks.csv from an image dataset (e.g. HaGRID)
  split_real_data.py         separate real recordings from synthetic rows (helper)
  finalize_submission.py     fills README / notebook text with the final numbers (helper)
data/
  landmarks.csv              the recorded dataset
```

## Run locally
Use **Python 3.12** (MediaPipe 0.10.21 does not support Python 3.13).
```bash
git clone <your-repo-url>
cd <repo-folder>
py -3.12 -m venv .venv
.venv\\Scripts\\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
In the app, the **🎥 Live webcam** tab uses your camera directly through OpenCV (works locally only).
If the picture looks garbled, change *Camera backend*. **📸 Take a photo** and **🖼️ Upload** also work online.

### Re-train
```bash
python scripts/collect_data.py                              # record data (press 1-8, then q to save)
jupyter notebook notebooks/gesture_recognition.ipynb        # Run All -> overwrites model/gesture_model.joblib
```

## Dataset
Recorded by me with `scripts/collect_data.py`: **{size_txt}**
(21 MediaPipe landmarks with x, y, z per frame), from **one person**, one room, one camera, both hands, varied distance and tilt.
No public dataset is used. (HaGRID can be converted with `scripts/extract_from_images.py`.)

## Results
Held-out test set: 20% of the data, stratified random split.

| Metric | Value |
|---|---|
| Accuracy | **{acc:.1%}** |
| Macro-F1 | **{f1:.3f}** |
| Accuracy, stricter chronological split ¹ | **{strict_acc:.1%}** (macro-F1 {strict_f1:.3f}) |

| Gesture | Precision | Recall | F1 |
|---|---|---|---|
{rows}

¹ For each gesture, the first 80% of its recording is used for training and the last 20% for testing (no shuffling), so test frames come from a later part of the recording than the training frames.

⚠️ **These scores are optimistic.** The split is random and neighbouring frames of one recording are very similar, so
test samples resemble training samples. Performance with other people, lighting or camera distances will likely be lower.
A fairer test would use a separate recording session.

**Manual live test** (one try per gesture, same person/room): all 8 gestures were recognised correctly in the app,
with confidences of about 64% (☝️ point), 71% (✌️ peace), 77% (🖐️ open palm), 84% (👌 ok), 87% (👍), 88% (🤘), 89% (✊ and 👎).
☝️ point and ✌️ peace are the least confident.

## Limitations
* One person, one session, one camera.
* Static gestures and one hand only (dynamic gestures such as swipe/pinch would need an LSTM / 3D-CNN over sequences).
* Predictions are not guaranteed, and low-confidence results are flagged by the app (threshold slider in the sidebar).

## Deploy (optional)
Push to a public GitHub repo → [share.streamlit.io](https://share.streamlit.io) → main file `app.py`, **Python 3.12** in *Advanced settings*.
`packages.txt` installs the system libraries OpenCV needs. The OpenCV *Live webcam* tab cannot access a camera on the server;
use *Take a photo* online.

## Author
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")

    contrib = f"""# Team Contributions

This project was completed individually by **{args.name}**.

| Area | Work |
|---|---|
| Data | Recorded the dataset with the webcam (`scripts/collect_data.py`): {size_txt} |
| Notebook | EDA, preprocessing, feature engineering, model comparison, tuning, evaluation, export |
| Model code | `model/preprocess.py`, `model/predict.py` |
| App | Streamlit interface (`app.py`): live webcam, photo, upload, confidence display |
| Repo | README, requirements, GitHub submission |
"""
    (ROOT / "CONTRIBUTIONS.md").write_text(contrib, encoding="utf-8")
    print("Wrote README.md and CONTRIBUTIONS.md")

    patch_notebook(acc, f1, size_txt, strict_acc)


if __name__ == "__main__":
    main()
