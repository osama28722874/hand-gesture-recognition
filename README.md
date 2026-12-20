# ✋ Hand Gesture Recognition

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
git clone https://github.com/osama28722874/hand-gesture-recognition.git
cd hand-gesture-recognition
py -3.12 -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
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
Recorded by me with `scripts/collect_data.py`: **8 gestures, 300–600 samples each (2700 samples in total)**
(21 MediaPipe landmarks with x, y, z per frame), from **one person**, one room, one camera, both hands, varied distance and tilt.
No public dataset is used. (HaGRID can be converted with `scripts/extract_from_images.py`.)

## Results
Held-out test set: 20% of the data, stratified random split.

| Metric | Value |
|---|---|
| Accuracy | **100.0%** |
| Macro-F1 | **1.000** |
| Accuracy, stricter chronological split ¹ | **100.0%** (macro-F1 1.000) |

| Gesture | Precision | Recall | F1 |
|---|---|---|---|
| ✊ fist | 1.00 | 1.00 | 1.00 |
| 👌 ok | 1.00 | 1.00 | 1.00 |
| 🖐️ open_palm | 1.00 | 1.00 | 1.00 |
| ✌️ peace | 1.00 | 1.00 | 1.00 |
| ☝️ point | 1.00 | 1.00 | 1.00 |
| 🤘 rock | 1.00 | 1.00 | 1.00 |
| 👎 thumbs_down | 1.00 | 1.00 | 1.00 |
| 👍 thumbs_up | 1.00 | 1.00 | 1.00 |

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
