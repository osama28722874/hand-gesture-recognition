"""
Inference helpers: load the exported model, find a hand in an image with MediaPipe,
and classify the gesture.

Main entry point used by the app:
    inference(landmarks)  -> {"label", "confidence", "probabilities"}
"""
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path

try:  # keep MediaPipe loading before scikit-learn (see note in app.py)
    import mediapipe  # noqa: F401
except ImportError:
    pass

import joblib
import numpy as np

from .preprocess import extract_features

MODEL_PATH = Path(__file__).with_name("gesture_model.joblib")

GESTURE_EMOJI = {
    "fist": "✊", "open_palm": "🖐️", "thumbs_up": "👍", "thumbs_down": "👎",
    "peace": "✌️", "point": "☝️", "ok": "👌", "rock": "🤘",
}


@lru_cache(maxsize=1)
def load_model():
    """Load the exported pipeline once and cache it."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} not found. Run notebooks/gesture_recognition.ipynb to train and export it."
        )
    return joblib.load(MODEL_PATH)


def inference(landmarks) -> dict:
    """Classify one hand. `landmarks` is anything reshapeable to (21, 3)."""
    bundle = load_model()
    features = extract_features(landmarks).reshape(1, -1)
    proba = bundle["pipeline"].predict_proba(features)[0]
    classes = list(bundle["classes"])
    best = int(np.argmax(proba))
    return {
        "label": classes[best],
        "confidence": float(proba[best]),
        "probabilities": {c: float(p) for c, p in zip(classes, proba)},
    }


class HandDetector:
    """Thin wrapper around MediaPipe Hands (imported lazily so the module loads without it)."""

    def __init__(self, static_image_mode=True, min_detection_confidence=0.6, min_tracking_confidence=0.5):
        import mediapipe as mp

        self._mp_hands = mp.solutions.hands
        self._drawing = mp.solutions.drawing_utils
        self._styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def find_hand(self, bgr_image, draw=True):
        """Return (annotated_image, landmarks or None). Landmarks are a (21, 3) array."""
        import cv2

        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
        if not results.multi_hand_landmarks:
            return bgr_image, None
        hand = results.multi_hand_landmarks[0]
        if draw:
            self._drawing.draw_landmarks(
                bgr_image, hand, self._mp_hands.HAND_CONNECTIONS,
                self._styles.get_default_hand_landmarks_style(),
                self._styles.get_default_hand_connections_style(),
            )
        pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark])
        return bgr_image, pts

    def close(self):
        self._hands.close()


def predict_image(bgr_image, detector: HandDetector):
    """Detect a hand and classify it. Returns (annotated_image, result or None)."""
    annotated, landmarks = detector.find_hand(bgr_image.copy())
    if landmarks is None:
        return annotated, None
    return annotated, inference(landmarks)


class GestureSmoother:
    """Majority vote over the last N frames so the label doesn't flicker in live video."""

    def __init__(self, window=7):
        self.history = deque(maxlen=window)

    def update(self, label):
        self.history.append(label)
        return Counter(self.history).most_common(1)[0][0] if self.history else None

    def reset(self):
        self.history.clear()
