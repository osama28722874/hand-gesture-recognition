"""
Preprocessing for hand-gesture recognition.

MediaPipe gives us 21 landmarks per hand (x, y, z). Raw coordinates depend on
where the hand is in the frame and how big it looks, so before classifying we:

  1. translate everything so the wrist is the origin,
  2. scale by the wrist -> middle-finger-MCP distance (a proxy for hand size),
  3. build a few geometric features on top (joint angles, fingertip distances...).

The same function is used in the notebook (training) and in the app (inference),
so there is no train/serve mismatch.
"""
import numpy as np

NUM_LANDMARKS = 21

WRIST = 0
FINGERTIPS = [4, 8, 12, 16, 20]

# (a, b, c) -> angle at joint b between segments b->a and b->c
JOINT_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),          # thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),          # index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),    # middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16),  # ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20),  # pinky
]

# 21 landmarks -> 63 flat columns used when saving raw data to CSV
RAW_COLUMNS = [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in "xyz"]


def normalize_landmarks(landmarks) -> np.ndarray:
    """Return a (21, 3) array centred on the wrist and scaled by hand size."""
    pts = np.asarray(landmarks, dtype=float).reshape(NUM_LANDMARKS, 3)
    pts = pts - pts[WRIST]
    scale = np.linalg.norm(pts[9, :2])
    if scale < 1e-6:  # degenerate detection, avoid division by zero
        scale = 1.0
    return pts / scale


def _angle(a, b, c) -> float:
    v1, v2 = a - b, c - b
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-9:
        return 0.0
    return float(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)))


def extract_features(landmarks) -> np.ndarray:
    """Turn one hand (21x3 landmarks) into a 91-dimensional feature vector."""
    pts = normalize_landmarks(landmarks)

    coords = pts.flatten()                                              # 63
    angles = [_angle(pts[a], pts[b], pts[c]) for a, b, c in JOINT_TRIPLETS]  # 15
    tip_to_wrist = [np.linalg.norm(pts[t]) for t in FINGERTIPS]         # 5
    palm_centre = pts[[0, 5, 9, 13, 17]].mean(axis=0)
    tip_to_palm = [np.linalg.norm(pts[t] - palm_centre) for t in FINGERTIPS]  # 5
    pinch = [np.linalg.norm(pts[4] - pts[8])]                           # 1
    direction = pts[9, :2] / (np.linalg.norm(pts[9, :2]) + 1e-9)        # 2 (hand orientation)

    return np.concatenate([coords, angles, tip_to_wrist, tip_to_palm, pinch, direction])


def extract_features_batch(raw: np.ndarray) -> np.ndarray:
    """raw: (n, 63) array of landmarks -> (n, 91) feature matrix."""
    return np.vstack([extract_features(row) for row in raw])


def feature_names() -> list:
    names = [f"{c}_norm" for c in RAW_COLUMNS]
    names += [f"angle_{a}-{b}-{c}" for a, b, c in JOINT_TRIPLETS]
    names += [f"tip{t}_to_wrist" for t in FINGERTIPS]
    names += [f"tip{t}_to_palm" for t in FINGERTIPS]
    names += ["thumb_index_pinch", "dir_x", "dir_y"]
    return names
