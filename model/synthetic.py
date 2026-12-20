"""
Synthetic landmark generator.

Why this exists: HaGRID / jester are huge image datasets that cannot be bundled in
a repo. This module builds a simple parametric 3-D hand skeleton (same 21-point
layout as MediaPipe) and randomises finger curl, spread, hand shape, rotation,
mirroring and jitter. It lets the whole pipeline run end-to-end out of the box.

For a REAL model, collect your own landmarks with `scripts/collect_data.py` or
extract them from HaGRID with `scripts/extract_from_images.py`; both write
`data/landmarks.csv` in the same format, and the notebook will use it automatically.
"""
import numpy as np
import pandas as pd

from .preprocess import RAW_COLUMNS

GESTURES = ["fist", "open_palm", "thumbs_up", "thumbs_down", "peace", "point", "ok", "rock"]

# thumb, index, middle, ring, pinky  (1 = extended, 0 = curled)
_POSES = {
    "fist":        (0, 0, 0, 0, 0),
    "open_palm":   (1, 1, 1, 1, 1),
    "thumbs_up":   (1, 0, 0, 0, 0),
    "thumbs_down": (1, 0, 0, 0, 0),  # same pose as thumbs_up, rotated ~180 degrees
    "peace":       (0, 1, 1, 0, 0),
    "point":       (0, 1, 0, 0, 0),
    "ok":          (0, 0, 1, 1, 1),  # index handled separately (touches thumb)
    "rock":        (0, 1, 0, 0, 1),
}

# palm layout (wrist at origin, palm length ~1, y points "up" the fingers)
_MCP = [(0.22, 0.95), (0.04, 1.00), (-0.14, 0.95), (-0.30, 0.85)]   # index..pinky
_LEN = [(0.45, 0.28, 0.22), (0.50, 0.30, 0.23), (0.45, 0.28, 0.22), (0.35, 0.20, 0.20)]
_SPREAD_REST = [6, 0, -6, -14]
_SPREAD_WIDE = [14, 2, -9, -24]
_THUMB_CMC = np.array([0.25, 0.20, 0.0])
_THUMB_LEN = (0.30, 0.30, 0.25)


def _finger(base, lengths, spread_deg, curls_deg):
    pts, p, phi, psi = [], np.array([base[0], base[1], 0.0]), 0.0, np.deg2rad(spread_deg)
    for length, c in zip(lengths, curls_deg):
        phi += np.deg2rad(c)
        d = np.array([np.sin(psi) * np.cos(phi), np.cos(psi) * np.cos(phi), -np.sin(phi)])
        p = p + length * d
        pts.append(p.copy())
    return pts


def _thumb(out_deg, bends_deg, lengths):
    pts, p, ang = [], _THUMB_CMC.copy(), np.deg2rad(out_deg)
    for length, b in zip(lengths, bends_deg):
        ang += np.deg2rad(b)
        p = p + length * np.array([np.sin(ang), np.cos(ang), -0.05])
        pts.append(p.copy())
    return pts


def _rotation(pitch, yaw, roll):
    cx, sx, cy, sy, cz, sz = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def generate_hand(gesture: str, rng: np.random.Generator) -> np.ndarray:
    """Return one (21, 3) landmark array in MediaPipe-style image coordinates."""
    thumb_ext, *fingers = _POSES[gesture]
    wide = gesture in ("open_palm", "peace") and rng.random() < 0.8
    spread = _SPREAD_WIDE if wide else _SPREAD_REST
    if gesture == "peace":
        spread = [16, -6, -10, -22]
    size_jit = rng.uniform(0.9, 1.1, size=4)

    pts = np.zeros((21, 3))
    index_tip = None

    for i in range(4):
        extended = bool(fingers[i])
        if gesture == "ok" and i == 0:
            k = rng.uniform(0.55, 0.75)
            curls = [45 * k + rng.normal(0, 6), 55 * k + rng.normal(0, 6), 35 * k + rng.normal(0, 6)]
        elif extended:
            curls = list(rng.normal(0, 7, size=3))
            curls[0] += rng.uniform(0, 8)
        else:
            k = rng.uniform(0.65, 1.1)
            curls = [75 * k + rng.normal(0, 10), 80 * k + rng.normal(0, 10), 55 * k + rng.normal(0, 10)]
        lengths = np.array(_LEN[i]) * size_jit[i]
        sp = spread[i] + rng.normal(0, 3)
        chain = _finger(_MCP[i], lengths, sp, curls)
        base_id = 5 + 4 * i
        pts[base_id] = [_MCP[i][0], _MCP[i][1], 0.0]
        for j, p in enumerate(chain):
            pts[base_id + 1 + j] = p
        if i == 0:
            index_tip = chain[-1]

    pts[1] = _THUMB_CMC
    if gesture == "ok":
        tip = index_tip + rng.normal(0, 0.02, size=3)
        for j, t in enumerate((0.40, 0.75), start=2):
            pts[j] = _THUMB_CMC + (tip - _THUMB_CMC) * t + np.array([0.06, 0.0, -0.04])
        pts[4] = tip
    else:
        if gesture in ("thumbs_up", "thumbs_down"):
            out, bends = rng.normal(5, 6), [0, rng.normal(0, 4), rng.normal(3, 4)]
        elif thumb_ext or (gesture == "rock" and rng.random() < 0.4):
            out, bends = rng.normal(42, 8), [0, rng.normal(0, 5), rng.normal(0, 5)]
        else:
            out, bends = rng.normal(-55, 8), [0, rng.normal(-10, 5), rng.normal(-15, 6)]
        for j, p in enumerate(_thumb(out, bends, _THUMB_LEN), start=2):
            pts[j] = p

    # hand-level variation: width, 3-D rotation, mirroring, noise
    pts[:, 0] *= rng.uniform(0.9, 1.12)
    roll = rng.normal(0, 14)
    if gesture == "thumbs_down":
        roll += 180 + rng.normal(0, 10)
    rot = _rotation(np.deg2rad(rng.normal(0, 12)), np.deg2rad(rng.normal(0, 15)), np.deg2rad(roll))
    pts = pts @ rot.T
    if rng.random() < 0.5:  # left hand / mirrored webcam
        pts[:, 0] *= -1
    pts += rng.normal(0, rng.uniform(0.008, 0.035), size=pts.shape)

    s = rng.uniform(0.15, 0.4)
    cx, cy = rng.uniform(0.3, 0.7, size=2)
    out_pts = np.empty_like(pts)
    out_pts[:, 0] = cx + s * pts[:, 0]
    out_pts[:, 1] = cy - s * pts[:, 1]   # image y grows downward
    out_pts[:, 2] = s * pts[:, 2]
    return out_pts


def generate_dataset(n_per_class: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for g in GESTURES:
        for _ in range(n_per_class):
            rows.append(generate_hand(g, rng).flatten())
            labels.append(g)
    df = pd.DataFrame(np.round(rows, 5), columns=RAW_COLUMNS)
    df.insert(0, "label", labels)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
