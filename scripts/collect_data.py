"""
Record your own landmark data from the webcam.

Usage:
    python scripts/collect_data.py

Controls (click on the window first so it has keyboard focus):
    1-8     -> START recording that gesture automatically (press the same key again to pause)
    space/0 -> stop recording
    q       -> quit and write data/landmarks.csv   (closing with the X saves NOTHING)

Key mapping (see model.synthetic.GESTURES):
    1 fist | 2 open_palm | 3 thumbs_up | 4 thumbs_down | 5 peace | 6 point | 7 ok | 8 rock

How to use it: press a number, then slowly move/rotate/tilt your hand (and switch hands)
while it records. It stops by itself at TARGET samples for that gesture.
Samples are only saved on frames where a hand is detected.
"""
import sys
from pathlib import Path

import cv2
# Windows: import MediaPipe BEFORE pandas/scikit-learn, otherwise its DLL may fail to load.
import mediapipe  # noqa: F401
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.predict import HandDetector          # noqa: E402
from model.preprocess import RAW_COLUMNS        # noqa: E402
from model.synthetic import GESTURES            # noqa: E402

OUT = ROOT / "data" / "landmarks.csv"
TARGET = 300        # samples per gesture per session
EVERY_N_FRAMES = 3  # save every 3rd frame so samples aren't near-duplicates


def main():
    detector = HandDetector(static_image_mode=False)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    rows = []
    counts = {g: 0 for g in GESTURES}
    recording = None
    frame_i = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame, lm = detector.find_hand(frame)
        frame_i += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key <= ord("0") + len(GESTURES):
            g = GESTURES[key - ord("1")]
            recording = None if recording == g else g
        elif key in (ord(" "), ord("0")):
            recording = None

        if recording and lm is not None and frame_i % EVERY_N_FRAMES == 0:
            rows.append([recording, *lm.flatten()])
            counts[recording] += 1
            if counts[recording] >= TARGET:
                recording = None

        cv2.putText(frame, " ".join(f"{i+1}:{counts[g]}" for i, g in enumerate(GESTURES)),
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if recording:
            msg = f"REC {recording} ({counts[recording]}/{TARGET})" + ("" if lm is not None else "  - no hand!")
            cv2.putText(frame, msg, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "not recording - press 1-8", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("collect_data (q to quit)", frame)

    cap.release()
    cv2.destroyAllWindows()
    if rows:
        df = pd.DataFrame(rows, columns=["label", *RAW_COLUMNS])
        if OUT.exists():
            df = pd.concat([pd.read_csv(OUT), df], ignore_index=True)
        df.to_csv(OUT, index=False)
        print(f"Saved {len(df)} rows -> {OUT}")
        print(df["label"].value_counts().to_string())
    else:
        print("Nothing recorded, nothing saved.")


if __name__ == "__main__":
    main()
