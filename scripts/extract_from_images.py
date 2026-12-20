"""
Turn an image dataset (e.g. HaGRID) into a landmarks CSV.

Expected layout: one folder per class
    dataset/
        peace/ img1.jpg ...
        fist/  ...

Usage:
    python scripts/extract_from_images.py --root path/to/dataset --per-class 1500 \
        --map like=thumbs_up palm=open_palm one=point ok=ok rock=rock peace=peace fist=fist dislike=thumbs_down

`--map` renames dataset folders to the project's gesture names (HaGRID uses names like `like`, `palm`).
Folders that are not mapped are skipped.
"""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.predict import HandDetector      # noqa: E402
from model.preprocess import RAW_COLUMNS    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--map", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "data" / "landmarks.csv"))
    args = ap.parse_args()

    mapping = dict(m.split("=") for m in args.map)
    detector = HandDetector(static_image_mode=True)
    rows = []

    for folder in sorted(Path(args.root).iterdir()):
        if not folder.is_dir():
            continue
        label = mapping.get(folder.name, folder.name if not mapping else None)
        if label is None:
            continue
        kept = 0
        for img_path in sorted(folder.glob("*")):
            if kept >= args.per_class:
                break
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            _, lm = detector.find_hand(img, draw=False)
            if lm is not None:
                rows.append([label, *lm.flatten()])
                kept += 1
        print(f"{folder.name} -> {label}: {kept} hands found")

    pd.DataFrame(rows, columns=["label", *RAW_COLUMNS]).to_csv(args.out, index=False)
    print(f"Saved {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
