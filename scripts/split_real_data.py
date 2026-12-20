"""
Fix a data/landmarks.csv that mixes synthetic rows (at the start) with your own recordings
(appended at the end by collect_data.py).

Usage (from the project folder):
    python scripts/split_real_data.py            # assumes the first 12000 rows are synthetic
    python scripts/split_real_data.py 12000      # or give the number of synthetic rows

What it does:
  1. prints the total rows and rows per gesture in the synthetic part and in the real part,
  2. saves a backup copy:  data/landmarks_mixed_backup.csv
  3. rewrites data/landmarks.csv with ONLY the real rows.
Check step 1 before you retrain: the real part should have about 300 rows per gesture.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "landmarks.csv"
BACKUP = ROOT / "data" / "landmarks_mixed_backup.csv"


def main():
    n_synth = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    df = pd.read_csv(PATH)
    print(f"Total rows in landmarks.csv: {len(df)}")
    if len(df) <= n_synth:
        print(f"Only {len(df)} rows (<= {n_synth}): nothing to split. "
              "Either the file has no real recordings, or it already contains only real data.")
        return

    synth, real = df.iloc[:n_synth], df.iloc[n_synth:]
    print(f"\nFirst {n_synth} rows (assumed synthetic):\n{synth['label'].value_counts().sort_index().to_string()}")
    print(f"\nRemaining {len(real)} rows (your recordings):\n{real['label'].value_counts().sort_index().to_string()}")

    df.to_csv(BACKUP, index=False)
    real.reset_index(drop=True).to_csv(PATH, index=False)
    print(f"\nBackup saved -> {BACKUP.name}")
    print(f"landmarks.csv now has {len(real)} real rows.")


if __name__ == "__main__":
    main()
