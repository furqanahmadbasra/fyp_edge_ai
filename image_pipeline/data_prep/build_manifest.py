"""Build data/manifest.csv from the downloaded datasets.

Example:
  python data_prep/build_manifest.py \
    --chestxray14_csv /data/chestxray14/Data_Entry_2017_v2020.csv \
    --chestxray14_images /data/chestxray14/images \
    --kermany_root /data/kermany \
    --tbx11k_root /data/tbx11k
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import CLASS_NAMES  # noqa: E402
from data_prep.manifest import (  # noqa: E402
    assign_patient_splits,
    chestxray14_manifest,
    kermany_manifest,
    tbx11k_manifest,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chestxray14_csv")
    ap.add_argument("--chestxray14_images")
    ap.add_argument("--kermany_root")
    ap.add_argument("--tbx11k_root")
    ap.add_argument("--conflict_policy", default="drop", choices=["drop", "copd", "pneumonia"])
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/manifest.csv")
    args = ap.parse_args()

    frames = []
    if args.chestxray14_csv:
        frames.append(chestxray14_manifest(args.chestxray14_csv, args.chestxray14_images,
                                           args.conflict_policy))
    if args.kermany_root:
        frames.append(kermany_manifest(args.kermany_root).assign(_n=lambda d: d['path'].map(lambda q: q.split('/')[-1])).drop_duplicates('_n').drop(columns='_n'))
    if args.tbx11k_root:
        frames.append(tbx11k_manifest(args.tbx11k_root))
    if not frames:
        raise SystemExit("No dataset given.")

    df = pd.concat(frames, ignore_index=True)
    df = assign_patient_splits(df, n_splits=args.n_splits, seed=args.seed)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    df["class"] = df["label"].map(lambda i: CLASS_NAMES[i])
    print(f"Wrote {len(df)} rows to {args.out}")
    print(df.groupby(["dataset", "split", "class"]).size().to_string())


if __name__ == "__main__":
    main()
