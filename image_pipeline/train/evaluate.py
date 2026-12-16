"""Evaluate a four-class checkpoint on one split (default: test). Requires PyTorch.

Decision = the class with the highest probability. Others is a real class, so it is
predicted like any other. Every image in the split is used, with its natural class mix.

  python -m train.evaluate --manifest data/manifest.csv --checkpoint checkpoints/best.pt --split test --out results
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step4_encoder.model import ImageBranch  # noqa: E402
from train.ckpt import load_model  # noqa: E402
from train.dataset import ChestXrayDataset  # noqa: E402
from train.metrics import report  # noqa: E402

NAMES = ["Healthy", "COPD", "Pneumonia", "Others"]
PROB_COLS = ["p_healthy", "p_copd", "p_pneumonia", "p_others"]


@torch.no_grad()
def run_split(manifest: pd.DataFrame, checkpoint: str, split: str, device: torch.device,
              batch: int = 64, workers: int = 0, image_size: int = 224,
              clahe_clip: float = 2.0) -> pd.DataFrame:
    model, ckpt = load_model(checkpoint, device)
    if ckpt["num_classes"] != 4:
        raise ValueError("evaluate.py expects a four-class checkpoint from this version of train.py.")

    ds = ChestXrayDataset(manifest, split, keep_classes=(0, 1, 2, 3),
                          image_size=image_size, clahe_clip=clahe_clip)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)

    probs = []
    for x, _ in loader:
        _, logits = model(x.to(device))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(probs)

    out = ds.df[["path", "dataset", "label"]].copy()
    out["decision"] = probs.argmax(axis=1)
    out["confidence"] = probs.max(axis=1)
    for i, name in enumerate(PROB_COLS):
        out[name] = probs[:, i]
    return out


@torch.no_grad()
def run_split_multi(manifest: pd.DataFrame, checkpoints: dict, split: str, device: torch.device,
                    batch: int = 64, workers: int = 0, image_size: int = 224,
                    clahe_clip: float = 2.0) -> dict:
    """Evaluate several checkpoints (e.g. teacher and student) reading every image only once.

    checkpoints: {"name": "path/to/best.pt"}. Returns {"name": predictions DataFrame}.
    """
    models = {}
    for name, path in checkpoints.items():
        model, ckpt = load_model(path, device)
        if ckpt["num_classes"] != 4:
            raise ValueError(f"{name}: expected a four-class checkpoint.")
        models[name] = model
    ds = ChestXrayDataset(manifest, split, keep_classes=(0, 1, 2, 3),
                          image_size=image_size, clahe_clip=clahe_clip)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    probs = {name: [] for name in models}
    for x, _ in loader:
        x = x.to(device)
        for name, model in models.items():
            _, logits = model(x)
            probs[name].append(torch.softmax(logits, dim=1).cpu().numpy())
    outs = {}
    for name in models:
        p = np.concatenate(probs[name])
        out = ds.df[["path", "dataset", "label"]].copy()
        out["decision"] = p.argmax(axis=1)
        out["confidence"] = p.max(axis=1)
        for i, col in enumerate(PROB_COLS):
            out[col] = p[:, i]
        outs[name] = out
    return outs


def summarise(preds: pd.DataFrame) -> dict:
    def rep(g):
        return report(g["label"].to_numpy(), g["decision"].to_numpy(), g[PROB_COLS].to_numpy())
    return {"n_images": int(len(preds)), "overall": rep(preds),
            "per_dataset": {name: rep(g) for name, g in preds.groupby("dataset")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "image_config.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    cfg = yaml.safe_load(Path(args.config).read_text())
    manifest = pd.read_csv(args.manifest)

    preds = run_split(manifest, args.checkpoint, args.split, device, batch=args.batch,
                      workers=args.workers, image_size=cfg["image"]["size"],
                      clahe_clip=cfg["image"]["clahe_clip"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / f"predictions_{args.split}.csv", index=False)
    summary = summarise(preds)
    (out / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2, default=float))

    print(f"{args.split} split: {summary['n_images']} images")
    print(f"macro-F1 (4 classes):   {summary['overall']['macro_f1_4class']:.4f}")
    print(f"macro-F1 (3 disease classes, Others excluded): {summary['overall']['macro_f1_disease']:.4f}")
    print("per class (sensitivity / specificity / support):")
    for c, v in summary["overall"]["per_class"].items():
        print(f"  {NAMES[int(c)]:<10} {v['sensitivity']:.3f} / {v['specificity']:.3f} / {v['support']}")
    print(f"Saved predictions and summary to {out}/")


if __name__ == "__main__":
    main()
