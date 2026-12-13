"""Evaluate a trained checkpoint on one split (default: test). Requires PyTorch.

Uses the dump rule from configs/image_config.yaml. Others images are included as inputs,
so the referral rate on true Others cases is measured, not hidden.

  python train/evaluate.py --manifest data/manifest.csv --checkpoint checkpoints/best.pt --split test --out results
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
from step5_decision.decision import TUNED_THRESHOLDS, decide, load_thresholds  # noqa: E402
from train.dataset import ChestXrayDataset  # noqa: E402
from train.metrics import report  # noqa: E402


@torch.no_grad()
def run_split(manifest: pd.DataFrame, checkpoint: str, split: str, thresholds: dict,
              device: torch.device, batch: int = 64, workers: int = 0,
              image_size: int = 224, clahe_clip: float = 2.0) -> pd.DataFrame:
    ckpt = torch.load(checkpoint, map_location=device)
    if ckpt["num_classes"] != 3:
        raise ValueError("evaluate.py supports dump-mode checkpoints (3 trained classes).")
    model = ImageBranch(num_classes=3, emb_dim=ckpt["emb_dim"], **ckpt["encoder_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds = ChestXrayDataset(manifest, split, keep_classes=(0, 1, 2, 3),
                          image_size=image_size, clahe_clip=clahe_clip)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)

    probs = []
    for x, _ in loader:
        _, logits = model(x.to(device))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(probs)

    decisions, reasons = [], []
    for p in probs:
        d, r = decide(p, 0.0, thresholds)  # OOD check is off until it is implemented
        decisions.append(d)
        reasons.append(r)

    out = ds.df[["path", "dataset", "label"]].copy()
    out["decision"] = decisions
    out["reason"] = reasons
    for i, name in enumerate(["p_healthy", "p_copd", "p_pneumonia"]):
        out[name] = probs[:, i]
    return out


def summarise(preds: pd.DataFrame) -> dict:
    overall = report(preds["label"].to_numpy(), preds["decision"].to_numpy())
    per_dataset = {
        name: report(g["label"].to_numpy(), g["decision"].to_numpy())
        for name, g in preds.groupby("dataset")
    }
    return {"n_images": int(len(preds)), "overall": overall, "per_dataset": per_dataset}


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
    ap.add_argument("--thresholds", default=str(TUNED_THRESHOLDS),
                    help="tuned threshold JSON (from the validation split); 'config' uses the yaml placeholders")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    cfg = yaml.safe_load(Path(args.config).read_text())
    manifest = pd.read_csv(args.manifest)
    thresholds, source = load_thresholds(cfg["thresholds"],
                                         None if args.thresholds == "config" else args.thresholds)
    print(f"thresholds {thresholds['class']} (Healthy, COPD, Pneumonia) from {source}")

    preds = run_split(manifest, args.checkpoint, args.split, thresholds, device,
                      batch=args.batch, workers=args.workers, image_size=cfg["image"]["size"],
                      clahe_clip=cfg["image"]["clahe_clip"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / f"predictions_{args.split}.csv", index=False)
    summary = summarise(preds)
    summary["thresholds_used"] = thresholds          # so every summary says which rule produced it
    summary["thresholds_source"] = source
    with open(out / f"summary_{args.split}.json", "w") as f:
        json.dump(summary, f, indent=2)

    o = summary["overall"]
    print(f"{args.split} split: {summary['n_images']} images")
    print(f"macro-F1 (disease classes): {o['macro_f1_disease']:.4f}")
    print(f"referral rate (Others):     {o['referral_rate']:.4f}")
    print(f"accuracy on kept cases:     {o['accuracy_on_kept']:.4f}")
    print("per class (sensitivity / specificity / support):")
    names = ["Healthy", "COPD", "Pneumonia", "Others"]
    for c, v in o["per_class"].items():
        print(f"  {names[int(c)]:<10} {v['sensitivity']:.3f} / {v['specificity']:.3f} / {v['support']}")
    print(f"Saved predictions and summary to {out}/")


if __name__ == "__main__":
    main()
