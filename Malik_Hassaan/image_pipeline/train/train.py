"""Train the encoder. Requires PyTorch.

Dump mode trains 3 classes (Healthy, COPD, Pneumonia). Others is handled by the decision rule.

    python train/train.py --manifest data/manifest.csv --epochs 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step4_encoder.model import ImageBranch  # noqa: E402
from train.dataset import ChestXrayDataset  # noqa: E402


def encoder_kwargs_from(cfg: dict) -> dict:
    enc, img = cfg["encoder"], cfg["image"]
    return dict(img_size=img["size"], patch=enc["patch"], in_chans=img["in_chans"],
                dim=enc["dim"], depth=enc["depth"], heads=enc["heads"],
                mlp_ratio=enc["mlp_ratio"], act_bits=enc["act_bits"])


def train(manifest: pd.DataFrame, cfg: dict, epochs: int, batch: int, lr: float,
          out_path: str, device: str = "cpu") -> float:
    keep = (0, 1, 2) if cfg["others_mode"] == "dump" else (0, 1, 2, 3)
    img = cfg["image"]
    train_ds = ChestXrayDataset(manifest, "train", keep, img["size"], img["clahe_clip"])
    val_ds = ChestXrayDataset(manifest, "val", keep, img["size"], img["clahe_clip"])
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Train or val split is empty. Check the manifest.")

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch)

    kwargs = encoder_kwargs_from(cfg)
    model = ImageBranch(num_classes=len(keep), emb_dim=cfg["encoder"]["emb_dim"],
                        **kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            _, logits = model(x.to(device))
            loss = loss_fn(logits, y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        preds, truths = [], []
        with torch.no_grad():
            for x, y in val_loader:
                _, logits = model(x.to(device))
                preds.append(logits.argmax(1).cpu().numpy())
                truths.append(y.numpy())
        y_val, p_val = np.concatenate(truths), np.concatenate(preds)
        macro_f1 = f1_score(y_val, p_val, average="macro", zero_division=0)
        print(f"epoch {epoch}: loss {loss.item():.4f}  val macro-F1 {macro_f1:.4f}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "state_dict": model.state_dict(),
                "encoder_kwargs": kwargs,
                "num_classes": len(keep),
                "emb_dim": cfg["encoder"]["emb_dim"],
            }, out_path)
    return best_f1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--config", default=str(ROOT / "configs" / "image_config.yaml"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="checkpoints/image_best.pt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    manifest = pd.read_csv(args.manifest)
    best = train(manifest, cfg, args.epochs, args.batch, args.lr, args.out, args.device)
    print(f"Best val macro-F1: {best:.4f}. Saved to {args.out}")


if __name__ == "__main__":
    main()
