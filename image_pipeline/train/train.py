"""Train the image encoder. Requires PyTorch.

Dump mode trains Healthy, COPD, Pneumonia. Others comes from the decision rule.
Features:
  - class-weighted loss (rare COPD is not ignored)
  - mixed precision on GPU
  - last.pt saved every epoch; re-running with the same --out_dir resumes
  - best.pt saved when validation macro-F1 improves
  - checkpoints written atomically, so a crash mid-save cannot corrupt them

  python train/train.py --manifest data/manifest.csv --epochs 10 --batch 64 --workers 4 --out_dir checkpoints
"""
from __future__ import annotations

import argparse
import os
import sys
import time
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
from train.weights import compute_class_weights  # noqa: E402


def encoder_kwargs_from(cfg: dict) -> dict:
    enc, img = cfg["encoder"], cfg["image"]
    return dict(img_size=img["size"], patch=enc["patch"], in_chans=img["in_chans"],
                dim=enc["dim"], depth=enc["depth"], heads=enc["heads"],
                mlp_ratio=enc["mlp_ratio"], act_bits=enc["act_bits"])


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(manifest: pd.DataFrame, cfg: dict, epochs: int, batch: int, lr: float,
          out_dir: str, device: torch.device, workers: int = 0) -> float:
    if cfg["others_mode"] != "dump":
        raise ValueError("train.py currently supports dump mode only.")
    keep = (0, 1, 2)
    img = cfg["image"]
    train_ds = ChestXrayDataset(manifest, "train", keep, img["size"], img["clahe_clip"])
    val_ds = ChestXrayDataset(manifest, "val", keep, img["size"], img["clahe_clip"])
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Train or val split is empty. Check the manifest.")

    weights = compute_class_weights(train_ds.df["label"].to_numpy(), len(keep))
    print("Class weights (Healthy, COPD, Pneumonia):", np.round(weights, 3).tolist())

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers,
                              pin_memory=pin, persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch, num_workers=workers, pin_memory=pin)

    kwargs = encoder_kwargs_from(cfg)
    model = ImageBranch(num_classes=len(keep), emb_dim=cfg["encoder"]["emb_dim"], **kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"

    start_epoch, best_f1 = 1, -1.0
    if last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt["best_f1"]
        print(f"Resuming from {last_path} (last finished epoch: {ckpt['epoch']})")
    if start_epoch > epochs:
        print("Already trained to the requested number of epochs.")
        return best_f1

    meta = {"encoder_kwargs": kwargs, "num_classes": len(keep),
            "emb_dim": cfg["encoder"]["emb_dim"], "class_weights": weights.tolist()}

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=pin), y.to(device, non_blocking=pin)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                _, logits = model(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            n_seen += len(y)

        model.eval()
        preds, truths = [], []
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=use_amp):
            for x, y in val_loader:
                _, logits = model(x.to(device, non_blocking=pin))
                preds.append(logits.argmax(1).cpu().numpy())
                truths.append(y.numpy())
        val_f1 = f1_score(np.concatenate(truths), np.concatenate(preds),
                          average="macro", zero_division=0)
        print(f"epoch {epoch}/{epochs}  train loss {loss_sum / n_seen:.4f}  "
              f"val macro-F1 {val_f1:.4f}  time {time.time() - t0:.0f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            _atomic_save({"state_dict": model.state_dict(), "epoch": epoch, "best_f1": best_f1, **meta},
                         best_path)
        _atomic_save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                      "scaler": scaler.state_dict(), "epoch": epoch, "best_f1": best_f1, **meta},
                     last_path)
    return best_f1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--config", default=str(ROOT / "configs" / "image_config.yaml"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("Device:", device)

    cfg = yaml.safe_load(Path(args.config).read_text())
    manifest = pd.read_csv(args.manifest)
    best = train(manifest, cfg, args.epochs, args.batch, args.lr, args.out_dir, device, args.workers)
    print(f"Best val macro-F1: {best:.4f}. Checkpoints in {args.out_dir}/ (best.pt, last.pt)")


if __name__ == "__main__":
    main()
