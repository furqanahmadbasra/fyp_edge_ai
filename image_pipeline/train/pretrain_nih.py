"""Teacher pre-training on ChestX-ray14's 14 findings (multi-label). Requires PyTorch.

The proposal says the full-precision teacher is pre-trained on ChestX-ray14. This script does
that step: it trains the FP32 encoder to predict all 14 findings, using only the manifest's
chestxray14 TRAIN rows (checkpoint choice uses a fixed subset of the chestxray14 VAL rows, and the
test split is never touched). The saved encoder.pt initialises the four-class FP32 teacher.

  python -m train.pretrain_nih --manifest manifest.csv --epochs 10 --per_epoch 10000 --out_dir nih_pretrain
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step4_encoder.model import ImageBranch  # noqa: E402
from train.dataset import NIH_FINDINGS, FindingsDataset  # noqa: E402
from train.schedule import cosine_lr  # noqa: E402
from train.train import encoder_kwargs_from  # noqa: E402


def pos_weights(df: pd.DataFrame) -> torch.Tensor:
    """sqrt(negatives / positives) per finding, capped at 10, so rare findings still count."""
    from train.dataset import findings_vector
    y = np.stack([findings_vector(s) for s in df["source_label"]])
    pos = y.sum(0).clip(min=1)
    return torch.tensor(np.sqrt((len(y) - pos) / pos).clip(1.0, 10.0), dtype=torch.float32)


def mean_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    aucs = []
    for k in range(y_true.shape[1]):
        if 0 < y_true[:, k].sum() < len(y_true):
            aucs.append(roc_auc_score(y_true[:, k], y_score[:, k]))
    return float(np.mean(aucs)) if aucs else float("nan")


def pretrain(manifest: pd.DataFrame, cfg: dict, epochs: int, batch: int, lr: float, out_dir: str,
             device: torch.device, workers: int = 0, per_epoch: int = 10000, val_n: int = 3000,
             seed: int = 0, augment: bool = True) -> float:
    torch.manual_seed(seed)
    nih = manifest[manifest["dataset"] == "chestxray14"]
    train_df, val_df = nih[nih["split"] == "train"], nih[nih["split"] == "val"]
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError("No chestxray14 rows in the train or val split. Check the manifest.")
    val_df = val_df.sample(n=min(val_n, len(val_df)), random_state=seed)
    img = cfg["image"]

    train_ds = FindingsDataset(train_df, img["size"], img["clahe_clip"], augment=augment)
    val_ds = FindingsDataset(val_df, img["size"], img["clahe_clip"])
    pin = device.type == "cuda"
    val_loader = DataLoader(val_ds, batch_size=batch, num_workers=workers, pin_memory=pin)

    kwargs = encoder_kwargs_from(cfg, quantize=False)
    model = ImageBranch(num_classes=len(NIH_FINDINGS), emb_dim=cfg["encoder"]["emb_dim"], **kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weights(train_df).to(device))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    last_path, enc_path = out / "last.pt", out / "encoder.pt"
    start, best = 1, -1.0
    if last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best_auroc"]
        print(f"Resuming from {last_path} (last finished epoch: {ck['epoch']})")

    for epoch in range(start, epochs + 1):
        t0 = time.time()
        epoch_lr = cosine_lr(lr, epoch, epochs)
        for g in opt.param_groups:
            g["lr"] = epoch_lr
        idx = np.random.default_rng(seed * 1000 + epoch).choice(len(train_ds), size=per_epoch, replace=False
                                                               if per_epoch <= len(train_ds) else True)
        loader = DataLoader(torch.utils.data.Subset(train_ds, idx.tolist()), batch_size=batch, shuffle=True,
                            num_workers=workers, pin_memory=pin)
        model.train()
        loss_sum, n_seen = 0.0, 0
        for x, y in loader:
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
        ys, ps = [], []
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=use_amp):
            for x, y in val_loader:
                _, logits = model(x.to(device, non_blocking=pin))
                ps.append(torch.sigmoid(logits.float()).cpu().numpy())
                ys.append(y.numpy())
        auc = mean_auroc(np.concatenate(ys), np.concatenate(ps))
        print(f"epoch {epoch}/{epochs}  lr {epoch_lr:.2e}  train loss {loss_sum / n_seen:.4f}  "
              f"val mean AUROC (14 findings) {auc:.4f}  time {time.time() - t0:.0f}s")

        if auc > best:
            best = auc
            tmp = enc_path.with_suffix(".tmp")
            torch.save({"encoder_state": model.encoder.state_dict(), "encoder_kwargs": kwargs,
                        "emb_dim": cfg["encoder"]["emb_dim"], "mean_auroc": auc, "epoch": epoch,
                        "findings": NIH_FINDINGS}, tmp)
            os.replace(tmp, enc_path)
        tmp = last_path.with_suffix(".tmp")
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_auroc": best}, tmp)
        os.replace(tmp, last_path)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--config", default=str(ROOT / "configs" / "image_config.yaml"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--per_epoch", type=int, default=10000)
    ap.add_argument("--val_n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="nih_pretrain")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no_augment", action="store_true")
    args = ap.parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    print("Device:", device)
    cfg = yaml.safe_load(Path(args.config).read_text())
    best = pretrain(pd.read_csv(args.manifest), cfg, args.epochs, args.batch, args.lr, args.out_dir,
                    device, args.workers, args.per_epoch, args.val_n, args.seed, not args.no_augment)
    print(f"Best val mean AUROC: {best:.4f}. Saved {args.out_dir}/encoder.pt")


if __name__ == "__main__":
    main()
