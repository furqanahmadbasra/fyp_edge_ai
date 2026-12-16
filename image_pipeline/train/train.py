"""Train the four-class image encoder (Healthy, COPD, Pneumonia, Others). Requires PyTorch.

Balanced sampling: every epoch draws the same number of images from each class, so the
rare classes are seen as often as the common ones. Nothing is thrown away.
Checkpoint selection uses a fixed balanced validation subset. The full validation and
test sets are used only by train/evaluate.py.

  python -m train.train --manifest data/manifest.csv --epochs 10 --batch 64 --workers 4 --out_dir checkpoints

Teacher / student workflow (see the notebook):
  FP32 teacher     python -m train.train ... --fp32 [--init_encoder nih_pretrain/encoder.pt]
  Ternary student  python -m train.train ... --init_from teacher/best.pt --teacher teacher/best.pt \
                       --ternary_warmup 3 --kd_alpha 0.5 --kd_temp 2.0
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
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from step4_encoder.model import ImageBranch  # noqa: E402
from train.ckpt import load_model  # noqa: E402
from train.dataset import ChestXrayDataset  # noqa: E402
from train.distill import distillation_loss  # noqa: E402
from train.sample import balanced_val_subset, sampling_weights  # noqa: E402
from train.schedule import cosine_lr  # noqa: E402

N_CLASSES = 4
PER_CLASS = 1500  # images drawn from each class every epoch (and in the validation subset)


def encoder_kwargs_from(cfg: dict, quantize: bool = True) -> dict:
    enc, img = cfg["encoder"], cfg["image"]
    return dict(img_size=img["size"], patch=enc["patch"], in_chans=img["in_chans"],
                dim=enc["dim"], depth=enc["depth"], heads=enc["heads"],
                mlp_ratio=enc["mlp_ratio"], act_bits=enc["act_bits"], quantize=quantize)


def quant_strength_for(epoch: int, warmup: int) -> float:
    """Gradual switch to ternary: epoch/(warmup+1), capped at 1. warmup=0 -> ternary from epoch 1."""
    return min(1.0, epoch / (warmup + 1))


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(manifest: pd.DataFrame, cfg: dict, epochs: int, batch: int, lr: float,
          out_dir: str, device: torch.device, workers: int = 0,
          per_class: int = PER_CLASS, seed: int = 0, augment: bool = True,
          quantize: bool = True, init_from: str | None = None, init_encoder: str | None = None,
          teacher: str | None = None, kd_alpha: float = 0.5, kd_temp: float = 2.0,
          emb_weight: float = 0.0, ternary_warmup: int = 0) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    img = cfg["image"]
    keep = (0, 1, 2, 3)

    train_ds = ChestXrayDataset(manifest, "train", keep, img["size"], img["clahe_clip"], augment=augment)
    print("Training augmentation:", "on" if augment else "off")
    val_pool = manifest[manifest["split"] == "val"]
    val_sub = balanced_val_subset(val_pool, per_class, seed)
    val_ds = ChestXrayDataset(val_sub, "val", keep, img["size"], img["clahe_clip"])
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Train or val split is empty. Check the manifest.")

    weights = sampling_weights(train_ds.df["label"].to_numpy(), N_CLASSES)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=per_class * N_CLASSES, replacement=True)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch, sampler=sampler, num_workers=workers,
                              pin_memory=pin, persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch, num_workers=workers, pin_memory=pin)

    kwargs = encoder_kwargs_from(cfg, quantize)
    model = ImageBranch(num_classes=N_CLASSES, emb_dim=cfg["encoder"]["emb_dim"], **kwargs).to(device)
    print("Model:", "ternary student (BitLinear)" if quantize else "FP32 (no quantisation)")

    teacher_model = None
    if teacher:
        teacher_model, t_ckpt = load_model(teacher, device)
        if t_ckpt["encoder_kwargs"].get("quantize", True):
            raise ValueError("The teacher must be a full-precision (--fp32) checkpoint.")
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        print(f"Distillation from {teacher}: alpha={kd_alpha}, T={kd_temp}, emb_weight={emb_weight}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()  # unweighted: the sampler already balances the classes
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"

    start_epoch, best_f1 = 1, -1.0
    if init_from and not last_path.exists():
        src = torch.load(init_from, map_location=device)
        if src["num_classes"] != N_CLASSES:
            raise ValueError("--init_from must be a four-class checkpoint.")
        model.load_state_dict(src["state_dict"])
        print(f"Initialised all weights from {init_from}")
    elif init_encoder and not last_path.exists():
        src = torch.load(init_encoder, map_location=device)
        model.encoder.load_state_dict(src["encoder_state"])
        print(f"Initialised the encoder from {init_encoder} (classifier starts fresh)")
    if last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        if ckpt["num_classes"] != N_CLASSES:
            raise ValueError("last.pt is from an older three-class run. Use a new --out_dir.")
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt["best_f1"]
        print(f"Resuming from {last_path} (last finished epoch: {ckpt['epoch']})")
    if start_epoch > epochs:
        print("Already trained to the requested number of epochs.")
        return best_f1

    meta = {"encoder_kwargs": kwargs, "num_classes": N_CLASSES, "emb_dim": cfg["encoder"]["emb_dim"],
            "mode": "ternary" if quantize else "fp32", "teacher": teacher, "seed": seed}

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        epoch_lr = cosine_lr(lr, epoch, epochs)
        for group in opt.param_groups:
            group["lr"] = epoch_lr

        strength = quant_strength_for(epoch, ternary_warmup) if quantize else 0.0
        if quantize:
            model.set_quant_strength(strength)
        fully_ternary = (not quantize) or strength >= 1.0   # only this state may become best.pt
        if quantize and not fully_ternary:
            print(f"  gradual switch: quantisation strength {strength:.2f} (not saved as best)")

        model.train()
        loss_sum, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=pin), y.to(device, non_blocking=pin)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                z, logits = model(x)
                if teacher_model is not None:
                    with torch.no_grad():
                        z_t, logits_t = teacher_model(x)
            if teacher_model is not None:
                loss, _ = distillation_loss(logits, logits_t, y, kd_alpha, kd_temp, z, z_t, emb_weight)
            else:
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
                          labels=[0, 1, 2, 3], average="macro", zero_division=0)
        print(f"epoch {epoch}/{epochs}  lr {epoch_lr:.2e}  train loss {loss_sum / n_seen:.4f}  "
              f"val macro-F1 (4 classes, balanced subset) {val_f1:.4f}  time {time.time() - t0:.0f}s")

        if fully_ternary and val_f1 > best_f1:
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
    ap.add_argument("--per_class", type=int, default=PER_CLASS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--no_augment", action="store_true", help="turn off training augmentation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp32", action="store_true", help="train the full-precision network (teacher)")
    ap.add_argument("--init_from", default=None, help="start from all weights of this checkpoint")
    ap.add_argument("--init_encoder", default=None, help="start from a pretrained encoder (encoder.pt)")
    ap.add_argument("--teacher", default=None, help="FP32 checkpoint to distil from")
    ap.add_argument("--kd_alpha", type=float, default=0.5, help="weight of the teacher term")
    ap.add_argument("--kd_temp", type=float, default=2.0, help="distillation temperature")
    ap.add_argument("--emb_weight", type=float, default=0.0, help="weight of embedding matching")
    ap.add_argument("--ternary_warmup", type=int, default=0,
                    help="epochs of gradual switch to ternary before full ternary training")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("Device:", device)

    cfg = yaml.safe_load(Path(args.config).read_text())
    manifest = pd.read_csv(args.manifest)
    best = train(manifest, cfg, args.epochs, args.batch, args.lr, args.out_dir, device,
                 args.workers, args.per_class, seed=args.seed, augment=not args.no_augment,
                 quantize=not args.fp32, init_from=args.init_from, init_encoder=args.init_encoder,
                 teacher=args.teacher, kd_alpha=args.kd_alpha, kd_temp=args.kd_temp,
                 emb_weight=args.emb_weight, ternary_warmup=args.ternary_warmup)
    print(f"Best val macro-F1: {best:.4f}. Checkpoints in {args.out_dir}/ (best.pt, last.pt)")


if __name__ == "__main__":
    main()
