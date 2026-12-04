import os
import sys
import ctypes

# --- Thermal & CPU Throttling Safeguards ---
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

import argparse
import re
import datetime
import yaml
import pandas as pd
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(2)

import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import numpy as np
import time
import matplotlib.pyplot as plt

# Add code directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import audio.mamba3  # Enforces vectorized fast scan monkey-patch across Mamba-3 layers
from audio.dataset import get_dataloader, build_patient_disjoint_folds
from audio.audio_classifier import AudioClassifier
from audio.metrics import (
    aggregate_predictions,
    calculate_metrics,
    calculate_calibrated_metrics,
    calibrate_pneumonia_threshold,
)


class TerminalLogger(object):
    """Tees stdout to a log file while stripping ANSI escape sequences."""
    def __init__(self, log_filepath):
        self.terminal = sys.stdout
        self.log = open(log_filepath, "w", encoding='utf-8')
        self.log.write(f"--- RUN STARTED AT: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n\n")
        self.log.flush()

    def write(self, message):
        self.terminal.write(message)
        clean_msg = re.sub(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', '', message)
        self.log.write(clean_msg)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def setup_directories():
    base_dir = os.path.dirname(__file__)
    output_dir = os.path.join(base_dir, "output_of_runnings")
    graphs_dir = os.path.join(output_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    return output_dir, graphs_dir


def log_model_parameters(model, filepath):
    def count_params(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    p_sinc = count_params(model.encoder.sinc) + count_params(model.encoder.sinc_norm)
    p_fast = (
        count_params(model.encoder.frontend.fast_cnn1)
        + count_params(model.encoder.frontend.fast_cnn2)
        + count_params(model.encoder.frontend.fast_cnn3)
    )
    p_slow = (
        count_params(model.encoder.frontend.slow_cnn1)
        + count_params(model.encoder.frontend.slow_cnn2)
        + count_params(model.encoder.frontend.slow_cnn3)
    )
    p_fusion = count_params(model.encoder.frontend.fusion_conv) + count_params(model.encoder.frontend.fusion_norm)
    p_proj = count_params(model.encoder.feature_proj)
    mamba_params = sum(count_params(block) for block in model.encoder.mamba_blocks)
    p_pool = count_params(model.encoder.pool)
    p_class = count_params(model.classifier)
    p_concept = count_params(model.concept_head)
    total_params = p_sinc + p_fast + p_slow + p_fusion + p_proj + mamba_params + p_pool + p_class + p_concept
    size_mb = (total_params * 4) / (1024 * 1024)

    with open(filepath, "a", encoding='utf-8') as f:
        f.write(f"=== RUN AT: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.write(f"1. SincNet [80-2200 Hz] + MaskedGlobalChunkNorm : {p_sinc:>10,}\n")
        f.write(f"2. Fast Stream CNN (k=3, BatchNorm1d)            : {p_fast:>10,}\n")
        f.write(f"3. Slow Stream CNN (k=9, BatchNorm1d)            : {p_slow:>10,}\n")
        f.write(f"4. Multi-Scale Channel Fusion Layer (192-dim)    : {p_fusion:>10,}\n")
        f.write(f"5. Linear Feature Projection Head (256-dim)      : {p_proj:>10,}\n")
        f.write(f"6. Mamba-3 SSM Blocks ({len(model.encoder.mamba_blocks)} layers, drop=0.1)     : {mamba_params:>10,}\n")
        f.write(f"7. Pooling Layer ({model.encoder.pooling_method})              : {p_pool:>10,}\n")
        f.write(f"8. Disease Classifier Head (Dense 3-class)       : {p_class:>10,}\n")
        f.write(f"9. Auxiliary Cycle Concept Head (crackle/wheeze) : {p_concept:>10,}\n")
        f.write("---\n")
        f.write(f"TOTAL SUM (Trainable Parameters)                 : {total_params:>10,}\n")
        f.write(f"Estimated File Size (FP32)                       : {size_mb:>9.2f} MB\n\n")


def log_test_results(metrics, filepath, classes=None, header="CLINICAL TEST RUN EVALUATION"):
    if classes is None:
        classes = ["Healthy", "COPD", "Pneumonia"]
    cm = metrics.get('confusion_matrix', np.zeros((len(classes), len(classes))))
    sens_list = metrics.get('sensitivity_per_class', [0.0] * len(classes))
    spec_list = metrics.get('specificity_per_class', [0.0] * len(classes))
    prec_list = metrics.get('precision_per_class', [0.0] * len(classes))
    f1_list = metrics.get('f1_per_class', [0.0] * len(classes))

    with open(filepath, "a", encoding='utf-8') as f:
        f.write("=" * 95 + "\n")
        f.write(f"{header} AT: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 95 + "\n\n")
        f.write(f"Macro-F1 Score   : {metrics.get('macro_f1', 0.0):.4f}\n")
        f.write(f"Multiclass AUROC : {metrics.get('auroc', 0.0):.4f}\n")
        f.write(f"Overall Accuracy : {metrics.get('accuracy', 0.0) * 100:.2f}%\n\n")
        f.write("-" * 95 + "\n")
        f.write(f"{'Class':<12} | {'Sensitivity':>11} | {'Specificity':>11} | {'Precision':>9} | {'F1-Score':>8} | Formatted Confusion Row\n")
        f.write("-" * 95 + "\n")
        for i, cname in enumerate(classes):
            sens = sens_list[i] * 100
            spec = spec_list[i] * 100
            prec = prec_list[i] * 100 if len(prec_list) > i else 0.0
            f1_c = f1_list[i] if len(f1_list) > i else 0.0
            row_str = str(cm[i].tolist()) if len(cm) > i else "[]"
            f.write(f"{cname:<12} | {sens:>10.2f}% | {spec:>10.2f}% | {prec:>8.2f}% | {f1_c:>8.4f} | {row_str}\n")
        f.write("-" * 95 + "\n\n")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    max_grad_norm,
    thermal_pause_seconds=0.75,
    use_balanced_sampler=True,
    aux_concept_weight=0.2,
    epoch_idx=1,
    total_epochs=25,
):
    if thermal_pause_seconds < 0:
        raise ValueError("thermal_pause_seconds must be non-negative.")

    model.train()
    total_loss = 0.0
    total_batches = len(dataloader)
    bce_criterion = nn.BCEWithLogitsLoss(reduction="none")

    for batch_idx, batch in enumerate(dataloader, start=1):
        waveform = batch['waveform'].to(device)
        valid_samples = batch['valid_samples'].to(device)
        labels = batch['label'].to(device)
        sample_weights = batch['loss_weight'].to(device=device, dtype=torch.float32)
        concept_targets = batch['concept_target'].to(device=device, dtype=torch.float32)
        concept_masks = batch['concept_mask'].to(device=device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)

        logits, _, concept_logits = model(waveform, valid_samples, return_concepts=True)
        per_chunk_loss = criterion(logits, labels)
        if use_balanced_sampler:
            disease_loss = per_chunk_loss.mean()
        else:
            disease_loss = (per_chunk_loss * sample_weights).mean()

        if aux_concept_weight > 0.0 and concept_masks.sum() > 0.0:
            bce_per_sample = bce_criterion(concept_logits, concept_targets).mean(dim=1)
            aux_loss = (bce_per_sample * concept_masks).sum() / concept_masks.sum().clamp_min(1.0)
            loss = disease_loss + aux_concept_weight * aux_loss
        else:
            loss = disease_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()

        if thermal_pause_seconds > 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            time.sleep(thermal_pause_seconds)

        total_loss += loss.item()

        if batch_idx % 50 == 0 or batch_idx == total_batches:
            running_loss = total_loss / batch_idx
            print(
                f"  \033[90m[Epoch {epoch_idx:02d}/{total_epochs:02d}]\033[0m "
                f"\033[96mBatch {batch_idx:03d}/{total_batches:03d}\033[0m "
                f"| Running Loss: \033[93m{running_loss:.4f}\033[0m",
                flush=True
            )

    return total_loss / len(dataloader)


def validate(model, dataloader, device, num_classes=3):
    model.eval()
    chunk_results = []

    with torch.no_grad():
        for batch in dataloader:
            waveform = batch['waveform'].to(device)
            valid_samples = batch['valid_samples'].to(device)
            labels = batch['label'].to(device)
            patient_ids = batch['patient_id']
            source_recording_ids = batch['source_recording_id']
            channel_ids = batch['channel_id']

            logits, _ = model(waveform, valid_samples)
            logits_np = logits.cpu().numpy()
            labels_np = labels.cpu().numpy()

            for i in range(len(labels)):
                pid = patient_ids[i].item() if isinstance(patient_ids[i], torch.Tensor) else patient_ids[i]
                chunk_results.append({
                    'patient_id': pid,
                    'source_recording_id': source_recording_ids[i],
                    'channel_id': channel_ids[i],
                    'logits': logits_np[i],
                    'label': labels_np[i]
                })

    y_true, y_pred, y_probs, patient_logits = aggregate_predictions(chunk_results)
    metrics = calculate_metrics(y_true, y_pred, y_probs, num_classes=num_classes)
    metrics['y_true'] = y_true
    metrics['y_probs'] = y_probs
    metrics['patient_logits'] = patient_logits
    patient_logits_tensor = torch.as_tensor(patient_logits, device=device, dtype=torch.float32)
    labels_tensor = torch.as_tensor(y_true, device=device, dtype=torch.long)
    avg_loss = F.cross_entropy(patient_logits_tensor, labels_tensor).item()

    return avg_loss, metrics, chunk_results


def build_model_from_config(config, device):
    audio_config = config["audio"]
    sinc_config = config["sincnet"]
    cnn_config = config["cnn"]
    mamba_config = config["mamba"]
    pooling_config = config["pooling"]
    model_config = config["model"]

    return AudioClassifier(
        num_classes=int(model_config["num_classes"]),
        embedding_dim=int(model_config["embedding_dim"]),
        input_samples=int(audio_config["input_samples"]),
        sample_rate=int(audio_config["sample_rate"]),
        sinc_filters=int(sinc_config["filters"]),
        sinc_kernel_size=int(sinc_config["kernel_size"]),
        sinc_stride=int(sinc_config["stride"]),
        sinc_min_low_hz=float(sinc_config.get("min_low_hz", 80.0)),
        sinc_min_band_hz=float(sinc_config.get("min_band_hz", 20.0)),
        sinc_max_high_hz=float(sinc_config["max_high_hz"]) if sinc_config.get("max_high_hz") is not None else None,
        use_abs=bool(sinc_config["use_abs"]),
        cnn_channels=tuple(int(value) for value in cnn_config["channels"]),
        cnn_kernel_size=int(cnn_config["kernel_size"]),
        cnn_stride=int(cnn_config["stride"]),
        cnn_padding=int(cnn_config["padding"]),
        num_mamba_blocks=int(mamba_config["blocks"]),
        d_state=int(mamba_config["d_state"]),
        expand=int(mamba_config["expand"]),
        headdim=int(mamba_config["headdim"]),
        mimo_rank=int(mamba_config["mimo_rank"]),
        rope_fraction=float(mamba_config["rope_fraction"]),
        mamba_dropout=float(mamba_config.get("dropout", 0.1)),
        pooling_method=str(pooling_config.get("method", "mean_topk")),
        pooling_top_k=int(pooling_config.get("top_k", 32)),
        pooling_mean_weight=float(pooling_config.get("mean_weight", 0.7)),
        pooling_topk_weight=float(pooling_config.get("topk_weight", 0.3)),
        dropout=float(model_config["dropout"]),
    ).to(device)


def run_single_split_or_fold(
    fold_label,
    train_loader,
    val_loader,
    test_loader,
    config,
    device,
    output_dir,
    checkpoint_dir,
    graphs_dir,
    log_dir,
    seed=42,
    save_param_log=False,
):
    class_names = ["Healthy", "COPD", "Pneumonia"]
    model_config = config["model"]
    training_config = config["training"]
    num_classes = int(model_config["num_classes"])
    num_epochs = int(training_config["epochs"])
    label_smoothing = float(training_config.get("label_smoothing", 0.05))
    aux_concept_weight = float(training_config.get("aux_concept_weight", 0.2))
    warmup_epochs = int(training_config.get("checkpoint_warmup_epochs", 5))
    balanced_sampler = bool(training_config.get("balanced_sampler", True))
    thermal_pause_seconds = float(training_config["thermal_pause_seconds"])

    set_seed(seed)
    model = build_model_from_config(config, device)

    if save_param_log:
        log_model_parameters(model, os.path.join(output_dir, "model_parameters_size.txt"))

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or any(
            kw in name
            for kw in ['bias', 'norm', 'A_log', 'D_param', 'dt_bias', 'B_bias', 'C_bias', 'low_raw', 'band_raw', 'low_hz', 'band_hz']
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = optim.AdamW(
        [
            {'params': decay_params, 'weight_decay': float(training_config["weight_decay"])},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ],
        lr=float(training_config["learning_rate"]),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction="none")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=float(training_config["min_learning_rate"]),
    )

    best_score = -1.0
    best_metrics = None
    best_epoch = -1
    history_train_loss, history_val_loss, history_val_macro_f1 = [], [], []
    checkpoint_path = os.path.join(checkpoint_dir, f'best_{fold_label}.pth')
    log_file_path = os.path.join(log_dir, f'experiment_log_{fold_label}.txt')

    torch.cuda.reset_peak_memory_stats(device)
    print(f"\n\033[95m=== Starting Training [{fold_label}] | Epochs={num_epochs} | LR={training_config['learning_rate']} | LS={label_smoothing} | Aux={aux_concept_weight} ===\033[0m")

    with open(log_file_path, 'w') as log_file:
        log_file.write(f"Fold: {fold_label} | Seed: {seed}\n\n")
        for epoch in range(num_epochs):
            epoch_idx = epoch + 1
            epoch_start = time.time()

            train_loss = train_one_epoch(
                model, train_loader, optimizer, criterion, device,
                max_grad_norm=float(training_config["max_grad_norm"]),
                thermal_pause_seconds=thermal_pause_seconds,
                use_balanced_sampler=balanced_sampler,
                aux_concept_weight=aux_concept_weight,
                epoch_idx=epoch_idx, total_epochs=num_epochs,
            )
            val_loss, val_metrics, _ = validate(model, val_loader, device, num_classes=num_classes)

            history_train_loss.append(train_loss)
            history_val_loss.append(val_loss)
            history_val_macro_f1.append(val_metrics['macro_f1'])

            epoch_time = time.time() - epoch_start
            current_lr = optimizer.param_groups[0]['lr']
            macro_f1 = val_metrics['macro_f1']
            auroc = val_metrics['auroc']
            auroc_safe = 0.0 if np.isnan(auroc) else float(auroc)
            selection_score = 0.5 * auroc_safe + 0.5 * float(macro_f1)
            accuracy = val_metrics.get('accuracy', 0.0)
            cm = val_metrics['confusion_matrix']
            peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

            print(
                f"  [{fold_label}] Epoch {epoch_idx:02d}/{num_epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Macro-F1: {macro_f1:.4f} | Val AUROC: {auroc:.4f} | "
                f"CompScore: {selection_score:.4f} | Acc: {accuracy*100:.2f}% | {epoch_time:.1f}s (LR={current_lr:.1e})"
            )

            log_str = (
                f"Epoch [{epoch_idx}/{num_epochs}] | Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | Macro-F1: {macro_f1:.4f} | "
                f"AUROC: {auroc:.4f} | CompScore: {selection_score:.4f} | VRAM: {peak_memory:.2f} GB"
            )
            log_file.write(log_str + "\n")

            eligible = (epoch_idx >= min(warmup_epochs, num_epochs))
            if (eligible and selection_score > best_score) or best_epoch == -1:
                if eligible or best_epoch == -1:
                    best_score = selection_score if eligible else -1.0
                    best_metrics = val_metrics
                    best_epoch = epoch_idx
                    val_tau, _ = calibrate_pneumonia_threshold(
                        val_metrics['y_true'], val_metrics['y_probs'], num_classes=num_classes
                    )
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_macro_f1': float(macro_f1),
                        'auroc': float(auroc),
                        'selection_score': float(selection_score),
                        'best_tau': float(val_tau),
                        'seed': seed,
                        'config': config
                    }, checkpoint_path)
                    print(f"    -> [!] Saved Best Checkpoint (Epoch {epoch_idx:02d}, CompScore={selection_score:.4f}, Val tau*={val_tau:.2f})")

            scheduler.step()

    # Load best checkpoint and calibrate tau* on Validation
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    _, val_best_metrics, _ = validate(model, val_loader, device, num_classes=num_classes)
    best_tau, val_calib_metrics = calibrate_pneumonia_threshold(
        val_best_metrics['y_true'], val_best_metrics['y_probs'], num_classes=num_classes
    )

    _, test_metrics, test_chunk_results = validate(model, test_loader, device, num_classes=num_classes)
    calib_metrics = calculate_calibrated_metrics(
        test_metrics['y_true'], test_metrics['y_probs'], pneumonia_threshold=best_tau, num_classes=num_classes
    )

    print(f"\n  [{fold_label}] BEST EPOCH {ckpt['epoch']+1:02d} | Val-Calibrated tau* = {best_tau:.2f} (Val Calib F1: {val_calib_metrics['macro_f1']:.4f})")
    print(f"  [{fold_label}] TEST ARGMAX   -> Macro-F1: {test_metrics['macro_f1']:.4f} | AUROC: {test_metrics['auroc']:.4f} | Acc: {test_metrics['accuracy']*100:.2f}%")
    print(f"  [{fold_label}] TEST CALIB    -> Macro-F1: {calib_metrics['macro_f1']:.4f} | AUROC: {calib_metrics['auroc']:.4f} | Acc: {calib_metrics['accuracy']*100:.2f}%")
    for i, cname in enumerate(class_names):
        print(f"      {cname:<10} Sens: {calib_metrics['sensitivity_per_class'][i]*100:5.1f}% | Spec: {calib_metrics['specificity_per_class'][i]*100:5.1f}% | CM: {calib_metrics['confusion_matrix'][i].tolist()}")

    test_log_file = os.path.join(output_dir, "final_unseen_test_results.txt")
    log_test_results(test_metrics, test_log_file, classes=class_names, header=f"TEST ARGMAX [{fold_label}]")
    log_test_results(calib_metrics, test_log_file, classes=class_names, header=f"TEST VAL-CALIBRATED tau={best_tau:.2f} [{fold_label}]")

    try:
        epochs_range = list(range(1, len(history_train_loss) + 1))
        plt.figure(figsize=(10, 5))
        plt.plot(epochs_range, history_train_loss, label='Train Loss', color='blue', linewidth=2)
        plt.plot(epochs_range, history_val_loss, label='Validation Loss', color='red', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title(f'Loss Curve ({fold_label})')
        plt.legend(); plt.grid(True, linestyle='--', alpha=0.6); plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, f'loss_curve_{fold_label}.png'), dpi=200)
        plt.close()

        plt.figure(figsize=(10, 5))
        plt.plot(epochs_range, history_val_macro_f1, label='Val Macro-F1', color='green', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Macro-F1'); plt.title(f'Val Macro-F1 ({fold_label})')
        plt.legend(); plt.grid(True, linestyle='--', alpha=0.6); plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, f'macro_f1_curve_{fold_label}.png'), dpi=200)
        plt.close()
    except Exception:
        pass

    return {
        "fold": fold_label,
        "best_epoch": int(ckpt['epoch']) + 1,
        "best_tau": float(best_tau),
        "val_metrics": val_best_metrics,
        "test_metrics": test_metrics,
        "calib_metrics": calib_metrics,
        "test_chunk_results": test_chunk_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Respiratory Audio Mamba-3 Training & Evaluation")
    parser.add_argument("--mode", choices=["cv", "static"], default=None, help="Override evaluation mode ('cv' or 'static')")
    parser.add_argument("--folds", type=int, nargs="+", default=None, help="Specific CV folds to run (e.g. --folds 1)")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    args = parser.parse_args()

    class_names = ["Healthy", "COPD", "Pneumonia"]
    output_dir, graphs_dir = setup_directories()
    sys.stdout = TerminalLogger(os.path.join(output_dir, "complete_audio_model_train_run_1.txt"))

    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'configs', 'baseline.yaml'))
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)

    eval_cfg = config.get("evaluation", {})
    eval_mode = args.mode or eval_cfg.get("mode", "cv")
    cv_folds = int(eval_cfg.get("cv_folds", 5))
    folds_to_run = args.folds if args.folds is not None else eval_cfg.get("folds_to_run", list(range(1, cv_folds + 1)))
    seed = int(eval_cfg.get("seed", 42))

    # Dynamic dataset resolution
    combined_meta = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed_combined', 'metadata.csv'))
    combined_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed_combined'))
    single_meta = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed', 'metadata.csv'))
    single_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed'))

    if os.path.exists(combined_meta) and os.path.isdir(combined_dir):
        metadata_path, data_dir = combined_meta, combined_dir
        print(f"  [Dataset Configuration] Loaded COMBINED multi-dataset: {metadata_path}")
    elif os.path.exists(single_meta) and os.path.isdir(single_dir):
        metadata_path, data_dir = single_meta, single_dir
        print(f"  [Dataset Configuration] Fallback single dataset: {metadata_path}")
    else:
        metadata_path = r"C:\0_fyp\project_fyp\audio_pipeline\data_processed_combined\metadata.csv"
        data_dir = r"C:\0_fyp\project_fyp\audio_pipeline\data_processed_combined"

    if not torch.cuda.is_available():
        print("Error: CUDA is not available. Training the Mamba-3 MIMO kernel requires a CUDA GPU.")
        sys.exit(1)

    device = torch.device("cuda:0")
    audio_config = config["audio"]
    model_config = config["model"]
    training_config = config["training"]
    augmentation_config = training_config["augmentation"]
    num_classes = int(model_config["num_classes"])

    dataset_options = {
        "target_sr": int(audio_config["sample_rate"]),
        "target_samples": int(audio_config["input_samples"]),
        "num_classes": num_classes,
        "highpass_cutoff_hz": float(training_config.get("highpass_cutoff_hz", 0.0)),
        "noise_probability": float(augmentation_config["noise_probability"]),
        "gain_probability": float(augmentation_config["gain_probability"]),
        "shift_probability": float(augmentation_config["shift_probability"]),
        "max_shift_samples": int(augmentation_config["max_shift_samples"]),
        "pneumonia_time_stretch_probability": float(augmentation_config.get("pneumonia_time_stretch_probability", 0.4)),
        "pneumonia_pitch_shift_probability": float(augmentation_config.get("pneumonia_pitch_shift_probability", 0.4)),
        "sampler_dampen_power": float(training_config.get("sampler_dampen_power", 0.5)),
        "sampler_max_patient_ratio": float(training_config.get("sampler_max_patient_ratio", 8.0)),
    }
    balanced_sampler = bool(training_config.get("balanced_sampler", True))
    batch_size = int(training_config["batch_size"])
    num_workers = int(training_config["num_workers"])

    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints'))
    log_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'logs'))
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    if eval_mode == "static":
        train_loader = get_dataloader(
            metadata_path, data_dir, split="train", batch_size=batch_size,
            shuffle=not balanced_sampler, num_workers=num_workers,
            balanced_sampler=balanced_sampler, **dataset_options,
        )
        val_loader = get_dataloader(
            metadata_path, data_dir, split="validation", batch_size=batch_size,
            shuffle=False, num_workers=num_workers, **dataset_options,
        )
        test_loader = get_dataloader(
            metadata_path, data_dir, split="test", batch_size=batch_size,
            shuffle=False, num_workers=num_workers, **dataset_options,
        )
        run_single_split_or_fold(
            "static_split", train_loader, val_loader, test_loader, config, device,
            output_dir, checkpoint_dir, graphs_dir, log_dir, seed=seed, save_param_log=True,
        )
    else:
        raw_df = pd.read_csv(metadata_path)
        folds = build_patient_disjoint_folds(raw_df, n_splits=cv_folds, num_classes=num_classes, seed=seed)
        fold_outputs = []
        oof_chunks = []

        for idx_f, fold_info in enumerate(folds):
            k = fold_info["fold"]
            if k not in folds_to_run:
                continue
            fold_df = fold_info["df"]
            print(f"\n[CV Fold {k}/{cv_folds}] Patients: Train={fold_info['train_patients']}, Val={fold_info['val_patients']}, Test={fold_info['test_patients']}")
            train_loader = get_dataloader(
                metadata_path, data_dir, split="train", batch_size=batch_size,
                shuffle=not balanced_sampler, num_workers=num_workers,
                balanced_sampler=balanced_sampler, metadata_df=fold_df, split_column="cv_split",
                **dataset_options,
            )
            val_loader = get_dataloader(
                metadata_path, data_dir, split="validation", batch_size=batch_size,
                shuffle=False, num_workers=num_workers,
                metadata_df=fold_df, split_column="cv_split", **dataset_options,
            )
            test_loader = get_dataloader(
                metadata_path, data_dir, split="test", batch_size=batch_size,
                shuffle=False, num_workers=num_workers,
                metadata_df=fold_df, split_column="cv_split", **dataset_options,
            )
            res = run_single_split_or_fold(
                f"fold_{k}_of_{cv_folds}", train_loader, val_loader, test_loader, config, device,
                output_dir, checkpoint_dir, graphs_dir, log_dir, seed=seed + k - 1,
                save_param_log=(len(fold_outputs) == 0),
            )
            fold_outputs.append(res)
            oof_chunks.extend(res["test_chunk_results"])

        if fold_outputs:
            f1s = [r["test_metrics"]["macro_f1"] for r in fold_outputs]
            aurocs = [r["test_metrics"]["auroc"] for r in fold_outputs]
            accs = [r["test_metrics"]["accuracy"] for r in fold_outputs]
            cal_f1s = [r["calib_metrics"]["macro_f1"] for r in fold_outputs]
            print("\n" + "=" * 75)
            print(f"CROSS-VALIDATION SUMMARY ({len(fold_outputs)} FOLDS)".center(75))
            print("=" * 75)
            print(f"  Mean Test Macro-F1 (Argmax) : {np.mean(f1s):.4f} +- {np.std(f1s):.4f}")
            print(f"  Mean Test AUROC             : {np.mean(aurocs):.4f} +- {np.std(aurocs):.4f}")
            print(f"  Mean Test Accuracy          : {np.mean(accs)*100:.2f}% +- {np.std(accs)*100:.2f}%")
            print(f"  Mean Test Macro-F1 (Calib)  : {np.mean(cal_f1s):.4f} +- {np.std(cal_f1s):.4f}")

            y_true_oof, y_pred_oof, y_probs_oof, _ = aggregate_predictions(oof_chunks)
            oof_metrics = calculate_metrics(y_true_oof, y_pred_oof, y_probs_oof, num_classes=num_classes)
            print(f"  Pooled OOF ({len(y_true_oof)} patients) -> Macro-F1: {oof_metrics['macro_f1']:.4f} | AUROC: {oof_metrics['auroc']:.4f} | Acc: {oof_metrics['accuracy']*100:.2f}%")
            log_test_results(oof_metrics, os.path.join(output_dir, "final_unseen_test_results.txt"), classes=class_names, header=f"POOLED OOF ({len(y_true_oof)} PATIENTS)")
            print("=" * 75)


if __name__ == "__main__":
    main()
