import os
import sys
import re
import datetime
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import numpy as np
import time
import matplotlib.pyplot as plt

# Ensure parent directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from audio_architecture_mutation_3.dataset import get_dataloader
    from audio_architecture_mutation_3.transformer_alone_classifier import (
        AudioTransformerAloneClassifier,
    )
    from audio_architecture_mutation_3.metrics import (
        aggregate_predictions,
        calculate_metrics,
    )
except ImportError:
    from dataset import get_dataloader
    from transformer_alone_classifier import AudioTransformerAloneClassifier
    from metrics import aggregate_predictions, calculate_metrics


class TerminalLogger(object):
    """
    Tees stdout so that everything printed to the terminal is also saved into a log file.
    Automatically strips ANSI color escape codes before saving to disk.
    """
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
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "outputs")
    graphs_dir = os.path.join(output_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    return output_dir, graphs_dir


def log_model_parameters(model, filepath):
    def count_params(module):
        return sum(p.numel() for p in module.parameters())

    p_patch = count_params(model.encoder.patch_embed)
    p_pos = model.encoder.pos_embed.numel()
    block_params = [count_params(b) for b in model.encoder.blocks]
    p_norm = count_params(model.encoder.final_norm)
    p_class = count_params(model.classifier)
    total_params = p_patch + p_pos + sum(block_params) + p_norm + p_class
    size_mb = (total_params * 4) / (1024 * 1024)

    with open(filepath, "a", encoding='utf-8') as f:
        f.write(f"=== RUN AT: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.write(f"Architecture: Audio Transformer Mutation 3 (No SincNet, No CNNs, No Mamba)\n")
        f.write(f"1. Audio Patch Linear Projection (Patch Size: {model.encoder.patch_size}): {p_patch:,}\n")
        f.write(f"2. Positional Embeddings: {p_pos:,}\n")
        for idx, p_b in enumerate(block_params, start=1):
            f.write(f"3.{idx} Pre-LN Transformer Block {idx}: {p_b:,}\n")
        f.write(f"4. Final LayerNorm: {p_norm:,}\n")
        f.write(f"5. Final Classifier Layer (Dense): {p_class:,}\n")
        f.write(f"---\n")
        f.write(f"TOTAL SUM (Trainable Parameters): {total_params:,}\n")
        f.write(f"Estimated File Size (FP32): {size_mb:.2f} MB\n\n")


def log_test_results(metrics, filepath):
    with open(filepath, "a", encoding='utf-8') as f:
        f.write(f"=== TEST RUN AT: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.write(f"Architecture   : Audio Transformer (Mutation 3)\n")
        f.write(f"Macro-F1 Score : {metrics['macro_f1']:.4f}\n")
        f.write(f"AUROC Score    : {metrics['auroc']:.4f}\n")
        f.write(f"Overall Acc.   : {metrics.get('accuracy', 0.0)*100:.2f}%\n\n")
        f.write("Class Performance (Sensitivity | Specificity):\n")
        classes = ["Healthy", "COPD", "Pneumonia", "Others"]
        cm = metrics.get('confusion_matrix', [])
        for i, class_name in enumerate(classes):
            sens = metrics.get('sensitivity_per_class', [0]*4)[i]
            spec = metrics.get('specificity_per_class', [0]*4)[i]
            row_str = str(cm[i].tolist()) if len(cm) > i else "[]"
            f.write(f"  {class_name:<13} | Sens: {sens:.4f} | Spec: {spec:.4f} | CM: {row_str}\n")
        f.write("\n")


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
    thermal_pause_seconds=0.25,
    use_balanced_sampler=False,
):
    if thermal_pause_seconds < 0:
        raise ValueError("thermal_pause_seconds must be non-negative.")

    model.train()
    total_loss = 0.0

    for batch in dataloader:
        waveform = batch['waveform'].to(device)
        valid_samples = batch['valid_samples'].to(device)
        labels = batch['label'].to(device)
        sample_weights = batch['loss_weight'].to(device=device, dtype=torch.float32)

        # In-place gradient release: preserves laptop memory & reduces memory controller heat
        optimizer.zero_grad(set_to_none=True)

        logits, _ = model(waveform, valid_samples)
        per_chunk_loss = criterion(logits, labels)
        if use_balanced_sampler:
            loss = per_chunk_loss.mean()
        else:
            loss = (per_chunk_loss * sample_weights).mean()

        loss.backward()

        # Gradient clipping: prevents exploding gradients & computational runaway
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        optimizer.step()

        # Thermal pause: forces GPU queue synchronization and rests the GPU/VRMs
        if thermal_pause_seconds > 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            time.sleep(thermal_pause_seconds)

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate(model, dataloader, device):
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
                source_id = source_recording_ids[i]
                channel_id = channel_ids[i]
                chunk_results.append({
                    'patient_id': pid,
                    'source_recording_id': source_id,
                    'channel_id': channel_id,
                    'logits': logits_np[i],
                    'label': labels_np[i]
                })

    y_true, y_pred, y_probs, patient_logits = aggregate_predictions(chunk_results)
    metrics = calculate_metrics(y_true, y_pred, y_probs)
    patient_logits_tensor = torch.as_tensor(patient_logits, device=device, dtype=torch.float32)
    labels_tensor = torch.as_tensor(y_true, device=device, dtype=torch.long)
    avg_loss = F.cross_entropy(patient_logits_tensor, labels_tensor).item()

    return avg_loss, metrics


def main():
    class_names = ["Healthy", "COPD", "Pneumonia", "Others"]
    output_dir, graphs_dir = setup_directories()
    sys.stdout = TerminalLogger(os.path.join(output_dir, "complete_audio_model_train_run_1.txt"))
    seed = 42
    set_seed(seed)

    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'config_mutation3.yaml'))
    if not os.path.exists(config_path):
        config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'configs', 'baseline.yaml'))

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    combined_meta = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed_combined', 'metadata.csv'))
    combined_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed_combined'))
    if os.path.exists(combined_meta) and os.path.isdir(combined_dir):
        metadata_path = combined_meta
        data_dir = combined_dir
    else:
        metadata_path = r"C:\0_fyp\project_fyp\data_processed\metadata.csv"
        data_dir = r"C:\0_fyp\project_fyp\data_processed"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    audio_config = config["audio"]
    patch_config = config.get("patch_embed", {"patch_size": 80, "patch_stride": 80})
    trans_config = config["transformer"]
    model_config = config["model"]
    training_config = config["training"]
    num_classes = int(model_config["num_classes"])
    expected_samples = int(audio_config["sample_rate"] * audio_config["window_seconds"])

    if expected_samples != int(audio_config["input_samples"]):
        raise ValueError("Configured input_samples must equal sample_rate * window_seconds.")
    if int(audio_config["channels"]) != 1:
        raise ValueError("The current dataset/model path supports mono input only.")
    if num_classes != 4:
        raise ValueError("The configured model must match the four mapped diagnosis classes.")

    augmentation_config = training_config["augmentation"]
    dataset_options = {
        "target_sr": int(audio_config["sample_rate"]),
        "target_samples": int(audio_config["input_samples"]),
        "noise_probability": float(augmentation_config["noise_probability"]),
        "gain_probability": float(augmentation_config["gain_probability"]),
        "shift_probability": float(augmentation_config["shift_probability"]),
        "max_shift_samples": int(augmentation_config["max_shift_samples"]),
    }
    balanced_sampler = bool(training_config.get("balanced_sampler", True))
    train_loader = get_dataloader(
        metadata_path,
        data_dir,
        split="train",
        batch_size=int(training_config["batch_size"]),
        shuffle=not balanced_sampler,
        num_workers=int(training_config["num_workers"]),
        balanced_sampler=balanced_sampler,
        **dataset_options,
    )
    val_loader = get_dataloader(
        metadata_path,
        data_dir,
        split="validation",
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
        num_workers=int(training_config["num_workers"]),
        **dataset_options,
    )

    model = AudioTransformerAloneClassifier(
        num_classes=num_classes,
        embedding_dim=int(trans_config["embedding_dim"]),
        input_samples=int(audio_config["input_samples"]),
        sample_rate=int(audio_config["sample_rate"]),
        patch_size=int(patch_config["patch_size"]),
        patch_stride=int(patch_config["patch_stride"]),
        num_layers=int(trans_config.get("num_layers", 3)),
        nhead=int(trans_config.get("nhead", 4)),
        dim_feedforward=int(trans_config.get("dim_feedforward", 512)),
        encoder_dropout=float(trans_config.get("encoder_dropout", 0.1)),
        classifier_dropout=float(trans_config.get("classifier_dropout", 0.3)),
    ).to(device)

    param_log_file = os.path.join(output_dir, "model_parameters_size.txt")
    log_model_parameters(model, param_log_file)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )

    # Lesson learned: Label smoothing prevents overconfidence on noisy/composite classes
    label_smoothing = float(training_config.get("label_smoothing", 0.1))
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction="none")

    num_epochs = int(training_config["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=float(training_config["min_learning_rate"]),
    )

    best_macro_f1 = -1.0
    best_metrics = None
    best_epoch = -1

    history_train_loss = []
    history_val_loss = []
    history_val_macro_f1 = []
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints'))
    log_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'logs'))
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, 'experiment_log_transformer_alone_mutation3.txt')

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print("\n" + "\033[96m" + "="*60)
    print("\033[1m" + " SYSTEM DIAGNOSTICS & HARDWARE CHECK ".center(60, "="))
    print("="*60 + "\033[0m")
    print(f"  \033[93mPyTorch Version\033[0m : {torch.__version__}")
    if torch.cuda.is_available():
        print(f"  \033[93mTraining Device\033[0m : \033[92mGPU (CUDA)\033[0m")
        print(f"  \033[93mCUDA Version\033[0m    : {torch.version.cuda}")
        print(f"  \033[93mGPU Name\033[0m        : \033[96m{torch.cuda.get_device_name(device)}\033[0m")
        print(f"  \033[93mGPU Capability\033[0m  : {torch.cuda.get_device_capability(device)[0]}.{torch.cuda.get_device_capability(device)[1]}")
    else:
        print(f"  \033[93mTraining Device\033[0m : \033[91mCPU\033[0m")
    print("\033[96m" + "="*60 + "\033[0m\n")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\033[96m" + "="*60)
    print("\033[1m MODEL & HYPERPARAMETERS SUMMARY (AUDIO TRANSFORMER) ".center(60, "="))
    print("="*60 + "\033[0m")
    print(f"  \033[93mArchitecture\033[0m          : \033[96mAudio Transformer Mutation 3 (No SincNet, No CNNs, No Mamba)\033[0m")
    print(f"  \033[93mTransformer Layers\033[0m    : \033[96m{trans_config['num_layers']} (Heads: {trans_config['nhead']}, FFN: {trans_config['dim_feedforward']})\033[0m")
    print(f"  \033[93mPatch Size / Stride\033[0m   : \033[96m{patch_config['patch_size']} / {patch_config['patch_stride']}\033[0m")
    print(f"  \033[93mTotal Parameters\033[0m      : \033[96m{total_params:,}\033[0m")
    print(f"  \033[93mTrainable Parameters\033[0m  : \033[96m{trainable_params:,}\033[0m")
    print(f"  \033[93mAudio Configuration\033[0m   : \033[96m16kHz | 5s Chunks (80,000 samples)\033[0m")
    print(f"  \033[93mNumber of Classes\033[0m     : \033[96m4\033[0m")
    print(f"  \033[93mBatch Size\033[0m            : \033[92m16 (Eco Mode)\033[0m")
    print(f"  \033[93mPrecision\033[0m             : \033[92mFP32 (Numerically Stable)\033[0m")
    print(f"  \033[93mLabel Smoothing\033[0m       : \033[92m{label_smoothing} (Stabilizes composite 'Others' class)\033[0m")
    thermal_pause_seconds = float(training_config.get("thermal_pause_seconds", 0.25))
    sampler_desc = "Balanced Mini-Batch (WeightedRandomSampler)" if balanced_sampler else "Random Shuffle"
    print(f"  \033[93mThermal Pause\033[0m         : \033[92m{thermal_pause_seconds:g}s after each training batch\033[0m")
    print(f"  \033[93mBatch Sampler\033[0m         : \033[92m{sampler_desc}\033[0m")
    print(f"  \033[93mBase Learning Rate\033[0m    : \033[92m1e-4\033[0m")
    print(f"  \033[93mWeight Decay\033[0m          : \033[92m1e-2\033[0m")
    print(f"  \033[93mOptimizer\033[0m             : \033[92mAdamW\033[0m")
    print(f"  \033[93mTotal Epochs\033[0m          : \033[92m{num_epochs}\033[0m")
    print("\033[96m" + "="*60 + "\033[0m\n")

    print("\033[95mStarting Audio Transformer FP32 Training...\033[0m")

    with open(log_file_path, 'w') as log_file:
        log_file.write(f"Seed: {seed}\n")
        log_file.write(f"Config: {config}\n")
        log_file.write(f"Sampler: {sampler_desc}\n\n")

        for epoch in range(num_epochs):
            epoch_start = time.time()

            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                max_grad_norm=float(training_config["max_grad_norm"]),
                thermal_pause_seconds=thermal_pause_seconds,
                use_balanced_sampler=balanced_sampler,
            )
            val_loss, val_metrics = validate(model, val_loader, device)

            history_train_loss.append(train_loss)
            history_val_loss.append(val_loss)
            history_val_macro_f1.append(val_metrics['macro_f1'])

            epoch_time = time.time() - epoch_start
            current_lr = optimizer.param_groups[0]['lr']

            macro_f1 = val_metrics['macro_f1']
            auroc = val_metrics['auroc']
            accuracy = val_metrics.get('accuracy', 0.0)
            cm = val_metrics['confusion_matrix']
            peak_memory = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                if device.type == "cuda"
                else 0.0
            )

            # Clinical Output Formatting
            print(f"\n\033[94m" + "="*60)
            print(f"\033[1m EPOCH {epoch+1:02d} / {num_epochs:02d} \033[0m\033[94m".center(60 + 8, "="))
            print(f"="*60 + "\033[0m")
            print(f"  \033[90m[Train]\033[0m Loss: \033[93m{train_loss:.4f}\033[0m \t\t \033[90m[Time]\033[0m \033[96m{epoch_time:.1f}s\033[0m")
            print(f"  \033[90m[Valid]\033[0m Loss: \033[93m{val_loss:.4f}\033[0m \t\t \033[90m[L.R.]\033[0m \033[93m{current_lr:.1e}\033[0m")
            print(f"  \033[90m[Hardware]\033[0m Peak VRAM: \033[96m{peak_memory:.2f} GB\033[0m\n")

            print(f"  \033[1m--- Patient-Level Clinical Metrics ---\033[0m")
            print(f"  Macro-F1 Score : \033[92m{macro_f1:.4f}\033[0m")
            print(f"  AUROC          : \033[92m{auroc:.4f}\033[0m")
            print(f"  Overall Acc.   : \033[92m{accuracy*100:.2f}%\033[0m\n")

            print("  \033[4mClass\033[0m         | \033[4mSens.\033[0m   | \033[4mSpec.\033[0m   | \033[4mConfusion (Predicted)\033[0m")
            for i in range(num_classes):
                sens = val_metrics['sensitivity_per_class'][i]
                spec = val_metrics['specificity_per_class'][i]
                row_str = " ".join([f"{int(x):2d}" for x in cm[i]])
                print(f"  {class_names[i]:<13} | {sens:.4f}  | {spec:.4f}  | [{row_str} ]")
            print("\033[94m" + "="*60 + "\033[0m")

            log_str = (f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | "
                       f"Val Loss: {val_loss:.4f} | Patient Macro-F1: {macro_f1:.4f} | "
                       f"AUROC: {auroc:.4f} | Peak VRAM: {peak_memory:.2f} GB")
            log_file.write(log_str + "\n")

            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_metrics = val_metrics
                best_epoch = epoch + 1
                checkpoint_path = os.path.join(checkpoint_dir, 'best_transformer_alone.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_macro_f1': best_macro_f1,
                    'auroc': auroc,
                    'seed': seed,
                    'config': config
                }, checkpoint_path)
                print(f"  \033[92m[!] New Best Model Saved -> {checkpoint_path}\033[0m")
                print("\033[94m" + "="*60 + "\033[0m\n")

            scheduler.step()

    # Final Training Summary Table
    print("\n\n" + "\033[95m" + "="*60)
    print("\033[1m" + f" FINAL TRAINING SUMMARY (BEST EPOCH: {best_epoch:02d}) ".center(60, "="))
    print("="*60 + "\033[0m")
    if best_metrics is not None:
        print(f"  \033[1mBest Patient-Level Macro-F1\033[0m : \033[92m{best_metrics['macro_f1']:.4f}\033[0m")
        print(f"  \033[1mBest AUROC Score\033[0m            : \033[92m{best_metrics['auroc']:.4f}\033[0m")
        print(f"  \033[1mOverall Accuracy\033[0m            : \033[92m{best_metrics.get('accuracy', 0.0)*100:.2f}%\033[0m\n")
        print("  \033[4mFinal Class Performance\033[0m")
        for i in range(num_classes):
            sens = best_metrics['sensitivity_per_class'][i]
            spec = best_metrics['specificity_per_class'][i]
            print(f"  {class_names[i]:<13} -> Sensitivity: {sens:.4f} | Specificity: {spec:.4f}")
    print("\033[95m" + "="*60 + "\033[0m\n")

    # ==========================================
    # FINAL PHASE: TEST SET EVALUATION
    # ==========================================
    print("\n\033[96m" + "="*60)
    print("\033[1m LOADING BEST MODEL FOR FINAL TEST SET EVALUATION ".center(60, "="))
    print("="*60 + "\033[0m")

    test_loader = get_dataloader(
        metadata_path,
        data_dir,
        split="test",
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
        num_workers=int(training_config["num_workers"]),
        **dataset_options,
    )

    best_checkpoint_path = os.path.join(checkpoint_dir, 'best_transformer_alone.pth')
    if os.path.exists(best_checkpoint_path):
        checkpoint = torch.load(best_checkpoint_path, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  \033[92mSuccessfully loaded Best Model from Epoch {checkpoint['epoch'] + 1}\033[0m")

        print(f"  \033[93mRunning evaluation on Unseen Test Set...\033[0m\n")
        _, test_metrics = validate(model, test_loader, device)

        test_macro_f1 = test_metrics['macro_f1']
        test_auroc = test_metrics['auroc']
        test_accuracy = test_metrics.get('accuracy', 0.0)
        test_cm = test_metrics['confusion_matrix']

        print("\033[91m" + "="*60)
        print("\033[1m FINAL UNSEEN TEST SET RESULTS \033[0m\033[91m".center(60 + 8, "="))
        print("="*60 + "\033[0m")
        print(f"  \033[1mTest Patient-Level Macro-F1\033[0m : \033[92m{test_macro_f1:.4f}\033[0m")
        print(f"  \033[1mTest AUROC Score\033[0m            : \033[92m{test_auroc:.4f}\033[0m")
        print(f"  \033[1mTest Overall Accuracy\033[0m       : \033[92m{test_accuracy*100:.2f}%\033[0m\n")
        print("  \033[4mClass\033[0m         | \033[4mSens.\033[0m   | \033[4mSpec.\033[0m   | \033[4mConfusion (Predicted)\033[0m")
        for i in range(num_classes):
            sens = test_metrics['sensitivity_per_class'][i]
            spec = test_metrics['specificity_per_class'][i]
            row_str = " ".join([f"{int(x):2d}" for x in test_cm[i]])
            print(f"  {class_names[i]:<13} | {sens:.4f}  | {spec:.4f}  | [{row_str} ]")
        print("\033[91m" + "="*60 + "\033[0m\n")

        test_log_file = os.path.join(output_dir, "final_unseen_test_results.txt")
        log_test_results(test_metrics, test_log_file)
    else:
        print("  \033[91mError: Could not find the best checkpoint to evaluate.\033[0m")

    # Generate and save graphs
    try:
        epochs_range = list(range(1, len(history_train_loss) + 1))

        # Loss Curve
        plt.figure(figsize=(10, 5))
        plt.plot(epochs_range, history_train_loss, label='Train Loss', color='blue', linewidth=2)
        plt.plot(epochs_range, history_val_loss, label='Validation Loss', color='red', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Audio Transformer: Training and Validation Loss Curve', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'loss_curve.png'), dpi=300)
        plt.close()

        # Macro-F1 Curve
        plt.figure(figsize=(10, 5))
        plt.plot(epochs_range, history_val_macro_f1, label='Val Macro-F1', color='green', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Macro-F1 Score', fontsize=12)
        plt.title('Audio Transformer: Validation Macro-F1 Score Across Epochs', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'macro_f1_curve.png'), dpi=300)
        plt.close()

        print(f"  \033[92m[+] Successfully generated and saved training graphs to: {graphs_dir}\033[0m\n")
    except Exception as e:
        print(f"  \033[91m[-] Note: Could not generate graphs: {e}\033[0m\n")


if __name__ == "__main__":
    main()
