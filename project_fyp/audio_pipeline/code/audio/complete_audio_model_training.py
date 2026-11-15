import os
import sys
import ctypes

# --- Thermal & CPU Throttling Safeguards ---
# Restrict CPU threads to 2 so your 13th Gen Intel Core i7 doesn't overheat all 16 cores at 115W
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

# Set process priority to Below Normal on Windows to reduce aggressive Turbo Boost heat spikes
try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

import re
import datetime
import yaml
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

import audio.mamba3  # Enforces 20x fast vectorized scan monkey-patch across all Mamba-3 layers
from audio.dataset import get_dataloader
from audio.audio_classifier import AudioClassifier
from audio.metrics import aggregate_predictions, calculate_metrics, calculate_calibrated_metrics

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
        # Strip ANSI escape codes for clean text file readability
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
    p_fast = count_params(model.encoder.frontend.fast_cnn1) + count_params(model.encoder.frontend.fast_cnn2) + count_params(model.encoder.frontend.fast_cnn3)
    p_slow = count_params(model.encoder.frontend.slow_cnn1) + count_params(model.encoder.frontend.slow_cnn2) + count_params(model.encoder.frontend.slow_cnn3)
    p_fusion = count_params(model.encoder.frontend.fusion_conv) + count_params(model.encoder.frontend.fusion_norm)
    p_proj = count_params(model.encoder.feature_proj)
    mamba_params = sum(count_params(block) for block in model.encoder.mamba_blocks)
    p_attn_pool = count_params(model.encoder.attn_pool)
    p_class = count_params(model.classifier)
    total_params = p_sinc + p_fast + p_slow + p_fusion + p_proj + mamba_params + p_attn_pool + p_class
    size_mb = (total_params * 4) / (1024 * 1024)

    with open(filepath, "a", encoding='utf-8') as f:
        f.write(f"=== RUN AT: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.write(f"1. SincNet (80 Mel Learnable Bandpass Filters) : {p_sinc:>10,}\n")
        f.write(f"2. Fast Stream CNN (k=3 for 15ms Crackles)     : {p_fast:>10,}\n")
        f.write(f"3. Slow Stream CNN (k=9 for 2-3s Wheezes)      : {p_slow:>10,}\n")
        f.write(f"4. Multi-Scale Channel Fusion Layer (192-dim)  : {p_fusion:>10,}\n")
        f.write(f"5. Linear Feature Projection Head (256-dim)    : {p_proj:>10,}\n")
        f.write(f"6. Mamba-3 SSM Blocks ({len(model.encoder.mamba_blocks)} layers with RoPE) : {mamba_params:>10,}\n")
        f.write(f"7. Temporal Attention Pooling Layer            : {p_attn_pool:>10,}\n")
        f.write(f"8. Final Classifier Layer (Dense 3-class)      : {p_class:>10,}\n")
        f.write(f"---\n")
        f.write(f"TOTAL SUM (Trainable Parameters)               : {total_params:>10,}\n")
        f.write(f"Estimated File Size (FP32)                     : {size_mb:>9.2f} MB\n\n")

def log_test_results(metrics, filepath, classes=None):
    if classes is None:
        classes = ["Healthy", "COPD", "Pneumonia"]
    cm = metrics.get('confusion_matrix', np.zeros((len(classes), len(classes))))
    sens_list = metrics.get('sensitivity_per_class', [0.0]*len(classes))
    spec_list = metrics.get('specificity_per_class', [0.0]*len(classes))
    prec_list = metrics.get('precision_per_class', [0.0]*len(classes))
    f1_list = metrics.get('f1_per_class', [0.0]*len(classes))

    with open(filepath, "a", encoding='utf-8') as f:
        f.write("=" * 95 + "\n")
        f.write(f"CLINICAL TEST RUN EVALUATION AT: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 95 + "\n\n")
        f.write(f"Macro-F1 Score   : {metrics.get('macro_f1', 0.0):.4f}\n")
        f.write(f"Multiclass AUROC : {metrics.get('auroc', 0.0):.4f}\n")
        f.write(f"Overall Accuracy : {metrics.get('accuracy', 0.0)*100:.2f}%\n\n")
        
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
    use_balanced_sampler=False,
    epoch_idx=1,
    total_epochs=25,
):
    if thermal_pause_seconds < 0:
        raise ValueError("thermal_pause_seconds must be non-negative.")

    model.train()
    total_loss = 0.0
    total_batches = len(dataloader)
    
    for batch_idx, batch in enumerate(dataloader, start=1):
        waveform = batch['waveform'].to(device)
        valid_samples = batch['valid_samples'].to(device)
        labels = batch['label'].to(device)
        sample_weights = batch['loss_weight'].to(device=device, dtype=torch.float32)
        
        optimizer.zero_grad(set_to_none=True)
        
        logits, _ = model(waveform, valid_samples)
        per_chunk_loss = criterion(logits, labels)
        if use_balanced_sampler:
            loss = per_chunk_loss.mean()
        else:
            loss = (per_chunk_loss * sample_weights).mean()
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        
        optimizer.step()

        if thermal_pause_seconds > 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            time.sleep(thermal_pause_seconds)

        total_loss += loss.item()

        # Print progress every 50 batches and at the final batch of the epoch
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
    metrics = calculate_metrics(y_true, y_pred, y_probs, num_classes=num_classes)
    metrics['y_true'] = y_true
    metrics['y_probs'] = y_probs
    patient_logits_tensor = torch.as_tensor(patient_logits, device=device, dtype=torch.float32)
    labels_tensor = torch.as_tensor(y_true, device=device, dtype=torch.long)
    avg_loss = F.cross_entropy(patient_logits_tensor, labels_tensor).item()
    
    return avg_loss, metrics

def main():
    class_names = ["Healthy", "COPD", "Pneumonia"]
    output_dir, graphs_dir = setup_directories()
    sys.stdout = TerminalLogger(os.path.join(output_dir, "complete_audio_model_train_run_1.txt"))
    seed = 42
    set_seed(seed)
    
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'configs', 'baseline.yaml'))
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    # Dynamic dataset resolution: prioritize combined multi-dataset (ICBHI + KAUH + TR)
    combined_meta = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed_combined', 'metadata.csv'))
    combined_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed_combined'))
    single_meta = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed', 'metadata.csv'))
    single_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data_processed'))
    
    if os.path.exists(combined_meta) and os.path.isdir(combined_dir):
        metadata_path = combined_meta
        data_dir = combined_dir
        print(f"  \033[92m[Dataset Configuration]\033[0m Loaded COMBINED multi-dataset (ICBHI + KAUH + TR): {metadata_path}")
    elif os.path.exists(single_meta) and os.path.isdir(single_dir):
        metadata_path = single_meta
        data_dir = single_dir
        print(f"  \033[93m[Dataset Configuration]\033[0m Using fallback single dataset (ICBHI): {metadata_path}")
    else:
        metadata_path = r"C:\0_fyp\project_fyp\audio_pipeline\data_processed_combined\metadata.csv"
        data_dir = r"C:\0_fyp\project_fyp\audio_pipeline\data_processed_combined"
    
    if not torch.cuda.is_available():
        print("Error: CUDA is not available. Training the Mamba-3 MIMO kernel requires a CUDA GPU.")
        sys.exit(1)
        
    device = torch.device("cuda:0")
    
    audio_config = config["audio"]
    sinc_config = config["sincnet"]
    cnn_config = config["cnn"]
    mamba_config = config["mamba"]
    model_config = config["model"]
    training_config = config["training"]
    num_classes = int(model_config["num_classes"])
    expected_samples = int(audio_config["sample_rate"] * audio_config["window_seconds"])
    if expected_samples != int(audio_config["input_samples"]):
        raise ValueError(
            "Configured input_samples must equal sample_rate * window_seconds."
        )
    if int(audio_config["channels"]) != 1:
        raise ValueError("The current dataset/model path supports mono input only.")
    if not bool(sinc_config["mel_init"]):
        raise ValueError("The Sinc frontend currently requires Mel initialization.")
    if int(mamba_config["d_model"]) != int(model_config["embedding_dim"]):
        raise ValueError("Mamba d_model must equal model embedding_dim.")
    if config["pooling"]["method"] not in ("masked_mean", "attention"):
        raise ValueError(
            f"The current encoder supports 'masked_mean' or 'attention' pooling, got {config['pooling']['method']}."
        )
    if num_classes != len(class_names):
        raise ValueError(f"The configured model num_classes ({num_classes}) must match class_names ({len(class_names)}).")
    if training_config["precision"].lower() != "fp32":
        raise ValueError("This training implementation currently supports FP32 only.")

    augmentation_config = training_config["augmentation"]
    dataset_options = {
        "target_sr": int(audio_config["sample_rate"]),
        "target_samples": int(audio_config["input_samples"]),
        "num_classes": num_classes,
        "highpass_cutoff_hz": float(training_config.get("highpass_cutoff_hz", 100.0)),
        "noise_probability": float(augmentation_config["noise_probability"]),
        "gain_probability": float(augmentation_config["gain_probability"]),
        "shift_probability": float(augmentation_config["shift_probability"]),
        "max_shift_samples": int(augmentation_config["max_shift_samples"]),
        "pneumonia_time_stretch_probability": float(augmentation_config.get("pneumonia_time_stretch_probability", 0.4)),
        "pneumonia_pitch_shift_probability": float(augmentation_config.get("pneumonia_pitch_shift_probability", 0.4)),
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

    model = AudioClassifier(
        num_classes=num_classes,
        embedding_dim=int(model_config["embedding_dim"]),
        input_samples=int(audio_config["input_samples"]),
        sample_rate=int(audio_config["sample_rate"]),
        sinc_filters=int(sinc_config["filters"]),
        sinc_kernel_size=int(sinc_config["kernel_size"]),
        sinc_stride=int(sinc_config["stride"]),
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
        dropout=float(model_config["dropout"]),
    ).to(device)

    param_log_file = os.path.join(output_dir, "model_parameters_size.txt")
    log_model_parameters(model, param_log_file)
    
    # Optimizer parameter splitting: 2D weights get weight_decay, 1D/SSM parameters get 0.0
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or any(kw in name for kw in ['bias', 'norm', 'A_log', 'D_param', 'dt_bias', 'B_bias', 'C_bias', 'low_hz', 'band_hz']):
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
    criterion = nn.CrossEntropyLoss(reduction="none")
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
    log_file_path = os.path.join(log_dir, 'experiment_log_fp32_baseline.txt')
    
    # Reset peak memory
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
        print(f"  \033[93mTraining Device\033[0m : \033[91mCPU (WARNING: CUDA not found!)\033[0m")
    print("\033[96m" + "="*60 + "\033[0m\n")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("\033[96m" + "="*60)
    print("\033[1m MODEL & HYPERPARAMETERS SUMMARY ".center(60, "="))
    print("="*60 + "\033[0m")
    print(f"  \033[93mTotal Parameters\033[0m      : \033[96m{total_params:,}\033[0m")
    print(f"  \033[93mTrainable Parameters\033[0m  : \033[96m{trainable_params:,}\033[0m")
    print(f"  \033[93mAudio Configuration\033[0m   : \033[96m16kHz | 5s Chunks (80,000 samples)\033[0m")
    print(f"  \033[93mNumber of Classes\033[0m     : \033[96m{num_classes}\033[0m")
    print(f"  \033[93mBatch Size\033[0m            : \033[92m16 (Eco Mode)\033[0m")
    print(f"  \033[93mPrecision\033[0m             : \033[92mFP32 (Numerically Stable)\033[0m")
    thermal_pause_seconds = float(training_config["thermal_pause_seconds"])
    if thermal_pause_seconds < 0:
        raise ValueError("training.thermal_pause_seconds must be non-negative.")
    sampler_desc = "Balanced Mini-Batch (WeightedRandomSampler)" if balanced_sampler else "Random Shuffle"
    print(
        f"  \033[93mThermal Pause\033[0m          : "
        f"\033[92m{thermal_pause_seconds:g}s after each training batch\033[0m"
    )
    print(f"  \033[93mBatch Sampler\033[0m          : \033[92m{sampler_desc}\033[0m")
    print(f"  \033[93mBase Learning Rate\033[0m    : \033[92m{training_config['learning_rate']}\033[0m")
    print(f"  \033[93mWeight Decay\033[0m          : \033[92m{training_config['weight_decay']}\033[0m")
    print(f"  \033[93mOptimizer\033[0m             : \033[92mAdamW\033[0m")
    print(f"  \033[93mTotal Epochs\033[0m          : \033[92m{num_epochs}\033[0m")
    print("\033[96m" + "="*60 + "\033[0m\n")
    
    print("\033[95mStarting FP32 Baseline Training...\033[0m")
    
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
                epoch_idx=epoch + 1,
                total_epochs=num_epochs,
            )
            val_loss, val_metrics = validate(model, val_loader, device, num_classes=num_classes)
            
            history_train_loss.append(train_loss)
            history_val_loss.append(val_loss)
            history_val_macro_f1.append(val_metrics['macro_f1'])
            
            epoch_time = time.time() - epoch_start
            current_lr = optimizer.param_groups[0]['lr']
            
            macro_f1 = val_metrics['macro_f1']
            auroc = val_metrics['auroc']
            accuracy = val_metrics.get('accuracy', 0.0)
            cm = val_metrics['confusion_matrix']
            peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            
            # --- Clinical Output Formatting ---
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
            # ----------------------------------
            
            log_str = (f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | "
                       f"Val Loss: {val_loss:.4f} | Patient Macro-F1: {macro_f1:.4f} | "
                       f"AUROC: {auroc:.4f} | Peak VRAM: {peak_memory:.2f} GB")
            log_file.write(log_str + "\n")
            
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_metrics = val_metrics
                best_epoch = epoch + 1
                checkpoint_path = os.path.join(checkpoint_dir, 'best_fp32_baseline.pth')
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
                
    # --- Final Training Summary Table ---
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
    
    # 1. Load the test dataset
    test_loader = get_dataloader(
        metadata_path,
        data_dir,
        split="test",
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
        num_workers=int(training_config["num_workers"]),
        **dataset_options,
    )
    
    # 2. Load the best saved checkpoint
    best_checkpoint_path = os.path.join(checkpoint_dir, 'best_fp32_baseline.pth')
    if os.path.exists(best_checkpoint_path):
        try:
            checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  \033[92mSuccessfully loaded Best Model from Epoch {checkpoint['epoch'] + 1}\033[0m")
        
        # 3. Run validation on the test set
        print(f"  \033[93mRunning evaluation on Unseen Test Set...\033[0m\n")
        _, test_metrics = validate(model, test_loader, device, num_classes=num_classes)
        
        test_macro_f1 = test_metrics['macro_f1']
        test_auroc = test_metrics['auroc']
        test_accuracy = test_metrics.get('accuracy', 0.0)
        test_cm = test_metrics['confusion_matrix']
        
        print("\033[91m" + "="*60)
        print("\033[1m FINAL UNSEEN TEST SET RESULTS (STANDARD ARGMAX) \033[0m\033[91m".center(60 + 8, "="))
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

        # Calibrated Threshold Evaluation (Step 1 in Roadmap)
        calib_metrics = calculate_calibrated_metrics(
            test_metrics['y_true'], test_metrics['y_probs'], pneumonia_threshold=0.25, num_classes=num_classes
        )
        print("\033[93m" + "="*60)
        print("\033[1m CLINICAL RISK-CALIBRATED RESULTS (Pneumonia τ >= 0.25) \033[0m\033[93m".center(60 + 8, "="))
        print("="*60 + "\033[0m")
        print(f"  \033[1mCalibrated Macro-F1\033[0m : \033[92m{calib_metrics['macro_f1']:.4f}\033[0m")
        print(f"  \033[1mCalibrated Accuracy\033[0m : \033[92m{calib_metrics['accuracy']*100:.2f}%\033[0m\n")
        print("  \033[4mClass\033[0m         | \033[4mSens.\033[0m   | \033[4mSpec.\033[0m   | \033[4mConfusion (Predicted)\033[0m")
        for i in range(num_classes):
            sens = calib_metrics['sensitivity_per_class'][i]
            spec = calib_metrics['specificity_per_class'][i]
            row_str = " ".join([f"{int(x):2d}" for x in calib_metrics['confusion_matrix'][i]])
            print(f"  {class_names[i]:<13} | {sens:.4f}  | {spec:.4f}  | [{row_str} ]")
        print("\033[93m" + "="*60 + "\033[0m\n")

        # Log test results to final_unseen_test_results.txt (append mode)
        test_log_file = os.path.join(output_dir, "final_unseen_test_results.txt")
        log_test_results(test_metrics, test_log_file, classes=class_names)
    else:
        print("  \033[91mError: Could not find the best checkpoint to evaluate.\033[0m")

    # ==========================================
    # FINAL PHASE: GENERATE AND SAVE GRAPHS
    # ==========================================
    try:
        epochs_range = list(range(1, len(history_train_loss) + 1))

        # 1. Loss Curve
        plt.figure(figsize=(10, 5))
        plt.plot(epochs_range, history_train_loss, label='Train Loss', color='blue', linewidth=2)
        plt.plot(epochs_range, history_val_loss, label='Validation Loss', color='red', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training and Validation Loss Curve', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'loss_curve.png'), dpi=300)
        plt.close()

        # 2. Macro-F1 Curve
        plt.figure(figsize=(10, 5))
        plt.plot(epochs_range, history_val_macro_f1, label='Val Macro-F1', color='green', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Macro-F1 Score', fontsize=12)
        plt.title('Validation Macro-F1 Score Across Epochs', fontsize=14)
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
