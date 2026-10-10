import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import time

# Add code directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from audio.dataset import get_dataloader
from audio.audio_classifier import AudioClassifier
from audio.metrics import compute_class_weights, aggregate_predictions, calculate_metrics

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    
    for batch in dataloader:
        waveform = batch['waveform'].to(device)
        valid_samples = batch['valid_samples'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad(set_to_none=True)
        
        logits, _ = model(waveform, valid_samples)
        loss = criterion(logits, labels)
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        
        # THERMAL THROTTLE: Force the GPU to physically sleep and cool down
        time.sleep(0.5)
        
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    chunk_results = []
    
    with torch.no_grad():
        for batch in dataloader:
            waveform = batch['waveform'].to(device)
            valid_samples = batch['valid_samples'].to(device)
            labels = batch['label'].to(device)
            patient_ids = batch['patient_id']
            # Need to get recording_id from the batch. If not yielded by dataloader directly, we'll handle gracefully.
            # Assuming dataset yields it if it's there.
            recording_ids = batch.get('recording_id', patient_ids) 
            
            logits, _ = model(waveform, valid_samples)
            loss = criterion(logits, labels)
                
            total_loss += loss.item()
            
            logits_np = logits.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            for i in range(len(labels)):
                pid = patient_ids[i].item() if isinstance(patient_ids[i], torch.Tensor) else patient_ids[i]
                rid = recording_ids[i].item() if isinstance(recording_ids[i], torch.Tensor) else recording_ids[i]
                chunk_results.append({
                    'patient_id': pid,
                    'recording_id': rid,
                    'logits': logits_np[i],
                    'label': labels_np[i]
                })
                
    avg_loss = total_loss / len(dataloader)
    y_true, y_pred, y_probs = aggregate_predictions(chunk_results)
    metrics = calculate_metrics(y_true, y_pred, y_probs)
    
    return avg_loss, metrics

def main():
    output_dir, graphs_dir = setup_directories()
    sys.stdout = TerminalLogger(os.path.join(output_dir, "complete_audio_model_train_run_1.txt"))
    seed = 42
    set_seed(seed)
    
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'configs', 'baseline.yaml'))
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    metadata_path = r"C:\0_fyp\project_fyp\data_processed\metadata.csv"
    data_dir = r"C:\0_fyp\project_fyp\data_processed"
    
    if not torch.cuda.is_available():
        print("Error: CUDA is not available. Training the Mamba-3 MIMO kernel requires a CUDA GPU.")
        sys.exit(1)
        
    device = torch.device("cuda:0")
    
    class_weights = compute_class_weights(metadata_path).to(device)
    print(f"Computed Class Weights: {class_weights.cpu().numpy()}")
    
    train_loader = get_dataloader(metadata_path, data_dir, split="train", batch_size=16, shuffle=True, num_workers=2)
    val_loader = get_dataloader(metadata_path, data_dir, split="validation", batch_size=16, shuffle=False, num_workers=2)
    
    model = AudioClassifier(num_classes=4, num_mamba_blocks=4, mimo_rank=1).to(device)

    param_log_file = os.path.join(output_dir, "model_parameters_size.txt")
    log_model_parameters(model, param_log_file)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)
    
    num_epochs = 50
    best_macro_f1 = -1.0
    best_metrics = None
    best_epoch = -1

    history_train_loss = []
    history_val_loss = []
    history_val_macro_f1 = []
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints'))
    log_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'logs'))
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
    print(f"  \033[93mNumber of Classes\033[0m     : \033[96m4\033[0m")
    print(f"  \033[93mBatch Size\033[0m            : \033[92m16 (Eco Mode)\033[0m")
    print(f"  \033[93mPrecision\033[0m             : \033[92mFP32 (Numerically Stable)\033[0m")
    print(f"  \033[93mThermal Throttling\033[0m    : \033[92mActive (0.5s sleep/batch)\033[0m")
    print(f"  \033[93mBase Learning Rate\033[0m    : \033[92m1e-4\033[0m")
    print(f"  \033[93mWeight Decay\033[0m          : \033[92m1e-2\033[0m")
    print(f"  \033[93mOptimizer\033[0m             : \033[92mAdamW\033[0m")
    print(f"  \033[93mTotal Epochs\033[0m          : \033[92m{num_epochs}\033[0m")
    print("\033[96m" + "="*60 + "\033[0m\n")
    
    print("\033[95mStarting FP32 Baseline Training...\033[0m")
    
    with open(log_file_path, 'w') as log_file:
        log_file.write(f"Seed: {seed}\n")
        log_file.write(f"Config: {config}\n")
        log_file.write(f"Class Weights: {class_weights.cpu().numpy()}\n\n")
        
        # Initialize AMP Scaler for Thermal Management
        
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_metrics = validate(model, val_loader, criterion, device)
            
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
            class_names = ["Healthy", "COPD", "Pneumonia", "Others"]
            for i in range(4):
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
                
    # --- Final Training Summary Table ---
    print("\n\n" + "\033[95m" + "="*60)
    print("\033[1m" + f" FINAL TRAINING SUMMARY (BEST EPOCH: {best_epoch:02d}) ".center(60, "="))
    print("="*60 + "\033[0m")
    if best_metrics is not None:
        print(f"  \033[1mBest Patient-Level Macro-F1\033[0m : \033[92m{best_metrics['macro_f1']:.4f}\033[0m")
        print(f"  \033[1mBest AUROC Score\033[0m            : \033[92m{best_metrics['auroc']:.4f}\033[0m")
        print(f"  \033[1mOverall Accuracy\033[0m            : \033[92m{best_metrics.get('accuracy', 0.0)*100:.2f}%\033[0m\n")
        print("  \033[4mFinal Class Performance\033[0m")
        for i in range(4):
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
    test_loader = get_dataloader(metadata_path, data_dir, split="test", batch_size=16, shuffle=False, num_workers=2)
    
    # 2. Load the best saved checkpoint
    best_checkpoint_path = os.path.join(checkpoint_dir, 'best_fp32_baseline.pth')
    if os.path.exists(best_checkpoint_path):
        checkpoint = torch.load(best_checkpoint_path, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  \033[92mSuccessfully loaded Best Model from Epoch {checkpoint['epoch'] + 1}\033[0m")
        
        # 3. Run validation on the test set
        print(f"  \033[93mRunning evaluation on Unseen Test Set...\033[0m\n")
        test_loss, test_metrics = validate(model, test_loader, criterion, device)
        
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
        for i in range(4):
            sens = test_metrics['sensitivity_per_class'][i]
            spec = test_metrics['specificity_per_class'][i]
            row_str = " ".join([f"{int(x):2d}" for x in test_cm[i]])
            print(f"  {class_names[i]:<13} | {sens:.4f}  | {spec:.4f}  | [{row_str} ]")
        print("\033[91m" + "="*60 + "\033[0m\n")
    else:
        print("  \033[91mError: Could not find the best checkpoint to evaluate.\033[0m")

if __name__ == "__main__":
    main()
