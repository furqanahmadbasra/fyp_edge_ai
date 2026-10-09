import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np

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
        
        optimizer.zero_grad()
        
        logits, _ = model(waveform, valid_samples)
        loss = criterion(logits, labels)
        
        loss.backward()
        
        # Gradient clipping as per roadmap Task 4.4
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
        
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
    
    train_loader = get_dataloader(metadata_path, data_dir, split="train", batch_size=4, shuffle=True, num_workers=0)
    val_loader = get_dataloader(metadata_path, data_dir, split="validation", batch_size=4, shuffle=False, num_workers=0)
    
    model = AudioClassifier(num_classes=4, num_mamba_blocks=4, mimo_rank=4).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    num_epochs = 10
    best_macro_f1 = -1.0
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints'))
    log_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'logs'))
    log_file_path = os.path.join(log_dir, 'experiment_log_fp32_baseline.txt')
    
    # Reset peak memory
    torch.cuda.reset_peak_memory_stats(device)
    
    print("Starting FP32 Baseline Training...")
    
    with open(log_file_path, 'w') as log_file:
        log_file.write(f"Seed: {seed}\n")
        log_file.write(f"Config: {config}\n")
        log_file.write(f"Class Weights: {class_weights.cpu().numpy()}\n\n")
        
        for epoch in range(num_epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_metrics = validate(model, val_loader, criterion, device)
            
            macro_f1 = val_metrics['macro_f1']
            auroc = val_metrics['auroc']
            peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            
            # --- Clinical Output Formatting ---
            print(f"\n" + "="*60)
            print(f" EPOCH {epoch+1:02d} / {num_epochs:02d} ".center(60, "="))
            print(f"="*60)
            print(f"  [Train] Loss: {train_loss:.4f}")
            print(f"  [Valid] Loss: {val_loss:.4f}")
            print(f"  [Hardware] Peak VRAM: {peak_memory:.2f} GB\n")
            
            print(f"  --- Patient-Level Clinical Metrics ---")
            print(f"  Macro-F1 Score : {macro_f1:.4f}")
            print(f"  AUROC          : {auroc:.4f}\n")
            
            print("  Class \t| Sensitivity \t| Specificity")
            print("  -------------------------------------------")
            class_names = ["Healthy", "COPD", "Pneumonia", "Others"]
            for i in range(4):
                sens = val_metrics['sensitivity_per_class'][i]
                spec = val_metrics['specificity_per_class'][i]
                print(f"  {class_names[i]:<13} | {sens:.4f} \t| {spec:.4f}")
            print("="*60)
            # ----------------------------------
            
            log_str = (f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | "
                       f"Val Loss: {val_loss:.4f} | Patient Macro-F1: {macro_f1:.4f} | "
                       f"AUROC: {auroc:.4f} | Peak VRAM: {peak_memory:.2f} GB")
            log_file.write(log_str + "\n")
            
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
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
                print(f"  [!] New Best Model Saved -> {checkpoint_path}")
                print("="*60 + "\n")
                
if __name__ == "__main__":
    main()
