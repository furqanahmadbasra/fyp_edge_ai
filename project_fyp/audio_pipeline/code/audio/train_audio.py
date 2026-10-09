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
            
            logits, _ = model(waveform, valid_samples)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            # Store chunk results for patient-level aggregation
            logits_np = logits.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            for i in range(len(labels)):
                chunk_results.append({
                    'patient_id': patient_ids[i].item() if isinstance(patient_ids[i], torch.Tensor) else patient_ids[i],
                    'logits': logits_np[i],
                    'label': labels_np[i]
                })
                
    avg_loss = total_loss / len(dataloader)
    
    # Aggregate to patient level
    y_true, y_pred = aggregate_predictions(chunk_results)
    metrics = calculate_metrics(y_true, y_pred)
    
    return avg_loss, metrics

def main():
    # 4.2 Set fixed random seed
    seed = 42
    set_seed(seed)
    
    # Load Config
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'configs', 'baseline.yaml'))
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    metadata_path = r"C:\0_fyp\project_fyp\data_processed\metadata.csv"
    data_dir = r"C:\0_fyp\project_fyp\data_processed"
    
    # Ensure CUDA is available since Mamba-3 MIMO requires it
    if not torch.cuda.is_available():
        print("Error: CUDA is not available. Training the Mamba-3 MIMO kernel requires a CUDA GPU.")
        sys.exit(1)
        
    device = torch.device("cuda:0")
    
    # 4.3 Compute class weights from training split
    class_weights = compute_class_weights(metadata_path).to(device)
    print(f"Computed Class Weights: {class_weights.cpu().numpy()}")
    
    # Create DataLoaders
    train_loader = get_dataloader(metadata_path, data_dir, split="train", batch_size=4, shuffle=True, num_workers=0)
    val_loader = get_dataloader(metadata_path, data_dir, split="validation", batch_size=4, shuffle=False, num_workers=0)
    
    # Initialize Model
    model = AudioClassifier(num_classes=4, num_mamba_blocks=4, mimo_rank=4).to(device)
    
    # 4.4 First optimizer setup
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    num_epochs = 10
    best_macro_f1 = -1.0
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints'))
    
    print("Starting FP32 Baseline Training...")
    
    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        macro_f1 = val_metrics['macro_f1']
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Patient Macro-F1: {macro_f1:.4f}")
        
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            checkpoint_path = os.path.join(checkpoint_dir, 'best_fp32_baseline.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_macro_f1': best_macro_f1,
                'seed': seed
            }, checkpoint_path)
            print(f" --> Saved new best model to {checkpoint_path}")

if __name__ == "__main__":
    main()
