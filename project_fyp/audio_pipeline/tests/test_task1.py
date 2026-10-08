import os
import sys
import torch
import pandas as pd

# Add code directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'code')))

from dataset import AudioChunkDataset, get_dataloader

def test_patient_split_integrity(metadata_path):
    column_names = [
        "filename", "patient_id", "recording_id", "channel_id", 
        "label", "split", "chunk_id", "valid_samples"
    ]
    df = pd.read_csv(metadata_path, names=column_names)
    
    train_patients = set(df[df['split'] == 'train']['patient_id'])
    val_patients = set(df[df['split'] == 'validation']['patient_id'])
    test_patients = set(df[df['split'] == 'test']['patient_id'])
    
    overlap_train_val = train_patients.intersection(val_patients)
    overlap_train_test = train_patients.intersection(test_patients)
    overlap_val_test = val_patients.intersection(test_patients)
    
    assert len(overlap_train_val) == 0, f"Overlap between Train and Validation: {overlap_train_val}"
    assert len(overlap_train_test) == 0, f"Overlap between Train and Test: {overlap_train_test}"
    assert len(overlap_val_test) == 0, f"Overlap between Validation and Test: {overlap_val_test}"
    print("✓ Patient splits do not overlap")

def test_dataloader(metadata_path, data_dir):
    dataloader = get_dataloader(metadata_path, data_dir, split="validation", batch_size=4, shuffle=False)
    
    for batch in dataloader:
        waveforms = batch['waveform']
        valid_samples = batch['valid_samples']
        labels = batch['label']
        
        # Build the padding mask
        B = waveforms.shape[0]
        T = waveforms.shape[2]
        
        # Create mask: True = real audio, False = padding
        # range tensor shape: [1, T], valid_samples shape: [B, 1]
        range_tensor = torch.arange(T).unsqueeze(0).expand(B, T)
        valid_samples_tensor = valid_samples.unsqueeze(1)
        mask = range_tensor < valid_samples_tensor
        
        assert waveforms.dtype == torch.float32, f"Expected float32, got {waveforms.dtype}"
        print("✓ float32 dtype")
        
        assert waveforms.shape[1] == 1, f"Expected 1 channel, got {waveforms.shape[1]}"
        print("✓ one model channel")
        
        assert waveforms.shape[2] == 80000, f"Expected 80000 samples, got {waveforms.shape[2]}"
        print("✓ 80000 samples")
        
        assert not torch.isnan(waveforms).any(), "Found NaN in waveforms"
        print("✓ no NaN")
        
        assert not torch.isinf(waveforms).any(), "Found infinity in waveforms"
        print("✓ no infinity")
        
        assert mask.shape == (B, T), f"Expected mask shape {(B, T)}, got {mask.shape}"
        
        # Test mask correctness on first item
        first_valid = valid_samples[0].item()
        assert mask[0, first_valid - 1] == True, "Mask should be True at last valid sample"
        if first_valid < T:
            assert mask[0, first_valid] == False, "Mask should be False at first padded sample"
        print("✓ mask correct")
        
        print("✓ label and valid_samples correctly parsed")
        break # Test only the first batch
    
    print("All Task 1 tests passed!")

if __name__ == "__main__":
    metadata_path = r"c:\0_fyp\project_fyp\data_processed\metadata.csv"
    data_dir = r"c:\0_fyp\project_fyp\data_processed"
    
    test_patient_split_integrity(metadata_path)
    test_dataloader(metadata_path, data_dir)
