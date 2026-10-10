import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
import pandas as pd
import torch

def aggregate_predictions(chunk_results):
    """
    Aggregates chunk-level logits to recording-level, then to patient-level.
    """
    df = pd.DataFrame(chunk_results)
    
    # 1. Recording-level aggregation (mean of chunk logits)
    recording_preds = []
    for (pid, rid), group in df.groupby(['patient_id', 'recording_id']):
        rec_logits = np.mean(np.vstack(group['logits'].values), axis=0)
        true_label = group['label'].iloc[0]
        recording_preds.append({
            'patient_id': pid,
            'recording_id': rid,
            'rec_logits': rec_logits,
            'label': true_label
        })
        
    rec_df = pd.DataFrame(recording_preds)
    
    # 2. Patient-level aggregation (mean of recording logits)
    patient_labels = []
    patient_preds = []
    patient_probs = []
    
    for pid, group in rec_df.groupby('patient_id'):
        pat_logits = np.mean(np.vstack(group['rec_logits'].values), axis=0)
        final_pred = np.argmax(pat_logits)
        
        # Convert logits to probabilities for AUROC
        exp_logits = np.exp(pat_logits - np.max(pat_logits))
        probs = exp_logits / np.sum(exp_logits)
        
        true_label = group['label'].iloc[0]
        
        patient_labels.append(true_label)
        patient_preds.append(final_pred)
        patient_probs.append(probs)
        
    return np.array(patient_labels), np.array(patient_preds), np.array(patient_probs)

def calculate_metrics(y_true, y_pred, y_probs, num_classes=4):
    """
    Calculates Macro-F1, Specificity, Sensitivity, and AUROC.
    """
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    
    try:
        # AUROC requires true labels and prediction probabilities
        auroc = roc_auc_score(y_true, y_probs, multi_class='ovr', labels=range(num_classes))
    except ValueError:
        auroc = float('nan') # Can happen if a class is entirely missing in the validation set
    
    sensitivities = []
    specificities = []
    
    for i in range(num_classes):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        sensitivities.append(sensitivity)
        specificities.append(specificity)
        
    accuracy = np.trace(cm) / np.sum(cm) if np.sum(cm) > 0 else 0.0
        
    return {
        'cm': cm,
        'macro_f1': macro_f1,
        'auroc': auroc,
        'accuracy': accuracy,
        'sensitivity_per_class': sensitivities,
        'specificity_per_class': specificities,
        'confusion_matrix': cm
    }

def compute_class_weights(metadata_path, num_classes=4):
    """
    Computes class weights from the training set only.
    """
    column_names = [
        "filename", "patient_id", "recording_id", "channel_id", 
        "label", "split", "chunk_id", "valid_samples"
    ]
    df = pd.read_csv(metadata_path, names=column_names, header=0)
    train_df = df[df['split'] == 'train']
    
    # We need to weight by patient, not by chunk, to avoid bias towards patients with more chunks.
    # So we drop duplicate patient_ids
    patient_df = train_df.drop_duplicates(subset=['patient_id']).copy()
    patient_df['label'] = patient_df['label'].astype(int)
    
    class_counts = patient_df['label'].value_counts().sort_index()
    
    # If some classes are missing in the training set (should not happen), set count to 1 to avoid inf
    counts = np.array([class_counts.get(i, 1) for i in range(num_classes)])
    
    total_patients = len(patient_df)
    
    # Standard inverse frequency weighting
    weights = total_patients / (num_classes * counts)
    
    return torch.FloatTensor(weights)
