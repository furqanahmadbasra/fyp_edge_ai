import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score


def patient_balanced_chunk_weights(metadata: pd.DataFrame, num_classes: int = 4) -> np.ndarray:
    """Give every patient equal weight within a class and every class equal total weight."""
    if metadata.empty:
        raise ValueError("Cannot compute training weights from empty metadata.")

    patient_labels = metadata[["patient_id", "label"]].drop_duplicates()
    if patient_labels["patient_id"].duplicated().any():
        raise ValueError("Each patient must have exactly one label.")

    patient_labels["label"] = patient_labels["label"].astype(int)
    invalid_labels = sorted(set(patient_labels["label"]) - set(range(num_classes)))
    if invalid_labels:
        raise ValueError(f"Training metadata contains invalid labels: {invalid_labels}")
    class_counts = patient_labels["label"].value_counts().reindex(
        range(num_classes), fill_value=0
    )
    missing_classes = class_counts[class_counts == 0].index.tolist()
    if missing_classes:
        raise ValueError(f"Training split is missing classes: {missing_classes}")

    patients_per_class = patient_labels.set_index("patient_id")["label"].map(class_counts)
    class_weight_by_patient = len(patient_labels) / (
        num_classes * patients_per_class.to_numpy(dtype=np.float64)
    )
    chunks_per_patient = metadata.groupby("patient_id")["patient_id"].transform("size")
    weights = class_weight_by_patient[
        patient_labels.set_index("patient_id").index.get_indexer(metadata["patient_id"])
    ] / chunks_per_patient.to_numpy(dtype=np.float64)
    weights /= weights.mean()
    return weights.astype(np.float32)


def _one_label(group: pd.DataFrame, identifier: str) -> int:
    labels = group["label"].astype(int).unique()
    if len(labels) != 1:
        raise ValueError(f"{identifier} contains inconsistent labels: {labels.tolist()}")
    return int(labels[0])


def aggregate_predictions(chunk_results):
    """Average chunks per channel, channels per source recording, then recordings per patient."""
    if not chunk_results:
        raise ValueError("Cannot aggregate predictions: no chunks were evaluated.")

    df = pd.DataFrame(chunk_results)
    required = {"patient_id", "source_recording_id", "channel_id", "logits", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Prediction results are missing fields: {sorted(missing)}")

    channel_results = []
    channel_keys = ["patient_id", "source_recording_id", "channel_id"]
    for (patient_id, source_recording_id, channel_id), group in df.groupby(
        channel_keys, sort=True
    ):
        channel_results.append({
            "patient_id": patient_id,
            "source_recording_id": source_recording_id,
            "channel_id": channel_id,
            "logits": np.mean(np.stack(group["logits"].to_numpy()), axis=0),
            "label": _one_label(group, f"Channel {channel_id} of {source_recording_id}"),
        })

    channel_df = pd.DataFrame(channel_results)
    recording_results = []
    recording_keys = ["patient_id", "source_recording_id"]
    for (patient_id, source_recording_id), group in channel_df.groupby(
        recording_keys, sort=True
    ):
        recording_results.append({
            "patient_id": patient_id,
            "source_recording_id": source_recording_id,
            "logits": np.mean(np.stack(group["logits"].to_numpy()), axis=0),
            "label": _one_label(group, f"Recording {source_recording_id}"),
        })

    recording_df = pd.DataFrame(recording_results)
    patient_results = []
    for patient_id, group in recording_df.groupby("patient_id", sort=True):
        patient_logits = np.mean(np.stack(group["logits"].to_numpy()), axis=0)
        probabilities = torch.softmax(
            torch.as_tensor(patient_logits, dtype=torch.float64), dim=0
        ).numpy()
        patient_results.append((
            _one_label(group, f"Patient {patient_id}"),
            int(np.argmax(patient_logits)),
            probabilities,
            patient_logits,
        ))

    y_true, y_pred, y_probs, patient_logits = zip(*patient_results)
    return (
        np.asarray(y_true),
        np.asarray(y_pred),
        np.asarray(y_probs),
        np.asarray(patient_logits),
    )


def calculate_metrics(y_true, y_pred, y_probs, num_classes=4):
    """
    Computes patient-level Macro-F1, AUROC (One-vs-Rest, weighted/macro),
    overall accuracy, confusion matrix, and per-class Sensitivity & Specificity.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_probs = np.asarray(y_probs)

    # 1. Macro-F1 Score
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # 2. AUROC Score (OVR)
    try:
        if len(np.unique(y_true)) > 1:
            auroc = roc_auc_score(
                y_true,
                y_probs,
                multi_class="ovr",
                average="macro",
                labels=list(range(num_classes)),
            )
        else:
            auroc = 0.0
    except ValueError:
        auroc = 0.0

    # 3. Overall Accuracy
    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0

    # 4. Confusion Matrix (Explicitly 4x4)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # 5. Sensitivity & Specificity per class
    sensitivity_per_class = []
    specificity_per_class = []

    for i in range(num_classes):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fn + fp)

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        sensitivity_per_class.append(float(sens))
        specificity_per_class.append(float(spec))

    return {
        "macro_f1": float(macro_f1),
        "auroc": float(auroc),
        "accuracy": float(accuracy),
        "confusion_matrix": cm,
        "sensitivity_per_class": sensitivity_per_class,
        "specificity_per_class": specificity_per_class,
    }
