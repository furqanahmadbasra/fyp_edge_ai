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


def robust_aggregate_logits(
    stacked: np.ndarray, method: str = "trimmed_mean", trim_ratio: float = 0.15
) -> np.ndarray:
    """Aggregate chunk or recording logits resisting noise spikes and outliers."""
    if stacked.ndim == 1:
        return stacked
    N = stacked.shape[0]
    if N <= 1:
        return stacked[0]
    if method == "mean" or N <= 2:
        return np.mean(stacked, axis=0)
    if method == "median":
        return np.median(stacked, axis=0)
    if method == "trimmed_mean":
        k = max(1, int(round(N * trim_ratio)))
        if 2 * k >= N:
            k = (N - 1) // 2
        if k == 0:
            return np.mean(stacked, axis=0)
        sorted_logits = np.sort(stacked, axis=0)
        trimmed = sorted_logits[k : N - k]
        return np.mean(trimmed, axis=0)
    raise ValueError(f"Unknown aggregation method: {method}")


def aggregate_predictions(chunk_results, method: str = "trimmed_mean", trim_ratio: float = 0.15):
    """Aggregate chunks per channel, channels per source recording, then recordings per patient using robust trimmed mean."""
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
            "logits": robust_aggregate_logits(
                np.stack(group["logits"].to_numpy()), method=method, trim_ratio=trim_ratio
            ),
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
            "logits": robust_aggregate_logits(
                np.stack(group["logits"].to_numpy()), method=method, trim_ratio=trim_ratio
            ),
            "label": _one_label(group, f"Recording {source_recording_id}"),
        })

    recording_df = pd.DataFrame(recording_results)
    patient_results = []
    for patient_id, group in recording_df.groupby("patient_id", sort=True):
        patient_logits = robust_aggregate_logits(
            np.stack(group["logits"].to_numpy()), method=method, trim_ratio=trim_ratio
        )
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
        np.stack(y_probs),
        np.stack(patient_logits),
    )


def calculate_metrics(y_true, y_pred, y_probs, num_classes=4):
    """Calculate fixed-class Macro-F1, specificity, sensitivity, and AUROC."""
    labels = list(range(num_classes))
    macro_f1 = f1_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if set(np.asarray(y_true).tolist()) == set(labels):
        auroc = roc_auc_score(
            y_true, y_probs, multi_class="ovr", labels=labels
        )
    else:
        auroc = float("nan")

    sensitivities = []
    specificities = []
    for i in labels:
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        sensitivities.append(tp / (tp + fn) if tp + fn else 0.0)
        specificities.append(tn / (tn + fp) if tn + fp else 0.0)

    accuracy = np.trace(cm) / np.sum(cm) if np.sum(cm) else 0.0
    return {
        "cm": cm,
        "macro_f1": macro_f1,
        "auroc": auroc,
        "accuracy": accuracy,
        "sensitivity_per_class": sensitivities,
        "specificity_per_class": specificities,
        "confusion_matrix": cm,
    }
