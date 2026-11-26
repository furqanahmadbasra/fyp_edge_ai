import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score


def patient_balanced_chunk_weights(
    metadata: pd.DataFrame,
    num_classes: int | None = None,
    dampen_power: float = 1.0,
    max_patient_ratio: float | None = None,
) -> np.ndarray:
    """
    Compute chunk sampling weights with exact class parity (sum_c = 1/K).
    When dampen_power < 1.0 (e.g. 0.5) and/or max_patient_ratio is set (e.g. 8.0),
    weights are dampened and capped WITHIN each class first before normalizing class sums,
    preventing rare-patient extreme oversampling while keeping mini-batches class-balanced.
    """
    if metadata.empty:
        raise ValueError("Cannot compute training weights from empty metadata.")

    patient_labels = metadata[["patient_id", "label"]].drop_duplicates()
    if patient_labels["patient_id"].duplicated().any():
        raise ValueError("Each patient must have exactly one label.")

    patient_labels["label"] = patient_labels["label"].astype(int)
    if num_classes is None:
        num_classes = int(patient_labels["label"].max()) + 1
    invalid_labels = sorted(set(patient_labels["label"]) - set(range(num_classes)))
    if invalid_labels:
        raise ValueError(f"Training metadata contains invalid labels: {invalid_labels}")
    class_counts = patient_labels["label"].value_counts().reindex(
        range(num_classes), fill_value=0
    )
    missing_classes = class_counts[class_counts == 0].index.tolist()
    if missing_classes:
        raise ValueError(f"Training split is missing classes: {missing_classes}")

    chunks_per_patient = metadata.groupby("patient_id")["patient_id"].transform("size").to_numpy(dtype=np.float64)
    labels_arr = metadata["label"].to_numpy(dtype=np.int64)
    weights = np.zeros(len(metadata), dtype=np.float64)

    for c in range(num_classes):
        mask = labels_arr == c
        raw = 1.0 / np.power(chunks_per_patient[mask], dampen_power)
        if max_patient_ratio is not None and max_patient_ratio > 1.0:
            med = float(np.median(raw))
            half = float(np.sqrt(max_patient_ratio))
            raw = np.clip(raw, med / half, med * half)
        raw_sum = raw.sum()
        if raw_sum <= 0:
            raise ValueError(f"Class {c} produced non-positive weight sum.")
        weights[mask] = (raw / raw_sum) / float(num_classes)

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
        np.stack(y_probs),
        np.stack(patient_logits),
    )


def calculate_metrics(y_true, y_pred, y_probs, num_classes: int | None = None):
    """Calculate fixed-class Macro-F1, specificity, sensitivity, and AUROC."""
    if num_classes is None:
        if y_probs is not None and len(y_probs) > 0 and hasattr(y_probs[0], '__len__'):
            num_classes = len(y_probs[0])
        else:
            num_classes = 4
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
    precisions = []
    f1_per_class = []
    for i in labels:
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        f1_c = (2.0 * prec * sens) / (prec + sens) if (prec + sens) else 0.0
        sensitivities.append(float(sens))
        specificities.append(float(spec))
        precisions.append(float(prec))
        f1_per_class.append(float(f1_c))

    accuracy = np.trace(cm) / np.sum(cm) if np.sum(cm) else 0.0
    return {
        "cm": cm,
        "macro_f1": float(macro_f1),
        "auroc": float(auroc),
        "accuracy": float(accuracy),
        "sensitivity_per_class": sensitivities,
        "specificity_per_class": specificities,
        "precision_per_class": precisions,
        "f1_per_class": f1_per_class,
        "confusion_matrix": cm,
    }


def calculate_calibrated_metrics(y_true, y_probs, pneumonia_threshold: float = 0.25, num_classes: int | None = None):
    """
    Evaluates patient-level predictions using a risk-calibrated threshold for Pneumonia (class 2)
    instead of naive argmax, reflecting clinical diagnostic risk.
    """
    y_pred_calibrated = []
    for probs in y_probs:
        if len(probs) >= 3 and probs[2] >= pneumonia_threshold:
            y_pred_calibrated.append(2)
        else:
            y_pred_calibrated.append(int(np.argmax(probs[:2])))
    res = calculate_metrics(y_true, y_pred_calibrated, y_probs, num_classes=num_classes)
    res["y_pred_calibrated"] = np.asarray(y_pred_calibrated)
    res["threshold"] = float(pneumonia_threshold)
    return res


def calibrate_pneumonia_threshold(
    y_true,
    y_probs,
    candidate_thresholds=None,
    num_classes: int | None = None,
):
    """
    Tune the Pneumonia decision threshold tau* strictly on validation probabilities
    to maximize Validation Macro-F1 (with Pneumonia F1 & closeness to 0.30 as tie-breakers).
    """
    if candidate_thresholds is None:
        candidate_thresholds = np.linspace(0.10, 0.60, 51)

    best_tau = 0.30
    best_metrics = None
    best_key = (-1.0, -1.0, -1e9)

    for tau in candidate_thresholds:
        tau_f = float(round(float(tau), 4))
        metrics = calculate_calibrated_metrics(
            y_true, y_probs, pneumonia_threshold=tau_f, num_classes=num_classes
        )
        pneu_f1 = metrics["f1_per_class"][2] if len(metrics["f1_per_class"]) >= 3 else 0.0
        key = (metrics["macro_f1"], pneu_f1, -abs(tau_f - 0.30))
        if key > best_key:
            best_key = key
            best_tau = tau_f
            best_metrics = metrics

    return best_tau, best_metrics
