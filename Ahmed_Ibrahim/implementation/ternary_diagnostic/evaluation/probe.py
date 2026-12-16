"""Can the dataset be recognised from the embedding? A dataset-shortcut check shared by the image and audio reports."""

from __future__ import annotations

import numpy as np


def source_probe(embeddings, sources, groups) -> dict | None:
    """Cross-validated linear probe predicting the dataset of each sample from its embedding. Groups (patients) never
    straddle a fold. Balanced accuracy far above chance means the embedding carries the dataset, so a good diagnosis
    score could partly come from dataset style (device, bandwidth, image style) rather than from disease."""
    embeddings, sources, groups = np.asarray(embeddings), list(sources), np.asarray(groups)
    names = sorted(set(sources))
    if len(names) < 2:
        return None
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    y = np.asarray([names.index(s) for s in sources])
    folds = max(2, min(5, len(set(groups.tolist()))))
    predictions = np.zeros_like(y)
    for train, test in GroupKFold(n_splits=folds).split(embeddings, y, groups):
        if len(set(y[train].tolist())) < 2:
            predictions[test] = y[train][0]
            continue
        scaler = StandardScaler().fit(embeddings[train])
        model = LogisticRegression(max_iter=1000).fit(scaler.transform(embeddings[train]), y[train])
        predictions[test] = model.predict(scaler.transform(embeddings[test]))
    return {"datasets": names, "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "chance": 1.0 / len(names)}
