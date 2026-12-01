"""Gradient-boosted trees on the same triage fields (XGBoost, or scikit-learn if XGBoost is absent)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..constants import NUM_CLASSES
from ..models.text.tokenizer import COMPLAINT_TOKENS, OTHER_COMPLAINT, ClinicalTokenizer, TriageRecord, sex_token

FEATURE_NAMES = ("age", "resp_rate", "spo2", "temperature_c", "heart_rate", "sbp", "sex_male",
                 *COMPLAINT_TOKENS, OTHER_COMPLAINT)


def triage_features(records: Sequence[TriageRecord], tokenizer: ClinicalTokenizer | None = None) -> np.ndarray:
    """Raw cleaned values (NaN when missing) plus complaint indicators; trees handle missing values."""
    tokenizer = tokenizer or ClinicalTokenizer()
    rows = []
    for record in records:
        values = tokenizer.clean(record)
        sex = sex_token(record.sex)
        complaints = set(tokenizer.complaints(record))
        rows.append([
            *(np.nan if values[k] is None else values[k] for k in
              ("age", "resp_rate", "spo2", "temperature_c", "heart_rate", "sbp")),
            np.nan if sex is None else float(sex == "sex_male"),
            *(float(c in complaints) for c in (*COMPLAINT_TOKENS, OTHER_COMPLAINT)),
        ])
    return np.asarray(rows, dtype=np.float32)


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    weights = np.where(counts > 0, len(y) / (np.maximum(counts, 1) * (counts > 0).sum()), 0.0)
    return weights[y]


class TabularBaseline:
    def __init__(self, backend: str = "auto", seed: int = 42) -> None:
        if backend == "auto":
            try:
                import xgboost  # noqa: F401

                backend = "xgboost"
            except ImportError:
                backend = "sklearn"
        self.backend = backend
        self.seed = seed
        self.model = None

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> TabularBaseline:
        y = np.asarray(y, dtype=np.int64)
        weights = _balanced_weights(y)
        if self.backend == "xgboost":
            from xgboost import XGBClassifier

            self.model = XGBClassifier(
                n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                objective="multi:softprob", num_class=NUM_CLASSES, tree_method="hist", random_state=self.seed,
                eval_metric="mlogloss", early_stopping_rounds=30 if x_val is not None else None,
            )
            eval_set = [(x_val, y_val)] if x_val is not None else None
            self.model.fit(x, y, sample_weight=weights, eval_set=eval_set, verbose=False)
        elif self.backend == "sklearn":
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.model = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, early_stopping=True,
                                                        validation_fraction=0.15, random_state=self.seed)
            self.model.fit(x, y, sample_weight=weights)
        else:
            raise ValueError(f"unknown backend {self.backend!r}")
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Probabilities over all four classes, even if a class was absent from training."""
        proba = self.model.predict_proba(x)
        out = np.zeros((len(x), NUM_CLASSES))
        out[:, np.asarray(self.model.classes_, dtype=np.int64)] = proba
        return out
