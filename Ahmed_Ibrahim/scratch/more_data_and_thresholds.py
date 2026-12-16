"""Measures (1) the effect of adding the 2016-2017 NHAMCS years and (2) the effect of tuning decision thresholds,
with gradient-boosted trees on exactly the split of the Colab run. Needs no PyTorch."""

import importlib
import itertools
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

IMPL = Path(r"D:\Downloads\fyp\implementation")
DATA = Path(r"D:\Downloads\fyp\data\nhamcs")
RUN = Path(r"D:\Downloads\fyp\runs_from_colab\runs")
sys.path.insert(0, str(IMPL))
pkg = types.ModuleType("ternary_diagnostic.data")
pkg.__path__ = [str(IMPL / "ternary_diagnostic" / "data")]
sys.modules["ternary_diagnostic.data"] = pkg
import ternary_diagnostic  # noqa: E402,F401

nh = importlib.import_module("ternary_diagnostic.data.nhamcs")
VITALS = ["age", "resp_rate", "spo2", "temperature", "heart_rate", "sbp"]
COMPLAINTS = ["cough", "shortness_of_breath", "fever", "chest_pain", "wheeze", "sputum", "haemoptysis",
              "sore_throat", "confusion"]
NAMES = ["normal", "pneumonia", "copd", "other"]


def features(df):
    X = df[VITALS].copy()
    X["male"] = (df["sex"] == "M").astype(float)
    for c in COMPLAINTS:
        X[c] = df["complaints"].fillna("").str.contains(c).astype(float)
    X["other_symptom"] = (df["chief_complaint"].fillna("") != "").astype(float)
    return X


def fit(X, y, seed):
    w = pd.Series(y).map(lambda c: len(y) / (4 * (y == c).sum())).values
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed).fit(X, y, sample_weight=w)


def macro(y, p):
    return f1_score(y, p, average="macro")


df = pd.read_csv(DATA / "nhamcs_cohort_2018_2022.csv")
splits = json.load(open(RUN / "splits" / "text.json"))
m = {k: df["patient_id"].isin(set(v)).values for k, v in splits.items()}
y = df["label"].values
Xall = features(df)

print("== A. Do the 2016-2017 reason-for-visit codes mean the same thing? (frequency check)")
extra = nh.build_nhamcs_cohort(DATA, years=(2016, 2017))
print("   2016-2017 adult respiratory visits found:", len(extra))
for name, frame in (("2018-2022", df), ("2016-2017", extra)):
    share = frame["complaints"].fillna("").str.get_dummies(";").mean().round(3)
    print(f"   {name}: complaint share  ", {k: float(share.get(k, 0)) for k in ("cough", "shortness_of_breath", "fever", "chest_pain")},
          "| labels", {NAMES[k]: round(float(v), 3) for k, v in frame["label"].value_counts(normalize=True).sort_index().items()})

print("\n== B. More data: train on 2018-22 train split vs. that plus 2016-17 (same test set, 3 seeds)")
Xe, ye = features(extra), extra["label"].values
base, more = [], []
for seed in range(3):
    base.append(macro(y[m["test"]], fit(Xall[m["train"]], y[m["train"]], seed).predict(Xall[m["test"]])))
    Xt = pd.concat([Xall[m["train"]], Xe]); yt = np.concatenate([y[m["train"]], ye])
    more.append(macro(y[m["test"]], fit(Xt, yt, seed).predict(Xall[m["test"]])))
print("   training rows: %d -> %d" % (m["train"].sum(), m["train"].sum() + len(extra)))
print("   macro-F1 without 2016-17: %.3f +/- %.3f" % (np.mean(base), np.std(base)))
print("   macro-F1 with    2016-17: %.3f +/- %.3f   (change %+.3f)" % (np.mean(more), np.std(more), np.mean(more) - np.mean(base)))

print("\n== C. Decision thresholds: scale each class probability, tuned on the VALIDATION split only")
clf = fit(Xall[m["train"]], y[m["train"]], 0)
pv, pt = clf.predict_proba(Xall[m["val"]]), clf.predict_proba(Xall[m["test"]])
yv, ytt = y[m["val"]], y[m["test"]]
grid = [0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5]
best, best_w = macro(yv, pv.argmax(1)), np.ones(4)
for w in itertools.product(grid, repeat=3):          # weight of 'normal' is fixed to 1
    ww = np.array([1.0, *w]); s = macro(yv, (pv * ww).argmax(1))
    if s > best:
        best, best_w = s, ww
print("   chosen class weights [normal, pneumonia, copd, other]:", best_w)
print("   validation macro-F1: %.3f -> %.3f   (this part is fitted, so it is optimistic)" % (macro(yv, pv.argmax(1)), best))
bt, at = macro(ytt, pt.argmax(1)), macro(ytt, (pt * best_w).argmax(1))
print("   TEST macro-F1 (weights never saw it): %.3f -> %.3f   (change %+.3f)" % (bt, at, at - bt))
rb = [float((pt.argmax(1)[ytt == c] == c).mean()) for c in range(4)]
ra = [float(((pt * best_w).argmax(1)[ytt == c] == c).mean()) for c in range(4)]
print("   per-class recall before:", dict(zip(NAMES, np.round(rb, 2))))
print("   per-class recall after :", dict(zip(NAMES, np.round(ra, 2))))
