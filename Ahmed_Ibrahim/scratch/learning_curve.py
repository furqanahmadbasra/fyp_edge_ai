"""How much does more training data help? Learning curve with gradient-boosted trees on the Colab split
(training = 2018-22 train split plus 2016-17; validation and test unchanged). No PyTorch needed."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, recall_score

DATA = Path(r"D:\Downloads\fyp\data\nhamcs")
RUN = Path(r"D:\Downloads\fyp\runs_from_colab\runs")
VITALS = ["age", "resp_rate", "spo2", "temperature", "heart_rate", "sbp"]
COMPLAINTS = ["cough", "shortness_of_breath", "fever", "chest_pain", "wheeze", "sputum", "haemoptysis",
              "sore_throat", "confusion"]

df = pd.read_csv(DATA / "nhamcs_cohort_2016_2022.csv")
split = json.load(open(RUN / "splits" / "text.json"))
groups = df["patient_id"].astype(str)
extra = df["year"] < 2018
train = (groups.isin(set(split["train"])) | extra).values
test = groups.isin(set(split["test"])).values
y = df["label"].values
X = df[VITALS].copy()
X["male"] = (df["sex"] == "M").astype(float)
for c in COMPLAINTS:
    X[c] = df["complaints"].fillna("").str.contains(c).astype(float)
X["other_symptom"] = (df["chief_complaint"].fillna("") != "").astype(float)

tr = np.flatnonzero(train)
print(f"training rows {len(tr)}, test rows {test.sum()}")
points = []
for frac in (0.0625, 0.125, 0.25, 0.5, 1.0):
    f1s, accs, pneu = [], [], []
    for seed in range(5):
        idx = np.random.default_rng(seed).choice(tr, int(len(tr) * frac), replace=False)
        w = pd.Series(y[idx]).map(lambda c: len(idx) / (4 * max((y[idx] == c).sum(), 1))).values
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed).fit(X.iloc[idx], y[idx], sample_weight=w)
        p = clf.predict(X[test])
        f1s.append(f1_score(y[test], p, average="macro")); accs.append((p == y[test]).mean())
        pneu.append(recall_score(y[test], p, average=None, labels=[1])[0])
    n = len(tr) * frac
    points.append((n, np.mean(f1s)))
    print(f"  {int(n):6d} rows: macro-F1 {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}   acc {np.mean(accs):.3f}   pneumonia recall {np.mean(pneu):.3f}")

n = np.array([p[0] for p in points]); f = np.array([p[1] for p in points])
slope, intercept = np.polyfit(np.log2(n), f, 1)
print(f"\nfitted: macro-F1 = {intercept:.3f} + {slope:.4f} * log2(rows)   (gain per doubling: {slope * 100:.2f} points)")
for mult in (1.5, 2, 3, 5):
    print(f"  {mult:>3}x the current data ({int(len(tr) * mult):6d} rows): predicted macro-F1 {intercept + slope * np.log2(len(tr) * mult):.3f}")
resid = f - (intercept + slope * np.log2(n))
print("fit error (points):", np.round(resid * 100, 2))
