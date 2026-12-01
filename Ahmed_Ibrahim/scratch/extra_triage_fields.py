"""Would other fields known at triage raise accuracy? Trees on the Colab split; no PyTorch needed."""

import importlib
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, recall_score

IMPL = Path(r"D:\Downloads\fyp\implementation")
DATA = Path(r"D:\Downloads\fyp\data\nhamcs")
RUN = Path(r"D:\Downloads\fyp\runs_from_colab\runs")
sys.path.insert(0, str(IMPL))
pkg = types.ModuleType("ternary_diagnostic.data")
pkg.__path__ = [str(IMPL / "ternary_diagnostic" / "data")]
sys.modules["ternary_diagnostic.data"] = pkg
import ternary_diagnostic  # noqa: E402,F401

nh = importlib.import_module("ternary_diagnostic.data.nhamcs")
EXTRA = ["ARREMS", "PAINSCALE", "IMMEDR", "ARRTIME"]
ENTRY = re.compile(r"(\d+) (\d+) (\d+)(?:\s?-+\s?(\d+))? \[([A-Z0-9]+)\]")
DOCS = {2018: "doc18-ed-508.pdf", 2019: "doc19-ed-508.pdf", 2020: "doc20-ed-508.pdf", 2021: "doc21-ed-508.pdf",
        2022: "doc22-ed-508.pdf"}
VITALS = ["age", "resp_rate", "spo2", "temperature", "heart_rate", "sbp"]
COMPLAINTS = ["cough", "shortness_of_breath", "fever", "chest_pain", "wheeze", "sputum", "haemoptysis",
              "sore_throat", "confusion"]
NAMES = ["normal", "pneumonia", "copd", "other"]

df = pd.read_csv(DATA / "nhamcs_cohort_2018_2022.csv")
layouts = nh.load_layouts()
frames = []
for year, pdf in DOCS.items():
    t = re.sub(r"\s+", " ", " ".join(p.get_text() for p in pymupdf.open(DATA / "docs" / pdf)))
    lay = {k: layouts[year][k] for k in ("HOSPCODE", "PATCODE")}
    for item, length, start, end, name in ENTRY.findall(t):
        if name in EXTRA and name not in lay:
            lay[name] = [int(start), int(end) if end else int(start)]
    raw = nh.read_year(nh.find_zip(DATA, year), lay)
    raw["stay_id"] = [int(f"{year}{int(h):04d}{int(p):04d}") for h, p in zip(raw.HOSPCODE, raw.PATCODE)]
    for name in EXTRA:
        raw[name] = pd.to_numeric(raw[name], errors="coerce")
        raw.loc[raw[name] < 0, name] = np.nan
    frames.append(raw[["stay_id", *EXTRA]])
extra = df[["stay_id"]].merge(pd.concat(frames), on="stay_id", how="left")[EXTRA]
print("ranges:", {n: (float(extra[n].min()), float(extra[n].max())) for n in EXTRA}, "| missing %:", extra.isna().mean().round(2).to_dict())

splits = json.load(open(RUN / "splits" / "text.json"))
m = {k: df["patient_id"].isin(set(v)).values for k, v in splits.items()}
y = df["label"].values
X = df[VITALS].copy()
X["male"] = (df["sex"] == "M").astype(float)
for c in COMPLAINTS:
    X[c] = df["complaints"].fillna("").str.contains(c).astype(float)
X["other_symptom"] = (df["chief_complaint"].fillna("") != "").astype(float)


def score(Xf, seeds=3):
    out = []
    for s in range(seeds):
        tr = m["train"]
        w = pd.Series(y[tr]).map(lambda c: tr.sum() / (4 * (y[tr] == c).sum())).values
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=s).fit(Xf[tr], y[tr], sample_weight=w)
        p = clf.predict(Xf[m["test"]])
        out.append((f1_score(y[m["test"]], p, average="macro"), (p == y[m["test"]]).mean()))
    return np.mean(out, axis=0)



amb = (extra["ARREMS"] == 1).astype(float).where(extra["ARREMS"].notna())
pain = pd.cut(extra["PAINSCALE"], [-1, 0, 3, 6, 10], labels=False).astype(float)          # none / mild / moderate / severe
acu = extra["IMMEDR"].where(extra["IMMEDR"].between(1, 5))
acu = pd.cut(acu, [0, 2, 3, 5], labels=False).astype(float)                                 # 1-2 / 3 / 4-5
B = pd.DataFrame({"ambulance": amb, "pain_band": pain, "acuity_band": acu})
print("banded value shares:", {c: B[c].value_counts(normalize=True, dropna=False).round(2).sort_index().to_dict() for c in B})
print("baseline (vitals + complaints)                      macro-F1 %.3f  acc %.3f" % tuple(score(X)))
for cols in (["ambulance"], ["acuity_band"], ["pain_band"], ["ambulance", "acuity_band"], ["ambulance", "pain_band"],
             ["acuity_band", "pain_band"], ["ambulance", "acuity_band", "pain_band"]):
    print("  + %-40s macro-F1 %.3f  acc %.3f" % ("+".join(cols), *score(pd.concat([X, B[cols]], axis=1))))
