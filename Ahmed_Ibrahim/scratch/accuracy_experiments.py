"""What would raise text accuracy? Quick experiments with gradient-boosted trees on the same train/test split
as the Colab run (grouped by emergency department). Needs no PyTorch."""

import importlib
import json
import re
import sys
import types
import zipfile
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

CHRONIC = ["ETOHAB", "ALZHD", "ASTHMA", "CANCER", "CEBVD", "CKD", "COPD", "CHF", "CAD", "DEPRN", "DIABTYP1",
           "DIABTYP2", "DIABTYP0", "ESRD", "HPE", "EDHIV", "HYPLIPID", "HTN", "OBESITY", "OSA", "OSTPRSIS", "SUBSTAB"]
COMPLAINTS = ["cough", "shortness_of_breath", "fever", "chest_pain", "wheeze", "sputum", "haemoptysis",
              "sore_throat", "confusion"]
VITALS = ["age", "resp_rate", "spo2", "temperature", "heart_rate", "sbp"]


def chronic_order_ok(year: int) -> bool:
    """The 22 flags sit in columns 152-173 in the listed order (verified in each year's codebook)."""
    pdfs = {2018: "doc18-ed-508.pdf", 2019: "doc19-ed-508.pdf", 2020: "doc20-ed-508.pdf",
            2021: "doc21-ed-508.pdf", 2022: "doc22-ed-508.pdf"}
    t = re.sub(r"\s+", " ", " ".join(p.get_text() for p in pymupdf.open(DATA / "docs" / pdfs[year])))
    names = re.findall(r"\[?([A-Z][A-Z0-9]+)\]", t[t.find("[ALZHD]") - 40: t.find("[NOCHRON]")])
    names = ["ETOHAB"] + [n for n in names if n != "NAME"]  # ETOHAB heads the block (its text precedes [ALZHD])
    return names == CHRONIC


def features(df, chronic=None):
    X = df[VITALS].copy()
    X["male"] = (df["sex"] == "M").astype(float)
    for c in COMPLAINTS:
        X[c] = df["complaints"].fillna("").str.contains(c).astype(float)
    X["other_symptom"] = (df["chief_complaint"].fillna("") != "").astype(float)
    if chronic is not None:
        X = pd.concat([X, chronic], axis=1)
    return X


def evaluate(X, y, masks, rows=None, seed=0):
    tr = np.flatnonzero(masks["train"])
    if rows is not None:
        tr = np.random.default_rng(seed).choice(tr, int(len(tr) * rows), replace=False)
    w = pd.Series(y[tr]).map(lambda c: len(tr) / (4 * (y[tr] == c).sum())).values
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed).fit(X.iloc[tr], y[tr], sample_weight=w)
    te = masks["test"]
    p = clf.predict(X[te])
    return f1_score(y[te], p, average="macro"), (p == y[te]).mean(), recall_score(y[te], p, average=None)


df = pd.read_csv(DATA / "nhamcs_cohort_2018_2022.csv")
splits = json.load(open(RUN / "splits" / "text.json"))
masks = {k: df["patient_id"].isin(set(v)).values for k, v in splits.items()}
y = df["label"].values

print("== 1. does MORE DATA help?  (trees, test macro-F1; same split)")
for frac in ():
    scores = [evaluate(features(df), y, masks, frac, seed=s)[0] for s in range(3)]
    print(f"   {int(frac * 100):3d}% of the training rows: macro-F1 {np.mean(scores):.3f} +/- {np.std(scores):.3f}")

print("\n== 2. how many MORE rows exist? (2016-2017 files, same extraction)")
pass

print("\n== 3. does extra INFORMATION help?  (chronic-condition history flags from the same record)")
layouts = nh.load_layouts()
frames = []
for year in range(2018, 2023):
    assert chronic_order_ok(year), f"unexpected chronic-condition layout in {year}"
    lay = {k: layouts[year][k] for k in ("HOSPCODE", "PATCODE")}
    lay.update({name: [152 + i, 152 + i] for i, name in enumerate(CHRONIC)})
    raw = nh.read_year(nh.find_zip(DATA, year), lay)
    raw["stay_id"] = [int(f"{year}{int(h):04d}{int(p):04d}") for h, p in zip(raw.HOSPCODE, raw.PATCODE)]
    for name in CHRONIC:
        raw[name] = (raw[name].astype(str).str.strip() == "1").astype(float)
    frames.append(raw[["stay_id", *CHRONIC]])
chron = df[["stay_id"]].merge(pd.concat(frames), on="stay_id", how="left")[CHRONIC].fillna(0.0)
print("   share of visits with the flag:", {n: round(float(chron[n].mean()), 3) for n in ("COPD", "ASTHMA", "CHF", "HTN")})
lab0 = pd.Series(y).map(dict(enumerate(["normal", "pneumonia", "copd", "other"])))
for n in ("COPD", "ASTHMA"):
    print(f"   FLAG ORDER CHECK, share with {n} flag by label:", chron[n].groupby(lab0).mean().round(2).to_dict())
names = ["normal", "pneumonia", "copd", "other"]
base = evaluate(features(df), y, masks)
print("   vitals + complaints only      : macro-F1 %.3f  acc %.3f  recall %s" % (base[0], base[1], dict(zip(names, np.round(base[2], 2)))))
subset = chron[["COPD", "ASTHMA", "CHF", "CAD", "DIABTYP2", "OBESITY", "OSA"]]
r1 = evaluate(features(df, subset), y, masks)
print("   + 7 history flags (COPD, asthma, CHF, CAD, diabetes, obesity, OSA): macro-F1 %.3f  acc %.3f  recall %s" % (r1[0], r1[1], dict(zip(names, np.round(r1[2], 2)))))
r2 = evaluate(features(df, chron), y, masks)
print("   + all 22 history flags        : macro-F1 %.3f  acc %.3f  recall %s" % (r2[0], r2[1], dict(zip(names, np.round(r2[2], 2)))))
r3 = evaluate(features(df, chron.drop(columns=["COPD", "ASTHMA"])), y, masks)
print("   comorbidities WITHOUT COPD/asthma flags: macro-F1 %.3f" % r3[0])

print("\n== 4. leakage check: which classes improve, and which flags carry the gain?")
print("   comorbidities WITHOUT COPD/asthma flags: recall %s  acc %.3f" % (dict(zip(names, np.round(r3[2], 2))), r3[1]))
only_other = chron[["CHF", "CAD", "DIABTYP2", "HTN", "OBESITY", "OSA", "CKD"]]
r4 = evaluate(features(df, only_other), y, masks)
print("   only CHF/CAD/diabetes/HTN/obesity/OSA/CKD: macro-F1 %.3f acc %.3f recall %s" % (r4[0], r4[1], dict(zip(names, np.round(r4[2], 2)))))
lab = pd.Series(y).map(dict(enumerate(names)))
print("   share of visits with COPD flag, by label:", chron["COPD"].groupby(lab).mean().round(3).to_dict())
print("   share of visits with CHF flag,  by label:", chron["CHF"].groupby(lab).mean().round(3).to_dict())
print("   share of visits with ASTHMA flag, by label:", chron["ASTHMA"].groupby(lab).mean().round(3).to_dict())
