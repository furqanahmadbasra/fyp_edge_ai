"""Facts about the NHAMCS text cohort, read from the cohort file."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(r"D:\Downloads\fyp\data\nhamcs")
RUN = Path(r"D:\Downloads\fyp\runs_from_colab\runs")
NAMES = {0: "normal", 1: "pneumonia", 2: "copd", 3: "other_respiratory"}
df = pd.read_csv(DATA / "nhamcs_cohort_2016_2022.csv")
df["cls"] = df["label"].map(NAMES)
df["complaints"] = df["complaints"].fillna("")
df["codes"] = df["icd_codes"].fillna("")
print("rows", len(df), "| columns", list(df.columns))

print("\n== 1. what is one row: visits per year and class share per year (%)")
tab = pd.crosstab(df["year"], df["cls"], normalize="index").round(3) * 100
tab["visits"] = df.groupby("year").size()
print(tab[["visits", "normal", "pneumonia", "copd", "other_respiratory"]].to_string())

print("\n== 2. how a visit got into the cohort (adult + respiratory complaint code and/or respiratory J-diagnosis)")
has_comp = df["complaints"].str.contains("cough|shortness|wheeze|sputum|haemoptysis|sore_throat")
has_j = df["codes"].str.contains(r"(?:^|;)J\d")
print(pd.crosstab(has_comp.map({True: "respiratory complaint", False: "no respiratory complaint"}),
                  has_j.map({True: "J-diagnosis", False: "no J-diagnosis"}), margins=True).to_string())

print("\n== 3. what is inside each class: most common 3-character ICD-10 codes among its visits (share of the class's visits)")
for cls in NAMES.values():
    sub = df[df["cls"] == cls]
    counts = Counter(c.split(":")[0][:3] for s in sub["codes"] for c in set(s.split(";")) if c)
    top = ", ".join(f"{k} {100 * v / len(sub):.0f}%" for k, v in counts.most_common(8))
    print(f"  {cls:18s} n={len(sub):5d} | {top}")
j = Counter(c.split(":")[0][:3] for s in df[df['cls'] == 'other_respiratory']['codes'] for c in set(s.split(';')) if c.startswith('J'))
print("  'other' J-codes:", ", ".join(f"{k} {v}" for k, v in j.most_common(8)))

print("\n== 4. what the model reads: missing % per field by period, and tokens")
df["period"] = np.where(df["year"] < 2018, "2016-17 (new, train only)", "2018-22 (original)")
cols = ["age", "resp_rate", "spo2", "temperature", "heart_rate", "sbp"]
print((df.groupby("period")[cols].apply(lambda g: g.isna().mean() * 100).round(1)).to_string())
print("age (adults only): median", df["age"].median(), "| share >= 65:", round(100 * (df["age"] >= 65).mean(), 1), "%",
      "| female:", round(100 * (df["sex"] == "F").mean(), 1), "%")
for c in ["cough", "shortness_of_breath", "fever", "chest_pain", "wheeze"]:
    print(f"  complaint '{c}': 2016-17 {100 * df[df.year < 2018]['complaints'].str.contains(c).mean():.0f}% | 2018-22 {100 * df[df.year >= 2018]['complaints'].str.contains(c).mean():.0f}%")

print("\n== 5. how the data is divided (the run's saved split)")
split = json.load(open(RUN / "splits" / "text.json"))
g = df["patient_id"].astype(str)
for name in ("train", "val", "test"):
    m = g.isin(set(split[name]))
    if name == "train":
        m = m | (df["year"] < 2018)
    sub = df[m]
    print(f"  {name:5s} {len(sub):6d} visits, {sub['patient_id'].nunique():4d} emergency departments | " +
          ", ".join(f"{k} {100 * v:.0f}%" for k, v in sub['cls'].value_counts(normalize=True).items()))

print("\n== 6. real example rows (public, de-identified), two per class")
show = ["year", "age", "sex", "resp_rate", "spo2", "temperature", "heart_rate", "sbp", "complaints", "icd_codes"]
for cls in NAMES.values():
    print(f"-- {cls}")
    print(df[df["cls"] == cls].sample(2, random_state=3)[show].to_string(index=False))
