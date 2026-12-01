"""What can a triage record legitimately support? Trees on v2 tokens plus optional extra inputs, 2018-2022 visits only
(the years whose codebooks list the chronic-condition and triage fields). Selection on validation; test shown for
reporting. No PyTorch needed."""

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
from sklearn.metrics import accuracy_score, f1_score, recall_score

IMPL = Path(r"D:\Downloads\fyp\implementation")
DATA = Path(r"D:\Downloads\fyp\data\nhamcs")
RUN = Path(r"D:\Downloads\fyp\runs_from_colab\runs")
sys.path.insert(0, str(IMPL))
torch = types.ModuleType("torch")
torch.long, torch.float32 = "long", "float32"
torch.tensor = lambda data, dtype=None: list(data)
dm = types.ModuleType("torch.utils.data")
dm.Dataset, dm.get_worker_info = object, (lambda: None)
sys.modules.update({"torch": torch, "torch.utils": types.ModuleType("torch.utils"), "torch.utils.data": dm})
for name in ("ternary_diagnostic.models", "ternary_diagnostic.models.text", "ternary_diagnostic.data"):
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(IMPL / Path(*name.split(".")))]
    sys.modules[name] = pkg
import ternary_diagnostic  # noqa: E402,F401

td = importlib.import_module("ternary_diagnostic.data.text_datasets")
tk = importlib.import_module("ternary_diagnostic.models.text.tokenizer")
nh = importlib.import_module("ternary_diagnostic.data.nhamcs")
for n in ("torch", "torch.utils", "torch.utils.data"):
    sys.modules.pop(n, None)

CHRONIC = ["ETOHAB", "ALZHD", "ASTHMA", "CANCER", "CEBVD", "CKD", "COPD", "CHF", "CAD", "DEPRN", "DIABTYP1",
           "DIABTYP2", "DIABTYP0", "ESRD", "HPE", "EDHIV", "HYPLIPID", "HTN", "OBESITY", "OSA", "OSTPRSIS", "SUBSTAB"]
DOCS = {2018: "doc18-ed-508.pdf", 2019: "doc19-ed-508.pdf", 2020: "doc20-ed-508.pdf", 2021: "doc21-ed-508.pdf",
        2022: "doc22-ed-508.pdf"}
ENTRY = re.compile(r"(\d+) (\d+) (\d+)(?:\s?-+\s?(\d+))? \[([A-Z0-9]+)\]")

df = td.load_cohort(DATA / "nhamcs_cohort_2016_2022.csv")
df = df[df["year"] >= 2018].reset_index(drop=True)
layouts = nh.load_layouts()
flag_frames, extra_frames = [], []
for year, pdf in DOCS.items():
    t = re.sub(r"\s+", " ", " ".join(p.get_text() for p in pymupdf.open(DATA / "docs" / pdf)))
    names = re.findall(r"\[?([A-Z][A-Z0-9]+)\]", t[t.find("[ALZHD]") - 40: t.find("[NOCHRON]")])
    assert ["ETOHAB"] + [n for n in names if n != "NAME"] == CHRONIC, f"chronic flag order differs in {year}"
    lay = {k: layouts[year][k] for k in ("HOSPCODE", "PATCODE")}
    lay.update({name: [152 + i, 152 + i] for i, name in enumerate(CHRONIC)})
    for item, length, start, end, name in ENTRY.findall(t):
        if name in ("ARREMS", "PAINSCALE", "IMMEDR") and name not in lay:
            lay[name] = [int(start), int(end) if end else int(start)]
    raw = nh.read_year(nh.find_zip(DATA, year), lay)
    raw["stay_id"] = [int(f"{year}{int(h):04d}{int(p):04d}") for h, p in zip(raw.HOSPCODE, raw.PATCODE)]
    for name in CHRONIC:
        raw[name] = (raw[name].astype(str).str.strip() == "1").astype(float)
    for name in ("ARREMS", "PAINSCALE", "IMMEDR"):
        raw[name] = pd.to_numeric(raw[name], errors="coerce")
        raw.loc[raw[name] < 0, name] = np.nan
    flag_frames.append(raw[["stay_id", *CHRONIC, "ARREMS", "PAINSCALE", "IMMEDR"]])
extra = df[["stay_id"]].merge(pd.concat(flag_frames), on="stay_id", how="left")

split = json.load(open(RUN / "splits" / "text.json"))
groups = df["patient_id"].astype(str)
train = groups.isin(set(split["train"])).values
val = groups.isin(set(split["val"])).values
test = groups.isin(set(split["test"])).values
y = df["label"].values
print(f"2018-2022 visits: train {train.sum()}, val {val.sum()}, test {test.sum()}")

# ---- v2 token indicators (exactly the student's input) ----
tok = tk.ClinicalTokenizer(16, "v2")
records = [td.row_to_record(r) for r in df.itertuples(index=False)]
V2 = np.zeros((len(df), tok.vocab_size), dtype=np.float32)
for i, rec in enumerate(records):
    V2[i, tok.encode(rec)] = 1.0
V2 = pd.DataFrame(V2, columns=list(tok.vocab))

# ---- flag statistics: any flag that is (nearly) deterministic for a class is a red flag ----
names = ["normal", "pneumonia", "copd", "other"]
lab = pd.Series(y).map(dict(enumerate(names)))
print("\nshare of visits with each history flag, by true class (a share near 1.0 for one class = suspicious):")
rows = {c: extra[c].groupby(lab).mean().round(2) for c in CHRONIC}
print(pd.DataFrame(rows).T[names].to_string())


def run(X):
    idx = np.flatnonzero(train)
    w = pd.Series(y[idx]).map(lambda c: len(idx) / (4 * (y[idx] == c).sum())).values
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, early_stopping=False, random_state=0)
    clf.fit(X.iloc[idx], y[idx], sample_weight=w)
    out = {}
    for nm, m in (("val", val), ("test", test)):
        p = clf.predict(X[m])
        out[nm] = (f1_score(y[m], p, average="macro"), accuracy_score(y[m], p), recall_score(y[m], p, average=None, labels=[1])[0])
    return out


amb = (extra["ARREMS"] == 1).astype(float).where(extra["ARREMS"].notna()).rename("ambulance")
pain = pd.cut(extra["PAINSCALE"], [-1, 0, 3, 6, 10], labels=False).astype(float).rename("pain")
acu = pd.cut(extra["IMMEDR"].where(extra["IMMEDR"].between(1, 5)), [0, 2, 3, 5], labels=False).astype(float).rename("acuity")
no_resp = [c for c in CHRONIC if c not in ("COPD", "ASTHMA")]

configs = {
    "A  v2 tokens only": V2,
    "B  + ambulance + pain score": pd.concat([V2, amb, pain], axis=1),
    "C  + 20 history flags (not COPD / asthma)": pd.concat([V2, extra[no_resp]], axis=1),
    "D  + asthma history only": pd.concat([V2, extra[["ASTHMA"]]], axis=1),
    "E  + COPD history only": pd.concat([V2, extra[["COPD"]]], axis=1),
    "F  B + C": pd.concat([V2, amb, pain, extra[no_resp]], axis=1),
    "G  F + triage acuity": pd.concat([V2, amb, pain, acu, extra[no_resp]], axis=1),
    "H  everything incl. COPD + asthma": pd.concat([V2, amb, pain, acu, extra[CHRONIC]], axis=1),
}
print(f"\n{'configuration':44s}{'val F1':>8s}{'val acc':>9s}   {'test F1':>8s}{'test acc':>9s}{'pneum. recall':>15s}")
for name, X in configs.items():
    r = run(X)
    print(f"{name:44s}{r['val'][0]:8.3f}{r['val'][1]:9.3f}   {r['test'][0]:8.3f}{r['test'][1]:9.3f}{r['test'][2]:15.3f}")

print("\nadd-one-in importance on top of v2 tokens (validation macro-F1 gain, points):")
base = run(V2)["val"][0]
gains = {c: run(pd.concat([V2, extra[[c]]], axis=1))["val"][0] - base for c in no_resp}
for c, g in sorted(gains.items(), key=lambda kv: -kv[1])[:8]:
    print(f"   {c:10s} {g * 100:+.2f}")
