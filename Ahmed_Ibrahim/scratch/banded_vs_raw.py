"""Do the student's banded tokens lose information? Trees on (a) raw numbers and (b) exactly the tokens the student
reads, on the Colab split with the same 14,394 training rows. No PyTorch needed."""

import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, recall_score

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

for _name in ("torch", "torch.utils", "torch.utils.data"):
    sys.modules.pop(_name, None)  # the stand-in is only needed to import the modules above
df = td.load_cohort(DATA / "nhamcs_cohort_2016_2022.csv")
split = json.load(open(RUN / "splits" / "text.json"))
groups = df["patient_id"].astype(str)
train = (groups.isin(set(split["train"])) | (df["year"] < 2018)).values
test = groups.isin(set(split["test"])).values
y = df["label"].values

# (a) raw numbers
VITALS = ["age", "resp_rate", "spo2", "temperature", "heart_rate", "sbp"]
raw = df[VITALS].copy()
raw["male"] = (df["sex"] == "M").astype(float)
for c in tk.COMPLAINT_TOKENS:
    raw[c] = df["complaints"].fillna("").str.contains(c).astype(float)
raw["other_symptom"] = (df["chief_complaint"].fillna("") != "").astype(float)

# (b) exactly what the student reads: one indicator per token (the 32-token vocabulary)
tok = tk.ClinicalTokenizer()
records = [td.row_to_record(r) for r in df.itertuples(index=False)]
band = np.zeros((len(df), tok.vocab_size), dtype=np.float32)
for i, rec in enumerate(records):
    for t in tok.encode(rec):
        band[i, t] = 1.0
band = pd.DataFrame(band, columns=list(tk.VOCAB))
print("student input: %d tokens per record on average" % band.sum(axis=1).mean())


def evaluate(X, seeds=5):
    f, p = [], []
    for s in range(seeds):
        idx = np.flatnonzero(train)
        w = pd.Series(y[idx]).map(lambda c: len(idx) / (4 * (y[idx] == c).sum())).values
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=s).fit(X.iloc[idx], y[idx], sample_weight=w)
        pred = clf.predict(X[test])
        f.append(f1_score(y[test], pred, average="macro"))
        p.append(recall_score(y[test], pred, average=None, labels=[1])[0])
    return np.mean(f), np.std(f), np.mean(p)


for name, X in (("raw numbers (what the tree teacher could see)", raw), ("student's 32-token bands", band)):
    m, s, p = evaluate(X)
    print(f"{name:48s} macro-F1 {m:.3f} +/- {s:.3f}   pneumonia recall {p:.3f}")
