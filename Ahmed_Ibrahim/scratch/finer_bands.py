"""How much information does the 32-token banding lose, and would finer bands recover it?
Trees on the exact token indicators each scheme would give the student. Same split and rows as the Colab runs."""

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
    sys.modules.pop(_name, None)

df = td.load_cohort(DATA / "nhamcs_cohort_2016_2022.csv")
split = json.load(open(RUN / "splits" / "text.json"))
groups = df["patient_id"].astype(str)
train = (groups.isin(set(split["train"])) | (df["year"] < 2018)).values
test = groups.isin(set(split["test"])).values
val = groups.isin(set(split["val"])).values
y = df["label"].values

tok = tk.ClinicalTokenizer()
records = [td.row_to_record(r) for r in df.itertuples(index=False)]
clean = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in tok.clean(r).items()} for r in records])
male = np.array([tk.sex_token(r.sex) for r in records], dtype=object)
complaints = [set(tok.complaints(r)) for r in records]

# lower edges of the bands: a value goes into the band [edge_i, edge_{i+1}); the first band is open below
SCHEMES = {
    "current v1 (32 tokens)": {
        "age": [40, 65], "resp_rate": [12, 21, 30], "spo2": [90, 94], "temperature_c": [36.0, 38.0],
        "heart_rate": [60, 101], "sbp": [90, 140]},
    # fixed in advance: every v1 cut-off is kept, and extra cut-offs are added between them
    "v2 (50 tokens)": {
        "age": [30, 40, 50, 65, 75], "resp_rate": [12, 16, 21, 25, 30], "spo2": [88, 90, 92, 94, 96],
        "temperature_c": [36.0, 36.6, 37.0, 37.5, 38.0, 39.0], "heart_rate": [60, 75, 90, 101, 115],
        "sbp": [90, 110, 130, 140, 160]},
}


def tokens_matrix(scheme):
    cols = {}
    for field, edges in scheme.items():
        values = clean[field].to_numpy()
        band = np.where(np.isnan(values), -1, np.digitize(values, edges))
        for b in range(len(edges) + 1):
            cols[f"{field}_{b}"] = (band == b).astype(np.float32)
    cols["female"] = (male == "sex_female").astype(np.float32)
    cols["male"] = (male == "sex_male").astype(np.float32)
    for c in (*tk.COMPLAINT_TOKENS, tk.OTHER_COMPLAINT):
        cols[c] = np.array([c in s for s in complaints], dtype=np.float32)
    return pd.DataFrame(cols)


def evaluate(X, seeds=1):
    idx = np.flatnonzero(train)
    w = pd.Series(y[idx]).map(lambda c: len(idx) / (4 * (y[idx] == c).sum())).values
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, early_stopping=False, random_state=0)
    clf.fit(X.iloc[idx], y[idx], sample_weight=w)
    out = {}
    for name, mask in (("val", val), ("test", test)):
        pred = clf.predict(X[mask])
        out[name] = (f1_score(y[mask], pred, average="macro"), recall_score(y[mask], pred, average=None, labels=[1])[0])
    return out


print(f"{'scheme':26s}{'vocab':>6s}   {'VALIDATION F1':>14s} {'pneum.':>7s}   {'test F1':>8s} {'pneum.':>7s}")
for name, scheme in SCHEMES.items():
    X = tokens_matrix(scheme)
    r = evaluate(X)
    print(f"{name:26s}{1 + X.shape[1]:6d}   {r['val'][0]:14.3f} {r['val'][1]:7.3f}   {r['test'][0]:8.3f} {r['test'][1]:7.3f}")
