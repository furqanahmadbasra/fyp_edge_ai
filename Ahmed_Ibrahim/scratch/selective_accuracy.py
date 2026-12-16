"""Risk-coverage: accuracy on the visits the model is confident about, with the threshold chosen on validation data.
Trees on v2 tokens, full 14,394 training rows. Test numbers use thresholds that never saw the test set."""

import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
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
for n in ("torch", "torch.utils", "torch.utils.data"):
    sys.modules.pop(n, None)

df = td.load_cohort(DATA / "nhamcs_cohort_2016_2022.csv")
split = json.load(open(RUN / "splits" / "text.json"))
groups = df["patient_id"].astype(str)
train = (groups.isin(set(split["train"])) | (df["year"] < 2018)).values
val = groups.isin(set(split["val"])).values
test = groups.isin(set(split["test"])).values
y = df["label"].values
tok = tk.ClinicalTokenizer(16, "v2")
X = np.zeros((len(df), tok.vocab_size), dtype=np.float32)
for i, r in enumerate(df.itertuples(index=False)):
    X[i, tok.encode(td.row_to_record(r))] = 1.0
X = pd.DataFrame(X)

idx = np.flatnonzero(train)
w = pd.Series(y[idx]).map(lambda c: len(idx) / (4 * (y[idx] == c).sum())).values
clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, early_stopping=False, random_state=0)
clf.fit(X.iloc[idx], y[idx], sample_weight=w)
pv, pt = clf.predict_proba(X[val]), clf.predict_proba(X[test])
cv, ct = pv.max(1), pt.max(1)
print(f"full coverage: test accuracy {accuracy_score(y[test], pt.argmax(1)):.3f}, macro-F1 {f1_score(y[test], pt.argmax(1), average='macro'):.3f}")
print(f"{'target coverage':>16s}{'threshold':>11s}{'test coverage':>15s}{'accuracy':>10s}{'macro-F1':>10s}{'pneumonia recall':>18s}")
for cov in (1.0, 0.8, 0.6, 0.5, 0.4, 0.3):
    thr = np.quantile(cv, 1 - cov) if cov < 1 else -1
    keep = ct >= thr
    yt, p = y[test][keep], pt.argmax(1)[keep]
    rec = recall_score(yt, p, average=None, labels=[1])[0] if (yt == 1).any() else float("nan")
    print(f"{cov:16.0%}{thr:11.3f}{keep.mean():15.1%}{accuracy_score(yt, p):10.3f}{f1_score(yt, p, average='macro'):10.3f}{rec:18.3f}")
