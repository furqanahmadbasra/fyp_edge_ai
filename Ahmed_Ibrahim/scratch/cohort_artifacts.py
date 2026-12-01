"""Two possible weaknesses of the text cohort, measured with trees on v2 tokens (same split as the Colab runs):
(1) the inclusion rule makes 'no respiratory complaint' reveal that a visit is not 'normal';
(2) COVID-19 visits (ICD-10 U07) fall into 'normal' because U07 is outside the J chapter."""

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
g = df["patient_id"].astype(str)
train = (g.isin(set(split["train"])) | (df["year"] < 2018)).values
test = g.isin(set(split["test"])).values
y = df["label"].values.copy()
resp = {"cough", "shortness_of_breath", "wheeze", "sputum", "haemoptysis", "sore_throat"}
has_comp = np.array([bool(set(c.split(";")) & resp) for c in df["complaints"].fillna("")])
covid = df["icd_codes"].fillna("").str.contains(r"U07").values

tok = tk.ClinicalTokenizer(16, "v2")
X = np.zeros((len(df), tok.vocab_size), dtype=np.float32)
for i, r in enumerate(df.itertuples(index=False)):
    X[i, tok.encode(td.row_to_record(r))] = 1.0
X = pd.DataFrame(X)


def fit(mask, labels):
    idx = np.flatnonzero(mask)
    w = pd.Series(labels[idx]).map(lambda c: len(idx) / (4 * max((labels[idx] == c).sum(), 1))).values
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, early_stopping=False, random_state=0).fit(
        X.iloc[idx], labels[idx], sample_weight=w)


def report(label, clf, mask, labels):
    p = clf.predict(X[mask])
    rec = recall_score(labels[mask], p, average=None, labels=[0, 1, 2, 3], zero_division=0)
    print(f"  {label:58s} n={mask.sum():5d}  acc {accuracy_score(labels[mask], p):.3f}  macro-F1 {f1_score(labels[mask], p, average='macro'):.3f}"
          f"  recall n/p/c/o {rec[0]:.2f}/{rec[1]:.2f}/{rec[2]:.2f}/{rec[3]:.2f}")


print("share of test visits with no respiratory complaint:", round(100 * (~has_comp[test]).mean(), 1), "%;",
      "of those, labelled normal:", int(((y == 0) & ~has_comp & test).sum()))
print("\n(1) inclusion-rule artifact: model trained on everything")
all_clf = fit(train, y)
report("test, all visits (what we report now)", all_clf, test, y)
report("test, only visits WITH a respiratory complaint", all_clf, test & has_comp, y)
report("test, only visits WITHOUT one (reveals 'not normal')", all_clf, test & ~has_comp, y)
print("   -> and a model trained only on the clean part (every visit presents with a respiratory complaint):")
clean_clf = fit(train & has_comp, y)
report("   trained on complaint-only, test complaint-only", clean_clf, test & has_comp, y)

print("\n(2) COVID-19 (U07) in the 'normal' class")
print("   COVID visits:", int(covid.sum()), "| of them labelled normal:", int((covid & (y == 0)).sum()),
      f"({100 * (covid & (y == 0)).sum() / (y == 0).sum():.1f}% of all normal visits)")
y2 = y.copy()
y2[covid & (y == 0)] = 3           # COVID-19 is an acute respiratory infection: count it as 'other respiratory'
clf2 = fit(train & has_comp, y2)
report("complaint-only cohort, COVID moved to 'other' (new labels)", clf2, test & has_comp, y2)
share = lambda lab, m: ", ".join(f"{k} {100 * v:.0f}%" for k, v in pd.Series(lab[m]).map({0: "normal", 1: "pneu", 2: "copd", 3: "other"}).value_counts(normalize=True).items())
print("   class shares, train: old labels:", share(y, train & has_comp), "| new:", share(y2, train & has_comp))
