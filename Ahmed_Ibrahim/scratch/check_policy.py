import importlib, json, sys, types
from pathlib import Path
IMPL = Path(r"D:\Downloads\fyp\implementation"); sys.path.insert(0, str(IMPL))
torch = types.ModuleType("torch"); torch.long, torch.float32 = "long", "float32"; torch.tensor = lambda d, dtype=None: list(d)
dm = types.ModuleType("torch.utils.data"); dm.Dataset, dm.get_worker_info = object, (lambda: None)
sys.modules.update({"torch": torch, "torch.utils": types.ModuleType("torch.utils"), "torch.utils.data": dm})
for n in ("ternary_diagnostic.models", "ternary_diagnostic.models.text", "ternary_diagnostic.data"):
    p = types.ModuleType(n); p.__path__ = [str(IMPL / Path(*n.split(".")))]; sys.modules[n] = p
import ternary_diagnostic
td = importlib.import_module("ternary_diagnostic.data.text_datasets")
df = td.load_cohort(r"D:\Downloads\fyp\data\nhamcs\nhamcs_cohort_2016_2022.csv")
out = td.apply_cohort_policy(df)
names = {0: "normal", 1: "pneumonia", 2: "copd", 3: "other"}
f = lambda d: {names[k]: int(v) for k, v in sorted(d["label"].value_counts().items())}
print("before", len(df), f(df)); print("after ", len(out), f(out))
only_covid = td.apply_cohort_policy(df, False, True); print("covid only", len(only_covid), f(only_covid))
print("normal visits left without a resp complaint:", int(sum(not td.row_has_respiratory_complaint(c, t) for c, t, l in zip(out.complaints, out.chief_complaint, out.label) if l == 0)))
