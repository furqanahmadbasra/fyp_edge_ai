"""Does each mapped reason-for-visit code mean the same thing in 2016-17 as in 2018-22?

The 2016-17 codebooks only link to a 2015 code list that is no longer online, so the meaning is checked from
the data: visits with a code should carry the matching diagnosis family far more often than other visits, and
by about the same factor in both periods."""

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

IMPL = Path(r"D:\Downloads\fyp\implementation")
DATA = Path(r"D:\Downloads\fyp\data\nhamcs")
sys.path.insert(0, str(IMPL))
pkg = types.ModuleType("ternary_diagnostic.data")
pkg.__path__ = [str(IMPL / "ternary_diagnostic" / "data")]
sys.modules["ternary_diagnostic.data"] = pkg
import ternary_diagnostic  # noqa: E402,F401

nh = importlib.import_module("ternary_diagnostic.data.nhamcs")
layouts = nh.load_layouts()
FIELDS = ["AGE", *[f"RFV{i}" for i in range(1, 6)], *[f"DIAG{i}" for i in range(1, 6)]]

# token -> (reason-for-visit codes, diagnosis prefixes that a visit with that reason should carry)
CHECKS = {
    "cough": (["1440.0"], ("R05", "J")),
    "shortness_of_breath": (["1415.0", "1420.0"], ("R06",)),
    "fever": (["1010.0"], ("R50",)),
    "chest_pain": (["1050.0", "1050.1"], ("R07",)),
    "wheeze": (["1425.0"], ("R062", "J45")),
    "haemoptysis": (["1470.1"], ("R04",)),
    "sore_throat": (["1455.0", "1455.1", "1455.2"], ("J02", "J03", "R070")),
    "confusion": (["5842.0"], ("R41",)),
    "sputum": (["1470.0", "1470.3"], ("R093", "J")),
}


def load(years):
    out = []
    for y in years:
        raw = nh.read_year(nh.find_zip(DATA, y), {k: layouts[y][k] for k in FIELDS})
        raw = raw[pd.to_numeric(raw.AGE, errors="coerce") >= 18]
        rfv = np.array([[nh.rfv_code(v) for v in raw[f"RFV{i}"]] for i in range(1, 6)], dtype=object).T
        dx = [[(nh.icd10_code(v) or "") for v in raw[f"DIAG{i}"]] for i in range(1, 6)]
        out.append((rfv, np.array(dx, dtype=object).T))
    return (np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]))


old = load((2016, 2017))
new = load((2018, 2019, 2020, 2021, 2022))


def lift(data, codes, prefixes):
    rfv, dx = data
    has = np.array([any(c in codes for c in row) for row in rfv])
    hit = np.array([any(d.startswith(prefixes) for d in row if d) for row in dx])
    if has.sum() == 0:
        return has.sum(), float("nan"), float("nan"), float("nan")
    p1, p0 = hit[has].mean(), hit[~has].mean()
    return int(has.sum()), p1, p0, p1 / max(p0, 1e-9)


print(f"{'token':22s}{'visits 16-17':>13s}{'visits 18-22':>13s}{'P(dx|code) 16-17':>18s}{'P(dx|code) 18-22':>18s}{'lift 16-17':>12s}{'lift 18-22':>12s}")
verdict = []
for token, (codes, prefixes) in CHECKS.items():
    n0, a0, b0, l0 = lift(old, codes, prefixes)
    n1, a1, b1, l1 = lift(new, codes, prefixes)
    print(f"{token:22s}{n0:13d}{n1:13d}{a0:18.3f}{a1:18.3f}{l0:12.1f}{l1:12.1f}")
    verdict.append((token, n0, l0, l1))
ok = [t for t, n, l0, l1 in verdict if n >= 20 and l0 > 3 and abs(np.log(l0 / l1)) < np.log(2)]
weak = [t for t, n, l0, l1 in verdict if t not in ok]
print("\nconsistent (>=20 visits, lift > 3 and within a factor 2 of 2018-22):", ok)
print("not confirmed (too few visits or different lift):", weak)
