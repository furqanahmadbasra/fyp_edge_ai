"""Reads a PyTorch checkpoint without PyTorch (blocked locally) and checks the student model against the design."""

import pickle
import re
import sys
import zipfile
from collections import OrderedDict

import numpy as np

PATH = sys.argv[1]
DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "LongStorage": np.int64,
          "BoolStorage": np.bool_, "IntStorage": np.int32, "DoubleStorage": np.float64}


class Storage:
    def __init__(self, key, dtype):
        self.key, self.dtype = key, dtype


class Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)


def rebuild(storage, offset, size, stride, *rest):
    return Tensor(storage, offset, size, stride)


class Dummy:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return Dummy()


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return rebuild
        if module == "torch" and name.endswith("Storage"):
            return name
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module in ("builtins", "collections", "numpy", "numpy.core.multiarray", "numpy._core.multiarray"):
            return super().find_class(module, name)
        return Dummy

    def persistent_load(self, pid):
        _, storage_type, key, _, _ = pid
        return Storage(key, DTYPES.get(storage_type if isinstance(storage_type, str) else "FloatStorage", np.float32))


zf = zipfile.ZipFile(PATH)
prefix = zf.namelist()[0].split("/")[0]
ckpt = Unpickler(zf.open(f"{prefix}/data.pkl")).load()


def values(t: Tensor) -> np.ndarray:
    raw = np.frombuffer(zf.read(f"{prefix}/data/{t.storage.key}"), dtype=t.storage.dtype)
    n = int(np.prod(t.size)) if t.size else 1
    return raw[t.offset:t.offset + n].reshape(t.size)


print("top-level keys:", list(ckpt))
print("modality:", ckpt.get("modality"), "| quantized flag saved with checkpoint:", ckpt.get("quantized"))
cfg = ckpt.get("config", {})
print("text config in checkpoint:", {k: v for k, v in cfg.get("text", {}).items() if k != "teacher_name"},
      "| teacher_name:", cfg.get("text", {}).get("teacher_name"))
print("quant config:", cfg.get("quant"))

state = ckpt["model"]
tensors = {k: v for k, v in state.items() if isinstance(v, Tensor)}
enc = {k: v for k, v in tensors.items() if k.startswith("encoder.")}
print("\nstudent encoder tensors:", len(enc))
layers = sorted({int(m.group(1)) for k in enc if (m := re.match(r"encoder\.blocks\.(\d+)\.", k))})
print("transformer blocks:", len(layers))
print("embedding table:", enc["encoder.embedding.weight"].size, "(vocabulary x width)")
q = enc["encoder.blocks.0.attn.q.weight"]
f1 = enc["encoder.blocks.0.mlp.fc1.weight"]
print("attention projection:", q.size, "| feed-forward fc1:", f1.size)
heads_note = "heads are not stored in weights; the config above gives them"

ternary_names = [k for k in enc if re.search(r"\.(attn\.(q|k|v|o)|mlp\.fc[12])\.weight$", k)]
total = sum(int(np.prod(v.size)) for v in enc.values())
tern = sum(int(np.prod(enc[k].size)) for k in ternary_names)
print(f"\nencoder parameters: {total:,} | in ternary layers: {tern:,} ({100 * tern / total:.1f}%)")

counts = np.zeros(3)
for k in ternary_names:
    w = values(enc[k]).astype(np.float32)
    gamma = np.abs(w).mean()
    qv = np.clip(np.round(w / max(gamma, 1e-5)), -1, 1)
    counts += [(qv == -1).sum(), (qv == 0).sum(), (qv == 1).sum()]
counts /= counts.sum()
print("after absmean rounding, share of weights  -1: %.1f%%   0: %.1f%%   +1: %.1f%%" % tuple(100 * counts))
print("(a trained ternary layer uses all three values; if every weight were 0 or 1 the quantization would be broken)")

# latent weights are full-precision: that is what the straight-through estimator updates
w = values(enc[ternary_names[0]])
print("latent (FP32) weights of", ternary_names[0], ": distinct values =", len(np.unique(w)), "of", w.size)
