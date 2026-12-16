"""Reads a PyTorch checkpoint (torch.save zip format) into NumPy arrays without importing torch.

Used by build_data.py when PyTorch cannot be imported (on this laptop Windows Smart App Control blocks its DLLs).
Only plain data is rebuilt: tensors become NumPy arrays; dicts, lists, tuples and numbers stay as they are.
Load only checkpoints you made yourself: unpickling runs code paths chosen by the file.
"""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import numpy as np

_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8,
    "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name: str):
        if name not in _DTYPES:
            raise TypeError(f"unsupported storage type {name}")
        self.dtype = _DTYPES[name]


def _rebuild_tensor(storage, offset, size, stride, *args):
    itemsize = storage.dtype.itemsize
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                           strides=tuple(s * itemsize for s in stride)).copy()


def _rebuild_parameter(data, requires_grad=None, backward_hooks=None, *args):
    return data


class _Unpickler(pickle.Unpickler):
    def __init__(self, file, archive: zipfile.ZipFile, prefix: str):
        super().__init__(file)
        self.archive, self.prefix, self.cache = archive, prefix, {}

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        if module == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        if module == "torch" and name == "Size":
            return tuple
        if module in ("builtins", "numpy", "numpy.core.multiarray", "numpy._core.multiarray") or module.startswith("pathlib"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

    def persistent_load(self, pid):
        kind, storage_type, key, _location, _numel = pid
        if kind != "storage":
            raise pickle.UnpicklingError(f"unknown persistent id {kind}")
        if key not in self.cache:
            raw = self.archive.read(f"{self.prefix}/data/{key}")
            self.cache[key] = np.frombuffer(raw, dtype=storage_type.dtype)
        return self.cache[key]


def load(path: str | Path):
    with zipfile.ZipFile(path) as archive:
        pkl = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        prefix = pkl[: -len("/data.pkl")]
        with archive.open(pkl) as f:
            return _Unpickler(f, archive, prefix).load()
