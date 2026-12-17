"""CPU latency benchmark for one image. Requires PyTorch.

Measures plain PyTorch on whatever CPU this runs on (Kaggle's CPU is NOT your target laptop; run
this script again on the laptop for the number you report). No ternary-specific kernel is used, so
this is the unoptimised speed. Preprocessing (CLAHE + resize of a 1024x1024 image) is timed too.

  python -m deploy.bench --checkpoint best.pt
"""
from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step3_preprocess.preprocess import preprocess  # noqa: E402
from train.ckpt import load_model  # noqa: E402


_DEFAULT_THREADS = torch.get_num_threads()  # remembered so a later call can go back to "all threads"


def _time(fn, runs: int, warmup: int = 5) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"median_ms": statistics.median(ts), "p95_ms": ts[int(0.95 * (len(ts) - 1))], "runs": runs}


def bench(checkpoint: str, runs: int = 50, threads: int | None = None) -> dict:
    torch.set_num_threads(threads or _DEFAULT_THREADS)
    model, ck = load_model(checkpoint, "cpu")
    size = ck["encoder_kwargs"]["img_size"]
    img = np.random.default_rng(0).integers(0, 255, (1024, 1024), dtype=np.uint8)
    x = torch.from_numpy(preprocess(img, size, 2.0)).unsqueeze(0)

    def infer():
        with torch.inference_mode():
            model(x)

    pre = _time(lambda: preprocess(img, size, 2.0), runs)
    net = _time(infer, runs)
    return {"cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads(),
            "preprocess": pre, "network": net,
            "total_median_ms": pre["median_ms"] + net["median_ms"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--runs", type=int, default=50)
    args = ap.parse_args()
    for th in (1, None):  # None = all threads
        r = bench(args.checkpoint, args.runs, th)
        print(f"threads={r['threads']}: preprocess {r['preprocess']['median_ms']:.1f} ms, "
              f"network {r['network']['median_ms']:.1f} ms (p95 {r['network']['p95_ms']:.1f}), "
              f"total {r['total_median_ms']:.1f} ms per image")
    print("Target in the proposal: under 500 ms per patient on a CPU laptop (patient = up to 3 inputs).")


if __name__ == "__main__":
    main()
