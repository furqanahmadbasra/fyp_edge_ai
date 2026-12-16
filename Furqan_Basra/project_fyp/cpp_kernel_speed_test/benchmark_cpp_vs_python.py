"""
Separate Experiment: Python Eager vs. C++ TorchScript JIT Speed on Mamba
========================================================================
Tests our exact FP32 Student Mamba and 1.58-Bit Ternary Mamba on 30 real
5.0-second clips from `data_processed_combined_4khz_clean.zip` comparing:
  1. Standard Eager Python (with Python `for t in range(T)` loop)
  2. Compiled C++ TorchScript (`torch.jit.script`, eliminating Python loop)
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

TEST_DIR = Path(__file__).resolve().parent
PROJECT_FYP = TEST_DIR.parent
NFR_SUITE = PROJECT_FYP / "nfr_benchmark_suite"
OUTPUTS_BASE = PROJECT_FYP / "audio_pipeline" / "final_organized_ipynb_pipelines" / "outputs_of_those_ipynb_files"
DATASET_ZIP = PROJECT_FYP / "audio_pipeline" / "data_processed_combined_4khz_clean.zip"

sys.path.insert(0, str(NFR_SUITE))
from run_nfr_benchmarks import StandardStudentMamba, load_real_test_clips  # noqa: E402

sys.path.insert(0, str(OUTPUTS_BASE / "actual_usage_plug_and_play"))
from ternary_mamba_model import load_unpacked_ternary_student  # noqa: E402


def time_model(fn, clips, warmup: int = 5) -> dict[str, float]:
    with torch.no_grad():
        for c in clips[:warmup]:
            _ = fn(c["tensor"], c["valid_t"])
        times = []
        for c in clips:
            t0 = time.perf_counter()
            _ = fn(c["tensor"], c["valid_t"])
            times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p95_ms": float(np.percentile(times, 95)),
    }


def main() -> None:
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    clips = load_real_test_clips(DATASET_ZIP, per_hospital=10)

    fp32_path = OUTPUTS_BASE / "outputs_our_fyp_pipline/stage5_output_distilation/stage5a_fp32_student_mamba_5fold_results_2026_12_07_20_16/best_fp32_student_mamba_model.pth"
    tern_path = OUTPUTS_BASE / "outputs_our_fyp_pipline/stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59/best_ternary_1_58bit_audio_encoder_packed.pt"

    # 1. Load FP32 Student Mamba
    ckpt = torch.load(str(fp32_path), map_location="cpu", weights_only=False)
    sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith(("concept_head.", "kd_feat_proj."))}
    fp32_eager = StandardStudentMamba(num_classes=3)
    fp32_eager.load_state_dict(sd, strict=True)
    fp32_eager.eval()
    sample_in = (clips[0]["tensor"], clips[0]["valid_t"])
    with torch.no_grad():
        fp32_jit = torch.jit.optimize_for_inference(torch.jit.trace(fp32_eager, sample_in))

    # 2. Load 1.58-Bit Ternary Mamba
    tern_eager = load_unpacked_ternary_student(tern_path, map_device="cpu")
    with torch.no_grad():
        tern_jit = torch.jit.optimize_for_inference(torch.jit.trace(tern_eager, sample_in))

    r_fp32_eager = time_model(fp32_eager, clips)
    r_fp32_jit = time_model(fp32_jit, clips)
    r_tern_eager = time_model(tern_eager, clips)
    r_tern_jit = time_model(tern_jit, clips)

    lines = [
        "=" * 86,
        "PYTHON EAGER vs. C++ TORCHSCRIPT JIT SPEED TEST (30 REAL 5s CLIPS ON LAPTOP CPU)",
        f"PyTorch {torch.__version__} | Threads: {torch.get_num_threads()} | Note: No MSVC/clang/cmake installed for bitnet.cpp",
        "=" * 86,
        f"{'Model & Runtime':<44} | {'Mean ms':>9} | {'P50 ms':>9} | {'P95 ms':>9} | {'Speedup':>8}",
        "-" * 86,
        f"{'FP32 Student Mamba (Eager Python)':<44} | {r_fp32_eager['mean_ms']:7.2f}ms | {r_fp32_eager['median_ms']:7.2f}ms | {r_fp32_eager['p95_ms']:7.2f}ms | {'1.00x':>8}",
        f"{'FP32 Student Mamba (C++ TorchScript JIT)':<44} | {r_fp32_jit['mean_ms']:7.2f}ms | {r_fp32_jit['median_ms']:7.2f}ms | {r_fp32_jit['p95_ms']:7.2f}ms | {r_fp32_eager['mean_ms']/r_fp32_jit['mean_ms']:7.2f}x",
        f"{'1.58-Bit Mamba (Eager Python)':<44} | {r_tern_eager['mean_ms']:7.2f}ms | {r_tern_eager['median_ms']:7.2f}ms | {r_tern_eager['p95_ms']:7.2f}ms | {'1.00x':>8}",
        f"{'1.58-Bit Mamba (C++ TorchScript JIT)':<44} | {r_tern_jit['mean_ms']:7.2f}ms | {r_tern_jit['median_ms']:7.2f}ms | {r_tern_jit['p95_ms']:7.2f}ms | {r_tern_eager['mean_ms']/r_tern_jit['mean_ms']:7.2f}x",
        "=" * 86,
    ]
    out_txt = "\n".join(lines) + "\n"
    (TEST_DIR / "CPP_VS_PYTHON_SPEED_RESULTS.txt").write_text(out_txt, encoding="utf-8")
    print(out_txt)


if __name__ == "__main__":
    main()
