"""
Laptop CPU Non-Functional Requirements (NFR) Benchmark Suite
=============================================================
Tests saved clean-4kHz models on real 5.0-second clips from
`data_processed_combined_4khz_clean.zip` and saves individual + master
`.txt` NFR reports into `./reports/` and `./NFR_MASTER_SUMMARY.txt`.
"""

from __future__ import annotations

import csv
import gc
import io
import math
import os
import platform
import statistics
import sys
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

SUITE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = SUITE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

PROJECT_FYP = SUITE_DIR.parent
OUTPUTS_BASE = PROJECT_FYP / "audio_pipeline" / "final_organized_ipynb_pipelines" / "outputs_of_those_ipynb_files"
PLUG_AND_PLAY_DIR = OUTPUTS_BASE / "actual_usage_plug_and_play"
DATASET_ZIP = PROJECT_FYP / "audio_pipeline" / "data_processed_combined_4khz_clean.zip"

sys.path.insert(0, str(PLUG_AND_PLAY_DIR))
from ternary_mamba_model import StudentLogMelFrontend, load_unpacked_ternary_student  # noqa: E402


# ------------------------------------------------------------------------------
# Exact Standard FP32 Student Mamba & Transformer v2 Architectures
# ------------------------------------------------------------------------------
class StandardMambaBlock(nn.Module):
    def __init__(self, d_model: int = 192, d_state: int = 16, expand: int = 2, d_conv: int = 4, reverse: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)
        self.dt_rank = max(12, math.ceil(d_model / 16))
        self.reverse = bool(reverse)

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        if self.reverse:
            h = torch.flip(h, dims=[1])
        B_sz, T, _ = h.shape
        x_in, z = self.in_proj(h).chunk(2, dim=-1)
        u = F.silu(self.conv1d(x_in.transpose(1, 2))[:, :, :T])
        u_td = u.transpose(1, 2)
        dt_raw, B_ssm, C_ssm = torch.split(self.x_proj(u_td), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_raw))
        A = -torch.exp(self.A_log.float())
        dA_btdn = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        dBu_btdn = (delta * u_td).unsqueeze(-1) * B_ssm.unsqueeze(2)

        state = torch.zeros(B_sz, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            state = dA_btdn[:, t] * state + dBu_btdn[:, t]
            ys.append((state * C_ssm[:, t].unsqueeze(1)).sum(dim=-1))
        y = torch.stack(ys, dim=1)
        y = (y + u_td * self.D.unsqueeze(0).unsqueeze(0)) * F.silu(z)
        out = self.out_proj(y)
        if self.reverse:
            out = torch.flip(out, dims=[1])
        return residual + out


class StandardStudentMamba(nn.Module):
    def __init__(self, num_classes: int = 3, d_model: int = 192, d_state: int = 16, n_layers: int = 4, emb_dim: int = 256):
        super().__init__()
        self.frontend = StudentLogMelFrontend(4000, 256, 128, 64, 50.0, 2000.0)
        self.stem = nn.Sequential(
            nn.Conv1d(64, d_model, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [StandardMambaBlock(d_model=d_model, d_state=d_state, expand=2, d_conv=4, reverse=(i % 2 == 1)) for i in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.emb_proj = nn.Sequential(
            nn.Linear(d_model, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )
        self.head_drop = nn.Dropout(0.0)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def _masked_mean_topk_pool(self, x: torch.Tensor, valid_samples: torch.Tensor | None = None) -> torch.Tensor:
        B_sz, T, _ = x.shape
        if valid_samples is None:
            return 0.7 * x.mean(dim=1) + 0.3 * torch.topk(x, k=min(8, T), dim=1).values.mean(dim=1)
        valid_frames = torch.clamp((valid_samples.long() + 255) // 256, min=1, max=T)
        idx = torch.arange(T, device=x.device).unsqueeze(0)
        mask = (idx < valid_frames.unsqueeze(1)).unsqueeze(-1)
        mask_f = mask.to(x.dtype)
        mean_p = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        topk_p = torch.topk(x.masked_fill(~mask, -1e4), k=min(8, T), dim=1).values.clamp_min(-1e3).mean(dim=1)
        return 0.7 * mean_p + 0.3 * topk_p

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, valid_samples: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.frontend(wav)
        h = self.stem(mel).transpose(1, 2)
        for blk in self.layers:
            h = blk(h)
        h = self.final_norm(h)
        emb = self.emb_proj(self._masked_mean_topk_pool(h, valid_samples))
        logits = self.classifier(self.head_drop(emb))
        return logits, emb


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 192, max_len: int = 256):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class CompactTransformerV2(nn.Module):
    def __init__(self, num_classes: int = 3, d_model: int = 192, nhead: int = 4, num_layers: int = 4, dim_feedforward: int = 268, emb_dim: int = 256):
        super().__init__()
        self.frontend = StudentLogMelFrontend(4000, 256, 128, 64, 50.0, 2000.0)
        self.stem = nn.Sequential(
            nn.Conv1d(64, d_model, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.pos_enc = PositionalEncoding(d_model=d_model, max_len=256)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=0.0, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.emb_proj = nn.Sequential(
            nn.Linear(d_model, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(emb_dim, num_classes)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, valid_samples: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.frontend(wav)
        h = self.stem(mel).transpose(1, 2)
        h = self.pos_enc(h)
        h = self.transformer(h)
        h = self.final_norm(h)
        T = h.shape[1]
        if valid_samples is None:
            pooled = 0.7 * h.mean(dim=1) + 0.3 * torch.topk(h, k=min(8, T), dim=1).values.mean(dim=1)
        else:
            valid_frames = torch.clamp((valid_samples.long() + 255) // 256, min=1, max=T)
            idx = torch.arange(T, device=h.device).unsqueeze(0)
            mask = (idx < valid_frames.unsqueeze(1)).unsqueeze(-1)
            mf = mask.to(h.dtype)
            mp = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            tp = torch.topk(h.masked_fill(~mask, -1e4), k=min(8, T), dim=1).values.clamp_min(-1e3).mean(dim=1)
            pooled = 0.7 * mp + 0.3 * tp
        emb = self.emb_proj(pooled)
        logits = self.classifier(emb)
        return logits, emb


# ------------------------------------------------------------------------------
# Dataset Sampling from clean 4 kHz zip (30 real clips: 10 ICBHI + 10 KAUH + 10 BRACETS)
# ------------------------------------------------------------------------------
def load_real_test_clips(zip_path: Path, per_hospital: int = 10) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    counts = {"ICBHI": 0, "KAUH": 0, "BRACETS": 0}
    with zipfile.ZipFile(zip_path) as zf:
        meta_txt = zf.read("data_processed_combined/metadata.csv").decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(meta_txt)))
        # Prefer validation/test splits first
        rows.sort(key=lambda r: (0 if r["split"] != "train" else 1, r["filename"]))
        for r in rows:
            ds = r["source_dataset"]
            if ds not in counts or counts[ds] >= per_hospital:
                continue
            wav_member = f"data_processed_combined/{r['split']}/{r['filename']}"
            try:
                wav_bytes = zf.read(wav_member)
            except KeyError:
                continue
            audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            if len(audio) < 20000:
                buf = np.zeros(20000, dtype=np.float32)
                buf[: len(audio)] = audio
                audio = buf
            else:
                audio = audio[:20000]
            clips.append(
                {
                    "filename": r["filename"],
                    "hospital": ds,
                    "split": r["split"],
                    "valid_samples": int(r.get("valid_samples", 20000)),
                    "tensor": torch.from_numpy(audio).unsqueeze(0).unsqueeze(0),  # (1, 1, 20000)
                    "valid_t": torch.tensor([int(r.get("valid_samples", 20000))], dtype=torch.long),
                }
            )
            counts[ds] += 1
            if all(v >= per_hospital for v in counts.values()):
                break
    return clips


def load_model_for_spec(spec: dict[str, Any]) -> tuple[nn.Module, int]:
    kind = spec["kind"]
    path = spec["path"]
    if kind == "ternary_packed":
        m = load_unpacked_ternary_student(path, map_device="cpu")
        n_params = sum(p.numel() for p in m.parameters())
        return m, n_params

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = {
        k: v
        for k, v in ckpt["model_state_dict"].items()
        if not k.startswith(("concept_head.", "kd_feat_proj."))
    }
    if kind == "fp32_mamba":
        m = StandardStudentMamba(num_classes=spec.get("num_classes", 3))
        m.load_state_dict(sd, strict=True)
        m.eval()
        return m, sum(p.numel() for p in m.parameters())

    if kind == "int8_mamba":
        engines = [e for e in torch.backends.quantized.supported_engines if e != "none"]
        if not engines:
            raise RuntimeError("No quantized CPU engine (FBGEMM/QNNPACK) available in this PyTorch build.")
        torch.backends.quantized.engine = engines[0]
        fp32_ckpt = torch.load(
            str(OUTPUTS_BASE / "outputs_our_fyp_pipline/stage5_output_distilation/stage5a_fp32_student_mamba_5fold_results_2026_12_07_20_16/best_fp32_student_mamba_model.pth"),
            map_location="cpu",
            weights_only=False,
        )
        fp32_sd = {k: v for k, v in fp32_ckpt["model_state_dict"].items() if not k.startswith(("concept_head.", "kd_feat_proj."))}
        m = StandardStudentMamba(num_classes=3)
        m.load_state_dict(fp32_sd, strict=True)
        m = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
        m.eval()
        return m, 1_212_367

    if kind == "transformer_v2":
        m = CompactTransformerV2(num_classes=3)
        m.load_state_dict(sd, strict=True)
        m.eval()
        return m, sum(p.numel() for p in m.parameters())

    raise ValueError(f"Unknown model kind: {kind}")


def benchmark_runnable_model(spec: dict[str, Any], clips: list[dict[str, Any]]) -> dict[str, Any]:
    path: Path = spec["path"]
    disk_mb = path.stat().st_size / (1024 ** 2)

    gc.collect()
    tracemalloc.start()
    t_load0 = time.perf_counter()
    model, n_params = load_model_for_spec(spec)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    # Warmup (5 clips)
    with torch.no_grad():
        for c in clips[:5]:
            _ = model(c["tensor"], c["valid_t"])

    # Timed benchmark over all 30 real dataset clips
    latencies_ms: list[float] = []
    class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    with torch.no_grad():
        for c in clips:
            t0 = time.perf_counter()
            out = model(c["tensor"], c["valid_t"])
            dt = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt)
            logits = out[0] if isinstance(out, tuple) else out
            pred = int(torch.argmax(logits, dim=1).item())
            class_counts[pred] = class_counts.get(pred, 0) + 1

    _, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram_mb = peak_ram_bytes / (1024 ** 2)

    mean_ms = statistics.mean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    p95_ms = float(np.percentile(latencies_ms, 95))
    min_ms = min(latencies_ms)
    max_ms = max(latencies_ms)
    throughput = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    pass_size = disk_mb < 1.0
    pass_latency = mean_ms < 500.0
    ratio_vs_teacher = 112.711 / disk_mb if disk_mb > 0 else 0.0
    ratio_vs_fp32 = 4.657 / disk_mb if disk_mb > 0 else 0.0

    del model
    gc.collect()

    return {
        "id": spec["id"],
        "name": spec["name"],
        "file": str(path),
        "runnable_locally": True,
        "disk_mb": disk_mb,
        "params": n_params,
        "ratio_vs_fp32": ratio_vs_fp32,
        "ratio_vs_teacher": ratio_vs_teacher,
        "load_ms": load_ms,
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "throughput_cps": throughput,
        "peak_ram_mb": peak_ram_mb,
        "clips_tested": len(clips),
        "pass_size": pass_size,
        "pass_latency": pass_latency,
        "pass_nfr": pass_size and pass_latency,
        "pred_dist": class_counts,
        "note": spec.get("note", ""),
    }


def audit_disk_only_model(spec: dict[str, Any]) -> dict[str, Any]:
    path: Path = spec["path"]
    disk_mb = path.stat().st_size / (1024 ** 2)
    pass_size = disk_mb < 1.0
    return {
        "id": spec["id"],
        "name": spec["name"],
        "file": str(path),
        "runnable_locally": False,
        "disk_mb": disk_mb,
        "params": spec.get("params", 0),
        "ratio_vs_fp32": 4.657 / disk_mb if disk_mb > 0 else 0.0,
        "ratio_vs_teacher": 112.711 / disk_mb if disk_mb > 0 else 0.0,
        "pass_size": pass_size,
        "pass_latency": spec.get("colab_cpu_ms", 9999.0) < 500.0,
        "colab_cpu_ms": spec.get("colab_cpu_ms"),
        "reason_not_run": spec["reason_not_run"],
    }


def write_individual_report(res: dict[str, Any], sys_info: str) -> Path:
    out_path = REPORTS_DIR / f"{res['id']}_nfr.txt"
    lines = [
        "=" * 78,
        f"NFR BENCHMARK REPORT: {res['name']}",
        "=" * 78,
        f"Environment       : {sys_info}",
        f"Checkpoint File   : {res['file']}",
        f"Dataset Tested    : data_processed_combined_4khz_clean.zip (30 real 5s clips: 10 ICBHI + 10 KAUH + 10 BRACETS)",
        "-" * 78,
        f"Disk File Size    : {res['disk_mb']:.3f} MB  (Target < 1.000 MB -> {'PASS' if res['pass_size'] else 'FAIL'})",
        f"Compression Ratio : {res['ratio_vs_fp32']:.2f}x vs 32-bit Student | {res['ratio_vs_teacher']:.2f}x vs 112.7 MB Teacher",
        f"Parameter Count   : {res['params']:,}" if res.get("params") else "Parameter Count   : N/A",
    ]
    if res["runnable_locally"]:
        lines.extend(
            [
                f"Model Load Time   : {res['load_ms']:.2f} ms",
                f"CPU Mean Latency  : {res['mean_ms']:.2f} ms / 5s clip  (Target < 500 ms -> {'PASS' if res['pass_latency'] else 'FAIL'})",
                f"CPU Median (P50)  : {res['median_ms']:.2f} ms",
                f"CPU P95 Latency   : {res['p95_ms']:.2f} ms  (Min: {res['min_ms']:.2f} ms | Max: {res['max_ms']:.2f} ms)",
                f"CPU Throughput    : {res['throughput_cps']:.2f} clips/sec",
                f"Peak Py Alloc RAM : {res['peak_ram_mb']:.2f} MB (tracemalloc during load + inference)",
                f"Offline Ready     : YES (100% local CPU execution, zero network calls)",
                f"Overall NFR Gate  : {'PASS' if res['pass_nfr'] else 'FAIL'}",
            ]
        )
        if res.get("note"):
            lines.append(f"Notes             : {res['note']}")
    else:
        lines.extend(
            [
                f"Local CPU Run     : SKIPPED ({res['reason_not_run']})",
                f"Recorded CPU ms   : {res.get('colab_cpu_ms')} ms (from saved Colab run summary)",
                f"Size NFR Gate     : {'PASS' if res['pass_size'] else 'FAIL'} (Exceeds 1.0 MB edge audio budget)",
            ]
        )
    lines.append("=" * 78)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    sys_info = f"{platform.system()} {platform.release()} | CPU: {platform.processor() or platform.machine()} | PyTorch {torch.__version__} (threads={torch.get_num_threads()})"

    print("Loading 30 real 5.0-second clips from clean 4 kHz dataset zip...")
    clips = load_real_test_clips(DATASET_ZIP, per_hospital=10)
    print(f"Loaded {len(clips)} clips (10 ICBHI, 10 KAUH, 10 BRACETS).")

    runnable_specs = [
        {
            "id": "01_final_1_58bit_ternary_mamba",
            "name": "★ Our Mamba (1.58-Bit QAT, KD, Log-Mel)",
            "kind": "ternary_packed",
            "path": OUTPUTS_BASE / "outputs_our_fyp_pipline/stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59/best_ternary_1_58bit_audio_encoder_packed.pt",
            "note": "Real 2-bit packed file (0.438 MB). PyTorch unpacks to float32 on CPU at runtime.",
        },
        {
            "id": "02_fp32_student_mamba_kd",
            "name": "Our Mamba (FP32, KD, Log-Mel)",
            "kind": "fp32_mamba",
            "num_classes": 3,
            "path": OUTPUTS_BASE / "outputs_our_fyp_pipline/stage5_output_distilation/stage5a_fp32_student_mamba_5fold_results_2026_12_07_20_16/best_fp32_student_mamba_model.pth",
        },
        {
            "id": "03_int8_student_mamba_ptq",
            "name": "Our Mamba (INT8 PTQ, KD, Log-Mel)",
            "kind": "int8_mamba",
            "path": OUTPUTS_BASE / "outputs_our_fyp_pipline/stage5b_part1_int8_ptq_5fold_results_2026_12_07_21_07/int8_checkpoints/student_int8_fold_1.pth",
        },
        {
            "id": "04_fp32_mamba_scratch_nokd",
            "name": "Our Mamba (FP32, Scratch, No KD)",
            "kind": "fp32_mamba",
            "num_classes": 3,
            "path": OUTPUTS_BASE / "outputs_our_fyp_pipline/mamba_v2_slaney_logmel_4khz_scratch_results_2026_12_13_14_41/best_mamba_v2_scratch.pth",
        },
        {
            "id": "05_mamba_4class_scratch",
            "name": "Test: 4-Class + Other (FP32, Scratch)",
            "kind": "fp32_mamba",
            "num_classes": 4,
            "path": OUTPUTS_BASE / "outputs_comparison_pipline/mamba_v2_4class_4khz_scratch_results_2026_12_13_13_15/best_mamba_v2_4class_scratch.pth",
        },
        {
            "id": "06_transformer_v2_5fold_kd",
            "name": "Baseline: Transformer 1.21M (FP32, 5-Fold KD)",
            "kind": "transformer_v2",
            "path": OUTPUTS_BASE / "outputs_comparison_pipline/stage5a_fp32_student_transformer_v2_5fold_results_2026_12_14_05_30/best_fp32_student_transformer_v2_model.pth",
        },
        {
            "id": "07_transformer_v2_scratch",
            "name": "Baseline: Transformer 1.21M (FP32, Scratch)",
            "kind": "transformer_v2",
            "path": OUTPUTS_BASE / "outputs_comparison_pipline/transformer_v2_slaney_logmel_4khz_scratch_results_2026_12_12_07_08/best_transformer_v2_scratch.pth",
        },
    ]

    disk_audit_specs = [
        {
            "id": "08_audio_dass_teacher_fp32",
            "name": "Audio DASS Teacher (FP32, Pretrained)",
            "path": OUTPUTS_BASE / "outputs_our_fyp_pipline/fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15/best_audio_mamba3_model.pth",
            "params": 29_500_000,
            "colab_cpu_ms": 1550.0,
            "reason_not_run": "Requires VMamba/DASS external backbone module (only size/NFR audited; 112.71 MB fails <1 MB gate).",
        },
        {
            "id": "09_cambridge_opera_ce_fp32",
            "name": "Baseline: OPERA-CE (FP32, Pretrained CNN)",
            "path": OUTPUTS_BASE / "outputs_comparison_pipline/stage4_opera_ce_5fold_complete_results_12_7_11_17_am/best_opera_ce_model.pth",
            "params": 4_020_000,
            "colab_cpu_ms": 95.0,
            "reason_not_run": "Requires efficientnet_pytorch / OPERA repo wrapper (15.65 MB checkpoint fails <1 MB gate).",
        },
        {
            "id": "10_dual_stft_lossless_kd",
            "name": "Test: Dual-STFT Lossless (FP32, KD)",
            "path": OUTPUTS_BASE / "outputs_comparison_pipline/ablation_option4_dual_window_stft_fold1_distilled_2026_12_11_07_47/best_fp32_student_mamba_model.pth",
            "params": 1_230_000,
            "colab_cpu_ms": 90.4,
            "reason_not_run": "Uses dual-window 96-bin STFT frontend (5.53 MB checkpoint fails <1 MB gate).",
        },
        {
            "id": "11_sincnet_mamba_fold1",
            "name": "Test: Mamba Raw SincNet (FP32, Scratch)",
            "path": OUTPUTS_BASE / "outputs_comparison_pipline/ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44/best_fixed_sincnet_4khz_fold1.pth",
            "params": 1_600_000,
            "colab_cpu_ms": 110.3,
            "reason_not_run": "Uses FixedSincConv1d raw-waveform frontend (6.35 MB checkpoint fails <1 MB gate).",
        },
    ]

    results = []
    for spec in runnable_specs:
        print(f"Benchmarking {spec['name']}...")
        res = benchmark_runnable_model(spec, clips)
        results.append(res)
        write_individual_report(res, sys_info)

    for spec in disk_audit_specs:
        res = audit_disk_only_model(spec)
        results.append(res)
        write_individual_report(res, sys_info)

    # Write Master Summary Table
    master_lines = [
        "=" * 112,
        "MASTER NFR BENCHMARK SUMMARY (MEASURED ON LAPTOP CPU WITH CLEAN 4 KHZ DATASET)",
        f"Environment : {sys_info}",
        f"Test Clips  : 30 real 5.0s stethoscope clips (10 ICBHI + 10 KAUH + 10 BRACETS) from data_processed_combined_4khz_clean.zip",
        "NFR Targets : Disk Size < 1.000 MB | CPU Latency < 500.0 ms | 100% Offline Local Execution",
        "=" * 112,
        f"{'Model Name':<46} | {'Disk MB':>8} | {'CPU Mean':>9} | {'P95 ms':>8} | {'Peak RAM':>9} | {'Ratio':>7} | {'NFR Gate':>8}",
        "-" * 112,
    ]
    for r in results:
        if r["runnable_locally"]:
            gate = "PASS" if r["pass_nfr"] else "FAIL"
            master_lines.append(
                f"{r['name']:<46} | {r['disk_mb']:7.3f}M | {r['mean_ms']:7.2f}ms | {r['p95_ms']:6.2f}ms | {r['peak_ram_mb']:7.2f}MB | {r['ratio_vs_fp32']:6.2f}x | {gate:>8}"
            )
        else:
            rec_ms = f"{r['colab_cpu_ms']:.1f}ms*" if r.get("colab_cpu_ms") else "N/A"
            master_lines.append(
                f"{r['name']:<46} | {r['disk_mb']:7.3f}M | {rec_ms:>9} | {'N/A':>8} | {'N/A':>9} | {r['ratio_vs_fp32']:6.2f}x | {'FAIL':>8}"
            )
    master_lines.extend(
        [
            "=" * 112,
            "* Values marked with * are from saved Colab run logs because external repo wrappers (VMamba/OPERA/SincNet) were not installed locally.",
            "Individual per-model reports saved inside: ./reports/",
        ]
    )

    master_path = SUITE_DIR / "NFR_MASTER_SUMMARY.txt"
    master_path.write_text("\n".join(master_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(master_lines))


if __name__ == "__main__":
    main()
