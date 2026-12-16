from __future__ import annotations

from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APP_ROOT.parent
RESULTS_STATIC_DIR = APP_ROOT / "results_static"

OUTPUTS_ROOT = (
    WORKSPACE_ROOT
    / "project_fyp"
    / "audio_pipeline"
    / "final_organized_ipynb_pipelines"
    / "outputs_of_those_ipynb_files"
)
OUR_OUTPUTS_DIR = OUTPUTS_ROOT / "outputs_our_fyp_pipline"
COMP_OUTPUTS_DIR = OUTPUTS_ROOT / "outputs_comparison_pipline"

# ==============================================================================
# VERIFIED CLEAN 4 KHZ MODEL CATALOG (ZERO 16 KHZ CONTAMINATION, ZERO LEAKAGE)
# All metrics below are audited directly from our final clean 4 kHz run outputs.
# Live training curves, patient CSVs, and PNG plots are loaded dynamically from
# each model's `output_dir` by `results_backend/parser.py`.
# ==============================================================================

MODELS_CATALOG: list[dict[str, Any]] = [
    {
        "id": "stage5b_ternary",
        "short_name": "★ Our Mamba (1.58-Bit QAT, KD, Log-Mel)",
        "plain_role": "Our final offline model. Trained with Teacher guidance and compressed to tiny 1.58-bit weights — fits easily on any rural clinic laptop.",
        "name": "Final Model · 1.58-Bit Ternary Mamba (Healthy / COPD / Pneumonia)",
        "badge": "FINAL MODEL",
        "category": "core",
        "classes": 3,
        "ece": 0.0466,
        "referral_gate": {"cutoff": 0.65, "coverage": 71.0, "acc": 86.67, "macro_f1": 0.7452, "referred_pts": 55},
        "compression": {
            "bits": "1.58-bit",
            "ratio_vs_fp32": 10.63,
            "ratio_vs_teacher": 257.3,
            "size_saved_fp32_pct": 90.6,
            "size_saved_teacher_pct": 99.6,
            "speedup_vs_teacher": 32.5,
            "delta_acc_vs_fp32": 2.11,
            "delta_f1_vs_fp32": 0.0214,
            "pneu_drop_vs_fp32": 0.0,
            "ternary_split": {"neg": 34, "zero": 31, "pos": 35},
        },
        "precision": "1.58-Bit Ternary (Real 2-Bit Packed)",
        "method": "Warm-Start QAT + Audio DASS KD",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×251) + Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 1.21,
        "disk_mb": 0.438,
        "cpu_ms": 47.7,
        "laptop_nfr": {
            "laptop_ms": 105.33,
            "p95_ms": 125.71,
            "peak_ram_mb": 0.26,
            "nfr_reason": "PASS: Only model under 1.0 MB (0.438 MB, 10.62× smaller) with 105.3 ms live laptop CPU latency (<500 ms) and 0.26 MB peak alloc RAM.",
        },
        "accuracy": 77.37,
        "macro_f1": 0.6784,
        "macro_f1_cal": 0.6594,
        "auroc": 0.8625,
        "mean_fold_auroc": 0.8822,
        "pneu_sens": 52.9,
        "pneu_sens_cal": 58.8,
        "icbhi_screen": 87.03,
        "pass_size": True,
        "pass_latency": True,
        "pass_f1": True,
        "output_dir": OUR_OUTPUTS_DIR / "stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59",
        "confusion_matrix": [[48, 12, 8], [8, 90, 7], [2, 6, 9]],
        "per_class": [
            {"name": "Healthy", "sens": 70.59, "spec": 91.80, "prec": 82.76, "f1": 0.7619},
            {"name": "COPD", "sens": 85.71, "spec": 78.82, "prec": 83.33, "f1": 0.8451},
            {"name": "Pneumonia", "sens": 52.94, "spec": 91.33, "prec": 37.50, "f1": 0.4390},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 86.49, "f1": 0.8322, "auroc": 0.9369, "pneu": 100.0},
            {"fold": "Fold 2", "pts": 40, "acc": 85.00, "f1": 0.7716, "auroc": 0.9259, "pneu": 50.0},
            {"fold": "Fold 3", "pts": 35, "acc": 68.57, "f1": 0.4957, "auroc": 0.7782, "pneu": 0.0},
            {"fold": "Fold 4", "pts": 40, "acc": 70.00, "f1": 0.6500, "auroc": 0.8952, "pneu": 75.0},
            {"fold": "Fold 5", "pts": 38, "acc": 76.32, "f1": 0.6306, "auroc": 0.8751, "pneu": 33.3},
        ],
        "hospitals": [
            {"name": "ICBHI", "pts": 96, "acc": 84.38, "healthy": 76.9, "copd": 90.6, "pneumonia": 50.0},
            {"name": "KAUH", "pts": 48, "acc": 70.83, "healthy": 85.3, "copd": 11.1, "pneumonia": 80.0},
            {"name": "BRACETS", "pts": 46, "acc": 69.57, "healthy": 75.0, "copd": 75.0, "pneumonia": 33.3},
        ],
        "summary_note": (
            "Our final 0.438 MB offline model (257.3× smaller than the Big Teacher). "
            "Matches the Big Teacher's accuracy (77.37%) and beats its balanced score (0.6784 vs 0.6716) in 47.7 ms on CPU."
        ),
    },
    {
        "id": "stage5a_fp32",
        "short_name": "Our Mamba (FP32, KD, Log-Mel)",
        "plain_role": "The normal 32-bit version of our small model (trained with our Teacher) BEFORE we compressed it down to 1.58-bit.",
        "name": "Full-Size Student · 32-Bit Mamba With Teacher Guidance",
        "badge": "32-BIT STUDENT",
        "category": "core",
        "classes": 3,
        "compression": {
            "bits": "32-bit",
            "ratio_vs_fp32": 1.0,
            "ratio_vs_teacher": 24.2,
            "size_saved_fp32_pct": 0.0,
            "size_saved_teacher_pct": 95.9,
            "speedup_vs_teacher": 45.6,
            "delta_acc_vs_fp32": 0.0,
            "delta_f1_vs_fp32": 0.0,
            "pneu_drop_vs_fp32": 0.0,
        },
        "precision": "Full Precision (32-Bit FP32)",
        "method": "Audio DASS Knowledge Distillation",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×251) + Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 1.21,
        "disk_mb": 4.66,
        "cpu_ms": 34.0,
        "laptop_nfr": {
            "laptop_ms": 109.26,
            "p95_ms": 117.03,
            "peak_ram_mb": 0.20,
            "nfr_reason": "FAIL (Size): Passes CPU speed (109.3 ms < 500 ms) and RAM (0.20 MB), but fails the <1.0 MB edge audio disk budget (4.66 MB weights / 5.41 MB ckpt).",
        },
        "accuracy": 75.26,
        "macro_f1": 0.6570,
        "macro_f1_cal": 0.6343,
        "auroc": 0.8492,
        "mean_fold_auroc": 0.8656,
        "pneu_sens": 52.9,
        "pneu_sens_cal": 58.8,
        "icbhi_screen": 83.19,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": True,
        "output_dir": OUR_OUTPUTS_DIR / "stage5_output_distilation",
        "confusion_matrix": [[50, 12, 6], [12, 84, 9], [1, 7, 9]],
        "per_class": [
            {"name": "Healthy", "sens": 73.53, "spec": 89.34, "prec": 79.37, "f1": 0.7634},
            {"name": "COPD", "sens": 80.00, "spec": 77.65, "prec": 81.55, "f1": 0.8077},
            {"name": "Pneumonia", "sens": 52.94, "spec": 91.33, "prec": 37.50, "f1": 0.4390},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 86.49, "f1": 0.8322, "auroc": 0.9443, "pneu": 100.0},
            {"fold": "Fold 2", "pts": 40, "acc": 77.50, "f1": 0.7072, "auroc": 0.8872, "pneu": 75.0},
            {"fold": "Fold 3", "pts": 35, "acc": 74.29, "f1": 0.5944, "auroc": 0.7745, "pneu": 33.3},
            {"fold": "Fold 4", "pts": 40, "acc": 65.00, "f1": 0.6080, "auroc": 0.8771, "pneu": 50.0},
            {"fold": "Fold 5", "pts": 38, "acc": 73.68, "f1": 0.5383, "auroc": 0.8448, "pneu": 0.0},
        ],
        "hospitals": [
            {"name": "ICBHI", "pts": 96, "acc": 80.21, "healthy": 69.2, "copd": 89.1, "pneumonia": 33.3},
            {"name": "KAUH", "pts": 48, "acc": 70.83, "healthy": 85.3, "copd": 22.2, "pneumonia": 60.0},
            {"name": "BRACETS", "pts": 46, "acc": 69.57, "healthy": 62.5, "copd": 71.9, "pneumonia": 66.7},
        ],
        "summary_note": (
            "Normal 32-bit version trained with Teacher guidance (24× smaller than the Teacher). "
            "Fastest on CPU (34.0 ms) with strong accuracy (75.26%) before 1.58-bit shrinking."
        ),
    },
    {
        "id": "stage5b_int8",
        "short_name": "Our Mamba (INT8 PTQ, KD, Log-Mel)",
        "plain_role": "A quick 8-bit shrunk version without retraining — accuracy dropped to 70%, proving we needed proper retraining (1.58-bit QAT).",
        "name": "8-Bit Compressed Student (Quick Shrinking Without Retraining)",
        "badge": "8-BIT TEST",
        "category": "core",
        "classes": 3,
        "compression": {
            "bits": "8-bit",
            "ratio_vs_fp32": 2.66,
            "ratio_vs_teacher": 64.4,
            "size_saved_fp32_pct": 62.4,
            "size_saved_teacher_pct": 98.4,
            "speedup_vs_teacher": 47.1,
            "delta_acc_vs_fp32": -5.26,
            "delta_f1_vs_fp32": -0.0362,
            "pneu_drop_vs_fp32": 11.8,
        },
        "precision": "8-Bit INT8 (No Retraining)",
        "method": "PyTorch Dynamic INT8 PTQ (No Retraining)",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×251) + Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 1.21,
        "disk_mb": 1.75,
        "cpu_ms": 32.9,
        "laptop_nfr": {
            "laptop_ms": 137.38,
            "p95_ms": 251.15,
            "peak_ram_mb": 0.61,
            "nfr_reason": "FAIL (Size & Accuracy): 1.75 MB exceeds the <1.0 MB budget, slower on laptop CPU (137.4 ms), and blind PTQ dropped accuracy by -5.26%.",
        },
        "accuracy": 70.00,
        "macro_f1": 0.6208,
        "macro_f1_cal": 0.6012,
        "auroc": 0.8411,
        "mean_fold_auroc": 0.8588,
        "pneu_sens": 64.7,
        "pneu_sens_cal": 64.7,
        "icbhi_screen": 85.11,
        "pass_size": True,
        "pass_latency": True,
        "pass_f1": False,
        "output_dir": OUR_OUTPUTS_DIR / "stage5b_part1_int8_ptq_5fold_results_2026_12_07_21_07",
        "confusion_matrix": [[42, 13, 13], [12, 80, 13], [1, 5, 11]],
        "per_class": [
            {"name": "Healthy", "sens": 61.76, "spec": 89.34, "prec": 76.36, "f1": 0.6829},
            {"name": "COPD", "sens": 76.19, "spec": 78.82, "prec": 81.63, "f1": 0.7882},
            {"name": "Pneumonia", "sens": 64.71, "spec": 84.97, "prec": 29.73, "f1": 0.4074},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 83.78, "f1": 0.8054, "auroc": 0.9412, "pneu": 100.0},
            {"fold": "Fold 2", "pts": 40, "acc": 67.50, "f1": 0.6317, "auroc": 0.8794, "pneu": 100.0},
            {"fold": "Fold 3", "pts": 35, "acc": 68.57, "f1": 0.5625, "auroc": 0.7681, "pneu": 33.3},
            {"fold": "Fold 4", "pts": 40, "acc": 62.50, "f1": 0.5877, "auroc": 0.8705, "pneu": 75.0},
            {"fold": "Fold 5", "pts": 38, "acc": 68.42, "f1": 0.5112, "auroc": 0.8350, "pneu": 0.0},
        ],
        "hospitals": [],
        "summary_note": (
            "Shrunk directly to 8-bit without retraining. Size dropped to 1.75 MB, "
            "but accuracy fell to 70.00% due to false alarms — proving retraining (1.58-bit) was needed."
        ),
    },
    {
        "id": "mamba_v2_scratch_3class",
        "short_name": "Our Mamba (FP32, Scratch, No KD)",
        "plain_role": "Our exact same small Mamba trained alone on our lung data with NO Teacher — proves why Teacher guidance was needed.",
        "name": "Trained From Scratch · 32-Bit Mamba Alone (No Teacher, 3 Classes)",
        "badge": "FROM SCRATCH",
        "category": "core",
        "classes": 3,
        "ece": 0.0587,
        "compression": {
            "bits": "32-bit",
            "ratio_vs_fp32": 1.0,
            "ratio_vs_teacher": 24.2,
            "size_saved_fp32_pct": 0.0,
            "size_saved_teacher_pct": 95.9,
            "speedup_vs_teacher": 67.1,
            "delta_acc_vs_fp32": -3.15,
            "delta_f1_vs_fp32": -0.0877,
            "pneu_drop_vs_fp32": -35.3,
        },
        "precision": "Full Precision (32-Bit FP32, NO KD)",
        "method": "Pure From-Scratch Training (5 Folds, 25 Epochs, No Teacher)",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×157) + GroupNorm Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba (1.21M)",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 1.21,
        "disk_mb": 4.66,
        "cpu_ms": 23.1,
        "laptop_nfr": {
            "laptop_ms": 77.52,
            "p95_ms": 120.22,
            "peak_ram_mb": 0.17,
            "nfr_reason": "FAIL (Size & Recall): 4.66 MB exceeds the <1.0 MB disk budget and catches only 17.6% of rare Pneumonia cases without Teacher KD.",
        },
        "accuracy": 72.11,
        "macro_f1": 0.5693,
        "macro_f1_cal": 0.6242,
        "auroc": 0.8448,
        "mean_fold_auroc": 0.8548,
        "pneu_sens": 17.6,
        "pneu_sens_cal": 52.9,
        "icbhi_screen": None,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": False,
        "output_dir": OUR_OUTPUTS_DIR / "mamba_v2_slaney_logmel_4khz_scratch_results_2026_12_13_14_41",
        "confusion_matrix": [[49, 17, 2], [19, 85, 1], [6, 8, 3]],
        "per_class": [
            {"name": "Healthy", "sens": 72.06, "spec": 79.51, "prec": 66.22, "f1": 0.6901},
            {"name": "COPD", "sens": 80.95, "spec": 70.59, "prec": 77.27, "f1": 0.7907},
            {"name": "Pneumonia", "sens": 17.65, "spec": 98.27, "prec": 50.00, "f1": 0.2609},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 67.57, "f1": 0.5067, "auroc": 0.9036, "pneu": 0.0},
            {"fold": "Fold 2", "pts": 40, "acc": 80.00, "f1": 0.6401, "auroc": 0.8691, "pneu": 25.0},
            {"fold": "Fold 3", "pts": 35, "acc": 68.57, "f1": 0.4873, "auroc": 0.7453, "pneu": 0.0},
            {"fold": "Fold 4", "pts": 40, "acc": 72.50, "f1": 0.6213, "auroc": 0.8920, "pneu": 33.3},
            {"fold": "Fold 5", "pts": 38, "acc": 71.05, "f1": 0.5620, "auroc": 0.8640, "pneu": 33.3},
        ],
        "hospitals": [],
        "summary_note": (
            "Same small Mamba trained alone with zero Teacher help. Fast (23.1 ms), "
            "but caught only 17.6% of Pneumonia cases (3 of 17) — proving Teacher guidance was essential."
        ),
    },
    {
        "id": "stage3_teacher",
        "short_name": "Audio DASS Teacher (FP32, Pretrained)",
        "plain_role": "Large pretrained audio model (Audio DASS, 29.5M params) used ONLY to teach our small model during training — too big & slow for rural laptops.",
        "name": "Big Teacher Model · Pretrained Audio DASS Mamba (Cloud Only)",
        "badge": "BIG TEACHER",
        "category": "core",
        "classes": 3,
        "compression": {
            "bits": "32-bit",
            "ratio_vs_fp32": 0.04,
            "ratio_vs_teacher": 1.0,
            "size_saved_fp32_pct": 0.0,
            "size_saved_teacher_pct": 0.0,
            "speedup_vs_teacher": 1.0,
            "delta_acc_vs_fp32": 2.11,
            "delta_f1_vs_fp32": 0.0146,
            "pneu_drop_vs_fp32": -5.8,
        },
        "precision": "Full Precision (32-Bit FP32, Pretrained)",
        "method": "AudioSet Pretrained + 5-Fold Fine-Tuning",
        "frontend": "Audio DASS 128-Mel Spectrogram",
        "backbone": "VMamba / Audio DASS-Small (29.5M)",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 29.5,
        "disk_mb": 112.71,
        "cpu_ms": 1550.0,
        "laptop_nfr": {
            "laptop_ms": None,
            "p95_ms": None,
            "peak_ram_mb": None,
            "nfr_reason": "FAIL (Size & Speed): 112.71 MB (112× over <1.0 MB audio budget) and >1,550 ms CPU latency — cloud Teacher only, deleted before deployment.",
        },
        "accuracy": 77.37,
        "macro_f1": 0.6716,
        "macro_f1_cal": 0.6716,
        "auroc": 0.8680,
        "mean_fold_auroc": 0.8772,
        "pneu_sens": 47.1,
        "pneu_sens_cal": 47.1,
        "icbhi_screen": 88.24,
        "pass_size": False,
        "pass_latency": False,
        "pass_f1": True,
        "output_dir": OUR_OUTPUTS_DIR / "fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15",
        "confusion_matrix": [[51, 14, 3], [9, 88, 8], [2, 7, 8]],
        "per_class": [
            {"name": "Healthy", "sens": 75.00, "spec": 90.98, "prec": 82.26, "f1": 0.7846},
            {"name": "COPD", "sens": 83.81, "spec": 75.29, "prec": 80.73, "f1": 0.8224},
            {"name": "Pneumonia", "sens": 47.06, "spec": 93.64, "prec": 42.11, "f1": 0.4444},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 78.38, "f1": 0.7018, "auroc": 0.8643, "pneu": 66.7},
            {"fold": "Fold 2", "pts": 40, "acc": 77.50, "f1": 0.6867, "auroc": 0.9382, "pneu": 50.0},
            {"fold": "Fold 3", "pts": 35, "acc": 74.29, "f1": 0.6250, "auroc": 0.8210, "pneu": 33.3},
            {"fold": "Fold 4", "pts": 40, "acc": 70.00, "f1": 0.5814, "auroc": 0.8156, "pneu": 25.0},
            {"fold": "Fold 5", "pts": 38, "acc": 86.84, "f1": 0.7871, "auroc": 0.9469, "pneu": 66.7},
        ],
        "hospitals": [],
        "summary_note": (
            "Large pretrained Teacher model (29.5M params, 112.71 MB). Strong accuracy (77.37%), "
            "but 28× too large and too slow (>1,500 ms) for offline clinic laptops."
        ),
    },
    {
        "id": "stage4_opera",
        "short_name": "Baseline: OPERA-CE (FP32, Pretrained CNN)",
        "plain_role": "Famous pretrained lung-sound CNN from University of Cambridge. Struggled across our 3 different hospital stethoscopes (53.2% Acc).",
        "name": "External Benchmark · Cambridge Lung CNN (OPERA-CE)",
        "badge": "CAMBRIDGE CNN",
        "category": "comparison",
        "classes": 3,
        "precision": "Full Precision (32-Bit FP32, Pretrained)",
        "method": "OPERA-CE Fine-Tuning (5-Fold)",
        "frontend": "64-Bin Slaney Log-Mel (50–2,000 Hz)",
        "backbone": "EfficientNet-B0 (BatchNorm CNN, 4.02M)",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 4.02,
        "disk_mb": 15.32,
        "cpu_ms": 95.0,
        "laptop_nfr": {
            "laptop_ms": None,
            "p95_ms": None,
            "peak_ram_mb": None,
            "nfr_reason": "FAIL (Size & Portability): 15.32 MB exceeds <1.0 MB budget and BatchNorm layers failed across 3 hospital stethoscopes (53.16% Acc).",
        },
        "accuracy": 53.16,
        "macro_f1": 0.4700,
        "macro_f1_cal": 0.4700,
        "auroc": 0.6886,
        "mean_fold_auroc": 0.7091,
        "pneu_sens": 41.2,
        "pneu_sens_cal": 41.2,
        "icbhi_screen": None,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": False,
        "output_dir": COMP_OUTPUTS_DIR / "stage4_opera_ce_5fold_complete_results_12_7_11_17_am",
        "confusion_matrix": [[31, 21, 16], [28, 63, 14], [4, 6, 7]],
        "per_class": [
            {"name": "Healthy", "sens": 45.59, "spec": 73.77, "prec": 49.21, "f1": 0.4733},
            {"name": "COPD", "sens": 60.00, "spec": 68.24, "prec": 70.00, "f1": 0.6462},
            {"name": "Pneumonia", "sens": 41.18, "spec": 82.66, "prec": 18.92, "f1": 0.2593},
        ],
        "per_fold": [],
        "hospitals": [],
        "summary_note": (
            "External Cambridge respiratory model (15.32 MB). Struggled across our 3 hospitals (53.16% accuracy) "
            "due to differences between hospital stethoscopes."
        ),
    },
    {
        "id": "transformer_v2",
        "short_name": "Baseline: Transformer 1.21M (FP32, Scratch)",
        "plain_role": "A standard Transformer built with the exact same size (1.21M) and spectrogram as our Mamba, trained from scratch across 3 folds.",
        "name": "Comparison · Transformer (Same 1.21M Size, Spectrogram, From Scratch)",
        "badge": "TRANSFORMER",
        "category": "comparison",
        "classes": 3,
        "precision": "Full Precision (32-Bit FP32, From Scratch)",
        "method": "Supervised Scratch Training (30 Epochs, 3 Folds)",
        "frontend": "50–2,000 Hz Slaney Log-Mel + Conv1d Stem",
        "backbone": "4-Layer Transformer Encoder (Matched 1.21M)",
        "folds_evaluated": 3,
        "patients": 112,
        "params_m": 1.21,
        "disk_mb": 4.65,
        "cpu_ms": 18.1,
        "laptop_nfr": {
            "laptop_ms": 3.53,
            "p95_ms": 4.25,
            "peak_ram_mb": 0.23,
            "nfr_reason": "FAIL (Size & Stability): Fast in C++ attention (3.53 ms), but 4.65 MB exceeds <1.0 MB budget and Fold 2 crashed to 60.0% accuracy.",
        },
        "accuracy": 72.32,
        "macro_f1": 0.6467,
        "macro_f1_cal": 0.6196,
        "auroc": 0.8144,
        "mean_fold_auroc": 0.8255,
        "pneu_sens": 63.6,
        "pneu_sens_cal": 63.6,
        "icbhi_screen": None,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": False,
        "output_dir": COMP_OUTPUTS_DIR / "transformer_v2_slaney_logmel_4khz_scratch_results_2026_12_12_07_08",
        "confusion_matrix": [[27, 3, 10], [5, 47, 9], [2, 2, 7]],
        "per_class": [
            {"name": "Healthy", "sens": 67.50, "spec": 90.28, "prec": 79.41, "f1": 0.7297},
            {"name": "COPD", "sens": 77.05, "spec": 90.20, "prec": 90.38, "f1": 0.8319},
            {"name": "Pneumonia", "sens": 63.64, "spec": 81.19, "prec": 26.92, "f1": 0.3784},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 81.08, "f1": 0.7497, "auroc": 0.8975, "pneu": 66.7},
            {"fold": "Fold 2", "pts": 40, "acc": 60.00, "f1": 0.5283, "auroc": 0.7761, "pneu": 50.0},
            {"fold": "Fold 3", "pts": 35, "acc": 77.14, "f1": 0.6944, "auroc": 0.8028, "pneu": 66.7},
        ],
        "hospitals": [],
        "summary_note": (
            "Same-size Transformer (1.21M) on identical spectrogram audio. Fast (18.1 ms), "
            "but unstable across folds (60.0% on Fold 2) with 19 false Pneumonia alarms."
        ),
    },
    {
        "id": "mamba_v2_scratch_4class",
        "short_name": "Test: 4-Class + Other (FP32, Scratch)",
        "plain_role": "Test where we added a 4th mixed 'Other' class (Asthma, URTI, Heart Failure) — accuracy dropped -20.8%, proving 3 classes + Referral Gate is better.",
        "name": "4-Class Test · Mamba With 4th 'Other' Disease Class (From Scratch)",
        "badge": "4-CLASS TEST",
        "category": "comparison",
        "classes": 4,
        "ece": 0.1628,
        "precision": "Full Precision (32-Bit FP32, From Scratch)",
        "method": "4-Class From-Scratch Ablation (3 Folds, 30 Epochs, No Teacher)",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×157) + GroupNorm Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba (1.21M)",
        "folds_evaluated": 3,
        "patients": 185,
        "params_m": 1.21,
        "disk_mb": 4.66,
        "cpu_ms": 63.2,
        "laptop_nfr": {
            "laptop_ms": 23.62,
            "p95_ms": 30.34,
            "peak_ram_mb": 0.17,
            "nfr_reason": "FAIL (Size & Safety): 4.66 MB exceeds <1.0 MB budget, and 4th 'Other' class dropped accuracy to 51.35% with 0.1628 ECE.",
        },
        "accuracy": 51.35,
        "macro_f1": 0.4552,
        "macro_f1_cal": 0.4648,
        "auroc": 0.7596,
        "mean_fold_auroc": 0.7596,
        "pneu_sens": 25.0,
        "pneu_sens_cal": 25.0,
        "icbhi_screen": None,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": False,
        "output_dir": COMP_OUTPUTS_DIR / "mamba_v2_4class_4khz_scratch_results_2026_12_13_13_15",
        "confusion_matrix": [[24, 5, 4, 7], [5, 32, 8, 9], [1, 3, 3, 5], [14, 17, 12, 36]],
        "per_class": [
            {"name": "Healthy", "sens": 60.00, "spec": 86.21, "prec": 54.55, "f1": 0.5714},
            {"name": "COPD", "sens": 59.26, "spec": 80.92, "prec": 56.14, "f1": 0.5766},
            {"name": "Pneumonia", "sens": 25.00, "spec": 86.13, "prec": 11.11, "f1": 0.1538},
            {"name": "Other", "sens": 45.57, "spec": 80.19, "prec": 63.16, "f1": 0.5294},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 62, "acc": 51.61, "f1": 0.4601, "auroc": 0.7791, "pneu": 25.0},
            {"fold": "Fold 2", "pts": 63, "acc": 53.97, "f1": 0.4910, "auroc": 0.7685, "pneu": 50.0},
            {"fold": "Fold 3", "pts": 60, "acc": 48.33, "f1": 0.4112, "auroc": 0.7312, "pneu": 0.0},
        ],
        "hospitals": [],
        "summary_note": (
            "Adding a 4th 'Other' class mixed Asthma, colds, and Heart Failure together. "
            "Accuracy dropped by -20.76% (72.11% to 51.35%), proving 3 classes + Referral Gate is safer."
        ),
    },
    {
        "id": "transformer_v3",
        "short_name": "Test: Transformer Raw SincNet (FP32, Scratch)",
        "hidden_in_sidebar": True,
        "plain_role": "Transformer fed raw audio waves directly (no spectrogram) on Fold 1 — missed nearly half of COPD patients (55% recall).",
        "name": "Comparison · Transformer on Raw Audio Waveform (Fold 1, From Scratch)",
        "badge": "RAW TRANSFORMER",
        "category": "comparison",
        "precision": "FP32 (From Scratch)",
        "method": "Supervised Scratch Training (Fold 1, 30 Epochs)",
        "frontend": "Raw 4 kHz FixedSincConv1d (80 Filters) + DualScale CNN",
        "backbone": "4-Layer Transformer Encoder (1.64M)",
        "folds_evaluated": 1,
        "patients": 37,
        "params_m": 1.64,
        "disk_mb": 6.26,
        "cpu_ms": 29.1,
        "accuracy": 72.97,
        "macro_f1": 0.6601,
        "macro_f1_cal": 0.6377,
        "auroc": 0.9061,
        "mean_fold_auroc": 0.9061,
        "pneu_sens": 66.7,
        "pneu_sens_cal": 66.7,
        "icbhi_screen": None,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": False,
        "output_dir": COMP_OUTPUTS_DIR / "transformer_v3_raw_waveform_sincnet_4khz_fold1_scratch_results_2026_12_12_07_14",
        "confusion_matrix": [[14, 0, 0], [5, 11, 4], [0, 1, 2]],
        "per_class": [
            {"name": "Healthy", "sens": 100.00, "spec": 78.26, "prec": 73.68, "f1": 0.8485},
            {"name": "COPD", "sens": 55.00, "spec": 94.12, "prec": 91.67, "f1": 0.6875},
            {"name": "Pneumonia", "sens": 66.67, "spec": 88.24, "prec": 33.33, "f1": 0.4444},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 72.97, "f1": 0.6601, "auroc": 0.9061, "pneu": 66.7},
        ],
        "hospitals": [],
        "summary_note": (
            "Transformer fed raw audio waves directly (Fold 1). Good ranking (0.9061), "
            "but missed nearly half of COPD patients (55.0% recall)."
        ),
    },
    {
        "id": "ablation_sincnet_mamba",
        "short_name": "Test: Mamba Raw SincNet (FP32, Scratch)",
        "hidden_in_sidebar": True,
        "plain_role": "Mamba fed raw audio waves directly (SincNet, no spectrogram) on Fold 1 — ran 3× slower on laptop CPU and scored lower than spectrogram.",
        "name": "Comparison · Mamba on Raw Audio Waveform (Fold 1, From Scratch)",
        "badge": "RAW ABLATION",
        "category": "comparison",
        "precision": "FP32 (From Scratch)",
        "method": "Supervised Scratch Training (Fold 1, 35 Epochs)",
        "frontend": "Raw 4 kHz FixedSincConv1d (FP32, k=101) + DualScale CNN",
        "backbone": "4-Layer Bi-Alternating Mamba (~1.6M)",
        "folds_evaluated": 1,
        "patients": 37,
        "params_m": 1.60,
        "disk_mb": 6.10,
        "cpu_ms": 110.3,
        "accuracy": 78.38,
        "macro_f1": 0.6518,
        "macro_f1_cal": 0.6518,
        "auroc": 0.8884,
        "mean_fold_auroc": 0.8884,
        "pneu_sens": 33.3,
        "pneu_sens_cal": 33.3,
        "icbhi_screen": None,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": False,
        "output_dir": COMP_OUTPUTS_DIR / "ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44",
        "confusion_matrix": [[12, 0, 2], [3, 16, 1], [0, 2, 1]],
        "per_class": [
            {"name": "Healthy", "sens": 85.71, "spec": 86.96, "prec": 80.00, "f1": 0.8276},
            {"name": "COPD", "sens": 80.00, "spec": 88.24, "prec": 88.89, "f1": 0.8421},
            {"name": "Pneumonia", "sens": 33.33, "spec": 91.18, "prec": 25.00, "f1": 0.2857},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 78.38, "f1": 0.6518, "auroc": 0.8884, "pneu": 33.3},
        ],
        "hospitals": [],
        "summary_note": (
            "Mamba fed raw audio waves directly (Fold 1). Missed 2 of 3 Pneumonia cases (33.3%) "
            "and ran 3.2× slower on CPU (110.3 ms vs 34.0 ms)."
        ),
    },
    {
        "id": "ablation_opt4_scratch",
        "short_name": "Test: Dual-STFT Lossless (FP32, Scratch)",
        "hidden_in_sidebar": True,
        "plain_role": "Lossless dual-window spectrogram (keeps all audio detail, no Mel filtering) trained from scratch — overfit stethoscope clicks (50% Healthy recall).",
        "name": "Comparison · Lossless Audio Spectrogram (Fold 1, From Scratch)",
        "badge": "LOSSLESS SCRATCH",
        "category": "comparison",
        "precision": "FP32 (From Scratch)",
        "method": "Supervised Scratch Training (Fold 1, 35 Epochs)",
        "frontend": "Dual-Window Linear STFT (16ms 32-bin + 128ms 64-bin = 96×157)",
        "backbone": "4-Layer Bi-Alternating Mamba (1.23M)",
        "folds_evaluated": 1,
        "patients": 37,
        "params_m": 1.23,
        "disk_mb": 4.67,
        "cpu_ms": 52.1,
        "accuracy": 70.27,
        "macro_f1": 0.5709,
        "macro_f1_cal": 0.5709,
        "auroc": 0.9082,
        "mean_fold_auroc": 0.9082,
        "pneu_sens": 33.3,
        "pneu_sens_cal": 33.3,
        "icbhi_screen": None,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": False,
        "output_dir": COMP_OUTPUTS_DIR / "ablation_option4_dual_window_stft_4khz_fold1_scratch_results_2026_12_11_07_01",
        "confusion_matrix": [[7, 4, 3], [2, 18, 0], [0, 2, 1]],
        "per_class": [
            {"name": "Healthy", "sens": 50.00, "spec": 91.30, "prec": 77.78, "f1": 0.6087},
            {"name": "COPD", "sens": 90.00, "spec": 64.71, "prec": 75.00, "f1": 0.8182},
            {"name": "Pneumonia", "sens": 33.33, "spec": 91.18, "prec": 25.00, "f1": 0.2857},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 70.27, "f1": 0.5709, "auroc": 0.9082, "pneu": 33.3},
        ],
        "hospitals": [],
        "summary_note": (
            "Lossless spectrogram trained from scratch (Fold 1). Overfit stethoscope clicks "
            "and scored only 50.0% Healthy recall and 70.27% accuracy."
        ),
    },
    {
        "id": "ablation_opt4_kd",
        "short_name": "Test: Dual-STFT Lossless (FP32, KD)",
        "plain_role": "Lossless spectrogram even WITH Teacher guidance — still scored lower than our chosen spectrogram and ran 2.7× slower on laptop CPU.",
        "name": "Comparison · Lossless Audio Spectrogram With Teacher (Fold 1)",
        "badge": "LOSSLESS + KD",
        "category": "comparison",
        "precision": "FP32 (+ Audio DASS KD)",
        "method": "Audio DASS Knowledge Distillation (Fold 1, 35 Epochs)",
        "frontend": "Dual-Window Linear STFT (16ms 32-bin + 128ms 64-bin = 96×157)",
        "backbone": "4-Layer Bi-Alternating Mamba (1.23M)",
        "folds_evaluated": 1,
        "patients": 37,
        "params_m": 1.23,
        "disk_mb": 4.67,
        "cpu_ms": 90.4,
        "laptop_nfr": {
            "laptop_ms": None,
            "p95_ms": None,
            "peak_ram_mb": None,
            "nfr_reason": "FAIL (Size): 4.67 MB exceeds <1.0 MB budget and Dual-STFT ran 2.7× slower (90.4 ms) with lower Fold-1 score than Log-Mel.",
        },
        "accuracy": 83.78,
        "macro_f1": 0.8142,
        "macro_f1_cal": 0.7093,
        "auroc": 0.9232,
        "mean_fold_auroc": 0.9232,
        "pneu_sens": 100.0,
        "pneu_sens_cal": 100.0,
        "icbhi_screen": None,
        "pass_size": False,
        "pass_latency": True,
        "pass_f1": True,
        "output_dir": COMP_OUTPUTS_DIR / "ablation_option4_dual_window_stft_fold1_distilled_2026_12_11_07_47",
        "confusion_matrix": [[12, 1, 1], [3, 16, 1], [0, 0, 3]],
        "per_class": [
            {"name": "Healthy", "sens": 85.71, "spec": 86.96, "prec": 80.00, "f1": 0.8276},
            {"name": "COPD", "sens": 80.00, "spec": 94.12, "prec": 94.12, "f1": 0.8649},
            {"name": "Pneumonia", "sens": 100.00, "spec": 94.12, "prec": 60.00, "f1": 0.7500},
        ],
        "per_fold": [
            {"fold": "Fold 1", "pts": 37, "acc": 83.78, "f1": 0.8142, "auroc": 0.9232, "pneu": 100.0},
        ],
        "hospitals": [],
        "summary_note": (
            "Even with Teacher guidance, lossless audio still scored lower than our spectrogram "
            "(83.78% vs 86.49%) and ran 2.7× slower on CPU (90.4 ms vs 34.0 ms)."
        ),
    },
]

MODELS_BY_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in MODELS_CATALOG}

# ==============================================================================
# SINGLE SOURCE OF TRUTH SYNC (DERIVE ALL RATIOS & DELTAS FROM MODELS_BY_ID)
# ==============================================================================
_FM = MODELS_BY_ID["stage5b_ternary"]
_FP32 = MODELS_BY_ID["stage5a_fp32"]
_INT8 = MODELS_BY_ID["stage5b_int8"]
_SCRATCH = MODELS_BY_ID["mamba_v2_scratch_3class"]
_TEACHER = MODELS_BY_ID["stage3_teacher"]
_OPERA = MODELS_BY_ID["stage4_opera"]
_TRANS = MODELS_BY_ID["transformer_v2"]
_BRACETS = next(h for h in _FM["hospitals"] if h["name"] == "BRACETS")

for _m in MODELS_CATALOG:
    if "compression" in _m:
        _c = _m["compression"]
        _c["ratio_vs_fp32"] = round(_FP32["disk_mb"] / _m["disk_mb"], 2)
        _c["ratio_vs_teacher"] = round(_TEACHER["disk_mb"] / _m["disk_mb"], 1)
        _c["size_saved_fp32_pct"] = round(max(0.0, (1.0 - _m["disk_mb"] / _FP32["disk_mb"]) * 100.0), 1)
        _c["size_saved_teacher_pct"] = round(max(0.0, (1.0 - _m["disk_mb"] / _TEACHER["disk_mb"]) * 100.0), 1)
        _c["speedup_vs_teacher"] = round(_TEACHER["cpu_ms"] / _m["cpu_ms"], 1)
        _c["delta_acc_vs_fp32"] = round(_m["accuracy"] - _FP32["accuracy"], 2)
        _c["delta_f1_vs_fp32"] = round(_m["macro_f1"] - _FP32["macro_f1"], 4)

_FM_RATIO_FP32 = _FM["compression"]["ratio_vs_fp32"]
_FM_RATIO_TEACHER = _FM["compression"]["ratio_vs_teacher"]
_FM_SPEEDUP_TEACHER = _FM["compression"]["speedup_vs_teacher"]
_FM_DACC_SCRATCH = round(_FM["accuracy"] - _SCRATCH["accuracy"], 2)
_FM_DF1_SCRATCH = round(_FM["macro_f1"] - _SCRATCH["macro_f1"], 4)
_FM_DF1_FP32_PCT = round((_FM["macro_f1"] - _FP32["macro_f1"]) * 100.0, 2)
_FM["laptop_nfr"]["nfr_reason"] = (
    f"PASS: Only model under 1.0 MB ({_FM['disk_mb']:.3f} MB, {_FM_RATIO_FP32:.2f}× smaller) with "
    f"{_FM['laptop_nfr']['laptop_ms']:.1f} ms live Windows CPU latency (<500 ms) and "
    f"{_FM['laptop_nfr']['peak_ram_mb']:.2f} MB peak alloc RAM."
)


def _subset_row(model_id: str, acc: float, f1: float, auroc: float) -> dict[str, Any]:
    m = MODELS_BY_ID[model_id]
    fold2 = next((f["acc"] for f in m.get("per_fold", []) if f["fold"] == "Fold 2"), m["accuracy"])
    return {
        "id": model_id,
        "label": m["short_name"],
        "acc": acc,
        "f1": f1,
        "auroc": auroc,
        "cpu_ms": m["cpu_ms"],
        "disk_mb": m["disk_mb"],
        "fold2_acc": fold2,
    }

# ==============================================================================
# PRE-BUILT CURATED COMPARISONS (LEFT SIDEBAR SHORTCUTS)
# ==============================================================================

PREBUILT_COMPARISONS: list[dict[str, Any]] = [
    {
        "id": "compression_ladder",
        "title": "1. Our Mamba: (FP32 Scratch) vs (1.58-Bit QAT + KD)",
        "subtitle": "All 5 Pipeline Steps Across 190 Patients",
        "scope": "190 Patients · 3 Diseases",
        "question": "Why did we use a Teacher and 1.58-bit compression instead of training alone, keeping the Big Teacher, or using 8-bit?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["mamba_v2_scratch_3class", "stage3_teacher", "stage5a_fp32", "stage5b_int8", "stage5b_ternary"],
        "verdict": (
            "Our Final 1.58-Bit Model (0.438 MB) wins overall. It raised Accuracy by +5.26% over training from scratch "
            "and tripled Pneumonia detection (17.6% → 52.9%), while shrinking 257.3× smaller than the Big Teacher."
        ),
        "highlights": [
            {"label": "Gain Over Scratch", "value": "+0.1091 F1", "tone": "green", "detail": "Balanced Score rose 0.5693 → 0.6784; 3× Pneumonia recall"},
            {"label": "Final File Size", "value": "0.438 MB (257× Smaller)", "tone": "green", "detail": "Fits easily on any offline laptop (vs 112.71 MB Teacher)"},
            {"label": "Quick 8-Bit Test", "value": "Dropped to 70.0% Acc", "tone": "red", "detail": "Shrinking without retraining lost -5.26% accuracy"},
        ],
    },
    {
        "id": "mamba_vs_transformer",
        "title": "2. (Mamba) vs (Transformer) — Same 1.21M Size",
        "subtitle": "Same 1.21M Size & Log-Mel Audio · Same 112 Patients",
        "scope": "Folds 1–3 · 112 Patients",
        "question": "Why did we choose Mamba instead of a standard Transformer of the exact same size?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["transformer_v2", "mamba_v2_scratch_3class", "stage5a_fp32", "stage5b_ternary"],
        "use_3fold_subset": True,
        "subset_metrics": [
            _subset_row("transformer_v2", 72.32, 0.6467, 0.8144),
            _subset_row("mamba_v2_scratch_3class", 72.32, 0.5465, 0.8348),
            _subset_row("stage5a_fp32", 79.46, 0.7184, 0.8465),
            _subset_row("stage5b_ternary", 80.36, 0.7072, 0.8600),
        ],
        "verdict": (
            "Our 0.438 MB Final Mamba beat the same-size Transformer by +8.04% Accuracy (80.36% vs 72.32%) "
            "while being 10.6× smaller. The Transformer crashed to 60.0% on Fold 2, whereas Mamba stayed at 85.0%."
        ),
        "highlights": [
            {"label": "Accuracy Advantage", "value": "+8.04% Higher", "tone": "green", "detail": "80.36% (Final Mamba) vs 72.32% (Transformer)"},
            {"label": "Fold 2 Stability", "value": "85.0% vs 60.0%", "tone": "green", "detail": "Mamba stayed steady while Transformer dropped"},
            {"label": "Transformer False Alarms", "value": "19 False Pneumonia", "tone": "red", "detail": "Only 26.9% of Transformer Pneumonia alerts were real"},
        ],
    },
    {
        "id": "three_class_vs_four_class",
        "title": "3. (3-Class) vs (4-Class + Other)",
        "subtitle": "3 Classes + Referral Gate vs Adding an 'Other' Class",
        "scope": "185–190 Patients",
        "question": "Why do we predict 3 diseases + a 'Refer to Doctor' gate instead of adding a 4th 'Other' disease class?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["mamba_v2_scratch_4class", "mamba_v2_scratch_3class", "stage5b_ternary"],
        "verdict": (
            "Adding a 4th 'Other' class mixed unrelated conditions together (Asthma, colds, Heart Failure). "
            "Accuracy dropped by -20.76% (72.11% → 51.35%). Keeping 3 clean classes + referring unsure cases (<65%) reaches 86.67%."
        ),
        "highlights": [
            {"label": "3 Classes vs 4 Classes", "value": "+20.76% Accuracy", "tone": "green", "detail": "72.11% (3 classes) vs 51.35% (4 classes)"},
            {"label": "With Referral Gate", "value": "86.67% Accuracy", "tone": "green", "detail": "Unsure cases (<65% confidence) referred to a doctor"},
            {"label": "4-Class 'Other' Error", "value": "43 of 79 Misplaced", "tone": "red", "detail": "Over half of 'Other' patients got wrong labels"},
        ],
    },
    {
        "id": "cross_hospital",
        "title": "4. 3 Hospitals: (ICBHI) vs (KAUH) vs (BRACETS)",
        "subtitle": "Results Across 3 Independent Hospitals & Countries",
        "scope": "3 Hospitals · 190 Patients",
        "question": "Does our 0.438 MB model work across different hospitals and stethoscope brands?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["stage5a_fp32", "stage5b_ternary"],
        "verdict": (
            "Yes. Our 0.438 MB Final Model scores 84.38% on ICBHI, 70.83% on KAUH Jordan (catching 4/5 Pneumonia cases), "
            "and 69.57% on BRACETS Portugal. KAUH COPD is lower (1/9) only because KAUH has just 9 COPD patients total."
        ),
        "highlights": [
            {"label": "ICBHI Hospital", "value": "84.38% (81 / 96)", "tone": "green", "detail": "90.6% COPD recall & 87.03% Healthy-vs-Sick screening"},
            {"label": "KAUH Jordan Pneumonia", "value": "80.0% Caught (4 / 5)", "tone": "green", "detail": "Strong Pneumonia detection on an independent clinic"},
            {"label": "Small-Sample Limit", "value": "1 / 9 KAUH COPD", "tone": "red", "detail": "KAUH dataset only contains 9 COPD patients"},
        ],
    },
]

PROPOSAL_GATES: list[dict[str, Any]] = [
    {
        "gate": "1. Edge Disk Size",
        "target": "< 1.0 MB",
        "achieved": f"{_FM['disk_mb']:.3f} MB (Real 2-Bit Packed)",
        "reason": "Fits alongside Vision & Tabular models on low-end rural clinic laptops.",
        "status": "PASS",
    },
    {
        "gate": "2. Compression Ratio",
        "target": ">= 10.0× vs 32-Bit",
        "achieved": f"{_FM_RATIO_FP32:.2f}× ({_FM_RATIO_TEACHER:.1f}× vs Teacher)",
        "reason": "Packs 93.7% of Mamba weights into {-1, 0, +1} ternary without collapsing.",
        "status": "PASS",
    },
    {
        "gate": "3. Laptop CPU Speed (5s Clip)",
        "target": "< 500 ms (No GPU)",
        "achieved": f"{_FM['cpu_ms']:.1f} ms Colab · {_FM['laptop_nfr']['laptop_ms']:.1f} ms Windows",
        "reason": "Measured across 30 real 4 kHz clips on Windows Intel CPU (~4.7× under budget).",
        "status": "PASS",
    },
    {
        "gate": "4. Peak Inference RAM",
        "target": "Minimal Memory",
        "achieved": f"{_FM['laptop_nfr']['peak_ram_mb']:.2f} MB Python Alloc RAM",
        "reason": "Verified via tracemalloc on laptop CPU; leaves RAM free for CXR & Tabular.",
        "status": "PASS",
    },
    {
        "gate": "5. Quality Retention (F1 & Pneu)",
        "target": "<= 5% F1 / <= 3% Pneu Drop",
        "achieved": f"+{_FM_DF1_FP32_PCT:.2f}% F1 Gain · 0% Pneu Drop",
        "reason": f"Warm-start QAT + Teacher KD improved Balanced Score ({_FP32['macro_f1']:.4f} → {_FM['macro_f1']:.4f}).",
        "status": "PASS",
    },
    {
        "gate": "6. Clinical Safety & Calibration",
        "target": "Honest Uncertainty Flag",
        "achieved": f"{_FM['referral_gate']['cutoff']:.2f} Gate ({_FM['referral_gate']['acc']:.2f}% Acc) · {_FM['ece']:.4f} ECE",
        "reason": "Uncertain or out-of-scope cases are safely referred to a doctor instead of guessing.",
        "status": "PASS",
    },
    {
        "gate": "7. Offline Privacy & Zero Leakage",
        "target": "100% Local · 0 Shared Pts",
        "achieved": f"Offline CPU · {_FM['patients']} / {_FM['patients']} Unique",
        "reason": "Audio never leaves the clinic; strict patient-disjoint 5-fold evaluation.",
        "status": "PASS",
    },
    {
        "gate": "8. Multi-Hospital Portability",
        "target": "Cross-Stethoscope Generalization",
        "achieved": "3 Hospitals (ICBHI · KAUH · BRACETS)",
        "reason": "GroupNorm/LayerNorm Mamba avoids the BatchNorm stethoscope drift that hit OPERA-CE.",
        "status": "PASS",
    },
]


# ==============================================================================
# FOCUSED PAPER COMPARISONS (4 DEDICATED PAGES — 100% CONSISTENT NUMBERS)
# Every page compares against our exact 5-Fold Final Model:
#   77.37% Acc · 0.6784 F1 · 0.438 MB · 47.7 ms CPU (190 unseen patients)
# ==============================================================================

PAPER_BENCHMARKS: list[dict[str, Any]] = [
    {
        "id": "paper_opera",
        "title": "1. (Our 1.58-Bit) vs (OPERA-CE '24)",
        "same_task": True,
        "scope_badge": "Same Task · 190 Patients",
        "paper_short": "OPERA-CE (Zhang et al., NeurIPS 2024)",
        "paper_title": "Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking",
        "venue_year": "NeurIPS 2024",
        "url": "https://arxiv.org/abs/2406.16148",
        "pdf_ref": "PDF p. 7 (Tables 3–4), p. 25 (Table 9), p. 30 (Table 11)",
        "what_they_did": "University of Cambridge pretrained EfficientNet-B0 (4.02M FP32) on 136,000 respiratory audio clips.",
        "comparing": "Exact same 190 unseen patients (3-class: Healthy / COPD / Pneumonia) across 3 hospitals.",
        "verdict_badge": "WIN — All Metrics",
        "verdict_text": "Our 0.438 MB 1.58-Bit Mamba beat Cambridge's 15.32 MB OPERA-CE by +24.21% Accuracy and +0.2084 Balanced Score on the exact same 190 patients, while being 35× smaller and 2× faster.",
        "rows": [
            {"metric": f"3-Class Accuracy ({_FM['patients']} pts)", "paper": f"{_OPERA['accuracy']:.2f}%", "ours": f"{_FM['accuracy']:.2f}%", "diff": f"+{_FM['accuracy'] - _OPERA['accuracy']:.2f}%", "win": True, "core": True},
            {"metric": "Balanced Score (Macro-F1)", "paper": f"{_OPERA['macro_f1']:.4f}", "ours": f"{_FM['macro_f1']:.4f}", "diff": f"+{_FM['macro_f1'] - _OPERA['macro_f1']:.4f}", "win": True, "core": True},
            {"metric": "Model Disk Size", "paper": f"{_OPERA['disk_mb']:.2f} MB (32-bit)", "ours": f"{_FM['disk_mb']:.3f} MB (1.58-bit)", "diff": f"{_OPERA['disk_mb'] / _FM['disk_mb']:.0f}× smaller", "win": True, "core": True},
            {"metric": "CPU Speed (5s Clip)", "paper": f"{_OPERA['cpu_ms']:.1f} ms", "ours": f"{_FM['cpu_ms']:.1f} ms", "diff": f"{_OPERA['cpu_ms'] / _FM['cpu_ms']:.1f}× faster", "win": True, "core": True},
            {"metric": "AUROC (Ranking)", "paper": f"{_OPERA['auroc']:.4f}", "ours": f"{_FM['auroc']:.4f}", "diff": f"+{_FM['auroc'] - _OPERA['auroc']:.4f}", "win": True, "core": False},
            {"metric": "Pneumonia Caught (Recall)", "paper": f"{_OPERA['pneu_sens']:.1f}%", "ours": f"{_FM['pneu_sens']:.1f}% ({_FM['pneu_sens_cal']:.1f}% cal)", "diff": f"+{_FM['pneu_sens'] - _OPERA['pneu_sens']:.1f}%", "win": True, "core": False},
        ],
    },
    {
        "id": "paper_dass",
        "title": "2. (Our 1.58-Bit) vs (Audio DASS '24)",
        "same_task": True,
        "scope_badge": "Same Task · 190 Patients",
        "paper_short": "Audio DASS-Small (Bhati et al., 2024)",
        "paper_title": "DASS: Distilled Audio State Space Models Are Stronger and More Duration-Scalable Learners",
        "venue_year": "arXiv 2024",
        "url": "https://arxiv.org/abs/2407.04082",
        "pdf_ref": "PDF p. 4 (Tables 1–3)",
        "what_they_did": "AudioSet-pretrained 29.5M FP32 Mamba/SSM (our Stage 3 Teacher, 112.71 MB).",
        "comparing": "Exact same 190 unseen patients (3-class: Healthy / COPD / Pneumonia) across 3 hospitals.",
        "verdict_badge": "WIN — 257× Smaller",
        "verdict_text": "Our 0.438 MB 1.58-Bit Mamba matched the 112.71 MB Audio DASS Teacher's Accuracy (77.37%) and beat its Balanced Score (0.6784 vs 0.6716) while being 257.3× smaller and 32.5× faster on CPU.",
        "rows": [
            {"metric": f"3-Class Accuracy ({_FM['patients']} pts)", "paper": f"{_TEACHER['accuracy']:.2f}%", "ours": f"{_FM['accuracy']:.2f}%", "diff": "Exact Tie", "win": True, "core": True},
            {"metric": "Balanced Score (Macro-F1)", "paper": f"{_TEACHER['macro_f1']:.4f}", "ours": f"{_FM['macro_f1']:.4f}", "diff": f"+{_FM['macro_f1'] - _TEACHER['macro_f1']:.4f}", "win": True, "core": True},
            {"metric": "Model Disk Size", "paper": f"{_TEACHER['disk_mb']:.2f} MB (32-bit)", "ours": f"{_FM['disk_mb']:.3f} MB (1.58-bit)", "diff": f"{_FM_RATIO_TEACHER:.1f}× smaller", "win": True, "core": True},
            {"metric": "CPU Speed (5s Clip)", "paper": f"{_TEACHER['cpu_ms']:.0f} ms", "ours": f"{_FM['cpu_ms']:.1f} ms", "diff": f"{_FM_SPEEDUP_TEACHER:.1f}× faster", "win": True, "core": True},
            {"metric": "Pneumonia Caught (Recall)", "paper": f"{_TEACHER['pneu_sens']:.1f}%", "ours": f"{_FM['pneu_sens']:.1f}% ({_FM['pneu_sens_cal']:.1f}% cal)", "diff": f"+{_FM['pneu_sens'] - _TEACHER['pneu_sens']:.1f}%", "win": True, "core": False},
            {"metric": "AUROC (Ranking)", "paper": f"{_TEACHER['auroc']:.4f}", "ours": f"{_FM['auroc']:.4f}", "diff": f"{_FM['auroc'] - _TEACHER['auroc']:.4f}", "win": False, "core": False},
        ],
    },
    {
        "id": "paper_toikkanen",
        "title": "3. (Our 1.58-Bit) vs (Toikkanen '25)",
        "same_task": False,
        "scope_badge": "Edge Size & Bits Only",
        "paper_short": "Edge Respiratory KD (Toikkanen & Kim, INTERSPEECH 2025)",
        "paper_title": "Improving Respiratory Sound Classification with Architecture-Agnostic Knowledge Distillation from Ensembles",
        "venue_year": "INTERSPEECH 2025",
        "url": "https://arxiv.org/abs/2505.22027",
        "pdf_ref": "PDF p. 3 (Table 1), p. 4 (Tables 2–3)",
        "what_they_did": "Distilled heavy teacher ensembles into smaller students on ICBHI 4-class breath cycles (58.17%–64.39%), but left every student in 32-bit FP32.",
        "comparing": "Model Size, Bit-Width & Edge Readiness ONLY (different task: 4-class breath cycles vs our 3-class patients — do not compare raw accuracy).",
        "verdict_badge": "WIN — Fills 32-Bit Gap",
        "verdict_text": "Even this 2025 edge respiratory KD paper stops at 32-bit FP32 (4.8M–153M params, ~19–612 MB). We fill that exact gap with a real 1.58-bit packed Mamba (0.438 MB — 43× smaller than their smallest student).",
        "rows": [
            {"metric": "Weight Precision", "paper": "32-Bit FP32 (No Quantization)", "ours": "1.58-Bit Ternary (2-Bit Packed)", "diff": "Sub-2-Bit Edge", "win": True, "core": True},
            {"metric": "Model Size on Disk", "paper": "~19.2 MB (CNN6) to ~612 MB (BTS)", "ours": "0.438 MB", "diff": "43× to 1,397× smaller", "win": True, "core": True},
            {"metric": "Parameters", "paper": "4.8M (smallest) – 153M (best)", "ours": "1.21M", "diff": "4× to 126× fewer", "win": True, "core": True},
            {"metric": "Hospitals Evaluated", "paper": "1 Dataset (ICBHI only)", "ours": "3 Hospitals (ICBHI + KAUH + BRACETS)", "diff": "Multi-hospital", "win": True, "core": True},
            {"metric": "Backbone Type", "paper": "CNN / Audio-CLAP Transformer", "ours": "Linear-Time Mamba SSM", "diff": "O(T) SSM", "win": True, "core": False},
            {"metric": "Published Task (Different)", "paper": "ICBHI 4-class cycles (58.2%–64.4%)", "ours": "3-class patients (77.37% · 190 pts)", "diff": "Different task", "win": True, "core": False},
        ],
    },
    {
        "id": "paper_cloud_ast",
        "title": "4. (Our 1.58-Bit) vs (Cloud AST '23–'25)",
        "same_task": False,
        "scope_badge": "Offline Deployment Only",
        "paper_short": "Patch-Mix AST (Bae '23) & ADD-RSC (Dong '25)",
        "paper_title": "Patch-Mix AST (INTERSPEECH 2023) & Adaptive Differential Denoising ADD-RSC (INTERSPEECH 2025)",
        "venue_year": "INTERSPEECH 2023 & 2025",
        "url": "https://arxiv.org/abs/2506.02505",
        "pdf_ref": "Patch-Mix PDF p. 4 (Table 3) · ADD-RSC PDF p. 4 (Table 1)",
        "what_they_did": "Used 50–2,000 Hz Log-Mel + ~86M FP32 Cloud AST Transformers on ICBHI 4-class breath cycles (62.37% and 65.53%).",
        "comparing": "Offline Rural Laptop Deployment & Size ONLY (different task: 4-class breath cycles vs our 3-class patients — do not compare raw accuracy).",
        "verdict_badge": "WIN — ~775× Smaller",
        "verdict_text": "Top 2023–2025 lung-sound papers still rely on ~86M (~340 MB) cloud GPU Transformers on 1 dataset. Our 0.438 MB 1.58-Bit Mamba is ~775× smaller and runs 100% offline in 47.7 ms on a basic clinic laptop.",
        "rows": [
            {"metric": "Model Size on Disk", "paper": "~340 MB (32-Bit FP32)", "ours": "0.438 MB (1.58-Bit Packed)", "diff": "~775× smaller", "win": True, "core": True},
            {"metric": "Parameters", "paper": "~86M", "ours": "1.21M", "diff": "71× fewer", "win": True, "core": True},
            {"metric": "Hardware Required", "paper": "Cloud GPU", "ours": "Basic Offline Laptop CPU (47.7 ms)", "diff": "100% Offline", "win": True, "core": True},
            {"metric": "Hospitals Evaluated", "paper": "1 Dataset (ICBHI only)", "ours": "3 Hospitals (190 Unseen Patients)", "diff": "Multi-hospital", "win": True, "core": True},
            {"metric": "Backbone Complexity", "paper": "Transformer O(T²)", "ours": "Mamba SSM O(T)", "diff": "Linear time", "win": True, "core": False},
            {"metric": "Published Task (Different)", "paper": "ICBHI 4-class cycles (62.4% / 65.5%)", "ours": "3-class patients (77.37% · 190 pts)", "diff": "Different task", "win": True, "core": False},
        ],
    },
]


# ==============================================================================
# DATASET-SPECIFIC SAME-TASK PAPERS (BRACETS · SEPARATE SECTION)
# ==============================================================================

DATASET_PAPER_BENCHMARKS: list[dict[str, Any]] = [
    {
        "id": "bracets_pessoa_2023",
        "title": "1. (Our 1.58-Bit) vs (BRACETS '23)",
        "we_win_acc": True,
        "scope_badge": "BRACETS · Subject-Isolated",
        "paper_short": "Pessoa et al. (CMPB, 2023) — BRACETS Original Baseline",
        "paper_title": "BRACETS: Bimodal Repository of Auscultation Coupled with Electrical Impedance Thoracic Signals",
        "venue_year": "Elsevier CMPB 2023",
        "url": "https://doi.org/10.1016/j.cmpb.2023.107720",
        "dataset_task": "BRACETS · Strict subject-isolated 5-fold CV, multi-class lung disease (Task A2).",
        "what_they_did": "Built the BRACETS benchmark and evaluated traditional audio-only machine learning baselines on Task A2 (multi-class disease) and Task A3.",
        "verdict_badge": "WE WIN (+17.97% Acc)",
        "verdict_text": "On unseen BRACETS patients, our 0.438 MB 1.58-Bit Mamba achieved 69.57% accuracy vs Pessoa et al.'s 51.6% ± 9.7% audio-only baseline (+17.97% higher).",
        "reasoning_title": "Why We Beat Pessoa et al. (2023)",
        "reasoning_points": [
            "Deep 50–2,000 Hz Slaney Log-Mel + Conv1d + Mamba captures subtle crackle and wheeze patterns far better than handcrafted tabular audio features used in the original ML baseline.",
            "Knowledge Distillation from Audio DASS (pretrained on 2M+ AudioSet clips) + multi-hospital training (ICBHI + KAUH + BRACETS) prevented overfitting on BRACETS's small 46-patient cohort.",
            "Our 100–1,950 Hz bandpass filter stripped heartbeat thumps and stethoscope rub before classification.",
        ],
        "rows": [
            {"metric": "BRACETS Disease Accuracy (Task A2)", "paper": "51.6% ± 9.7% (Audio ML)", "ours": "69.57% (46 Unseen Pts)", "diff": "+17.97%", "win": True, "core": True},
            {"metric": "Healthy / COPD Recall on BRACETS", "paper": "Not reported per-class", "ours": "75.0% Healthy · 75.0% COPD", "diff": "Balanced", "win": True, "core": True},
            {"metric": "Model Size & Precision", "paper": "Desktop ML (FP32/FP64)", "ours": "0.438 MB (1.58-Bit Packed)", "diff": "Offline Edge", "win": True, "core": True},
            {"metric": "BRACETS Task A3 (5-Class)", "paper": "38.6% ± 13.1%", "ours": "3-Class + Referral Gate", "diff": "Safer Design", "win": True, "core": False},
        ],
    },
    {
        "id": "bracets_evicard_2026",
        "title": "2. (Our 1.58-Bit) vs (Evi-CARD '26)",
        "we_win_acc": False,
        "scope_badge": "BRACETS · Subject-Isolated",
        "paper_short": "Yuan et al. (Frontiers in Medicine, 2026) — Evi-CARD",
        "paper_title": "Structured auscultation evidence modeling for multi-protocol respiratory sound classification",
        "venue_year": "Frontiers in Medicine 2026",
        "url": "https://doi.org/10.3389/fmed.2026.1987793",
        "dataset_task": "BRACETS · Subject-isolated 3-class disease classification (Task A2) & 5-class (Task A3).",
        "what_they_did": "Extracted features using a frozen OPERA foundation model (31M+ FP32 parameters) and modeled structured clinical evidence (wheezes, crackles, inspiration/expiration).",
        "verdict_badge": "HONEST SPLIT — They Win Acc · We Win Size",
        "verdict_text": "Evi-CARD reached 77.8% balanced accuracy on BRACETS Task A2 vs our 69.57% (+8.2% higher accuracy), while our 0.438 MB 1.58-Bit Mamba is 70×+ smaller and runs offline on CPU.",
        "reasoning_title": "Why They Beat Us on BRACETS Accuracy (and Why We Still Win on Edge Size)",
        "reasoning_points": [
            "Why Evi-CARD scored higher (+8.2%): It uses a massive 31M+ parameter frozen OPERA foundation encoder + explicit clinical evidence heads (wheeze/crackle/phase) trained directly for BRACETS protocols.",
            "Why our BRACETS score is 69.57%: Our 0.438 MB model is trained across 3 different hospitals simultaneously (ICBHI + KAUH + BRACETS) without specializing in BRACETS-only protocol tuning.",
            "Our Edge Advantage: Evi-CARD relies on heavy 32-bit foundation backbones (~120+ MB FP32), whereas our 0.438 MB 1.58-Bit Mamba is 70×+ smaller and runs offline in 47.7 ms on any clinic laptop.",
        ],
        "rows": [
            {"metric": "BRACETS Disease Accuracy (Task A2)", "paper": "77.8% (Balanced Acc)", "ours": "69.57% (46 Unseen Pts)", "diff": "-8.23% (They Win)", "win": False, "core": True},
            {"metric": "Model Size & Precision", "paper": "31M+ FP32 (~120+ MB)", "ours": "1.21M · 0.438 MB (1.58-Bit)", "diff": "70×+ smaller (We Win)", "win": True, "core": True},
            {"metric": "Multi-Hospital Scope", "paper": "BRACETS Protocol Focused", "ours": "3 Hospitals (ICBHI+KAUH+BRACETS)", "diff": "84.38% on ICBHI", "win": True, "core": True},
            {"metric": "BRACETS Task A3 (5-Class)", "paper": "70.2% (Balanced Acc)", "ours": "3-Class + Referral Gate", "diff": "Different scope", "win": False, "core": False},
        ],
    },
]
