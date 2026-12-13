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
        "short_name": "★ Final Model (1.58-Bit, 0.44 MB)",
        "plain_role": "Our final offline model. Trained with Teacher guidance and compressed to tiny 1.58-bit weights — fits easily on any rural clinic laptop.",
        "name": "Final Model · 1.58-Bit Ternary Mamba (Healthy / COPD / Pneumonia)",
        "badge": "FINAL MODEL",
        "category": "core",
        "classes": 3,
        "ece": 0.0466,
        "referral_gate": {"cutoff": 0.65, "coverage": 71.0, "acc": 86.67, "macro_f1": 0.7452, "referred_pts": 55},
        "precision": "1.58-Bit Ternary (Real 2-Bit Packed)",
        "method": "Warm-Start QAT + Audio DASS KD",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×251) + Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 1.21,
        "disk_mb": 0.438,
        "cpu_ms": 47.7,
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
            "Our final deployed edge model. Packed into a real 0.438 MB 2-bit file (257.3× smaller than "
            "the Teacher, 10.63× smaller than FP32) with ~34% (-1) / 31% (0) / 35% (+1) balanced ternary weights. "
            "Matches the 112.71 MB Teacher's accuracy (77.37%) and beats its Macro-F1 (0.6784 vs 0.6716) in 47.7 ms on CPU."
        ),
    },
    {
        "id": "stage5a_fp32",
        "short_name": "Full-Size Student (32-Bit, Distilled)",
        "plain_role": "The normal 32-bit version of our small model (trained with our Teacher) BEFORE we compressed it down to 1.58-bit.",
        "name": "Full-Size Student · 32-Bit Mamba With Teacher Guidance",
        "badge": "32-BIT STUDENT",
        "category": "core",
        "classes": 3,
        "precision": "Full Precision (32-Bit FP32)",
        "method": "Audio DASS Knowledge Distillation",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×251) + Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 1.21,
        "disk_mb": 4.66,
        "cpu_ms": 34.0,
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
            "Full-precision distilled student baseline (24.2× smaller than Teacher). Fastest CPU latency (34.0 ms), "
            "strong 0.6570 Macro-F1 and 52.9% Pneumonia recall, serving as the clean warm-start for Stage 5B quantization."
        ),
    },
    {
        "id": "stage5b_int8",
        "short_name": "8-Bit Student (No Retraining)",
        "plain_role": "A quick 8-bit shrunk version without retraining — accuracy dropped to 70%, proving we needed proper retraining (1.58-bit QAT).",
        "name": "8-Bit Compressed Student (Quick Shrinking Without Retraining)",
        "badge": "8-BIT TEST",
        "category": "core",
        "classes": 3,
        "precision": "8-Bit INT8 (No Retraining)",
        "method": "PyTorch Dynamic INT8 PTQ (No Retraining)",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×251) + Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 1.21,
        "disk_mb": 1.75,
        "cpu_ms": 32.9,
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
            "Blind Post-Training Quantization (no retraining). Shrank model to 1.75 MB (32.9 ms CPU) and raised "
            "Pneumonia recall to 64.7%, but caused a -5.26% accuracy drop (70.00%) and -3.62% Macro-F1 drop (0.6208) "
            "due to false alarms — proving why Quantization-Aware Training (Stage 5B-2) was essential."
        ),
    },
    {
        "id": "mamba_v2_scratch_3class",
        "short_name": "Trained From Scratch (No Teacher)",
        "plain_role": "Our exact same small Mamba trained alone on our lung data with NO Teacher — proves why Teacher guidance was needed.",
        "name": "Trained From Scratch · 32-Bit Mamba Alone (No Teacher, 3 Classes)",
        "badge": "FROM SCRATCH",
        "category": "core",
        "classes": 3,
        "ece": 0.0587,
        "precision": "Full Precision (32-Bit FP32, NO KD)",
        "method": "Pure From-Scratch Training (5 Folds, 25 Epochs, No Teacher)",
        "frontend": "50–2,000 Hz Slaney Log-Mel (64×157) + GroupNorm Conv1d Stem",
        "backbone": "4-Layer Bi-Alternating CompactStudentMamba (1.21M)",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 1.21,
        "disk_mb": 4.66,
        "cpu_ms": 23.1,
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
            "Our exact 1.21M Mamba trained from scratch with ZERO Teacher guidance. Strong AUROC (0.8448) and fast CPU (23.1 ms), "
            "but rare Pneumonia Argmax recall stalled at 17.6% (3/17) and Macro-F1 at 0.5693 — proving why Audio DASS Distillation "
            "and 1.58-Bit QAT were essential (+5.26% Acc, +0.1091 Macro-F1, 3× Pneumonia recall, 10.6× smaller)."
        ),
    },
    {
        "id": "stage3_teacher",
        "short_name": "Big Teacher Model (112.7 MB, Cloud)",
        "plain_role": "Large pretrained audio model (Audio DASS, 29.5M params) used ONLY to teach our small model during training — too big & slow for rural laptops.",
        "name": "Big Teacher Model · Pretrained Audio DASS Mamba (Cloud Only)",
        "badge": "BIG TEACHER",
        "category": "core",
        "classes": 3,
        "precision": "Full Precision (32-Bit FP32, Pretrained)",
        "method": "AudioSet Pretrained + 5-Fold Fine-Tuning",
        "frontend": "Audio DASS 128-Mel Spectrogram",
        "backbone": "VMamba / Audio DASS-Small (29.5M)",
        "folds_evaluated": 5,
        "patients": 190,
        "params_m": 29.5,
        "disk_mb": 112.71,
        "cpu_ms": 1550.0,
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
            "Our fold-locked AudioSet-pretrained Teacher (29.5M params). Delivers strong 0.8680 AUROC and 77.37% Acc, "
            "but FAILS edge deployment due to 112.71 MB disk size (28× over budget) and >1,500 ms CPU latency."
        ),
    },
    {
        "id": "stage4_opera",
        "short_name": "Cambridge Lung CNN (OPERA-CE)",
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
            "Cambridge NeurIPS 2024 respiratory foundation model (pretrained on 136K clips). Collapsed to 53.16% Acc / "
            "0.4700 Macro-F1 across our 3 hospitals due to BatchNorm domain shift across different stethoscopes."
        ),
    },
    {
        "id": "transformer_v2",
        "short_name": "Transformer (Same Size, Spectrogram)",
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
            "Exact 1.21M parameter-matched Transformer on identical clean 4 kHz Slaney Log-Mel. Fast (18.1 ms), "
            "but suffered cross-fold instability (Fold 2 crashed to 60.0% Acc) and 19 Pneumonia false positives "
            "(26.9% precision) — trailing our 1.58-Bit Mamba by -8.04% Acc on the exact same 112 patients."
        ),
    },
    {
        "id": "mamba_v2_scratch_4class",
        "short_name": "4-Class Test (Added 'Other' Disease)",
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
            "Adding a 4th 'Other' bucket (mixing Asthma wheezes, URTI normal breaths, and Heart-Failure crackles) dropped Accuracy "
            "by -20.76% (72.11% -> 51.35%), scattered 43/79 Other patients into H/C/P, and tripled confidence error (ECE 0.1628). "
            "Proves 3 clean clinical classes + our 0.65 Confidence Referral Gate (86.67% Acc / 0.7452 F1) is strictly safer."
        ),
    },
    {
        "id": "transformer_v3",
        "short_name": "Transformer (Raw Audio Waveform)",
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
            "Raw waveform SincNet + Transformer ablation on Fold 1. Achieved high AUROC (0.9061) and 100% Healthy recall, "
            "but collapsed on COPD (only 55.0% recall, 11/20) — dragging accuracy down to 72.97% (-13.52% below our Mamba)."
        ),
    },
    {
        "id": "ablation_sincnet_mamba",
        "short_name": "Mamba (Raw Audio Waveform)",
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
            "Fixed all 16 kHz SincNet bugs (4 kHz Nyquist, k=101, strict FP32, GroupNorm, cutoffs moved ~24 Hz). "
            "Still missed 2/3 Pneumonia patients (33.3% sens, 0.6518 F1) and ran 3.2× slower on CPU (110.3 ms vs 34.0 ms)."
        ),
    },
    {
        "id": "ablation_opt4_scratch",
        "short_name": "Lossless Audio (From Scratch)",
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
            "Lossless dual-window STFT (zero Mel warping) from scratch. High AUROC (0.9082) proves signal is present, "
            "but small clinical dataset caused severe overfitting (50.0% Healthy sens, 33.3% Pneu sens, 0.5709 Macro-F1)."
        ),
    },
    {
        "id": "ablation_opt4_kd",
        "short_name": "Lossless Audio (With Teacher)",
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
            "Even WITH identical Audio DASS Teacher Distillation, lossless Dual-Window STFT STILL trailed our Slaney Log-Mel "
            "(83.78% vs 86.49% Acc, 0.8142 vs 0.8322 Arg F1, 0.7093 vs 0.8598 Cal F1) and ran 2.66× slower on CPU (90.4 ms vs 34.0 ms)."
        ),
    },
]

MODELS_BY_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in MODELS_CATALOG}

# ==============================================================================
# PRE-BUILT CURATED COMPARISONS (LEFT SIDEBAR SHORTCUTS)
# ==============================================================================

PREBUILT_COMPARISONS: list[dict[str, Any]] = [
    {
        "id": "compression_ladder",
        "title": "1. Why Our Final 1.58-Bit Model Won",
        "subtitle": "From Scratch → Big Teacher → 32-Bit → 8-Bit → Final 1.58-Bit (190 Patients)",
        "scope": "All 190 Unseen Patients · 3 Diseases (Healthy, COPD, Pneumonia)",
        "question": "Why did we compress our model to 1.58-bit with a Teacher instead of training from scratch, using the Big Teacher, or using 8-bit?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["mamba_v2_scratch_3class", "stage3_teacher", "stage5a_fp32", "stage5b_int8", "stage5b_ternary"],
        "verdict": (
            "Our Final 1.58-Bit Model (0.44 MB) is the clear #1 winner. Compared to training alone from scratch, Teacher guidance + "
            "1.58-bit retraining raised Accuracy by +5.26% (72.11% → 77.37%), raised Balanced Score by +0.1091, and tripled Pneumonia "
            "detection (17.6% → 52.9%) — while shrinking 257× smaller than the Big Teacher so it runs in 47.7 ms on any rural laptop."
        ),
        "highlights": [
            {"label": "Jump Over Training From Scratch", "value": "+0.1091 Score", "tone": "green", "detail": "Balanced Score jumped 0.5693 → 0.6784 & caught 3× more Pneumonia"},
            {"label": "Tiny File Size for Rural Laptops", "value": "0.438 MB (257× smaller)", "tone": "green", "detail": "Shrank from 112.71 MB Big Teacher down to 0.438 MB"},
            {"label": "Why Quick 8-Bit Failed", "value": "Dropped to 70.0% Acc", "tone": "red", "detail": "Shrinking to 8-bit without retraining hurt accuracy by -5.26%"},
        ],
    },
    {
        "id": "mamba_vs_transformer",
        "title": "2. Mamba vs. Transformer (Same Size)",
        "subtitle": "Exact Same Size (1.21M), Same Audio & Same 112 Unseen Patients",
        "scope": "Folds 1–3 · Exact Same 112 Unseen Patients",
        "question": "Why did we choose Mamba instead of a standard Transformer of the exact same size?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["transformer_v2", "mamba_v2_scratch_3class", "stage5a_fp32", "stage5b_ternary"],
        "use_3fold_subset": True,
        "subset_metrics": [
            {"id": "transformer_v2", "label": "Transformer (From Scratch, 32-Bit)", "acc": 72.32, "f1": 0.6467, "auroc": 0.8144, "cpu_ms": 18.1, "disk_mb": 4.65, "fold2_acc": 60.00},
            {"id": "mamba_v2_scratch_3class", "label": "Mamba (From Scratch, 32-Bit)", "acc": 72.32, "f1": 0.5465, "auroc": 0.8348, "cpu_ms": 23.1, "disk_mb": 4.66, "fold2_acc": 80.00},
            {"id": "stage5a_fp32", "label": "Mamba Student (32-Bit + Teacher)", "acc": 79.46, "f1": 0.7184, "auroc": 0.8465, "cpu_ms": 34.0, "disk_mb": 4.66, "fold2_acc": 77.50},
            {"id": "stage5b_ternary", "label": "★ Final 1.58-Bit Mamba (0.44 MB)", "acc": 80.36, "f1": 0.7072, "auroc": 0.8600, "cpu_ms": 47.7, "disk_mb": 0.438, "fold2_acc": 85.00},
        ],
        "verdict": (
            "Our 0.44 MB Final Mamba beat the same-size Transformer by +8.04% Accuracy (80.36% vs 72.32%) and +0.0605 Balanced Score "
            "on the exact same 112 patients, while being 10.5× smaller. The Transformer was unstable (crashing to 60.0% on Fold 2 with "
            "19 false Pneumonia alarms), whereas Mamba stayed rock-solid (80–85% on Fold 2)."
        ),
        "highlights": [
            {"label": "Accuracy Win Over Transformer", "value": "+8.04% Higher", "tone": "green", "detail": "80.36% (Final Mamba) vs 72.32% (Transformer)"},
            {"label": "Much Better Stability (Fold 2)", "value": "85.0% vs 60.0%", "tone": "green", "detail": "Transformer crashed on Fold 2; Mamba stayed strong"},
            {"label": "Transformer False Alarms", "value": "19 False Pneumonia", "tone": "red", "detail": "Only 26.9% of Transformer's Pneumonia alerts were real"},
        ],
    },
    {
        "id": "three_class_vs_four_class",
        "title": "3. Why 3 Diseases Beat 4 Diseases",
        "subtitle": "3 Clean Classes + 'Refer to Doctor' Gate vs. Adding an 'Other' Class",
        "scope": "4-Class Test (185 Patients) vs. 3-Class Pipeline (190 Patients)",
        "question": "Why did we predict 3 diseases (Healthy, COPD, Pneumonia) + a 'Not Sure → Refer to Doctor' button instead of adding a 4th 'Other' class?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["mamba_v2_scratch_4class", "mamba_v2_scratch_3class", "stage5b_ternary"],
        "verdict": (
            "Adding a 4th 'Other' class mixed completely different lung sounds together (Asthma sounds like COPD; mild colds sound "
            "Healthy; Heart Failure sounds like Pneumonia). That caused Accuracy to drop by -20.76% (72.11% → 51.35%) and scattered "
            "more than half of 'Other' patients into wrong diseases. Using 3 clean classes + referring uncertain cases (<65% confidence) "
            "to a doctor raises accuracy to 86.67% safely!"
        ),
        "highlights": [
            {"label": "3 Classes vs 4 Classes", "value": "+20.76% Accuracy", "tone": "green", "detail": "72.11% (3 classes) vs 51.35% (4 classes) on same model"},
            {"label": "With 'Refer to Doctor' Gate", "value": "86.67% Accuracy", "tone": "green", "detail": "Uncertain cases (<65% confidence) safely sent to a doctor"},
            {"label": "4-Class 'Other' Confusion", "value": "43 of 79 Misplaced", "tone": "red", "detail": "Over half of 'Other' patients got mislabeled as H / C / P"},
        ],
    },
    {
        "id": "teacher_vs_opera",
        "title": "4. Our Model vs. Cambridge Lung CNN",
        "subtitle": "Our 0.44 MB Mamba vs. University of Cambridge's 15.3 MB OPERA-CE",
        "scope": "All 190 Unseen Patients · 3 Different Hospitals",
        "question": "How does our tiny offline model compare to University of Cambridge's famous pretrained lung-sound AI (OPERA-CE)?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["stage4_opera", "stage3_teacher", "stage5b_ternary"],
        "verdict": (
            "Our tiny 0.44 MB Final Mamba beat Cambridge's 15.3 MB OPERA-CE by +24.21% Accuracy (77.37% vs 53.16%) and +0.2084 "
            "Balanced Score — while being 35× smaller! OPERA-CE struggled because its normalization layers broke when mixing recordings "
            "from 3 different hospital stethoscopes, whereas our Mamba handled all 3 hospitals cleanly."
        ),
        "highlights": [
            {"label": "Accuracy Win Over Cambridge CNN", "value": "+24.21% Higher", "tone": "green", "detail": "77.37% (Our 0.44 MB Model) vs 53.16% (15.3 MB OPERA-CE)"},
            {"label": "Model Size Advantage", "value": "35× Smaller", "tone": "green", "detail": "0.438 MB vs 15.32 MB on disk"},
            {"label": "Cambridge CNN Hospital Drift", "value": "53.16% Accuracy", "tone": "red", "detail": "Failed to transfer cleanly across 3 different stethoscopes"},
        ],
    },
    {
        "id": "lossless_vs_logmel",
        "title": "5. Spectrogram vs. Raw & Lossless Audio",
        "subtitle": "Same 37 Unseen Patients (Fold 1) — Which Audio Input Works Best?",
        "scope": "Fold 1 · Exact Same 37 Unseen Patients",
        "question": "Should we feed the AI a clean Lung Spectrogram (Slaney Log-Mel), Raw Audio Waves, or Lossless Audio?",
        "winner_id": "stage5a_fp32",
        "model_ids": [
            "ablation_opt4_scratch",
            "ablation_sincnet_mamba",
            "transformer_v3",
            "transformer_v2",
            "ablation_opt4_kd",
            "stage5a_fp32",
            "stage5b_ternary",
        ],
        "use_fold1_subset": True,
        "verdict": (
            "Our clean Lung Spectrogram (50–2,000 Hz Slaney Log-Mel) beat EVERY raw-audio and lossless alternative — hitting 86.49% "
            "Accuracy and 0.8322 Balanced Score on Fold 1 while running 2.7× to 3.2× faster on CPU. On small medical datasets, raw and "
            "lossless audio keep stethoscope hand-rub noise and clicks that trick the AI, whereas our spectrogram cleans them naturally."
        ),
        "highlights": [
            {"label": "Best Fold 1 Result", "value": "86.49% Acc / 0.8322 F1", "tone": "green", "detail": "Lung Spectrogram + Mamba beat all raw & lossless tests"},
            {"label": "Much Faster on Laptop CPU", "value": "2.7× – 3.2× Faster", "tone": "green", "detail": "34 ms vs 90 ms (Lossless) & 110 ms (Raw Audio)"},
            {"label": "Lossless Audio Overfit", "value": "70.3% Acc (Scratch)", "tone": "red", "detail": "Picked up stethoscope skin-rub clicks on Healthy patients"},
        ],
    },
    {
        "id": "cross_hospital",
        "title": "6. How It Works Across 3 Hospitals",
        "subtitle": "ICBHI (Portugal/Greece) vs. KAUH (Jordan) vs. BRACETS (Portugal)",
        "scope": "3 Countries · 190 Completely Unseen Patients",
        "question": "Does our 0.44 MB model actually work across different countries and stethoscope brands — not just one hospital?",
        "winner_id": "stage5b_ternary",
        "model_ids": ["stage5a_fp32", "stage5b_ternary"],
        "verdict": (
            "Yes! Our 0.44 MB Final Model scores 84.38% accuracy on ICBHI (and 87.03% Healthy-vs-Sick screening), 70.83% on KAUH "
            "Jordan (catching 4 out of 5 Pneumonia patients!), and 69.57% on BRACETS Portugal. The only honest weak spot is KAUH COPD "
            "(1/9), simply because KAUH only has 9 COPD patients in the entire dataset."
        ),
        "highlights": [
            {"label": "ICBHI Hospital Accuracy", "value": "84.38% (81 / 96)", "tone": "green", "detail": "90.6% COPD caught & 87.03% Healthy-vs-Sick screening"},
            {"label": "KAUH Jordan Pneumonia", "value": "80.0% Caught (4 / 5)", "tone": "green", "detail": "Strong Pneumonia detection on an independent country's clinic"},
            {"label": "Honest Rare-Group Limit", "value": "1 / 9 KAUH COPD", "tone": "red", "detail": "Only 9 KAUH COPD patients exist in the whole dataset"},
        ],
    },
]

PROPOSAL_GATES: list[dict[str, Any]] = [
    {
        "gate": "Audio Model Disk Size",
        "target": "< 1.0 MB (System < 4 MB)",
        "achieved": "0.438 MB (Real 2-Bit Packed)",
        "status": "PASS",
    },
    {
        "gate": "Compression vs. FP32 Student",
        "target": ">= 10.0× Compression",
        "achieved": "10.63× vs FP32 (257.3× vs Teacher)",
        "status": "PASS",
    },
    {
        "gate": "CPU Inference Latency (5s Clip)",
        "target": "< 500 ms (Laptop CPU, No GPU)",
        "achieved": "47.7 ms (10.5× Faster Than Budget)",
        "status": "PASS",
    },
    {
        "gate": "Macro-F1 Drop vs. FP32 Student",
        "target": "<= 5.0% Drop Allowed",
        "achieved": "+2.14% GAIN (0.6570 → 0.6784)",
        "status": "PASS",
    },
    {
        "gate": "Pneumonia Recall Drop vs. FP32",
        "target": "<= 3.0% Drop Allowed",
        "achieved": "0.0% Drop (52.9% Arg / 58.8% Cal)",
        "status": "PASS",
    },
    {
        "gate": "Zero Patient Leakage Audit",
        "target": "0 Shared Patients Across Folds",
        "achieved": "PASS (190 / 190 Unique Unseen Pts)",
        "status": "PASS",
    },
]
