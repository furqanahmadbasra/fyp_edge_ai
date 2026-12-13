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
        "short_name": "1.58-Bit Ternary Mamba",
        "name": "Stage 5B-2 · FINAL 1.58-Bit Ternary Student Mamba",
        "badge": "FINAL EDGE",
        "category": "core",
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
        "short_name": "FP32 Student Mamba",
        "name": "Stage 5A · FP32 Distilled CompactStudentMamba",
        "badge": "CORE FP32",
        "category": "core",
        "precision": "FP32 (32-Bit Float)",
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
        "short_name": "Dynamic INT8 PTQ",
        "name": "Stage 5B-1 · Dynamic INT8 Post-Training Quantization",
        "badge": "PTQ BASELINE",
        "category": "core",
        "precision": "Dynamic INT8 (Post-Training)",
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
        "id": "stage3_teacher",
        "short_name": "Audio DASS Teacher",
        "name": "Stage 3 · Pretrained Audio DASS-Small Teacher",
        "badge": "CLOUD TEACHER",
        "category": "core",
        "precision": "FP32 (Cloud Pretrained)",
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
        "short_name": "OPERA-CE Baseline",
        "name": "Stage 4 · Cambridge OPERA-CE Respiratory Foundation Model",
        "badge": "FOUNDATION BASELINE",
        "category": "comparison",
        "precision": "FP32 (Respiratory Pretrained)",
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
        "short_name": "Transformer v2 (Log-Mel)",
        "name": "Comparison · Transformer v2 (Matched 1.21M, Slaney Log-Mel Scratch)",
        "badge": "TRANSFORMER COMP",
        "category": "comparison",
        "precision": "FP32 (From Scratch)",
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
        "id": "transformer_v3",
        "short_name": "Transformer v3 (Raw SincNet)",
        "name": "Comparison · Transformer v3 (Raw 4 kHz SincNet + CNN, Fold 1 Scratch)",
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
        "short_name": "Fixed 4 kHz SincNet + Mamba",
        "name": "Ablation · Fixed 4 kHz SincNet + GroupNorm CNN + Mamba (Fold 1 Scratch)",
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
        "short_name": "Option 4 Dual-STFT (Scratch)",
        "name": "Ablation · Option 4 Lossless Dual-Window STFT (16ms+128ms, Fold 1 Scratch)",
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
        "short_name": "Option 4 Dual-STFT (+ KD)",
        "name": "Ablation · Option 4 Lossless Dual-Window STFT + Teacher KD (Fold 1)",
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
        "title": "Compression Ladder",
        "subtitle": "Teacher → FP32 → INT8 → 1.58-Bit (190 Pts)",
        "scope": "All 5 Folds · 190 Unseen Patients · 3-Class Diagnosis",
        "winner_id": "stage5b_ternary",
        "model_ids": ["stage3_teacher", "stage5a_fp32", "stage5b_int8", "stage5b_ternary"],
        "verdict": (
            "1.58-Bit Ternary QAT + KD (0.438 MB) is the #1 overall model: 257.3× smaller than the 112.71 MB Teacher, "
            "10.63× smaller than FP32, beats blind INT8 PTQ by +5.76% Macro-F1, and even beats the Teacher's Macro-F1 "
            "(0.6784 vs 0.6716) in 47.7 ms on CPU."
        ),
        "highlights": [
            {"label": "Size Reduction", "value": "257.3× smaller", "tone": "green", "detail": "112.71 MB → 0.438 MB real packed file"},
            {"label": "Macro-F1 vs FP32", "value": "+0.0214 F1", "tone": "green", "detail": "Ternary regularization improved 0.6570 → 0.6784"},
            {"label": "Blind INT8 PTQ Drop", "value": "-0.0362 F1", "tone": "red", "detail": "PTQ without QAT dropped Acc to 70.00%"},
        ],
    },
    {
        "id": "mamba_vs_transformer",
        "title": "Mamba vs. Transformer",
        "subtitle": "Matched 1.21M Clean 4 kHz (3-Fold & Fold 1)",
        "scope": "Matched 1.21M Params · Clean 4 kHz Slaney Log-Mel (Folds 1–3 = 112 Pts)",
        "winner_id": "stage5b_ternary",
        "model_ids": ["transformer_v2", "stage5a_fp32", "stage5b_ternary"],
        "use_3fold_subset": True,
        "subset_metrics": [
            {"id": "transformer_v2", "label": "Transformer v2 (Scratch, 1.21M)", "acc": 72.32, "f1": 0.6467, "auroc": 0.8144, "cpu_ms": 18.1, "disk_mb": 4.65, "fold2_acc": 60.00},
            {"id": "stage5a_fp32", "label": "Student Mamba FP32 (Stage 5A, 1.21M)", "acc": 79.46, "f1": 0.7184, "auroc": 0.8465, "cpu_ms": 34.0, "disk_mb": 4.66, "fold2_acc": 77.50},
            {"id": "stage5b_ternary", "label": "1.58-Bit Ternary Mamba (Stage 5B-2)", "acc": 80.36, "f1": 0.7072, "auroc": 0.8600, "cpu_ms": 47.7, "disk_mb": 0.438, "fold2_acc": 85.00},
        ],
        "verdict": (
            "On the exact same 112 unseen patients (Folds 1–3) with matched 1.21M parameters, our Mamba models beat "
            "Transformer v2 by +7.14% to +8.04% Accuracy and +0.0605 to +0.0717 Macro-F1. Transformer v2 suffered severe "
            "Fold 2 instability (crashing to 60.0% Acc with 19 Pneumonia false alarms), whereas 1.58-Bit Mamba hit 85.0% on Fold 2."
        ),
        "highlights": [
            {"label": "3-Fold Accuracy Gain", "value": "+8.04% Acc", "tone": "green", "detail": "80.36% (1.58-Bit Mamba) vs 72.32% (Transformer v2)"},
            {"label": "Fold 2 Stability Gap", "value": "+25.0% on Fold 2", "tone": "green", "detail": "85.0% Mamba vs 60.0% Transformer v2 crash"},
            {"label": "Transformer False Alarms", "value": "19 Pneu FP", "tone": "red", "detail": "Only 26.9% Pneumonia precision on Transformer v2"},
        ],
    },
    {
        "id": "lossless_vs_logmel",
        "title": "Lossless vs. Slaney Log-Mel",
        "subtitle": "Fold 1 Front-End Ablation (37 Unseen Pts)",
        "scope": "Exact Same Fold 1 (37 Unseen Patients) · Clean 4 kHz",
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
            "50–2,000 Hz Slaney Log-Mel won BOTH from scratch and with Teacher KD. Even when lossless Option 4 Dual-Window STFT "
            "received identical Audio DASS Teacher Distillation, it STILL trailed Slaney Log-Mel on Acc (83.78% vs 86.49%), "
            "Argmax F1 (0.8142 vs 0.8322), Calibrated F1 (0.7093 vs 0.8598), AUROC (0.9232 vs 0.9443), and ran 2.66× slower on CPU (90.4 ms vs 34.0 ms)."
        ),
        "highlights": [
            {"label": "Fold 1 Best F1 (Arg / Cal)", "value": "0.8322 / 0.8598", "tone": "green", "detail": "Slaney Log-Mel + Mamba beats all raw/lossless stems"},
            {"label": "CPU Speed Advantage", "value": "2.66× – 3.24× faster", "tone": "green", "detail": "34.0 ms vs 90.4 ms (Dual-STFT) & 110.3 ms (SincNet)"},
            {"label": "Lossless Overfitting", "value": "0.5709 Scratch F1", "tone": "red", "detail": "Option 4 Scratch crashed to 50% Healthy & 33.3% Pneu"},
        ],
    },
    {
        "id": "teacher_vs_opera",
        "title": "AudioSet DASS vs. OPERA-CE",
        "subtitle": "Stage 3 vs. Stage 4 vs. Final Edge (190 Pts)",
        "scope": "All 5 Folds · 190 Unseen Patients · 3 Hospitals",
        "winner_id": "stage5b_ternary",
        "model_ids": ["stage4_opera", "stage3_teacher", "stage5b_ternary"],
        "verdict": (
            "AudioSet-pretrained Audio DASS crushed Cambridge's respiratory-only OPERA-CE (+24.21% Acc, +0.2016 Macro-F1) "
            "because OPERA-CE's BatchNorm layers drifted across our 3 different hospital stethoscopes — independently matching "
            "NTT Labs' Interspeech 2025 finding (M2D+Resp). Our 0.438 MB 1.58-Bit Mamba beats OPERA-CE by +0.2084 F1 at 35× smaller size!"
        ),
        "highlights": [
            {"label": "Gain Over OPERA-CE", "value": "+24.21% Acc", "tone": "green", "detail": "77.37% (0.438 MB Mamba) vs 53.16% (15.32 MB OPERA-CE)"},
            {"label": "Macro-F1 Gap", "value": "+0.2084 F1", "tone": "green", "detail": "0.6784 vs 0.4700 — GroupNorm + AudioSet KD solves drift"},
            {"label": "OPERA-CE Collapse", "value": "0.4700 F1", "tone": "red", "detail": "EfficientNet BatchNorm failed multi-hospital transfer"},
        ],
    },
    {
        "id": "cross_hospital",
        "title": "Cross-Hospital Robustness",
        "subtitle": "ICBHI vs. KAUH vs. BRACETS (190 Pts)",
        "scope": "3 Countries / 3 Hospital Cohorts · 0 Patient Leakage",
        "winner_id": "stage5b_ternary",
        "model_ids": ["stage5a_fp32", "stage5b_ternary"],
        "verdict": (
            "Our final 1.58-Bit Ternary Mamba achieves 84.38% 3-class accuracy on ICBHI (plus 87.03% patient-level Healthy-vs-Diseased "
            "screening), 70.83% on KAUH (80.0% Pneumonia recall!), and 69.57% on BRACETS. The honest weak spot is KAUH COPD (1/9) "
            "purely because KAUH only has 9 total COPD patients across all 5 folds."
        ),
        "highlights": [
            {"label": "ICBHI 3-Class Accuracy", "value": "84.38% (81/96)", "tone": "green", "detail": "90.6% COPD recall & 87.03% Healthy-vs-Diseased screen"},
            {"label": "KAUH Pneumonia Recall", "value": "80.0% (4/5)", "tone": "green", "detail": "Strong cross-hospital detection on Jordanian clinic data"},
            {"label": "Honest Rare-Subgroup Limit", "value": "11.1% KAUH COPD", "tone": "red", "detail": "Only 9 KAUH COPD patients exist in entire dataset"},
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
