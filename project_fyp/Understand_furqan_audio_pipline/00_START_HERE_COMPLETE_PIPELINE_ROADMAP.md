# 00. START HERE — Complete Numbered End-to-End Roadmap (`00` → `14`)

> **Purpose of this folder:** Complete, **strictly numbered (`00_` through `14_`)** end-to-end documentation of our **Final Selected Audio Pipeline** — from raw dataset collection (`ICBHI + KAUH + BRACETS`) → clean `4 kHz` preprocessing → architecture selection & ablations → from-scratch imbalance handling → 5-fold `Audio DASS` Teacher → Knowledge Distillation → FP32 Student Mamba → **Final `0.438 MB` `1.58-Bit` Ternary Mamba** → verified results!

---

## End-to-End Visual Overview (What We Actually Built & Deployed)

```text
[01] Raw Datasets Collected (ICBHI 2017 + KAUH + BRACETS -> 190 clean pts, 3 classes, 0 leakage)
        │  Script: build_combined_dataset.py (4,000 Hz, 100-1,950 Hz bandpass, zero-padding)
        ▼
[02] Clean 4 kHz Dataset Zip: data_processed_combined_4khz_clean.zip (190 pts, 7,434 active chunks)
        │  Architecture Selection & Clean 4 kHz Ablations (Chapters 03–07)
        ▼
[08] Stage 3 · 5-Fold Pretrained Teacher: Audio DASS-Small (29.5M, 112.71 MB -> 77.37% Acc, 0.6716 F1, 0.8680 AUROC)
        │  Knowledge Distillation Recipe (Chapter 09)
        ▼
[10] Stage 5A · 5-Fold FP32 Distilled Student: CompactStudentMamba (1.21M, 4.66 MB, 34.0 ms -> 75.26% Acc, 0.6570 F1)
        │  Stage 5B · INT8 PTQ (1.75 MB, 0.6208 F1) -> 1.58-Bit Ternary QAT + KD (Chapter 12)
        ▼
[12] FINAL DEPLOYABLE MODEL: 1.58-Bit Ternary Mamba (0.438 MB real 2-bit packed, 47.7 ms CPU)
        │  Verified 5-Fold 3-Class Diagnosis (190 unseen pts, 0 leakage):
        │  77.37% Acc | 0.6784 Macro-F1 (#1!) | 0.8625 AUROC | 52.9% Pneu | 87.03% ICBHI Screen (H vs Dis)
        ▼
[13] Rural Clinic Offline App: 256-Dim Audio Embedding + Softmax Confidence -> Multimodal Fusion (CXR + Text + Audio)
```

---

## Complete Numbered Reading Order (`01` → `14` — Top Level of This Folder)

Read these **14 numbered chapters in order** from start to finish:

| # | Phase | Chapter File (`.md`) | What You Will Learn |
| :-: | :--- | :--- | :--- |
| **01** | **Data Understanding** | [01_datasets_collection_and_understanding.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/01_datasets_collection_and_understanding.md) | Raw datasets (`ICBHI + KAUH + BRACETS`), exact `190`-patient class breakdown, KAUH exclusions, zero-leakage 5-fold splits. |
| **02** | **Preprocessing** | [02_how_we_did_data_preprocessing.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/02_how_we_did_data_preprocessing.md) | `4 kHz` Nyquist resampling, `100–1,950 Hz` Butterworth bandpass, zero-padding, saving `data_processed_combined_4khz_clean.zip`. |
| **03** | **Architecture Selection** | [03_architecture_selection_and_honest_results_comparison.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/03_architecture_selection_and_honest_results_comparison.md) | Why `50–2,000 Hz` Slaney Log-Mel + `GroupNorm Conv1d` + `4-Layer Bi-Mamba` beat Transformer, `OPERA-CE`, SincNet & Dual-STFT. |
| **04** | **Why Log-Mel + KD** | [04_why_we_switched_from_sincnet_and_from_scratch_to_logmel_distillation.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/04_why_we_switched_from_sincnet_and_from_scratch_to_logmel_distillation.md) | Exact problems we hit with raw `SincNet` and training from scratch, and why we moved to Log-Mel + Distillation. |
| **05** | **Log-Mel Physics Proof** | [05_logmel_low_frequency_criticism_and_latest_papers.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/05_logmel_low_frequency_criticism_and_latest_papers.md) | Answering low-frequency Log-Mel criticism using 2023–2025 peer-reviewed lung-audio papers. |
| **06** | **Lossless Ablation** | [06_fold1_ablation_slaney_logmel_vs_option4_scratch_and_distillation.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/06_fold1_ablation_slaney_logmel_vs_option4_scratch_and_distillation.md) | Controlled clean `4 kHz` Fold 1 proof: Slaney Log-Mel vs. Lossless Dual-Window STFT (`16 ms + 128 ms`), Scratch & Distilled. |
| **07** | **Scratch & Imbalance** | [07_mamba_from_scratch_and_class_imbalance_handling.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/07_mamba_from_scratch_and_class_imbalance_handling.md) | Mamba From-Scratch training + all 5 class-imbalance defenses (`WeightedRandomSampler`, `LogitAdj`, `SpecAugment`), backed by 5 papers. |
| **08** | **Stage 3 Teacher** | [08_how_we_trained_our_5fold_audio_dass_teacher.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/08_how_we_trained_our_5fold_audio_dass_teacher.md) | 5-fold `Audio DASS-Small` Teacher (`29.5M`, `112.71 MB`) fine-tuning and why AudioSet pretraining crushed `OPERA-CE`. |
| **09** | **Knowledge Distillation** | [09_how_knowledge_distillation_works_in_our_pipeline.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/09_how_knowledge_distillation_works_in_our_pipeline.md) | Exact 4-term composite KD loss (`LogitAdj-CE + KL(T=3) + CosFeat + Aux`) and zero-leakage fold-locked target caching. |
| **10** | **Stage 5A (32-Bit FP32)** | [10_how_our_32bit_fp32_student_mamba_pipeline_works.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/10_how_our_32bit_fp32_student_mamba_pipeline_works.md) | Full 32-bit FP32 `CompactStudentMamba` (`1.21M`, `4.66 MB`, `34.0 ms`) dataflow, layers, and hyperparameters. |
| **11** | **Metrics & 32-Bit Results** | [11_metrics_explained_and_32bit_results.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/11_metrics_explained_and_32bit_results.md) | Every clinical & edge metric defined simply (including 3-class vs. ICBHI screening distinction) + all 5-fold 32-bit numbers. |
| **12** | **Stage 5B (1.58-Bit QAT)** | [12_how_our_1_58bit_ternary_qat_and_deployment_works.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/12_how_our_1_58bit_ternary_qat_and_deployment_works.md) | Dynamic INT8 PTQ baseline vs. `BitNet b1.58` Ternary QAT (`{-1, 0, +1}`), real `0.438 MB` 2-bit packing & `47.7 ms` CPU deployment. |
| **13** | **Final Results Summary** | [13_final_results_summary_and_qat_distillation_guide.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/13_final_results_summary_and_qat_distillation_guide.md) | Master comparison table (`OPERA-CE`, `Teacher`, `FP32`, `INT8`, `FINAL 1.58-Bit 0.438 MB`) + plain-English reading guide. |
| **14** | **Dropped Experiments** | [14_what_did_not_work_and_why_we_dropped_it.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/14_what_did_not_work_and_why_we_dropped_it.md) | Honest engineering log of everything we tested and dropped (`16 kHz`, `BatchNorm`, naive `INT8 PTQ`, raw `SincNet`, etc.). |

---

## Companion Subfolders (Reference Only)
- **`answer_ibrahim_questions/`** — 11 focused Q&A sheets (`01_`–`11_`) written to answer specific teammate & examiner questions.
- **`furqan_fyp_audio_research_papers/`** — 16 curated peer-reviewed / arXiv papers (`13` full PDFs + `16` paired `.md` guides + `00_PAPER_LIBRARY_INDEX_AND_RESEARCH_GAP.md`).
