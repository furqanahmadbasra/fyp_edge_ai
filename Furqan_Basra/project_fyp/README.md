# Ternary-Diagnostic — Audio Branch FYP (Final & Current Project Guide)

**Project:** *Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare* (NUST SEECS)  
**Audio Branch Lead:** Furqan Ahmad Basra  
**Final Deployed Edge Model:** **`1.58-Bit` Ternary `CompactStudentMamba`** (`0.438 MB` real 2-bit packed file | `47.7 ms` CPU | `77.37%` 3-Class Acc | `0.6784` Macro-F1 | `0.8625` AUROC | `ECE = 0.0466` | `86.67%` Acc & `0.7452` F1 with `0.65` Clinical Referral Gate across `190` unseen patients from 3 hospitals, `0` patient leakage).

> **Note:** This README reflects the **exact current cleaned folder structure** on disk. All old `16 kHz` prototypes, duplicate checkpoints, and stale folders have been removed.

---

## Current Project Folder Tree

```text
D:\0_fyp\project_fyp\
│
├── README.md                                                     <-- You are here (master project map)
├── open_fyp.bat                                                  <-- Quick launcher
├── download_pretrained_models_local.py                           <-- Downloads local Teacher/OPERA-CE backup weights
│
├── Understand_furqan_audio_pipline\                              <-- ALL documentation (00_–14_), Q&A (01_–11_) & research papers
│   ├── 00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md                <-- Read FIRST: plain-English glossary + end-to-end roadmap
│   ├── 01_datasets_collection_and_understanding.md               <-- Datasets (ICBHI + KAUH + BRACETS), hours/minutes & splits
│   ├── 02_how_we_did_data_preprocessing.md                       <-- 4 kHz Nyquist theorem, 100-1,950 Hz bandpass, zero-padding
│   ├── 03_architecture_selection_and_honest_results_comparison.md <-- Clean 4 kHz tables (5F, 3F, Fold 1, 4-Class vs 3-Class)
│   ├── 04_why_we_switched_from_sincnet_and_from_scratch_to_logmel_distillation.md
│   ├── 05_logmel_low_frequency_criticism_and_latest_papers.md
│   ├── 06_fold1_ablation_slaney_logmel_vs_option4_scratch_and_distillation.md
│   ├── 07_mamba_from_scratch_and_class_imbalance_handling.md     <-- Scratch imbalance defense + 5 papers + 3-vs-4 class proof
│   ├── 08_how_we_trained_our_5fold_audio_dass_teacher.md         <-- Stage 3: 5-fold Audio DASS Teacher (112.71 MB)
│   ├── 09_how_knowledge_distillation_works_in_our_pipeline.md    <-- Teacher -> Student composite KD loss
│   ├── 10_how_our_32bit_fp32_student_mamba_pipeline_works.md     <-- Stage 5A: 32-Bit FP32 Student Mamba (4.66 MB)
│   ├── 11_metrics_explained_and_32bit_results.md                 <-- Clinical & edge metrics + 32-bit 5-fold results
│   ├── 12_how_our_1_58bit_ternary_qat_and_deployment_works.md    <-- Stage 5B-2: FINAL 1.58-Bit (0.438 MB), ECE & Referral Gate
│   ├── 13_final_results_summary_and_qat_distillation_guide.md    <-- Master 5-fold summary table + QAT & KD guide
│   ├── 14_what_did_not_work_and_why_we_dropped_it.md             <-- Honest log of dropped experiments (16 kHz, BatchNorm, etc.)
│   │
│   ├── answer_ibrahim_questions\                                 <-- 11 focused Q&A sheets (01_ through 11_)
│   │   ├── 01_pipeline_components_and_internal_structure.md
│   │   ├── 02_comparison_and_selection_of_components.md
│   │   ├── 03_literature_review_in_simple_words.md
│   │   ├── 04_accuracy_with_current_compression.md
│   │   ├── 05_datasets_and_their_composition.md
│   │   ├── 06_preprocessing_steps.md
│   │   ├── 07_comparison_with_existing_pipelines.md
│   │   ├── 08_sincnet_vs_improved_logmel_criticism_and_future_option4.md
│   │   ├── 09_benchmarking_against_cnn_transformer_and_our_edge.md
│   │   ├── 10_why_lossless_underperformed_slaney_logmel_results_and_architecture.md
│   │   └── 11_how_mamba_from_scratch_handles_class_imbalance.md
│   │
│   └── furqan_fyp_audio_research_papers\                         <-- Curated 16-paper library (13 PDFs + 16 guides + index)
│       ├── 00_PAPER_LIBRARY_INDEX_AND_RESEARCH_GAP.md
│       ├── 01_datasets_and_preprocessing\
│       ├── 02_spectrogram_and_cnn_stem_choices\
│       ├── 03_mamba_vs_transformer_and_audio_backbone\
│       ├── 04_knowledge_distillation_and_1_58bit_quantization\
│       └── 05_research_gap_and_edge_ai_future_work\
│
├── audio_pipeline\
│   ├── code_and_outputs\                                         <-- Active 4 kHz preprocessing scripts & raw run archive
│   │   ├── preprocessing\                                        <-- ICBHI 4 kHz preprocessing
│   │   ├── preprocessing_kauh\                                   <-- KAUH 4 kHz preprocessing
│   │   ├── preprocessing_bracets\                                <-- BRACETS 4 kHz preprocessing
│   │   ├── preprocessing_combined\                               <-- Final combined clean 4 kHz dataset builder
│   │   └── audio\output_of_runnings\                             <-- Raw Colab run logs (deduplicated)
│   │
│   ├── data_processed_4khz\                                      <-- Clean 4 kHz ICBHI chunks
│   ├── data_processed_kauh_4khz\                                 <-- Clean 4 kHz KAUH chunks
│   ├── data_processed_bracets_4khz\                              <-- Clean 4 kHz BRACETS chunks
│   ├── data_processed_combined_4khz\                             <-- Clean 4 kHz combined dataset (190 pts, train/val/test)
│   ├── data_processed_combined_4khz_clean.zip                    <-- Final Colab dataset zip (679.3 MB)
│   ├── stage5_audio_dass_teachers_5fold.zip                      <-- Backup zip of 5-fold Teacher checkpoints
│   ├── stage5a_fp32_student_mamba_5fold_ckpts.zip                <-- Backup zip of 5-fold FP32 Student checkpoints
│   ├── documentation_of_past_runs\                               <-- Historical Oct–Dec 5 dev logs (archive)
│   │
│   └── final_organized_ipynb_pipelines\                          <-- Clean 4 kHz Colab notebooks, verified outputs & inference
│       ├── README.txt
│       ├── ipynb_files_our_fyp_pipline\                          <-- OUR 5 FINAL MAIN PIPELINE NOTEBOOKS (Clean 4 kHz)
│       │   ├── mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb             <-- 3-Class Mamba From-Scratch (FP32)
│       │   ├── run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb                     <-- Stage 3: 5-Fold Audio DASS Teacher
│       │   ├── stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb            <-- Stage 5A: 5-Fold FP32 Distilled Student
│       │   ├── stage5b_part1_int8_ptq_student_mamba_5fold_colab_pipeline.ipynb          <-- Stage 5B-1: 5-Fold Dynamic INT8 PTQ
│       │   └── stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb <-- Stage 5B-2: FINAL 1.58-Bit Ternary QAT
│       │
│       ├── ipynb_file_comparison_pipline\                        <-- 7 VALID CLEAN 4 KHZ COMPARISON & ABLATION NOTEBOOKS
│       │   ├── stage4_opera_ce_5fold_colab_complete_audio_pipeline.ipynb                <-- Cambridge OPERA-CE 2D Lung CNN
│       │   ├── transformer_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb       <-- Matched 1.21M Transformer (Slaney Log-Mel)
│       │   ├── transformer_v3_raw_waveform_sincnet_cnn_4khz_fold1_scratch.ipynb         <-- Matched 1.64M Transformer (4 kHz SincNet)
│       │   ├── mamba_v2_4class_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb      <-- 4-Class (H/C/P/Other) Scratch ablation
│       │   ├── ablation_fixed_sincnet_cnn_mamba_4khz_fold1_scratch.ipynb                <-- Fixed 4 kHz SincNet + Mamba (Fold 1)
│       │   ├── ablation_option4_dual_window_stft_mamba_4khz_fold1_scratch.ipynb         <-- Dual-Window STFT Scratch (Fold 1)
│       │   └── ablation_option4_dual_window_stft_mamba_4khz_fold1.ipynb                 <-- Dual-Window STFT + KD (Fold 1)
│       │
│       └── outputs_of_those_ipynb_files\                         <-- VERIFIED OUTPUTS, ECE AUDIT & PLUG-AND-PLAY DEPLOYMENT
│           ├── outputs_our_fyp_pipline\                          <-- Core Mamba outputs (Scratch, Teacher, Stage 5A, 5B-1, 5B-2)
│           ├── outputs_comparison_pipline\                       <-- Comparison outputs (OPERA-CE, Transformer v2/v3, 4-Class, Ablations)
│           ├── stage5b_part2_calibration_and_ece_audit\          <-- Official ECE (0.0466) & 0.65 Referral Gate audit script + results
│           └── actual_usage_plug_and_play\                       <-- Live CPU inference module (0.438 MB, 256-d emb + Referral Gate)
│
├── data_set\                                                     <-- Raw original public datasets (ICBHI, KAUH, BRACETS)
├── pretrained_models_backup\                                     <-- Local offline backup (Audio DASS & OPERA-CE)
└── audio_papers_past_ones\                                       <-- Historical early research notes (archive)
```

*(Companion Web Dashboard outside this folder: `D:\0_fyp\datavisulization\` — launches both `/datavisualization` for audio/waveform inspection and `/resultsvisualization` for interactive model comparison.)*

---

## Quick Reading Order (If You Are New to This Project)

1. **Understand all terms & the full pipeline:** Open [00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md)
2. **See the final numbers at a glance:** Open [13_final_results_summary_and_qat_distillation_guide.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/13_final_results_summary_and_qat_distillation_guide.md)
3. **Prepare for teammate/examiner questions:** Browse [answer_ibrahim_questions/](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/answer_ibrahim_questions/) (`01_` → `11_`)
4. **Cite papers & explain the Edge-AI research gap:** Open [00_PAPER_LIBRARY_INDEX_AND_RESEARCH_GAP.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/00_PAPER_LIBRARY_INDEX_AND_RESEARCH_GAP.md)
5. **Run standalone CPU inference (`0.438 MB`):** Open [audio_inference.py](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/actual_usage_plug_and_play/audio_inference.py)

---

## Final Crux — The ONLY 3 Essential Folders (Complete Core of the Project)

```text
FINAL CRUX OF FURQAN'S AUDIO PIPELINE (ONLY 3 ESSENTIAL FOLDERS)
│
├── [1] FINAL DATASET PREPROCESSING CODE
│   D:\0_fyp\project_fyp\audio_pipeline\code_and_outputs\preprocessing_combined\
│   ├── build_combined_dataset.py                                  <-- Builds clean 4 kHz, 100-1950 Hz zero-padded dataset
│   ├── config.py                                                  <-- Clean 4 kHz DSP & KAUH_005/007/076 exclusion contract
│   └── pytorch_dataset.py                                         <-- PyTorch DataLoader for clean 5.0s chunks
│
├── [2] FINAL DOCUMENTATION, Q&A & RESEARCH PAPER LIBRARY
│   D:\0_fyp\project_fyp\Understand_furqan_audio_pipline\
│   ├── 00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md ... 14_*.md     <-- 15 numbered chapters (00_–14_)
│   ├── answer_ibrahim_questions\                                  <-- 11 focused Q&A guides (01_–11_)
│   └── furqan_fyp_audio_research_papers\                          <-- 16 curated papers (13 PDFs + 16 guides + master index)
│
└── [3] FINAL ORGANIZED NOTEBOOKS, VERIFIED OUTPUTS & DEPLOYMENT
    D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\
    ├── ipynb_files_our_fyp_pipline\                               <-- 5 clean 4 kHz core notebooks
    ├── ipynb_file_comparison_pipline\                             <-- 7 clean 4 kHz comparison & ablation notebooks
    └── outputs_of_those_ipynb_files\
        ├── outputs_our_fyp_pipline\                               <-- Core Mamba results (incl. FINAL 0.438 MB 1.58-Bit!)
        ├── outputs_comparison_pipline\                            <-- Valid clean 4 kHz comparison & 4-class results
        ├── stage5b_part2_calibration_and_ece_audit\               <-- Official ECE (0.0466) & 0.65 Referral Gate audit
        └── actual_usage_plug_and_play\                            <-- Ready-to-use CPU inference package for rural clinic app
```
