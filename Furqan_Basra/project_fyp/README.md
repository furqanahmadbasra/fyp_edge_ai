# Ternary-Diagnostic — Audio Branch FYP (Final & Important Project Guide)

**Project:** *Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare* (NUST SEECS)  
**Audio Branch Lead:** Furqan Ahmad Basra  
**Final Deployed Edge Model:** **`1.58-Bit` Ternary `CompactStudentMamba`** (`0.438 MB` real 2-bit packed file | `47.7 ms` CPU | `77.37%` 3-Class Acc | `0.6784` Macro-F1 | `0.8625` AUROC across `190` unseen patients from 3 hospitals, `0` patient leakage).

> **Note:** This README lists **ONLY the final, verified, clean `4 kHz` folders and files** that matter for our FYP submission, defense, and multimodal integration. Older/deprecated `16 kHz` experiments and temporary scratch files are intentionally excluded so there is zero confusion.

---

## Final Project Folder Tree (Only Important & Final Items)

```text
Furqan_Basra/project_fyp/
│
├── README.md                                                     <-- You are here (master project map)
│
├── Understand_furqan_audio_pipline\                              <-- ALL documentation, study guides, Q&A & research papers
│   ├── 00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md                <-- Read FIRST: full end-to-end roadmap
│   ├── 02_how_we_did_data_preprocessing.md                          <-- Step 1: 3 hospitals -> clean 4 kHz dataset
│   ├── 08_how_we_trained_our_5fold_audio_dass_teacher.md            <-- Step 2: 5-fold Audio DASS Teacher (112.71 MB)
│   ├── 09_how_knowledge_distillation_works_in_our_pipeline.md       <-- Step 3: How Teacher -> Student KD works
│   ├── 10_how_our_32bit_fp32_student_mamba_pipeline_works.md        <-- Step 4: Stage 5A FP32 Student Mamba (4.66 MB)
│   ├── 12_how_our_1_58bit_ternary_qat_and_deployment_works.md       <-- Step 5: Stage 5B-2 FINAL 1.58-Bit Ternary (0.438 MB)
│   ├── 11_metrics_explained_and_32bit_results.md                    <-- All clinical & edge metrics explained simply
│   ├── 13_final_results_summary_and_qat_distillation_guide.md       <-- Final comparison table: Teacher vs FP32 vs INT8 vs 1.58-Bit
│   ├── 03_architecture_selection_and_honest_results_comparison.md   <-- Why each architectural choice was made (clean 4 kHz tables)
│   ├── 06_fold1_ablation_slaney_logmel_vs_option4_scratch_and_distillation.md  <-- Slaney Log-Mel vs Lossless Dual-STFT
│   ├── 04_why_we_switched_from_sincnet_and_from_scratch_to_logmel_distillation.md  <-- Why we moved from SincNet/Scratch to Log-Mel+KD
│   ├── 05_logmel_low_frequency_criticism_and_latest_papers.md       <-- Answering low-frequency Log-Mel criticism
│   ├── 14_what_did_not_work_and_why_we_dropped_it.md                <-- Honest summary of dropped experiments (16 kHz, BatchNorm, etc.)
│   │
│   ├── answer_ibrahim_questions\                                 <-- 11 focused Q&A sheets for teammates & FYP examiners
│   │   ├── 01_pipeline_components_and_internal_structure.md      <-- Exact layers & tensor shapes
│   │   ├── 02_comparison_and_selection_of_components.md          <-- Why each block was selected
│   │   ├── 03_literature_review_in_simple_words.md               <-- Plain-English literature review
│   │   ├── 04_accuracy_with_current_compression.md               <-- Full 5-fold precision & compression results
│   │   ├── 05_datasets_and_their_composition.md                  <-- ICBHI + KAUH + BRACETS patient/chunk breakdown
│   │   ├── 06_preprocessing_steps.md                             <-- Exact clean 4 kHz DSP steps
│   │   ├── 07_comparison_with_existing_pipelines.md              <-- Us vs RespireNet, Patch-Mix AST, ADD-RSC, OPERA-CE, Audio DASS
│   │   ├── 08_sincnet_vs_improved_logmel_criticism_and_future_option4.md  <-- SincNet vs Log-Mel vs Option 4
│   │   ├── 09_benchmarking_against_cnn_transformer_and_our_edge.md  <-- Mamba vs CNN vs Transformer benchmarks
│   │   └── 10_why_lossless_underperformed_slaney_logmel_results_and_architecture.md  <-- Why lossless lost on small clinical data
│   │
│   └── furqan_fyp_audio_research_papers\                         <-- Curated 16-paper library (13 PDFs + 16 study guides + index)
│       ├── 00_PAPER_LIBRARY_INDEX_AND_RESEARCH_GAP.md            <-- Master paper table, 3-way Edge-AI gap & defense Q&A
│       ├── 01_datasets_and_preprocessing\                        <-- 3 guides (Rocha ICBHI, Fraiwan KAUH, Pessoa BRACETS)
│       ├── 02_spectrogram_and_cnn_stem_choices\                  <-- 3 PDFs + 3 guides (RespireNet, MVST, SincNet)
│       ├── 03_mamba_vs_transformer_and_audio_backbone\           <-- 5 PDFs + 5 guides (Mamba, Audio DASS, Patch-Mix AST, OPERA, M2D+Resp)
│       ├── 04_knowledge_distillation_and_1_58bit_quantization\   <-- 3 PDFs + 3 guides (Hinton KD, BitNet b1.58, Bi-Mamba TMLR '25)
│       └── 05_research_gap_and_edge_ai_future_work\              <-- 2 PDFs + 2 guides (Toikkanen & Kim '25 Edge KD, ADD-RSC '25)
│
├── audio_pipeline\
│   ├── code\
│   │   └── preprocessing_combined\                               <-- Final clean 4 kHz preprocessing source code
│   │       ├── build_combined_dataset.py                         <-- Builds 4 kHz, 100-1950 Hz zero-padded clean dataset
│   │       ├── config.py                                         <-- DSP & cohort exclusion settings (drops KAUH_005/007/076)
│   │       └── pytorch_dataset.py                                <-- PyTorch DataLoader contract
│   │
│   └── final_organized_ipynb_pipelines\                          <-- Clean, organized Colab notebooks + verified run outputs
│       ├── ipynb_files_our_fyp_pipline\                          <-- OUR FINAL MAIN PIPELINE NOTEBOOKS (Clean 4 kHz)
│       │   ├── run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb                     <-- Stage 3: 5-Fold Audio DASS Teacher
│       │   ├── mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb             <-- Clean 4 kHz Mamba From-Scratch baseline
│       │   ├── stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb            <-- Stage 5A: 5-Fold FP32 Distilled Student
│       │   ├── stage5b_part1_int8_ptq_student_mamba_5fold_colab_pipeline.ipynb          <-- Stage 5B-1: 5-Fold Dynamic INT8 PTQ
│       │   └── stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb <-- Stage 5B-2: FINAL 1.58-Bit Ternary QAT
│       │
│       ├── ipynb_file_comparison_pipline\                        <-- VALID CLEAN 4 KHZ COMPARISON & ABLATION NOTEBOOKS
│       │   ├── stage4_opera_ce_5fold_colab_complete_audio_pipeline.ipynb                <-- Stage 4: Cambridge OPERA-CE baseline
│       │   ├── transformer_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb       <-- Matched 1.21M Transformer (Slaney Log-Mel)
│       │   ├── transformer_v3_raw_waveform_sincnet_cnn_4khz_fold1_scratch.ipynb         <-- Matched Transformer (Raw 4 kHz SincNet)
│       │   ├── ablation_fixed_sincnet_cnn_mamba_4khz_fold1_scratch.ipynb                <-- Fixed 4 kHz SincNet + Mamba (Fold 1)
│       │   ├── ablation_option4_dual_window_stft_mamba_4khz_fold1_scratch.ipynb         <-- Lossless Dual-Window STFT Scratch (Fold 1)
│       │   └── ablation_option4_dual_window_stft_mamba_4khz_fold1.ipynb                 <-- Lossless Dual-Window STFT + KD (Fold 1)
│       │
│       └── outputs_of_those_ipynb_files\                         <-- VERIFIED LOGS, METRICS, PLOTS & CHECKPOINTS
│           ├── outputs_our_fyp_pipline\
│           │   ├── fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\             <-- Stage 3 Teacher results (77.37% / 0.6716 F1)
│           │   ├── stage5_output_distilation\                                           <-- Stage 5A FP32 Student results (75.26% / 0.6570 F1)
│           │   ├── stage5b_part1_int8_ptq_5fold_results_2026_12_07_21_07\               <-- Stage 5B-1 INT8 PTQ results (70.00% / 0.6208 F1)
│           │   └── stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59\        <-- Stage 5B-2 FINAL 1.58-Bit results (0.438 MB, 0.6784 F1!)
│           │
│           └── outputs_comparison_pipline\
│               ├── stage4_opera_ce_5fold_complete_results_12_7_11_17_am\                <-- OPERA-CE 5-fold results (53.16% / 0.4700 F1)
│               ├── transformer_v2_slaney_logmel_4khz_scratch_results_2026_12_12_07_08\  <-- Transformer v2 3-fold results (72.32% / 0.6467 F1)
│               ├── transformer_v3_raw_waveform_sincnet_4khz_fold1_scratch_results_2026_12_12_07_14\  <-- Transformer v3 Fold 1 (72.97% / 0.6601 F1)
│               ├── ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44\  <-- Fixed 4 kHz SincNet Fold 1 (78.38% / 0.6518 F1)
│               ├── ablation_option4_dual_window_stft_4khz_fold1_scratch_results_2026_12_11_07_01\    <-- Option 4 Scratch Fold 1 (70.27% / 0.5709 F1)
│               └── ablation_option4_dual_window_stft_fold1_distilled_2026_12_11_07_47\               <-- Option 4 + KD Fold 1 (83.78% / 0.8142 F1)
│
├── data_processed\                                               <-- NOT in the repository (data is git-ignored): rebuild with preprocessing_combined/ (190 pts, 7,434 3-class chunks)
│   ├── metadata.csv                                              <-- Patient IDs, hospitals, disease labels, crackle/wheeze tags
│   ├── train\                                                    <-- Preprocessed 5.0s .wav chunks
│   ├── validation\                                               <-- Preprocessed 5.0s .wav chunks
│   └── test\                                                     <-- Preprocessed 5.0s .wav chunks
│
└── pretrained_models_backup\                                     <-- Local offline backup of HuggingFace pretrained models
    ├── audio_dass_small_audioset\                                <-- Stage 3 Teacher base weights (DASS_small_AudioSet_50.1)
    └── opera_ce_respiratory\                                     <-- NOT in the repository: download from the OPERA release
```


> **Not in the repository (git ignores `*.pt`, `*.pth`, data and images):** model checkpoints (including the final packed `best_ternary_1_58bit_audio_encoder_packed.pt`), `data_processed/` and the training-curve plots. Keep them on Google Drive and share the link with the team; connecting the audio model to the shared engine needs the packed `.pt` file.

---

## Quick Reading Order (If You Are New to This Project)

1. **Understand the full pipeline in 5 minutes:** Open [00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md](Understand_furqan_audio_pipline/00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md)
2. **See the final numbers at a glance:** Open [13_final_results_summary_and_qat_distillation_guide.md](Understand_furqan_audio_pipline/13_final_results_summary_and_qat_distillation_guide.md)
3. **Prepare for teammate/examiner questions:** Browse [answer_ibrahim_questions/](Understand_furqan_audio_pipline/answer_ibrahim_questions) (`01` → `11`)
4. **Cite papers & explain the Edge-AI research gap:** Open [00_PAPER_LIBRARY_INDEX_AND_RESEARCH_GAP.md](Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/00_PAPER_LIBRARY_INDEX_AND_RESEARCH_GAP.md)
5. **Run or verify the final `0.438 MB` `1.58-Bit` Ternary model:** Open [stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb](audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb)

---

## Final Crux — The ONLY 3 Essential Folders (Complete Core of the Project)

> **If you want ONLY the final, useful, complete crux of the entire Audio Branch FYP — ignore everything else in the workspace. These 3 folders and their subfolders contain 100% of our final preprocessing code, notebooks, verified results, documentation, defense Q&A, and research papers.**

```text
FINAL CRUX OF FURQAN'S AUDIO PIPELINE (ONLY 3 ESSENTIAL FOLDERS)
│
├── [1] FINAL DATASET PREPROCESSING CODE
│   Furqan_Basra/project_fyp/audio_pipeline\code\preprocessing_combined\
│   ├── build_combined_dataset.py                                  <-- Builds clean 4 kHz, 100-1950 Hz zero-padded dataset
│   ├── config.py                                                  <-- Clean 4 kHz DSP & KAUH_005/007/076 exclusion contract
│   └── pytorch_dataset.py                                         <-- PyTorch DataLoader for clean 5.0s chunks
│
├── [2] FINAL DOCUMENTATION, Q&A & RESEARCH PAPER LIBRARY
│   Furqan_Basra/project_fyp/Understand_furqan_audio_pipline\
│   ├── 00_START_HERE_COMPLETE_PIPELINE_ROADMAP.md                 <-- End-to-end starting roadmap + 12 core study guides
│   ├── answer_ibrahim_questions\                                  <-- 11 focused Q&A guides (01_ through 11_)
│   └── furqan_fyp_audio_research_papers\                          <-- 16 curated papers (13 PDFs + 16 guides + master index)
│       ├── 00_PAPER_LIBRARY_INDEX_AND_RESEARCH_GAP.md             <-- Master index, 3-way Edge-AI gap & defense cheat sheet
│       ├── 01_datasets_and_preprocessing\                         <-- ICBHI, KAUH, BRACETS (3 guides + DOI/PMC links)
│       ├── 02_spectrogram_and_cnn_stem_choices\                   <-- RespireNet, MVST, SincNet (3 PDFs + 3 guides)
│       ├── 03_mamba_vs_transformer_and_audio_backbone\            <-- Mamba, DASS, Patch-Mix AST, OPERA, M2D+Resp (5 PDFs + 5 guides)
│       ├── 04_knowledge_distillation_and_1_58bit_quantization\    <-- Hinton KD, BitNet b1.58, Bi-Mamba (3 PDFs + 3 guides)
│       └── 05_research_gap_and_edge_ai_future_work\               <-- Toikkanen & Kim '25, ADD-RSC '25 (2 PDFs + 2 guides)
│
└── [3] FINAL ORGANIZED NOTEBOOKS & VERIFIED RUN OUTPUTS
    Furqan_Basra/project_fyp/audio_pipeline\final_organized_ipynb_pipelines\
    ├── ipynb_files_our_fyp_pipline\                               <-- Final clean 4 kHz core notebooks (Teacher -> FP32 -> INT8 -> 1.58-Bit)
    ├── ipynb_file_comparison_pipline\                             <-- Clean 4 kHz comparison notebooks (OPERA-CE, Transformer v2/v3, SincNet, Option 4)
    └── outputs_of_those_ipynb_files\                              <-- Verified logs, metrics, plots & checkpoints
        ├── outputs_our_fyp_pipline\                               <-- Core pipeline results (including FINAL 0.438 MB 1.58-Bit Ternary!)
        │   ├── fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\
        │   ├── stage5_output_distilation\
        │   ├── stage5b_part1_int8_ptq_5fold_results_2026_12_07_21_07\
        │   └── stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59\
        └── outputs_comparison_pipline\                            <-- Valid clean 4 kHz comparison & ablation results
            ├── stage4_opera_ce_5fold_complete_results_12_7_11_17_am\
            ├── transformer_v2_slaney_logmel_4khz_scratch_results_2026_12_12_07_08\
            ├── transformer_v3_raw_waveform_sincnet_4khz_fold1_scratch_results_2026_12_12_07_14\
            ├── ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44\
            ├── ablation_option4_dual_window_stft_4khz_fold1_scratch_results_2026_12_11_07_01\
            └── ablation_option4_dual_window_stft_fold1_distilled_2026_12_11_07_47\
```

