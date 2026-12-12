# 00. START HERE — Complete End-to-End Roadmap of Our Final Selected Audio Pipeline

> **Purpose of this file:** Give you a **single numbered map** from **Step 1 (Raw Dataset Download)** to **Step 6 (Final `0.438 MB` 1.58-Bit Ternary Clinic Model)** so you (or your teammates & advisor) know **exactly which `.md` guide and `.ipynb` notebook** covers every single stage of our **FINAL SELECTED PIPELINE** — with zero confusion!

---

## End-to-End Visual Overview (What We Actually Built & Deployed)

```text
[1] Raw Datasets Downloaded (ICBHI 2017 + KAUH + BRACETS)
        │  Scripts: build_combined_dataset.py (4,000 Hz, 100-1,950 Hz bandpass, 0 duplicates)
        ▼
[2] Clean 4 kHz Dataset Zip: data_processed_combined_4khz_clean.zip (190 clean pts, 7,434 chunks)
        │  Notebook: run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb
        ▼
[3] 5-Fold Pretrained Teacher: Audio DASS-Small (29.5M, 112.7 MB -> 77.37% Acc, 0.6716 F1, 0.8680 AUROC)
        │  Notebook: stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb
        ▼
[4] 5-Fold FP32 Distilled Student: CompactStudentMamba (1.21M, 4.66 MB, 34.0 ms -> 75.26% Acc, 0.6570 F1)
        │  Notebook: stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb
        ▼
[5] FINAL DEPLOYABLE MODEL: 1.58-Bit Ternary Mamba (0.438 MB packed 2-bit, 47.7 ms CPU)
        │  Verified 5-Fold (190 unseen pts, 0 leakage):
        │  77.37% Acc | 0.6784 Macro-F1 (#1!) | 0.8625 AUROC | 52.9% Pneu | 87.03% ICBHI
        ▼
[6] Rural Clinic Offline App: 256-Dim Audio Embedding -> Multimodal Fusion (X-Ray + Text + Audio)
```

---

## Exact Reading Order — Our Final Selected Pipeline (Steps 1 → 6)

Read these **6 core guides in order** to master 100% of our final working pipeline from dataset download to final results:

| Step | Pipeline Stage | Exact Guide to Read (`.md`) | Matching Code / Notebook |
| :-: | :--- | :--- | :--- |
| **1** | **Raw Datasets & Clean `4 kHz` Preprocessing** *(Download sources, `190` patients, `4 kHz` Nyquist, `100–1,950 Hz` bandpass, zero-padding, QC gates → `.zip`)* | [how_we_did_data_preprocessing.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/how_we_did_data_preprocessing.md)<br/>*(Quick Q&A: [05_datasets](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/answer_ibrahim_questions/05_datasets_and_their_composition.md), [06_preprocessing](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/answer_ibrahim_questions/06_preprocessing_steps.md))* | [build_combined_dataset.py](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_combined/build_combined_dataset.py) |
| **2** | **5-Fold `Audio DASS-Small` Teacher Fine-Tuning** *(Pretrained AudioSet Mamba Teacher, 2-phase schedule, zero-leakage 5-fold packaging)* | [how_we_trained_our_5fold_audio_dass_teacher.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/how_we_trained_our_5fold_audio_dass_teacher.md) | [run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb) |
| **3** | **How Knowledge Distillation Works** *(Clean-Teacher / Noisy-Student, KL soft targets + `768`-d cosine feature alignment)* | [how_knowledge_distillation_works_in_our_pipeline.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/how_knowledge_distillation_works_in_our_pipeline.md) | [stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb) |
| **4** | **32-Bit FP32 Student Mamba (`Stage 5A`) & Metrics** *(Slaney Log-Mel → GroupNorm Stem → 4× Bidir Mamba → `256`-d Emb + every metric explained)* | [how_our_32bit_fp32_student_mamba_pipeline_works.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/how_our_32bit_fp32_student_mamba_pipeline_works.md)<br/>[metrics_explained_and_32bit_results.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/metrics_explained_and_32bit_results.md) | [stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb) |
| **5** | **1.58-Bit Ternary QAT + 2-Bit Packing & Clinic Deployment (`Stage 5B`)** *(INT8 PTQ baseline, `BitLinear`/`BitConv1d`, STE, gradual ramp, `0.438 MB` packing, `47.7 ms` CPU app)* | [how_our_1_58bit_ternary_qat_and_deployment_works.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/how_our_1_58bit_ternary_qat_and_deployment_works.md)<br/>[final_results_summary_and_qat_distillation_guide.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/final_results_summary_and_qat_distillation_guide.md) | [stage5b_part1](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5b_part1_int8_ptq_student_mamba_5fold_colab_pipeline.ipynb)<br/>[stage5b_part2](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb) |
| **6** | **Why We Chose This Architecture + Clean `4 kHz` Comparisons** *(Mamba vs. Transformer v2/v3 vs. `OPERA-CE`, Slaney Log-Mel vs. SincNet vs. Option 4)* | [architecture_selection_and_honest_results_comparison.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/architecture_selection_and_honest_results_comparison.md) | `ipynb_file_comparison_pipline/` |

---

## Supporting Deep-Dive & Defense Q&A Files

- **Literature & Mel-Spectrogram Physics Proof:** [logmel_low_frequency_criticism_and_latest_papers.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/logmel_low_frequency_criticism_and_latest_papers.md) | [03_literature_review_in_simple_words.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/answer_ibrahim_questions/03_literature_review_in_simple_words.md) | [07_comparison_with_existing_pipelines.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/answer_ibrahim_questions/07_comparison_with_existing_pipelines.md)
- **Dedicated Clean `4 kHz` Ablations:** [fold1_ablation_slaney_logmel_vs_option4_scratch_and_distillation.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/fold1_ablation_slaney_logmel_vs_option4_scratch_and_distillation.md) | [08_sincnet_vs_improved_logmel_criticism_and_future_option4.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/answer_ibrahim_questions/08_sincnet_vs_improved_logmel_criticism_and_future_option4.md) | [09_benchmarking_against_cnn_transformer_and_our_edge.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/answer_ibrahim_questions/09_benchmarking_against_cnn_transformer_and_our_edge.md)
- **Separate File — Things That Did NOT Work & Why We Dropped Them:** [what_did_not_work_and_why_we_dropped_it.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/what_did_not_work_and_why_we_dropped_it.md)
