==============================================================================
FINAL ORGANIZED AUDIO PIPELINE (NOTEBOOKS + OUTPUTS — COPY-ONLY BACKUP)
==============================================================================

1) ipynb_files_our_fyp_pipline/  (Core Mamba Pipeline Notebooks)
   & outputs_of_those_ipynb_files/outputs_our_fyp_pipline/
------------------------------------------------------------------------------
  [CLEAN 4 kHz PRODUCTION PIPELINE — ALL USED IN FINAL TABLES]
  1. mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb
     -> Clean 4 kHz FP32 From-Scratch Mamba Baseline (1,206,915 params, 30 epochs,
        pure FP32, exact parameter-matched counterpart to Transformer v2!)
  2. run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb
     -> Output: fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15
        (FP32 Pretrained Audio DASS-Small Teacher, 5-Fold + run_4_and_5, 190 pts)
  3. stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb
     -> Output: stage5_output_distilation
        (FP32 Distilled CompactStudentMamba, 4.66 MB, 34 ms, 5-Fold, 190 pts)
  4. stage5b_part1_int8_ptq_student_mamba_5fold_colab_pipeline.ipynb
     -> Output: stage5b_part1_int8_ptq_5fold_results_2026_12_07_21_07
        (Dynamic INT8 PTQ Baseline, 1.75 MB, 32.9 ms, 5-Fold, 190 pts)
  5. stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb
     -> Output: stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59
        (FINAL 1.58-Bit Ternary Mamba, 0.438 MB, 47.7 ms, 5-Fold, 190 pts)

  [LEGACY 16 kHz REFERENCE ONLY — EXCLUDED FROM CLEAN 4 kHz TABLES]
  - run_15_v2_colab_complete_audio_mamba3_pipeline.ipynb
    -> Output: fyp_audio_mamba3_complete_results_12_5_1_21_pm
       (Early 16 kHz prototype kept for historical archive only; excluded from final tables)

2) ipynb_file_comparison_pipline/  (Comparison & Ablation Notebooks)
   & outputs_of_those_ipynb_files/outputs_comparison_pipline/
------------------------------------------------------------------------------
  [CLEAN 4 kHz VALID COMPARISONS — INCLUDED IN FINAL TABLES]
  1. transformer_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb
     -> Output: transformer_v2_slaney_logmel_4khz_scratch_results_2026_12_12_07_08
  2. transformer_v3_raw_waveform_sincnet_cnn_4khz_fold1_scratch.ipynb
     -> Output: transformer_v3_raw_waveform_sincnet_4khz_fold1_scratch_results_2026_12_12_07_14
  3. stage4_opera_ce_5fold_colab_complete_audio_pipeline.ipynb
     -> Output: stage4_opera_ce_5fold_complete_results_12_7_11_17_am
  4. ablation_fixed_sincnet_cnn_mamba_4khz_fold1_scratch.ipynb
     -> Output: ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44
  5. ablation_option4_dual_window_stft_mamba_4khz_fold1_scratch.ipynb
     -> Output: ablation_option4_dual_window_stft_4khz_fold1_scratch_results_2026_12_11_07_01
  6. ablation_option4_dual_window_stft_mamba_4khz_fold1.ipynb
     -> Output: ablation_option4_dual_window_stft_fold1_distilled_2026_12_11_07_47

  [LEGACY 16 kHz REFERENCE ONLY — EXCLUDED FROM CLEAN 4 kHz TABLES]
  - transformer_v1_colab_complete_audio_pipeline.ipynb
    -> Output: transformer_v1_fyp_audio_complete_results
       (Early 16 kHz prototype kept for historical archive only; excluded from final tables)
