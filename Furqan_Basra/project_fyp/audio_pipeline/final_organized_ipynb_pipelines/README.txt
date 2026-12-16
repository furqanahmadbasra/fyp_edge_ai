==============================================================================
FINAL ORGANIZED AUDIO PIPELINE (CLEAN 4 kHz NOTEBOOKS, OUTPUTS & DEPLOYMENT)
==============================================================================

1) ipynb_files_our_fyp_pipline/  (5 Clean 4 kHz Core Mamba Notebooks)
   & outputs_of_those_ipynb_files/outputs_our_fyp_pipline/
------------------------------------------------------------------------------
  1. mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb
     -> Output: mamba_v2_slaney_logmel_4khz_scratch_results_2026_12_13_14_41
        (3-Class FP32 From-Scratch Mamba, 4.66 MB, 23.1 ms, 5-Fold, 190 pts: 72.11% Acc, 0.5693 Arg F1 / 0.6242 Cal F1)
  2. run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb
     -> Output: fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15
        (Stage 3: FP32 Pretrained Audio DASS-Small Teacher, 112.71 MB, 5-Fold, 190 pts: 77.37% Acc, 0.6716 F1)
  3. stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb
     -> Output: stage5_output_distilation
        (Stage 5A: FP32 Distilled CompactStudentMamba, 4.66 MB, 34.0 ms, 5-Fold, 190 pts: 75.26% Acc, 0.6570 F1)
  4. stage5b_part1_int8_ptq_student_mamba_5fold_colab_pipeline.ipynb
     -> Output: stage5b_part1_int8_ptq_5fold_results_2026_12_07_21_07
        (Stage 5B-1: Dynamic 8-Bit INT8 PTQ, 1.75 MB, 32.9 ms, 5-Fold, 190 pts: 70.00% Acc, 0.6208 F1)
  5. stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb
     -> Output: stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59
        (Stage 5B-2 FINAL: 1.58-Bit Ternary Mamba, 0.438 MB, 47.7 ms, 5-Fold, 190 pts: 77.37% Acc, 0.6784 F1)

2) ipynb_file_comparison_pipline/  (9 Clean 4 kHz Comparison & Ablation Notebooks)
   & outputs_of_those_ipynb_files/outputs_comparison_pipline/
------------------------------------------------------------------------------
  1. transformer_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb
     -> Output: transformer_v2_slaney_logmel_4khz_scratch_results_2026_12_12_07_08
  2. stage5a_fp32_student_transformer_v2_distill_5fold_colab_pipeline.ipynb
     -> Output: stage5a_fp32_student_transformer_v2_5fold_results_2026_12_14_05_30
        (3-Class FP32 KD Transformer v2, 4.61 MB, 5.4 ms Colab CPU, 5-Fold, 190 pts: 73.16% Acc, 0.6358 F1, 0.8369 AUROC)
  3. transformer_v3_raw_waveform_sincnet_cnn_4khz_fold1_scratch.ipynb
     -> Output: transformer_v3_raw_waveform_sincnet_4khz_fold1_scratch_results_2026_12_12_07_14
  4. stage4_opera_ce_5fold_colab_complete_audio_pipeline.ipynb
     -> Output: stage4_opera_ce_5fold_complete_results_12_7_11_17_am
  5. mamba_v2_4class_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb
     -> Output: mamba_v2_4class_4khz_scratch_results_2026_12_13_13_15
        (4-Class H/C/P/Other Scratch, 3 Folds, 185 pts: 51.35% Acc, 0.4552 F1)
  6. stage3_teacher_audio_dass_4class_4khz_colab_pipeline.ipynb
     -> Output: stage3_teacher_audio_dass_4class_4khz_results/outputs_of_4_class_teacher_finetuning_model.txt
        (4-Class H/C/P/Other Audio DASS Teacher, Folds 1-4, 249 pts: 62.65% Acc, 0.5584 F1, 0.8251 Mean AUROC)
  7. ablation_fixed_sincnet_cnn_mamba_4khz_fold1_scratch.ipynb
     -> Output: ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44
  8. ablation_option4_dual_window_stft_mamba_4khz_fold1_scratch.ipynb
     -> Output: ablation_option4_dual_window_stft_4khz_fold1_scratch_results_2026_12_11_07_01
  9. ablation_option4_dual_window_stft_mamba_4khz_fold1.ipynb
     -> Output: ablation_option4_dual_window_stft_fold1_distilled_2026_12_11_07_47

3) Calibration Audit & Plug-and-Play CPU Deployment
------------------------------------------------------------------------------
  - outputs_of_those_ipynb_files/stage5b_part2_calibration_and_ece_audit/
    (run_stage5b_calibration_ece_audit.py -> ECE = 0.0466, 0.65 Referral Gate: 86.67% Acc / 0.7452 F1)
  - outputs_of_those_ipynb_files/actual_usage_plug_and_play/
    (audio_inference.py + ternary_mamba_model.py -> 0.438 MB CPU inference, 256-d emb + Referral Gate)
