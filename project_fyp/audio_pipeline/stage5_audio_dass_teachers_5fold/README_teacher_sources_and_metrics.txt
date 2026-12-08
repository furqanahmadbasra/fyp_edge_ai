========================================================================================
STAGE 5 TEACHER PACKAGE: 5-FOLD PRETRAINED AUDIO DASS-SMALL (CLEAN 4 KHZ, 3-CLASS)
========================================================================================
Purpose        : Frozen FP32 Teacher weights for Stage 5A (FP32 Student Mamba Distillation)
                 and Stage 5B (1.58-Bit Ternary Student Mamba QAT + Distillation).
Dataset Used   : data_processed_combined_4khz_clean.zip (already on Google Drive:
                 MyDrive/fyp_audio_data/data_processed_combined_4khz_clean.zip)
CV Split Rule  : StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0), 0 overlap
Total Patients : 190 unseen patients across all 5 folds (Healthy=68, COPD=105, Pneu=17)
Pooled Argmax  : Acc=77.37% (147/190) | Macro-F1=0.6716 | AUROC=0.8680 | PneuSens=47.1%
Mean Fold      : Argmax F1=0.6764 +- 0.0697 | AUROC=0.8772 +- 0.0563

RECOMMENDED GOOGLE DRIVE UPLOAD LOCATION (after zipping this folder):
  MyDrive/fyp_audio_data/stage5_audio_dass_teachers_5fold.zip
  (or unzipped folder: MyDrive/fyp_audio_data/stage5_audio_dass_teachers_5fold/)

----------------------------------------------------------------------------------------
PROVENANCE: EXACT SOURCE FILE FOR EACH FOLD
----------------------------------------------------------------------------------------
Fold 1:
  Copied Weight : teacher_audio_dass_fold_1_best.pth (112.71 MB | MD5: 4e6c802cdda99ef88a2e3fb8d2680119)
  Source Weight : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\cv_dass_small_4khz_la035_12ep-20261206T162546Z-1-001\cv_dass_small_4khz_la035_12ep\fold_1_best.pth
  Copied OOF    : oof_metrics/fold_1_oof.json
  Source OOF    : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\cv_dass_small_4khz_la035_12ep-20261206T162546Z-1-001\cv_dass_small_4khz_la035_12ep\fold_1_oof.json
  Verified Perf : BestEp=08 | Pts=37 | ArgAcc=78.38% | ArgF1=0.7018 | AUROC=0.8643 | CalF1=0.7295 (tau*=0.57)

Fold 2:
  Copied Weight : teacher_audio_dass_fold_2_best.pth (112.71 MB | MD5: d95a5bc4ec608fd56670d91448866f97)
  Source Weight : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\cv_dass_small_4khz_la035_12ep-20261206T162648Z-1-001\cv_dass_small_4khz_la035_12ep\fold_2_best.pth
  Copied OOF    : oof_metrics/fold_2_oof.json
  Source OOF    : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\cv_dass_small_4khz_la035_12ep-20261206T162648Z-1-001\cv_dass_small_4khz_la035_12ep\fold_2_oof.json
  Verified Perf : BestEp=11 | Pts=40 | ArgAcc=77.50% | ArgF1=0.6867 | AUROC=0.9382 | CalF1=0.7405 (tau*=0.30)

Fold 3:
  Copied Weight : teacher_audio_dass_fold_3_best.pth (112.71 MB | MD5: 6e8107efbb4999ce950db335246d3bd7)
  Source Weight : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\checkpoints\fold_3_best.pth
  Copied OOF    : oof_metrics/fold_3_oof.json
  Source OOF    : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\fold_3_oof.json
  Verified Perf : BestEp=07 | Pts=35 | ArgAcc=74.29% | ArgF1=0.6203 | AUROC=0.8087 | CalF1=0.5267 (tau*=0.60)

Fold 4:
  Copied Weight : teacher_audio_dass_fold_4_best.pth (112.71 MB | MD5: 1687a1490ec05dc0737703f0d8d2971b)
  Source Weight : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\run_4_and_5\fyp_audio_mamba3_complete_results_f4\checkpoints\fold_4_best.pth
  Copied OOF    : oof_metrics/fold_4_oof.json
  Source OOF    : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\run_4_and_5\fyp_audio_mamba3_complete_results_f4\fold_4_oof.json
  Verified Perf : BestEp=09 | Pts=40 | ArgAcc=70.00% | ArgF1=0.5862 | AUROC=0.8279 | CalF1=0.5719 (tau*=0.34)

Fold 5:
  Copied Weight : teacher_audio_dass_fold_5_best.pth (112.71 MB | MD5: d2b3b5ac17a76a036d30316840d392b0)
  Source Weight : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\run_4_and_5\fyp_audio_mamba3_complete_results_f5\checkpoints\fold_5_best.pth
  Copied OOF    : oof_metrics/fold_5_oof.json
  Source OOF    : D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\fyp_audio_mamba3_complete_results_12_6_9_22_pm_v3_run15\run_4_and_5\fyp_audio_mamba3_complete_results_f5\fold_5_oof.json
  Verified Perf : BestEp=09 | Pts=38 | ArgAcc=86.84% | ArgF1=0.7871 | AUROC=0.9469 | CalF1=0.6975 (tau*=0.40)

========================================================================================