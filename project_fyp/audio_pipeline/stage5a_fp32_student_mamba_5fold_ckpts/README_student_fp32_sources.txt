======================================================================================
STAGE 5A VERIFIED 5-FOLD FP32 STUDENT MAMBA CHECKPOINTS (FOR STAGE 5B INT8 & TERNARY)
======================================================================================
Model          : CompactStudentMamba (1,206,915 deploy params | 4.60 MB FP32 | 256-dim emb)
Pooled 5-Fold  : Acc=75.26% (143/190) | Macro-F1=0.6570 | AUROC=0.8492 | Pneu=52.9% (9/17)
Drive Upload   : Zip this folder -> MyDrive/fyp_audio_data/stage5a_fp32_student_mamba_5fold_ckpts.zip

Fold 1: student_fp32_fold_1_best.pth (5.41 MB | Ep=31 | MD5=d2de2840f5a11bdfb6de2de2160e2933)
  Source: D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\stage5_output_distilation\stage5a_fp32_student_mamba_5fold_2026_12_07-20261207T191507Z-1-001\stage5a_fp32_student_mamba_5fold_2026_12_07\fold_1_best.pth
  Test  : Acc=86.49% | F1=0.8322 | AUROC=0.9443
Fold 2: student_fp32_fold_2_best.pth (5.41 MB | Ep=22 | MD5=96004897edbda108d24f13e3d5b0fa30)
  Source: D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\stage5_output_distilation\stage5a_fp32_student_mamba_5fold_2026_12_07-20261207T191507Z-1-001\stage5a_fp32_student_mamba_5fold_2026_12_07\fold_2_best.pth
  Test  : Acc=77.50% | F1=0.7072 | AUROC=0.8872
Fold 3: student_fp32_fold_3_best.pth (5.41 MB | Ep=21 | MD5=107742f7ae4c981fa170400644f52668)
  Source: D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\stage5_output_distilation\stage5a_fp32_student_mamba_5fold_2026_12_07-20261207T191507Z-1-001\stage5a_fp32_student_mamba_5fold_2026_12_07\fold_3_best.pth
  Test  : Acc=74.29% | F1=0.6091 | AUROC=0.7632
Fold 4: student_fp32_fold_4_best.pth (5.41 MB | Ep=26 | MD5=35ab5760a6d4561ea546b443e2426057)
  Source: D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\stage5_output_distilation\stage5a_fp32_student_mamba_5fold_2026_12_07-20261207T191507Z-1-001\stage5a_fp32_student_mamba_5fold_2026_12_07\fold_4_best.pth
  Test  : Acc=65.00% | F1=0.5944 | AUROC=0.8883
Fold 5: student_fp32_fold_5_best.pth (5.41 MB | Ep=27 | MD5=85ce6c6e8f0550ffed6bcae30ee0746d)
  Source: D:\0_fyp\project_fyp\audio_pipeline\code\audio\output_of_runnings\stage5_output_distilation\stage5a_fp32_student_mamba_5fold_results_2026_12_07_20_16\checkpoints\fold_5_best.pth
  Test  : Acc=73.68% | F1=0.5383 | AUROC=0.8448
