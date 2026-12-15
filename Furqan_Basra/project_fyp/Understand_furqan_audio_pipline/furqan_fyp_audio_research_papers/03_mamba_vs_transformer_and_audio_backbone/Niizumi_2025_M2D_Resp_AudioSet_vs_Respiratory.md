# Paper Guide: M2D+Resp — Why AudioSet Pretraining Beats Respiratory-Only Pretraining

## 1. Paper Info
- **Title:** Towards Pre-training an Effective Respiratory Audio Foundation Model
- **Authors:** Daisuke Niizumi, Daiki Takeuchi, Masahiro Yasuda, Binh Thien Nguyen, Yasunori Ohishi, Noboru Harada (NTT Communication Science Laboratories)
- **Venue / Year:** INTERSPEECH 2025
- **Official Link:** https://arxiv.org/abs/2505.15307
- **Local PDF Copy:** [Niizumi_2025_M2D_Resp_AudioSet_vs_Respiratory.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Niizumi_2025_M2D_Resp_AudioSet_vs_Respiratory.pdf)
- **Role in Our FYP:** Independent **2025 peer-reviewed proof** validating our exact Stage 3 vs. Stage 4 discovery — why an **AudioSet-pretrained Teacher (`Audio DASS`)** dramatically outperforms a **respiratory-only pretrained model (`OPERA`)**!

---

## 2. What This Paper Did (In Simple English)
After Cambridge released `OPERA` (NeurIPS 2024), researchers assumed that pretraining a model *only* on respiratory sounds (`OPERA-CT`, `OPERA-CE`, `OPERA-GT`) must automatically beat general audio models.

NTT Labs tested this assumption systematically by benchmarking **21 different audio foundation models** on the exact official OPERA respiratory benchmark (19 clinical tasks):
- **Surprising finding #1:** General **AudioSet-pretrained** models consistently **outperformed** respiratory-only pretrained models (`OPERA`) on respiratory disease tasks!
- **Surprising finding #2:** Their AudioSet-initialized model (**`M2D+Resp`**) jumped to **`0.814` average AUROC** across the OPERA benchmark compared to **`0.733` AUROC for `OPERA-CT`** — a massive `+0.081` AUROC leap!
- **Why?** Real-world AudioSet (`2 million` diverse sounds) forces a model to learn universal, noise-robust time-frequency detectors (clicks, pops, whistles, harmonic sustain, broadband noise). Respiratory-only datasets are too small and acoustically narrow on their own, so models trained only on them overfit to recording-device artifacts.

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
Imagine an FYP examiner asking: *"Why did you pick `Audio DASS` (pretrained on general AudioSet sounds) as your Teacher instead of a medical lung-sound foundation model like `OPERA`?"*

This Interspeech 2025 paper gives us **bulletproof external scientific validation** for what our own experiments proved on disk:
1. In **Stage 4**, we tested `OPERA-CE` (`4.02M`, respiratory-only pretrained) → **`0.4700` Macro-F1 / `0.6886` AUROC**.
2. In **Stage 3**, we tested `Audio DASS-Small` (`29.5M`, AudioSet pretrained) → **`0.6716` Macro-F1 / `0.8680` AUROC**.
3. Our empirical result (`AudioSet Teacher >> Respiratory-only Foundation Model`) matches NTT Labs' Interspeech 2025 conclusion **100%**.

---

## 4. Key Takeaway / Comparison Against Our FYP
- **What `M2D+Resp` proves:** AudioSet pretraining is the strongest starting point for respiratory acoustics.
- **Where our FYP goes beyond `M2D+Resp`:** `M2D+Resp` is a large cloud Vision-Transformer (`~86M` params, FP32) meant for server benchmarks. Our FYP takes the **AudioSet-pretrained Teacher (`Audio DASS`)** and **distills + quantizes it all the way down to `0.438 MB` (`1.58-bit` Ternary Mamba)** so rural clinics can actually run AudioSet-grade intelligence **offline on a CPU**!

**Defense Soundbite:** *"Interspeech 2025 (`Niizumi et al.`) benchmarked 21 foundation models on OPERA and proved that AudioSet-pretrained backbones decisively beat respiratory-only pretraining (`0.814` vs `0.733` AUROC). Our own multi-hospital experiments confirmed the exact same pattern (`Audio DASS` `0.8680` AUROC vs `OPERA-CE` `0.6886` AUROC), justifying why we chose `Audio DASS` as our distillation Teacher."*


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Niizumi_2025_M2D_Resp_AudioSet_vs_Respiratory.pdf` (`5` pages)  
> *Additional tables: **Page 1** (Table 1: OPERA tasks), **Page 3** (Table 3: M2D ablations), **Page 4** (Table 4: Pretraining data ablations).*

### Table 2 — Comparison of 21 Audio Foundation Models on OPERA Respiratory Benchmark (AUROC ↑) (**PDF Page 2**)
*`∗` denotes models that beat `OPERA-CT` (`0.733` avg), the previous respiratory-only SOTA.*

| # | Model (Pretraining Group) | T5 Covid | T6 Gender | T7 COPD | T8 Smoker | T9 Gender | T10 Obstructive | T11 COPD (5-cls) | **Avg. AUROC ↑** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | AST (AudioSet Supervised) | 0.607 | 0.739 | 1.000 | 0.671 | 0.833 | 0.837 | 0.652 | **0.763∗** |
| 2 | PANNs Cnn14 (AudioSet Sup.) | 0.533 | 0.566 | 0.606 | 0.533 | 0.549 | 0.447 | 0.527 | 0.537 |
| 3 | HTS-AT (AudioSet Sup.) | 0.577 | 0.615 | 0.765 | 0.590 | 0.699 | 0.778 | 0.521 | 0.649 |
| 4 | wav2vec2 L#7 (Speech SSL) | 0.480 | 0.634 | 0.172 | 0.589 | 0.606 | 0.620 | 0.560 | 0.523 |
| 5 | HuBERT L#7 (Speech SSL) | 0.558 | 0.736 | 0.644 | 0.683 | 0.807 | 0.689 | 0.658 | 0.682 |
| 6 | WavLM L#6 (Speech SSL) | 0.555 | 0.700 | 0.599 | 0.687 | 0.771 | 0.703 | 0.624 | 0.663 |
| 7 | LAION-CLAP (CLAP) | 0.549 | 0.660 | 0.674 | 0.531 | 0.714 | 0.776 | 0.584 | 0.641 |
| 8 | CLAP2022 (CLAP) | 0.599 | 0.665 | 0.933 | 0.680 | 0.742 | 0.697 | 0.636 | 0.707 |
| 9 | CLAP2023 (CLAP) | 0.602 | 0.779 | 0.988 | 0.687 | 0.866 | 0.795 | 0.606 | **0.760∗** |
| 10 | BYOL-A (General Audio SSL) | 0.531 | 0.702 | 0.950 | 0.581 | 0.807 | 0.710 | 0.566 | 0.693 |
| 11 | ATST-Clip (General Audio SSL) | 0.609 | 0.793 | 0.977 | 0.679 | 0.850 | 0.828 | 0.606 | **0.763∗** |
| 12 | ATST-Frame (General Audio SSL) | 0.621 | 0.801 | 0.998 | 0.687 | 0.908 | 0.843 | 0.657 | **0.788∗** |
| 13 | AudioMAE (General Audio SSL) | 0.554 | 0.628 | 0.886 | 0.549 | 0.724 | 0.616 | 0.510 | 0.638 |
| 14 | BEATs (General Audio SSL) | 0.555 | 0.644 | 0.823 | 0.631 | 0.695 | 0.723 | 0.623 | 0.670 |
| 15 | MSM-MAE (General Audio SSL) | 0.569 | 0.781 | 1.000 | 0.721 | 0.879 | 0.746 | 0.662 | **0.765∗** |
| 16 | M2D (General Audio SSL) | 0.595 | 0.797 | 1.000 | 0.703 | 0.905 | 0.756 | 0.720 | **0.782∗** |
| 17 | CED (Ensemble SSL) | 0.614 | 0.782 | 0.997 | 0.713 | 0.873 | 0.833 | 0.597 | **0.773∗** |
| 18 | Dasheng-1.2B (Large SSL) | 0.582 | 0.734 | 0.915 | 0.662 | 0.772 | 0.700 | 0.660 | 0.718 |
| 19 | OpenL3 (Audio-Visual SSL) | 0.608 | 0.754 | 0.978 | 0.695 | 0.845 | 0.751 | 0.639 | **0.753∗** |
| 20 | **OPERA-CT (Respiratory SSL)** | 0.578 | 0.795 | 0.855 | 0.685 | 0.874 | 0.722 | 0.625 | **0.733** |
| 21 | **OPERA-GT (Respiratory SSL)** | 0.552 | 0.735 | 0.741 | 0.650 | 0.825 | 0.703 | 0.606 | **0.687** |
| — | **M2D+Resp (AudioSet + Resp, Table 3 ref)** | **0.627** | **0.856** | **1.000** | **0.757** | **0.954** | **0.794** | **0.714** | **0.814∗** |
