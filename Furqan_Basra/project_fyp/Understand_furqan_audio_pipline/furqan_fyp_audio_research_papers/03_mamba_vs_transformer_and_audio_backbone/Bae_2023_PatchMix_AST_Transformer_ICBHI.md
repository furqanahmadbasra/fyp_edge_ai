# Paper Guide: Patch-Mix Contrastive Learning with AST on Respiratory Sounds

## 1. Paper Info
- **Title:** Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound Classification
- **Authors:** Sangmin Bae, June-Woo Kim, Won-Yang Cho, Hyerim Baek, Soyoun Son, Byungjo Lee, Changwan Ha, Kyongpil Tae, Sungnyun Kim, Se-Young Yun (KAIST & Medilake)
- **Venue / Year:** INTERSPEECH 2023
- **Official Link:** https://arxiv.org/abs/2305.14032
- **Local PDF Copy:** [Bae_2023_PatchMix_AST_Transformer_ICBHI.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Bae_2023_PatchMix_AST_Transformer_ICBHI.pdf)
- **Role in Our FYP:** Landmark **Cloud Transformer SOTA benchmark** on ICBHI (`50–2,000 Hz` Log-Mel + `86M` Audio Spectrogram Transformer) — explains BOTH why `50–2,000 Hz` Log-Mel is the clinical standard AND why heavy Transformers cannot solve rural edge deployment.

---

## 2. What This Paper Did (In Simple English)
This is one of the most cited modern papers in respiratory sound classification. Bae et al. took the **`86M`-parameter Audio Spectrogram Transformer (AST)** pretrained on ImageNet + AudioSet and applied it to the **ICBHI 2017** lung sound dataset:
1. **Standardized the lung-audio spectrogram recipe:** Converted stethoscope audio into **Log-Mel spectrograms strictly focused on `50–2,000 Hz`** (where lung sounds live), confirming that Mel-scale spectrograms preserve crackles and wheezes cleanly when frequency bounds are locked to lung acoustics.
2. **Introduced Patch-Mix Contrastive Learning:** Randomly swapped spectrogram patches between training samples inside the Transformer to stop the huge `86M` model from memorizing specific patients or hospital stethoscopes.
3. **Set a famous ICBHI benchmark:** Achieved strong SOTA performance (`~62.37%` on the harder 4-class cycle-level ICBHI official split using heavy GPU inference).

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
We studied Bae et al. (2023) for **three direct reasons**:
1. **Validated our `50–2,000 Hz` Log-Mel front-end:** It confirmed that top Interspeech respiratory papers use Log-Mel spectrograms restricted to `50–2,000 Hz` rather than raw waveforms or wide `0–8,000 Hz` speech settings.
2. **Validated AudioSet pretraining:** Just like Patch-Mix AST relies on **AudioSet pretraining** to overcome small medical dataset size, our Stage 3 Teacher (`Audio DASS-Small`) uses AudioSet pretraining (`50.1` mAP) before transferring that knowledge to our tiny student.
3. **Defined the Cloud-vs-Edge Gap:** Patch-Mix AST requires **`~86M` parameters (`~340 MB` in FP32)** and $O(T^2)$ Transformer self-attention on a GPU. In a rural Pakistani BHU (Basic Health Unit) with no internet and only an entry-level CPU laptop or edge board, an `86M` Transformer is impractical — especially inside a **multimodal** system that must also run Vision (CXR) and Tabular/Fusion branches side-by-side!

---

## 4. Key Takeaway / Comparison Against Our FYP
| Property | Patch-Mix AST (Bae et al., Interspeech 2023) | Our Final FYP Model (Stage 5B-2) |
|---|---|---|
| **Backbone** | `Audio Spectrogram Transformer (AST)` — $O(T^2)$ | `1.58-Bit Ternary CompactStudentMamba` — $O(T)$ |
| **Input Front-End** | `50–2,000 Hz` Log-Mel Spectrogram | `50–2,000 Hz` Slaney Log-Mel + `Conv1d` Stem |
| **Model Size** | `~86M` params (`~340 MB` FP32) | **`1.21M` params (`0.438 MB` real 2-bit packed — ~775× smaller!)** |
| **Evaluation Cohort** | Single dataset (`ICBHI` only) | **3 multi-hospital datasets (`ICBHI + KAUH + BRACETS`, `190` unseen patients)** |
| **Rural Edge Readiness** | Cloud GPU required | **`47.7 ms` on plain CPU, 100% offline** |

**Defense Soundbite:** *"Patch-Mix AST (Interspeech 2023) showed how powerful `50–2,000 Hz` Log-Mel + AudioSet pretraining is for lung sounds, but it relies on an `86M`-parameter (`~340 MB`) Transformer built for cloud GPUs. Our FYP keeps that winning `50–2,000 Hz` Log-Mel and AudioSet teacher philosophy, but compresses the entire model into a **`0.438 MB` `1.58-bit` Ternary Mamba** that runs in `47.7 ms` on CPU across 3 hospitals."*


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Bae_2023_PatchMix_AST_Transformer_ICBHI.pdf` (`5` pages)  
> *Additional ablations are on **PDF Page 3** (Table 1: pretraining/backbone ablation; Table 2: Patch-Mix CL ablation).*

### Table 3 — Overall Comparison on ICBHI Official 60/40 Patient-Disjoint Split (**PDF Page 4**)

| Task | Method | Architecture | Pretrain | Venue | Sp (%) | Se (%) | Score (%) |
|---|---|---|---|---|---:|---:|---:|
| **4-class** | LungBRN [13] | bi-ResNet | — | BioCAS '19 | 69.20 | 31.12 | 50.16 |
| 4-class | SE+SA [7] | ResNet18 | — | INTERSPEECH '20 | 81.25 | 17.84 | 49.55 |
| 4-class | LungRN+NL [6] | ResNet-NL | — | INTERSPEECH '20 | 63.20 | 41.32 | 52.26 |
| 4-class | CNN-MoE [32] | C-DNN | — | JBHI '21 | 72.40 | 21.50 | 47.00 |
| 4-class | LungAttn [27] | ResNet-Att | — | IPEM '21 | 71.44 | 36.36 | 53.90 |
| 4-class | ARSC-Net [31] | bi-ResNet-Att | — | BIBM '21 | 67.13 | 46.38 | 56.76 |
| 4-class | RespireNet [8] | ResNet34 | IN | EMBC '21 | 71.40 | 39.00 | 55.20 |
| 4-class | RespireNet (CBA+BRC+FT) [8] | ResNet34 | IN | EMBC '21 | 72.30 | 40.10 | 56.20 |
| 4-class | Ren et al. [33] | CNN8-Pt | — | ICASSP '22 | 72.96 | 27.78 | 50.37 |
| 4-class | Chang et al. [34] | CNN8-dilated | — | INTERSPEECH '22 | 69.92 | 35.85 | 52.89 |
| 4-class | Chang et al. [34] | ResNet-dilated | — | INTERSPEECH '22 | 50.22 | 51.83 | 51.02 |
| 4-class | Wang et al. (Splice) [14] | ResNeSt | IN | ICASSP '22 | 70.40 | 40.20 | 55.30 |
| 4-class | Late-Fusion [35] | Inc-03 + VGG14 | IN | EMBC '22 | 85.60 | 30.00 | 57.30 |
| 4-class | Nguyen et al. (StochNorm) [9] | ResNet50 | IN | TBME '22 | 78.86 | 36.40 | 57.63 |
| 4-class | Nguyen et al. (CoTuning) [9] | ResNet50 | IN | TBME '22 | 79.34 | 37.24 | 58.29 |
| 4-class | Moummad et al. (SCL) [15] | CNN6 | AS | arXiv '22 | 75.95 | 39.15 | 57.55 |
| 4-class | Fine-tuning [ours] | AST (`~86M`) | IN + AS | INTERSPEECH '23 | 77.14±3.35 | 41.97±2.21 | 59.55±0.88 |
| **4-class** | **Patch-Mix CL [ours]** | **AST (`~86M`)** | **IN + AS** | **INTERSPEECH '23** | **81.66±3.83** | **43.07±2.80** | **62.37±0.61** |
| **2-class** | CNN-MoE [32] | C-DNN | — | JBHI '21 | 72.40 | 37.50 | 54.10 |
| 2-class | Nguyen et al. (StochNorm) [9] | ResNet50 | IN | TBME '22 | 78.86 | 49.79 | 64.32 |
| 2-class | Nguyen et al. (CoTuning) [9] | ResNet50 | IN | TBME '22 | 79.34 | 50.14 | 64.74 |
| 2-class | Fine-tuning [ours] | AST (`~86M`) | IN + AS | INTERSPEECH '23 | 77.14±3.35 | 56.40±1.73 | 66.77±1.15 |
| **2-class** | **Patch-Mix CL [ours]** | **AST (`~86M`)** | **IN + AS** | **INTERSPEECH '23** | **81.66±3.83** | **55.77±2.83** | **68.71±0.59** |
