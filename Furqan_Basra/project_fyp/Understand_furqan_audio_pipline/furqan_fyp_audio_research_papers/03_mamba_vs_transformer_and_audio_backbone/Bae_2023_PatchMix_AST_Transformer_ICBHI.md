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
