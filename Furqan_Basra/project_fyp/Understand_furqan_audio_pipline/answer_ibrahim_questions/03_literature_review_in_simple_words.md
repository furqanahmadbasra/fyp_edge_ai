# 3. Literature Review in Simple Words (What Each Paper Says & Whether We Adopted or Rejected It)

> **Purpose of this guide:** Explain every key research paper behind our audio pipeline in plain English — **what the paper proposes, what we learned from it, how it shaped our project, and whether we ADOPTED, PARTIALLY ADOPTED, or REJECTED its ideas (and why).**

---

## Quick Master Summary Table

| # | Paper (Year) | Core Idea in One Sentence | Decision |
| :-: | :--- | :--- | :---: |
| **1** | **Mamba** (Gu & Dao, 2023/2024) | Linear-time Selective State-Space sequence model replacing Transformers | **ADOPTED** |
| **2** | **BitNet b1.58** (Ma et al., 2024) | Restricts neural weights to only `{-1, 0, +1}` for 10× smaller models | **ADOPTED** |
| **3** | **Audio DASS** (Bhati et al., 2024) | AudioSet-pretrained Mamba (`29.5M`) for general audio classification | **ADOPTED (as Teacher)** |
| **4** | **Knowledge Distillation** (Hinton et al., 2015) | Train a tiny Student using a big Teacher's soft probabilities | **ADOPTED** |
| **5** | **Logit Adjustment** (Menon et al., ICLR 2021) | Adds class-prior offset during training to protect rare classes | **ADOPTED** |
| **6** | **RespireNet** (Gairola et al., EMBC 2021) | `50–1,950 Hz` Butterworth + `50–2,000 Hz` Log-Mel for limited lung data | **ADOPTED (Frontend)** |
| **7** | **OPERA** (Zhang et al., NeurIPS 2024) | `64`-bin `50–2,000 Hz` Log-Mel + respiratory foundation models (`OPERA-CE`) | **ADOPTED Mel / REJECTED CNN** |
| **8** | **M2D+Resp** (Niizumi et al., Interspeech 2025) | Proved AudioSet pretraining beats respiratory-only pretraining on lung tasks | **ADOPTED INSIGHT** |
| **9** | **Patch-Mix AST** (Bae et al., Interspeech 2023) & **ADD-RSC** (Dong et al., 2025) | Heavy `86M` Audio Spectrogram Transformers setting ICBHI SOTA | **LEARNED / REJECTED SIZE** |
| **10** | **Lung-SRAD** (Shridhar et al., 2026) | 2026 SOTA respiratory classifier built directly on `Audio DASS` + Log-Mel | **VALIDATES OUR TEACHER** |
| **11** | **SincNet** (Ravanelli & Bengio, 2018) & **Tran-Anh et al. (2022)** | Learnable raw-waveform bandpass filters instead of Log-Mel | **TESTED & REJECTED** |
| **12** | **Neili & Sundaraj (2022)** & **MVST (He et al., ICASSP 2024)** | Criticizes default speech Mel & `16×16` square patches on lung sounds | **ADOPTED FIXES** |
| **13** | **EasyNet (2024)** & **Fraiwan et al. (2021/2022)** | Shallow 1D-CNN / BiLSTM claiming `99.6–99.7%` via chunk-level random splits | **REJECTED (Data Leakage!)** |

---

## Group A: Core Architecture & Compression Papers (ADOPTED)

### 1. Mamba — Selective State-Space Models (*Gu & Dao, 2023/2024*)
- **What it proposes:** Replaces quadratic $O(T^2)$ Transformer self-attention with a **Selective State-Space Model (SSM)** that reads sequences in **linear $O(T)$ time** while dynamically choosing what to remember and what to forget at every time step.
- **What we learned:** Lung sounds have long inhale/exhale cycles plus sudden crackle bursts. Mamba's input-dependent memory gates naturally keep crackles/wheezes and ignore background static.
- **Decision — ADOPTED:** Used 4 alternating Forward/Backward `CompactMambaBlocks` (`d_model=192`, `d_state=16`) as our deployed Student backbone (`47.7 ms` CPU).

### 2. BitNet b1.58 (*Ma et al., 2024*)
- **What it proposes:** Instead of 32-bit floating-point weights, constrains linear layer weights to just three values **`{-1, 0, +1}`** ($\log_2 3 \approx 1.58$ bits) using Quantization-Aware Training (QAT) with Straight-Through Estimator (STE) and `absmean` scaling, plus 8-bit activations.
- **What we learned:** Ternary quantization shrinks weights by **>10×** and naturally zeros out `~31%` of weights — acting like a built-in regularizer that can **reduce overfitting** on small datasets!
- **Decision — ADOPTED:** Converted `93.7%` of our Student's weights (`BitLinear` + `BitConv1d`) to `{-1, 0, +1}` with 4-epoch gradual warmup, shrinking disk size to **`0.438 MB`** while **increasing** Macro-F1 from `0.6570` to **`0.6784`**!

### 3. Audio DASS (*Bhati et al., 2024*)
- **What it proposes:** A `29.5M`-parameter Audio Mamba model pretrained on **`2,000,000+` general AudioSet clips** (`DASS_small_AudioSet_50.1`).
- **What we learned:** AudioSet pretraining teaches general acoustic physics (impulses, harmonics, whistling, noise rejection) with **0% medical dataset leakage**.
- **Decision — ADOPTED AS TEACHER ONLY:** Fine-tuned `Audio DASS` on our 5 folds (`0.6716` Macro-F1, `0.8680` AUROC), then distilled it into our `1.21M` Student and **deleted `Audio DASS` before deployment** (because `112.7 MB` and `>1,500 ms` CPU is way too heavy for a rural clinic).

### 4. Knowledge Distillation (*Hinton et al., 2015*) & 5. Logit Adjustment (*Menon et al., ICLR 2021*)
- **What they propose:**
  - *Hinton (2015):* Transfer a large Teacher's soft probability distribution (softened by temperature `T=3.0`, scaled by `T²`) into a small Student so the Student learns inter-class relationships ("dark knowledge").
  - *Menon (2021):* Add $\tau \log(\text{class prior})$ to logits during training so rare classes (our `9%` Pneumonia) aren't crushed by majority classes (`55%` COPD).
- **Decision — BOTH ADOPTED:** Combined `50% LogitAdj-CE (tau=0.35)` + `50% KL-Distillation (T=3.0)` + `30% Cosine Feature Alignment`. On the exact same clean `4 kHz` `1.21M` Mamba (`190` pts), this lifted Macro-F1 by **`+0.0877` (FP32) / `+0.1091` (1.58-Bit)** (`0.5693 → 0.6570 → 0.6784`) and **tripled Argmax Pneumonia recall** (`17.6% → 52.9%`)!

---

## Group B: Respiratory Sound SOTA Papers (ADOPTED KEY IDEAS / REJECTED HEAVY MODELS)

### 6. RespireNet (*Gairola et al., IEEE EMBC 2021 — Microsoft Research*)
- **What it proposes:** Designed specifically for limited-data lung sound classification on ICBHI using a **5th-order Butterworth bandpass filter (`50–1,950 Hz`)**, **`50–2,000 Hz` Log-Mel spectrograms**, Blank Region Clipping (so 4 kHz vs 44.1 kHz stethoscopes don't leak hospital identity), and ResNet-34.
- **What we learned:** Stethoscope sample-rate differences create massive hospital shortcuts if not unified below `2,000 Hz`!
- **Decision — ADOPTED PREPROCESSING & LOG-MEL RANGE / REJECTED RESNET-34:** Adopted the exact Butterworth bandpass + `50–2,000 Hz` Log-Mel clinical contract (and unified everything to `4,000 Hz`), but rejected `ResNet-34` (`~85 MB`, 2D CNN with BatchNorm).

### 7. OPERA (*Zhang / Dang et al., NeurIPS 2024 — University of Cambridge*)
- **What it proposes:** The largest open respiratory foundation model benchmark (`136,000+` breath/cough/lung sounds across 19 tasks), using **`64`-bin Log-Mel (`50–2,000 Hz`)** and pretrained encoders like **`OPERA-CE`** (`EfficientNet-B0`, `4.0M` params).
- **What we learned:** Validated our exact `64`-bin `50–2,000 Hz` Log-Mel design — **AND** testing `OPERA-CE` directly on our 5 folds revealed that BatchNorm-based 2D CNNs suffer badly across mixed hospitals (`0.4700` Macro-F1)!
- **Decision — ADOPTED `64`-BIN MEL CONTRACT / REJECTED `OPERA-CE` BACKBONE.**

### 8. M2D+Resp (*Niizumi et al., INTERSPEECH 2025 — NTT Labs*) & 9. Lung-SRAD (*Shridhar et al., 2026*)
- **What they propose:**
  - *M2D+Resp (2025):* Benchmarked **21 foundation models** on OPERA, proving that **AudioSet-pretrained Log-Mel models beat respiratory-only pretrained models** (`0.814` vs `0.733` AUROC).
  - *Lung-SRAD (2026):* Built 2026 SOTA respiratory classification directly on **`Audio DASS` (Mamba) + Log-Mel**.
- **How they influenced us:** Both papers independently validated our exact empirical finding: our AudioSet-pretrained `Audio DASS` Teacher beat respiratory-pretrained `OPERA-CE` by **`+20.2%` Macro-F1** (`0.6716` vs `0.4700`)!

### 10. Patch-Mix AST (*Bae et al., INTERSPEECH 2023*) & ADD-RSC (*Dong et al., INTERSPEECH 2025*)
- **What they propose:** Audio Spectrogram Transformers (`ViT-Base`, `~86M` params, `~340 MB`) with `50–2,000 Hz` Log-Mel, Patch-Mix contrastive learning (`62.37%` official 4-class ICBHI score), and Differential Attention denoising (`65.53%` official 4-class ICBHI record).
- **Decision — ADOPTED STRICT LEAK-FREE EVALUATION / REJECTED `86M` AST MODEL:** Both are `~340 MB` GPU transformers — impossible to fit in a `< 4 MB` rural clinic laptop budget.

---

## Group C: Alternative Frontends & Critics of Log-Mel (TESTED / LEARNED FROM)

### 11. SincNet (*Ravanelli & Bengio, 2018*) & Tran-Anh et al. (*2022*)
- **What they propose:** Replace fixed spectrograms with learnable raw-1D bandpass filters (`SincConv1d`).
- **What we learned & tested:** We built and ran **16+ experiments** with SincNet. At `16 kHz`, it violated the Rayleigh frequency limit (`63.75 Hz`), moved `< 0.01 Hz`, broke ONNX export, and ran at `1,151 ms` CPU. Even when we properly fixed SincNet at `4 kHz`, our `64 ms` Slaney Log-Mel Student (`Stage 5A` & `Stage 5B-2`) beat it decisively on the exact same `37` Fold 1 patients (`86.49% vs 78.38%` Acc, `0.8322 vs 0.6518` F1) and ran `2.3–3.2×` faster!
- **Decision — TESTED & REJECTED** in favor of `4 kHz` Slaney Log-Mel.

### 12. Neili & Sundaraj (*2022*) & MVST (*He et al., ICASSP 2024*)
- **What they criticize:** Standard speech Mel (`0–8 kHz`) wastes half its bins above `2,000 Hz`, Wavelets/Gammatone have better low-Hz fidelity on standalone CNNs, and `16×16` square image patches ignore acoustic time-frequency physics.
- **How we fixed every criticism:** We locked all `64` Slaney bins strictly to `50–2,000 Hz` (**100% linear below `1,000 Hz`**, `0` wasted bins!), filtered `< 100 Hz` heartbeats first, and used a **`Conv1d` stem across all 64 frequencies simultaneously** (not `16×16` square patches) while staying `10–30×` faster on CPU than Wavelets.

---

## Group D: Papers With Data Leakage (REJECTED PROTOCOL — HUGE LESSON!)

### 13. EasyNet (*Hassan et al., 2024* — `99.7%`) & Fraiwan et al. (*2021/2022* — `99.62%`)
- **What they propose:** Tiny 1D-CNNs / 1D-CNN+BiLSTM on 4 kHz chunks from ICBHI + KAUH reporting **`99.6–99.7%` accuracy**.
- **What went wrong (Data Leakage Audit):** They chopped recordings into 3s–5s chunks and split **chunks randomly** instead of splitting **by patient**. Chunks from the *same patient* landed in both Train and Test, so the model memorized patient background noise and stethoscope identity!
- **Decision — ADOPTED `4 kHz` / `5s` CHUNKING, STRICTLY REJECTED RANDOM CHUNK SPLITTING:** We enforce **`0` shared patients** across Train/Val/Test with automated runtime assertions — our `77.37%` accuracy (`87.03%` ICBHI score) is 100% honest, leak-free clinical generalization!

---

## 30-Second Summary to Explain Out Loud
> *"Our pipeline combines the best proven ideas from 2021–2026 literature while rejecting what fails on rural clinic hardware. We adopted `50–2,000 Hz` Log-Mel from RespireNet and Cambridge's OPERA, AudioSet-pretrained Mamba (`Audio DASS`) as our Teacher (validated by Interspeech 2025 M2D+Resp and 2026 Lung-SRAD), Hinton Knowledge Distillation + Logit Adjustment to overcome our 17-patient Pneumonia scarcity, and BitNet b1.58 for 1.58-bit ternary compression. We explicitly tested and rejected SincNet (slower and less accurate), OPERA-CE's BatchNorm CNN (collapsed across hospitals), 86M Transformers (too large for edge CPUs), and leaked chunk-splitting papers like EasyNet (fake 99% scores)."*
