# Paper Guide: Distilling the Knowledge in a Neural Network (Hinton et al.)

## 1. Paper Info
- **Title:** Distilling the Knowledge in a Neural Network
- **Authors:** Geoffrey Hinton, Oriol Vinyals, Jeff Dean (Google)
- **Venue / Year:** NeurIPS 2014 Deep Learning Workshop / arXiv (2015)
- **Official Link:** https://arxiv.org/abs/1503.02531
- **Local PDF Copy:** [Hinton_2015_Knowledge_Distillation.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Hinton_2015_Knowledge_Distillation.pdf)
- **Role in Our FYP:** Foundational **Knowledge Distillation (KD)** formula (Temperature-$T$ soft-target KL divergence) powering both **Stage 5A (FP32 Student Mamba)** and **Stage 5B-2 (1.58-Bit Ternary QAT Student Mamba)**.

---

## 2. What This Paper Did (In Simple English)
Normally, when you train a small neural network from scratch, it only sees **hard one-hot labels** — for example, `[0, 1, 0]` ("this patient has COPD, nothing else"). Those hard labels throw away a huge amount of subtle information ("Does this COPD patient sound slightly close to Pneumonia, or very clearly COPD?").

Hinton, Vinyals & Dean showed how to transfer the "dark knowledge" of a large, accurate **Teacher** model into a tiny, deployable **Student** model:
1. **Temperature-scaled Soft Targets:** Divide the Teacher's raw logits by a temperature $T > 1$ before applying Softmax (`softmax(z / T)`). This softens sharp `0.99 / 0.005 / 0.005` predictions into rich probability distributions like `[0.12, 0.71, 0.17]` that reveal **which classes sound acoustically similar** for every single audio chunk.
2. **KL-Divergence Loss ($\mathcal{L}_{\text{KD}}$):** Train the Student to match both the **true clinical labels** (hard Cross-Entropy loss) AND the **Teacher's softened probabilities** (KL-Divergence scaled by $T^2$).
3. **Result:** A tiny Student trained with a strong Teacher generalizes dramatically better than the exact same Student trained from scratch on hard labels alone!

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
On our `190`-patient multi-hospital lung dataset, training our `1.21M` Student Mamba **from scratch** struggles to learn rare `Pneumonia` (`17` patients total) and cross-hospital differences.

Using Hinton et al.'s framework (extended with feature cosine alignment), our **Stage 5A** and **Stage 5B-2** composite loss is:
$$\mathcal{L}_{\text{total}} = 0.50 \cdot \mathcal{L}_{\text{LogitAdj-CE}}(\tau=0.35) + 0.50 \cdot \mathcal{L}_{\text{KL}}(T=3.0) + 0.30 \cdot \mathcal{L}_{\text{CosFeat}} + 0.20 \cdot \mathcal{L}_{\text{Aux}}$$

- **$0.50 \cdot \mathcal{L}_{\text{LogitAdj-CE}}$:** Keeps the student grounded in the true patient diagnosis while boosting rare `Pneumonia`.
- **$0.50 \cdot \mathcal{L}_{\text{KL}}(T=3.0)$:** Hinton's exact soft-label distillation from our fold-locked `Audio DASS-Small` Teacher (`T = 3.0`, scaled by $T^2 = 9$).
- **$0.30 \cdot \mathcal{L}_{\text{CosFeat}}$:** Aligns the Student's `256`-dim embedding (via a training-only projector) to the Teacher's `768`-dim representation, transferring deep AudioSet acoustic geometry.
- **$0.20 \cdot \mathcal{L}_{\text{Aux}}$:** Multi-task auxiliary supervision on ICBHI `Crackle` / `Wheeze` clinical markers.
- **Strict Zero-Leakage Guarantee:** For every fold $k \in \{1..5\}$, Teacher targets are cached **only** from Fold $k$'s Teacher on Fold $k$'s training chunks — never touching validation or unseen test patients!

---

## 4. Key Takeaway / Comparison Against Our FYP
Hinton et al.'s KD was the single biggest accuracy breakthrough in our audio pipeline:
- **Without KD (Scratch, Fold 1 ablations):** Fixed `4 kHz` SincNet got `0.6518` F1 (`33.3%` Pneu); Dual-Window STFT Scratch got `0.5709` F1 (`66.7%` Pneu); Matched Transformer v2 Scratch got `0.7497` F1 (and `0.6467` 3-fold F1).
- **With Teacher KD (Stage 5A FP32 Mamba):** Fold 1 jumped to **`86.49%` Acc / `0.8322` Arg F1 (`0.8598` Cal F1) / `0.9443` AUROC / `100%` Pneu**, and full 5-fold (`190` patients) reached **`75.26%` Acc / `0.6570` F1 / `0.8492` AUROC**.
- **With Teacher KD + 1.58-Bit Ternary QAT (Stage 5B-2):** Full 5-fold (`190` patients) rose even higher to **`77.37%` Acc / `0.6784` Macro-F1** — slightly *outperforming* its own `29.5M` Teacher (`0.6716` F1) because KD + ternary discretization acted as a strong regularizer!


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Hinton_2015_Knowledge_Distillation.pdf` (`9` pages)  
> *Additional tables: **Pages 7–8** (Tables 3–5: JFT specialist ensembles & 3% data generalization).*

### Table 1 — Automatic Speech Recognition (ASR): Baseline vs. 10× Ensemble vs. Distilled Single Model (**PDF Page 5**)

| System | Test Frame Accuracy ↑ | Word Error Rate (WER) ↓ |
|---|---:|---:|
| Single Baseline Model | 58.9% | 10.9% |
| 10× Model Ensemble (Teacher) | 61.1% | 10.7% |
| **Distilled Single Model (Student)** | **60.8%** | **10.7%** |

*Key finding (PDF Page 5, Section 4.1): Over 80% of the ensemble's accuracy gain was transferred into a single distilled model, matching the 10× ensemble's WER (`10.7%`) at 1/10th the inference cost.*
