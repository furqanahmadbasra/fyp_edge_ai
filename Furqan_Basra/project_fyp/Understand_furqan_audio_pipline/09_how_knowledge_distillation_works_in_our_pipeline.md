# How Knowledge Distillation Works in Our Audio Pipeline (Complete Structured Guide)

- **Notebook Where This Runs:** `D:\0_fyp\project_fyp\audio_pipeline\stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb` *(and reused in Stage 5B Part 2 Ternary QAT)*
- **Teacher Model (Training Only — Deleted Later):** `Audio DASS-Small` (`29.5M` params, `112.71 MB`, **FROZEN**)
- **Student Model (Deployed):** `CompactStudentMamba` (`1.21M` deployable params, `4.66 MB` FP32 → `0.438 MB` 1.58-Bit Ternary, **TRAINABLE**)

> **First, Clear Up One Common Confusion:**  
> In our project, **there are NO text prompts and NO LLM chat!**  
> Both the Teacher and the Student are **audio neural networks**. What goes into them is **pure 5-second lung audio waveforms (`20,000` numbers @ `4,000 Hz`)**, and what gets transferred from Teacher to Student are **soft probability numbers** and **768-dimensional acoustic feature vectors**.

---

## 1. Complete Visual Overview (Two-Phase Pipeline Inside Each Fold `k`)

Inside every fold (`k = 1, 2, 3, 4, 5`), Knowledge Distillation happens in **2 clean phases**:

```text
================================================================================
PHASE 1: ONE-TIME CLEAN TEACHER CACHING (TRAIN SPLIT ONLY — RUNS ONCE PER FOLD)
================================================================================
Clean Training Audio Chunk i: (1, 20000)   [NO augmentation, NO Val/Test chunks!]
          │
          ▼
Frozen Fold-k Teacher: Audio DASS-Small (29.5M params, eval mode, NO gradients)
  ├──► Output 1: teacher_logits[i]  -> shape (3,)    [Raw scores: H, COPD, Pneu]
  └──► Output 2: teacher_embs[i]    -> shape (768,)  [Deep acoustic summary]
          │
          ▼
Saved in RAM -> DELETE Teacher from GPU! (Frees ~10 GB VRAM, 5x faster training)

================================================================================
PHASE 2: STUDENT TRAINING LOOP (35 EPOCHS, BATCHES OF 32, GRADIENTS -> STUDENT)
================================================================================
Same Training Chunk i (WITH Online Augmentation: noise/gain/shift/stretch!)
          │
          ▼  Batch of 32: (32, 1, 20000)
Trainable Student: CompactStudentMamba (1.21M deployable params, train mode)
  ├──► Student Output A: s_logits (32, 3)         ──┐
  ├──► Student Output B: s_kd_feat (32, 768)      ──┼──► 4 COMPARISONS (LOSSES)
  └──► Student Output C: s_concept_logits (32, 2) ──┘           │
                                                                ▼
                                                    TOTAL COMBINED LOSS
                                                                │
                                                  loss.backward() + AdamW.step()
                                                                │
                                        Updates ONLY Student weights (NEVER Teacher!)
```

---

## 2. Step-by-Step Breakdown: What Goes Where?

### Step 1: What Goes Into the **Teacher** (Phase 1 Only)?
- **Input:** **Clean (unaugmented) Training-split audio chunks ONLY** (`~4,400` chunks in Fold `k`), each shaped `(1, 20000)` (`5.0s @ 4,000 Hz`).
- **Exact Teacher Loaded:** For Fold `k`, we load **ONLY `teacher_audio_dass_fold_{k}_best.pth`** (the Teacher that was trained on Fold `k`'s training patients and NEVER saw Fold `k`'s test patients!).
- **Mode:** `teacher.eval()` and `requires_grad = False` (**100% frozen — Teacher NEVER learns or changes!**).
- **What Teacher Produces & Caches for Every Training Chunk `i`:**
  1. **`teacher_logits[i]`** (`3` numbers, e.g. `[-1.4, +2.1, +1.2]`): The Teacher's nuanced opinion of how much this lung clip sounds like Healthy, COPD, and Pneumonia.
  2. **`teacher_embs[i]`** (`768` numbers): The Teacher's internal deep acoustic fingerprint (learned from `2M+` AudioSet clips + fine-tuned on Fold `k` lung audio).
- **Then:** We delete the Teacher completely from GPU memory (`del teacher`).

### Step 2: What Goes Into the **Student** (Phase 2 — Every Batch of `32`)?
- **Input:** A balanced batch of **`32` Training chunks `(32, 1, 20000)`**, **WITH online audio augmentation** (random volume `0.8–1.2×`, random stethoscope noise, random `±0.25s` shift, Pneumonia time-stretch) + each chunk's index `chunk_idx` (so we look up the exact matching cached `teacher_logits[chunk_idx]` and `teacher_embs[chunk_idx]`).
- **Why give Teacher *clean* audio and Student *noisy/augmented* audio?**
  - This is called **Clean-Teacher / Noisy-Student Distillation**: the Student hears a slightly noisier/shifted recording and must produce the **exact same clean diagnosis** the Teacher gave on the clean recording! This makes the Student super robust to messy rural clinic stethoscopes.
- **What Student Produces (3 Outputs):**
  1. **`s_logits`** `(32, 3)` — from `classifier: Linear(256 → 3)`
  2. **`s_kd_feat`** `(32, 768)` — from `kd_feat_proj: Linear(256 → 768)` *(temporary adapter projecting Student's `256`-dim embedding up to `768` so it can be compared directly against `teacher_embs`!)*
  3. **`s_concept_logits`** `(32, 2)` — from `concept_head: Linear(256 → 2)` (`[Crackle, Wheeze]`)

---

## 3. Exact Comparison Table: What Gets Compared Against What?

Every batch computes **4 separate comparisons (losses)** and adds them together:

| # | Student Output | Compared Against (Target) | Loss Function | Weight | Plain-English Meaning |
| :-: | :--- | :--- | :--- | :---: | :--- |
| **1** | `s_logits + logit_adj_offset` `(32, 3)` | **True Doctor Label `y`** (`0`, `1`, or `2`) | **Logit-Adjusted Cross-Entropy** (`tau=0.35`, `ls=0.05`) | **`0.50`** | *"Get the real doctor's diagnosis right, and don't ignore rare Pneumonia!"* |
| **2** | `log_softmax(s_logits / 3.0)` `(32, 3)` | **Teacher Soft Probabilities** `softmax(teacher_logits / 3.0)` | **KL-Divergence × `T²`** (`T = 3.0`, `T² = 9.0`) | **`0.50`** | *"Match the Teacher's nuanced probability balance across all 3 diseases!"* |
| **3** | `s_kd_feat` `(32, 768)` | **Teacher Deep Embedding** `teacher_embs` `(32, 768)` | **Cosine Feature Loss** (`1 - cos_sim`) | **`0.30`** | *"Organize your internal lung sound map the same way the Teacher does!"* |
| **4** | `s_concept_logits` `(32, 2)` | **ICBHI Doctor `[Crackle, Wheeze]`** tags `(32, 2)` | **Masked Binary Cross-Entropy** *(ICBHI chunks only)* | **`0.20`** | *"Also learn to recognize crackles and wheezes explicitly!"* |

### Why Are Teacher's **Soft Probabilities** (`Loss #2`) So Much Richer Than Hard Doctor Labels?
Suppose a Pneumonia patient has wet crackles PLUS mild wheezing:
- **Hard Doctor Label (`y = 2`):** Says `[Healthy: 0%, COPD: 0%, Pneumonia: 100%]`. It throws away the fact that this clip sounds partially like COPD and nothing like Healthy!
- **Teacher Soft Target (`T = 3.0`):** Says **`[Healthy: 4%, COPD: 31%, Pneumonia: 65%]`**.
- **What the Student learns from those extra numbers ("Dark Knowledge"):**
  - *"This sound is definitely NOT Healthy (`4%`), it shares airway features with COPD (`31%`), and its crackle signature tips it to Pneumonia (`65%`)!"*
- With only `10–11` training Pneumonia patients per fold, those rich soft targets + `768`-dim Teacher embeddings give **10× more learning signal per clip** than hard `0/1` labels alone!

---

## 4. How the Loss Backpropagates (Gradient Flow)

1. **Combine all 4 losses into one scalar number:**
   ```python
   loss = 0.50 * loss_ce + 0.50 * loss_kl + 0.30 * loss_feat + 0.20 * loss_bce
   ```
2. **Check safety:** `assert torch.isfinite(loss)` (stops immediately if anything ever goes `NaN`).
3. **Backpropagate (`loss.backward()`):**
   - PyTorch computes gradients ($\partial \text{loss} / \partial w$) flowing **backward ONLY through the Student**:
     ```text
     loss_ce + loss_kl ──► classifier ──┐
     loss_feat         ──► kd_feat_proj ─┼──► emb_proj (256) ──► Pooling ──► 4x Mamba Blocks ──► Conv1d Stem
     loss_bce          ──► concept_head ─┘
     ```
   - Notice **all 4 losses flow into the shared `256`-dim embedding, `4× Mamba blocks`, and `Conv1d stem`**, teaching the core Student encoder from 4 angles at once!
   - **Zero gradients ever touch the Teacher** (`teacher_logits` and `teacher_embs` are frozen constants, and the Teacher isn't even in GPU memory!).
   - **Zero gradients touch `StudentLogMelFrontend`** (it has `0` learnable parameters — pure deterministic math).
4. **Clip & Update:**
   - `clip_grad_norm_(model.parameters(), max_norm=1.0)` prevents unstable gradient spikes in Mamba's recurrent scan.
   - `optimizer.step()` (`AdamW`, `lr = 1e-3 → 1e-5`) updates **only the Student weights**.

---

## 5. What Happens After Training (Validation, Test & Real Clinic Deployment)

1. **During Validation & Test:**
   - **NO Teacher is used.**
   - **NO `kd_feat_proj`, NO `concept_head`, NO augmentation.**
   - Only the standalone Student (`wav → Log-Mel → Stem → 4× Mamba → Pooling → emb_proj → classifier`) predicts on unseen patients!
2. **When Saving the Deployable Model (for Clinic Laptop / Stage 5B Quantization):**
   - We strip away `kd_feat_proj` (`197,376` params) and `concept_head` (`514` params).
   - **Teacher (`112.71 MB`) is 100% gone forever.**
   - Only the compact **`1,206,915`-param (`4.66 MB` FP32 → `0.438 MB` 1.58-Bit Ternary)** Student Mamba ships to the rural clinic!

---

## 6. Three Questions Examiners Always Ask (With Ready Answers!)

1. **Q: "Isn't there data leakage if a trained Teacher teaches the Student?"**
   - **A:** *"Zero leakage! We enforce 5 runtime assertions on every fold: Fold `k` Student is taught ONLY by Fold `k` Teacher (`teacher_audio_dass_fold_k_best.pth`), which was trained strictly on Fold `k`'s training patients. We assert `set(student_test_patients) == set(teacher_test_patients)` and `0` patient overlap across Train/Val/Test, and the Teacher never sees any Validation or Test audio."*

2. **Q: "Why multiply the KL loss by `T²` (`9.0`)?"**
   - **A:** *"Dividing logits by temperature `T = 3.0` shrinks the softmax gradients by `1 / T²` (`1 / 9`). Multiplying `KL` by `T²` (standard Hinton et al. 2015 formula) restores the gradient magnitude so the KL term balances properly with the Cross-Entropy term!"*

3. **Q: "How did your tiny Student match (FP32: `0.657`, Ternary: `0.678`) its `24×` larger Teacher (`0.672`)?"**
   - **A:** *"Three reasons: (1) Clean-Teacher / Noisy-Student distillation acts as a strong regularizer; (2) our Student uses native `50–2,000 Hz` 64-bin Log-Mel with zero wasted frequencies above `2 kHz`, whereas Audio DASS upsampled to `16 kHz`; and (3) `1.21M` parameters overfits far less on `~114` training patients than `29.5M` parameters!"*
