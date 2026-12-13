# How Our Final 32-Bit (FP32) Audio Pipeline Works (Complete Simple-English Guide)

- **Exact Final 32-Bit Pipeline Notebook:** `D:\0_fyp\project_fyp\audio_pipeline\stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb`
- **Teacher Used During Training (Removed at Deployment):** `Audio DASS-Small` (`29.5M` params, `112.71 MB` FP32, trained in `run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb`)
- **Final 32-Bit Deployable Model Name:** **`CompactStudentMamba`** (`1,206,915` deployable parameters, **`4.66 MB`** on disk, **`34.0 ms`** on CPU, **`256`-dim embedding**)
- **Verified 5-Fold Unseen Results (`190` patients, `0` leakage):** **`75.26%` Accuracy | `0.6570` Macro-F1 | `0.8492` AUROC | `52.9%` Pneumonia Recall | `83.19%` ICBHI Score**

> **Purpose of this guide:** Teach you **step by step, in plain English**, what happens from the moment we open `data_processed_combined_4khz_clean.zip` until the 32-bit model outputs `[Healthy, COPD, Pneumonia]` — including **data formats, exact tensor shapes, what each block learns, WHY we built it this way, every hyperparameter, and what would go wrong if we changed it.**

---

## 1. Big Picture First: Why Is There a "Teacher" and a "Student"?

Before diving into the code, remember **why** we have two models in Stage 5A:
1. **The Problem with Training a Small Model From Scratch:** We only have `190` patients total (`17` Pneumonia patients, `~10` in training per fold). Training small models from scratch on `10` Pneumonia patients struggles to generalize across 3 hospitals (for example, our clean `4 kHz` parameter-matched `Transformer v2` crashed to `60.0%` on Fold 2 and `72.32%` overall, and our `4 kHz` Option 4 Scratch scored `0.5709` F1 / `33.3%` Pneumonia recall).
2. **The Problem with Deploying a Huge Pretrained Model:** Our pretrained **`Audio DASS-Small`** Mamba (`29.5M` params, `112.71 MB`) got great accuracy (`0.6716` Macro-F1, `0.8680` AUROC), **but** it is `112.7 MB` and takes `>1,500 ms` on a laptop CPU — way too big and slow for a rural clinic laptop (`< 500 ms`, `< 4 MB` total).
3. **Our Solution — Knowledge Distillation (Teacher → Student):**
   - During **training only**, our already-trained `Audio DASS-Small` **Teacher** acts like a senior pulmonologist: for every training clip, it gives our tiny **`1.21M`-param Student Mamba** soft probability scores (e.g., *"70% COPD, 25% Pneumonia, 5% Healthy"*) AND its rich `768`-number summary of the lung sound.
   - At **deployment time (in the clinic app)**, **`Audio DASS` is completely deleted!** Only our tiny `4.66 MB`, `34 ms` **FP32 Student Mamba** runs — and later (in Stage 5B) we shrink this exact same Student down to **`0.438 MB`** in 1.58-bit ternary!

---

## 2. Step-by-Step: From `.zip` File to Training Batches

### Step A: Unzipping & Reading `metadata.csv`
1. Colab unzips `data_processed_combined_4khz_clean.zip` into `/content/data_processed_combined/`.
2. It reads `metadata.csv` and keeps only the **3 active classes**:
   - `0 = Healthy` (`68` patients, `1,255` chunks)
   - `1 = COPD` (`105` patients, `5,253` chunks)
   - `2 = Pneumonia` (`17` patients, `926` chunks)
   - **Total Active Pool:** **`190` unique patients**, **`7,434` chunks** (each chunk is a `5.0s` `.wav` file at `4,000 Hz`).

### Step B: Splitting Into 5 Patient-Disjoint Folds (`StratifiedGroupKFold`, `seed = 0`)
- We divide the `190` patients into **5 folds** (`35–40` unseen test patients per fold) stratified by **`hospital + disease`** (so every fold has all 3 hospitals and `3–4` Pneumonia patients).
- Inside Fold `k`:
  - **~60% (`~114` patients, `~4,400` chunks)** → **Train**
  - **~20% (`~38` patients, `~1,500` chunks)** → **Validation** (used ONLY to pick the best epoch)
  - **~20% (`~38` patients, `~1,500` chunks)** → **Test** (100% locked away until training is over)
- **Leakage Guard:** Code asserts **`0` shared patients** between Train, Validation, and Test.

### Step C: How `AudioChunkDataset` Reads One Chunk & Applies Online Augmentation
When PyTorch requests chunk #`idx` from the dataset:
1. It loads the `.wav` file from disk using `soundfile.read()` → `20,000` `float32` numbers.
2. It reshapes it to **`(1, 20000)`** (`1` mono channel × `20,000` time samples) and guarantees zeros after `valid_samples`.
3. **If `split == "train"` (Online Data Augmentation — creates fresh variations every epoch so the Student cannot memorize!):**
   - **Pneumonia Time-Stretch (`40%` chance, `0.9× – 1.1×` speed):** Slightly speeds up or slows down Pneumonia clips (since Pneumonia only has `10` training patients per fold!).
   - **Random Gaussian Noise (`50%` chance, `std = 0.005`):** Simulates stethoscope static / clinic background noise.
   - **Random Gain (`50%` chance, `0.8× – 1.2×` volume):** Simulates pressing the stethoscope slightly harder or softer on the chest.
   - **Random Time Shift (`30%` chance, `±1,000` samples = `±0.25 s`):** Moves the breath slightly left or right so the model doesn't care *when* in the 5s window a crackle happens.
   - *(Validation and Test get **ZERO augmentation** — pure clean audio!)*
4. It returns a clean dictionary for that chunk:
   - `"waveform"`: tensor `(1, 20000)` (`float32`)
   - `"valid_samples"`: integer `∈ [4000, 20000]`
   - `"label"`: integer `0`, `1`, or `2`
   - `"chunk_idx"`: integer index (used to fetch the exact matching Teacher targets!)
   - `"concept_target"`: `[has_crackle, has_wheeze]` (for ICBHI clips) + `"concept_mask"` (`1.0` if ICBHI, `0.0` otherwise)
   - `"patient_id"`, `"source_recording_id"`, `"channel_id"` (used later for patient-level evaluation)

### Step D: How Batches Are Built (`BATCH_SIZE = 32` + Balanced Patient-Capped Sampler)
- **Does data go one by one or in batches?** It goes in **batches of `32` chunks at once** (`DataLoader(..., batch_size=32)`), so the input tensor entering the model has shape **`(32, 1, 20000)`**.
- **Why not random uniform shuffling on Train?** Look at the chunk counts: `COPD` has **`5,253` chunks** while `Pneumonia` has only **`926` chunks** (and some COPD patients have `100+` chunks while KAUH patients have `1–3` chunks!).
- **Our Fix — `WeightedRandomSampler` (`dampen_power = 0.5`, `max_patient_ratio = 8.0`):**
  - Balances sampling across the 3 diseases (`~33%` Healthy, `~33%` COPD, `~33%` Pneumonia per epoch) **while capping** how much any single patient can dominate (`max_patient_ratio = 8.0`).
  - **What goes wrong without capping?** Earlier in Run 16, aggressive uncapped oversampling repeated tiny KAUH clips `10×`, causing the model to memorize individual KAUH patients and collapse Pneumonia recall to `20%`!

### Step E: How the Frozen `Audio DASS` Teacher Prepares Training Targets (Zero Leakage!)
Before Fold `k` Student starts training:
1. We verify `assert student_test_patients == teacher_oof_test_patients` and `assert ckpt["split_tag"] == f"fold_{k}"` (so Fold `k` Student ONLY learns from Fold `k` Teacher — **zero cross-fold leakage!**).
2. We run the frozen Fold `k` `Audio DASS` Teacher **once** in `eval()` mode over the **clean Training chunks only** (`~4,400` chunks, takes `~2.2 min`).
3. For every training chunk `i`, we save two things in RAM:
   - **`teacher_logits[i]`** — shape `(3,)` (the Teacher's raw scores for Healthy/COPD/Pneumonia)
   - **`teacher_embs[i]`** — shape `(768,)` (the Teacher's deep 768-number acoustic representation)
4. We **immediately delete the Teacher from GPU memory** (`del teacher; torch.cuda.empty_cache()`).
   - **Why cache Clean Teacher targets & delete Teacher?** (a) Saves `~10 GB` VRAM and makes training **5× faster**, and (b) gives **"Clean-Teacher / Noisy-Student"** regularization — the Student hears *augmented* audio and must match the Teacher's *clean* understanding!

---

## 3. Inside `CompactStudentMamba`: Exact Journey of One Batch `(32, 1, 20000)`

Here is the complete visual map of our **32-bit FP32 Student Mamba** (`1,206,915` deployable params):

```text
Input Waveform: (32, 1, 20000)  [Batch=32, 1 Mono Channel, 5.0s @ 4,000 Hz]
       │
       ▼  1. StudentLogMelFrontend (0 learnable params — pure math!)
          Shape: (32, 64, 157)  [64 Mel Frequency Bins x 157 Time Steps]
       │
       ▼  2. Conv1d + GroupNorm Stem (148,224 params)
          Conv1d(64->192, k=3, s=1) -> GroupNorm(8) -> GELU
          Conv1d(192->192, k=3, s=2) -> GroupNorm(8) -> GELU -> Transpose
          Shape: (32, 79, 192)  [79 Time Steps x 192 Acoustic Features]
       │
       ▼  3. 4x Alternating Bidirectional CompactMambaBlocks (1,007,616 params)
          Layer 0 (Forward) -> Layer 1 (Backward) -> Layer 2 (Forward) -> Layer 3 (Backward)
          Shape: (32, 79, 192)  [Full-Breath Context Features Across Time]
       │
       ▼  4. final_norm (LayerNorm 192) + MaskedMeanTopKPooling (384 params)
          0.7 * MaskedMean + 0.3 * MaskedTop8  (ignores zero-padded silence!)
          Shape: (32, 192)      [One Vector Summarizing the Whole 5s Clip]
       │
       ▼  5. emb_proj: Linear(192->256) + LayerNorm(256) + GELU (49,920 params)
          Shape: (32, 256)  <== SHARED 256-DIM MULTIMODAL EMBEDDING (For Team Fusion!)
       │
       ├──► 6A. classifier: Linear(256->3) (771 params)  [KEPT AT DEPLOYMENT]
       │        Shape: (32, 3) -> Softmax -> [P(Healthy), P(COPD), P(Pneumonia)]
       │
       ├──► 6B. concept_head: Linear(256->2) (514 params)      [TRAIN ONLY — DROPPED!]
       │        Shape: (32, 2) -> Predicts [Crackle, Wheeze] on ICBHI clips
       │
       └──► 6C. kd_feat_proj: Linear(256->768) (197,376 params) [TRAIN ONLY — DROPPED!]
                Shape: (32, 768) -> Matches Teacher's 768-dim representation
```

Now let's understand **every single stage inside the model**, what it looks like, what it learns, and why!

---

### Stage 1: `StudentLogMelFrontend` (`0` Learnable Params)
- **What goes in:** Raw audio wave `(32, 1, 20000)` (just air pressure going up and down over `5` seconds).
- **What it does:**
  1. Slides a `64 ms` window (`n_fft = 256` samples) across the 5-second clip, stepping forward every `32 ms` (`hop_length = 128` samples) → creates **`157` time frames**.
  2. At each time frame, breaks the sound into **`64` Slaney Mel frequency bands** strictly between **`50 Hz` and `2,000 Hz`** (matching human/stethoscope ear resolution).
  3. Converts sound power to decibels (`10 * log10(S)`) so quiet crackles aren't drowned out by loud breaths.
  4. Standardizes each clip independently: `(S_db - mean) / std` (removes any leftover microphone gain offset).
  5. **Training only — Gentle SpecAugment:** Randomly masks up to `8` frequency bins and `12` time frames so the model learns to look at the whole breath instead of memorizing one spot.
- **What comes out:** A **pure `float32` 2D number table** of shape **`(32, 64, 157)`** (NOT a `.png` image file!).
  - Think of it like sheet music: **rows (`64`) = low-to-high pitch (`50–2,000 Hz`)**, **columns (`157`) = time (`0s` to `5s`)**, and each **number = how loud that pitch is at that moment**.
- **What would go wrong if we used `SincNet` @ `16 kHz` instead?**
  - Our Audit v2 proved `SincNet @ 16 kHz` wasted `160 MMACs`, learned `< 0.01 Hz`, broke the Rayleigh frequency resolution limit, crashed ONNX export, and pushed CPU latency to `1,151 ms`! Deterministic `4 kHz` Log-Mel takes `< 1 MMAC`, has zero wasted bins above `2,000 Hz`, and works cleanly on every CPU!

---

### Stage 2: `Conv1d + GroupNorm Stem` (`148,224` Params)
- **What goes in:** Log-Mel table `(32, 64, 157)`.
- **What it does:** Two small 1D convolution layers (`kernel_size = 3`):
  1. `Conv1d(64 → 192, k=3, stride=1)` + `GroupNorm(8, 192)` + `GELU` → `(32, 192, 157)`
  2. `Conv1d(192 → 192, k=3, stride=2)` + `GroupNorm(8, 192)` + `GELU` → `(32, 192, 79)` → transposed to **`(32, 79, 192)`**.
- **What kind of info does it learn?**
  - Each `k=3` filter looks at **3 neighboring time steps (`~96–192 ms`) across all 64 frequencies at once**.
  - This teaches the model **local lung acoustic building blocks**: sharp vertical spikes = **crackles** (Pneumonia fluid pops); smooth horizontal lines = **wheezes** (COPD airway whistling); soft broadband hum = **normal vesicular breathing**.
- **Why `stride = 2` (`157 → 79` steps)?**
  - Cutting sequence length in half (`79` steps = `~64 ms/step`) makes the Mamba backbone **2× faster on CPU** while still easily seeing every breath event!
- **Why `GroupNorm` instead of `BatchNorm`? (HUGE lesson from Stage 4 `OPERA-CE`!)**
  - `BatchNorm` averages statistics across the whole batch (mixing ICBHI + KAUH + BRACETS stethoscopes) and breaks at test time when a new hospital's stethoscope sounds slightly different (that's why `OPERA-CE` collapsed to `0.47` F1!).
  - **`GroupNorm` normalizes each single audio clip by itself** — so it does not depend on which hospitals share a batch (this removes one known source of cross-hospital drift; it does not make the model immune to hospital differences, see KAUH COPD in the per-hospital table).

---

### Stage 3: `4× Alternating Bidirectional CompactMambaBlock` (`1,007,616` Params)
- **What goes in:** Sequence of `79` local feature vectors `(32, 79, 192)`.
- **What is a Mamba (Selective State-Space) block in plain English?**
  - Imagine reading a 5-second breath from left (`0s`) to right (`5s`) while carrying a compact **16-slot "memory notebook"** (`d_state = 16`) for every feature channel (`d_inner = 384`):
    1. **`norm` (`LayerNorm(192)`):** Stabilizes inputs before each block.
    2. **`in_proj` (`Linear: 192 → 768`):** Splits into two branches: **`x_in` (`384`)** (the audio signal) and **`z` (`384`)** (a "gate" that later decides what to pass through).
    3. **Causal Depthwise `conv1d` (`k=4`) + `SiLU`:** Smooths `x_in` across 4 local frames (`~250 ms`).
    4. **`x_proj` + `dt_proj` (The "Selective" brain of Mamba!):** Looks at the current frame and dynamically decides 3 things:
       - **`delta` (Step size / Forget gate):** *"Is this frame important (like a crackle/wheeze)? If YES, write it strongly into memory! If it's silence/noise, ignore it and keep old memory!"*
       - **`B_ssm` (Input gate):** What information from this frame goes into the 16 memory slots.
       - **`C_ssm` (Output gate):** What information to read out of the 16 memory slots right now.
    5. **Recurrent State-Space Scan (`h_t = dA_t · h_{t-1} + dB_t · u_t`):** Updates the `16`-slot memory across all `79` steps in **linear time $O(T)$**! *(On GPU we run a mathematically identical parallel scan `_parallel_linear_scan_bdn`; on CPU we run a super-fast 79-step loop — exact match to `4.77e-7`!)*
    6. **Gating + `out_proj` (`Linear: 384 → 192`) + Residual Add:** Multiplies by `SiLU(z)`, projects back to `192`, and adds the original input (`residual + out`).
- **Why do the 4 layers alternate Forward / Backward (`L0=Fwd, L1=Bwd, L2=Fwd, L3=Bwd`)?**
  - A lung recording is **5 seconds already recorded** (we don't need causal word-by-word prediction like a chatbot!).
  - Alternating **Forward** (`0s → 5s`) and **Backward** (`5s → 0s`) lets every time step know **both what happened earlier in the breath AND what happens later** (e.g., matching inhale crackles with exhale wheezes) — while using **half the parameters and 2× the speed** of duplicating two full branches per layer!
- **What kind of info does Mamba learn?**
  - **Long-range breathing cycle patterns** across the entire 5-second recording: Is the wheeze persistent across the whole exhale (classic **COPD**)? Are fine crackles clustered at late inspiration (classic **Pneumonia**)? Is airflow smooth and rhythmic (**Healthy**)?
- **Why `d_model = 192, d_state = 16` instead of Run 16's `d_model = 256, d_state = 64, T = 997`?**
  - Run 16 took **`1,151 ms` on laptop CPU** (failed your `< 500 ms` target!). Shrinking `T: 997 → 79` and `d_state: 64 → 16` cut compute by **`>50×`** → **`34.0 ms` on CPU** while **beating Run 16 by `+6.4%` Macro-F1!**
- **Secret Design Bonus:** Every heavy projection (`in_proj`, `x_proj`, `dt_proj`, `out_proj`) is a clean `nn.Linear`, which let us swap them 1-for-1 into **`BitLinear` (`{-1, 0, +1}`)** in Stage 5B with zero architecture rewrite!

---

### Stage 4: `final_norm` + `MaskedMeanTopKPooling` (`384` Params)
- **What goes in:** `(32, 79, 192)` — `79` feature vectors across time.
- **What it does:** Collapses the `79` time steps into **1 single summary vector `(32, 192)`**:
  1. Computes how many frames are real audio (`valid_frames = ceil(valid_samples / 256)`), and **masks out** all zero-padded tail frames so silence never dilutes the features!
  2. Computes **`70% × MaskedMean + 30% × MaskedTop8`**:
     - **Mean (`70%`):** Captures continuous, sustained abnormalities across the whole breath (like **COPD wheezing** or **Healthy smooth breathing**).
     - **Top-8 Peak Frames (`30%`):** Captures brief, sudden, high-intensity bursts (like **Pneumonia crackles**, which might only happen for `0.3s` out of `5.0s`!).
- **What would go wrong if we used plain Mean Pooling only?** Brief Pneumonia crackles lasting `0.3s` would get averaged out by `4.7s` of normal breath and disappear!

---

### Stage 5: `emb_proj` (`49,920` Params) → Shared `256`-Dim Multimodal Embedding
- **What goes in:** `(32, 192)`.
- **What it does:** `Linear(192 → 256)` + `LayerNorm(256)` + `GELU` → **`(32, 256)`**.
- **Why `256` dimensions?** Section 5 of your FYP Proposal requires **all 3 branches** (Hassaan's Chest X-Ray, Furqan's Audio, Ahmed's Clinical Text) to output a **`256`-dimensional embedding** so the Multimodal Fusion module can align and combine them cleanly!

---

### Stage 6: The 3 Output Heads (`1` Deployable + `2` Training-Only)
1. **`classifier` (`Linear: 256 → 3`, `771` params) — KEPT AT DEPLOYMENT:**
   - Outputs 3 raw scores (**logits**): `[score_Healthy, score_COPD, score_Pneumonia]`.
   - Softmax turns those into probabilities summing to `100%`.
2. **`concept_head` (`Linear: 256 → 2`, `514` params) — TRAINING ONLY (DROPPED AT DEPLOYMENT!):**
   - On ICBHI clips (which have doctor crackle/wheeze tags), forces the `256`-dim embedding to also predict `[has_crackle, has_wheeze]`.
   - **Why?** Teaches the Student *clinically meaningful acoustic concepts* instead of random shortcuts!
3. **`kd_feat_proj` (`Linear: 256 → 768`, `197,376` params) — TRAINING ONLY (DROPPED AT DEPLOYMENT!):**
   - Maps Student's `256`-dim embedding up to `768`-dim so it can match the `Audio DASS` Teacher's `768`-dim embedding via Cosine Similarity during training!
   - **Dropped before saving the deployable model** (reducing params from `1,404,805` → `1,206,915` = `4.66 MB`).

---

## 4. How the Student Learns: The 4-Part Loss Function

At every training batch, the model computes **4 losses** and combines them:

$$\text{Total Loss} = \underbrace{0.50 \cdot \mathcal{L}_{\text{LogitAdj-CE}}}_{\text{True Doctor Labels}} \;+\; \underbrace{0.50 \cdot T^2 \cdot \mathcal{L}_{\text{KL}}}_{\text{Teacher Soft Knowledge}} \;+\; \underbrace{0.30 \cdot \mathcal{L}_{\text{CosFeat}}}_{\text{Teacher Feature Geometry}} \;+\; \underbrace{0.20 \cdot \mathcal{L}_{\text{Aux-BCE}}}_{\text{Crackle / Wheeze Tags}}$$

| Loss Term | Weight | What It Teaches in Plain English | What Goes Wrong Without It? |
| :--- | :---: | :--- | :--- |
| **1. Logit-Adjusted Cross-Entropy (`tau = 0.35`, `ls = 0.05`)** | `0.50` | Matches the true doctor label while adding a mathematical offset (`0.35 * log(class_prior)`) during training so rare **Pneumonia** (`9%` of patients) isn't crushed by common **COPD** (`55%`). | Model predicts majority COPD too often and misses rare Pneumonia cases! |
| **2. Soft-Target KL Distillation (`T = 3.0`)** | `0.50` | Teaches Student to match the `Audio DASS` Teacher's **soft probabilities** (softened by temperature `T=3.0` so small secondary probabilities like *"20% Pneumonia"* remain visible). | Student has to learn only from hard `0/1` labels on `113` training patients and overfits! |
| **3. Cosine Feature Alignment (`CosFeat`)** | `0.30` | Forces Student's projected `256→768` internal representation to point in the same direction as the Teacher's rich `768`-dim AudioSet-pretrained lung vector. | Student only mimics final 3 numbers instead of inheriting the Teacher's rich acoustic feature space. |
| **4. Auxiliary Crackle/Wheeze BCE (`Aux`)** | `0.20` | On ICBHI clips (masked to `0` for KAUH/BRACETS), rewards predicting crackles & wheezes correctly. | Loses direct clinical grounding in adventitious lung sounds. |

---

## 5. Complete Hyperparameters & Architecture Parameters Reference Table

| Parameter | Exact Value | Plain-English Meaning | Why We Chose This Value (and What Happens If Changed) |
| :--- | :---: | :--- | :--- |
| **`BATCH_SIZE`** | `32` | `32` audio clips (`5s` each) processed in parallel per gradient step | Fits in `< 1.5 GB` GPU VRAM, fast on T4, smooth gradient estimates. Too small (`4`) = noisy; too large (`128`) = poor generalization on small data. |
| **`TOTAL_EPOCHS`** | `35` | Full passes over the training set per fold | Student is initialized from scratch (guided by Teacher), so it needs `~20–31` epochs to converge cleanly (best epochs landed at `21, 22, 26, 27, 31`). |
| **`LEARNING_RATE`** | `1e-3 → 1e-5` | Optimizer step size (Cosine Annealing decay) | `1e-3` lets `AdamW` learn fast early; cosine decay to `1e-5` settles cleanly into a flat minimum without oscillating late in training. |
| **`WEIGHT_DECAY`** | `0.03` | L2 penalty on matrix weights (excluded on bias, norm, `A_log`, `D`) | Prevents overfitting on `~114` training patients without shrinking SSM decay parameters `A_log` & `D` (which must stay free!). |
| **`GRAD_CLIP`** | `1.0` | Caps gradient norm at `1.0` | Essential for Mamba / recurrent state-space scans to prevent occasional gradient spikes. |
| **`DROPOUT`** | `0.3` (head), `0.1` (blocks) | Randomly turns off neurons during training | Regularizes the `256`-dim embedding so the classifier doesn't memorize single training patients. |
| **`LABEL_SMOOTHING`** | `0.05` | Softens hard `1.0` target to `0.95` | Prevents overconfident logits (improves calibration and AUROC). |
| **`LOGIT_ADJ_TAU`** | `0.35` | Strength of class-imbalance prior shift | Balanced sweet spot: `0.0` misses Pneumonia; `0.6+` caused too many false-positive Pneumonias in earlier tests. |
| **`KD_ALPHA` / `KD_TEMP`** | `0.50` / `3.0` | Balance of CE vs KL & softness temperature | `50/50` balances real labels + Teacher wisdom; `T=3.0` is the classic Hinton KD temperature that exposes inter-class similarity. |
| **`WARMUP_EPOCHS`** | `10` | Earliest epoch allowed to save "Best Checkpoint" | Prevents saving a lucky noisy Epoch 1–5 checkpoint before the Student has properly learned all 3 classes. |
| **Best Checkpoint Rule** | `0.5*Val_AUROC + 0.5*Val_MacroF1` | How we choose the winning epoch on Validation | Pure Accuracy cheats by predicting COPD everywhere; combining **AUROC** (ranking quality) + **Macro-F1** (all 3 classes equally weighted) picks balanced models! |
| **Numerical Precision** | Pure `float32` | No FP16 autocast during training | Earlier on Colab T4, FP16 `autocast` caused `NaN` loss inside SSM scans; pure `float32` is 100% stable and fast (`~90s/ep`). |
| **`d_model` / `expand` / `d_state` / `n_layers`** | `192` / `2` / `16` / `4` | Width, inner expansion (`384`), SSM memory size, depth | Hits the exact sweet spot: **`1.21M` params (`4.66 MB` FP32 → `0.438 MB` ternary)** and **`34.0 ms` CPU**, while staying within `-1.46%` F1 of the `29.5M` Teacher! |

---

## 6. How Patient-Level Evaluation Works (No Chunk Cheating!)

A real patient doesn't have just 1 chunk — they might have `3` chest locations × `4` chunks = `12` chunks!
So during Validation and Testing, we NEVER evaluate chunks individually — we use **Hierarchical Patient Aggregation**:
1. **Chunk → Channel:** Average logits of all chunks from the same stethoscope channel.
2. **Channel → Recording:** Average across channels of the same recording.
3. **Recording → Patient:** Average across all recordings of that patient → **1 single probability vector `[P(Healthy), P(COPD), P(Pneumonia)]` per patient!**
4. **Final Prediction:** Standard **Argmax** (pick the highest probability class) — and we also tested validation-only Pneumonia threshold calibration (`tau* ∈ [0.10, 0.45]`), confirming **standard Argmax beat Calibration (`0.6570` vs `0.6343` F1)** because Logit Adjustment already balanced the model!

### Verified 5-Fold FP32 Student Results (`190/190` Unseen Patients, `0` Overlap)

| Metric | `Audio DASS` Teacher (`112.71 MB`) | **FP32 Student Mamba (`4.66 MB`)** | Retention / Gain |
| :--- | :---: | :---: | :---: |
| **Deployable Size** | `112.71 MB` (`29.5M` params) | **`4.66 MB` (`1.21M` params)** | **`24.2×` smaller** |
| **CPU Latency (5s chunk)** | `>1,500 ms` | **`34.0 ms`** | **`>44×` faster** |
| **Pooled Accuracy (`190` pts)** | `77.37%` (`147/190`) | **`75.26%` (`143/190`)** | `-2.11%` |
| **Pooled Macro-F1** | `0.6716` | **`0.6570`** | **`-1.46%`** *(beats `<= 5%` target!)* |
| **Pooled AUROC** | `0.8680` | **`0.8492`** | `-1.88%` |
| **Argmax Pneumonia Recall (`17` pts)** | `47.1%` (`8/17`) | **`52.9%` (`9/17`)** | **`+5.8%` HIGHER!** |
| **Patient-Level ICBHI Screening Score** *(Healthy vs. Diseased, `96` ICBHI pts)* | `88.24%` | **`83.19%`** | Secondary screening metric *(distinct from 4-class cycle-level scores)* |
| **KAUH Hospital Macro-F1** | `0.3885` | **`0.5380`** | **`+14.95%` HIGHER!** |

---

## 7. 60-Second Defense Script (How to Explain This Out Loud!)

> *"In our 32-bit Student pipeline (`stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb`), we load batches of 32 clean 5-second, 4 kHz stethoscope recordings using a patient-capped balanced sampler and strict 5-fold patient-disjoint cross-validation. First, a zero-parameter GPU Log-Mel frontend converts each 20,000-sample waveform into a 64-by-157 float32 Log-Mel frequency table strictly inside the 50 to 2,000 Hz lung band — avoiding the high cost and Rayleigh defects of 16 kHz SincNet. Next, a two-layer 1D CNN stem with per-clip GroupNorm extracts local crackle and wheeze patterns and compresses the sequence to 79 steps. Four alternating forward-and-backward Selective State-Space Mamba blocks (`d_model=192`, `d_state=16`) then model long-range inhale-to-exhale breath patterns in linear time. Masked Mean-plus-Top-8 pooling summarizes the breath while ignoring zero-padded silence and projects it into our shared 256-dimensional multimodal embedding. To overcome our small 17-patient Pneumonia sample without deploying a massive model, we train this 1.21-million-parameter Student using clean-teacher Knowledge Distillation (50% Logit-Adjusted Cross-Entropy + 50% KL-Divergence + Cosine Feature Alignment + auxiliary Crackle/Wheeze supervision) from our fold-matched 29.5M Audio DASS Teacher — with zero patient leakage. At deployment, the Teacher and auxiliary heads are removed, leaving a 4.66 MB model running in 34 milliseconds on CPU that retains 98.5% of the Teacher's Macro-F1 (0.6570) and catches one more Pneumonia patient than the Teacher (9 vs 8 of 17)."*
