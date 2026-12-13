# 1. Pipeline Components and Internal Structure (Explained From Scratch)

> **Who this guide is for:** Someone seeing our audio lung-disease pipeline for the very first time. No AI or signal-processing background is assumed. Every block is explained in plain English: **what it does, what goes in and out, WHY we used it, and what goes wrong without it.**

---

## 1. The Big Picture: What Are We Building?

We are building the **Audio Branch** of a rural-clinic diagnostic AI system. A health worker records a **5-second stethoscope lung sound** on a normal, cheap **CPU-only laptop (no GPU, no internet)**, and our AI outputs:
1. A **256-number summary vector (embedding)** to combine with our teammates' Chest X-Ray and Clinical Text branches.
2. A **3-class diagnosis**: **Healthy**, **COPD** (chronic obstructive lung disease), or **Pneumonia**.

Because it must run on a cheap offline clinic laptop, our final model must be:
- **Tiny on disk:** `< 1 MB` (`0.438 MB` achieved — smaller than one phone photo!).
- **Fast on CPU:** `< 500 ms` (`47.7 ms` achieved — under 1/20th of a second!).
- **Clinically reliable across different hospitals and stethoscopes.**

---

## 2. Two-Stage Training vs. Deployment View

Before looking inside the model, understand one key idea: **we use a big "Teacher" model ONLY during training, and delete it forever before deployment.**

- **During Training (on cloud GPU):** A large pretrained Teacher (`Audio DASS-Small`, `29.5M` params, `112.7 MB`) helps train our tiny Student (`CompactStudentMamba`, `1.21M` params).
- **At Deployment (in the rural clinic):** The Teacher is **100% deleted**. Only our tiny **`0.438 MB` 1.58-Bit Ternary Student** runs on the laptop CPU.

---

## 3. Complete Visual Blueprint of `CompactStudentMamba`

Here is the exact journey of one **5-second lung audio clip** (`20,000` numbers at `4,000 Hz`) inside our deployed model:

```text
Raw 5s Lung Audio: (Batch, 1, 20000)   [Float32 numbers @ 4,000 Hz]
        │
        ▼  COMPONENT 1: StudentLogMelFrontend (0 learnable params — pure math)
           Converts raw sound wave into a 64-frequency × 157-time table (50–2,000 Hz)
           Output Shape: (Batch, 64, 157)
        │
        ▼  COMPONENT 2: 2-Layer Conv1d + GroupNorm Stem (148,224 params)
           Reads local 3-frame acoustic patterns (crackles & wheezes) & halves length
           Output Shape: (Batch, 79, 192)
        │
        ▼  COMPONENT 3: 4× Alternating Bidirectional Mamba Blocks (1,007,616 params)
           Tracks long-range breath cycles (Forward -> Backward -> Forward -> Backward)
           Output Shape: (Batch, 79, 192)
        │
        ▼  COMPONENT 4: LayerNorm + MaskedMeanTopKPooling (384 params)
           Ignores silent padding; blends 70% average breath + 30% top-8 peak bursts
           Output Shape: (Batch, 192)
        │
        ▼  COMPONENT 5: Multimodal Embedding Projection (49,920 params)
           Linear(192 -> 256) + LayerNorm + GELU
           Output Shape: (Batch, 256)  <== SHARED 256-D VECTOR FOR MULTIMODAL FUSION
        │
        ├──► COMPONENT 6A: Classifier Head (771 params) [KEPT AT DEPLOYMENT]
        │    Linear(256 -> 3) -> Softmax -> [P(Healthy), P(COPD), P(Pneumonia)]
        │
        ├──► COMPONENT 6B: Crackle/Wheeze Concept Head (514 params) [TRAIN ONLY - DROPPED]
        │
        └──► COMPONENT 6C: Teacher Feature Adapter (197,376 params) [TRAIN ONLY - DROPPED]
```

**Total Deployable Parameters:** `1,206,915` (`4.66 MB` in 32-bit FP32 $\rightarrow$ **`0.438 MB`** in 1.58-bit packed ternary!).

---

## 4. Deep Dive Into Every Component (How It Works + WHY We Use It)

### Component 1: `StudentLogMelFrontend` (`0` Parameters)
- **How it works:**
  1. Slides a `64 ms` window (`n_fft = 256`) across the 5-second clip every `32 ms` (`hop_length = 128`), creating `157` time slices.
  2. Measures sound loudness across **`64` Slaney Mel frequency bands** strictly between **`50 Hz` and `2,000 Hz`**.
  3. Takes the logarithm (`10 * log10`) so soft Pneumonia crackles aren't drowned out by loud normal breaths, then normalizes each clip (`(x - mean) / std`).
  4. Think of the output `(64, 157)` like **musical sheet music**: rows = pitch (`50–2,000 Hz`), columns = time (`0–5s`), numbers = loudness.
- **WHY we use it:**
  - `99.95%+` of human lung sound energy lives below `2,000 Hz`. Locking all `64` bins into `50–2,000 Hz` wastes **0 bins**.
  - The **Slaney** scale is **100% strictly linear below `1,000 Hz`** (`38` evenly spaced bins at `25 Hz` resolution), so low-frequency lung sounds are **never distorted**.
  - It uses `< 1 MMAC` of math — super fast on a cheap CPU.
- **What went wrong previously without it:** Earlier we fed `16 kHz` raw audio into learnable `SincNet` filters. That wasted `75%` of bandwidth on empty frequencies above `2,000 Hz`, violated FIR frequency-resolution physics, failed ONNX export, and slowed CPU speed to `1,151 ms`!

---

### Component 2: `2-Layer Conv1d + GroupNorm Stem` (`148,224` Parameters)
- **Internal Structure:**
  - Layer 1: `Conv1d(64 → 192, kernel=3, stride=1)` $\rightarrow$ `GroupNorm(8 groups, 192)` $\rightarrow$ `GELU`
  - Layer 2: `Conv1d(192 → 192, kernel=3, stride=2)` $\rightarrow$ `GroupNorm(8 groups, 192)` $\rightarrow$ `GELU`
- **How it works:** Each `kernel=3` filter looks at 3 neighboring time steps across **all 64 frequencies simultaneously** (`~160–224 ms` total window across both layers), then `stride=2` halves the time length from `157` down to **`79` steps**.
- **WHY we use it:**
  1. **Detects local lung sound building blocks:** Short vertical bursts = **crackles** (fluid in Pneumonia); smooth horizontal pitch lines = **wheezes** (narrowed airways in COPD).
  2. **2× faster CPU speed:** Cutting `157 → 79` steps cuts the downstream Mamba workload in half.
  3. **Why `GroupNorm` instead of `BatchNorm`?** `BatchNorm` mixes statistics across a batch of different hospitals and breaks when a new hospital's stethoscope sounds slightly different (this caused pretrained `OPERA-CE` CNN to collapse to `0.47` Macro-F1!). **`GroupNorm` normalizes each single recording by itself**, so batch composition across hospitals cannot shift it (other hospital differences remain).

---

### Component 3: `4× Alternating Bidirectional CompactMambaBlocks` (`1,007,616` Parameters)
- **What is Mamba (Selective State-Space Model) in simple words?**
  - Imagine listening to a 5-second breath from start to finish while keeping a compact **16-slot memory notebook** (`d_state = 16`) for every feature channel (`d_inner = 384`).
  - Inside each block:
    1. `LayerNorm(192)` stabilizes the input.
    2. `in_proj` (`Linear 192 → 768`) splits the signal into a main path (`x`, 384) and a gate (`z`, 384).
    3. A short depthwise `Conv1d(k=4)` + `SiLU` blends 4 adjacent frames.
    4. **`x_proj` & `dt_proj` (The "Selective" brain):** For every single time step, it decides: *"Is this frame an important crackle/wheeze? Write it strongly into memory! Is it just background silence? Forget it and preserve earlier memory!"*
    5. **Linear State-Space Scan (`h_t = dA_t · h_{t-1} + dB_t · u_t`):** Updates the memory across all `79` steps in **linear $O(T)$ time**.
    6. Multiplies by `SiLU(z)`, projects back (`out_proj: 384 → 192`), and adds a residual skip connection.
- **Why Alternating Directions (`Fwd → Bwd → Fwd → Bwd`)?**
  - Because the full 5-second clip is already recorded, Layer 0 reads `0s → 5s`, Layer 1 reads `5s → 0s`, Layer 2 reads `0s → 5s`, Layer 3 reads `5s → 0s`.
  - Every moment knows **both what happened earlier (inhale) and what happens later (exhale)** — at **half the size and 2× the speed** of running two separate bidirectional branches in every layer!
- **Why Mamba is ideal for 1.58-bit compression:** Every heavy matrix inside our `CompactMambaBlock` (`in_proj`, `x_proj`, `dt_proj`, `out_proj`) is a clean `nn.Linear` layer, so `93.7%` of model weights swap directly into **`BitLinear` (`{-1, 0, +1}`)** during quantization!

---

### Component 4: `MaskedMeanTopKPooling` (`384` Parameters)
- **How it works:** Collapses `79` time steps `(Batch, 79, 192)` into **1 vector `(Batch, 192)`** using:
  $$\text{Pooled} = 0.70 \times \text{MaskedMean} + 0.30 \times \text{MaskedTop8}$$
  using `valid_samples` to mask out any zero-padded silent tail.
- **WHY we use it:**
  - **70% Mean** captures continuous whole-breath patterns (smooth Healthy breathing or long COPD wheezes).
  - **30% Top-8 Peaks** captures brief, localized bursts (Pneumonia crackles may only last `0.3s` out of `5.0s`!).
- **What goes wrong with plain Mean Pooling?** A `0.3s` Pneumonia crackle gets averaged out by `4.7s` of normal air and disappears; and without masking, zero-padded tails dilute short clips!

---

### Component 5 & 6: `256-D Embedding Projection` + `Heads`
- **`emb_proj` (`Linear 192 → 256` + `LayerNorm` + `GELU`):** Outputs the exact **256-dimensional vector** required by our FYP Multimodal Fusion contract (matching Hassaan's X-Ray branch and Ahmed's Clinical Text branch).
- **`classifier` (`Linear 256 → 3`):** Kept at deployment; outputs `[Healthy, COPD, Pneumonia]` probabilities.
- **Training-Only Auxiliary Heads (Deleted before deployment!):**
  - `concept_head` (`256 → 2`): Trains the model to also recognize clinical **Crackles** and **Wheezes** on ICBHI recordings so it learns real medical features instead of dataset shortcuts.
  - `kd_feat_proj` (`256 → 768`): Matches our Student's `256`-d vector against the `Audio DASS` Teacher's `768`-d vector during Knowledge Distillation.

---

### Component 7 (Training Only): `Knowledge Distillation + 1.58-Bit Ternary QAT`
- **Knowledge Distillation (Stage 5A):** A frozen fold-matched `Audio DASS` Teacher guides the Student with soft probabilities (`50% KL`) + `768`-d feature alignment (`30% CosFeat`) + Logit-Adjusted Cross-Entropy (`50%`, preventing rare Pneumonia from being drowned out by COPD) + Crackle/Wheeze tags (`20%`).
- **Gradual 1.58-Bit QAT (Stage 5B-2):** Forces `93.7%` of weights (`1,130,496` params) into **`{-1, 0, +1}`** (using Straight-Through Estimator + 4-epoch gradual warmup) while still guided by the Teacher, then packs `4` ternary weights per byte into a real **`0.438 MB`** file!

---

## 5. How Patient-Level Inference Works (No Chunk Cheating)
A real patient has multiple recordings and chunks. We never diagnose from one random chunk:
1. Run all chunks of a patient through `CompactStudentMamba`.
2. Average logits hierarchically: **Chunks $\rightarrow$ Channel $\rightarrow$ Recording $\rightarrow$ Patient**.
3. Apply Softmax and take **Argmax** to produce one final diagnosis per patient.

---

## 6. 30-Second Summary to Explain Out Loud
> *"Our deployed audio model (`CompactStudentMamba`) takes a 5-second, 4 kHz lung recording and converts it into a 64×157 Slaney Log-Mel table strictly inside the 50–2,000 Hz lung band. A 2-layer GroupNorm Conv1d stem extracts local crackles and wheezes while cutting sequence length to 79 steps and preventing hospital BatchNorm drift. Four alternating Forward/Backward Mamba blocks model full breathing cycles in linear time. Masked Mean+Top-8 pooling captures both continuous wheezes and brief crackles while ignoring padded silence, projecting into our shared 256-dim multimodal embedding and 3-class classifier. Trained via fold-matched Knowledge Distillation and 1.58-bit QAT, the final packed model is just 0.438 MB and runs in 47.7 ms on a normal laptop CPU."*
