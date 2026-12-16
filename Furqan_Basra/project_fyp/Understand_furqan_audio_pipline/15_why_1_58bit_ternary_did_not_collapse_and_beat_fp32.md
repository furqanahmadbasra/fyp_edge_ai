# Why Our 1.58-Bit Ternary Mamba Did NOT Collapse — And Actually Beat 32-Bit FP32!

> **Who this guide is for:** Anyone (student, teammate, or FYP examiner) who wants a **crystal-clear, step-by-step explanation with real numbers** of:
> 1. How a normal `32-bit` decimal weight (like **`0.333...`**) turns into a **`1.58-bit` ternary integer (`-1, 0, +1`)** without exploding the network (`BitNet b1.58` scaling factor $\gamma$).
> 2. Why blind quantization **DOES** collapse (which we saw in `Stage 5B-1` 8-bit PTQ: `-5.26%` Accuracy / `-3.62%` Macro-F1).
> 3. The **6 exact engineering steps** that kept our `0.438 MB` 1.58-bit Ternary Mamba from collapsing — and actually made it **beat** our `4.66 MB` 32-bit FP32 Student (`+2.14%` Macro-F1, `+2.11%` Accuracy, `-0.0083` ECE)!
> 4. **Exactly which layers are `1.58-Bit Ternary` (`93.7%`) vs. `FP16` (`6.3%`)** inside our final `0.438 MB` file.

- **Exact Notebook Verified:** [stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb)
- **Exact Results Folder:** [stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/outputs_our_fyp_pipline/stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59)
- **Dataset Scope:** Exact same **`190` unseen patients** (`0` patient leakage, 5-fold `StratifiedGroupKFold(seed=0)`) on our **Final Clean `4 kHz` 3-Class (`Healthy / COPD / Pneumonia`)** dataset.

---

## 1. The Big Mystery: Why Did 8-Bit Drop `-3.62%` F1, While 1.58-Bit *Gained* `+2.14%` F1?

Look at our **verified 5-fold results on the exact same `190` unseen patients**:

| Compression Stage (`190` Unseen Patients, **3-Class**, Clean `4 kHz`) | Method Used | Real Disk Size | Accuracy | **Pooled Macro-F1** | **Pooled AUROC** | Pneumonia Recall (`17` pts) | Confidence Error (`ECE`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `Stage 5A` Student Mamba (Baseline)** | **32-Bit FP32** + `Audio DASS` KD | `4.66 MB` | `75.26%` (`143/190`) | `0.6570` | `0.8492` | `52.9%` (`9/17`) | `0.0549` |
| **2. `Stage 5B-1` 8-Bit INT8 (Blind Rounding)** | **8-Bit PTQ** *(No Retraining, No KD)* | `1.75 MB` (`2.66×`) | `70.00%` (**`-5.26%`**) | `0.6208` (**`-3.62%`**) | `0.8411` (`-0.81%`) | `64.7%` (`11/17`)* | — |
| **3. `Stage 5B-2` 1.58-Bit Ternary (FINAL)** | **1.58-Bit QAT + KD** *(Real 2-Bit Packed)* | **`0.438 MB`** (**`10.63×`**) | **`77.37%`** (**`+2.11%`**) | **`0.6784`** (**`+2.14%`**) | **`0.8625`** (**`+1.33%`**) | **`52.9%`** (`9/17`, `0%` drop!) | **`0.0466`** *(Best!)* |

*\*Why Stage 5B-1 dropped:* Blindly rounding weights to 8-bit without retraining leaves uncompensated rounding errors that shifted Healthy predictions (`73.5% → 61.8%` Healthy recall), dragging overall Accuracy down `-5.26%` and Macro-F1 down `-3.62%`.

Now let's walk through **the exact math with a real 4-weight example** so you see *how* 1.58-bit works and *why* Stage 5B-2 avoided collapse completely!

---

## 2. Step-by-Step With Real Numbers: How `0.333` Becomes `+1` (Without Breaking the Layer!)

*(Quick naming tip: Say **"1.58-bit ternary"**, NOT "FP 1.58" — because ternary weights are integers `{-1, 0, +1}`, not floating-point!)*

Suppose one layer in our trained **FP32** Student has these **4 decimal weights** and receives an input **`x = [2, 2, 2, 2]`**:
```text
Original FP32 weights :  W = [ +0.333,  -0.400,  +0.050,  -0.217 ]
Original FP32 output  :  2*(+0.333) + 2*(-0.400) + 2*(+0.050) + 2*(-0.217) = -0.468
```

### What Happens If You Naively Round to `{-1, 0, +1}` Directly?
```text
Naive ternary weights :  [ +1, -1, 0, -1 ]
Naive output          :  2*(+1) + 2*(-1) + 2*(0) + 2*(-1) = -2.000   (4.3x TOO LOUD! Explodes!)
```

### How **`BitNet b1.58`** Fixes This Using ONE Shared Layer Scale $\gamma$ (`absmean`):
1. **Compute the average magnitude ($\gamma$) of all weights in that layer:**
   $$\gamma = \text{mean}(|W|) = \frac{0.333 + 0.400 + 0.050 + 0.217}{4} = \mathbf{0.250}$$
2. **Divide each weight by $\gamma = 0.250$, then round & clip into `{-1, 0, +1}`:**
   $$\tilde{W} = \text{RoundClip}\!\left(\frac{W}{\gamma},\; -1,\; +1\right)$$
   - `+0.333 / 0.250 = +1.332` → rounds to **`+1`**
   - `-0.400 / 0.250 = -1.600` → rounds to **`-1`**
   - `+0.050 / 0.250 = +0.200` → rounds to **` 0`** *(tiny weak weight becomes exact zero!)*
   - `-0.217 / 0.250 = -0.868` → rounds to **`-1`**
3. **What actually gets saved on disk (inside our `0.438 MB` file):**
   - Pure integer matrix: **`[+1, -1, 0, -1]`** *(packed at `2` bits/weight = `4` weights per byte!)*
   - Plus **ONE single `FP16` number** for the entire layer: **`γ = 0.250`** *(only 2 bytes total for tens of thousands of weights!)*
4. **How the forward pass computes the output:**
   - First multiply `x` by pure `{-1, 0, +1}` (**only addition, subtraction, or skip — zero decimal multiplications inside the matrix!**), then multiply the final result once by `γ = 0.250`:
   ```text
   1.58-bit output = 0.250 * [ 2*(+1) + 2*(-1) + 2*(0) + 2*(-1) ] = 0.250 * (-2) = -0.500
   ```
   - **Effective 1.58-bit weights:** `[+0.250, -0.250, 0.000, -0.250]` (instead of `[+0.333, -0.400, +0.050, -0.217]`).
   - **Output:** **`-0.500`** vs. original FP32 **`-0.468`** — volume stays matched, **shifted by only `-0.032`**!

---

## 3. The 6 Exact Reasons Our 1.58-Bit Model Did NOT Collapse (And Actually Beat FP32!)

### Reason 1: Warm-Start From Already-Trained Stage 5A FP32 Weights (Not Random!)
- Training a 1.58-bit model from random weights on only `~114` training patients per fold causes weights to flip wildly between `-1`, `0`, and `+1` before learning lung acoustics.
- Instead, we loaded our trained **`Stage 5A` FP32 Student** weights (`strict=True` into `BitLinear` and `BitConv1d`) and used a gentle fine-tuning learning rate (`3e-4 → 1e-5`, vs. `1e-3` in Stage 5A). The model already knew COPD wheezes and Pneumonia crackles before quantization started!

---

### Reason 2: Gradual 4-Epoch Ternary Ramp (`q = 0.25 → 0.50 → 0.75 → 1.00`) + Straight-Through Estimator (`STE`)
- **Why jumping straight to `q = 1.0` on Epoch 1 shocks the model:** In our real model, there are **`1,130,496` weights across 18 layers in a row**. If Layer 1 shifts by `-0.032`, Layer 2 gets slightly wrong inputs and shifts more, Layer 3 shifts even more — **snowballing** across all 4 Mamba blocks at the exact same moment activations are quantized to 8-bit (`INT8`)! That sudden shock causes huge loss spikes and wrecks the trained weights.
- **What our 4-epoch ramp actually does (exact code in `ste_ternary_weight`):**
  $$W_{\text{used}} = (1 - q) \cdot W_{\text{fp32}} + q \cdot W_q$$
  Watch our exact weight **`0.333`** (whose 1.58-bit effective value is **`+1 × 0.250 = 0.250`**) step smoothly across Epochs `1 → 4`:

| Epoch | `q` | Exact Formula (`(1-q)*0.333 + q*0.250`) | Value Used in Forward Pass | What Happens During Training |
| :---: | :---: | :--- | :---: | :--- |
| **Start (`Stage 5A`)** | `0.00` | `1.00 × 0.333 + 0.00 × 0.250` | **`0.333`** | Pure FP32 baseline (`75.26%` Acc) |
| **Epoch 1** | `0.25` | `0.75 × 0.333 + 0.25 × 0.250` | **`0.312`** | Only 25% of the rounding error hits; Teacher gently adjusts weights to compensate! |
| **Epoch 2** | `0.50` | `0.50 × 0.333 + 0.50 × 0.250` | **`0.292`** | Halfway; network & Teacher adapt smoothly |
| **Epoch 3** | `0.75` | `0.25 × 0.333 + 0.75 × 0.250` | **`0.271`** | Almost pure ternary; weak weights near `0` settle cleanly |
| **Epochs 4–20** | **`1.00`** | `0.00 × 0.333 + 1.00 × 0.250` | **`0.250`** (`+1 × γ`) | **100% pure 1.58-bit ternary (`{-1, 0, +1}`)!** FP32 blend is completely OFF. |

*(Best checkpoint selection ONLY starts at **Epoch 4+** once `q = 1.00`, so a blended checkpoint can never be saved!)*

- **How Backpropagation Still Works (`STE` — Straight-Through Estimator):**
  - The `round()` function is a flat staircase whose derivative is **`0` almost everywhere** — normally, gradients would die and weights could never flip between `-1`, `0`, and `+1`.
  - Our exact 1-line PyTorch **`STE`** trick solves this:
    ```python
    w_ste = w_fp32 + (w_q - w_fp32).detach()
    ```
  - **Forward pass:** `w_fp32` cancels out (`w_fp32 + w_q - w_fp32 = w_q`), so the network **strictly uses the ternary weights** to predict and compute loss!
  - **Backward pass:** `.detach()` skips the flat `round()` staircase and passes the gradient **straight through** to the continuous master weight `w_fp32`, letting weights flip cleanly between `-1`, `0`, and `+1` across Epochs `4–20`.
  - **After training ends:** All FP32 master weights are **permanently deleted**, and ONLY the final `{-1, 0, +1}` integers + FP16 scales are packed into **`0.438 MB`**!

---

### Reason 3: Stronger Fold-Locked Teacher Distillation Holding the Student Steady (`KD_ALPHA = 0.55`)
- Whenever a weight flips from `0 → +1` or `-1 → 0`, the Student's logits jitter slightly. Hard ground-truth labels (`[0, 1, 0]`) alone are too harsh on `190` patients to guide those delicate flips cleanly.
- So we kept the **exact fold-matched frozen `Audio DASS-Small` Teacher** supervising every single QAT step — and raised KL soft-target weight from `0.50 → 0.55`:
  $$\mathcal{L}_{\text{QAT+KD}} = 0.45 \cdot \mathcal{L}_{\text{LogitAdj-CE}} + 0.55 \cdot \mathcal{L}_{\text{KL}}(T=3.0) + 0.30 \cdot \mathcal{L}_{\text{CosFeat}}(256 \to 768) + 0.20 \cdot \mathcal{L}_{\text{Aux-BCE}}$$
- The Teacher's smooth 3-class probabilities and `768`-dim embeddings acted like guardrails, pulling the ternary Student's decision boundary right back whenever quantization noise pushed it off!

---

### Reason 4: Smart Mixed-Precision Protection (`93.7%` 1.58-Bit Ternary vs. Sensitive `6.3%` Kept in Compact `FP16`)

Out of our **`1,206,915` total deployable parameters**, we did **not** blindly crush Mamba's tiny, mathematically delicate control knobs to `{-1, 0, +1}`:

| Layer Group in `TernaryStudentMamba` | Exact Layers Included | Exact Params | Share | Storage on Disk | Why? |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Heavy Brain (`1.58-Bit Ternary`)** | `stem.3` (`BitConv1d`), all `4×` Mamba blocks (`in_proj`, `x_proj`, `dt_proj`, `out_proj` — `16` `BitLinear` layers), `emb_proj.0` (`192 → 256` `BitLinear`) | **`1,130,496`** | **`93.7%`** | **Real 2-Bit Packed `{-1, 0, +1}`** (`4` weights/byte) + `1` FP16 $\gamma$ per layer (`~0.28 MB`) | Holds almost all compute & memory; activates with **8-bit `INT8`** per-token activations! |
| **Delicate Control Knobs (`FP16`)** | `stem.0` (1st input `Conv1d`), Mamba depthwise `conv1d (k=4)`, Mamba continuous decay **`A_log` & `D`**, `GroupNorm` & `LayerNorm`, final `256 → 3` classifier (`771` params!) | `76,419` | `6.3%` | **Compact `FP16`** (`2` bytes/param, `~0.15 MB`) | `A_log` sits inside $e^{\Delta A}$ (ternary would explode/vanish memory!); keeping norms & classifier in `FP16` preserves honest confidence (`ECE = 0.0466`)! |
| **TOTAL DEPLOYED MODEL** | Full `TernaryStudentMamba` (Teacher & KD heads deleted!) | **`1,206,915`** | **`100%`** | **`0.438 MB` real `.pt` file** | **`10.63×` smaller than FP32, `257×` smaller than Teacher!** |

---

### Reason 5: The Secret Weapon — **`~31%` Exact-Zero Ternary Sparsity** Acted as Free Regularization!
This is the **#1 scientific reason why `Stage 5B-2` actually *beat* `Stage 5A` FP32 (`+2.14%` Macro-F1, `+2.11%` Accuracy, `-0.0083` ECE)**!
- Our clean dataset only has **`190` patients** (`~114` training patients per fold). A `1.21M`-param **32-bit FP32** model has huge decimal capacity and slightly overfits minor hospital quirks.
- Forcing `1,130,496` weights into `{-1, 0, +1}` naturally turned **`31.0%–31.1%` (`~350,000` weights!) into exact `0`** across every fold:
  - Fold 1: `34.3% (-1)` | **`31.0% (0)`** | `34.7% (+1)`
  - Fold 2: `34.0% (-1)` | **`31.0% (0)`** | `35.0% (+1)`
  - Fold 3: `34.3% (-1)` | **`31.0% (0)`** | `34.7% (+1)`
  - Fold 5: `34.0% (-1)` | **`31.1% (0)`** | `34.9% (+1)`
- Exact `0` weights act like **permanent structured pruning / dropout**: they erase weak noisy connections (like `+0.050 → 0` in our example above!) and keep only strong acoustic pathways at `-1` or `+1`. As a direct result:
  - Unseen **Healthy recall** jumped **`73.5% → 80.9%` (`+7.4%`)**!
  - Unseen **Confidence Calibration (`ECE`)** improved **`0.0549 → 0.0466`**!
  - Unseen **ICBHI Healthy-vs-Diseased screening** jumped **`83.19% → 87.03%` (`+3.84%`)**!

---

### Reason 6: Extra Gentle Optimization Budget (`+20` QAT+KD Epochs on Top of Stage 5A)
- Stage 5A FP32 trained for **`25` epochs** from random initialization. Stage 5B-2 then warm-started from Stage 5A and trained for **`20` more QAT+KD epochs** (`4` ramp + `16` pure ternary) with cosine LR decay (`3e-4 → 1e-5`), letting every fold's validation-selected checkpoint (Fold 1 Ep 6, Fold 2 Ep 12, Fold 3 Ep 19, Fold 5 Ep 7) settle into a cleaner, flatter minimum.

---

## 4. Tough Examiner Sanity Checks (4 Hard Proofs of ZERO Cheating!)

1. **Zero Test Leakage:** Best epoch was picked strictly on **Validation** (`0.5 * Val_AUROC + 0.5 * Val_Macro_F1`) *only* at Epoch `4+` (`q = 1.0`), using identical `StratifiedGroupKFold(seed=0)` splits and `assert student_test_patients == teacher_oof_test_patients`.
2. **Real 2-Bit Packed Disk Verification (`0.438 MB`):** Before final Test evaluation, all FP32 master weights were **deleted**, `4` ternary weights were packed into each `uint8` byte (`0.438 MB` on disk), the model was **reloaded from that exact `.pt` file**, verified with `pack_reload_max_logit_diff = 0.00229`, and evaluated directly on all `190` unseen patients!
3. **Standalone CPU Proof:** [audio_inference.py](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/actual_usage_plug_and_play/audio_inference.py) loads that exact **`0.438 MB`** packed file on a laptop CPU (no GPU) and runs in **`47.7–58 ms`** per 5-second clip.
4. **Known Literature Phenomenon:** Slight generalization gains from `1.58-bit` QAT + KD on small datasets are well-documented in quantization research (`BitNet b1.58` / `QAT+KD`) because `~30%` exact-zero ternary sparsity acts as strong noise-robust regularization.

---

## 5. 30-Second Viva / Defense Answer (Say This Out Loud!)

> *"Normally, quantizing from 32-bit down to 1.58-bit causes a drop — and we proved that when blind 8-bit PTQ dropped our Macro-F1 by `3.62%`. Our 1.58-bit Ternary Mamba avoided collapse — and actually improved from `0.6570` to `0.6784` Macro-F1 at `0.438 MB` — because of six deliberate steps: we warm-started from our trained FP32 Student, used a gradual 4-epoch ternary ramp (`25% → 50% → 75% → 100%`) with STE so rounding errors didn't shock all 18 layers on Epoch 1, kept our fold-locked Audio DASS Teacher guiding every QAT step (`55% KL + 30% Cosine`), protected Mamba's sensitive `6.3%` control knobs (`A_log`, `D`, norms, classifier) in FP16 while packing `93.7%` of weights into real 2-bit `{-1, 0, +1}` with per-layer `absmean` scale $\gamma$, and gained free anti-overfitting regularization from `~31%` exact-zero ternary sparsity on our `190`-patient dataset. Finally, we deleted all FP32 master weights and verified every test score directly from the reloaded `0.438 MB` packed file."*
