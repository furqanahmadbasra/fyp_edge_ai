# Actual Engineering Problems Faced, How We Solved Them, and Open Problems Still Present

**Project:** *Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare* (Audio Branch)  
**Purpose:** A clear, honest record of the **real technical and clinical problems** we ran into while building the audio pipeline, the exact solutions we implemented, and the **real limitations that are still unsolved**. *(No trivial "learning ML/DL" filler — only genuine engineering obstacles backed by our experiments.)*

---

## Part 1: Real Problems We Faced & How We Solved Them

### 1. Sampling Rate Mismatch Created a Hidden "Hospital Shortcut" (`16 kHz` vs `4 kHz`)
- **The Problem:** In our early prototypes, we upsampled all recordings to `16 kHz`. However, the **KAUH** hospital dataset is natively recorded at **`4,000 Hz`**. Upsampling KAUH `4×` to `16 kHz` left **`75%` empty silence above `2,000 Hz`** — only for KAUH files. That allowed the AI to "cheat" by recognizing which hospital recorded the clip instead of listening to lung disease, while wasting `4×` compute.
- **How We Solved It:** We standardized all 3 hospitals (`ICBHI`, `KAUH`, `BRACETS`) down to a clean native **`4,000 Hz`** (`2,000 Hz` Nyquist covers `>99.9%` of lung sound energy) and applied a **`100–1,950 Hz` zero-phase Butterworth bandpass filter** to strip low-frequency heartbeat/skin-rub noise (`<100 Hz`) and high-frequency hiss (`>1,950 Hz`).

---

### 2. Corrupt, Duplicate, and Mislabeled Patients Inside Public Medical Datasets
- **The Problem:** Auditing the raw audio and metadata revealed real data errors:
  - `KAUH_005` and `KAUH_007` had **Heart Failure + COPD** (fluid crackles mislabeled as pure COPD).
  - `KAUH_076` (labeled **Healthy**) was **100% bitwise identical** to `KAUH_077` (labeled **Asthma**) — the exact same audio file with two opposite labels.
  - Early wrap-around padding (repeating short clips to fill `5.0 s`) created fake rhythmic breathing loops.
- **How We Solved It:** Added automated data-QC checks to drop those 3 corrupted patients (`190` clean unique patients, `0` duplicates), enforced strict **patient-disjoint 5-fold splits** (`0` shared patients between train/val/test), and replaced wrap-around padding with **zero-padding + `valid_samples` masking**.

---

### 3. Raw Audio (`SincNet`) & Lossless Audio (`Dual-STFT`) Overfit Stethoscope Noise
- **The Problem:**
  - Feeding raw waveforms directly into `SincNet` initially froze its filter cutoffs, exploded to **`NaN`** in FP16, broke ONNX export (`aten::sinc`), and took `>1,150 ms` on CPU. Even after fixing every math bug at `4 kHz`, `SincNet + Mamba` still ran **`3.2×` slower (`110.3 ms`)** and missed 2 out of 3 Fold-1 Pneumonia cases (`0.6518` F1).
  - Testing a lossless `Dual-Window STFT` (`16 ms + 128 ms`) amplified harmless stethoscope clicks on Healthy patients (`50%` Healthy recall from scratch) and ran **`2.7×` slower (`90.4 ms`)** even with a Teacher.
- **How We Solved It:** Switched to **`50–2,000 Hz` 64-bin Slaney Log-Mel + a 2-layer `GroupNorm Conv1d` stem**. It naturally smooths out stethoscope clicks, runs in **`34–47.7 ms`** on CPU, exports cleanly, and outperformed both raw and lossless front-ends (`86.49%` Fold-1 Acc vs `78.38%` SincNet and `83.78%` Dual-STFT).

---

### 4. Pretrained Respiratory CNN (`OPERA-CE`) Collapsed Across 3 Hospital Stethoscopes
- **The Problem:** Even though University of Cambridge's `OPERA-CE` (`EfficientNet-B0`, `4.02M`) was pretrained on `136,000+` respiratory clips, it collapsed to **`53.16%` Accuracy / `0.4700` Macro-F1** on our 3-hospital dataset. Its **`BatchNorm`** running statistics broke when mixing 4 different stethoscope brands (`Littmann`, `Meditron`, `AKG`, `WelchAllyn`), and its narrow cough-heavy pretraining did not generalize well to multi-hospital stethoscope audio.
- **How We Solved It:** Replaced `BatchNorm` CNNs with a **`GroupNorm`/`LayerNorm` Bidirectional Mamba** backbone and used an AudioSet-pretrained **`Audio DASS-Small` Teacher** (`0.6716` F1) to distill robust multi-hospital features into our student (**`0.6784` F1** — beating `OPERA-CE` by **`+24.21%` Accuracy**).

---

### 5. Severe Class Imbalance Caused Our From-Scratch Model to Miss Rare Pneumonia
- **The Problem:** Out of `190` patients, only **`17` have Pneumonia** (vs `105` COPD and `68` Healthy). Training our `1.21M` Mamba alone from scratch caught only **`17.6%` of Pneumonia patients (`3/17`)**. Trying aggressive `10×` oversampling backfired by making the model memorize individual KAUH patients.
- **How We Solved It:** Combined **Patient-Capped `WeightedRandomSampler` (`max_patient_ratio = 8.0`) + Logit Adjustment (`tau = 0.35`) + Fold-Locked Knowledge Distillation** from our `Audio DASS` Teacher. Pneumonia recall tripled (**`17.6% → 52.9%`**, and **`58.8%` calibrated**) while Balanced Score jumped by **`+0.1091`** (`0.5693 → 0.6784`).

---

### 6. Adding a 4th `"Other"` Disease Class Dropped Accuracy by `-20.76%`
- **The Problem:** To handle diseases outside Healthy/COPD/Pneumonia, we tested adding a 4th `"Other"` bucket containing Asthma, URTI (colds), Bronchiectasis, and Heart Failure. Because Asthma sounds like COPD, URTI sounds Healthy, and Heart Failure crackles sound like Pneumonia, accuracy crashed from `72.11%` to **`51.35%`**, `43/79` `"Other"` patients were mislabeled into H/C/P, and confidence calibration error tripled (`ECE = 0.1628`).
- **How We Solved It:** Kept **3 acoustically clean classes** (`Healthy / COPD / Pneumonia`) and added a **`0.65` Confidence Referral Gate** (`UNCERTAIN_REFER_TO_DOCTOR`). Uncertain or unusual recordings are safely flagged for a doctor, raising accuracy on confident predictions to **`86.67%` (`0.7452` Macro-F1)** at `71%` coverage.

---

### 7. Teacher Model Was Too Huge (`112.71 MB`), and Blind `8-Bit` Shrinking Hurt Accuracy (`-5.26%`)
- **The Problem:** Our `Audio DASS` Teacher (`112.71 MB`, `>1,550 ms` CPU) cannot run offline on a rural clinic laptop alongside Vision and Tabular models. Applying quick **Dynamic `8-Bit` PTQ** (no retraining) shrank the student to `1.75 MB` (still above our `<1 MB` audio budget) and caused Accuracy to drop **`-5.26%`** (`75.26% → 70.00%`) due to rounding errors.
- **How We Solved It:** Used **Warm-Start `1.58-Bit` Ternary QAT (`{-1, 0, +1}`) + Knowledge Distillation**, protecting the `6.3%` sensitive SSM scalars (`A_log`, `D`, norms) in FP16 while quantizing `93.7%` of projection weights into balanced ternary (`34% -1 / 31% 0 / 35% +1`) and packing them into a real 2-bit file. Final result: **`0.438 MB`** (`257.3×` smaller than Teacher), **`47.7 ms` CPU**, and **`+2.11%` higher accuracy (`77.37%`)** than the 32-bit student.

---

## Part 2: Real Problems That Are STILL Present (Not Fully Solved Yet)

### 1. Rare-Disease & Small-Hospital Data Shortage (Pneumonia `n=17`, KAUH COPD `n=9`)
- **What is still broken:** Even in our best `1.58-bit` model, **Pneumonia recall is `52.9%` (`58.8%` calibrated)** — meaning nearly 4 out of 10 Pneumonia patients are still missed by audio alone. On **KAUH Jordan**, COPD recall is only **`11.1%` (`1/9`)**, and **Fold 3** drops to `68.57%` Accuracy (`0%` Pneumonia recall).
- **Why we couldn't solve it completely:** There are only `17` Pneumonia patients in the entire 3-hospital dataset (`3–4` per fold) and only `9` COPD patients in KAUH. Algorithm tweaks hit a hard ceiling with so few real patients. Solving this properly requires collecting more labeled Pneumonia and COPD stethoscope recordings (ideally from local Pakistani clinics) and fusing audio with Chest X-ray + clinical symptoms.

### 2. Runtime Still Unpacks `1.58-Bit` Weights in PyTorch (No Native Integer Kernel Yet)
- **What is still broken:** Our model is genuinely compressed to **`0.438 MB`** on disk using real 2-bit packing, **but** standard PyTorch on a laptop CPU still unpacks those ternary weights back into floating-point tensors during forward passes (`47.7 ms`).
- **Why it is still open:** While `47.7 ms` is already `10.5×` faster than our `500 ms` latency budget, achieving true multiplication-free (addition-only) hardware speed and battery savings requires writing a custom C++/SIMD (`bitnet.cpp`-style) ternary inference kernel, which is outside standard PyTorch CPU ops.

### 3. Unseen Real-World Rural Clinic Noise & Local Stethoscopes
- **What is still broken:** Our `100–1,950 Hz` filter cleans heartbeat thumps and high hiss, **but** all 3 datasets (`ICBHI`, `KAUH`, `BRACETS`) come from hospitals in Portugal, Greece, and Jordan. We have **not** yet field-tested on noisy rural Pakistani Basic Health Units (overhead fans, crying children, generator hum, low-cost local stethoscopes).
- **Why it is still open:** Collecting real clinical audio in Pakistan requires hospital IRB/ethical approval and hardware trials, which have not been completed yet.

### 4. Out-of-Scope Respiratory Diseases Are Only Flagged, Not Diagnosed
- **What is still broken:** If a patient has **Asthma, Tuberculosis (TB), or Heart Failure**, our audio model cannot name that disease — it can only trigger the **`0.65` Confidence Referral Gate** (`Refer to Doctor`, which catches uncertain cases and refers `~29%` of patients).
- **Why it is still open:** Without clean, balanced multi-hospital training audio for TB, Asthma, and Heart Failure (and without our multimodal Chest X-ray + Clinical Text fusion running together), forcing the audio model to predict those classes directly hurts accuracy (as our 4-class `-20.76%` drop proved).

---

## Quick Summary Table (For Presentation Slides)

| Status | Problem | Solution / Current Reality |
|---|---|---|
| **Solved** | `16 kHz` upsampling created a KAUH hospital shortcut | Standardized natively to `4 kHz` + `100–1,950 Hz` bandpass filter |
| **Solved** | Mislabeled & duplicate KAUH patients (`005, 007, 076`) | Automated QC filter (`190` clean pts, `0` leakage) + zero-padding |
| **Solved** | Raw `SincNet` & `Dual-STFT` overfit stethoscope clicks | `50–2,000 Hz` Slaney Log-Mel + `GroupNorm Conv1d` (`3×` faster) |
| **Solved** | `OPERA-CE` `BatchNorm` collapsed across 3 hospitals (`53.2%`) | `GroupNorm`/`LayerNorm` Mamba + `Audio DASS` KD (`77.37%`) |
| **Solved** | From-scratch model missed rare Pneumonia (`17.6%`) | Capped sampler + LogitAdj + Teacher KD (`52.9%` / `58.8%` cal) |
| **Solved** | 4th `"Other"` class crashed accuracy by `-20.76%` | 3 clean classes + `0.65` Referral Gate (`86.67%` confident Acc) |
| **Solved** | `112.71 MB` Teacher too big; `8-bit` PTQ lost `-5.26%` | `1.58-Bit` Ternary QAT + KD → `0.438 MB`, `47.7 ms`, `+2.11%` Acc |
| **Still Open** | Rare Pneumonia (`n=17`) & KAUH COPD (`n=9`) recall ceiling | Needs more real patient data + Multimodal CXR/Text fusion |
| **Still Open** | PyTorch unpacks `1.58-bit` to float at runtime (`47.7 ms`) | Needs custom C++/SIMD ternary kernel for true add-only speedup |
| **Still Open** | Untested in noisy rural Pakistani BHUs / local stethoscopes | Requires local clinical field data & IRB collection |
