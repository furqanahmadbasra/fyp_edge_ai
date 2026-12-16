# Actual Engineering Problems Faced, How We Solved Them & Open Limitations (Grouped by Pipeline Stage)

**Project:** *Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare* (Audio Branch)  
**Structure:** Every real engineering problem we encountered is grouped strictly in **pipeline order**:
1. **Data & Preprocessing**
2. **Raw Waveform (`SincNet`)**
3. **Standard Log-Mel & Lossless Audio (`Dual-STFT`)**
4. **Final Slaney Log-Mel, Backbone & Distillation**
5. **Quantization-Aware Training (`1.58-Bit QAT`)**
6. **Quantization & Real Edge Packing**
7. **Open Problems Still Present (Not Yet Solved)**

---

## Stage 1: Data & Preprocessing Problems

### 1.1 `16 kHz` Upsampling Created a Hidden "Hospital Shortcut"
- **Problem:** Early prototypes upsampled all audio to `16 kHz`. However, **KAUH** stethoscopes natively record at **`4,000 Hz`**. Upsampling KAUH `4×` left **`75%` empty silence above `2,000 Hz`** *only* in KAUH recordings — letting the model cheat by recognizing the hospital instead of the disease while wasting `4×` compute.
- **Solution:** Standardized all 3 hospitals (`ICBHI`, `KAUH`, `BRACETS`) natively to **`4,000 Hz`** (`2,000 Hz` Nyquist covers `>99.9%` of lung acoustics) and applied a **`100–1,950 Hz` 5th-order zero-phase Butterworth bandpass filter** to strip `<100 Hz` heartbeat/rub noise and `>1,950 Hz` hiss.

### 1.2 Corrupt, Comorbid & Bitwise-Duplicate Patients (`KAUH_005`, `007`, `076`)
- **Problem:** Auditing raw files caught `KAUH_005` & `KAUH_007` (Heart Failure + COPD mislabeled as pure COPD) and `KAUH_076` ("Healthy") being **100% bitwise identical** to `KAUH_077` ("Asthma"). Also, early wrap-around padding repeated short breath clips and created artificial periodic rhythms.
- **Solution:** Automated QC assertions removed the 3 bad patients (`190` clean unique patients, `0` duplicates, strict patient-disjoint 5-fold splits with `0` leakage), and wrap-around padding was replaced with **zero-padding + `valid_samples` masking**.

### 1.3 Severe Class & Hospital Imbalance (and Oversampling Memorization)
- **Problem:** Only **`17` of `190` patients** have Pneumonia (vs `105` COPD and `68` Healthy). Trying uncapped `10×` oversampling caused the model to memorize individual KAUH patients and collapse Pneumonia recall.
- **Solution:** Combined **Patient-Capped `WeightedRandomSampler` (`max_patient_ratio = 8.0`)** with **Logit Adjustment (`tau = 0.35`)** so rare Pneumonia is prioritized without memorizing single patients.

### 1.4 Adding a 4th `"Other"` Disease Class Collapsed Accuracy by `-20.76%`
- **Problem:** Grouping Asthma (wheezes like COPD), URTI (sounds Healthy), and Heart Failure (crackles like Pneumonia) into a 4th `"Other"` bucket dropped Accuracy from `72.11%` to **`51.35%`**, mislabeled `43/79` `"Other"` patients into H/C/P, and tripled confidence error (`ECE = 0.1628`).
- **Solution:** Kept **3 acoustically clean classes** (`Healthy / COPD / Pneumonia`) + a **`0.65` Confidence Referral Gate** (`UNCERTAIN_REFER_TO_DOCTOR`), raising confident accuracy to **`86.67%` (`0.7452` Macro-F1)** at `71%` coverage.

---

## Stage 2: Raw Waveform (`SincNet`) Problems

### 2.1 Filter Freeze, Rayleigh Limit Violation & `>1,150 ms` CPU Latency
- **Problem:** Early `16 kHz` `SincNet` (`k=251`, `80` filters) violated the `63.75 Hz` Rayleigh frequency resolution limit, crushed passband loudness to `0.215`, froze filter cutoffs (`< 0.01 Hz` movement), broke ONNX export (`aten::sinc` unsupported), and took **`>1,150 ms`** on CPU (failing our `<500 ms` target).

### 2.2 `NaN` Gradient Explosion Under FP16 Autocast
- **Problem:** Our first fixed `4 kHz` `SincNet` run exploded to **`NaN` at Epoch 4** due to `torch.abs()` inside FP16 mixed precision combined with an aggressive `10×` learning rate (`1e-2`).

### 2.3 Still Slower & Weaker Even After Fixing All Math Bugs
- **Problem:** Fixing `SincNet` in strict FP32 (`sqrt(x^2 + 1e-6)`, `lr = 2e-3`) allowed clean cutoff learning (`~24–27 Hz` shift), **but** `SincNet + Mamba` still ran **`3.2×` slower (`110.3 ms`)** and missed 2/3 Fold-1 Pneumonia cases (`0.6518` F1), while `SincNet + Transformer` collapsed COPD recall to **`55%`**.
- **Solution:** Dropped raw-waveform `SincNet` in favor of a spectrogram front-end.

---

## Stage 3: Standard Log-Mel & Lossless (`Dual-STFT`) Problems

### 3.1 Standard Speech Log-Mel Wastes Lung Frequency Resolution
- **Problem:** Standard speech Mel settings (`0–8,000 Hz`, HTK scale) waste half their bins on empty frequencies above `2,000 Hz` and compress low lung frequencies (`50–500 Hz`) where subtle COPD wheezes and Pneumonia crackles live.

### 3.2 Lossless `Dual-Window STFT` (`16 ms + 128 ms`) Overfit Stethoscope Clicks
- **Problem:** To test whether Mel filtering lost fine detail, we built a lossless Dual-Window linear STFT. However, its `16 ms` MaxPool branch amplified harmless stethoscope skin-rub clicks in Healthy clips (dropping scratch Healthy recall to **`50.0%`**), and even **with** Teacher Distillation it ran **`2.66×` slower (`90.4 ms`)** and trailed Slaney Log-Mel on every metric (`83.78%` vs `86.49%` Fold-1 Acc; `0.8142` vs `0.8322` F1).

### 3.3 Feeding Spectrograms Directly Into Mamba Hurt Speed & Accuracy
- **Problem:** Sending raw spectrogram frames directly into Mamba without a local stem gave Mamba overly long noisy sequences, reducing AUROC (`-3.2%`), Healthy recall (`-12.8%`), and slowing CPU inference by `2×`.
- **Solution:** Adopted **`50–2,000 Hz` 64-bin Slaney Log-Mel** (smooth uniform energy across low lung frequencies) followed by a **2-layer `GroupNorm Conv1d` stem** (`157 → 79` steps).

---

## Stage 4: Final Slaney Log-Mel, Backbone & Distillation Problems

### 4.1 Pretrained `OPERA-CE` Collapsed Across 3 Hospital Stethoscopes (`BatchNorm` Drift)
- **Problem:** Even though Cambridge's `OPERA-CE` (`EfficientNet-B0`, `4.02M`) was pretrained on `136,000+` respiratory clips, it collapsed to **`53.16%` Accuracy / `0.4700` F1** across our 3 hospitals because its **`BatchNorm`** statistics broke across 4 different stethoscope brands (`Littmann`, `Meditron`, `AKG`, `WelchAllyn`).

### 4.2 Parameter-Matched `Transformer v2` (`1.21M`) Was Unstable Across Folds
- **Problem:** Testing an identical `1.21M` Transformer on the exact same Slaney Log-Mel showed severe fold instability (**Fold 2 crashed to `60.0%` Acc**, with `19` false Pneumonia alarms / `26.9%` precision) plus quadratic $O(T^2)$ attention scaling.

### 4.3 Training From Scratch Missed Rare Pneumonia (`17.6%`), While Teacher Was Too Huge
- **Problem:** Training our `1.21M` Mamba from scratch caught only **`17.6%` (`3/17`)** of Pneumonia patients (`0.5693` F1). Meanwhile, our `Audio DASS-Small` Teacher achieved strong accuracy (`77.37%` / `0.6716` F1) but weighed **`112.71 MB`** and took **`>1,550 ms`** on CPU.
- **Solution:** Built **`GroupNorm`/`LayerNorm` 4-Layer Bidirectional Mamba** trained with **Fold-Locked Knowledge Distillation (`Audio DASS` Teacher)** — jumping to **`75.26%` Acc / `0.6570` F1 / `52.9%` Pneumonia recall** in `34.0 ms` (FP32 Student, Stage 5A).

---

## Stage 5: Quantization-Aware Training (`1.58-Bit QAT`) Problems

### 5.1 Zero-Gradient Collapse & Training Instability From Scratch
- **Problem:** Quantizing weights directly to ternary `{-1, 0, +1}` produces zero derivatives almost everywhere. Training a tiny `1.21M` audio model in `1.58-bit` from random initialization stalls and collapses on small clinical datasets (`190` patients).
- **Solution:** Used **Warm-Start QAT** (starting from our converged Stage 5A FP32 student) + **Straight-Through Estimator (STE)** + **Absmean ternary scaling (`BitNet b1.58`)** + **Teacher Knowledge Distillation (`T = 3.0`)** so soft teacher logits kept decision boundaries smooth during quantization.

### 5.2 Delicate Mamba SSM Recurrence Parameters Break If Quantized
- **Problem:** Unlike plain linear layers, Mamba's internal state-space decay parameters (`A_log`, `D`, `Δ` biases) and normalization layers are numerically sensitive — quantizing them to `{-1, 0, +1}` causes state-space instability across time steps.
- **Solution:** Applied **Mixed-Precision SSM Protection** (validated by `Bi-Mamba`): quantized **`93.7%`** of weights (all heavy linear/conv projections) to `1.58-bit` ternary while keeping the **`6.3%`** sensitive SSM scalars & norms in FP16. This achieved healthy balanced ternary weights (**`34% (-1) / 31% (0) / 35% (+1)`**) and actually **gained `+2.11%` Accuracy (`77.37%`)** and **`+0.0214` F1 (`0.6784`)** over FP32!

---

## Stage 6: Quantization & Real Edge Deployment Problems

### 6.1 Blind `8-Bit` Dynamic PTQ Lost Accuracy & Missed Size Target
- **Problem:** Quick Post-Training Quantization (`Stage 5B-1`, no retraining) introduced uncompensated rounding noise: Accuracy dropped **`-5.26%`** (`75.26% → 70.00%`), Macro-F1 fell **`-0.0362`** (`0.6208`), and disk size remained **`1.75 MB`** (failing our `< 1.0 MB` audio budget).
- **Solution:** Replaced blind PTQ with **Stage 5B-2 `1.58-Bit` Ternary QAT + KD**.

### 6.2 Fake Quantization Still Takes `4.66 MB` on Disk
- **Problem:** Storing `{-1, 0, +1}` weights inside standard PyTorch FP32 tensors only *simulates* quantization — the saved `.pt` file still takes `4.66 MB` on disk.
- **Solution:** Implemented **real 2-bit bit-packing** (packing 4 ternary weights into each `uint8` byte alongside per-channel FP16 scales), producing a genuine **`0.438 MB` (`438 KB`)** deployable file — **`10.63×` smaller than FP32** and **`257.3×` smaller than the Teacher**, running in **`47.7 ms`** on a standard laptop CPU (`10.5×` under our `500 ms` budget).

---

## Part 2: Real Problems STILL Present (Honest Open Limitations)

1. **Rare-Class & Small-Hospital Data Ceiling (`Pneumonia n=17`, `KAUH COPD n=9`):**
   - Even in our final `1.58-bit` model, Pneumonia recall is **`52.9%` (`58.8%` calibrated)**, KAUH COPD recall is **`11.1%` (`1/9`)**, and Fold 3 dips to `68.57%` (`0%` Pneumonia). No algorithm tweak can fully overcome having only `9–17` patients; solving this requires collecting more real patient recordings and fusing with Chest X-ray + Clinical Text.
2. **PyTorch CPU Still Unpacks `1.58-Bit` Weights at Runtime (`47.7 ms`):**
   - While our disk file is truly **`0.438 MB`** (2-bit packed), standard PyTorch CPU unpacks weights back to float during forward passes (`47.7 ms` vs `34.0 ms` FP32). True multiplication-free (addition-only) speed and battery savings require a custom C++/SIMD (`bitnet.cpp`-style) kernel.
3. **Untested in Noisy Rural Pakistani Clinics / Local Stethoscopes:**
   - All 3 datasets (`ICBHI`, `KAUH`, `BRACETS`) come from foreign hospitals (Portugal, Greece, Jordan). Real rural Pakistani BHUs have fans, crying children, generator noise, and low-cost local stethoscopes that have not been field-tested yet.
4. **Out-of-Scope Diseases Can Only Be Flagged, Not Diagnosed:**
   - Diseases like Asthma, TB, and Heart Failure trigger our `0.65` Confidence Referral Gate (`~29%` referred to a doctor), but cannot be explicitly named by the audio branch alone without new labeled data or multimodal fusion.

---

## Quick Master Table (Grouped in Order)

| Stage | Problem Faced | How We Solved It |
|---|---|---|
| **1. Data** | `16 kHz` upsampling created a KAUH hospital shortcut (`75%` silence) | Standardized natively to `4 kHz` + `100–1,950 Hz` bandpass filter |
| **1. Data** | Corrupt/duplicate KAUH files (`005, 007, 076`) & wrap-around padding | Automated QC (`190` clean pts, `0` leak) + zero-padding masking |
| **1. Data** | Rare Pneumonia (`17/190`) + 4th `"Other"` class dropped Acc `-20.76%` | Capped sampler + LogitAdj + 3 clean classes + `0.65` Referral Gate (`86.67%`) |
| **2. SincNet** | Cutoff freeze, FP16 `NaN`s, broken ONNX, `3.2×` slower (`110.3 ms`) | Dropped raw `SincNet` after clean Fold-1 proof (`0.6518` vs `0.8322` F1) |
| **3. Log-Mel / STFT** | Speech Mel squashes `<500 Hz`; Dual-STFT overfit clicks (`90.4 ms`) | `50–2,000 Hz` 64-bin Slaney Log-Mel + 2-layer `GroupNorm Conv1d` stem |
| **4. Slaney + Mamba** | `OPERA-CE` `BatchNorm` drift (`53.2%`); Transformer Fold-2 crash (`60%`) | `GroupNorm`/`LayerNorm` Bi-Mamba + fold-locked `Audio DASS` KD |
| **5. 1.58-Bit QAT** | Zero-gradient STE collapse & sensitive SSM `A_log`/`D` instability | Warm-Start QAT + KD + Mixed-Precision SSM protection (`93.7%` ternary / `6.3%` FP16) |
| **6. Quantization** | Blind `8-bit` PTQ lost `-5.26%` (`1.75 MB`); fake quant stays `4.66 MB` | Real 2-bit bit-packing → **`0.438 MB`** (`10.63×` smaller), **`+2.11%` Acc** (`77.37%`) |
| **7. Still Open** | `n=17` Pneumonia ceiling; PyTorch runtime unpack; no Pakistani BHU audio | Needs local clinic data, custom C++/SIMD ternary kernel, & CXR/Text fusion |
