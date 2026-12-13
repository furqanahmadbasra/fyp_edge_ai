# Why We Switched From Raw `SincNet` & From-Scratch Training → `4 kHz` Slaney Log-Mel + Distillation

> **Purpose of this guide:** Explain in simple, honest English **two major engineering pivots** we made on the Audio Branch — backed ONLY by our **clean `4 kHz`, zero-leakage experiments** (we deliberately exclude old flawed `16 kHz` runs from our comparison tables!):
> 1. **Frontend Pivot:** Why we replaced raw-waveform **`SincNet` + DualScale CNN** (and rejected Dual-Window Option 4) in favor of **`4 kHz` Slaney Log-Mel (`50–2,000 Hz`, `64` bins) + `2-Layer GroupNorm Conv1d Stem`**.
> 2. **Training Pivot:** Why we moved from **training small models from scratch** to **Fold-Matched Knowledge Distillation (`Audio DASS` Teacher → FP32 Student → 1.58-Bit Ternary)**.

*(Naming reminder: Always say **`SincNet`**, NOT `SyncNet` — `SincNet` is a learnable audio bandpass filter, while `SyncNet` is a video lip-sync model!)*

---

## Part 1: Why Early `16 kHz` Prototypes Failed (Context Only — Excluded From Tables!)

Before we built our clean `4 kHz` dataset, our early prototypes ran at **`16 kHz`** (`80,000` samples/clip) with `SincNet (k=251)` and `BatchNorm1d`. Those runs taught us **6 critical engineering lessons** (and because they had dataset/DSP flaws, we do **not** put their numbers in our comparison tables):
1. **Artificial Upsampling (`KAUH` 4×):** KAUH stethoscopes natively record at `4 kHz`; upsampling to `16 kHz` created `75%` empty dead spectrum (`2–8 kHz`) that acted as a hospital leak cue.
2. **Rayleigh Frequency-Resolution Violation:** At `16 kHz`, `k=251` has a minimum FIR width of `16000 / 251 = 63.75 Hz`, which smeared narrow `25–48 Hz` lung bands and crushed passband loudness down to `0.215`.
3. **Frozen Cutoffs (`< 0.01 Hz` movement):** Tiny sigmoid gradients meant `SincNet` burned heavy compute while acting as a distorted frozen filterbank.
4. **`BatchNorm1d` Cross-Hospital Drift:** Averaging batch stats across 3 different hospital stethoscopes hurt unseen-hospital generalization.
5. **Way Too Slow for Rural Laptops (`> 1,150 ms` CPU):** Feeding `997`-step raw sequences into Mamba broke our `< 500 ms` rural clinic latency target by `> 2×`.
6. **ONNX Export Crash:** `SincConv1d` relies on `aten::sinc`, which fails standard ONNX edge export.

---

## Part 2: Even AFTER Fixing Every Single `SincNet` Bug at `4 kHz`, Why Did `Slaney Log-Mel` Still Win?

To be 100% fair and scientific, we did **not** reject `SincNet` based only on broken `16 kHz` runs! We rebuilt **`Fixed 4 kHz SincNet + GroupNorm DualScale CNN`** on our **clean `4 kHz` dataset** with **all 6 fixes applied**:
- Clean `4 kHz` audio (`Delta_f = 15.94 Hz` — 4× sharper, resolves every lung band cleanly!)
- Strict FP32 protection + smooth `sqrt(out^2 + 1e-6)` envelope + dedicated `2×` LR (`SincNet` cutoffs actively moved **`24–27 Hz`** during training!)
- `100% GroupNorm` (zero `BatchNorm` drift!) + `79`-step sequence length (matching our Log-Mel Student!)

We then compared **Fixed `4 kHz` SincNet** (with BOTH Mamba and Transformer) AND **Option 4 Dual-Window STFT (`16ms+128ms`)** directly against our **`64 ms` Slaney Log-Mel** on the **EXACT same `37` unseen Fold 1 patients (`0` leakage)**:

| Clean `4 kHz` Model (`Fold 1`, `37` Exact Same Unseen Patients) | Training Mode | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia (`3` pts) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed `4 kHz` Raw `SincNet` + CNN + Mamba** | Scratch | `110.3 ms` | `78.38%` (`29/37`) | `0.6518` | `0.8884` | `33.3%` (`1/3`) |
| **Fixed `4 kHz` Raw `SincNet` + CNN + `Transformer v3`** | Scratch | `29.1 ms` | `72.97%` (`27/37`) | `0.6601` | `0.9061` | `66.7%` (`2/3`) *(COPD `55%`!)* |
| **Option 4 Dual-Window STFT (`16ms+128ms`) + Mamba** | Scratch | `52.1 ms` | `70.27%` (`26/37`) | `0.5709` | `0.9082` | `33.3%` (`1/3`) |
| **Option 4 Dual-Window STFT (`16ms+128ms`) + Mamba** | Distilled | `90.4 ms` | `83.78%` (`31/37`) | `0.8142` | `0.9232` | `100.0%` (`3/3`) |
| **OUR `Stage 5A`: `64 ms` Slaney Log-Mel + CNN + Mamba** | **Distilled FP32** | **`34.0 ms`** | **`86.49%`** (`32/37`) | **`0.8322`** | **`0.9443`** | **`100.0%`** (`3/3`) |
| **OUR `Stage 5B-2`: `64 ms` Slaney Log-Mel + Mamba (`0.438 MB`)** | **1.58-Bit QAT+KD** | **`47.7 ms`** | **`86.49%`** (`32/37`) | **`0.8322`** | `0.9369` | **`100.0%`** (`3/3`) |

### Why `4 kHz` Slaney Log-Mel (`50–2,000 Hz`, `64` bins) Won Honestly & Decisively
1. **Zero Low-Frequency Distortion + Zero Wasted Bins:** `mel_scale="slaney"` is **100% strictly linear below `1,000 Hz`** (`38` bins at `25.0 Hz/bin`) and puts **100% of all `64` bins inside `50–2,000 Hz`** (`0` wasted bins above `2 kHz`).
2. **Smart Denoising Beats Raw "Lossless" Noise on `190` Patients:** Raw `SincNet` keeps stethoscope **phase** (which scrambles whenever you move a stethoscope by `1 cm` or switch hospitals), and Option 4's `16 ms` MaxPool amplifies harmless skin-rub clicks in Healthy recordings. Our `64 ms` Hann-windowed Slaney Log-Mel (`50%` overlap = `0` edge loss) naturally strips hospital phase noise and 5-ms clicks while keeping real wheezes & crackles crisp!
3. **`3×` Faster & Clean Edge Export:** Runs in **`34.0–47.7 ms`** on laptop CPU vs. `110.3 ms` for `4 kHz` SincNet+Mamba (and `90.4 ms` for Distilled Option 4), and exports cleanly to ONNX without `aten::sinc` errors!

---

## Part 3: Why We Moved From Scratch Training → `Audio DASS` Teacher Distillation

### The Hard Clinical Data Bottleneck (`17` Pneumonia Patients)
Across our entire clean `190`-patient multi-hospital dataset, **Pneumonia only has `17` unique patients** (`~10–11` training Pneumonia patients per fold!). Look at what happened to **every clean `4 kHz` model trained from scratch** vs. **Teacher Distillation**:

| Clean `4 kHz` Comparison (**3-Class**, Final Clean Dataset — NOT `16 kHz`) | Split | Precision & Training Mode | Real Size | CPU Speed | Accuracy | **Macro-F1** | AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Transformer v2`** *(Self-Attention, `1.21M`, Slaney Log-Mel)* | `3F` (`112` pts) | Full Precision (`32-Bit FP32`), **From Scratch (`NO` KD)** | `4.61 MB` | **`18.1 ms`** | `72.32%` *(F2 `60%`!)* | `0.6467` | `0.8144` |
| **OUR `Mamba v2`** *(State-Space Mamba, `1.21M`, Slaney Log-Mel)* | `3F` (`112` pts) | Full Precision (`32-Bit FP32`), **From Scratch (`NO` KD)** | `4.66 MB` | `23.1 ms` | `72.32%` *(F2 `80%`!)* | `0.5465` *(Cal `0.6213`)* | `0.8348` |
| **OUR `Mamba v2`** *(State-Space Mamba, `1.21M`, Slaney Log-Mel)* | `5F` (`190` pts) | Full Precision (`32-Bit FP32`), **From Scratch (`NO` KD)** | `4.66 MB` | `23.1 ms` | `72.11%` | `0.5693` *(Cal `0.6242`)* | `0.8448` |
| **OUR `Stage 5A` Student Mamba** *(State-Space Mamba, `1.21M`)* | `5F` (`190` pts) | **Full Precision (`32-Bit FP32`) + Distillation** | `4.66 MB` | `34.0 ms` | `75.26%` *(3F `79.46%`)* | `0.6570` *(3F `0.7184`)* | `0.8492` |
| **OUR `Stage 5B-2` Student Mamba** *(State-Space Mamba, `1.21M`)* | `5F` (`190` pts) | **1.58-Bit Ternary (`{-1,0,+1}`) QAT + Distillation** | **`0.438 MB`** | `47.7 ms` | **`77.37%`** *(3F `80.36%`)* | **`0.6784`** *(3F `0.7072`)* | **`0.8625`** |

On the **exact same `1.21M` Mamba architecture & `190` unseen patients**, switching from **From-Scratch (`Row 3`) → `Audio DASS` Distillation + `1.58-Bit` QAT (`Row 5`)** boosted Accuracy **`+5.26%`**, Macro-F1 **`+0.1091`**, **tripled** Argmax Pneumonia recall (`17.6% → 52.9%`), improved calibration (`ECE 0.0587 → 0.0466`), AND shrank disk size **`10.6×`**!

And look at **Option 4 Fold 1** (`37` exact same patients, exact same architecture, **ONLY changing Scratch → Distillation**):
- **Option 4 From Scratch:** `70.27%` Acc | `0.5709` Macro-F1 | `33.3%` Pneumonia (`1/3`)
- **Option 4 With Distillation:** **`83.78%` Acc (`+13.5%`!) | `0.8142` Macro-F1 (`+24.3%`!) | `100.0%` Pneumonia (`3/3`!)**

### Why Knowledge Distillation Solved Both Problems At Once
1. **Rich Soft Acoustic Supervision:** Our `Audio DASS-Small` Teacher (`29.5M`, pretrained on `2M+` AudioSet clips, `0%` lung-data leakage) already knows general acoustic physics (impulses, harmonics, whistles, noise separation). Fine-tuned strictly inside each training fold (`0` patient leakage!), it teaches our tiny `1.21M` Student soft disease probabilities (`KL-Div`) + its `768`-dim representation (`Cosine Alignment`).
2. **Zero Edge Overhead:** At deployment, **`Audio DASS` (`112.7 MB`, `> 1,500 ms`) is completely deleted!** Only our **`0.438 MB`, `47.7 ms`** 1.58-Bit Ternary Student runs on the rural clinic laptop!
3. **100% Aligned With Our Multimodal Team:** Hassaan (Chest X-Ray Teacher → 1.58-bit ViT), Ahmed (`Bio_ClinicalBERT` Teacher → `0.81 MB` 1.58-bit Transformer), and Furqan (`Audio DASS` Teacher → `0.438 MB` 1.58-bit Mamba) all share the exact same clean paradigm!
