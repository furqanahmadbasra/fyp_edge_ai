# Pre-Mamba Audio Frontends Deep Dive: `SincNet + DualScale CNN` vs. `Slaney Log-Mel + 2-Layer CNN`

> **Scope of this guide:** Everything that happens to a **5.0-second lung recording** from the moment it enters the model until it becomes a **`(B, 79, 192)` feature sequence ready for Mamba** — comparing our two actual implementations side-by-side:
> 1. **Pipeline A:** `Fixed 4 kHz SincNet + GroupNorm DualScale 1D-CNN` (`583,296` pre-Mamba params)
> 2. **Pipeline B (OUR FINAL CHOICE):** `4 kHz Slaney Log-Mel + 2-Layer GroupNorm Conv1d Stem` (`148,224` pre-Mamba params)
>
> *(Both pipelines produce the **exact same `(B, 79, 192)` tensor** at the end, which then goes straight into our 4-layer Mamba backbone.)*

---

## 1. Lead With One Concrete Lung Sound Example

Imagine a doctor holds a digital stethoscope to a patient's chest for **5.0 seconds**. Before either neural network sees the audio, our deterministic clinical preprocessing has already:
- Resampled cleanly to **`4,000 Hz`** (`20,000` amplitude numbers = `5.0 s × 4,000 samples/sec`; each sample = `0.25 ms`).
- Applied a **5th-order zero-phase Butterworth bandpass filter (`100–1,950 Hz`)** to remove `< 100 Hz` heartbeat thumps and `> 1,950 Hz` high-frequency hiss.
- Applied **RMS amplitude normalization**.

Inside this **5.0-second clip**, suppose there are **two real clinical clues** plus **one hospital artifact**:
1. **A COPD Wheeze:** A smooth, musical **`450 Hz` tone** lasting **`300 ms`** (from `t = 1.2s` to `t = 1.5s`).
2. **A Pneumonia Crackle:** A sharp, explosive **`1,300 Hz` pop** lasting only **`15 ms`** (at `t = 3.10s`).
3. **Stethoscope Phase Shift / Micro-Rub:** Moving the stethoscope `1 cm` shifts the exact wave alignment (phase) of the sound, even though the patient's disease is identical.

```text
Input Tensor to BOTH Pipelines:  waveform  -->  Shape: (B, 1, 20,000)  @ 4,000 Hz

Amplitude
  ^        ~~~450 Hz Wheeze (300 ms)~~~               |1,300 Hz Crackle (15 ms)
  |  ...../\/\/\/\/\/\/\/\/\/\/\/\/\/\/\..............|X|......................
  +-----------------------------------------------------------------------------> Time (5.0s = 20,000 samples)
   0.0s             1.2s           1.5s              3.1s                     5.0s
```

Now let's trace **step-by-step** what happens to this exact `(B, 1, 20,000)` sound in **Pipeline A (`SincNet + CNN`)** vs. **Pipeline B (`Slaney Log-Mel + CNN`)**.

---

## 2. Visual Information Flow: Both Pipelines Side-by-Side

```mermaid
flowchart TD
    IN["Input Audio Waveform<br/>(B, 1, 20,000) @ 4,000 Hz<br/>(0.25 ms / sample)"]

    subgraph PA["Pipeline A: Fixed 4 kHz SincNet + DualScale CNN (583,296 Params)"]
        A1["Step A1: FixedSincConv1d<br/>64 learnable bandpass sinc kernels (k=251, s=16)<br/>+ sqrt(out^2 + 1e-6) + log1p<br/>Output: (B, 64, 1,250) @ 4.0 ms/step"]
        A2["Step A2: MaskedGlobalChunkNorm(64)<br/>Normalizes over valid_samples only<br/>Output: (B, 64, 1,250)"]
        A3F["Step A3a: Fast Residual Branch (k=3)<br/>3 ResBlocks, strides (4, 2, 2)<br/>1250 -> 313 -> 157 -> 79<br/>Output: (B, 96, 79)"]
        A3S["Step A3b: Slow Residual Branch (k=9)<br/>3 ResBlocks, strides (4, 2, 2)<br/>1250 -> 313 -> 157 -> 79<br/>Output: (B, 96, 79)"]
        A4["Step A4: Concat + 1x1 Fusion Conv1d<br/>(192 -> 192) + GroupNorm(8) + GELU<br/>Transpose -> (B, 79, 192) @ 64 ms/step"]

        A1 --> A2
        A2 --> A3F
        A2 --> A3S
        A3F --> A4
        A3S --> A4
    end

    subgraph PB["Pipeline B: 4 kHz Slaney Log-Mel + 2-Layer CNN — OUR FINAL CHOICE (148,224 Params)"]
        B1["Step B1: StudentLogMelFrontend (0 Params)<br/>64 ms Hann STFT (n_fft=256, hop=128, 50% overlap)<br/>Power Spectrum (strips phase) x 64 Slaney Mel (50-2000 Hz)<br/>Log-dB + Per-Clip Z-Score<br/>Output: (B, 64, 157) @ 32 ms/step"]
        B2["Step B2: Conv1d / BitConv1d Layer 1<br/>(64 -> 192, k=3, s=1, p=1) + GroupNorm(8) + GELU<br/>Reads all 64 frequencies simultaneously<br/>Output: (B, 192, 157) @ 32 ms/step"]
        B3["Step B3: Conv1d / BitConv1d Layer 2<br/>(192 -> 192, k=3, s=2, p=1) + GroupNorm(8) + GELU<br/>Downsamples 157 -> 79 frames<br/>Transpose -> (B, 79, 192) @ 64 ms/step"]

        B1 --> B2 --> B3
    end

    M["Into 4-Layer Bidirectional Mamba Backbone<br/>(Exact Same Input Shape: B, 79, 192)"]

    IN --> A1
    IN --> B1
    A4 --> M
    B3 --> M
```

---

## 3. Pipeline A Step-by-Step: `Fixed 4 kHz SincNet + DualScale 1D-CNN`

Source code: [ablation_fixed_sincnet_cnn_mamba_4khz_fold1_scratch.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_file_comparison_pipline/ablation_fixed_sincnet_cnn_mamba_4khz_fold1_scratch.ipynb)

### Step A1 — `FixedSincConv1d` (`128` learnable params)
- **What happens mathematically:**
  - Stores only `64` pairs of learnable frequency cutoffs (`low_raw`, `band_raw`) constrained inside `50–1,950 Hz` (`min_band_hz = 25 Hz`).
  - On **every forward pass**, inside strict FP32 (`autocast(enabled=False)`), it dynamically synthesizes `64` time-domain FIR bandpass filters of length `k = 251` (`62.75 ms`, Rayleigh limit `Δf = 4,000 / 251 = 15.94 Hz`):
    $$h_i[n] = \Big(2 f_{\text{high},i}\,\text{sinc}(2 f_{\text{high},i}\,n) - 2 f_{\text{low},i}\,\text{sinc}(2 f_{\text{low},i}\,n)\Big) \cdot w_{\text{Hamming}}[n]$$
  - Unit L2-normalizes each filter (`bp / sqrt(sum(bp²))`) and convolves all `64` filters over the `20,000` raw samples with **`stride = 16` (`4.0 ms/step`)**.
  - Extracts a smooth positive envelope: `log1p(sqrt(out² + 1e-6))`.
- **Tensor Shape:** `(B, 1, 20,000)` → **`(B, 64, 1,250)`**.
- **What it represents for our example sound:**
  - The **`450 Hz` wheeze (`300 ms`)** activates the ~2–3 learned filters near `450 Hz` across **`~75` consecutive frames** (`300 ms / 4 ms`), still showing fine raw-wave ripples and phase alignment.
  - The **`1,300 Hz` crackle (`15 ms`)** creates a sharp spike across **`~4` frames** around `1,300 Hz`.
  - **The Catch:** `1,250` steps is **`8×` longer** than Log-Mel's `157` frames and is still noisy and un-smoothed! Mamba cannot cleanly process `1,250` raw envelope steps fast on CPU, so a heavy CNN is required right after it.

### Step A2 — `MaskedGlobalChunkNorm(64)` (`128` params)
- **What happens:** Computes mean and variance strictly over `valid_samples` (ignoring zero-padding at the end of short clips) and standardizes the `(B, 64, 1,250)` envelope map.

### Step A3 — `GroupNormDualScaleFrontend` (`583,040` params — 6 Residual Blocks!)
- **Why this heavy block exists:** Because `(B, 64, 1,250)` is still raw and `8×` too long, we had to build **two parallel 3-block Residual 1D-CNNs** to compress `1,250 → 79` steps (`16×` downsample) while capturing both short and long lung events:
  - **Fast Branch (`k = 3`, crackle detector):**
    - `ResBlock 1 (64 → 64, k=3, stride=4)`: `(B, 64, 1250)` → `(B, 64, 313)` (`16 ms/step`)
    - `ResBlock 2 (64 → 96, k=3, stride=2)`: `(B, 64, 313)` → `(B, 96, 157)` (`32 ms/step`)
    - `ResBlock 3 (96 → 96, k=3, stride=2)`: `(B, 96, 157)` → **`(B, 96, 79)`** (`64 ms/step`)
  - **Slow Branch (`k = 9`, wheeze detector — `~240 ms` receptive field):**
    - Exact same 3 residual blocks & strides `(4, 2, 2)`, but with wide `k = 9` kernels → **`(B, 96, 79)`** (`64 ms/step`).
- **What it represents for our example sound:**
  - The **Fast Branch (`k=3`)** isolates the brief `15 ms` Pneumonia crackle at `t = 3.10s` into step `#48` (out of `79`).
  - The **Slow Branch (`k=9`)** integrates across `~240 ms` to recognize the sustained `300 ms` COPD wheeze across steps `#18–#23`.

### Step A4 — Fusion & Transpose → Ready for Mamba
- Concatenates `[Fast (96), Slow (96)]` → `(B, 192, 79)` → `Conv1d(192 → 192, k=1)` + `GroupNorm(8, 192)` + `GELU` → transposes to **`(B, 79, 192)`**.
- **These `(B, 79, 192)` features now go into Mamba.**
- **Total Pre-Mamba Cost:** **`583,296` parameters** + `torch.sinc()` runtime synthesis over `20,000` samples (**`110.3 ms`** Colab CPU total model speed).

---

## 4. Pipeline B Step-by-Step: `4 kHz Slaney Log-Mel + 2-Layer CNN` (OUR FINAL CHOICE)

Source code: [mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb) & [stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb)

### Step B1 — `StudentLogMelFrontend` (`0` learnable params — Pure Deterministic DSP)
1. **Short-Time Fourier Transform (STFT):**
   - Slides a **`64 ms` Hann window (`n_fft = 256` samples)** across the `20,000`-sample audio with **`50%` overlap (`hop_length = 128` = `32 ms/step`, `pad_mode = "reflect"`)**.
   - Computes squared magnitude (`power = 2.0`), turning `(B, 20,000)` into `129` frequency bins (`0–2,000 Hz`, `15.625 Hz/bin`) × `157` time frames.
   - **Critical Physics Step:** Taking magnitude squared (`|X(f,t)|²`) **completely deletes unstable stethoscope phase**! Moving the stethoscope `1 cm` changes phase, NOT power — so our representation immediately becomes hospital/placement invariant.
2. **Slaney Mel Filterbank (`50–2,000 Hz`, `64` bins, `mel_scale="slaney"`, `norm="slaney"`):**
   - Multiplies the `129` FFT power bins by a fixed `64 × 129` Slaney triangular matrix.
   - **Why `mel_scale="slaney"` is special:** Below **`1,000 Hz`**, Slaney Mel is **100% strictly LINEAR (`38` evenly spaced bins at `25.0 Hz/bin`)** — zero low-frequency warping! Above `1,000 Hz` (`1,000–2,000 Hz`), `26` gently spaced Mel bins capture higher harmonics and crackles, with **zero wasted bins above `2,000 Hz`**.
3. **Log-dB & Per-Clip Standardization:**
   - Converts power to decibels: `S_db = 10 * log10(clamp(S, min=1e-10))` (so quiet crackles aren't drowned out by loud breathing).
   - Standardizes per clip: `((S_db - mean) / std).clamp(-10, 10)`.
- **Tensor Shape:** `(B, 1, 20,000)` → **`(B, 64, 157)`** (`64` clean frequency bins × `157` frames at `32 ms/step`).
- **What it represents for our example sound:**
  ```text
  Freq (Hz)
  2,000 |                                          . (1,300 Hz Crackle: crisp vertical
  1,300 |..........................................#..energy spike at frames 96-97!)
  1,000 |                                          .
    450 |..............##############...............  (450 Hz Wheeze: smooth horizontal
     50 |              (frames 37-47)                 line — ZERO phase ripple!)
        +--------------------------------------------> 157 Time Frames (32 ms/frame)
  ```
  - In **one fast `256`-point FFT**, the `20,000` raw samples are already compressed `127×` in time (`20,000 → 157`) with **zero learnable parameters** and **zero phase noise**.

### Step B2 — Full-Frequency `Conv1d` / `BitConv1d` Layer 1 (`37,248` params)
- **Architecture:** `Conv1d(64 → 192, kernel_size=3, stride=1, padding=1, bias=False)` → `GroupNorm(8, 192)` → `GELU`.
- **Tensor Shape:** `(B, 64, 157)` → **`(B, 192, 157)`** (`32 ms/step`).
- **What happens mathematically & physically:**
  - Unlike Vision Transformers (`AST` / `ViT`) that chop spectrograms into disconnected `16×16` photo squares, this **1D convolution spans ALL `64` frequency bins at once** across `3` adjacent time frames (`~128 ms` span).
  - So at every single `32 ms` step, the network sees the **entire lung spectrum (`50–2,000 Hz`) simultaneously**, detecting harmonic stacks (e.g., a `450 Hz` wheeze + its `900 Hz` overtone) AND vertical broadband crackle bursts (`500–1,800 Hz`) in a single vector of `192` acoustic features!

### Step B3 — Downsampling `Conv1d` / `BitConv1d` Layer 2 (`110,976` params) + Transpose → Ready for Mamba
- **Architecture:** `Conv1d(192 → 192, kernel_size=3, stride=2, padding=1, bias=False)` → `GroupNorm(8, 192)` → `GELU`.
- **Tensor Shape:** `(B, 192, 157)` → `(B, 192, 79)` → transpose → **`(B, 79, 192)`** (`~64 ms/step`, `~192 ms` local receptive field).
- **In our final `Stage 5B-2` model:** Both `Conv1d` layers are `BitConv1d`, so their **`148,224` weights quantize cleanly to `1.58-bit` ternary `{-1, 0, +1}`** (`~37 KB` packed!).
- **These `(B, 79, 192)` features now go into Mamba.**
- **Total Pre-Mamba Cost:** **`148,224` parameters** (`3.93×` smaller than Pipeline A!) + standard FFT (**`23.1 ms`** Colab CPU total model speed in FP32 Scratch).

---

## 5. Side-by-Side Architecture Summary (Everything Before Mamba)

| Property (Pre-Mamba Only) | **Pipeline A: `SincNet + DualScale CNN`** | **Pipeline B: `Slaney Log-Mel + 2-Layer CNN` (OURS)** |
| :--- | :---: | :---: |
| **Input Waveform** | `(B, 1, 20,000)` @ `4,000 Hz` | `(B, 1, 20,000)` @ `4,000 Hz` |
| **Stage 1 Output (After Frontend)** | `(B, 64, 1,250)` (`4.0 ms/step`) — noisy, keeps phase | **`(B, 64, 157)` (`32 ms/step`) — clean, phase-free** |
| **Frontend Parameters** | `128` learnable cutoffs (`low_raw`, `band_raw`) | **`0` parameters** (exact FFT + Slaney matrix) |
| **CNN Stem Architecture** | **6 Residual Blocks** (`Fast k=3` \|\| `Slow k=9`) + `1×1` Fusion | **2 Simple `Conv1d` Layers** (`k=3, s=1` → `k=3, s=2`) |
| **Normalization** | `MaskedGlobalChunkNorm` + `GroupNorm(8)` | `Per-Clip Z-Score` + `GroupNorm(8)` |
| **Total Pre-Mamba Parameters** | **`583,296` params** (`~2.22 MB` FP32 stem alone) | **`148,224` params** (`3.93×` smaller!) |
| **Final Output Entering Mamba** | `(B, 79, 192)` (`64 ms/step`) | `(B, 79, 192)` (`64 ms/step`) |
| **1.58-Bit Quantization Safety** | `SincConv1d` must stay FP32 (`NaN` in FP16); `583K` raw CNN risks distortion | **Frontend has `0` weights; `148K` stem packs cleanly to `1.58-bit` (`~37 KB`)** |
| **Standard ONNX / C++ Export** | **FAILS** (`torch.sinc` / `aten::sinc` unsupported) | **100% Standard** (`256`-pt FFT + `Conv1d`) |
| **Colab CPU Speed (Full Model, FP32 Scratch)** | `110.3 ms` | **`23.1 ms` (`4.8×` faster)** |

---

## 6. Strong Engineering Reasoning & Justification for Every Step We Chose

If an examiner asks *"Justify why you built the `Slaney Log-Mel + 2-Layer CNN` frontend instead of `SincNet + DualScale CNN`,"* every single step has a rock-solid mathematical and clinical justification:

1. **Why `4,000 Hz` Sampling + `100–1,950 Hz` Butterworth Filter?**
   - By Nyquist's Theorem, `4,000 Hz` captures `0–2,000 Hz`. Clinical auscultation literature (and the Littmann 3200 stethoscope standard) shows `> 99.9%` of lung sound energy (vesicular breath, wheezes `100–1,000 Hz`, crackles `200–1,800 Hz`) lies strictly below `2,000 Hz`.
   - Filtering `100–1,950 Hz` with a 5th-order zero-phase Butterworth filter removes `< 100 Hz` heartbeats/skin rubs and `> 1,950 Hz` electronic hiss **without introducing phase distortion or learnable parameters**.
2. **Why `64 ms` Hann Window (`n_fft=256`, `hop=128`, `50%` Overlap)?**
   - A `64 ms` window yields `15.625 Hz` frequency resolution — sharp enough to separate tonal COPD wheezes cleanly — while `50%` overlap satisfies the **Hann COLA (Constant Overlap-Add) property** ($\text{Hann}_1 + \text{Hann}_2 = 1.0$), guaranteeing **zero signal loss at frame edges** and `-31.5 dB` side-lobe suppression.
3. **Why `mel_scale="slaney"` Locked to `50–2,000 Hz` (Instead of Default Speech Log-Mel or Learnable `SincNet`)?**
   - **Solves speech-Mel criticism:** Default `0–8 kHz` speech Mel wastes half its bins above `2 kHz` and warps low frequencies. Our `50–2,000 Hz` Slaney Mel allocates **100% of all `64` bins to lung sounds** and is **strictly linear (`25.0 Hz/bin`, `38` bins) below `1,000 Hz`**.
   - **Beats raw phase noise on small clinical datasets (`190` patients):** `SincNet` preserves raw waveform phase, which scrambles across different hospital stethoscopes (causing `SincNet + Transformer v3` to crash to `55%` COPD recall on Fold 1, while `Slaney Log-Mel + Transformer v2` hit `80%` COPD and `81.08%` Acc). Dropping phase in Log-Mel acts as **built-in hospital-invariant denoising**.
4. **Why `2-Layer Full-Frequency GroupNorm Conv1d` (`148K` Params) Instead of `DualScale ResNet` (`583K`) or `BatchNorm`?**
   - Because `Slaney Log-Mel` already delivers clean `(64, 157)` time-frequency features, only `2` `Conv1d` layers (`stride 1 → 2`) are needed to fuse all `64` frequency bands and downsample `157 → 79` steps — saving **`435,072` parameters** compared to `SincNet`'s `DualScaleCNN`.
   - Using **`GroupNorm(8, 192)`** instead of `BatchNorm` prevents cross-hospital mean/variance drift across `ICBHI`, `KAUH`, and `BRACETS` (the exact flaw that caused `OPERA-CE` to drop to `53.16%`).
5. **Why `Slaney Log-Mel + 2-Layer CNN` Is Essential for `< 1 MB` Edge Deployment:**
   - **Zero `aten::sinc` export blocker:** Standard `256`-point FFT + `Conv1d` exports cleanly to ONNX, TFLite, and C++.
   - **`4.8×` faster on CPU (`23.1 ms` vs `110.3 ms` Colab):** Leaves huge latency headroom for weak rural clinic CPUs.
   - **Clean `1.58-Bit` Ternary Quantization:** With `0` learnable frontend weights and only `148K` stem weights (`BitConv1d`), the entire final model packs down to **`0.438 MB`** on disk while reaching **`77.37%` 5-fold accuracy (`86.49%` Fold 1) and `0.6784` Macro-F1**.
