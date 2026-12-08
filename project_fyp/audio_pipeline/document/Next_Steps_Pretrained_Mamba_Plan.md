# Technical Execution Plan: Option A — Pretrained Mamba (`Audio DASS` / `AuM`) on Clean `4 kHz` Log-Mel Numbers

**Document Date:** December 4, 2026  
**Parent Audit Reference:** [Auditing_the_Project_v2.md](file:///D:/0_fyp/project_fyp/audio_pipeline/document/Auditing_the_Project_v2.md)  
**Selected Strategy:** **Option A** — Keep **Mamba (State Space Model)** as our primary research architecture, eliminate from-scratch overfitting on `17` Pneumonia patients by **fine-tuning an AudioSet-pretrained Mamba (`Audio DASS` primary / `Audio Mamba (AuM)` backup)** on **pure `float32` Log-Mel number tensors** (no `.png`/`.jpg` images), with **Logit Adjustment** and **zero data leakage**.

---

## 1. Strategic Overview: Why Option A Works

| Dimension | Old Setup (Run 15 / Run 16) | New Setup (Option A: Pretrained Mamba) |
|---|---|---|
| **Initialization** | Trained **from scratch** (`1.91M` params on only `17` Pneumonia pts) | **AudioSet-Pretrained Mamba (`Audio DASS` / `AuM`)** (`2M+` audio clips → **0% ICBHI/KAUH/BRACETS leakage**) |
| **Input Audio SR** | `16,000 Hz` (KAUH upsampled `4×` → `75%` empty Nyquist) | **`4,000 Hz`** clean unified dataset (`99.95%–99.99%` of lung sound energy is `< 2,000 Hz`) |
| **Input Feature** | `SincConv1d` (`k=251`, Rayleigh defect, `< 0.01 Hz` learning, `160.1 MMACs`, ONNX crash) | **PyTorch `float32` Log-Mel Filterbank Tensor** (`torchaudio.compliance.kaldi.fbank`, `128` Mel bins, `< 1 MMAC`) — **pure numbers, no image files** |
| **Imbalance Handling** | Run 16 `Hospital × Class` sampler + `SpecAugment (tw=400)` + `MixStyle` (collapsed Pneumonia to `20%`) | **Patient-Capped Sampler (`max 25/pt`)** + **Logit Adjustment (`τ = 0.6`, `arXiv:2007.07314`)** |
| **Evaluation** | 3-Fold CV (`113` pts, `10` Pneumonia → `±10%` single-patient swings) | Screen on **3-Fold**, finalize on **Full 5-Fold CV (`~190` clean pts)** |
| **Research Positioning** | From-scratch raw-waveform baseline (`~78.8–80.5%` Acc ceiling) | State-of-the-art **Pretrained Spectral Mamba (`Lung-SRAD` / `DASS` paradigm)** on strict patient-disjoint 3-hospital clinical audio |

---

## 2. Stage 1 — Laptop Data Preprocessing Updates (Mandatory First Step)

Before touching any model or Colab notebook, we must fix the **4 confirmed data defects** discovered in [Auditing_the_Project_v2.md](file:///D:/0_fyp/project_fyp/audio_pipeline/document/Auditing_the_Project_v2.md). This takes **`~5 minutes` on your laptop CPU** and benefits *every* future experiment.

### 2.1 Exact Laptop Files to Update

| File to Update | Current Setting (Problem) | New Setting (Fix) |
|---|---|---|
| [`preprocessing/config.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing/config.py) | `TARGET_SR = 16000`, `CHUNK_SAMPLES = 80000`, `HOP_SAMPLES = 40000` | `TARGET_SR = 4000`, `CHUNK_SAMPLES = 20000` (`5.0s`), `HOP_SAMPLES = 10000` (`2.5s`) |
| [`preprocessing_kauh/config.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_kauh/config.py) | `TARGET_SR = 16000`, `USE_CROSSFADE_PADDING = True` (`25 ms` loop) | `TARGET_SR = 4000`, **`USE_CROSSFADE_PADDING = False`** (use uniform zero-padding + `valid_samples` mask, matching ICBHI & BRACETS) |
| [`preprocessing_kauh/metadata_processor.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_kauh/metadata_processor.py) | Maps `"heart failure + copd"` → `label = 1 (COPD)`; keeps duplicate `KAUH_076` | 1. Exclude comorbid `"heart failure"` from pure `COPD` (drops **`KAUH_005`** and **`KAUH_007`**, which have wet crackles `I C E W`).<br/>2. Exclude corrupted duplicate **`KAUH_076`** (bitwise identical audio to `KAUH_077 Asthma`). |
| [`preprocessing_bracets/config.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_bracets/config.py) | `TARGET_SR = 16000` | `TARGET_SR = 4000`, `CHUNK_SAMPLES = 20000`, `HOP_SAMPLES = 10000` *(keep `Infection → 2` documented clearly in thesis limitations)* |
| [`preprocessing_combined/build_combined_dataset.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_combined/build_combined_dataset.py) | Outputs `data_processed_combined_1_2_4.zip` (`16 kHz`) | Output **`data_processed_combined_4khz_clean.zip`** (`~190` clean 3-class patients, `4,000 Hz`, zero-padded, RMS `0.1`, clip `±10.0`). |

### 2.2 Mandatory Stage 1 Verification Checks (Run Before Uploading to Google Drive)
1. **Zero Patient Overlap:** Confirm `0` shared `patient_id`s across Train/Val/Test in all 5 folds.
2. **Zero Bitwise Duplicates:** Run CRC32 hash check across all `.wav` files in the zip → must report `0` duplicates.
3. **Exact Audio Shape & SR:** Every WAV has `sr == 4000`, `len == 20000`, `dtype == float32`, `valid_samples <= 20000`.
4. **Excluded Patients Verified:** Confirm `KAUH_005`, `KAUH_007`, and `KAUH_076` are absent from the 3-class split.

---

## 3. Exact Feature Extraction & Tensor Dimensions (Pure Numbers, No Images)

Both **`Audio DASS`** (`Saurabhbhati/DASS`) and **`Audio Mamba (AuM)`** (`kaistmm/Audio-Mamba-AuM`) consume **Kaldi-compatible Log-Mel Filterbank tensors (`float32` numbers)** computed on-the-fly in PyTorch (`torchaudio.compliance.kaldi.fbank`).

### 3.1 Critical Mel-Scale Compatibility Note (`4 kHz` Clean Audio → Pretrained `16 kHz` AudioSet Filters)
Because `DASS` and `AuM` were pretrained on `16 kHz` AudioSet (`0–8,000 Hz` across `128` Mel bins), there are **two ways** to extract `128` Mel bins from your clean `4,000 Hz` WAVs:
* **Mode 1 (Native `4 kHz` Focused Lung Band — Recommended First Test):**
  `kaldi.fbank(waveform, sample_frequency=4000, num_mel_bins=128, low_freq=50, high_freq=2000, frame_shift=10)`
  * *Why:* Uses all `128` Mel bins exclusively inside the `50–2,000 Hz` lung-sound band (maximum frequency resolution for crackles & wheezes!).
* **Mode 2 (AudioSet-Matched `16 kHz` Band-Limited — Backup Ablation):**
  On-the-fly resample clean `4 kHz` WAV → `16 kHz` inside `Dataset.__getitem__` (all 3 hospitals STILL have identical `2,000 Hz` brick-wall cutoff, so zero hospital shortcut!), then call `kaldi.fbank(..., sample_frequency=16000, num_mel_bins=128, frame_shift=10)`.
  * *Why:* Matches the exact Mel-bin-to-Hz mapping that `DASS` saw during AudioSet pretraining.
* **Action:** Test Mode 1 first; if validation AUROC lags, run a quick 1-fold check of Mode 2 and keep whichever wins on Val AUROC.

### 3.2 Reference Feature Extraction Code (Pure PyTorch Numbers)
```python
import torch
import torchaudio

def wav_to_logmel_fbank(waveform_1d: torch.Tensor, sr: int = 4000,
                        num_mel_bins: int = 128, target_length: int = 512,
                        low_freq: float = 50.0, high_freq: float = 2000.0) -> torch.Tensor:
    """
    Input:  waveform_1d of shape (1, 20000) @ 4,000 Hz (5.0 seconds)
    Output: float32 tensor of shape (512, 128) [Time_Frames, Mel_Bins]
    """
    waveform = waveform_1d - waveform_1d.mean()
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform,
        htk_compat=True,
        sample_frequency=sr,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=num_mel_bins,
        low_freq=low_freq,
        high_freq=high_freq,
        dither=0.0,
        frame_shift=10.0,  # 10 ms hop -> ~498 frames for 5.0s
    )
    # Pad or trim to exact target_length (512 for DASS 5s; 1024 for AuM if fixed)
    n_frames = fbank.shape[0]
    if n_frames < target_length:
        fbank = torch.nn.functional.pad(fbank, (0, 0, 0, target_length - n_frames))
    else:
        fbank = fbank[:target_length, :]

    # Per-chunk standardization (prevents hospital gain shift, zero dataset leakage)
    fbank = (fbank - fbank.mean()) / (fbank.std() + 1e-6)
    return fbank  # shape: (512, 128)
```

### 3.3 Exact End-to-End Tensor Dimensions Table

| Pipeline Stage | Tensor Name | Exact Shape (Batch `B=16`) | Dtype | Notes |
|---|---|---|---|---|
| **1. Disk WAV Input** | `waveform` | `(16, 1, 20000)` | `float32` | `5.0s @ 4,000 Hz`, zero-padded tail |
| **2. Validity Metadata** | `valid_samples` | `(16,)` | `int64` | Real audio length `∈ [2000, 20000]` |
| **3. Log-Mel Filterbank** | `fbank` | `(16, 512, 128)` *(DASS)* or `(16, 128, 1024)` *(AuM)* | `float32` | `10 ms` frame shift, `128` Mel bins (pure numbers) |
| **4. Pretrained Mamba Backbone (`Audio DASS-Small`)** | `backbone_out` | `(16, D)` *(e.g. `D = 768`)* | `float32` / `bf16` | VMamba / 2D-SSM hierarchical stages (`Saurabhbhati/DASS`); dynamic `T=512` supported natively |
| **5. Dropout + LayerNorm** | `emb` | `(16, D)` | `float32` | `LayerNorm(D)` + `Dropout(0.3)` |
| **6. Primary Clinical Head** | `logits` | `(16, 3)` | `float32` | `[Healthy, COPD, Pneumonia]` |
| **7. Auxiliary Acoustic Head** | `aux_logits` | `(16, 2)` | `float32` | `[Crackle, Wheeze]` (masked to ICBHI + KAUH) |
| **8. Patient Aggregation** | `patient_probs` | `(N_patients, 3)` | `float32` | `Chunk → Recording Mean → Patient Mean` |

---

## 4. Architecture & Component Changes (What to Keep, Modify, Replace)

### 4.1 Primary Model: **Pretrained `Audio DASS` (`Saurabhbhati/DASS`, `arXiv:2407.04082`)**
* **Why `Audio DASS` is our #1 Mamba choice (better than `AuM` for 5s lung audio):**
  1. **Already proven SOTA on patient-disjoint ICBHI** by `Lung-SRAD` (INTERSPEECH, `arXiv:2606.11922`, beating `AST` by `~5%`).
  2. **Duration-flexible (`T = 512`):** Unlike `AuM` (which uses fixed `1024`-frame positional embeddings), `DASS` has no rigid 2D positional embedding — so 5-second clips run at `T = 512` (`2×` faster, zero wasted padding).
  3. **Zero medical data leakage:** Pretrained solely on AudioSet (`2M+` general audio clips).
* **Backup Mamba Option:** **`Audio Mamba (AuM)`** (`kaistmm/Audio-Mamba-AuM`, `arXiv:2406.03344`) if `DASS` CUDA/VMamba ops have any Colab dependency friction.
* **Optional Comparison Baseline (for Thesis Table):** **`OPERA-CE`** (`evelyn0414/OPERA`, `EfficientNet-B0`, `4.9M` params, `arXiv:2406.16148`) — gives you a direct comparison between **AudioSet-Pretrained Mamba (`DASS`)** vs. **Respiratory-Pretrained CNN (`OPERA-CE`)**.

### 4.2 Component Change Matrix

| Component | Old Notebook (`colab_complete_audio_mamba3_pipeline.ipynb`) | New Pretrained Mamba Notebook |
|---|---|---|
| **Frontend** | `SincConv1d` (`80`, `k=251`) + `DualScaleFrontend` (1D-CNN) | **REMOVE** → Replace with `torchaudio.compliance.kaldi.fbank` (`128` Mel bins) |
| **Backbone** | `4×` Custom Pure-PyTorch `BiMamba-3 SISO` (from scratch) | **REPLACE** → Pretrained **`Audio DASS-Small`** (`Saurabhbhati/DASS`) |
| **Pooling & Norm** | `final_norm` + `MaskedMeanTopKPooling` | **KEEP** concept: masked/mean pooling over valid time frames + `LayerNorm` |
| **Classification Heads** | `Linear(256→3)` + `Aux Linear(256→2)` | **KEEP** exact multi-task design (`Linear(D→3)` + `0.2× Aux Linear(D→2)`) |
| **Training Sampler** | Run 16 `Hospital × Class` sampler (**FAILED**) | **REVERT** to Run 15 **Patient-Capped Sampler (`max 25 chunks/patient`)** |
| **Loss Function** | Standard `CrossEntropy(label_smoothing=0.05)` | **UPGRADE** → **Logit Adjustment (`τ = 0.6`, `arXiv:2007.07314`)** + `0.2× Aux BCE` |
| **Augmentations** | Run 16 `SpecAugment (tw=400)` + `MixStyle (p=0.3)` (**FAILED**) | **REPLACE** with gentle waveform gain/noise + **light** time-shift + **mild** frequency-only masking (`F <= 8`, NO aggressive time-masking that erases crackles!) |
| **CV Evaluation** | 3-Fold (`[1, 2, 3]`) | Screen on **3-Fold**, final thesis run on **All 5 Folds (`[1, 2, 3, 4, 5]`)** |

---

## 5. Exact Training Recipe & Mathematical Details

### 5.1 Logit Adjustment Loss (Replaces Aggressive Oversampling)
Instead of repeating tiny KAUH Pneumonia chunks `10×` (which caused Run 16's COPD collapse), compute the **training-fold patient-level class prior** $\pi_c = N_{\text{train\_patients}, c} / N_{\text{train\_patients}}$ inside each fold and add $\tau \log(\pi_c + 10^{-8})$ to the logits **during training only**:

$$\mathcal{L}_{\text{LA}}(y, f(x)) = -\log \frac{\exp(f_y(x) + \tau \log \pi_y)}{\sum_{c=0}^{2} \exp(f_c(x) + \tau \log \pi_c)}$$

* Set **`τ = 0.6`** (with `label_smoothing = 0.05`).
* At **validation & test time**, evaluate raw logits $f(x)$ directly — they are already mathematically shifted toward balanced class recall!

### 5.2 Two-Phase Fine-Tuning Schedule (Prevents Destroying Pretrained Weights)
When fine-tuning a pretrained Mamba backbone on `~150` training patients per fold, **never** start with a high learning rate (`1e-4`) on the whole backbone:

1. **Phase 1 — Linear Probe / Head Warmup (`5` Epochs):**
   * **Freeze** the pretrained `DASS` backbone (`requires_grad = False`).
   * Train **only** `LayerNorm` + Primary Head (`D→3`) + Aux Head (`D→2`).
   * Optimizer: `AdamW`, **`lr = 1e-3`**, `weight_decay = 1e-2`, `batch_size = 16`.
2. **Phase 2 — Full Differential Fine-Tuning (`15` Epochs):**
   * **Unfreeze** the `DASS` backbone (or top 2–3 stages first if overfitting).
   * Use **differential learning rates**:
     * Backbone `lr = 3e-5` (protects pretrained AudioSet representations)
     * Heads `lr = 3e-4`
   * Cosine decay to `1e-6`, `weight_decay = 0.05`, gradient clipping `max_norm = 1.0`, AMP (`fp16`/`bf16`).
3. **Checkpoint Selection Rule (Fixes Run 16 `0%` Val Pneumonia Bug):**
   * Save best checkpoint starting at Phase 2 Epoch `>= 3` using:
     `Score = 0.5 * Val_AUROC + 0.5 * Val_Macro_F1` (with tie-break favoring non-zero Val Pneumonia recall), plus optionally average the **top-3 validation checkpoints (SWA/Model Soup)** to smooth tiny-Val variance.

---

## 6. Step-by-Step Execution Plan & Go / No-Go Gates

> **Golden Rule:** Change **one stage at a time**. Do not proceed to the next stage until the current stage passes its gate.

| Stage | Task | Hardware & Est. Time | Exact Go / No-Go Acceptance Criterion |
|---|---|---|---|
| **Stage 1** | **Rebuild Clean `4 kHz` Dataset (`data_processed_combined_4khz_clean.zip`)** on laptop | Laptop CPU (`~5 min`) | `0` shared patients across folds, `0` duplicate WAVs, `KAUH_005/007/076` removed, uniform `4,000 Hz` + zero-padding across all 3 hospitals. |
| **Stage 2** | **Colab Smoke Test (`Audio DASS` Install + 1-Fold Sanity Check)** | Colab T4 (`~10 min`) | `DASS` loads AudioSet weights cleanly, forward/backward pass works on `(16, 512, 128)`, Fold 1 converges smoothly without NaNs. |
| **Stage 3** | **3-Fold CV Screen (`Folds 1–3`) — Pretrained `Audio DASS` + Logit Adjustment (`τ=0.6`)** | Colab T4 (`~20–25 min`) | **GO if:** Beats Run 15 (`78.76%` Acc / `0.6648` F1 / `0.8896` AUROC) → Target **`>= 82%` Acc, `>= 0.70` Macro-F1, `>= 0.90` AUROC, `>= 50%` Argmax Pneumonia recall**. *(If Mode 1 `4 kHz` Mel lags, test Mode 2 `16 kHz` band-limited Mel on Fold 1 first.)* |
| **Stage 4** | **Full 5-Fold CV (`All 5 Folds`, `~190` Clean Patients) — Final Research Results** | Colab T4 (`~35–40 min`) | Complete 5-fold pooled + per-hospital (`ICBHI`, `KAUH`, `BRACETS`) metrics, confusion matrices, ROC curves, and `95%` bootstrap CIs. |
| **Stage 5** | **Thesis Comparison Run (Optional): `OPERA-CE` (`EfficientNet-B0`) on Exact Same 5-Fold Split** | Colab T4 (`~25 min`) | Produces a publication-grade 4-way comparison table: *From-Scratch Mamba-3 (Run 15)* vs. *From-Scratch Transformer (v1)* vs. *Pretrained Mamba (`DASS`)* vs. *Pretrained Respiratory CNN (`OPERA-CE`)*. *(Verify ICBHI pretraining overlap for OPERA-CE and report KAUH+BRACETS separately.)* |
| **Stage 6** | **Future Edge Extension (Optional, After Research Results Are Locked)** | Colab T4 + Laptop/Edge | **Capable Edge (Jetson / RPi 5):** Benchmark fine-tuned `DASS` directly. **Ultra-Tiny Edge (`< 25 ms` CPU):** Distill `DASS` Teacher → `BC-ResNet-8` (`321k` params) fold-by-fold + export ONNX. |

---

## 7. Required Links, Repositories & References

### Official Code & Pretrained Checkpoints
1. **Audio DASS (Primary Pretrained Mamba Backbone):**
   * GitHub & Checkpoints: https://github.com/Saurabhbhati/DASS
   * Paper: Bhati et al. (2024), *DASS: Distilled Audio State Space Models Are Stronger and More Duration-Scalable Learners*, https://arxiv.org/abs/2407.04082
2. **Lung-SRAD (Proof that Pretrained `Audio DASS` Beats AST on Patient-Disjoint ICBHI):**
   * Paper: Shridhar, Toikkanen, & Kim (INTERSPEECH), *Lung-SRAD: Spectral-Aware Regularized Audio DASS with Dual-Axis Patch-Mix Contrastive Learning for Respiratory Sound Classification*, https://arxiv.org/abs/2606.11922
3. **Audio Mamba / AuM (Backup Pretrained Bidirectional Mamba):**
   * GitHub & Checkpoints: https://github.com/kaistmm/Audio-Mamba-AuM
   * Paper: Erol et al. (IEEE SPL 2024), *Audio Mamba: Bidirectional State Space Model for Audio Representation Learning*, https://arxiv.org/abs/2406.03344
4. **SSAMBA (Alternative Self-Supervised Audio Mamba):**
   * GitHub: https://github.com/SiavashShams/ssamba
   * Paper: Shams et al. (2024), *SSAMBA: Self-Supervised Audio Representation Learning with Mamba State Space Model*, https://arxiv.org/abs/2405.11831
5. **OPERA (Respiratory Foundation Model Comparison Baseline):**
   * GitHub & Checkpoints: https://github.com/evelyn0414/OPERA
   * Paper: Zhang et al. (NeurIPS 2024), *Towards Open Respiratory Acoustic Foundation Models (OPERA)*, https://arxiv.org/abs/2406.16148
6. **Logit Adjustment (Imbalance Loss Math):**
   * Paper: Menon et al. (ICLR 2021), *Long-Tail Learning via Logit Adjustment*, https://arxiv.org/abs/2007.07314
7. **BC-ResNet (Optional Ultra-Tiny Edge Student):**
   * Paper: Kim et al. (INTERSPEECH 2021), *Broadcasted Residual Learning for Efficient Keyword Spotting*, https://arxiv.org/abs/2106.04140

### Internal Project References
* Full Technical Audit v2: [Auditing_the_Project_v2.md](file:///D:/0_fyp/project_fyp/audio_pipeline/document/Auditing_the_Project_v2.md)
* Historical Experiment Log (Runs 1–16): [history_2_model_build_audits_and_bug_fixes.md](file:///D:/0_fyp/project_fyp/audio_pipeline/document/history_2_model_build_audits_and_bug_fixes.md)
* Best From-Scratch Mamba Baseline (Run 15): [fyp_audio_mamba3_complete_results_11_30_10_27_am](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am)
* Best From-Scratch Transformer Baseline (Transformer v1): [transformer_v1_fyp_audio_complete_results](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results)


---

## 8. IMPORTANT: Final Architecture (Training vs. Actual Deployment Paths) & Chosen Student Mamba Pipeline

### 8.1 Training Architecture (Colab — Stages 2–4: Teacher Training)
```text
Clean 4 kHz Audio (1, 20000)
   ↓  [Patient-Capped Sampler (25/pt) + gentle noise / gain / shift]
PyTorch kaldi.fbank Log-Mel Tensor (512 × 128)   <-- pure float32 numbers, NO image files
   ↓
Pretrained Audio DASS (Mamba / 2D-SSM Teacher Backbone, AudioSet weights, ~26-30M params)
   ↓
LayerNorm + Dropout(0.3)
   ├──► Primary Head Linear(D → 3)  --> Logit Adjustment Loss (τ = 0.6) [Healthy, COPD, Pneumonia]
   └──► Aux Head     Linear(D → 2)  --> 0.2 × Masked BCE Loss           [Crackle, Wheeze (ICBHI)]
```

### 8.2 Actual Use / Deployment Paths (Inference — Aux Head Dropped)

* **Deployment Path 1 — Capable Edge / Server / Clinical PC (Direct Teacher):**
  ```text
  5s Stethoscope Audio (4 kHz) → Log-Mel Tensor (512 × 128) → Fine-Tuned Audio DASS → Softmax → [Healthy, COPD, Pneumonia]
  ```
  * *Use case:* Clinical workstation, cloud API, or GPU-equipped edge board (Jetson Orin Nano / RPi 5) when maximum teacher capacity is available.

* **Deployment Path 2 — Ultra-Light Edge CPU Option (Distilled CNN Backup):**
  ```text
  5s Stethoscope Audio (4 kHz) → Log-Mel Tensor → Distilled BC-ResNet-8 (321k params, <25 ms CPU, ONNX INT8) → [Healthy, COPD, Pneumonia]
  ```
  * *Use case:* Optional benchmark if deploying on ultra-low-power bare CPUs without Mamba kernel acceleration.

* **CHOSEN FINAL DEPLOYMENT PATH (Our Target Edge Pipeline — Distilled Student Mamba):**
  ```text
  5s Stethoscope Audio (4 kHz) → Log-Mel Tensor (pure float32 numbers) → Compact Student Mamba → [Healthy, COPD, Pneumonia]
  ```
  * **How it is built:** Inside each training fold (Train split only — zero leakage), the fine-tuned **`Audio DASS` Teacher** teaches our **Compact Student Mamba** via Knowledge Distillation (`0.5 * LogitAdj_CE + 0.5 * KL_Div(T=2.0)`).
  * **At deployment time:** **`Audio DASS` and the Auxiliary Head are completely removed.** Only `4 kHz Audio → Log-Mel Tensor → Compact Student Mamba → Final Diagnosis` runs on the Edge device.
  * **Multi-chunk patient recordings:** Chunk logits are averaged hierarchically (`Chunk → Recording → Patient`) before Softmax to produce the final patient-level diagnosis.
