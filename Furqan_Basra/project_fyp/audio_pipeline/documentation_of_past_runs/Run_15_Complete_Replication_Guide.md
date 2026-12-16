# Complete End-to-End Replication Guide: Run 15 (`SincNet + DualScale CNN + Mamba-3`)

**Date:** December 5, 2026  
**Source Notebook Verified:** [`run_15_colab_complete_audio_mamba3_pipeline.ipynb`](file:///D:/0_fyp/project_fyp/audio_pipeline/run_15_colab_complete_audio_mamba3_pipeline.ipynb) (`Last Updated: 2026-11-30 09:09:19 PKT`)  
**Reference Output Archive:** [`fyp_audio_mamba3_complete_results_11_30_10_27_am`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am)  
**Purpose:** Complete, zero-omission technical specification covering (1) laptop Python data preprocessing across all 3 hospitals (`ICBHI`, `KAUH`, `BRACETS`), (2) combined dataset packaging (`data_processed_combined_1_2_4.zip`), (3) exact PyTorch model architecture, tensor dimensions, matrices, and parameter counts (`1,913,349` params), and (4) exact Colab training, sampling, augmentation, loss, evaluation, threshold calibration, and verification checkpoints so Run 15 can be replicated cleanly without errors.

---

## 1. Environment & Dependency Requirements

### 1.1 Laptop Preprocessing Environment (Python 3.10–3.12)
Install exact required audio and data packages:
```bash
pip install numpy pandas scipy librosa soundfile scikit-learn openpyxl
```

### 1.2 Google Colab Training Environment (Cell 1 of Run 15 Notebook)
* **Hardware Target:** NVIDIA Tesla T4 GPU (`15–16 GB` VRAM).
* **Exact Pip Command (Cell 1):**
```bash
pip install -q ninja gdown einops mamba3-ssm soundfile librosa pandas scikit-learn matplotlib scipy
```
* **Critical Note on `mamba3-ssm`:** Run 15 installs PyPI `mamba3-ssm` (v0.2.1), imports `Mamba3`, and **immediately monkey-patches** `mamba3_ssm.ssm_scan_mimo`, `m3_layer.ssm_scan_mimo`, and `m3_ops.ssm_scan_mimo` with the custom `fast_ssm_scan_mimo` GPU parallel associative scan (`FastLinearRecurrence`). Do **not** skip that monkey-patch, or training speed will collapse!

---

## 2. Part A — Laptop Data Preprocessing Pipeline (Sequential Order)

All three genuine clinical stethoscope datasets are processed **independently** on the laptop first, then merged into `data_processed_combined_1_2_4.zip`. Dataset 3 (`Respiratory@TR` chest vest) is **strictly excluded**.

### Unified Audio Signal Contract (All 3 Datasets)
| Parameter | Exact Value | Notes |
|---|---|---|
| **Channels** | `1` (Mono) | Multi-channel (`mc`) ICBHI files split per channel; stereo files averaged (`axis=0`) |
| **Sample Rate (`TARGET_SR`)** | `16,000 Hz` | Resampled via `librosa.resample` after DC offset removal (`x - mean(x)`) |
| **Bandpass Filter** | **5th-order Butterworth (`[100.0 Hz, 2000.0 Hz]`)** | Zero-phase `scipy.signal.sosfiltfilt` (`padlen = 33`) |
| **Window Length (`CHUNK_SAMPLES`)** | `80,000` samples (`5.0 seconds`) | Non-overlapping `step = 80,000` windows (`0`–`80000`, `80000`–`160000`, …) |
| **Short-Chunk Padding** | **Cosine-Crossfaded Cyclic Wrap** (`crossfade_samples = 400`) | Preserves `[0 : valid_samples]` raw audio untouched; wraps `[0 : step]` to fill `80,000` with `cos`/`sin` blend across `fade = min(400, valid_samples // 4)`; tracks exact integer `valid_samples` in metadata |
| **Amplitude Normalization** | **Masked RMS Normalization** | Computed strictly over `audio[:valid_samples]`: `normalized = np.clip(audio / (rms + 1e-6), -10.0, 10.0)` (`float32`) |
| **Output Audio Format** | `WAV` (`subtype="FLOAT"`, `float32`, `16,000 Hz`) | Saved under `train/`, `validation/`, `test/` |
| **Master Seed (`RANDOM_SEED`)** | `42` | Used identically across all patient splits |

---

### Step A1: Process Dataset 1 — `ICBHI 2017`
* **Scripts:** [`code/preprocessing/complete_audio_data_processing.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing/complete_audio_data_processing.py), [`config.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing/config.py), [`metadata_processor.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing/metadata_processor.py), [`audio_processor.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing/audio_processor.py)
* **Raw Input:** `data_set/archive/Respiratory_Sound_Database/Respiratory_Sound_Database/{patient_diagnosis.csv, audio_and_txt_files/*.wav/.txt}`
* **Label Mapping (`DISEASE_MAPPING`):**
  * `"Healthy": 0`, `"COPD": 1`, `"Pneumonia": 2`
  * `"URTI": 3`, `"Bronchiectasis": 3`, `"Bronchiolitis": 3`, `"LRTI": 3`, `"Asthma": 3`
* **Patient Split:** Two-stage `train_test_split(..., stratify=label, random_state=42)` → `70%` Train / `15%` Validation / `15%` Test with zero-overlap assertions.
* **ICBHI-Specific Rules:**
  1. Filenames parsed as `{patient_id}_{recording_id}_{chest_location}_{acquisition_mode}_{equipment}.wav`. If `acquisition_mode == "mc"` and 2D, split each row into `ch0`, `ch1`, etc.
  2. Parse matching `.txt` respiratory cycles `(start, end, crackle, wheeze)`.
  3. Keep a `5.0s` (`80,000`-sample) window **only if** merged cycle overlap $\ge 0.30 \times \text{chunk\_actual\_length}$ (`OVERLAP_THRESHOLD = 0.30`).
  4. Output WAV filename: `{patient_id}_{recording_id}_{chest_location}_{acquisition_mode}_{equipment}_{ch_id}_chunk{chunk_idx:03d}.wav`.
* **Command:**
  ```bash
  python D:\0_fyp\project_fyp\audio_pipeline\code\preprocessing\complete_audio_data_processing.py
  ```

---

### Step A2: Process Dataset 2 — `KAUH` (King Abdullah University Hospital)
* **Scripts:** [`code/preprocessing_kauh/complete_kauh_data_processing.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_kauh/complete_kauh_data_processing.py), [`config.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_kauh/config.py), [`metadata_processor.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_kauh/metadata_processor.py), [`audio_processor.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_kauh/audio_processor.py)
* **Raw Input:** `data_set/anotherdataset_kauh/Audio Files/EP*.wav` (Extended Mode filter only: `FILTER_MODE_PREFIX = "EP"`, native `4,000 Hz`).
* **Filename Regex:** `^EP(\d+)_(.*?),(.*)\.wav$` → `patient_id = f"KAUH_{int(raw_pid):03d}"`.
* **Label Mapping:** `"n" → 0`, `"copd" in diag → 1`, `"pneumonia" in diag → 2`, all others → `3` (`Others`).
* **Patient Split:** Shuffled per-class with `np.random.RandomState(42)`: for $n \le 5$, assigns `1` Val, `1` Test, rest Train; for $n > 5$, `round(0.15 * n)` Val/Test, rest Train.
* **KAUH-Specific Rules:**
  1. Continuous slicing into `80,000`-sample windows; trailing segments `< MIN_CHUNK_SAMPLES (16,000 = 1.0s)` discarded.
  2. Cyclic wrap padding (`pad_chunk_cyclic`, `crossfade_samples = 400`) + Masked RMS norm (`clip_val = 10.0`).
  3. Output WAV filename: `{patient_id}_EP_ch0_chunk{chunk_idx:03d}.wav`.
* **Command:**
  ```bash
  python D:\0_fyp\project_fyp\audio_pipeline\code\preprocessing_kauh\complete_kauh_data_processing.py
  ```

---

### Step A3: Process Dataset 4 — `BRACETS`
* **Scripts:** [`code/preprocessing_bracets/complete_bracets_data_processing.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_bracets/complete_bracets_data_processing.py), [`config.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_bracets/config.py), [`metadata_processor.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_bracets/metadata_processor.py), [`audio_processor.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_bracets/audio_processor.py)
* **Raw Input:** `data_set/BRACETS/Data/*/Sound/EXTD/*.wav` (`FILTER_MODE = "EXTD"`, `ACQUISITION_FILTER = None` keeping both `TbDb` and `TbCS`), paired with `Metadata/Metadata.txt` & `Metadata/FilePairs.txt`.
* **Label Mapping:** `"healthy": 0`, `"copd": 1`, `"infection": 2` (Pneumonia), `"asthma": 3`, `"ild": 3`.
* **Patient Split:** Shuffled per `raw_diagnosis` (`RandomState(42)`): $n \le 8$ assigns `1` Val, `1` Test, rest Train; $n > 8$ assigns `round(0.15 * n)` Val/Test, rest Train.
* **BRACETS-Specific Rules:**
  1. Continuous `80,000`-sample windows; discard `< 16,000` samples (`1.0s`).
  2. `pad_chunk_cyclic(..., crossfade_samples=400)` + Masked RMS norm (`clip_val = 10.0`).
  3. Output WAV filename: `BRACETS_{source_rec_id}_ch0_chunk{chunk_idx:03d}.wav`.
* **Command:**
  ```bash
  python D:\0_fyp\project_fyp\audio_pipeline\code\preprocessing_bracets\complete_bracets_data_processing.py
  ```

---

### Step A4: Combine Datasets & Package `data_processed_combined_1_2_4.zip`
* **Script:** [`code/preprocessing_combined/build_combined_dataset.py`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/preprocessing_combined/build_combined_dataset.py)
* **Policy (`DATASET_INCLUSION_POLICY`):** `{"ICBHI": [0,1,2,3], "KAUH": [0,1,2,3], "BRACETS": [0,1,2,3]}` (`TR` excluded).
* **Required Columns in Combined `metadata.csv`:**
  `filename, patient_id, recording_id, source_recording_id, channel_id, label, split, chunk_id, valid_samples, source_dataset`
* **Command:**
  ```bash
  python D:\0_fyp\project_fyp\audio_pipeline\code\preprocessing_combined\build_combined_dataset.py
  ```
* **Zip Packaging:** Compress `data_processed_combined/` into `data_processed_combined_1_2_4.zip` so extracting to `/content/` creates `/content/data_processed_combined/{metadata.csv, train/, validation/, test/}` and upload to Google Drive (`/content/drive/MyDrive/fyp_data/data_processed_combined_1_2_4.zip`).

### Exact Verified Dataset Counts (Cell 2 & Cell 3 of Run 15)
* **Full 4-Class Archive:** **`9,744` chunks** (`BRACETS = 5,372`, `ICBHI = 3,957`, `KAUH = 415`; disk split `train = 7,002`, `test = 1,413`, `validation = 1,329`; `Healthy = 1,258`, `COPD = 5,264`, `Pneumonia = 926`, `Others = 2,296`).
* **Active 3-Class Subset (`label < 3`, used in Run 15):** **`7,448` chunks across `193` unique patients**:

| Hospital | Healthy (`0`) Pts (Chunks) | COPD (`1`) Pts (Chunks) | Pneumonia (`2`) Pts (Chunks) | Total Pts | Total Chunks |
|---|---:|---:|---:|---:|---:|
| **ICBHI** | `26` (`139`) | `64` (`3,450`) | `6` (`148`) | **`96`** | **`3,737`** |
| **KAUH** | `35` (`133`) | `11` (`45`) | `5` (`21`) | **`51`** | **`199`** |
| **BRACETS** | `8` (`986`) | `32` (`1,769`) | `6` (`757`) | **`46`** | **`3,512`** |
| **Total (3-Class)** | **`69`** (`1,258`) | **`107`** (`5,264`) | **`17`** (`926`) | **`193`** | **`7,448`** |

---

## 3. Part B — Run 15 Notebook Architecture, Matrices & Exact Dimensions

To replicate Run 15 identically, execute [`run_15_colab_complete_audio_mamba3_pipeline.ipynb`](file:///D:/0_fyp/project_fyp/audio_pipeline/run_15_colab_complete_audio_mamba3_pipeline.ipynb) sequentially from **Cell 1 to Cell 8**. Below is the exact architectural specification from Cell 4.

### 3.1 Exact Layer-by-Layer Tensor Dimensions & Parameter Breakdown

| Stage / Module | Exact Hyperparameters & Operations | Input Shape | Output Shape | Exact Params |
|---|---|---|---|---:|
| **Input** | Loaded `float32` WAV (`16 kHz`, zeroed after `valid_samples`) | — | `(B, 1, 80000)` + `valid_samples (B,)` | `0` |
| **1. `SincConv1d`** | `out_channels=80`, `kernel_size=251`, **`stride=10`**, `padding=0`, Mel init `80.0–2200.0 Hz`, `min_band_hz=20.0`, Hamming window. Mask downsampled via `avg_pool1d(k=251, s=10, p=0)`. | `(B, 1, 80000)` | `(B, 80, 7975)` + `mask (B, 7975)` | **`160`** (`low_raw`: `80`, `band_raw`: `80`) |
| **2. Envelope + `MaskedGlobalChunkNorm`** | `x = torch.log1p(torch.abs(x))`, then global masked mean/variance over `(1, 2)` channels×time (`eps=1e-5`), affine `weight (1,80,1)`, `bias (1,80,1)`, zero-out invalid frames. | `(B, 80, 7975)` | `(B, 80, 7975)` | **`160`** (`320` total for Sinc+Norm) |
| **3. `DualScaleFrontend` (`Fast` + `Slow` CNN)** | **Parallel 3-stage `ResidualConvBlock`** (`Conv1d + BN1d` + `Conv1d(k=1) + BN1d` skip + `LeakyReLU(0.1)`):<br>• **Fast stream (`k=3, s=2, p=1`):** `80 → 48 → 64 → 96`<br>• **Slow stream (`k=9, s=2, p=4`):** `80 → 48 → 64 → 96`<br>• **Concat:** `cat([f3, s3], dim=1)` → `(B, 192, 997)`<br>• **Fusion:** `Conv1d(192→192, k=1, bias=False)` + `BN1d(192)` + `LeakyReLU(0.1)`. Mask `3×` `avg_pool1d(k=5, s=2, p=2)`. | `(B, 80, 7975)` | `(B, 192, 997)` + `mask (B, 997)` | `221,760` *(within `271,104`)* |
| **4. `feature_proj`** | Transpose `(B, 192, 997) → (B, 997, 192)` → `nn.Linear(192, 256, bias=True)` | `(B, 997, 192)` | `(B, 997, 256)` | `49,408` *(CNN+Proj = **`271,104`** exact)* |
| **5. `4× Mamba3ResidualBlock`** | Pre-Norm `nn.RMSNorm(256)` → **Unidirectional `mamba3_ssm.Mamba3`** (`d_model=256, d_state=16, expand=2, headdim=64, is_mimo=True, mimo_rank=1, rope_fraction=0.5`) → `Dropout(0.1)` + residual. *(NO `final_norm` after block 4!)* | `(B, 997, 256)` | `(B, 997, 256)` | **`1,640,640`** (`4 × 410,160`) |
| **6. `MaskedMeanTopKPooling`** | `0.7 * masked_mean + 0.3 * masked_topk_abs(k=32)` across `L=997` valid frames | `(B, 997, 256)` | `emb (B, 256)` + `saliency (B, 997)` | `0` |
| **7. Heads** | `Dropout(0.2)` → `classifier = Linear(256, 3)` + `concept_head = Linear(256, 2)` | `(B, 256)` | `logits (B, 3)`, `concepts (B, 2)` | **`1,285`** (`771` + `514`) |
| **TOTAL MODEL** | **`AudioClassifier`** (`7.30 MB` in FP32; batch speed `~0.160s/batch` on T4 GPU) | `(B, 1, 80000)` | `(B, 3)`, `(B, 2)` | **`1,913,349`** |

---

### 3.2 Exact Internal Matrices & Equations of Each `Mamba3` Block (`409,904` + `256` RMSNorm = `410,160` Params)

Inside every `Mamba3ResidualBlock`, `d_model = 256`, `expand = 2` (`d_inner = 512`), `headdim = p = 64`, **number of heads $H = 512 / 64 = 8$**, **state size $d_{\text{state}} = 16$**, and **MIMO rank $r = 1$**. Exact verified parameter matrices inside `mamba3_ssm.Mamba3`:

| Matrix / Parameter | Exact Shape | Elements | Role in `fast_ssm_scan_mimo` |
|---|---|---:|---|
| `norm.weight` (`RMSNorm`) | `(256,)` | `256` | Pre-normalization of `x: (B, 997, 256)` |
| `in_proj.weight` | `(1084, 256)` | `277,504` | Projects `(B, L, 256)` → `(B, L, 1084)` generating input `x`, gate `z`, `dt`, `trap`, `B_proj`, `C_proj`, `ADT` |
| `B_norm.weight`, `C_norm.weight` | `(16,)`, `(16,)` | `32` | RMS-normalizes `B_proj` & `C_proj` across $d_{\text{state}}=16$ |
| `B_bias`, `C_bias` | `(8, 1, 16)`, `(8, 1, 16)` | `256` | Per-head, per-rank state biases (`(H, r, d_state)`) |
| `mimo_x` | `(8, 1, 64)` | `512` | Input rank-projection matrix `(H, r, p)`: contracts `x (B,L,8,64) → x_r (B,L,8,1)` |
| `mimo_o` | `(8, 1, 64)` | `512` | Output rank-expansion matrix `(H, r, p)`: expands `y_pre (B,L,1,8) → y_out (B,L,8,64)` |
| `dt_bias`, `D` | `(8,)`, `(8,)` | `16` | Per-head time-step bias and skip-connection scalar `(H,)` |
| `out_proj.weight` | `(256, 512)` | `131,072` | Projects gated `d_inner=512` back to `d_model=256` |

#### Exact `fast_ssm_scan_mimo` State Equations & Scan Matrix Shapes (`B=16, L=997`)
1. `x_r`: `einsum('blhp,hrp->blhr', x, mimo_x)` → shape `(16, 997, 8, 1)`
2. `Bx_all`: `einsum('blhr,blrhd->blhd', x_r, B_proj)` → shape `(16, 997, 8, 16)`
3. **Exponential-Trapezoidal Blending:** `tr = sigmoid(trap)`, `blend_all = (1 - tr) * Bx_all + tr * 0.5 * (Bx_all + Bx_prev_all)`, `u_all = dt * blend_all` → `(16, 997, 8, 16)`.
4. **Chunked Parallel Linear Recurrence (`FastLinearRecurrence`, `chunk_size = 32`):**
   * Pads `L = 997` → `1,024` (`N = 32` chunks of `32` steps).
   * Runs intra-chunk Hillis-Steele doubling scan (`step = 1, 2, 4, 8, 16`), inter-chunk scan across `32` chunk endpoints, and combines via `h_full = uc + ac * prev_state.unsqueeze(2)` → sliced to `(16, 997, 8, 16)`.
   * Custom exact reverse scan in `backward()` (`a_rev = flip(decay_shift)`, `r_rev = flip(grad_h)`).
5. **Output:** `y_r = einsum('blrhd,blhd->blrh', C_proj, h_all)`, `y_pre = y_r + D * x_r`, `y_out = einsum('blrh,hrp->blhp', y_pre, mimo_o)` → `(16, 997, 8, 64)`.

---

## 4. Part C — Cross-Validation, Sampling, Augmentations & Training Loop (Cells 5–7)

### 4.1 Patient-Disjoint 5-Fold CV Splitting (3 Folds Executed in Run 15)
* **Function:** `build_patient_disjoint_folds(FULL_META_DF, n_splits=5, num_classes=3, seed=42)`
* **Stratification Key:** `strata = source_dataset + "_" + label` using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped strictly by `patient_id`.
* **Validation Assignment:** Fold `k` sets `Test = fold k`, `Validation = fold ((k % 5) + 1)`, `Train = remaining 3 folds`.
* **`FOLDS_TO_RUN = [1, 2, 3]`** (Seeds: `42, 43, 44`; yields `113` unique unseen test patients across Folds 1–3 with **zero patient overlap**):
  * `Fold 1`: Train `116` pts (`4,484` chunks) | Val `40` pts (`1,579` chunks) | Test `37` pts (`H=14, C=20, P=3`, `1,385` chunks)
  * `Fold 2`: Train `117` pts (`4,435` chunks) | Val `36` pts (`1,434` chunks) | Test `40` pts (`H=15, C=21, P=4`, `1,579` chunks)
  * `Fold 3`: Train `116` pts (`4,413` chunks) | Val `41` pts (`1,601` chunks) | Test `36` pts (`H=10, C=23, P=3`, `1,434` chunks)

### 4.2 Capped Within-Class Patient Sampler (`compute_balanced_sampler_weights`)
* `dampen_power = 0.5` ($w_i \propto 1 / \sqrt{n_{\text{chunks}}(\text{patient}_i)}$), `max_patient_ratio = 8.0` (clipped to `median / sqrt(8)` .. `median * sqrt(8)` within each class), then normalized so every class sums to `1/3` (`Shares = (0.333, 0.333, 0.333)`).
* `WeightedRandomSampler(tr_weights, num_samples=len(tr_weights), replacement=True)`.

### 4.3 Online Training Augmentations (`AudioChunkDataset`, Train Split Only)
Applied strictly over `waveform[..., :valid_samples]` (zero-padded tail reset to `0.0` afterward):
1. **Pneumonia-Only Time-Stretch (`label == 2`, `p = 0.4` inside `fast_pneumonia_augmentation`):** Linear interpolation `rate ~ U(0.90, 1.10)` scaling `valid_samples` (`1` to `80,000`).
2. **Gaussian Noise (`p = 0.5`):** `+ torch.randn_like(valid_audio) * 0.005`.
3. **Random Gain (`p = 0.5`):** `* random.uniform(0.8, 1.2)`.
4. **Non-Wrapping Time Shift (`p = 0.3` if `valid_samples > 4001`):** Shifts within `[0 : valid_samples]` by `shift ~ randint(-4000, 4000)` without circular wrapping.
5. **Safety Clamp:** `clamp(-10.0, 10.0)` and re-zero `[valid_samples:] = 0.0`.

### 4.4 Auxiliary Crackle/Wheeze Targets (`ICBHI_CONCEPTS_B64`)
* Embedded zlib-compressed base64 map of **`920` ICBHI recordings** (`bit 0 = has_crackle`, `bit 1 = has_wheeze` per chunk).
* Active (`concept_mask = 1.0`) **only** on `source_dataset == "ICBHI"` (`concept_mask = 0.0` on KAUH and BRACETS).

### 4.5 Exact Optimization, Loss & Checkpoint Rules
| Hyperparameter | Exact Value |
|---|---|
| `BATCH_SIZE` | `16` (`num_workers=2`, `pin_memory=True`, `persistent_workers=True`, `prefetch_factor=4`) |
| `TOTAL_EPOCHS` | `25` |
| `optimizer` | `AdamW(lr=1e-4)`, `weight_decay=0.1` (and `0.0` on `ndim <= 1` or names matching `bias`, `norm`, `A_log`, `D_param`, `dt_bias`, `B_bias`, `C_bias`, `low_raw`, `band_raw`) |
| `scheduler` | `CosineAnnealingLR(T_max=25, eta_min=1e-6)` |
| **Loss Function** | `CrossEntropyLoss(label_smoothing=0.05) + 0.2 * masked_BCEWithLogitsLoss(clogits, concept_target)` |
| **Gradient Clipping** | `clip_grad_norm_(model.parameters(), max_norm=1.0)` |
| **Best Model Rule** | Highest `0.7 * Val_AUROC + 0.3 * Val_Macro_F1` starting at **`epoch >= 8` (`WARMUP_EPOCHS`)** |
| **Hierarchical Evaluation** | `Chunk logits` → mean per `(patient, recording, channel)` → mean per `(patient, recording)` → mean per `patient` → `softmax(float64)` |
| **Validation Calibration (`tau*`)** | Grid search `tau in np.linspace(0.10, 0.60, 51)` strictly on **Validation patient probs**: predict `Pneumonia (2)` if `P[2] >= tau`, else `argmax(P[:2])`; break ties by `(macro_f1, pneu_f1, -abs(tau - 0.30))`. |

---

## 5. Reference Benchmarks to Verify Successful Replication

When your replicated run finishes (~`70.0 min` total on Tesla T4; `~23 min/fold`), verify your outputs against Run 15's exact ground-truth numbers in [`final_unseen_test_results.txt`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/final_unseen_test_results.txt):

| Check | Exact Expected Run 15 Value |
|---|---|
| **Total Trainable Params** | `1,913,349` (`Sinc=320`, `CNN+Proj=271,104`, `Mamba=1,640,640`, `Heads=1,285`) |
| **Best Overall Checkpoint** | `fold_3` Epoch `23` (`ValScore = 0.8396`); Fold 1 best `Ep 10`, Fold 2 best `Ep 15` |
| **Pooled Argmax (`113` pts)** | **Acc = `78.76%` (`89/113`) | Macro-F1 = `0.6526` | AUROC = `0.8896`** (`H=87.18%, C=81.25%, P=30.00%`) |
| **Pooled Val-Calib (`tau*`)** | **Acc = `75.22%` (`85/113`) | Macro-F1 = `0.6648` | AUROC = `0.8896`** (`H=76.92%, C=76.56%, P=60.00%`) |
| **Cross-Hospital Argmax** | `BRACETS = 23/26 (88.46%)` | `ICBHI = 46/53 (86.79%)` | `KAUH = 20/34 (58.82%)` |
| **Saved Result Archive** | `fyp_audio_mamba3_complete_results.zip` (`~55.2 MB`, `22` files including `checkpoints/fold_{1..3}_{best,final}.pth` & `fold_{1..3}_oof.json`) |
