# Run 1: Initial FP32 Mamba-3 Baseline Experiment

**Document Type:** Run Analysis & Retrospective  
**Experiment Identifier:** Run 1 (Initial Baseline Run)  
**Execution Date:** 2026-10-10  
**Hardware Environment:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), CUDA 12.8, PyTorch 2.11.0+cu128  

---

## 1. System Configuration, Architecture & Pipeline Parameters

### 1.1 Model Architecture
The model evaluated in this run was the initial prototype of the **AudioClassifier**, integrating a learned time-domain filter frontend, multi-stage residual convolutional feature extractors, bidirectional State-Space sequence modeling, and a linear classification head:

- **Frontend (SincNet):**
  - Input: Raw single-channel audio waveform sampled at 16,000 Hz, windowed into 5.0-second chunks ($80,000$ samples).
  - Architecture: Learnable parameterized band-pass filter bank (`SincConv1d`) initialized along the Mel frequency scale.
  - Channels: $80$ band-pass filters, kernel size $251$, stride $10$.
  - Normalization: 1D Batch Normalization (`BatchNorm1d(80)`).
  - Trainable parameters: $320$.

- **Convolutional Feature Compression:**
  - Three sequential `ResidualConvBlock` stages with stride-2 1D convolutions and $1\times 1$ skip-connection projections:
    - Block 1: Channels $80 \rightarrow 96$, kernel size $5$, stride $2$ ($46,464$ parameters).
    - Block 2: Channels $96 \rightarrow 128$, kernel size $5$, stride $2$ ($74,240$ parameters).
    - Block 3: Channels $128 \rightarrow 192$, kernel size $5$, stride $2$ ($148,224$ parameters).
  - Linear Feature Projection: Maps $192 \rightarrow 256$ dimensions ($49,408$ parameters).

- **Sequence Modeling (Mamba-3 Blocks):**
  - Architecture: 4 cascaded `Mamba3ResidualBlock` layers operating over the downsampled sequence length ($T = 997$, $D = 256$).
  - Internal Dimensions: $d_{\text{model}} = 256$, state dimension $d_{\text{state}} = 16$, expansion factor $E = 2$, head dimension $d_{\text{head}} = 64$.
  - Input/Output Mode: **MIMO Mode** with `mimo_rank = 4`.
  - Trainable parameters: $1,754,304$ (accounting for $84.6\%$ of the entire network).

- **Classification Head:**
  - Masked Mean Pooling across the temporal dimension, ignoring zero-padded suffix frames.
  - Linear layer: `nn.Linear(256, 4)` ($1,028$ parameters).
  - Total Network Parameters: **$2,073,988$ trainable parameters** (approximately $7.91\text{ MB}$ in FP32 storage).

### 1.2 Training Hyperparameters & Pipeline Setup
- **Optimizer:** AdamW ($\beta_1 = 0.9, \beta_2 = 0.999$, $\epsilon = 10^{-8}$).
- **Base Learning Rate:** Fixed flat $1 \times 10^{-4}$ (no learning rate scheduler).
- **Weight Decay:** $1 \times 10^{-2}$.
- **Loss Function:** PyTorch `CrossEntropyLoss` with inverse-frequency class weights computed at the patient level:
  - Computed Class Weights: `Healthy: 1.2222`, `COPD: 0.4889`, `Pneumonia: 5.5000`, `Others: 1.0476`.
- **Batch Size:** $16$ (configured in "Eco Mode" with `time.sleep(0.5)` per batch to limit laptop thermal soak).
- **Gradient Clipping:** Maximum $L_2$ norm threshold of $1.0$.
- **Total Training Duration:** $50$ epochs.
- **Regularization:** Zero dropout ($p = 0.0$).
- **Data Augmentation:** None (raw waveforms passed unchanged each epoch).

### 1.3 Dataset Snapshot Used in Run 1
- **Metadata File:** `metadata.csv` containing $3,957$ rows.
- **Underlying Audio Files:** Only $1,125$ physical `.wav` files existed on disk due to a preprocessing filename collision bug. The CSV referenced the same $1,125$ files repeatedly ($2,832$ duplicate metadata entries).

---

## 2. Experimental Results & Performance Metrics

### 2.1 Training and Validation Trajectory Across 50 Epochs
- **Epoch 01:** Train Loss: $24.7714$ | Valid Loss: $26.5809$ | Val Macro-F1: $0.1600$ | Val AUROC: $0.4571$ | Val Acc: $42.11\%$
- **Epoch 10:** Train Loss: $4.8122$ | Valid Loss: $18.3411$ | Val Macro-F1: $0.2105$ | Val AUROC: $0.6210$ | Val Acc: $47.37\%$
- **Epoch 18 (Best Checkpoint):** 
  - Train Loss: $3.1204$ | Valid Loss: $4.6183$
  - Validation Macro-F1: **$0.5842$**
  - Validation AUROC: **$0.8498$**
  - Validation Accuracy: **$52.63\%$** ($10/19$ patients)
  - Validation Class Performance:
    - Healthy: Sensitivity: $0.0000$ | Specificity: $1.0000$
    - COPD: Sensitivity: $0.8889$ | Specificity: $0.6000$
    - Pneumonia: Sensitivity: $1.0000$ | Specificity: $0.7222$
    - Others: Sensitivity: $0.2000$ | Specificity: $1.0000$
- **Epoch 19 to 50:** Train loss smoothly dropped down to $0.6912$, but validation loss spiked violently (surging to $44.2$ and oscillating between $10$ and $40$).

### 2.2 Unseen Held-Out Test Set Results (Evaluating Epoch 18 Checkpoint)
At the conclusion of the 50 epochs, the best checkpoint saved at Epoch 18 was loaded and evaluated on the completely unseen $19$-patient test set:

```text
============================================================
============ FINAL UNSEEN TEST SET RESULTS ============
============================================================
  Test Patient-Level Macro-F1 : 0.1800
  Test AUROC Score            : 0.7625
  Test Overall Accuracy       : 47.37% (9 / 19 patients)

  Class         | Sens.   | Spec.   | Confusion (Predicted)
  Healthy       | 0.0000  | 1.0000  | [ 0  1  3  0 ]
  COPD          | 0.9000  | 0.3333  | [ 0  9  1  0 ]
  Pneumonia     | 0.0000  | 0.7778  | [ 0  1  0  0 ]
  Others        | 0.0000  | 1.0000  | [ 0  4  0  0 ]
============================================================
```

---

## 3. What Was Wrong With Run 1?

1. **Extreme Generalization Failure (Severe Overfitting):**
   Although the training loss decreased cleanly from $24.77$ down to $0.69$, and the validation Macro-F1 peaked at $0.5842$, performance collapsed when exposed to the unseen test set: Macro-F1 plummeted to **$0.1800$**, with zero sensitivity for Healthy, Pneumonia, and Others.
2. **Failure to Detect Healthy and Non-COPD Diseases:**
   Out of $4$ healthy test patients, $0$ were diagnosed as healthy ($1$ predicted as COPD, $3$ predicted as Pneumonia). The single Pneumonia test patient was misdiagnosed as COPD. All $4$ "Others" patients were misdiagnosed as COPD.
3. **Erratic Validation Loss Instability:**
   Validation loss oscillated wildly between $4.6$ and $44.2$, indicating that model updates were taking excessively large gradient steps that repeatedly threw the network out of stable minima.

---

## 4. Why Was It Wrong? (Detailed Root-Cause Analysis)

### 4.1 The Metadata CSV Duplication & Overwriting Defect
The preprocessing script `run_pipeline.py` constructed chunk filenames using:
```python
out_filename = f"{patient_id}_{recording_id}_{ch_id}_chunk{chunk_idx:03d}.wav"
```
Because `chest_location` (e.g., `Al` vs `Pr`), `acquisition_mode`, and `equipment` were omitted from the output pattern, recordings taken at different body locations for the same patient session generated identical file paths and silently overwrote each other on disk. 
Meanwhile, the loop continued to append rows to `metadata.csv`. This resulted in **$3,957$ metadata rows pointing to only $1,125$ unique audio files**. The network was repeatedly shown identical acoustic signals multiple times per epoch, causing severe memorization of stethoscope noise profiles.

### 4.2 The Header Parsing Mismatch
In `dataset.py`, metadata loading was written as:
```python
self.metadata = pd.read_csv(metadata_path, names=column_names)
```
Because the CSV already had a textual header, omitting `header=0` caused pandas to parse the column header string (`"filename"`, `"patient_id"`, etc.) as patient row 0. Conversely, `metrics.py` read the file with `header=0`. This introduced an off-by-one data misalignment between the class-weighting code and the DataLoader.

### 4.3 Total Absence of Neural Regularization & Augmentation
With $2,073,988$ parameters and only $88$ distinct training patients, the model had massive capacity relative to the small sample size. Because there was **$0\%$ dropout** and **no data augmentation**, the model was not penalized for memorizing patient-specific artifacts rather than genuine pulmonary pathology.

### 4.4 Flat Learning Rate Schedule
The learning rate was maintained at a constant $1 \times 10^{-4}$ across all 50 epochs. In medical classification with class weights as large as $5.5$ for rare classes, a large learning rate in later epochs causes weight updates to overshoot the minimum, explaining the severe validation loss spikes.

### 4.5 Excess Mamba-3 Capacity (`mimo_rank = 4`)
The initial implementation hardcoded `mimo_rank = 4`, whereas the architectural roadmap explicitly prescribed a SISO / rank-1 baseline for the initial FP32 experiments to avoid unnecessary parameter bloat.

---

## 5. What Was Done to Fix It for Run 2?

To address every issue identified in Run 1, the following remedial actions were engineered:

1. **Preprocessing Pipeline Overhaul & Dataset Regeneration:**
   Updated `run_pipeline.py` to embed the complete anatomical and hardware signature into the chunk filename:
   ```python
   out_filename = f"{patient_id}_{recording_id}_{chest_location}_{acquisition_mode}_{equipment}_{ch_id}_chunk{chunk_idx:03d}.wav"
   ```
   Completely purged `data_processed/` and reprocessed all $920$ raw source recordings. A strict verification audit verified that exactly **$3,957$ unique physical `.wav` files** were generated, matching $3,957$ unique rows in `metadata.csv` with zero duplicate names, zero missing files, and zero patient leakage across splits.
2. **Fixed Header Parsing:**
   Added `header=0` to `dataset.py` line 29 to ensure consistent column alignment across all scripts.
3. **Introduced Dynamic Data Augmentation:**
   Injected an on-the-fly augmentation block inside `AudioChunkDataset.__getitem__` (active exclusively during the training split):
   - $50\%$ probability of Gaussian white noise injection ($\sigma = 0.005$).
   - $50\%$ probability of random gain scaling ($0.8\times$ to $1.2\times$).
   - $30\%$ probability of time-shifting ($\pm 0.25$ seconds, or $\pm 4,000$ samples).
4. **Added Neural Dropout:**
   Added `nn.Dropout(p=0.3)` in `AudioClassifier` immediately before the linear classification head.
5. **Adjusted Mamba-3 Capacity:**
   Reduced `mimo_rank` from $4$ down to $1$ across `AudioEncoder`, `Mamba3ResidualBlock`, and `train_audio.py`, reducing model parameters from $2,073,988$ down to **$1,960,324$**.
6. **Integrated Cosine Annealing Learning Rate Scheduler:**
   Added `torch.optim.lr_scheduler.CosineAnnealingLR` with $T_{\text{max}} = 50$ epochs and $\eta_{\text{min}} = 1 \times 10^{-6}$ to smoothly decay step sizes and eliminate validation loss bouncing.
7. **Automated Logging & Visual Reporting Infrastructure:**
   Built `TerminalLogger` to tee all stdout to `complete_audio_model_train_run_1.txt`, automated test result logging to `final_unseen_test_results.txt`, and added automatic generation of high-resolution loss and Macro-F1 curves in `graphs/`.
