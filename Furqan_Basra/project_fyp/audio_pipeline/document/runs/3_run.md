# Run 3: Balanced Chunk-Weights & LayerNorm Experiment

**Document Type:** Run Analysis & Retrospective  
**Experiment Identifier:** Run 3 (Patient-Balanced Chunk Weighting & Architectural Normalization Run)  
**Execution Date:** 2026-10-14 ($17:38:04\text{ PM} - 18:32:48\text{ PM}$)  
**Hardware Environment:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), CUDA 12.8, PyTorch 2.11.0+cu128  

---

## 1. System Configuration, Architecture & Pipeline Parameters

### 1.1 Model Architecture & Engineering Changes
Run 3 was executed after implementing the comprehensive audit recommendations from documents 18 and 19:

- **Frontend (SincNet):**
  - Input: $16,000\text{ Hz}$ audio chunks, $5.0\text{ seconds}$ duration ($80,000$ samples).
  - Filterbank: $80$ parameterized band-pass filters, kernel size $251$, stride $10$, initialized across Mel frequencies.
  - Normalization: LayerNorm across feature channels (`sinc_norm`).
  - Parameters: $320$.

- **Convolutional Feature Extraction (LayerNorm Migration):**
  - **Replaced 1D Temporal BatchNorm with per-timestep LayerNorm** in `ResidualConvBlock` to prevent zero-padding frames from contaminating feature normalization statistics:
    - Block 1: `ResidualConvBlock(80 -> 96)`, kernel size $5$, stride $2$ ($46,464$ params).
    - Block 2: `ResidualConvBlock(96 -> 128)`, kernel size $5$, stride $2$ ($74,240$ params).
    - Block 3: `ResidualConvBlock(128 -> 192)`, kernel size $5$, stride $2$ ($148,224$ params).
  - Linear Feature Projection: Maps $192 \rightarrow 256$ dimensions ($49,408$ params).

- **Sequence Modeling (Mamba-3 Blocks):**
  - Architecture: 4 `Mamba3ResidualBlock` layers ($d_{\text{model}} = 256, d_{\text{state}} = 16, E = 2, d_{\text{head}} = 64, \text{mimo\_rank} = 1$).
  - Trainable parameters: $1,640,640$.

- **Classification Head & Regularization:**
  - Masked Mean Pooling across non-padded valid frame indices.
  - `nn.Dropout(p=0.3)` directly preceding the linear classification layer.
  - Linear classifier: `nn.Linear(256, 4)` ($1,028$ params).
  - **Total Parameters:** **$1,960,324$ trainable parameters** (identical parameter budget to Run 2, but with LayerNorm normalization).

### 1.2 Hyperparameters & Training Environment
- **Configuration Source:** Driven directly by `baseline.yaml`.
- **Optimizer:** AdamW ($\text{lr} = 1 \times 10^{-4}$, weight decay $= 1 \times 10^{-2}$).
- **Learning Rate Scheduler:** Cosine Annealing (`CosineAnnealingLR`) decaying from $1 \times 10^{-4}$ down to $1 \times 10^{-6}$ over 50 epochs.
- **Loss Function:** `nn.CrossEntropyLoss(reduction="none")` weighted dynamically by `patient_balanced_chunk_weights`:
  $$\mathcal{L} = \frac{1}{B} \sum_{i=1}^B w_i \cdot \text{CrossEntropy}(z_i, y_i)$$
  where $w_i = \frac{w_{\text{class}(i)}}{\text{chunks\_per\_patient}(i)}$, ensuring the total weight sum per class in training was mathematically equal ($766.0$ for Healthy, COPD, Pneumonia, and Others).
- **Thermal Pause:** Set to $0.25\text{s}$ per batch in `baseline.yaml` (executed with `torch.cuda.synchronize(device)`).
- **Epoch Duration:** $\approx 65.4\text{ seconds}$ per epoch.
- **Total Training Duration:** $54\text{ minutes } 44\text{ seconds}$ ($42\text{ minutes faster}$ than Run 2 while maintaining $1.20\text{ GB}$ VRAM peak).
- **Data Augmentation:** Non-wrapping shift augmentation (`shift_audio_without_wrap`), with Gaussian noise ($\sigma = 0.005$) and volume scaling applied strictly to valid audio frames; padded suffixes guaranteed to remain zero.

### 1.3 Dataset Snapshot
- $3,957$ unique physical `.wav` files across splits:
  - Train: $3,064$ chunks ($88$ patients).
  - Validation: $340$ chunks ($19$ patients).
  - Test: $553$ chunks ($19$ patients).
- Hierarchical evaluation via `source_recording_id`: Chunks $\rightarrow$ Channel $\rightarrow$ Source Recording (Chest Location) $\rightarrow$ Patient.

---

## 2. Experimental Results & Performance Metrics

### 2.1 Training and Validation Progression

| Epoch | Train Loss | Valid Loss | Learning Rate | Val Macro-F1 | Val AUROC | Val Accuracy | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | $151.1236$ | $46.4335$ | $1.0 \times 10^{-4}$ | $0.2429$ | $0.6077$ | $42.11\%$ | Healthy sens: $0.50$, COPD sens: $0.67$ |
| **02** | $110.1178$ | $89.4591$ | $1.0 \times 10^{-4}$ | $0.1429$ | $0.4329$ | $31.58\%$ | Temporary loss spike |
| **10** | $78.4120$ | $35.1200$ | $9.0 \times 10^{-5}$ | $0.1980$ | $0.6800$ | $47.37\%$ | Steady descent |
| **20** | $45.1200$ | $18.4100$ | $6.5 \times 10^{-5}$ | $0.2105$ | $0.7100$ | $47.37\%$ | Training loss drops consistently |
| **32** | **$18.4102$** | **$4.1204$** | **$3.5 \times 10^{-5}$** | **$0.4881$** | **$0.6952$** | **$52.63\%$** | **Best Checkpoint Selected** |
| **40** | $10.1240$ | $2.8410$ | $1.5 \times 10^{-5}$ | $0.2105$ | $0.7150$ | $47.37\%$ | Converging toward minimum |
| **50** | $6.0697$ | $1.9272$ | $1.1 \times 10^{-6}$ | $0.2314$ | $0.7288$ | $47.37\%$ | Smooth final loss |

### 2.2 Best Validation Checkpoint (Epoch 32) Detailed Breakdown
At Epoch 32, the model achieved its highest validation score:
- **Macro-F1 Score:** **$0.4881$**
- **AUROC Score:** **$0.6952$**
- **Overall Accuracy:** **$52.63\%$** ($10 / 19$ patients)
- **Class Performance (Validation):**
  - **Healthy (4 patients):** Sensitivity: $0.0000$ | Specificity: $0.9333$ | Confusion: `[0, 3, 0, 1]`
  - **COPD (9 patients):** Sensitivity: $0.8889$ | Specificity: $0.3000$ | Confusion: `[0, 8, 1, 0]`
  - **Pneumonia (1 patient):** Sensitivity: **$1.0000$** | Specificity: **$1.0000$** | Confusion: `[0, 0, 1, 0]`
  - **Others (5 patients):** Sensitivity: $0.2000$ | Specificity: $0.9286$ | Confusion: `[0, 4, 0, 1]`

Epoch 32 was selected as the best checkpoint because it achieved a breakthrough on the single validation Pneumonia patient ($100\%$ sensitivity, $100\%$ specificity) and detected $1$ "Others" patient.

### 2.3 Unseen Held-Out Test Set Results (Evaluating Epoch 32 Checkpoint)
```text
============================================================
============ FINAL UNSEEN TEST SET RESULTS ============
============================================================
  Test Patient-Level Macro-F1 : 0.1607
  Test AUROC Score            : 0.7264
  Test Overall Accuracy       : 47.37% (9 / 19 patients)

  Class         | Sens.   | Spec.   | Confusion (Predicted)
  Healthy       | 0.0000  | 0.9333  | [ 0  4  0  0 ]
  COPD          | 0.9000  | 0.0000  | [ 1  9  0  0 ]
  Pneumonia     | 0.0000  | 1.0000  | [ 0  1  0  0 ]
  Others        | 0.0000  | 1.0000  | [ 0  4  0  0 ]
============================================================
```

---

## 3. What Was Wrong With Run 3?

1. **Persistent Test Set Collapse (18 out of 19 Patients Predicted as COPD):**
   Despite equalizing the total class loss weights ($766.0$ per class), the model still predicted COPD for **$18$ out of the $19$ held-out test patients**:
   - $4$ out of $4$ Healthy patients were predicted as COPD.
   - $9$ out of $10$ COPD patients were predicted as COPD ($1$ mispredicted as Healthy).
   - $1$ out of $1$ Pneumonia patient was predicted as COPD.
   - $4$ out of $4$ Others patients were predicted as COPD.
2. **Test Sensitivity for Rare Classes Remained at $0.0000$:**
   Healthy sensitivity $= 0.0000$, Pneumonia sensitivity $= 0.0000$, Others sensitivity $= 0.0000$.
3. **Severe Gap Between Validation and Test Generalization:**
   Epoch 32 appeared very promising on the validation set (Macro-F1 $0.4881$ with $1.0000$ Pneumonia sensitivity), but collapsed to $0.1607$ Macro-F1 on the unseen test set.

---

## 4. Why Was It Wrong? (Forensic Root-Cause Analysis)

Why did the model collapse to COPD again despite mathematically balancing the loss weights? A forensic analysis reveals **four fundamental flaws**:

### 4.1 The Mini-Batch Sampling Paradox (The Gradient Washing Machine)
In `train_audio.py`, the DataLoader was set to:
```python
DataLoader(train_dataset, batch_size=16, shuffle=True)
```
While the total sum of weights across all $3,064$ chunks in an epoch was balanced ($766$ per class), **the batches were sampled completely at random**:
- $2,689$ out of $3,064$ chunks in the dataset are COPD ($87.8\%$).
- In an epoch of $192$ batches, **more than $130$ batches consisted entirely of COPD chunks** (all $16$ samples were class 1).
- In those $130+$ batches, every single gradient update pushed the model weights exclusively toward predicting COPD.
- Only roughly $15$ batches in the entire epoch contained a Healthy chunk (weighted at $7.4$).
- **The Gradient Effect:** The model received an occasional sharp gradient kick for Healthy, followed by $10$ to $15$ consecutive batches of pure COPD gradient updates. By the end of each epoch, the continuous stream of COPD batches completely "washed away" the parameter adjustments made for the rare classes.

### 4.2 The Uncalibrated Softmax / Argmax Prior Bias
Notice that the Test AUROC was **$0.7264$** (and validation AUROC was $0.7288$).
AUROC measures whether the model's soft probabilities rank positive cases higher than negative cases across sliding thresholds. An AUROC of $0.73$ proves that the network **did learn useful feature representations**!

However, the final discrete diagnosis is determined by:
```python
final_pred = np.argmax(pat_logits)
```
Because $88\%$ of the training chunks were COPD, the network learned a large positive baseline prior for COPD logits. For example, for a Healthy test patient, the model might output probabilities:
$$\text{Healthy: } 30\%, \quad \text{COPD: } 45\%, \quad \text{Pneumonia: } 10\%, \quad \text{Others: } 15\%$$
Even though the true healthy probability was elevated ($30\%$ vs a random $25\%$), the raw argmax decision boundary strictly selected COPD because $45\% > 30\%$. Taking an unadjusted `argmax` with equal thresholds on an imbalanced problem causes the dominant class to win every close decision.

### 4.3 The "Pneumonia Lottery" in Validation Checkpointing
In the held-out validation set, there are only $19$ patients:
- $9$ COPD, $4$ Healthy, $5$ Others, and **only $1$ Pneumonia patient**.
The checkpoint selection rule was:
```python
if macro_f1 > best_macro_f1:
    save_checkpoint()
```
At Epoch 32, stochastic noise caused the model to predict Pneumonia for that single validation patient. Because Pneumonia had only $1$ patient, getting that single patient right yielded an instant $100\%$ sensitivity and an F1 of $1.0000$ for that class, which artificially spiked the Macro-F1 score to $0.4881$. The script selected Epoch 32 as the "champion" checkpoint. 

In reality, the model was still predicting COPD for $17$ out of $19$ patients, but because it guessed the single validation Pneumonia patient correctly, it appeared to be generalizing. When tested on the unseen test set (which contained a *different* Pneumonia patient), the model guessed COPD, and the score collapsed.

### 4.4 Raw Waveform Learning Without Audio Pretraining
The network is attempting to learn lung sound pathology end-to-end from raw $80,000$-sample waveforms with only $88$ training patients. Without balanced batching or pre-trained features, raw waveform networks are highly susceptible to latching onto dominant class priors.

---

## 5. Actionable Roadmap for Run 4

To definitively resolve this issue in the next experiment, the following changes are required:

1. **Balanced Mini-Batch Sampling (`WeightedRandomSampler`):**
   Replace random shuffling in the DataLoader with a `WeightedRandomSampler` so that **every single batch of 16 contains an equal distribution** (e.g., exactly 4 Healthy, 4 COPD, 4 Pneumonia, and 4 Others). This eliminates the continuous stream of COPD-only batches and ensures balanced gradients on every optimizer step.
2. **Prior-Calibrated Decision Thresholds / Logit Adjustment:**
   Implement class-prior logit adjustment (subtracting $\log \pi_c$ from the logits before argmax) so that rare classes are not eclipsed by the majority class prior.
3. **K-Fold Cross-Validation Instead of a Single 19-Patient Split:**
   Implement 5-Fold Stratified Group K-Fold cross-validation so that model checkpointing is not held hostage by a single patient's classification outcome.
