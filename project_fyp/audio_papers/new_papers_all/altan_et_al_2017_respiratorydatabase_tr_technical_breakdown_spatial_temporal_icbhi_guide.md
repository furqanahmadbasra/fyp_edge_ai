# Technical Verification & Reproduction Guide: Multimedia Respiratory Database (`RespiratoryDatabase@TR`): Auscultation Sounds and Chest X-rays (Altan et al., 2017 / arXiv 2021)

> **Critical Verification Notice (Metadata & Scope Corrections)**
> Before implementing any pipeline or citing this paper in your FYP thesis, note several major discrepancies between the reference metadata provided in your prompt and the **actual verified paper**:
>
> 1. **Venue, Year & DOI Mismatch:**
>    - The DOI in your prompt (`10.1016/j.imu.2023.101188`) belongs to an unrelated COVID-19 hospital mortality paper: *"Machine learning models for predicting severe COVID-19 outcomes in hospitals"*, *Informatics in Medicine Unlocked*, Vol. 37, 2023, Article 101188 (`PMID: 36742350`, `PMCID: PMC9890886`).
>    - The **actual verified paper** is titled **"Multimedia Respiratory Database (RespiratoryDatabase@TR): Auscultation Sounds and Chest X-rays"**, authored by **Gökhan Altan, Yakup Kutlu, Yusuf Garbi, Adnan Özhan Pekmezci, and Serkan Nural**, published in ***Natural and Engineering Sciences (NESciences)***, **Volume 2, Number 3, pp. 59–72, October 30, 2017**, with **DOI: `https://doi.org/10.28978/nesciences.349282`**, and archived on arXiv as **`arXiv:2101.10946`** (January 21, 2021).
> 2. **Paper Type (Clinical Database & Acquisition Paper — NOT a Classifier Paper):**
>    - This paper introduces the **RespiratoryDatabase@TR** multimedia clinical database and its **Computer-Assisted Medical Interface (CMI)** acquisition software. It does **not** train a 1D-CNN classifier or report a *"78.2% diagnostic accuracy across Asthma, COPD, and Healthy controls"*.
>    - Consequently, Sections 4, 5, and 6 explicitly state `"Not reported (Dataset & Acquisition Paper — no machine learning model is trained in this paper)"` for the original paper, and then provide a clearly labeled **Recommended Multi-Point Spatial-Temporal 1D-CNN Blueprint** showing how to leverage the paper's **anatomical chest-zone auscultation insight** on your **ICBHI 2017** FYP dataset!
> 3. **Strict Grounding Policy:** Every detail explicitly verified from the full published paper (`NESciences 2017, 2(3): 59–72` / `arXiv:2101.10946`) is reported verbatim. All recommended ML architectures, hyperparameters, and ICBHI adaptation steps are explicitly labeled as **Recommended Default (Not in Paper)**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details
| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Verified Title** | Multimedia Respiratory Database (RespiratoryDatabase@TR): Auscultation Sounds and Chest X-rays | NESciences / `arXiv:2101.10946` |
| **Complete Author List** | Gökhan Altan, Yakup Kutlu, Yusuf Garbi, Adnan Özhan Pekmezci, Serkan Nural | NESciences / DergiPark |
| **Affiliations** | Mustafa Kemal University (Hatay), Iskenderun Technical University (Hatay), and Antakya State Hospital (Hatay), Turkey | Full-Text PDF |
| **Publication Dates** | Received: July 8, 2017 \| Accepted: October 17, 2017 \| **Published: October 30, 2017** (arXiv deposit: January 21, 2021) | NESciences / arXiv |
| **Journal / Venue** | *Natural and Engineering Sciences (NESciences)*, Vol. 2, No. 3, pp. 59–72 | Verified |
| **DOI** | `https://doi.org/10.28978/nesciences.349282` | Verified |
| **Official Links** | DergiPark: `https://dergipark.org.tr/en/pub/nesciences/article/349282` \| arXiv: `https://arxiv.org/abs/2101.10946` | Verified |
| **Public Dataset Portal** | Mendeley Data (COPD Subset): `https://data.mendeley.com/datasets/p9z4h98s6j/1` (`DOI: 10.17632/p9z4h98s6j.1`) | Verified |
| **Funding** | Scientific and Technological Research Council of Turkey (**TÜBİTAK-116E190**) | Paper Acknowledgements |
| **Official GitHub Repository** | None linked (*Not reported*) | Verified |

### Research Objective & Clinical Scope
The authors address a critical bottleneck in biomedical respiratory signal research: the lack of **multi-modal, synchronously recorded, clinician-validated respiratory databases** that pair multi-point lung/heart auscultation with gold-standard clinical diagnostics. To solve this, they construct **RespiratoryDatabase@TR** and a **Computer-Assisted Medical Interface (CMI)** at Antakya State Hospital, collecting:
1. **12-Channel Synchronous Lung Sounds:** Recorded simultaneously from paired left and right anatomical zones across both the anterior chest wall and posterior back using **two 3M Littmann 3200 digital stethoscopes**.
2. **4-Channel Heart Sounds:** Recorded across the 4 classical cardiac auscultation valves (aortic, pulmonary, tricuspid, mitral) to support cardiopulmonary analysis.
3. **Chest X-Rays (Radiography):** Lung-centered chest radiographs identifying airway obstructions, fluid concentration, and inflammation.
4. **Pulmonary Function Tests (PFT / Spirometry):** Spirometric curves and clinical variables (FEV1, FVC, FEV1/FVC) recorded **without bronchodilator medication**, used to stage COPD across **5 GOLD levels (`COPD0`–`COPD4`)**.
5. **St. George's Respiratory Questionnaire (`SGRQ-C`):** Patient-reported symptom and quality-of-life clinical variables.

### Target Cohort & Clinical Labels
- **Total Subjects in Original 2017 Release:** **75 subjects**:
  - **30 healthy subjects** (controls)
  - **45 subjects with pulmonary diseases** (including **asthma**, **COPD** staged across 5 levels `COPD0`–`COPD4`, and **bronchitis**)
- **Ground-Truth Clinical Validation:** Every recording and patient diagnosis is **validated and labeled by two pulmonologists** jointly evaluating the subject's **chest X-ray, PFT/spirometry, and auscultation sounds**.

### Main Contributions & Known Limitations
- **Main Contributions:**
  - Introduces **synchronous left–right lung auscultation** using two digital stethoscopes, enabling direct bilateral spatial-temporal asymmetry analysis between left and right lungs.
  - Bridges acoustic signals with **chest X-rays, spirometry (PFT), and SGRQ-C** in a unified clinical CMI platform.
  - Provides **12 anatomically standardized auscultation channels** per subject, capturing upper, middle, lower lung, and costophrenic angle zones.
- **Known Limitations:**
  - **No Built-In ML Benchmark:** The 2017 paper itself does not evaluate machine learning or deep learning models (subsequent papers by Altan & Kutlu, e.g., *IEEE JBHI* 2019 and *TÜBİTAK* 2020, trained models on this dataset).
  - **Small Cohort Size (75 Subjects; 41 COPD Subjects in Mendeley V1):** Small patient counts create high risk of overfitting unless strict subject-disjoint cross-validation is enforced.
  - **Original Web Portal Offline:** The paper's original portal (`www.respiratorydatabase.com`) is no longer active; researchers access the COPD subset via Mendeley Data (`10.17632/p9z4h98s6j.1`).

---

## 2. Dataset & Preprocessing Pipeline

### A. Original `RespiratoryDatabase@TR` Data Format vs. ICBHI 2017

#### 1. Verified `RespiratoryDatabase@TR` Acquisition & File Format
- **Recording Equipment:** Two **3M Littmann 3200 Digital Stethoscopes** operated synchronously on the left and right sides of the chest/back.
- **Native File Format & Conversion:**
  - Raw auscultation files are initially saved in the Littmann **`.zsa`** proprietary format (storing auscultation parameters, subject metadata, and acoustic waveforms).
  - All `.zsa` files are converted into standard **`.wav` (waveform audio)** files at a **sampling frequency of 4,000 Hz** using the **Littmann API**.
- **Anatomical Channel Map (16 Channels Total per Subject):**
  - **12 Lung Sound Channels (6 Left: `L1–L6`, 6 Right: `R1–R6`):** Covering **upper lung, middle lung, lower lung, and costophrenic angle** regions on the **posterior** (back) and **anterior** (chest) walls.
  - **4 Heart Sound Channels:** **Aortic, Pulmonary, Tricuspid, and Mitral** areas.
- **Recording Duration:** Minimum **17 seconds** per channel (capturing multiple full respiratory cycles).

#### 2. Mapping Spatial Auscultation Structure to Your FYP Dataset (**ICBHI 2017**)
While `RespiratoryDatabase@TR` records 12 synchronized channels per patient, **ICBHI 2017** records **single-channel** lung sounds across **7 anatomical chest locations** encoded directly in every `.wav` filename:
- **ICBHI Filename Schema:** `<PatientID>_<RecordingIndex>_<ChestLocation>_<AcquisitionMode>_<Equipment>.wav`
- **ICBHI 7 Anatomical Chest Locations (`<ChestLocation>`):**
  1. `Tc` — Trachea
  2. `Al` — Anterior Left
  3. `Ar` — Anterior Right
  4. `Pl` — Posterior Left
  5. `Pr` — Posterior Right
  6. `Ll` — Lateral Left
  7. `Lr` — Lateral Right
- **Key Insight for Your FYP:** Most ICBHI 2017 baselines completely **throw away `<ChestLocation>`**! Yet normal vesicular vs. bronchial breath sound spectra differ dramatically between the trachea (`Tc`), anterior chest (`Al`/`Ar`), and posterior bases (`Pl`/`Pr`). Conditioning your 1D-CNN or spectrogram classifier on **anatomical chest location embeddings** (a direct spatial adaptation of Altan et al.'s multi-point auscultation concept) helps the model distinguish location-dependent normal breath sounds from true pathology!

### B. Chronological Data Preparation & Preprocessing Pipeline

#### Stages Explicitly Performed in Altan et al. (2017)
1. **Stage 1 — Synchronous Dual-Stethoscope Acquisition:** Record left and right lung zones simultaneously using two 3M Littmann 3200 stethoscopes (12 lung zones + 4 heart zones) alongside chest X-ray, non-bronchodilator PFT spirometry, and SGRQ-C.
2. **Stage 2 — Format Conversion (`.zsa` $\to$ `.wav` at 4,000 Hz):** Convert proprietary `.zsa` files to uncompressed `.wav` at **`sr = 4,000 Hz`** via the Littmann API.
3. **Stage 3 — Dual-Pulmonologist Clinical Labeling:** Two pulmonologists jointly review chest X-rays, PFT curves, and auscultation sounds to assign validated patient-level diagnoses (Healthy, Asthma, Bronchitis, COPD0–COPD4).
4. **Further ML Preprocessing (Filtering, Normalization, Cycle Extraction, Augmentation):** *Not reported in this database paper.*

#### Recommended Preprocessing Pipeline for Multi-Point Spatial-Temporal Modeling on ICBHI 2017 *(Recommended Default — Not in Paper)*
1. **Audio Loading & Resampling:** Load each ICBHI `.wav` at its native sample rate (`sr=None`), slice respiratory cycles from paired `.txt` (`start_time`, `end_time`) if doing 4-class sound classification (or keep full recordings for patient-level disease diagnosis), and resample uniformly to **`4,000 Hz`** (matching Littmann 3200 / `RespiratoryDatabase@TR`).
2. **Bandpass Filtering:** Apply a 4th-order Butterworth bandpass filter (**`100 Hz – 1,800 Hz`** via `sosfiltfilt`) to suppress low-frequency heart sounds/chest-wall motion and high-frequency aliasing.
3. **Length Standardization:** Standardize cycles to **`6.0 s`** (`24,000` samples at 4 kHz) via **cyclic sample repetition (tiling)**—never zero-padding.
4. **Z-Score Normalization:** Normalize each 1D waveform segment to zero mean and unit variance ($\frac{x - \mu}{\sigma + \epsilon}$).
5. **Metadata Extraction:** Parse `<ChestLocation>` (`Tc, Al, Ar, Pl, Pr, Ll, Lr` $\to$ integer index `0..6`) and `<PatientID>` from the filename so the model receives `(waveform_1d, chest_loc_id)` as paired spatial-temporal inputs.

---

## 3. Data Splitting & Leakage Prevention

- **Reported in Altan et al. (2017):** *Not reported (Dataset & Acquisition Paper — no train/test split is performed in this paper).*
- **Mandatory Leakage Prevention Protocol for Your FYP on ICBHI 2017 *(Recommended Default)*:**
  1. **For 4-Class Adventitious Sound Classification (Normal, Crackle, Wheeze, Both):** Use the **Official ICBHI 60/40 Patient-Disjoint Split** (`ICBHI_challenge_train_test.txt`: 79 train patients / 47 test patients) and carve a 15–20% **patient-disjoint validation set** out of the 79 training patients for early stopping.
  2. **For Patient-Level Disease Diagnosis (e.g., COPD vs. Healthy or Multi-Disease):** Use **5-Fold `StratifiedGroupKFold`** grouped strictly by `PatientID` (`assert set(train_pids).isdisjoint(set(test_pids))`).
  3. **Patient-Level Multi-Point Aggregation:** At test time, aggregate predictions across all available chest locations (`Al, Ar, Pl, Pr, Ll, Lr, Tc`) belonging to the held-out test patient via probability averaging or attention pooling to produce a unified patient-level diagnosis.

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

- **Reported in Altan et al. (2017):** *Not reported (Dataset & Acquisition Paper — no neural network architecture is defined in this paper).*

### Recommended Multi-Point Spatial-Temporal 1D-CNN Architecture for ICBHI 2017 *(Recommended Default — Not in Paper)*
To operationalize Altan et al.'s multi-point spatial auscultation principle on **ICBHI 2017** raw 1D waveforms, use a **Location-Conditioned Multi-Scale 1D-CNN + BiGRU** architecture that fuses raw 1D acoustic features with a learned anatomical `<ChestLocation>` embedding via FiLM (Feature-wise Linear Modulation) or concatenation:

```text
Input A: Preprocessed 1D Lung Audio (6 s @ 4 kHz, bandpass 100-1800 Hz, z-scored)
   Shape: (Batch, 1, 24000)

Input B: Anatomical Chest Location ID (Tc=0, Al=1, Ar=2, Pl=3, Pr=4, Ll=5, Lr=6)
   Shape: (Batch,)
         │                                               │
         ▼                                               ▼
┌─────────────────────────────────────────┐   ┌───────────────────────────────┐
│  Multi-Scale 1D-CNN Backbone            │   │  Anatomical Location Encoder  │
│  Block 1: Conv1d(1->32, k=15, s=2)      │   │  Embedding(num_locs=7, dim=32)│
│           + BN + GELU + MaxPool1d(4)    │   │  -> Linear(32 -> 64) + GELU   │
│           -> (Batch, 32, 3000)          │   │  Output: (Batch, 64)          │
│  Block 2: Conv1d(32->64, k=11, s=2)     │   └───────────────────────────────┘
│           + BN + GELU + MaxPool1d(4)    │                   │
│           -> (Batch, 64, 375)           │                   │
│  Block 3: Conv1d(64->128, k=7, s=2)     │                   │
│           + BN + GELU + MaxPool1d(2)    │                   │
│           -> (Batch, 128, 93)           │                   │
│  Block 4: Conv1d(128->256, k=5, s=1)    │                   │
│           + BN + GELU + MaxPool1d(2)    │                   │
│           -> (Batch, 256, 46)           │                   │
└─────────────────────────────────────────┘                   │
         │                                                    │
         ▼  Transpose to (Batch, 46, 256)                     │
┌─────────────────────────────────────────┐                   │
│  Bidirectional GRU (Temporal Context)   │                   │
│  BiGRU(256, hidden=128, bidir=True)     │                   │
│  -> Attentive Temporal Pooling          │                   │
│  Output: (Batch, 256)                   │                   │
└─────────────────────────────────────────┘                   │
         │                                                    │
         └─────────────────────────┬──────────────────────────┘
                                   ▼  Concatenate: (Batch, 256 + 64 = 320)
                  ┌────────────────────────────────────────┐
                  │  Classification Head                   │
                  │  LayerNorm(320) -> Dropout(0.3)        │
                  │  -> Linear(320 -> 128) -> GELU         │
                  │  -> Linear(128 -> Num_Classes)         │
                  └────────────────────────────────────────┘
                                   │
                                   ▼
                      Logits: (Batch, Num_Classes)
            [4 classes: Normal/Crackle/Wheeze/Both OR Disease Classes]
```

---

## 5. Training Procedure & Hyperparameters

- **Reported in Altan et al. (2017):** *Not reported (Dataset & Acquisition Paper).*
- **Recommended Defaults for ICBHI 2017 Spatial-Temporal 1D-CNN *(Not in Paper)*:**
  - **Loss Function:** Class-weighted Cross-Entropy or Multi-Class **Focal Loss** ($\gamma = 2.0$, inverse-frequency $\alpha_c$) to handle ICBHI's severe class imbalance.
  - **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-4)` with `CosineAnnealingLR` decaying to `1e-5`.
  - **Batch Size & Epochs:** Batch size `32`, `60–80` epochs, Early Stopping (patience = `12`) monitoring validation **ICBHI Score** (for 4-class sound classification) or **Patient-Level Balanced Accuracy** (for disease classification).
  - **Data Augmentation (Training Split Only):** Random cyclic time-roll (shift), mild Gaussian noise ($\sigma \in [0.001, 0.01]$), and random amplitude scaling ($\times [0.8, 1.2]$).

---

## 6. Evaluation Protocol & Reported Results

- **Reported in Altan et al. (2017):** *Not reported (Dataset & Acquisition Paper — no classification accuracy, sensitivity, specificity, or AUC is reported in this paper).*
- **Required Metrics for Your FYP Evaluation on ICBHI 2017:**
  - **For 4-Class Respiratory Sound Classification (Official ICBHI 60/40 Split):**
    $$S_e = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}, \qquad S_p = \frac{N_{\text{correct}}}{N_{\text{total}}}, \qquad \text{ICBHI Score} = \frac{S_e + S_p}{2}$$
  - **For Patient-Level Disease Diagnosis (Subject-Disjoint 5-Fold CV):**
    - Patient-Level **Balanced Accuracy**, **Macro F1-Score**, **AUROC**, and **Confusion Matrix** (aggregating predictions across all chest locations recorded for each held-out patient).

---

## 7. End-to-End Reproduction Blueprint & Pseudocode (Spatial-Temporal ICBHI 2017 Adaptation)

### A. Environment & Dependencies
`python>=3.10`, `torch>=2.1`, `librosa>=0.10`, `scipy`, `scikit-learn`, `numpy`, `pandas`.

### B. Recommended Project Folder Structure
```text
multipoint-icbhi-fyp/
├── data/
│   ├── icbhi_raw/                     # 920 .wav + 920 .txt + patient_diagnosis.csv + official split
│   └── tr_at_tr/                      # Optional: RespiratoryDatabase@TR (12-ch 4 kHz .wav)
├── src/
│   ├── metadata_parser.py             # Parses PatientID, ChestLocation (Tc/Al/Ar/Pl/Pr/Ll/Lr), Device
│   ├── preprocessing.py               # 4 kHz resample, 100-1800 Hz bandpass, cyclic tile, z-score
│   ├── dataset.py                     # PyTorch Dataset returning (wave_1d, chest_loc_id, label)
│   ├── model.py                       # Location-Conditioned 1D-CNN + BiGRU
│   ├── metrics.py                     # Official ICBHI Se, Sp, Score + Patient-Level Balanced Acc
│   └── train.py                       # Focal/Weighted CE + AdamW + Early Stopping
└── evaluate.py                        # Held-out patient-disjoint evaluation
```

### C. Core Implementation Blueprint (`metadata_parser.py` & `model.py`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

CHEST_LOC_MAP = {"Tc": 0, "Al": 1, "Ar": 2, "Pl": 3, "Pr": 4, "Ll": 5, "Lr": 6}

def parse_icbhi_filename(stem):
    """
    Input:  '101_1b1_Al_sc_Meditron'
    Output: dict with patient_id='101', chest_loc_id=1, mode='sc', device='Meditron'
    """
    parts = stem.split("_")
    return {
        "patient_id": parts[0],
        "recording_idx": parts[1],
        "chest_loc_id": CHEST_LOC_MAP.get(parts[2], 0),
        "mode": parts[3],
        "device": parts[4],
    }

class SpatialTemporalAuscultationNet(nn.Module):
    """
    Recommended Multi-Point Spatial-Temporal 1D-CNN + BiGRU conditioned on
    anatomical chest location metadata (adapting Altan et al.'s multi-point principle to ICBHI).
    """
    def __init__(self, num_classes=4, num_locations=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(32), nn.GELU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=11, stride=2, padding=5),
            nn.BatchNorm1d(64), nn.GELU(), nn.MaxPool1d(4),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(128), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(256), nn.GELU(), nn.MaxPool1d(2),
        )
        self.gru = nn.GRU(256, 128, num_layers=1, batch_first=True, bidirectional=True)
        self.attn_pool = nn.Linear(256, 1)
        self.loc_embed = nn.Sequential(
            nn.Embedding(num_locations, 32),
            nn.Linear(32, 64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(256 + 64),
            nn.Dropout(0.3),
            nn.Linear(256 + 64, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, wave_1d, chest_loc_id):
        # wave_1d: (B, 1, 24000), chest_loc_id: (B,)
        h = self.conv(wave_1d).transpose(1, 2)             # (B, T, 256)
        h, _ = self.gru(h)                                 # (B, T, 256)
        weights = F.softmax(self.attn_pool(h), dim=1)      # (B, T, 1)
        pooled = torch.sum(h * weights, dim=1)             # (B, 256)
        loc_feat = self.loc_embed(chest_loc_id)            # (B, 64)
        fused = torch.cat([pooled, loc_feat], dim=-1)      # (B, 320)
        return self.head(fused)                            # (B, num_classes)
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Key Clarifications & Pitfalls
1. **Citation Correction:** Never cite `10.1016/j.imu.2023.101188` for `RespiratoryDatabase@TR`. Always cite **Altan, Kutlu, Garbi, Pekmezci & Nural (2017), *Natural and Engineering Sciences*, 2(3): 59–72, DOI: `10.28978/nesciences.349282` (`arXiv:2101.10946`)**.
2. **Do Not Confuse the Database Paper with a Classifier Paper:** Use `NESciences 2017` to cite the **RespiratoryDatabase@TR** acquisition protocol (12 lung channels, 4 heart channels, two Littmann 3200 stethoscopes, 4 kHz `.wav`, chest X-rays, PFT, SGRQ-C, 75 subjects), and cite Altan & Kutlu's follow-up papers (*IEEE JBHI* 2019 / *TÜBİTAK* 2020) when reporting Deep ELM / Deep Belief Network classification results on it.
3. **Never Drop Anatomical Metadata:** On ICBHI 2017, encoding `<ChestLocation>` (`Tc, Al, Ar, Pl, Pr, Ll, Lr`) gives the network vital spatial context without leaking patient identity.
4. **Preventing Patient Data Leakage:** Always split strictly by `PatientID` (`assert set(train_pids).isdisjoint(set(test_pids))`).

### Pre-Training Verification Checklist
- [ ] Verified every `.wav` file is resampled to **4,000 Hz** (matching Littmann 3200 / `RespiratoryDatabase@TR`) after slicing at native sample rate.
- [ ] Applied **100–1,800 Hz bandpass filter**, **cyclic tiling** (no zero-padding), and **z-score normalization**.
- [ ] Parsed `<ChestLocation>` (`0..6`) and `<PatientID>` cleanly for all 920 ICBHI recordings / 6,898 cycles.
- [ ] Enforced **strict patient-disjoint split** (official ICBHI 60/40 or 5-fold `StratifiedGroupKFold`).
- [ ] Configured class-weighted Cross-Entropy or Focal Loss to prevent majority-class collapse.
- [ ] Verified evaluation reports **Official ICBHI $S_e$, $S_p$, and Score** (4-class sound task) or **Patient-Level Balanced Accuracy, Macro F1, and AUROC** (disease diagnosis task).

---

## 9. Direct Links & Verified References

1. **Verified Original Paper (*Natural and Engineering Sciences* / arXiv):**
   Gökhan Altan, Yakup Kutlu, Yusuf Garbi, Adnan Özhan Pekmezci, and Serkan Nural (2017). *Multimedia Respiratory Database (RespiratoryDatabase@TR): Auscultation Sounds and Chest X-rays*. *Natural and Engineering Sciences (NESciences)*, Vol. 2, No. 3, pp. 59–72 (Published October 30, 2017; arXiv deposit January 21, 2021).
   - DOI: `https://doi.org/10.28978/nesciences.349282`
   - DergiPark Official Page: `https://dergipark.org.tr/en/pub/nesciences/article/349282`
   - arXiv Preprint & PDF: `https://arxiv.org/abs/2101.10946` (`https://arxiv.org/pdf/2101.10946`)
2. **Official Dataset Repository (Mendeley Data — COPD Subset):**
   - `https://data.mendeley.com/datasets/p9z4h98s6j/1` (`DOI: 10.17632/p9z4h98s6j.1`)
3. **ICBHI 2017 Respiratory Sound Database:**
   - `https://bhichallenge.med.auth.gr` (920 recordings, 126 subjects, 6,898 respiratory cycles).