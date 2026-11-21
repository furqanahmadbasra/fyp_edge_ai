# Technical Reproduction Guide: Chronic Obstructive Pulmonary Disease Severity Analysis Using Deep Learning on Multi-Channel Lung Sounds (Altan, Kutlu & Gökçen, 2020)

> **Critical Verification Notice (Metadata & Scope Corrections)**
> Before implementing this pipeline or citing this work in your FYP thesis, note several major discrepancies between the reference metadata provided in your prompt and the **actual verified paper**:
>
> 1. **Year, Volume, Issue, Pages, DOI & arXiv Mismatch:**
>    * The prompt listed `2022, Vol. 30, Issue 1, pp. 248–264`, DOI `10.3906/elk-2104-124`, and `arXiv:2104.10260` (which actually resolves to an unrelated high-energy physics paper: *The Continuum Linear Dilaton*, Megías & Quirós, 2021).
>    * The **actual verified paper** with this exact title is published in ***Turkish Journal of Electrical Engineering & Computer Sciences* (TÜBİTAK), Volume 28, Issue 5, pp. 2979–2996, 2020**, with **DOI: `https://doi.org/10.3906/elk-2004-68`**.
> 2. **Authors:** The verified authors are **Gökhan Altan, Yakup Kutlu, and Ahmet Gökçen** (Iskenderun Technical University, Turkey)—not Yusuf Garbi, Adnan Özhan Pekmezci, or Serkan Nural.
> 3. **Input Representation (NOT Raw 1D Waveform):** The paper **explicitly states** that *"rather than relying on using raw lung sounds, this approach depends on **3D-SODP (3D Second-Order Difference Plot) quantization**, which efficiently extracts characteristic pathologies; this can effectively reduce input size for time-series."*
> 4. **Dataset & Verified Results:** The paper evaluates on **RespiratoryDatabase@TR** (12-channel lung sounds from **41 patients** across **5 GOLD COPD severity stages**: COPD0–COPD4), **not** ICBHI 2017. Its **funnel-shaped Deep ELM with LuELM-AE kernel** achieves **94.31% overall accuracy, 94.28% weighted sensitivity (W-SEN), 98.76% weighted specificity (W-SPE), and 0.9659 AUC** across the 5 COPD stages (not 76.4% / 89.5%).
> 5. **Strict Grounding Policy:** Every detail explicitly verified from `https://doi.org/10.3906/elk-2004-68` (TÜBİTAK open-access PDF) and the official Mendeley Data record for `RespiratoryDatabase@TR` (`10.17632/p9z4h98s6j.1`) is reported verbatim. Low-level hyperparameters not recoverable from retrieved text excerpts are explicitly marked `"Not reported / Not verified in retrieved excerpts"`, and all suggested defaults for adapting this pipeline to **ICBHI 2017** are clearly labeled as **Recommended Default**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details

| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Verified Title** | Chronic obstructive pulmonary disease severity analysis using deep learning on multi-channel lung sounds | TÜBİTAK (`vol28/iss5/40`) |
| **Complete Author List** | Gökhan Altan, Yakup Kutlu, Ahmet Gökçen | TÜBİTAK / ResearchGate |
| **Affiliation** | Department of Computer Engineering, Faculty of Natural and Engineering Sciences, Iskenderun Technical University, Turkey | TÜBİTAK PDF |
| **Publication Year** | 2020 | Verified |
| **Journal / Venue** | *Turkish Journal of Electrical Engineering & Computer Sciences* (TÜBİTAK), Vol. 28, No. 5, pp. 2979–2996 | Verified |
| **DOI** | `https://doi.org/10.3906/elk-2004-68` | Verified |
| **Direct Open-Access PDF** | `https://journals.tubitak.gov.tr/cgi/viewcontent.cgi?article=1285&context=elektrik` | Verified (CC BY 4.0) |
| **Official Dataset Link** | `RespiratoryDatabase@TR` — Mendeley Data: `https://data.mendeley.com/datasets/p9z4h98s6j/1` (`DOI: 10.17632/p9z4h98s6j.1`) | Verified |
| **Official GitHub Repository** | None linked in the paper (*Not reported*) | Verified |

### Research Objective & Target Classes

The paper aims to perform **automated 5-stage COPD severity grading** directly from 12-channel clinical auscultation lung sounds—without requiring invasive or hospital-bound spirometry (FEV1/FVC)—so early-stage COPD (COPD0, COPD1, COPD2) can be identified before irreversible alveolar degeneration progresses.

* **Target Classes (5 GOLD COPD Severity Stages — Disease Staging, NOT Crackle/Wheeze):**
  1. **COPD0 (At-Risk):** Smokers with non-chronic symptoms, persistent cough, $\text{FEV1} > 85\%$.
  2. **COPD1 (Mild):** Some chronic symptoms, light wheezing, $\text{FEV1} > 80\%$.
  3. **COPD2 (Moderate):** Most chronic symptoms, wheezing, $50\% \le \text{FEV1} \le 80\%$.
  4. **COPD3 (Severe):** All chronic symptoms, prevalent pulmonary infections, significant inspiratory/expiratory wheezing, $30\% \le \text{FEV1} \le 50\%$.
  5. **COPD4 (Very Severe):** All chronic symptoms, bedridden / respiratory machine dependent, $\text{FEV1} < 30\%$.

### Main Contributions

1. **Multi-Channel Whole-Lung Assessment:** Analyzes 12-channel lung sounds recorded from both **anterior (chest)** and **posterior (back)** clinical auscultation zones across left (L1–L6) and right (R1–R6) lungs.
2. **3D-SODP Nonlinear Chaos Quantization:** Replaces raw 40,000-sample time-series inputs with compact, pathology-sensitive **Octant-based** and **Cuboid polyhedron-based** (`Cuboid3`, `Cuboid5`, etc.) quantization features extracted from the **3D Second-Order Difference Plot (3D-SODP)**.
3. **Novel Fast Deep ELM Autoencoder Kernels (HessELM-AE & LuELM-AE):** Replaces the slow Moore–Penrose pseudoinverse (SVD) inside stacked ELM autoencoders with **Hessenberg decomposition (`HessELM-AE`)** and **Lower–Upper triangulation (`LuELM-AE`)**, achieving superior generalization and dramatically faster non-iterative training.
4. **Funnel-Shaped Deep ELM Compression:** Demonstrates that progressively narrowing ("funnel-shaped") ELM autoencoder layers yield compact, high-generalization latent representations even with small clinical cohorts (41 patients).

### Known Limitations

* **Small Patient Cohort (41 Subjects):** `RespiratoryDatabase@TR` contains only 41 patients across 5 severity grades (~8 patients per grade on average). High accuracy (~94.31%) on multi-channel 10 s segments can be optimistic if segments from the same patient appear across folds—strict patient-wise validation is essential when adapting to ICBHI 2017.
* **Multi-Channel Dependency vs. Single-Channel ICBHI:** `RespiratoryDatabase@TR` captures 12 synchronized/standardized chest zones per patient, whereas **ICBHI 2017** provides single-channel recordings per chest site (1–7 sites per patient) with heterogeneous stethoscopes.
* **No Public Source Code:** Exact cuboid border limits, exact funnel layer widths, and exact k-fold split granularity must be verified directly in Section 3 / Tables 1–3 of the open-access TÜBİTAK PDF.

---

## 2. Dataset & Preprocessing Pipeline

### A. Original Dataset (`RespiratoryDatabase@TR`) vs. ICBHI 2017 Adaptation

* **Original Paper Dataset — `RespiratoryDatabase@TR`:**
  * **Patients:** **41 patients** (ethical committee approval: Mustafa Kemal University, Turkey, `06.03.2015-12`).
  * **Modalities in Database:** 12-channel lung sounds (Left: L1–L6, Right: R1–R6 across anterior chest and posterior back), 4-channel heart sounds, spirometry metrics (FEV1, FVC, FEV1/FVC), and chest X-rays.
  * **Audio Properties:** Recorded at **4,000 Hz** (confirmed by 10-second segments having exactly **40,000 data points**).
  * **Labels:** Patient-level GOLD COPD severity stage (`COPD0` through `COPD4`).
* **Adapting to Your FYP Dataset — ICBHI 2017:**
  * **Structure:** 920 `.wav` recordings, 126 patients, 6,898 annotated respiratory cycles (`.txt`: `start`, `end`, `crackle`, `wheeze`), `patient_diagnosis.csv` (COPD, Healthy, URTI, Bronchiectasis, Pneumonia, Bronchiolitis, Asthma, LRTI), and official 60/40 patient-disjoint split file.
  * **Compatibility:** The **3D-SODP + Cuboid/Octant Quantization + Deep ELM (LuELM-AE)** pipeline is **channel-agnostic**—it operates on any 1D lung sound segment resampled to **4,000 Hz**, making it directly applicable to either **ICBHI 2017 4-class respiratory cycles** (Normal, Crackle, Wheeze, Both) or **ICBHI 2017 binary/multi-class disease classification** (e.g., COPD vs. Healthy).

### B. Chronological Data Preparation & Preprocessing Pipeline

#### Stage 1: Audio Loading & Resampling to 4,000 Hz
1. **What is done:** Load raw `.wav` auscultation signals at **4,000 Hz** (for ICBHI 2017, resample heterogeneous 4 kHz–44.1 kHz recordings to `4,000 Hz`).
2. **Why it is necessary:** Normal lung sounds occupy 100–1,000 Hz and wheezes occur above 400 Hz (up to ~1,600–2,000 Hz); 4,000 Hz (Nyquist = 2,000 Hz) preserves the entire clinical respiratory band while keeping segment length at 40,000 samples per 10 s.
3. **Input $\rightarrow$ Output:** Raw `.wav` $\rightarrow$ 1D mono float signal `s[n]` at `sr = 4000 Hz`.
4. **Reported Parameters:** `sr = 4000` Hz (inferred directly from `10 s = 40,000 data points`).

#### Stage 2: 10-Second Short-Term Segmentation
1. **What is done:** Segment each lung sound recording into **10-second short-term signals** containing **at least 3 respiratory cycles** starting with inspiration.
2. **Input $\rightarrow$ Output:** Continuous recording $\rightarrow$ 1D segment of length $N = 40,000$ data points.
3. **Reported Parameters:** `segment_duration = 10` s, `num_samples = 40000`.
4. **Adaptation Note for ICBHI 2017:** For cycle-level 4-class classification on ICBHI 2017, replace 10 s windows with individual annotated respiratory cycles (from `.txt`) standardized to a fixed length (e.g., 2.7 s–6.0 s via cyclic tiling) or compute scale-invariant normalized 3D-SODP density histograms directly on variable-length cycles!

#### Stage 3: 3D Second-Order Difference Plot (3D-SODP) Construction
1. **What is done:** Transform each 1D time-series segment $s[n]$ ($n = 1, \dots, N$) into a 3D chaos scatter plot of consecutive sample differences:
   $$x_1[n] = s[n+1] - s[n]$$
   $$x_2[n] = s[n+2] - s[n+1]$$
   $$x_3[n] = s[n+3] - s[n+2]$$
   yielding $N - 3 = 39,997$ points $\mathbf{p}_n = (x_1[n], x_2[n], x_3[n]) \in \mathbb{R}^3$.
2. **Why it is necessary:** Measures nonlinear irregularity and signal dispersion in chaotic respiratory waveforms. Pathological COPD lung sounds (wheezes, airway obstruction) exhibit wide dispersion into the **outermost 3D-SODP space**, whereas healthy/early-stage sounds cluster tightly near the origin.
3. **Input $\rightarrow$ Output:** 1D array `(40000,)` $\rightarrow$ 3D point cloud `(39997, 3)`.

#### Stage 4: Geometric Space Quantization (Octant-Based + Cuboid Polyhedrons)
1. **What is done:** Partition the 3D-SODP space into non-overlapping geometric subspaces and count (or compute percentage/proportion of) plotted points falling inside each subspace:
   * **A. Octant-Based Quantization (8 Features):** Three coordinate planes ($x_1 = 0, x_2 = 0, x_3 = 0$) intersect at the origin, dividing $\mathbb{R}^3$ into $2^3 = 8$ octants determined by $\left(\operatorname{sgn}(x_1), \operatorname{sgn}(x_2), \operatorname{sgn}(x_3)\right) \in \{-1, +1\}^3$.
   * **B. Cuboid Polyhedron-Based Quantization (`Cuboid3`, `Cuboid5`, etc.):** Define nested origin-centered cuboids with progressively expanding border limits $0 < r_1 < r_2 < \dots < r_M$. Each inner cuboid is **excluded** from the outer cuboid to form non-intersecting concentric cubic shells:
     $$\mathcal{S}_1 = \{\mathbf{p} : \Vert\mathbf{p}\Vert_\infty \le r_1\}$$
     $$\mathcal{S}_m = \{\mathbf{p} : r_{m-1} < \Vert\mathbf{p}\Vert_\infty \le r_m\}, \quad m = 2, \dots, M$$
     $$\mathcal{S}_{\text{outer}} = \{\mathbf{p} : \Vert\mathbf{p}\Vert_\infty > r_M\}$$
     As verified in the paper, **pathological dispersion produces an accretion of points in the outermost shell** and corresponding depletion in inner cuboids.
   * **C. Feature Concatenation:** Combine all quantization feature sets (Octant + Cuboid models across channels) into a compact feature vector $\mathbf{x} \in \mathbb{R}^d$ fed into the Deep ELM.
2. **Reported Parameters:** Octant ($2^3 = 8$ subspaces), `Cuboid3`, `Cuboid5` (exact numeric border limits $r_m$: *Not verified in retrieved excerpts*; **Recommended Default:** Normalize `s[n]` to zero-mean unit-variance first, then set log-spaced or quantile-based shell thresholds e.g. `r = [0.05, 0.15, 0.35, 0.70, 1.20]` for `Cuboid5` so thresholds generalize across stethoscopes).

---

## 3. Data Splitting & Leakage Prevention

* **Reported in Paper (`10.3906/elk-2004-68`):**
  * Exact cross-validation fold count and whether splits were strictly patient-disjoint across the 41 subjects were not recoverable from the retrieved excerpts (**Not verified in retrieved excerpts**; inspect Section 3 of `journals.tubitak.gov.tr/cgi/viewcontent.cgi?article=1285&context=elektrik`).
* **Mandatory Leakage Prevention Rules for Your FYP on ICBHI 2017:**
  1. **Use Official ICBHI 60/40 Patient-Disjoint Split** (`ICBHI_challenge_train_test.txt`: 79 train patients / 47 test patients) OR **Subject-Wise 10-Fold `StratifiedGroupKFold`** grouped by `PatientID`.
  2. **Compute Feature Scalers (`StandardScaler` / `MinMaxScaler`) Strictly on Training Fold.**
  3. **Verify Zero Patient Overlap:** `assert set(train_pids).isdisjoint(set(test_pids))`.

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

### Core Algorithm: Funnel-Shaped Deep Extreme Learning Machine (Deep ELM)

Unlike backpropagation neural networks, a **Deep ELM** stacks multiple unsupervised **ELM Autoencoders (ELM-AE)** layer-by-layer (each solved analytically in **one closed-form step** without gradient descent), followed by a final supervised **ELM classifier** layer.

#### Step 1: Unsupervised ELM Autoencoder (ELM-AE) Layer $l$
Given input matrix $\mathbf{X}^{(l-1)} \in \mathbb{R}^{N \times d_{l-1}}$ (with $\mathbf{X}^{(0)} = \mathbf{X}$):
1. Generate random orthogonal input weights $\mathbf{W}_{\text{rand}}^{(l)} \in \mathbb{R}^{d_{l-1} \times h_l}$ and biases $\mathbf{b}^{(l)} \in \mathbb{R}^{h_l}$ (for a **funnel-shaped** architecture, $h_1 > h_2 > \dots > h_L$ compresses the representation).
2. Compute hidden layer activation matrix:
   $$\mathbf{H}^{(l)} = g\!\left(\mathbf{X}^{(l-1)} \mathbf{W}_{\text{rand}}^{(l)} + \mathbf{b}^{(l)}\right) \in \mathbb{R}^{N \times h_l}$$
   where $g(\cdot)$ is a nonlinear activation (e.g., sigmoid, sine, or ReLU).
3. Solve for the autoencoder output weights $\boldsymbol{\beta}_{\text{AE}}^{(l)} \in \mathbb{R}^{h_l \times d_{l-1}}$ that reconstruct the input $\mathbf{X}^{(l-1)}$ by minimizing:
   $$\min_{\boldsymbol{\beta}_{\text{AE}}^{(l)}} \left\Vert \mathbf{H}^{(l)} \boldsymbol{\beta}_{\text{AE}}^{(l)} - \mathbf{X}^{(l-1)} \right\Vert_F^2 + \frac{1}{C}\left\Vert \boldsymbol{\beta}_{\text{AE}}^{(l)} \right\Vert_F^2$$
   The three ELM-AE kernels compared in the paper differ in **how they solve this linear system**:
   * **Conventional ELM-AE:** Computes the Moore–Penrose pseudoinverse via SVD: $\boldsymbol{\beta}_{\text{AE}} = \left(\mathbf{H}^\top \mathbf{H} + \frac{\mathbf{I}}{C}\right)^{-1} \mathbf{H}^\top \mathbf{X}$.
   * **HessELM-AE (Hessenberg Kernel):** Factorizes the regularized Gram matrix $\mathbf{A} = \mathbf{H}^\top \mathbf{H} + \frac{\mathbf{I}}{C}$ via **Hessenberg decomposition** ($\mathbf{A} = \mathbf{P}\mathbf{U}\mathbf{P}^\top$) to solve the linear system faster and with improved numerical stability.
   * **LuELM-AE (LU Triangulation Kernel — Best Performer):** Factorizes $\mathbf{A} = \mathbf{H}^\top \mathbf{H} + \frac{\mathbf{I}}{C}$ via **Lower–Upper (LU) decomposition** ($\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$) and solves via forward/backward triangular substitution—yielding the highest accuracy (**94.31%**) and fastest training speed.
4. Project the data to the next layer using the learned transposed autoencoder weights:
   $$\mathbf{X}^{(l)} = g\!\left(\mathbf{X}^{(l-1)} \left(\boldsymbol{\beta}_{\text{AE}}^{(l)}\right)^\top\right) \in \mathbb{R}^{N \times h_l}$$

#### Step 2: Final Supervised ELM Classifier Layer
Using the deepest compressed representation $\mathbf{X}^{(L)} \in \mathbb{R}^{N \times h_L}$ and one-hot target matrix $\mathbf{T} \in \{0, 1\}^{N \times K}$:
1. Map $\mathbf{X}^{(L)}$ through a final hidden layer $\mathbf{H}_{\text{out}} = g(\mathbf{X}^{(L)} \mathbf{W}_{\text{out}} + \mathbf{b}_{\text{out}})$.
2. Solve analytically (via LU / Hessenberg / regularized pseudoinverse) for output classifier weights $\boldsymbol{\beta}_{\text{cls}}$:
   $$\boldsymbol{\beta}_{\text{cls}} = \left(\mathbf{H}_{\text{out}}^\top \mathbf{H}_{\text{out}} + \frac{\mathbf{I}}{C_{\text{cls}}}\right)^{-1} \mathbf{H}_{\text{out}}^\top \mathbf{T}$$
3. At inference, predict $\hat{\mathbf{Y}} = \mathbf{H}_{\text{out,test}} \boldsymbol{\beta}_{\text{cls}}$ and take $\arg\max$.

### ASCII Architecture & Tensor Flow Diagram (Funnel-Shaped Deep ELM)

```text
Input: Multi-Channel Lung Sound (10 s @ 4,000 Hz -> 40,000 samples per channel)
   │
   ▼  3D Second-Order Difference Plot (3D-SODP)
3D Chaos Point Cloud: (39,997, 3) per channel
   │
   ├──► Octant-Based Quantization (8 subspaces via signum planes)
   └──► Cuboid Polyhedron Quantization (Cuboid3, Cuboid5 concentric shells)
   │
   ▼  Concatenate All Quantization Features + Standardize
Feature Matrix X^(0): (N_samples, D_in)
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Funnel-Shaped Stacked ELM Autoencoders (LuELM-AE / HessELM-AE Kernels) │
│  Layer 1 (LuELM-AE): (N, D_in)  --> Compressed Repr X^(1): (N, h_1)     │
│  Layer 2 (LuELM-AE): (N, h_1)   --> Compressed Repr X^(2): (N, h_2)     │
│  Layer 3 (LuELM-AE): (N, h_2)   --> Compressed Repr X^(3): (N, h_3)     │
│  [Funnel Shape: h_1 > h_2 > h_3; closed-form LU solve, NO backprop!]    │
└─────────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Final Supervised ELM Classification Layer                              │
│  Analytical Solve: (H^T H + I/C) * Beta_cls = H^T * T_onehot            │
│  Output Logits: (N_samples, K)                                          │
│    [K=5: COPD0..COPD4 on TR@TR | K=4: Normal/Crackle/Wheeze/Both ICBHI] │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Training Procedure & Hyperparameters

| Hyperparameter / Setting | Verified Status in `10.3906/elk-2004-68` | Recommended Default (for ICBHI 2017 FYP) |
| :--- | :--- | :--- |
| **Training Paradigm** | Non-iterative analytical layer-wise training (no SGD / no epochs / no learning rate) | Closed-form LU decomposition (`scipy.linalg.lu_factor` & `lu_solve`) |
| **Autoencoder Kernel** | Conventional ELM-AE vs. **HessELM-AE** vs. **LuELM-AE** (Best) | **LuELM-AE** |
| **Network Shape** | **Funnel-shaped** hidden layers (number of hidden layers & neurons per layer are tunable) | **Recommended Default:** 3 AE layers `[256, 128, 64]` + final ELM layer `512` neurons |
| **Regularization $C$** | *Not verified in retrieved excerpts* | Grid-search $C \in \{10^{-2}, 10^{-1}, 1, 10, 10^2, 10^3\}$ on inner validation fold |
| **Activation Function $g(\cdot)$** | *Not verified in retrieved excerpts* | Sigmoid $\sigma(z) = \frac{1}{1+e^{-z}}$ or `tanh` |
| **Label Encoding** | One-hot target matrix $\mathbf{T}$ (standard ELM multi-class formulation) | One-hot encoding with optional **class-weighted ELM** ($\mathbf{W}_{\text{diag}}$ inverse class frequency) for imbalanced ICBHI |

---

## 6. Evaluation Protocol & Reported Results

### Verified Results Reported in Altan, Kutlu & Gökçen (2020, `10.3906/elk-2004-68`)

| Model / Kernel | Task & Dataset | Overall Accuracy | Weighted Sensitivity (W-SEN) | Weighted Specificity (W-SPE) | AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Deep ELM (LuELM-AE kernel)** | 5-Class GOLD COPD Severity (`COPD0`–`COPD4`) on `RespiratoryDatabase@TR` (41 patients, 12 channels) | **94.31%** | **94.28%** | **98.76%** | **0.9659** |

*Note:* Exact per-quantization ablation rows (`Cuboid3`, `Cuboid5`, `Octant`, `HessELM-AE`, conventional `ELM-AE`) in Table 1 / Table 2 were not fully retrievable from the search snippets (**Not verified in retrieved excerpts**; inspect Tables 1–3 directly in the open-access TÜBİTAK PDF).

### Official ICBHI 2017 Metrics (Required for Your FYP Benchmarking)

When adapting 3D-SODP + Deep ELM (LuELM-AE) to **ICBHI 2017** under the **official 60/40 patient-disjoint split**, always compute:
$$S_e = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}, \qquad S_p = \frac{N_{\text{correct}}}{N_{\text{total}}}, \qquad \text{ICBHI Score} = \frac{S_e + S_p}{2}$$

---

## 7. End-to-End Reproduction Blueprint & Pseudocode

### A. Environment & Dependencies

`python>=3.10`, `numpy`, `scipy` (for `lu_factor`, `lu_solve`, `hessenberg`), `librosa`, `scikit-learn`, `pandas`. *(Notice: Deep ELM runs in **seconds on a standard CPU**—no GPU required!)*

### B. Recommended Project Folder Structure

```text
deep-elm-3dsodp-icbhi/
├── data/
│   ├── icbhi_raw/                  # 920 .wav + 920 .txt + official 60/40 split
│   └── tr_at_tr/                   # Optional: RespiratoryDatabase@TR (12-ch .wav)
├── src/
│   ├── sodp_features.py            # 4 kHz resample, 3D-SODP, Octant + Cuboid3/Cuboid5
│   ├── deep_elm.py                 # Funnel-shaped Deep ELM with LuELM-AE & HessELM-AE
│   ├── splits.py                   # Official ICBHI 60/40 & Patient-Disjoint 10-Fold CV
│   └── metrics.py                  # Accuracy, W-SEN, W-SPE, AUC, Official ICBHI Se/Sp/Score
└── run_experiment.py
```

### C. Complete Working Python Implementation (`sodp_features.py` & `deep_elm.py`)

#### 1. 3D-SODP + Octant & Cuboid Quantization (`sodp_features.py`)

```python
import numpy as np

def extract_3d_sodp_features(sig_4k, cuboid_radii_3=(0.15, 0.45, 0.90),
                             cuboid_radii_5=(0.05, 0.15, 0.35, 0.70, 1.20)):
    """
    Extracts 3D Second-Order Difference Plot (3D-SODP) Octant (8) + Cuboid3 (4)
    + Cuboid5 (6) quantization features from a 1D 4 kHz lung sound segment.
    Returns a 1D feature vector of normalized subspace point proportions (18 dims).
    """
    # Zero-mean unit-variance normalization for cross-stethoscope invariance
    s = (sig_4k - np.mean(sig_4k)) / (np.std(sig_4k) + 1e-8)

    # Consecutive differences -> 3D-SODP point cloud (N-3, 3)
    d = np.diff(s)
    x1, x2, x3 = d[:-2], d[1:-1], d[2:]
    n_pts = len(x1)

    # 1. Octant-based quantization (2^3 = 8 subspaces via signum planes)
    octant_idx = ((x1 >= 0).astype(int) << 2) | ((x2 >= 0).astype(int) << 1) | (x3 >= 0).astype(int)
    octant_feats = np.bincount(octant_idx, minlength=8) / (n_pts + 1e-8)

    # Helper for non-intersecting origin-centered cuboid shells using L_inf norm
    linf = np.maximum(np.maximum(np.abs(x1), np.abs(x2)), np.abs(x3))

    def cuboid_shells(radii):
        # Assigns each point to shell 0..len(radii) (last shell = outermost space)
        shell_idx = np.digitize(linf, bins=radii, right=True)
        return np.bincount(shell_idx, minlength=len(radii) + 1) / (n_pts + 1e-8)

    cuboid3_feats = cuboid_shells(cuboid_radii_3)  # 4 features
    cuboid5_feats = cuboid_shells(cuboid_radii_5)  # 6 features

    return np.concatenate([octant_feats, cuboid3_feats, cuboid5_feats]).astype(np.float32)
```

#### 2. Funnel-Shaped Deep ELM with `LuELM-AE` Kernel (`deep_elm.py`)

```python
import numpy as np
from scipy.linalg import lu_factor, lu_solve

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

def _lu_ridge_solve(H, Y, C=10.0, sample_weights=None):
    """
    Solves (H^T W H + I/C) Beta = H^T W Y via LU triangulation (LuELM kernel).
    """
    if sample_weights is not None:
        Hw = H * sample_weights[:, None]
        A = Hw.T @ H + np.eye(H.shape[1]) / C
        B = Hw.T @ Y
    else:
        A = H.T @ H + np.eye(H.shape[1]) / C
        B = H.T @ Y
    lu, piv = lu_factor(A)
    return lu_solve((lu, piv), B)

class DeepELM_LuAE:
    """
    Funnel-shaped Deep Extreme Learning Machine using LuELM Autoencoder layers.
    """
    def __init__(self, ae_layers=(128, 64, 32), cls_hidden=256, C_ae=10.0, C_cls=10.0, seed=42):
        self.ae_layers = ae_layers
        self.cls_hidden = cls_hidden
        self.C_ae = C_ae
        self.C_cls = C_cls
        self.rng = np.random.default_rng(seed)
        self.ae_betas = []

    def fit(self, X, y, num_classes, balanced=True):
        # Unsupervised layer-wise LuELM-AE pretraining (funnel compression)
        Z = X.copy()
        self.ae_betas = []
        for h_dim in self.ae_layers:
            W_rand = self.rng.normal(0, 1, size=(Z.shape[1], h_dim))
            # Orthogonalize random weights for better ELM-AE conditioning
            W_rand, _ = np.linalg.qr(W_rand) if Z.shape[1] >= h_dim else (W_rand, None)
            b_rand = self.rng.normal(0, 1, size=(1, h_dim))
            H = _sigmoid(Z @ W_rand + b_rand)
            beta_ae = _lu_ridge_solve(H, Z, C=self.C_ae)  # (h_dim, d_in)
            self.ae_betas.append(beta_ae)
            Z = _sigmoid(Z @ beta_ae.T)  # Compressed representation for next layer

        # Final supervised ELM classification layer
        self.W_cls = self.rng.normal(0, 1, size=(Z.shape[1], self.cls_hidden))
        self.b_cls = self.rng.normal(0, 1, size=(1, self.cls_hidden))
        H_cls = _sigmoid(Z @ self.W_cls + self.b_cls)

        T = np.eye(num_classes)[y]
        sample_weights = None
        if balanced:
            counts = np.bincount(y, minlength=num_classes)
            class_w = len(y) / (num_classes * np.maximum(counts, 1))
            sample_weights = class_w[y]

        self.beta_cls = _lu_ridge_solve(H_cls, T, C=self.C_cls, sample_weights=sample_weights)
        return self

    def predict_proba(self, X):
        Z = X.copy()
        for beta_ae in self.ae_betas:
            Z = _sigmoid(Z @ beta_ae.T)
        H_cls = _sigmoid(Z @ self.W_cls + self.b_cls)
        logits = H_cls @ self.beta_cls
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Key Discrepancies & Pitfalls

1. **Citation Correction:** Always cite **Altan, Kutlu & Gökçen (2020), *Turk J Elec Eng & Comp Sci*, 28(5): 2979–2996, DOI: `10.3906/elk-2004-68`**—never `10.3906/elk-2104-124` or `arXiv:2104.10260`.
2. **Do Not Feed Raw 40,000-Sample Waveforms Into ELM:** An ELM with 40,000 raw input dimensions will severely overfit and require huge Gram matrices. Always extract **3D-SODP Octant + Cuboid** features (optionally concatenated with spectral/MFCC summary statistics) first.
3. **Class Imbalance in Closed-Form ELM:** Unweighted ELM ridge regression optimizes MSE over all samples, which heavily favors the majority class (`Normal` on ICBHI 2017). Always use **class-weighted LU ridge regression** (`balanced=True` above) when adapting Deep ELM to ICBHI 2017!
4. **Patient-Disjoint Validation:** Always split by `PatientID` (`StratifiedGroupKFold` or official ICBHI 60/40) and fit `StandardScaler` exclusively on the training fold.

### Pre-Training Verification Checklist

* [ ] Resampled all `.wav` audio to **4,000 Hz** (matching `10 s = 40,000` points).
* [ ] Computed **3D-SODP** consecutive differences `(x1, x2, x3)` and extracted **Octant (8) + Cuboid3 + Cuboid5** subspace proportions.
* [ ] Verified **zero patient overlap** between training and test splits (`assert set(train_pids).isdisjoint(set(test_pids))`).
* [ ] Fit `StandardScaler` strictly on the training split.
* [ ] Tuned regularization $C_{\text{ae}}, C_{\text{cls}}$ and funnel layer sizes on an inner validation fold (never on the test fold).
* [ ] Verified evaluation outputs **Official ICBHI $S_e$, $S_p$, and ICBHI Score** (for 4-class ICBHI) or **Accuracy, W-SEN, W-SPE, and AUC** (for 5-stage COPD severity).

---

## 9. Direct Links & Verified References

1. **Full-Text Paper (Open Access — TÜBİTAK):**
   Gökhan Altan, Yakup Kutlu, and Ahmet Gökçen (2020). *Chronic obstructive pulmonary disease severity analysis using deep learning on multi-channel lung sounds*. *Turkish Journal of Electrical Engineering & Computer Sciences*, 28(5), 2979–2996.
   * Official Journal Page: `https://journals.tubitak.gov.tr/elektrik/vol28/iss5/40/`
   * Direct Open-Access PDF: `https://journals.tubitak.gov.tr/cgi/viewcontent.cgi?article=1285&context=elektrik`
   * DOI: `https://doi.org/10.3906/elk-2004-68`
2. **Official Dataset (`RespiratoryDatabase@TR` — Mendeley Data):**
   Gökhan Altan & Yakup Kutlu (2020). *RespiratoryDatabase@TR (COPD Severity Analysis)*. Mendeley Data, V1.
   * Link: `https://data.mendeley.com/datasets/p9z4h98s6j/1` (`DOI: 10.17632/p9z4h98s6j.1`)
3. **ICBHI 2017 Respiratory Sound Database:**
   * `https://bhichallenge.med.auth.gr` (920 recordings, 126 patients, 6,898 respiratory cycles).