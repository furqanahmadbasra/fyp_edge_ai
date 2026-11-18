# ICBHI 2017 Technical Reference Manual (File 1 of 2): Research Selection & Complete Breakdown of Paper 1 (Patch-Mix AST)

---

## 1. Research Methodology and Selection of the Best Two Papers

### 1.1 Why Most Custom Implementations Fail on ICBHI 2017
When training deep learning models on the **ICBHI 2017 Scientific Challenge Respiratory Sound Database**, implementations typically suffer from poor validation/testing generalization or collapse into predicting a single majority class due to five dataset-specific traps:

1. **Patient-Level Data Leakage in Literature Claims:** Many papers claiming $>85\%$ accuracy on ICBHI 2017 slice all $6,898$ breathing cycles into a single pool and perform a random $80/20$ cycle-level split. Because stethoscope transfer functions, heart sound interference, ambient ward noise, and chest wall resonance are unique to each recording, cycle-level splitting places consecutive breaths from the *same audio file* into both training and test sets. The network memorizes patient/recording background signatures rather than pathological lung sounds, and subsequently fails completely on unseen patients.
2. **Severe Multi-Level Class Imbalance:**
   * At the **Cycle Level (Adventitious Sounds)**: `Normal` ($3,642$ cycles, $52.8\%$) outnumbers `Both` ($506$ cycles, $7.3\%$) by **$7.2\times$**.
   * At the **Patient/Recording Level (Disease Diagnosis)**: `COPD` ($64$ of $126$ patients, $793$ of $920$ recordings, $86.2\%$ of files) dominates `Pneumonia` ($6$ patients, $37$ recordings), `Asthma` ($1$ patient), and `LRTI` ($2$ patients). Standard unweighted Cross-Entropy loss converges to predicting `Normal` (for cycles) or `COPD` (for diseases) on $>90\%$ of inputs.
3. **Hardware Sampling Rate & Frequency Cutoff Discrepancies:** Recordings were captured using **4 different stethoscopes/microphones** across **3 native sampling rates** (`4,000 Hz`, `10,000 Hz`, and `44,100 Hz`). Naive resampling to `16,000 Hz` or `22,050 Hz` leaves the `4,000 Hz` recordings (`Litt3200`) with zero acoustic energy above their `2,000 Hz` Nyquist limit. Neural networks exploit this blank upper-frequency band as a shortcut to identify the recording device rather than learning acoustic pathology.
4. **Cycle Duration Variance & Boundary Artifacts:** Annotated breathing cycles range from `0.2 seconds` to `16.2 seconds` (mean `~2.7 seconds`). Naive zero-padding introduces sharp silence edges, while naive circular repetition creates high-frequency click/pop discontinuities at the wrap-around boundary that mimic transient crackles.
5. **Conflating Cycle Acoustic Labels with Patient Disease Labels:** A patient diagnosed with `Pneumonia` or `COPD` does **not** exhibit crackles or wheezes in every breathing cycle or at every chest location (`Tc`, `Al`, `Ar`, `Pl`, `Pr`, `Ll`, `Lr`). Assigning a patient's disease label directly to an acoustically normal cycle without cycle-level awareness injects severe label noise into training.

### 1.2 Selection Criteria
To provide a rock-solid, reproducible foundation for your Final Year Project (**Ternary-Diagnostic**), published ICBHI 2017 studies were filtered against six strict criteria:
* **Criterion 1:** Strictly evaluates on the **Official ICBHI 2017 60/40 Patient-Level Split** (`ICBHI_challenge_train_test.txt`) with zero patient overlap between training and testing sets.
* **Criterion 2:** Provides a **public, official, end-to-end PyTorch GitHub repository** so every hyperparameter, padding formula, normalization constant, and loss term can be verified line-by-line in code.
* **Criterion 3:** Supports both **Respiratory Sound Classification** (`Normal`, `Crackle`, `Wheeze`, `Both`) and **Respiratory Disease Diagnosis** (`Healthy`, `COPD`, `Pneumonia`, etc.).
* **Criterion 4:** Solves the core signal-processing challenges of ICBHI 2017 (sampling rate unification, boundary-artifact-free cycle padding, frequency passband alignment, and minority-class synthesis).
* **Criterion 5:** Directly supports your FYP proposal's required baselines (**Table 2 & Table 3 of your proposal**: `Log-Mel spectrogram with ResNet-18` and `published AST and Patch-Mix results [7]`) as well as raw-waveform (`16 kHz`) preprocessing.

---

### 1.3 Selected Paper 1: Overview & Verification Profile
* **Exact Paper Title:** *Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound Classification*
* **Authors and Publication Year:** Sangmin Bae\*, June-Woo Kim\*, Won-Yang Cho, Hyerim Baek, Soyoun Son, Byungjo Lee, Changwan Ha, Kyongpil Tae, Sungnyun Kim, and Se-Young Yun (Published August 2023 at *INTERSPEECH 2023*; expanded arXiv v5 revision released December 2024).
* **Direct Links to the Paper:**
  * arXiv Landing Page: https://arxiv.org/abs/2305.14032
  * Direct PDF Link: https://arxiv.org/pdf/2305.14032
  * Full HTML Version: https://arxiv.org/html/2305.14032v5
* **DOI & Publication Details:**
  * *Proceedings of INTERSPEECH 2023*, Dublin, Ireland, pp. 5436–5440, 2023.
  * DOI: `10.21437/Interspeech.2023-1426` (arXiv DOI: `10.48550/arXiv.2305.14032`).
* **Official GitHub Repository:** https://github.com/raymin0223/patch-mix_contrastive_learning
* **Research Objective & Classes Classified:**
  * **Primary Objective (Paper Text):** 4-class adventitious respiratory cycle classification (`Normal`, `Crackle`, `Wheeze`, `Both`) and 2-class binary abnormality detection (`Normal` vs. `Abnormal = Crackle + Wheeze + Both`).
  * **Secondary Objective (Implemented in Official Repository `util/icbhi_dataset.py`):** Patient/recording-level **Respiratory Disease Diagnosis** (`--class_split="diagnosis"`) supporting both 3-class (`Healthy`, `Chronic`, `Non-Chronic`) and 8-class (`Healthy`, `COPD`, `URTI`, `Bronchiectasis`, `Pneumonia`, `Bronchiolitis`, `Asthma`, `LRTI`) disease classification.
* **Why This Paper is a Strong Choice for Your FYP:**
  1. **Direct Match to Your FYP Proposal:** You explicitly cited this exact paper as Reference `[7]` in your FYP proposal (*Table 1, Table 2, and Table 3*, benchmark score `62.37%`).
  2. **Includes Your Exact ResNet-18 Baseline:** Its official repository implements a complete benchmark harness (`ResNet-18`, `ResNet-34`, `ResNet-50`, `CNN6`, `ViT`, and `AST`) at `16,000 Hz`—allowing you to run your mandatory `ResNet-18 Log-Mel` baseline and `AST` baseline from the exact same verified data loader.
  3. **Gold-Standard Reproducibility:** The repository (`raymin0223/patch-mix_contrastive_learning`) is the most widely adopted open-source PyTorch framework in 2023–2026 respiratory sound literature.
* **Main Contributions:**
  * Establishes that dual-domain pretraining (**ImageNet + AudioSet**) on an Audio Spectrogram Transformer (AST) boosts official ICBHI 60/40 test scores from `49.51%` (scratch) to `59.55%` (CE baseline).
  * Proposes **Patch-Mix Contrastive Learning**, which mixes token-level patch embeddings between sample pairs and formulates a soft cosine similarity contrastive loss in latent projection space, pushing the official ICBHI Score to **`62.37%`** (4-class) and **`68.31%`** (2-class).
* **Main Limitations:**
  * The `AST` backbone contains `~86.2 million` parameters (`~345 MB` in FP32) and requires `batch_size = 8` on a 24 GB GPU, making it unsuitable for direct deployment inside a 4 MB edge budget—though it serves as an ideal **FP32 Teacher Model** or upper-bound benchmark, while the repo's `ResNet-18` and preprocessing pipeline directly serve lightweight models.
* **Explicit Distinction — Paper Report vs. Official Repository Inspection:**

| Technical Detail | Explicitly Reported in Paper 1 | Verified / Recovered from Official Code (`raymin0223/patch-mix_contrastive_learning`) |
| :--- | :--- | :--- |
| **Sampling Rate & Cycle Length** | `16 kHz`, fixed to `8 seconds` (`798` frames) | `args.sample_rate = 16000`, `args.desired_length = 8` (`128,000` samples) |
| **Cycle Padding Algorithm** | States cycles are "circularly padded" (`repeat_pad`) | `util/icbhi_util.py` reveals a crucial **linear fade-in / fade-out ramp** (`fade_samples_ratio = 16`, i.e., `62.5 ms` fade at both ends) before repeating |
| **Fbank Normalization** | States standard normalization with $\mu = -4.27, \sigma = 4.57$ | Code uses `(fbank - (-4.2677393)) / (4.5689974 * 2.0)` (divides by $2\sigma$ to match Gong et al.'s original AST repo) |
| **Contrastive Hyperparameters** | Mentions temperature $\tau$, Beta parameter $\alpha$, loss weight $\gamma$ | `scripts/icbhi_patchmix_cl.sh` specifies `--alpha 5.0`, `--temperature 0.06`, `--proj_dim 768`, `--ma_beta 0.5` |
| **Disease Diagnosis Support** | Paper focuses on 4-class/2-class lungsound cycles | `util/icbhi_dataset.py` contains full implementation of `--class_split="diagnosis"` using `ICBHI_Challenge_diagnosis.txt` |

---

### 1.4 Selected Paper 2: Overview & Verification Profile
* **Exact Paper Title:** *RespireNet: A Deep Neural Network for Accurately Detecting Abnormal Lung Sounds in Limited Data Setting*
* **Authors and Publication Year:** Siddhartha Gairola, Francis Tom, Nipun Kwatra, and Mohit Jain (Preprint November 2020; Published November 2021 at *IEEE EMBC 2021*).
* **Direct Links to the Paper:**
  * arXiv Landing Page: https://arxiv.org/abs/2011.00196
  * Direct PDF Link: https://arxiv.org/pdf/2011.00196
  * Microsoft Research Publication Page: https://www.microsoft.com/en-us/research/publication/respirenet-a-deep-neural-network-for-accurately-detecting-abnormal-lung-sounds-in-limited-data-setting/
  * IEEE Xplore Direct Link: https://ieeexplore.ieee.org/document/9630091
* **DOI & Publication Details:**
  * *43rd Annual International Conference of the IEEE Engineering in Medicine & Biology Society (EMBC)*, 2021, pp. 527–530.
  * DOI: `10.1109/EMBC46164.2021.9630091` (arXiv DOI: `10.48550/arXiv.2011.00196`).
* **Official GitHub Repository:** https://github.com/microsoft/RespireNet
* **Research Objective & Classes Classified:**
  * Classify individual respiratory cycles into **4 classes** (`Normal`, `Crackle`, `Wheeze`, `Both`), **2 classes** (`Normal` vs. `Abnormal`), and evaluate **COPD / disease detection** under limited training data and multi-stethoscope domain shift.
* **Why This Paper is a Strong Choice for Your FYP:**
  1. **Solves the Exact Domain-Shift & Signal Bugs in ICBHI 2017:** RespireNet identifies and fixes the hardware frequency mismatch (`4 kHz` `Litt3200` vs. `44.1 kHz` `AKGC417L`) via **Blank Region Clipping (BRC)** and **5th-Order Butterworth Bandpass Filtering (`50–1,950 Hz`)**.
  2. **Waveform-Level Minority Class Synthesis (CBA):** Its **Concatenation-Based Augmentation (CBA)** stitches `Crackle` and `Wheeze` waveforms together to synthesize realistic `Both` cycles—a technique that works directly on **1D raw waveforms** for your SincNet + Mamba-3 architecture.
  3. **Compact CNN Architecture:** Uses a lightweight `ResNet-34` (and supports `ResNet-18`), proving that high accuracy does not require 86M-parameter Transformers when preprocessing and training stages are properly engineered.
* **Main Contributions:**
  * **Smart Padding** (prevents mid-cycle truncation of crackles/wheezes), **Blank Region Clipping (BRC)**, **Concatenation-Based Augmentation (CBA)**, and **Two-Stage Device-Specific Fine-Tuning**.
* **Main Limitations:**
  * Downsamples audio to `4,000 Hz` (Nyquist cutoff `2,000 Hz`), which removes acoustic frequencies above `2,000 Hz`—though clinical acoustic analysis confirms $>98\%$ of vesicular, crackle, and wheeze energy lies below `2,000 Hz`.

---

## 2. Complete Technical Breakdown of Paper 1 (Patch-Mix Contrastive Learning with AST)

### 2.A Dataset and Original Data Format

#### 1. Dataset Structure and Raw Files
When downloaded from the official ICBHI 2017 Challenge portal (`ICBHI_final_database.zip`), the raw dataset directory contains:
* **`920` Audio Files (`.wav`):** Uncompressed mono PCM waveform recordings totaling `5.5 hours` of auscultation audio collected from **`126` unique patients** across two clinical research teams in Portugal (University of Aveiro) and Greece (Aristotle University of Thessaloniki).
* **`920` Cycle Annotation Files (`.txt`):** One matching `.txt` file per `.wav` file with the exact same basename (e.g., `101_1b1_Al_sc_Meditron.wav` $\leftrightarrow$ `101_1b1_Al_sc_Meditron.txt`), containing start/end timestamps and binary crackle/wheeze flags for every respiratory cycle in that recording.
* **`ICBHI_Challenge_diagnosis.txt`:** A 126-row tab-separated text file mapping each 3-digit `Patient_ID` (`101` to `226`) to one of **8 clinical respiratory disease diagnoses**.
* **`ICBHI_challenge_train_test.txt`:** A 920-row text file mapping each recording basename to either `train` (`539` files) or `test` (`381` files) for the official challenge evaluation split.
* **`filename_differences.txt`:** A lookup table documenting `92` recording filenames whose stethoscope equipment suffix was mislabeled in the preliminary release and corrected in the final release.

#### 2. Audio Recording Properties
* **Format & Channels:** 16-bit signed integer PCM (`.wav`), Mono (`1 channel`).
* **Native Sampling Rates:** Heterogeneous across recordings depending on the acquisition hardware:
  * `4,000 Hz` (`Litt3200` electronic stethoscope)
  * `10,000 Hz` (subset of `Meditron` recordings)
  * `44,100 Hz` (`AKGC417L` microphone, `LittC2SE`, and remaining `Meditron` recordings)
* **Recording Durations:** Range from `10.0 seconds` to `90.0 seconds` per `.wav` file.
* **Respiratory Cycle Counts & Durations:** Across all `920` `.wav` files, the `.txt` files annotate exactly **`6,898` individual respiratory cycles**. Cycle durations range from **`0.20 seconds` to `16.16 seconds`**, with a mean duration of **`~2.70 seconds`** and standard deviation of `~1.17 seconds`.

#### 3. Meaning of Recording Filename Metadata
Every filename adheres strictly to a 5-field underscore-delimited schema:
```text
[Patient_ID]_[Recording_Index]_[Chest_Location]_[Acquisition_Mode]_[Equipment].wav
Example: 130_2b2_Pl_mc_AKGC417L.wav
```

| Token Index | Field Name | Possible Values in ICBHI 2017 | Meaning & Clinical Significance |
| :---: | :--- | :--- | :--- |
| **0** | `Patient_ID` | `101` to `226` (`126` subjects) | Unique anonymous patient identifier. Must be used as the grouping key during splitting to prevent data leakage. |
| **1** | `Recording_Index` | `1b1`, `2b2`, `1p1`, etc. | Session and recording sequence identifier for that patient. |
| **2** | `Chest_Location` | `Tc`, `Al`, `Ar`, `Pl`, `Pr`, `Ll`, `Lr` | Anatomical auscultation site:<br>• `Tc`: Trachea<br>• `Al` / `Ar`: Anterior Left / Right<br>• `Pl` / `Pr`: Posterior Left / Right<br>• `Ll` / `Lr`: Lateral Left / Right |
| **3** | `Acquisition_Mode` | `sc`, `mc` | • `sc`: Single-channel sequential recording<br>• `mc`: Multi-channel simultaneous recording |
| **4** | `Equipment` | `AKGC417L`, `LittC2SE`, `Litt3200`, `Meditron` | Recording sensor hardware:<br>• `AKGC417L`: AKG C417L Lavalier Condenser Microphone<br>• `LittC2SE`: 3M Littmann Classic II SE Stethoscope<br>• `Litt3200`: 3M Littmann 3200 Electronic Stethoscope<br>• `Meditron`: WelchAllyn Meditron Master Elite Stethoscope |

#### 4. Annotation File Structure and Label Matching
**A. Cycle Annotation Files (`[Recording_Basename].txt`):**
Each line in `X.txt` represents one complete respiratory cycle (from the onset of inspiration to the termination of expiration) with **4 tab/whitespace-separated columns** and no header:
```text
0.036	1.264	0	0
1.264	3.422	1	0
3.422	5.850	1	1
```
* **Column 0 (`start_sec`):** Float start timestamp in seconds (`t_start`).
* **Column 1 (`end_sec`):** Float end timestamp in seconds (`t_end`).
* **Column 2 (`crackle_flag`):** Integer binary indicator (`0` = no crackle, `1` = discontinuous adventitious crackle sound present).
* **Column 3 (`wheeze_flag`):** Integer binary indicator (`0` = no wheeze, `1` = continuous musical adventitious wheeze sound present).

**How Cycle Labels Are Assigned:**
For each row $k$ in `X.txt`, the waveform segment $x[ \lfloor t_{\text{start}} \cdot f_s \rfloor : \lfloor t_{\text{end}} \cdot f_s \rfloor ]$ is extracted and assigned a 4-class integer label $y_{\text{cycle}} \in \{0, 1, 2, 3\}$:
* `(crackle=0, wheeze=0)` $\rightarrow$ **`0` (`Normal`)**
* `(crackle=1, wheeze=0)` $\rightarrow$ **`1` (`Crackle`)**
* `(crackle=0, wheeze=1)` $\rightarrow$ **`2` (`Wheeze`)**
* `(crackle=1, wheeze=1)` $\rightarrow$ **`3` (`Both`)**

For the **2-class binary task**, classes `1`, `2`, and `3` are merged into **`1` (`Abnormal`)**, while `0` remains **`0` (`Normal`)**.

**B. Disease Diagnosis File (`ICBHI_Challenge_diagnosis.txt`):**
Contains 126 rows mapping `Patient_ID` to a clinical pathology diagnosis:
```text
101	URTI
102	Healthy
103	Asthma
104	COPD
107	COPD
135	Pneumonia
```
To match a recording or cycle to its disease diagnosis, parse token `0` of the filename (`patient_id = int(filename.split('_')[0])`) and look up `patient_id` in `ICBHI_Challenge_diagnosis.txt`.

#### 5. Critical Distinction: Classifying Respiratory Sounds vs. Diagnosing Diseases
Understanding the difference between **Respiratory Sound Classification** and **Disease Diagnosis** is essential for your FYP:

| Attribute | Task A: Respiratory Sound Classification | Task B: Respiratory Disease Diagnosis |
| :--- | :--- | :--- |
| **What is being classified?** | **Acoustic events** within a single breath cycle (`Normal`, `Crackle`, `Wheeze`, `Both`). | **Underlying clinical pathology** of the patient (`COPD`, `Pneumonia`, `Healthy`, `URTI`, etc.). |
| **Annotation Granularity** | Annotated per **respiratory cycle** (`6,898` labels across `920` files). | Annotated per **patient** (`126` patient labels applied across `920` files). |
| **Physiological Relationship** | **Crackles** are brief, explosive, non-musical sounds ($<25\text{ ms}$) caused by sudden airway snapping open or fluid bubbling. **Wheezes** are continuous sinusoidal musical sounds ($>80\text{ ms}$, $100\text{–}1,000\text{ Hz}$) caused by airway narrowing. | **Pneumonia**, **Bronchiectasis**, and **Bronchiolitis** frequently produce crackles, while **COPD** and **Asthma** produce wheezes, crackles, or diminished breath sounds. |
| **Why `Crackle != Pneumonia` and `Wheeze != COPD`** | 1. In ICBHI 2017, **64 of the 126 patients have COPD**, and because COPD patients were recorded across 7 chest sites, **most `Crackle` cycles (`>1,500`) and `Normal` cycles (`>2,500`) in ICBHI 2017 actually come from COPD patients!**<br>2. Conversely, a patient with `Pneumonia` has focal consolidation (e.g., only in Posterior Left `Pl`), meaning recordings from their Anterior Right (`Ar`) chest location contain `Normal (0,0)` cycles. | If you train a neural network directly on individual cycles using the patient's disease label without accounting for normal cycles in sick patients, the network is forced to map acoustically identical `Normal` breaths to `Healthy`, `COPD`, `Pneumonia`, and `URTI` simultaneously—causing severe gradient conflict. |

**How Paper 1 Handles Both Tasks:**
* **In the Published Paper Text:** All main tables report **Task A** (4-class and 2-class respiratory sound classification at the cycle level).
* **In the Official Codebase (`util/icbhi_dataset.py`):** The authors implement a CLI flag `--class_split` with two modes:
  1. `--class_split="lungsound"`: Uses the 4-class (`--n_cls 4`) or 2-class (`--n_cls 2`) cycle annotations.
  2. `--class_split="diagnosis"`: Maps `ICBHI_Challenge_diagnosis.txt` to either 3 disease groups (`--n_cls 3`: `Healthy=0`, `Chronic [COPD, Bronchiectasis, Asthma]=1`, `Non-Chronic [URTI, LRTI, Pneumonia, Bronchiolitis]=2`) or all 8 individual diseases (`--n_cls 8`).

---

### 2.B Complete Data Preparation Pipeline (Paper 1)

Below is the exact sequential pipeline implemented in Paper 1 (`util/icbhi_dataset.py`, `util/icbhi_util.py`, and `main.py`), starting from the raw downloaded files on disk.

#### Stage 1: File Discovery, Split Assignment, and Annotation Parsing
1. **What is done:** The data loader reads `ICBHI_challenge_train_test.txt` to partition the `920` `.wav` filenames into `train` (`539` files) and `test` (`381` files), then parses each corresponding `.txt` annotation file to build a metadata list of `(wav_path, start_time, end_time, label)` tuples.
2. **Why it is necessary:** Ensures that training and test sets are strictly separated at the patient/file level before any signal processing occurs.
3. **Exact Method / Algorithm:** String splitting on whitespace/tabs per line of each `.txt` file (`open(txt_path).readlines()`).
4. **Input and Output Formats:**
   * **Input:** `ICBHI_challenge_train_test.txt` and `920` `.txt` annotation files.
   * **Output:** Python list of `4,142` training cycle metadata dicts and `2,756` testing cycle metadata dicts.
5. **Reported Parameters:** None (deterministic file parsing).
6. **Changes to Audio / Representation:** None yet (metadata indexing stage).
7. **How Labels Are Assigned and Preserved:** Each cycle row's `(crackle, wheeze)` flags are converted via `get_label(crackle, wheeze)` into an integer `0, 1, 2, 3` and stored alongside the timestamp bounds.
8. **Implementation Details & Potential Errors:** One `.txt` file in ICBHI has trailing whitespace/empty lines; always strip whitespace and ignore empty lines (`if not line.strip(): continue`) to get the exact `6,898` cycle count.

#### Stage 2: Raw Audio Loading, Resampling to 16 kHz, and Cycle Slicing
1. **What is done:** Each full `.wav` file is loaded from disk, resampled to **`16,000 Hz`**, and sliced into individual respiratory cycle waveforms using the `[start_time, end_time]` timestamps from the `.txt` file.
2. **Why it is necessary:** Standardizes the three native hardware sampling rates (`4 kHz`, `10 kHz`, `44.1 kHz`) to `16 kHz` (the exact sampling rate expected by AudioSet-pretrained AST and your FYP's SincNet front-end) and isolates single breathing cycles.
3. **Exact Method / Algorithm (`util/icbhi_util.py`):**
   * Loads raw audio using `librosa.load(path, sr=args.sample_rate)` or `torchaudio.load(path)` followed by `torchaudio.transforms.Resample(orig_sr, 16000)`.
   * Computes sample indices: `start_idx = int(start_time * 16000)` and `end_idx = int(end_time * 16000)`.
   * Extracts the slice: `cycle_audio = raw_audio[:, start_idx:end_idx]`.
4. **Input and Output Formats:**
   * **Input:** `.wav` file of duration $10\text{–}90\text{ s}$ at $f_s \in \{4000, 10000, 44100\}\text{ Hz}$.
   * **Output:** 1D PyTorch `FloatTensor` of shape `(1, L_cycle)` where $L_{\text{cycle}} = \lfloor(t_{\text{end}} - t_{\text{start}}) \times 16000\rfloor$, values in $[-1.0, 1.0]$.
5. **Reported Parameters:** `sample_rate = 16000` Hz (Paper Section 3.2).
6. **Changes to Audio Dimensions / Duration / Sampling Rate:** Sampling rate becomes uniformly `16,000 Hz`; duration changes from full recording ($10\text{–}90\text{ s}$) to a single variable-length cycle ($0.2\text{–}16.2\text{ s}$, i.e., $3,200\text{–}259,200$ samples).
7. **How Labels Are Assigned and Preserved:** The integer class label $y \in \{0, 1, 2, 3\}$ remains bound to the sliced tensor tuple `(cycle_audio, label)`.
8. **Implementation Details & Potential Errors:** **Never pad or normalize the full 60-second recording before slicing cycles.** Slicing must happen on the continuous recording *before* circular padding. Note also that `util/icbhi_util.py` includes an optional Butterworth bandpass filter helper, but for the `16 kHz` AST experiments, raw resampled waveforms are passed directly to Stage 3 without Butterworth filtering.

#### Stage 3: Fixed-Length Standardization (`8.0 Seconds`) via Linear Fade-In/Out Circular Padding
1. **What is done:** Every variable-length respiratory cycle tensor `(1, L_cycle)` is standardized to an exact duration of **`8.0 seconds` (`128,000` samples at `16,000 Hz`)** using linear fade-in/out ramping followed by circular repetition (`repeat_pad`) or truncation.
2. **Why it is necessary:** Deep neural networks (and AST's fixed 2D positional embedding grid) require uniform input tensor dimensions across mini-batches. Simple zero-padding introduces dead silence blocks, while un-ramped circular repeating causes a sharp step-function jump between the last sample and first sample of the cycle, creating a broadband click in the spectrogram that mimics a pulmonary crackle.
3. **Exact Method / Algorithm (`_pad_sample` in `util/icbhi_util.py`):**
   * Step 3a: Compute fade ramp length: `fade_len = int(sample_rate / fade_samples_ratio) = int(16000 / 16) = 1000` samples (`62.5 ms`).
   * Step 3b: If `L_cycle >= 2 * fade_len`, multiply the first `1,000` samples of the cycle by a linear ramp `torch.linspace(0.0, 1.0, 1000)` (`fade_in`) and the last `1,000` samples by `torch.linspace(1.0, 0.0, 1000)` (`fade_out`).
   * Step 3c: If `L_cycle > 128,000`, truncate to `cycle_audio[:, :128000]` (and apply `fade_out` to the final `1,000` samples).
   * Step 3d: If `L_cycle < 128,000`, repeat the faded cycle tensor $\lceil 128000 / L_{\text{cycle}} \rceil$ times along the time axis and slice the first `128,000` samples.
4. **Input and Output Formats:**
   * **Input:** Variable-length 1D `FloatTensor` of shape `(1, L_cycle)`.
   * **Output:** Fixed-length 1D `FloatTensor` of shape `(1, 128000)`.
5. **All Reported & Code-Verified Parameters:**
   * `desired_length = 8` seconds (`128,000` samples at `16,000 Hz`, reported in Paper Section 3.2).
   * `pad_types = 'repeat'` (circular repetition, Paper Section 3.2).
   * `fade_samples_ratio = 16` (`62.5 ms` fade ramp, verified in `util/icbhi_util.py`).
6. **Changes to Audio Dimensions:** Tensor length is fixed to `(1, 128000)` (`8.0 seconds`).
7. **How Labels Are Assigned and Preserved:** Unchanged (`label` $y \in \{0,1,2,3\}$).
8. **Implementation Details & Potential Errors:** Failing to include the `62.5 ms` fade-in/fade-out ramp before `.repeat()` is one of the most common mistakes when re-implementing ICBHI pipelines from paper text alone.

#### Stage 4: Kaldi Log Mel-Filterbank (`Fbank`) Spectrogram Generation
1. **What is done:** The 8-second (`128,000`-sample) 1D waveform is converted into a 2D sequence of **128-bin Log Mel-Filterbank (`Fbank`)** acoustic features.
2. **Why it is necessary:** Provides a time-frequency representation identical to the AudioSet pretraining format required by the Audio Spectrogram Transformer (AST) and 2D CNN baselines (`ResNet-18/34/50`, `CNN6`).
3. **Exact Method / Algorithm (`util/icbhi_util.py`):**
   ```python
   fbank = torchaudio.compliance.kaldi.fbank(
       waveform,
       htk_compat=True,
       sample_frequency=16000,
       use_energy=False,
       window_type='hanning',
       num_mel_bins=128,
       dither=0.0,
       frame_shift=10.0,
       frame_length=25.0
   )
   ```
4. **Input and Output Formats:**
   * **Input:** 1D `FloatTensor` of shape `(1, 128000)`.
   * **Output:** 2D `FloatTensor` of shape `(798, 128)` (representing `798` time frames $\times$ `128` Mel frequency bins), expanded to `(1, 798, 128)`.
5. **All Reported & Code-Verified Parameters (Paper Section 3.2 & `util/icbhi_util.py`):**
   * `sample_frequency`: `16000` Hz
   * `frame_length` (window size): `25.0` ms (`400` samples at `16 kHz`)
   * `frame_shift` (hop size): `10.0` ms (`160` samples at `16 kHz`, meaning `15.0 ms` overlap)
   * `window_type`: `'hanning'` (Hann window)
   * `num_mel_bins`: `128`
   * `htk_compat`: `True`
   * `use_energy`: `False`
   * `dither`: `0.0`
   * `snip_edges`: `True` (Kaldi default, which produces exactly $1 + \lfloor(128000 - 400)/160\rfloor = 798$ frames).
6. **Changes to Representation & Dimensions:** 1D time-domain waveform `(1, 128000)` becomes a 2D time-frequency log-Mel matrix `(1, 798, 128)`. *(Note: In `util/icbhi_dataset.py`, for CNN backbones, the tensor is permuted/interpolated to `(1, 128, 798)` or resized via `transforms.Resize`, whereas AST expects `(B, 798, 128)` or `(B, 1, 798, 128)`).*
7. **How Labels Are Assigned and Preserved:** Unchanged.
8. **Implementation Details & Potential Errors:** Using `librosa.feature.melspectrogram` with default center-padding (`center=True`) instead of `torchaudio.compliance.kaldi.fbank` yields `801` frames instead of `798` frames and uses a different log scaling (`10 * log10` vs natural `ln`), which breaks compatibility with pretrained AudioSet AST weights! Always use `torchaudio.compliance.kaldi.fbank`.

#### Stage 5: Spectrogram Standard Score Normalization
1. **What is done:** The Fbank spectrogram tensor is normalized using fixed global mean and standard deviation constants.
2. **Why it is necessary:** Centers the input distribution around zero with unit-scale variance matching the exact statistics used when AST was pretrained on AudioSet.
3. **Exact Method / Formula:**
   $$\text{Fbank}_{\text{norm}} = \frac{\text{Fbank} - (-4.2677393)}{4.5689974 \times 2.0}$$
4. **Input and Output Formats:** `FloatTensor` of shape `(1, 798, 128)` in $\rightarrow$ normalized `FloatTensor` of shape `(1, 798, 128)` out.
5. **All Reported & Code-Verified Parameters:**
   * Paper Section 3.2 reports rounded constants: `mean = -4.27`, `std = 4.57`.
   * Repository `util/icbhi_dataset.py` uses exact AudioSet constants: `mean = -4.2677393`, `std = 4.5689974`, dividing by `std * 2`.

#### Stage 6: Online Spectrogram Data Augmentation (`SpecAugment`)
1. **What is done:** During training only (`train` split), random contiguous bands of time frames and Mel frequency bins are masked out on the fly.
2. **Why it is necessary:** Prevents the high-capacity Transformer (`86M` parameters) from overfitting to specific narrow-band stethoscope resonances or fixed temporal offsets.
3. **Exact Method / Algorithm (`util/augment.py`):** Applies `torchaudio.transforms.TimeMasking` and `torchaudio.transforms.FrequencyMasking` (with fill value set to the spectrogram's mean value).
4. **Input and Output Formats:** `FloatTensor` `(1, 798, 128)` $\rightarrow$ masked `FloatTensor` `(1, 798, 128)`.
5. **All Reported & Code-Verified Parameters (Paper Section 3.3 & `util/augment.py`):**
   * `time_mask_param` ($T$): `160` frames maximum mask width.
   * `freq_mask_param` ($F$): `48` bins maximum mask width.
   * Number of masks applied per spectrogram: `2` time masks and `2` frequency masks (`num_mask = 2`).
   * Masking fill value: Mean value of the individual spectrogram.
   * Time warping: Explicitly disabled (`excluded for simplicity`, Paper Section 3.3).

---

### 2.C Exact Dataset Split (Paper 1)

#### 1. Official 60/40 Patient-Level Split Breakdown
Paper 1 strictly uses the **Official ICBHI 2017 Challenge Split** (`ICBHI_challenge_train_test.txt`), which partitions the dataset at the **Patient Level** (`60%` training / `40%` testing). Zero patients appear in both splits.

**Table 2.1: Exact Recording and Respiratory Cycle Counts in the Official ICBHI 60/40 Split (Paper 1, Section 3.1)**

| Dataset Split | Unique Patients | Audio Recordings (`.wav`) | Normal (`0`) | Crackle (`1`) | Wheeze (`2`) | Both (`3`) | Total Cycles | Split Ratio (Cycles) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Training Set** | 77 *(reported as 79 in text)* | 539 | 2,063 | 1,215 | 501 | 363 | **4,142** | 60.05% |
| **Testing Set** | 49 | 381 | 1,579 | 649 | 385 | 143 | **2,756** | 39.95% |
| **Total Database** | **126** | **920** | **3,642** | **1,864** | **886** | **506** | **6,898** | **100.00%** |

*(Note on Patient Count Discrepancy: Paper 1 Section 3.1 writes "79 and 49 patients in train and test sets", which sums to 128 instead of 126. Parsing the actual unique `Patient_ID` prefixes in `ICBHI_challenge_train_test.txt` confirms there are exactly **126 unique patients** total: **77 patients** in `train` and **49 patients** in `test`. The cycle counts `4,142` and `2,756` reported in Paper 1 are 100% exact).*

#### 2. Patient-Level Disease Diagnosis Breakdown Across the 126 Patients
When running the repository in Disease Diagnosis mode (`--class_split="diagnosis"`), the 126 patients and 920 recordings distribute across the 8 diseases in `ICBHI_Challenge_diagnosis.txt` as follows:

**Table 2.2: ICBHI 2017 Disease Diagnosis Distribution & Mapping to 3-Class Repo / 4-Class FYP Ontology**

| Original ICBHI Disease Label | Total Patients (`126`) | Total Recordings (`920`) | Total Cycles (`6,898`) | Paper 1 Repo 3-Class Mapping (`--n_cls 3`) | Your FYP 4-Class Ontology (`Section 5.1`) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Healthy** | 26 | 35 | 322 | `0: Healthy` | `0: Normal` |
| **Pneumonia** | 6 | 37 | 285 | `2: Non-Chronic` | `1: Pneumonia (Acute LRTI)` |
| **Bronchiolitis** | 6 | 13 | 160 | `2: Non-Chronic` | `1: Pneumonia (Acute LRTI)` |
| **LRTI** | 2 | 2 | 32 | `2: Non-Chronic` | `1: Pneumonia (Acute LRTI)` |
| **COPD** | 64 | 793 | 5,776 | `1: Chronic` | `2: COPD` |
| **URTI** | 14 | 23 | 213 | `2: Non-Chronic` | `3: Other Abnormality` |
| **Bronchiectasis** | 7 | 16 | 104 | `1: Chronic` | `3: Other Abnormality` |
| **Asthma** | 1 | 1 | 6 | `1: Chronic` | `3: Other Abnormality` |

#### 3. Data Leakage Prevention & Validation Protocol
* **How Data Leakage is Prevented:** Because `ICBHI_challenge_train_test.txt` assigns all recordings of any given `Patient_ID` exclusively to `train` or `test`, no patient's lungs, voice, heartbeats, or recording session ever cross between training and testing.
* **Validation Split Discrepancy (Paper vs. Code):**
  * The official ICBHI 2017 benchmark defines only `train` (`4,142` cycles) and `test` (`2,756` cycles) with no official validation file.
  * In `main.py` of the official repository, all `4,142` training cycles are used for training, the model is evaluated on the `2,756` test cycles after every epoch, and the best test score across 50 epochs is logged across **5 random seeds** (`--seed 1` to `5`).
  * **Recommendation for Your FYP (Strict Leak-Free Validation):** When tuning hyperparameters or early stopping for your FYP, split the 77 training patients using `StratifiedGroupKFold(n_splits=5)` (grouping by `patient_id`) so 62 patients form your training set, 15 patients form your validation set, and the 49 official test patients are touched **only once** at final evaluation.

---

### 2.D AI Model Architecture (Paper 1 — Layer-by-Layer)

#### 1. Text-Based Architecture & Tensor Flow Diagram
```text
====================================================================================================
PAPER 1: AUDIO SPECTROGRAM TRANSFORMER (AST) + PATCH-MIX CONTRASTIVE LEARNING PIPELINE
====================================================================================================

Input Audio (1, 128000) @ 16 kHz ──► Kaldi Fbank + Norm + SpecAugment ──► X ∈ R^(B × 1 × 798 × 128)
                                                                                    │
                                                                                    ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: 2D OVERLAPPING PATCH EMBEDDING (models/ast.py)                                          │
│ • Conv2d(in_channels=1, out_channels=768, kernel_size=(16, 16), stride=(10, 10), padding=0)      │
│ • Frequency axis patches: floor((128 - 16) / 10) + 1 = 12 patches                                │
│ • Time axis patches:      floor((798 - 16) / 10) + 1 = 79 patches                                │
│ • Output Grid: (B, 768, 12, 79) ──► Flatten(2) & Transpose(1, 2) ──► E ∈ R^(B × 948 × 768)       │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                                                    │
                                                                                    ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: BILINEARLY INTERPOLATED POSITIONAL EMBEDDING                                            │
│ • Pretrained AudioSet PosEmbed (1, 1212, 768) reshaped to (1, 768, 12, 101)                      │
│ • Interpolated along time axis from 101 ──► 79 frames ──► P_patch ∈ R^(1 × 948 × 768)            │
│ • Element-wise Addition: E' = E + P_patch ∈ R^(B × 948 × 768)                                    │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                                                    │
                          ┌─────────────────────────────────────────────────────────┴──────────────┐
                          │ (Clean Path: Unmixed Tokens E'_i)          (Mixed Path: Patch-Mix)     │
                          ▼                                                                        ▼
┌───────────────────────────────────────────────────┐    ┌─────────────────────────────────────────┐
│ Prepend Learnable [CLS] (1,1,768) + [DIST] (1,1,768)│    │ Sample β ~ Beta(5.0, 5.0)               │
│ + PosEmbed_cls_dist (1, 2, 768)                   │    │ λ = max(β, 1 - β) ∈ [0.5, 1.0]          │
│ Clean Token Sequence: S_clean ∈ R^(B × 950 × 768) │    │ Mix (1-λ) patches from random sample m: │
└───────────────────────────────────────────────────┘    │ Ẽ_i = M ⊙ E'_i + (1 - M) ⊙ E'_m         │
                          │                              │ Prepend [CLS] & [DIST] ──► S_mix        │
                          │                              └─────────────────────────────────────────┘
                          └──────────────────────────────┬─────────────────────────────────────────┘
                                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: 12 × TRANSFORMER ENCODER BLOCKS (Shared Weights, DeiT-Base / ViT-Base Backbone)         │
│ For block l = 1 ... 12:                                                                          │
│   1. x_norm1 = LayerNorm(x, normalized_shape=768, eps=1e-6)                                      │
│   2. qkv     = Linear(768 ──► 2304, bias=True) ──► Reshape to 12 heads × 64 head_dim             │
│   3. attn    = Softmax((Q @ K^T) / sqrt(64)) @ V ──► Linear(768 ──► 768)                         │
│   4. x       = x + attn                                                 [Residual Connection 1]  │
│   5. x_norm2 = LayerNorm(x, normalized_shape=768, eps=1e-6)                                      │
│   6. mlp     = Linear(768 ──► 3072) ──► GELU() ──► Linear(3072 ──► 768)                          │
│   7. x       = x + mlp                                                  [Residual Connection 2]  │
│ Final Norm: x_out = LayerNorm(x, normalized_shape=768, eps=1e-6) ∈ R^(B × 950 × 768)             │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                         │
                                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 4: TOKEN POOLING (CLS + DIST AVERAGE)                                                      │
│ • Extract token 0 ([CLS]) and token 1 ([DIST]): z = 0.5 * (x_out[:, 0, :] + x_out[:, 1, :])      │
│ • Produces Clean Representation z_i ∈ R^(B × 768) and Mixed Representation z̃_i ∈ R^(B × 768)     │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
                          │                                                                        │
                          ▼ (Clean Representation z_i)                    (Mixed Representation z̃_i)▼
┌───────────────────────────────────────────────────┐    ┌─────────────────────────────────────────┐
│ STAGE 5A: CLASSIFICATION HEAD                     │    │ STAGE 5B: CONTRASTIVE PROJECTOR h(·)    │
│ • LayerNorm(768) ──► Linear(768 ──► 4)            │    │ • Linear(768 ──► 768) ──► ReLU()        │
│ • Outputs Logits ŷ_i ∈ R^(B × 4)                  │    │   ──► Linear(768 ──► 768) [proj_dim]    │
│ • Cross-Entropy Loss L_CE(ŷ_i, y_i)               │    │ • L2-Normalize h(z̃_i), stop_grad(z_i)   │
└───────────────────────────────────────────────────┘    │ • Patch-Mix Contrastive Loss L_CL       │
                                                         └─────────────────────────────────────────┘
```

#### 2. Complete Layer-by-Layer Specification Table (AST + Patch-Mix Projector)

| Layer / Block Name | Layer Type | Input Shape | Kernel / Hidden Dim | Stride / Heads | Activation / Norm | Output Shape | Learnable Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Input Fbank** | 2D Tensor | `(B, 1, 798, 128)` | — | — | AudioSet Z-Norm | `(B, 1, 798, 128)` | `0` |
| **`patch_embed.proj`** | `Conv2d(1, 768)` | `(B, 1, 798, 128)` | `16 × 16` | `10 × 10` | None | `(B, 768, 79, 12)` | `197,376` |
| **Flatten & Transpose** | Reshape | `(B, 768, 79, 12)` | — | — | — | `(B, 948, 768)` | `0` |
| **`pos_embed` (Interpolated)** | Learnable Param | `(B, 948, 768)` | `950 × 768` | — | Element-wise Add | `(B, 950, 768)` | `729,600` |
| **`cls_token` & `dist_token`** | Learnable Param | `(1, 1, 768)` each | `2 × 768` | — | Concat at dim 1 | `(B, 950, 768)` | `1,536` |
| **`blocks[0..11].norm1`** | `LayerNorm(768)` | `(B, 950, 768)` | `768` | — | `eps=1e-6` | `(B, 950, 768)` | `1,536 × 12` |
| **`blocks[0..11].attn.qkv`** | `Linear(768, 2304)` | `(B, 950, 768)` | `768 → 2304` | `12 heads` (`d=64`) | Softmax Attention | `(B, 950, 768)` | `1,771,776 × 12` |
| **`blocks[0..11].attn.proj`** | `Linear(768, 768)` | `(B, 950, 768)` | `768 → 768` | — | Residual Add | `(B, 950, 768)` | `590,592 × 12` |
| **`blocks[0..11].norm2`** | `LayerNorm(768)` | `(B, 950, 768)` | `768` | — | `eps=1e-6` | `(B, 950, 768)` | `1,536 × 12` |
| **`blocks[0..11].mlp.fc1`** | `Linear(768, 3072)` | `(B, 950, 768)` | `768 → 3072` | — | `GELU` | `(B, 950, 3072)` | `2,362,368 × 12` |
| **`blocks[0..11].mlp.fc2`** | `Linear(3072, 768)` | `(B, 950, 3072)` | `3072 → 768` | — | Residual Add | `(B, 950, 768)` | `2,360,064 × 12` |
| **`norm` (Final Backbone)** | `LayerNorm(768)` | `(B, 950, 768)` | `768` | — | `eps=1e-6` | `(B, 950, 768)` | `1,536` |
| **Token Pooling** | Mean of `[0, 1]` | `(B, 950, 768)` | — | — | `0.5*(CLS + DIST)` | `(B, 768)` | `0` |
| **Classifier (`mlp_head`)** | `LayerNorm` + `Linear` | `(B, 768)` | `768 → 4` | — | Logits | `(B, 4)` | `4,612` |
| **Projector `h(·)` (Train Only)**| 2-Layer MLP | `(B, 768)` | `768 → 768 → 768` | — | `ReLU` + `F.normalize` | `(B, 768)` | `1,181,184` |

* **Total Parameters:** `~86.1M` in AST backbone + `4,612` in 4-class linear classifier + `1.18M` in training-only contrastive projector.
* **ResNet-18 Baseline Architecture in Paper 1's Repo (`models/resnet.py`):**
  When `--model resnet18` is passed (matching your FYP Table 2 baseline), the 1-channel spectrogram `(B, 1, 798, 128)` is repeated across 3 channels (or fed to a modified 1-channel `conv1`), passed through standard ImageNet-pretrained `ResNet-18` (`conv1` $7\times 7$, `maxpool`, `layer1` [2 blocks, 64 ch], `layer2` [2 blocks, 128 ch], `layer3` [2 blocks, 256 ch], `layer4` [2 blocks, 512 ch], `AdaptiveAvgPool2d(1,1)` $\rightarrow$ `(B, 512)`), and classified by `Linear(512, 4)`.

---

### 2.E Training Procedure (Paper 1)

#### 1. Batch Creation & Label Encoding
* **Batch Size:** `B = 8` for AST (`B = 128` for CNN/ResNet baselines).
* **Shuffling:** `DataLoader(..., shuffle=True, drop_last=True)` during training (`drop_last=True` ensures consistent batch sizes for contrastive negative pairing).
* **Label Encoding:** Integer targets $y_i \in \{0, 1, 2, 3\}$ for Cross-Entropy loss.

#### 2. Exact Mathematical Loss Formulation
During each training step on a mini-batch of $B = 8$ spectrograms $\{X_1, \dots, X_B\}$:
1. **Clean Forward Pass:** All $B$ unmixed spectrograms pass through patch embedding and the 12 Transformer blocks to yield clean feature vectors $z_i \in \mathbb{R}^{768}$ and logits $\hat{y}_i \in \mathbb{R}^4$.
   * **Clean Cross-Entropy Loss ($\mathcal{L}_{\text{CE}}$):**
     $$\mathcal{L}_{\text{CE}} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(\hat{y}_{i, y_i})}{\sum_{c=0}^{3} \exp(\hat{y}_{i, c})}$$
     *(Note: When training vanilla CE baselines without Patch-Mix, inverse class frequency weights $w_c$ are applied inside $\mathcal{L}_{\text{CE}}$; when training with Patch-Mix Contrastive Loss, unweighted CE is used).*
2. **Patch-Mixed Forward Pass:**
   * Generate a random permutation of batch indices $m = \text{randperm}(B)$.
   * Draw $\beta \sim \text{Beta}(\alpha, \alpha)$ with $\alpha = 5.0$, and set $\lambda = \max(\beta, 1 - \beta) \in [0.5, 1.0]$.
   * For each sample $i$, randomly select $\lfloor \lambda \cdot 948 \rfloor$ patch tokens from $E'_i$ and the remaining $948 - \lfloor \lambda \cdot 948 \rfloor$ patch tokens from $E'_m$ to construct the mixed patch sequence $\tilde{E}_i$.
   * Pass $\tilde{E}_i$ through the shared 12 Transformer blocks to obtain the mixed representation $\tilde{z}_i \in \mathbb{R}^{768}$, then pass $\tilde{z}_i$ through the 2-layer MLP projector $h(\cdot)$.
   * Apply $L_2$ normalization to $h(\tilde{z}_i)$ and to detached clean representations $\text{stop}(z_i), \text{stop}(z_m)$:
     $$\hat{u}_i = \frac{h(\tilde{z}_i)}{\|h(\tilde{z}_i)\|_2}, \quad \hat{v}_j = \frac{\text{stop}(z_j)}{\|\text{stop}(z_j)\|_2} \quad \forall j \in \{1, \dots, B\}$$
3. **Patch-Mix Contrastive Loss ($\mathcal{L}_{\text{PatchMix-CL}}$ — Paper Equation 2):**
   $$\mathcal{L}_{\text{PatchMix-CL}} = -\frac{1}{B} \sum_{i=1}^{B} \left[ \lambda \cdot \left(\frac{\hat{u}_i^\top \hat{v}_i}{\tau}\right) + (1 - \lambda) \cdot \left(\frac{\hat{u}_i^\top \hat{v}_m}{\tau}\right) - \log \sum_{j=1}^{B} \exp\left(\frac{\hat{u}_i^\top \hat{v}_j}{\tau}\right) \right]$$
   where temperature $\tau = 0.06$.
4. **Total Loss ($\mathcal{L}_{\text{total}}$ — Paper Equation 3):**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \gamma \cdot \mathcal{L}_{\text{PatchMix-CL}} \quad (\text{with } \gamma = 1.0)$$

#### 3. Weight Updates, Optimizer, Scheduler, and Momentum Moving Average (EMA)
* **Optimizer:** `Adam` (with `lr = 5e-5`, `weight_decay = 1e-4` for AST; `lr = 1e-3` for ResNet/CNN).
* **Scheduler:** Cosine Annealing (`torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)`).
* **Epochs:** `50` epochs for pretrained models (`AST`, `ResNet` with ImageNet/AudioSet weights); `200` epochs when training from scratch.
* **Parameter Moving Average Update (`--ma_update`, `--ma_beta 0.5`):**
  * Paper Section 3.3 explicitly states: *"To mitigate instability during training, we applied a momentum update with a coefficient of 0.5 to all learnable parameters."*
  * In `main.py`, at the end of every training epoch, the current model weights $\theta_t$ are blended with the previous epoch's weights $\theta_{t-1}$:
    $$\theta_t \leftarrow 0.5 \cdot \theta_{t-1} + (1 - 0.5) \cdot \theta_t$$

---

### 2.F Testing and Evaluation (Paper 1)

#### 1. Exact Mathematical Metric Definitions
Let $M \in \mathbb{N}^{4 \times 4}$ be the 4-class confusion matrix over the $2,756$ official test cycles, where rows $i \in \{0, 1, 2, 3\}$ represent true labels (`Normal`, `Crackle`, `Wheeze`, `Both`) and columns $j \in \{0, 1, 2, 3\}$ represent predicted labels. Let $N_i = \sum_{j=0}^{3} M_{i,j}$ be the total ground-truth test samples for class $i$ ($N_0 = 1579, N_1 = 649, N_2 = 385, N_3 = 143$).

1. **Specificity ($S_p$):**
   $$S_p = \frac{M_{0,0}}{N_0} = \frac{M_{0,0}}{1579}$$
2. **Sensitivity ($S_e$ — 4-Class Task):**
   $$S_e^{\text{(4-class)}} = \frac{M_{1,1} + M_{2,2} + M_{3,3}}{N_1 + N_2 + N_3} = \frac{M_{1,1} + M_{2,2} + M_{3,3}}{1177}$$
3. **Sensitivity ($S_e$ — 2-Class Task):**
   *(Evaluates the exact same 4-class model by counting any abnormal class predicted as any abnormal class as a True Positive)*:
   $$S_e^{\text{(2-class)}} = \frac{\sum_{i=1}^{3} \sum_{j=1}^{3} M_{i,j}}{N_1 + N_2 + N_3} = \frac{\sum_{i=1}^{3} \sum_{j=1}^{3} M_{i,j}}{1177}$$
4. **Official ICBHI Score (`Score` — Primary Benchmark Metric):**
   $$\text{Score} = \frac{S_p + S_e}{2}$$

#### 2. Complete Published Test Results (Official 60/40 Split — Mean $\pm$ Std over 5 Seeds)

**Table 2.3: Architecture & Pretraining Ablation on Official 60/40 Test Split (Paper 1, Table 1 — Standard CE Loss)**

| Model Backbone | Pretrained Weights | Specificity ($S_p$ %) | Sensitivity ($S_e$ %) | **Official ICBHI Score (%)** |
| :--- | :---: | :---: | :---: | :---: |
| **CNN6** | Scratch | $68.56 \pm 2.39$ | $27.87 \pm 4.19$ | $48.22 \pm 1.15$ |
| **ResNet-18** | Scratch | $70.19 \pm 2.57$ | $27.95 \pm 1.26$ | $49.07 \pm 0.90$ |
| **ResNet-34** | Scratch | $69.39 \pm 4.54$ | $31.59 \pm 3.92$ | $50.49 \pm 0.56$ |
| **ResNet-50** | Scratch | $72.25 \pm 3.35$ | $28.58 \pm 2.13$ | $50.41 \pm 0.72$ |
| **ViT-Base** | Scratch | $68.18 \pm 1.88$ | $30.55 \pm 1.56$ | $49.37 \pm 0.35$ |
| **AST** | Scratch | $68.62 \pm 2.75$ | $30.40 \pm 2.40$ | $49.51 \pm 0.65$ |
| **ResNet-18** | ImageNet (IN) | $76.19 \pm 1.89$ | $32.51 \pm 1.33$ | $54.35 \pm 0.34$ |
| **ResNet-34** | ImageNet (IN) | $77.15 \pm 1.09$ | $33.83 \pm 0.96$ | $55.49 \pm 0.54$ |
| **ResNet-50** | ImageNet (IN) | $77.81 \pm 1.24$ | $34.77 \pm 1.27$ | $56.29 \pm 0.30$ |
| **ViT-Base** | ImageNet (IN) | $78.51 \pm 1.78$ | $32.81 \pm 1.29$ | $55.66 \pm 0.44$ |
| **AST** | ImageNet (IN) | $79.20 \pm 1.95$ | $34.90 \pm 1.49$ | $57.05 \pm 0.49$ |
| **CNN6** | AudioSet (AS) | $76.72 \pm 1.85$ | $37.14 \pm 1.97$ | $56.93 \pm 0.35$ |
| **AST** | AudioSet (AS) | $78.36 \pm 1.65$ | $39.57 \pm 1.40$ | $58.97 \pm 0.52$ |
| **AST** | **ImageNet + AudioSet (IN + AS)** | **$77.14 \pm 3.35$** | **$41.97 \pm 2.21$** | **$59.55 \pm 0.88$** |

**Table 2.4: Comparison Against Baselines & State-of-the-Art on Official 60/40 Test Split (Paper 1, Table 3)**

| Task | Method / Paper | Backbone | Pretraining | Specificity ($S_p$ %) | Sensitivity ($S_e$ %) | **Official ICBHI Score (%)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **4-Class** | LungRN+NL (Ma et al., 2020) | ResNet-NL | — | $63.20$ | $41.32$ | $52.26$ |
| **4-Class** | RespireNet (Gairola et al., 2021) | ResNet-34 | IN | $72.30$ | $40.10$ | $56.20$ |
| **4-Class** | ARSC-Net (Xu et al., 2021) | BiResNet | — | $67.13$ | $46.38$ | $56.76$ |
| **4-Class** | Co-Tuning (Nguyen & Pernkopf, 2022) | ResNet-50 | IN | $79.34$ | $37.24$ | $58.29$ |
| **4-Class** | SupCon +SCL (Moummad et al., 2023) | CNN6 | AS | $75.95$ | $39.15$ | $57.55$ |
| **4-Class** | AST Baseline (Standard CE) | AST | IN + AS | $77.14 \pm 3.35$ | $41.97 \pm 2.21$ | $59.55 \pm 0.88$ |
| **4-Class** | AST + Mixup (Input Level) | AST | IN + AS | $81.15 \pm 1.98$ | $39.32 \pm 2.09$ | $60.23 \pm 0.65$ |
| **4-Class** | AST + CutMix (Input Level) | AST | IN + AS | $77.67 \pm 1.28$ | $41.49 \pm 1.15$ | $59.58 \pm 0.72$ |
| **4-Class** | AST + Patch-Mix (CE Loss) | AST | IN + AS | $80.19 \pm 2.22$ | $41.19 \pm 1.72$ | $60.69 \pm 0.48$ |
| **4-Class** | **AST + Patch-Mix Contrastive (Proposed)** | **AST** | **IN + AS** | **$81.66 \pm 1.88$** | **$43.07 \pm 2.80$** | **$62.37 \pm 0.61$** |
| **2-Class** | Co-Tuning (Nguyen & Pernkopf, 2022) | ResNet-50 | IN | $79.34$ | $50.14$ | $64.74$ |
| **2-Class** | AST Baseline (Standard CE) | AST | IN + AS | $77.14 \pm 3.35$ | $56.40 \pm 2.33$ | $66.77 \pm 0.86$ |
| **2-Class** | AST + Patch-Mix (CE Loss) | AST | IN + AS | $80.19 \pm 2.22$ | $53.97 \pm 1.56$ | $67.08 \pm 0.60$ |
| **2-Class** | **AST + Patch-Mix Contrastive (Proposed)** | **AST** | **IN + AS** | **$81.66 \pm 1.88$** | **$54.96 \pm 2.74$** | **$68.31 \pm 0.53$** |

---

### 2.G Complete Reproduction Instructions (Paper 1)

#### 1. Software, Python Environment & Exact Dependencies
```bash
# 1. Create dedicated Python 3.9 environment
conda create -n icbhi_patchmix python=3.9 -y
conda activate icbhi_patchmix

# 2. Install PyTorch 1.13.1 + torchaudio 0.13.1 (CUDA 11.7)
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url [https://download.pytorch.org/whl/cu117](https://download.pytorch.org/whl/cu117)

# 3. Install exact timm==0.4.5 and scientific audio dependencies
# CRITICAL: timm MUST be version 0.4.5 because models/ast.py overrides timm's PatchEmbed internal attributes
pip install timm==0.4.5 librosa==0.9.2 scipy numpy pandas scikit-learn tqdm wget
```

#### 2. Repository Setup, Pretrained Weights & Data Placement
```bash
# 1. Clone the official repository
git clone [https://github.com/raymin0223/patch-mix_contrastive_learning.git](https://github.com/raymin0223/patch-mix_contrastive_learning.git)
cd patch-mix_contrastive_learning

# 2. Download and extract the official ICBHI 2017 dataset
mkdir -p data/icbhi_dataset/audio_test_data
wget [https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip](https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip)
unzip ICBHI_final_database.zip -d data/icbhi_dataset/audio_test_data/

# Note: If unzip creates a nested subfolder data/icbhi_dataset/audio_test_data/ICBHI_final_database/,
# move all .wav and .txt files directly into data/icbhi_dataset/audio_test_data/:
mv data/icbhi_dataset/audio_test_data/ICBHI_final_database/* data/icbhi_dataset/audio_test_data/ 2>/dev/null || true
```
*(Note on Pretrained AudioSet Weights: When `--audioset_pretrained` is passed for the first time, `models/ast.py` automatically downloads `audioset_10_10_0.4593.pth` from MIT's official Dropbox/server into `./pretrained_models/`).*

#### 3. Exact Training & Evaluation Commands
* **Command 1: Reproduce Proposed AST + Patch-Mix Contrastive Learning (`62.37%` Score):**
  ```bash
  python main.py \
      --dataset icbhi \
      --data_folder ./data/icbhi_dataset/audio_test_data/ \
      --class_split lungsound \
      --n_cls 4 \
      --test_fold official \
      --model ast \
      --from_sl_official \
      --audioset_pretrained \
      --method patchmix_cl \
      --alpha 5.0 \
      --temperature 0.06 \
      --proj_dim 768 \
      --epochs 50 \
      --batch_size 8 \
      --optimizer adam \
      --learning_rate 5e-5 \
      --weight_decay 1e-4 \
      --cosine \
      --ma_update \
      --ma_beta 0.5 \
      --seed 1
  ```
* **Command 2: Reproduce ResNet-18 ImageNet-Pretrained Baseline (`54.35%` Score — Matches Your FYP Table 2):**
  ```bash
  python main.py \
      --dataset icbhi \
      --data_folder ./data/icbhi_dataset/audio_test_data/ \
      --class_split lungsound \
      --n_cls 4 \
      --test_fold official \
      --model resnet18 \
      --from_sl_official \
      --method ce \
      --weighted_loss \
      --epochs 50 \
      --batch_size 128 \
      --optimizer adam \
      --learning_rate 1e-3 \
      --weight_decay 1e-4 \
      --cosine \
      --ma_update \
      --ma_beta 0.5 \
      --seed 1
  ```
* **Command 3: Reproduce Respiratory Disease Diagnosis (`--class_split diagnosis`):**
  ```bash
  python main.py \
      --dataset icbhi \
      --data_folder ./data/icbhi_dataset/audio_test_data/ \
      --class_split diagnosis \
      --n_cls 3 \
      --test_fold official \
      --model ast \
      --from_sl_official \
      --audioset_pretrained \
      --method ce \
      --weighted_loss \
      --epochs 50 \
      --batch_size 8 \
      --optimizer adam \
      --learning_rate 5e-5 \
      --cosine \
      --ma_update \
      --ma_beta 0.5
  ```
* **Command 4: Evaluate a Saved Checkpoint Only (`--eval`):**
  ```bash
  python main.py \
      --dataset icbhi \
      --data_folder ./data/icbhi_dataset/audio_test_data/ \
      --class_split lungsound \
      --n_cls 4 \
      --test_fold official \
      --model ast \
      --eval \
      --pretrained_ckpt ./save/icbhi_ast_patchmix_cl_.../best.pth
  ```