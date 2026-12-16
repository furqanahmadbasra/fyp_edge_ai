# Ternary-Diagnostic — Defense Q&A Log

A running log of every technical and defense question asked, with exact, code-verified answers in plain English.

---

## Q1. Do we train the text model on ICD-10 / RFV codes? At inference time, if a patient gives their history as text (not codes), how do we handle it?

**Short Answer:** **No** — the model is **never** trained on ICD-10 or RFV codes.

* **ICD-10 codes (`DIAG1..DIAG5`, e.g. `J18`, `J44`)** are only used during data preparation (`nhamcs.py`) to assign the ground-truth answer label (`y`: `normal`, `pneumonia`, `copd`, `other_respiratory`). The model never sees ICD-10 codes as inputs.
* **RFV codes (`RFV1..RFV5`, e.g. `1440.0`)** in NHAMCS are converted into plain symptom words (`"cough"`, `"shortness_of_breath"`, `"wheeze"`, etc.) by `complaints_from_rfv()` before training.
* **What the model actually trains on (`TriageRecord`):** Demographics/vitals (`age`, `sex`, `resp_rate`, `spo2`, `temperature_c`, `heart_rate`, `sbp`) + symptoms (`complaints` checklist and/or `chief_complaint` free text).
* **How plain-text inference works (`ClinicalTokenizer` in `tokenizer.py`):**
  1. `sanitize_complaint()` strips any diagnosis words (`pneumonia`, `COPD`, `asthma`, etc.) so the model relies only on symptoms.
  2. `detect_complaints()` uses regex patterns (`COMPLAINT_PATTERNS`) to map plain phrases (e.g. *"trouble breathing"* $\rightarrow$ `shortness_of_breath`, *"productive cough"* / *"phlegm"* $\rightarrow$ `sputum`) into the exact same symptom tokens used in training.
  3. `encode()` converts the detected symptoms and any entered vitals into token IDs from the 50-token vocabulary and runs `TextEncoder`. Zero medical codes are needed at inference.

---

## Q2. Does "dataset building" mean we made a synthetic dataset? Did we train the tokenizer, and how does it know what is a symptom in a sentence?

**Short Answer:** **No** to both — the dataset is **real hospital data**, and the student tokenizer is a **fixed, rule-based 50-token clinical dictionary** (not trained).

* **Real Dataset (`build_nhamcs_cohort`):** "Dataset building" means reading the real **US CDC NHAMCS Emergency Department survey files (`ed2016.zip`–`ed2022.zip`)**, filtering adult respiratory visits (`14,127` clean visits), and turning fixed-width hospital columns into a clean table. *(Synthetic data is only used in `tests/` for fast CPU unit tests, never for real training or reported metrics.)*
* **Fixed 50-Token Tokenizer (`ClinicalTokenizer`):**
  * **Vitals:** Binned deterministically using fixed clinical thresholds (`V2_EDGES`, e.g. `SpO2 < 90` $\rightarrow$ `spo2_lt_90`). Missing or impossible values emit no token.
  * **Symptoms:** Detected from free text via hand-crafted regex patterns (`COMPLAINT_PATTERNS`); unmatched free text maps to `other_complaint`.
  * **Order-Invariant:** `TextEncoder` has **no positional embeddings** — it treats tokens as an unordered checklist, so word order does not matter. *(By contrast, the `Bio_ClinicalBERT` teacher uses its own pretrained WordPiece tokenizer on full serialized sentences.)*

---

## Q3. How do we defend the 50-token rule-based tokenizer? What if there is a spelling mistake or missed symptom? And what about severity/contextual info (e.g., how severe a symptom is)?

### A. How to Defend the 50-Token Rule-Based Tokenizer
1. **Matches Real Rural Triage (WHO IMCI / TIMCI):** Frontline workers at rural clinics do not write long English paragraphs; they fill structured checklists (age, SpO2, RR, temp, cough/SOB/wheeze checkboxes). TIMCI (Beynon et al., 2024) showed structured pulse-oximetry + checklist triage raised severe pneumonia detection from `42%` to `84%`.
2. **Massive Parameter & Memory Savings:** A standard WordPiece/BPE embedding table (`Bio_ClinicalBERT` has `28,996` tokens $\times$ `256` dims) would cost **`7.42M` parameters (~`7.4 MB` at INT8)** just for the embedding layer alone. Our `50`-token table uses only **`12,800` parameters (`12.8 KB`)**, keeping the entire `TextEncoder` at **`0.81 MB`** and **`13 ms`** CPU latency.
3. **Empirically Justified:** Expanding from `32` (`v1`) to `50` (`v2`) tokens gained **`+3.3` val macro-F1 pts** (`0.426 -> 0.459`) and stayed within **`1.1` macro-F1 pts** of the `110M`-parameter `Bio_ClinicalBERT` teacher (`0.458 -> 0.447` on the clean cohort).

### B. Spelling Mistakes & Missed Symptoms (Honest Answer)
* **Current Behavior:** Because `detect_complaints()` uses exact regex patterns, a spelling typo in free text (e.g. *"whzeing"*) or an unlisted symptom will **not** match the 9 core symptom tokens and will fall back to `other_complaint`.
* **How It Is Mitigated:** In the UI (`gradio_app.py`), the 9 core symptoms are **explicit checkboxes**, so the health worker does not have to type or spell them manually. Adding fuzzy matching (`difflib`/edit-distance) at the regex step is a trivial, zero-retraining future improvement.

### C. How Severity & Context Are Handled
* **Objective Physiological Severity IS Captured:** Severity is encoded quantitatively through the **50-token vital-sign bands** — `6` levels for `SpO2` (`<88`, `88-90`, `90-92`, `92-94`, `94-96`, `>=96`), `6` levels for `RR` (`>=30` severe tachypnea vs `12-16` normal), and `7` levels for `Temperature` (`>=39°C` high fever vs `37.5-38°C`).
* **Narrative Context IS NOT Captured (Honest Limitation):** Temporal/narrative details (e.g. *"cough for 3 weeks vs 2 days"*, *"gradual vs sudden onset"*, *"smoking history"*) are **not** captured by the 50-token student. Crucially, NHAMCS itself only records short RFV tags (`"cough"`, `"other symptom"`), not full clinical notes — which is why `Bio_ClinicalBERT` (`0.458` F1) and the 50-token student (`0.447` F1) perform almost identically on NHAMCS.

---

## Q4. Is our focus on building a commercial product, or are we doing research?

**Short Answer:** **We are doing applied AI research, NOT building a commercial hospital product.**

* Our FYP is an **applied research study and reference prototype** investigating **Research Gap 1**: whether `W1.58A8` 1.58-bit ternary encoders can compress clinical audio, chest X-ray, and structured triage models by `>= 10x` (`< 4 MB`) without losing the diagnostic accuracy of `FP32` teachers on small medical datasets.
* It is **not** a certified medical device or doctor replacement — every interface and report explicitly marks it as a **research prototype / CADt decision-support proof-of-concept** requiring clinical validation before real-world deployment.

---

## Q5. How do we strongly defend the 50-token student on severity/context without sounding weak?

**Panel-Ready Spoken Answer:**
1. **Clinical triage is driven by vitals + cardinal symptoms, not long essays:** Under **WHO IMCI and TIMCI** guidelines, frontline respiratory triage relies on **objective vital-sign thresholds** (`SpO2`, `RR`, `Temp`, `HR`, `SBP`) plus **cardinal symptoms** (`cough`, `shortness_of_breath`, `wheeze`, `sputum`, `haemoptysis`). Our `50`-token `v2` vocabulary encodes **physiological severity directly** using `6` `SpO2` bands (`<88` up to `>=96`), `6` `RR` bands (`>=30` severe tachypnea vs normal), and `7` `Temperature` bands (`>=39°C` high fever).
2. **Controlled comparison against `Bio_ClinicalBERT`:** The `110M`-parameter `Bio_ClinicalBERT` teacher read full serialized sentences with its `28,996`-token WordPiece tokenizer, while our `0.81 MB` ternary student used only the `50`-token checklist. On the clean `14,127`-visit cohort, the student scored **`0.447` macro-F1** vs the teacher's **`0.458`** (`1.1` pt gap, well inside our `<= 5` pt NFR-03 target) — proving our `50`-token representation preserves **`~98%`** of the teacher's diagnostic signal.
3. **Checkboxes prevent typos:** In the UI, the 9 core symptoms are explicit checkboxes (no spelling errors possible); free-text regex is only a secondary fallback, and adding duration or extra fields later only requires adding tokens to the dictionary.

---

## Q6. If our FYP is research (not a commercial product), why do we talk about "remote / rural areas"? How do we defend that?

**Panel-Ready Spoken Answer:**
* **Remote healthcare is the *motivating problem domain* that defines our technical constraints — not a claim of commercial deployment.**
* Every applied AI research project needs a real-world setting to justify *why* its constraints matter:
  * **Offline inference (`0` cloud calls)** $\leftarrow$ motivated by unreliable internet in remote BHUs.
  * **`< 4 MB` (`1.58-bit` ternary, `>= 10x` compression)** $\leftarrow$ motivated by low-cost CPU/edge hardware without GPUs.
  * **Unimodal / missing-modality readiness** $\leftarrow$ motivated by clinics that may only have a stethoscope, or only a triage checklist, or only an X-ray.
* **One-line defense:** *"Remote rural clinics define our **engineering constraints**; our **contribution** is the **research** testing whether 1.58-bit ternary quantization preserves teacher accuracy under those constraints."*

---

## Q7. Besides `pipeline_explorer/index.html`, have we made any other website/frontend? Do we need another one for Mid Defense?

**Short Answer:** **No other static website is needed — `pipeline_explorer/index.html` is more than enough.**

* **What UIs/Frontends currently exist in your workspace:**
  1. **`pipeline_explorer/index.html`** *(Offline interactive web app)*: Includes the 3.5-minute animated guided film (`#tour`), interactive 21-component pipeline map, live browser inference running the real trained 1.58-bit ternary text student (`#run`), layer-by-layer ternary weight inspector (`Inside 1.58-bit`), interactive results charts, and test evidence.
  2. **`Mid_Defense/2_Presentation/Ternary_Diagnostic_Mid_Defense.html`** *(Offline HTML slide deck)*: Your presentation (15 main + 13 backup slides) with speaker notes (`N`) and fullscreen (`F`).
  3. **`Ahmed_Ibrahim/implementation/ternary_diagnostic/app/gradio_app.py`** *(Python local Gradio UI)*: Runs on `127.0.0.1:7860` via `python -m ternary_diagnostic app` for local Python inference.
  4. *(On Furqan's remote `origin/main`, Furqan also added a `datavisulization/` audio signal/results dashboard for his audio experiments.)*
* **Do you need to build another frontend?**
  * **No.** Mid Defense rubrics evaluate **Requirements, Architecture & Design, Test Strategy & Traceability, MVS & Technical Feasibility, Individual Contributions, and Documentation** — not extra websites. `pipeline_explorer/index.html` already exceeds expectations as a live offline demo & defense visual aid.

---

## Q8. Audio Pipeline Deep Defense (4 kHz, 100 Hz High-Pass vs Crackles, Mel vs Log-Mel, 1D CNN, Mamba vs Transformer, DASS Teacher, Quality Gates & Edge AI)

1. **Audio -> Waves & `20,000` Samples Math:** `.wav` files are digital amplitude waves (`-1..+1`). Resampling to `4,000 Hz` over `5.0 s` gives `4,000 × 5 = 20,000` samples (`0.25 ms` per sample). By Nyquist's Theorem, `4,000 Hz` sampling preserves all sound frequencies up to **`2,000 Hz`** — where **`99.95%–99.99%`** of lung acoustic energy sits.
2. **Why `100 Hz` High-Pass Does NOT Cut Crackles:** Crackles last `5–20 milliseconds` (*duration*, not Hz!). Their **frequency** is **`350–650 Hz`** (fine crackles up to `1,000 Hz`) and wheezes are **`400–1,600 Hz`**. Heartbeats (`S1/S2`) and stethoscope skin friction live **below `100 Hz`**, so the `100–1,950 Hz` Butterworth band-pass removes heartbeats/friction while keeping 100% of crackles and wheezes.
3. **Why `5` Seconds & Loudness Normalization:** `5 s` holds `1–2` full adult breath cycles (`~3–4 s` each) and standardizes variable recordings (`3–20 s`) into uniform `[N, 1, 20000]` tensors. Loudness normalization removes microphone gain and doctor pressure differences.
4. **Mel vs. Log-Mel (`64` Slaney Bins, `50–2,000 Hz`):** Taking `log` (decibels) compresses huge energy differences so faint crackles aren't drowned out by loud breathing. `Slaney` Mel is strictly linear below `1,000 Hz` (`38` bins at `25 Hz/bin`) and wastes `0 / 64` bins on empty `>2 kHz` air.
5. **Papers (`Bae 2023 Patch-Mix AST` & `SpecAugment`):** `Bae et al. (2023)` is the `86M` (`~340 MB`) Cloud Transformer SOTA on ICBHI — validates `50–2,000 Hz` Log-Mel + AudioSet pretraining, while proving cloud Transformers fail rural clinics. `Frequency Masking` (`SpecAugment`, masking up to `8` bands / `12` frames during training) prevents overfitting.
6. **Why TWO `1D CNN`s & Why `79` Frames:** `He et al. (MVST, 2024)` showed square `16×16` 2D patches split vertical crackles and horizontal wheezes; a `1D Conv` reads all `64` frequency bins together. Layer 1 (`Conv1d 64->192, k=3`, not ternary: FP32 in training, stored as FP16 in the 0.438 MB file) extracts local features across `157` frames; Layer 2 (`BitConv1d 192->192, k=3, stride=2`) refines features and halves time to `ceil(157/2) = 79` frames (`2×` faster Mamba).
7. **Mamba (`O(T)`, `d_state=16`) vs. Transformer (`O(T²)`):** Transformer builds a `T × T` attention matrix comparing every frame to every other frame and crashed on our small 3-hospital split (`72.32%` vs Mamba's `80.36%` 3-fold Acc). Mamba updates a compressed `16`-float memory state per channel sequentially (`O(T)` linear time), runs bidirectionally (blocks 1 & 3 forward, 2 & 4 backward), and quantizes cleanly to `0.438 MB`.
8. **Teacher (`Audio DASS-Small`) & Knowledge Distillation + QAT:** Parent is `saurabhati/DASS_small_AudioSet_50.1` (`29.5M` params, `112.71 MB`, `768`-D VMamba backbone, pretrained on `2M+` AudioSet clips using `128`-bin Kaldi Log-Mel — no text vocabulary). Fine-tuned leak-free per fold (`77.37%` Acc, `0.6716` F1), then distilled via KL (`T=3.0`) + `768`-D cosine feature alignment into the `1.21M` student (`0.438 MB` in Stage 5B-2 1.58-bit QAT, beating the teacher at `0.6784` F1).
9. **Input/Output Quality Gates:** Furqan's standalone script uses `valid_samples` masking + Step 13 (`ECE 0.0466`) + Step 14 (`0.60` Referral Gate + `0.35` Pneumonia Alert). Input-quality metrics (`6` SNR/clipping/silence features) live in Ahmed's `input_quality.py` and Hassaan's `step2_quality/`.
10. **Teacher Sizes & Edge AI Focus:** Teachers (`Audio 29.5M / 112.7 MB`, `Text Bio_ClinicalBERT 110M`, `Image ViT 3.7M FP32 teacher, pre-trained on ChestX-ray14`) are **deleted before deployment**. Deployed Edge students are **`0.438 MB` (`47.67 ms` CPU)** for audio, **`0.81 MB` (`13 ms`)** for text, and **`1.06 MB` (`70 ms`)** for X-ray (`~3.4 MB` total, `0` cloud calls).


---

## Q9. Why 2 stages of Knowledge Distillation? How do Mamba Blocks 1,3 / 2,4 work? Why 1D CNN instead of patches? Is Furqan's Teacher the same architecture as the Student?

1. **Why 2 Stages of Distillation (`Stage 5A FP32` $\rightarrow$ `Stage 5B-2 1.58-Bit QAT`):**
   * Jumping straight from random weights to `1.58-bit` ternary (`{-1, 0, +1}`) on `190` patients forces the model to learn lung acoustics and survive ternary rounding noise at the same time.
   * **Stage 5A** first teaches a smooth `FP32` student (`1.21M` params) what lung diseases sound like from the Teacher (`75.26%` Acc, `0.6570` F1).
   * **Stage 5B-2** then turns on `1.58-bit` ternary QAT while keeping Teacher distillation active — letting the already-trained weights adapt to `{-1, 0, +1}` cleanly (`77.37%` Acc, `0.6784` F1, `0.438 MB`). *(By contrast, rounding without retraining in Stage 5B-1 INT8 PTQ dropped accuracy `-5.26%` to `70.00%`.)*
2. **Why Blocks 1 & 3 Read Forward and Blocks 2 & 4 Read Backward:**
   * A single Mamba block only reads left-to-right (`1 -> 79`), so early frames cannot see future breath sounds. Running both directions inside *every* block doubles CPU latency.
   * Alternating **Forward (Blocks 1, 3)** and **Backward (Blocks 2, 4)** gives every frame full past + future context across the `5`-second breath at **half the compute cost**.
3. **What Are "Patches" & Why Use `1D CNN` Instead:**
   * Vision/AST Transformers chop a `64 × 157` spectrogram into square `16 × 16` tiles ("patches"), which cuts **tall vertical crackles** into broken pieces (`He et al., MVST 2024`).
   * Our **`1D CNN` (`Conv1d 64 -> 192, k=3`)** reads **all `64` frequency bands together as one intact column** over `3` neighboring time frames (`~96 ms`), keeping crackles whole. Layer 2 (`BitConv1d 192 -> 192, stride=2`) halves frames (`157 -> 79`) so Mamba runs `2×` faster.
4. **Is Furqan's Teacher the Same Architecture as the Student? (No — and Why):**
   * **No:** Teacher is **`Audio DASS-Small`** (`29.5M` params, `112.71 MB`, `2D` `VMamba` backbone on `128 × 512` `16 kHz` Kaldi Log-Mel, `768`-D embedding). Student is **`TernaryStudentMamba`** (`1.21M` params, `0.438 MB`, `1D` `Conv1d` + `4` `1D Mamba` blocks on `64 × 157` `4 kHz` Slaney Log-Mel, `256`-D embedding).
   * **Justification:** Cross-architecture distillation (`Hinton et al., 2015`) only needs matching **output probabilities (`KL` loss, `T=3.0`)** plus a temporary linear projection (`256 <-> 768` cosine loss, deleted after training). Changing the architecture removes `16 kHz` upsampling and `2D` patching so the student is `257×` smaller and runs in `47.67 ms` on CPU.

---

## Q10. `Audio DASS-Small` was pretrained on `AudioSet` (general audio) — so the Teacher is NOT a medical specialist. How do we defend that?

**Panel-Ready Spoken Answer:**
1. **It IS fine-tuned into a medical lung specialist first:** `Audio DASS-Small` only *starts* with `AudioSet` (`2M+` general sounds) to learn universal acoustic physics (impulses, harmonics, noise separation) with **0% medical dataset leakage**. In **Stage 3**, we fine-tune it on each fold's clinical lung recordings (`190` patients) where it achieves **`77.37%` Accuracy, `0.6716` Macro-F1, `0.8680` AUROC, and `88.24%` ICBHI score** *before* it teaches the student.
2. **It beat the medical-pretrained `OPERA-CE` head-to-head by `+24.21%`:** In **Stage 4**, we tested Cambridge's respiratory-pretrained **`OPERA-CE`** (`136k+` lung sounds) on the exact same 5 folds — `OPERA-CE` scored only **`53.16%` Accuracy (`0.4700` Macro-F1)** due to `BatchNorm` cross-hospital drift.
3. **Backed by Interspeech 2025 (`Niizumi et al., M2D+Resp`):** Across 21 foundation models, Niizumi et al. independently proved **AudioSet pretraining (`0.814` AUROC) outperforms respiratory-only pretraining (`0.733` AUROC)**.

---

## Q11. The original idea mentioned episodic memory, but it is not built. How do we answer if the panel asks?

**Panel-ready spoken answer (about 40 seconds, Ahmed):**
1. **Scope:** Episodic memory is not in our approved title or scope for this year. The approved proposal left it out so that we could first build the three ternary encoders and the shared embedding space.
2. **The prerequisite exists:** Every input already becomes `256` numbers in one shared space. A memory needs exactly that.
3. **Semester 8 plan, a small on-device case memory:** Store the embeddings of past cases as compact binary or ternary codes and look up the `k` most similar ones. It has three uses:
   * It flags inputs unlike anything seen before. This is defect `D-18`: the trained audio model answers pink noise as COPD with `0.977`.
   * It helps the rare pneumonia class (`D-07`).
   * It explains a decision with similar past cases.
4. **Why not a patient-history memory across visits:** No public lung-sound dataset has repeat visits of the same patient, so we cannot validate it yet.

**If they go deeper:**
* Nearest-neighbour out-of-distribution detection: Sun et al., ICML 2022.
* Training-free key-value caches: Tip-Adapter; TDA, CVPR 2024.
* Retrieval for missing modalities: RAGPT, AAAI 2025.

**Do not say:** That it is already implemented, or any accuracy number for it.
