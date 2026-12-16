# How We Did Data Preprocessing (Complete Simple-English Guide)

> **Purpose of this guide:** Teach you every single step of our final audio data preprocessing pipeline — **what raw data we started with, what each stage does, what the audio looks like after each stage, WHY we did it that way, and WHAT WOULD HAVE GONE WRONG if we did something else.**  
> After reading this, you will be able to explain our entire preprocessing pipeline clearly to anyone (teammates, advisor, or FYP defense panel).

---

## 1. Big Picture: What Is Data Preprocessing & Why Do We Need It?

Imagine you asked **3 different hospitals in 3 different countries** to record lung sounds using **different digital stethoscopes**:
- One hospital recorded at **44,100 samples/second** (`44.1 kHz`), another at **4,000 samples/second** (`4 kHz`).
- One recording is **20 seconds** long, another is **4 seconds** long.
- One stethoscope is **very loud**, another is **very quiet**.
- One file has **heartbeats and shirt rubbing noise** mixed in.
- A few patients had **wrong labels** or **duplicate files**.

If you feed this messy raw audio straight into an AI model, the AI will get confused — or worse, it will cheat by memorizing **which stethoscope/hospital** made the recording instead of learning **lung diseases**!

**Our preprocessing pipeline turns all 3 messy hospital datasets into ONE clean, uniform, leak-free zip file:**  
`data_processed_combined_4khz_clean.zip` (`679.3 MB`)

---

## 2. What Raw Data We Started With (Names, Format, Contents & Counts)

We used **3 real, public clinical stethoscope datasets** (all `.wav` audio files + doctor diagnosis labels):

| # | Dataset Name | Country / Hospital | Raw Audio Format | What Is Inside | Final Clean 3-Class Patients Kept | Final Clean 3-Class Chunks Kept |
| :-: | :--- | :--- | :--- | :--- | :---: | :---: |
| **1** | **ICBHI 2017** | Portugal & Greece | `.wav` (`4 kHz` to `44.1 kHz`), 4 stethoscopes + `.txt` breathing-cycle timestamps | `920` recordings (`126` raw patients) with doctor diagnoses + exact timestamps for **crackles** and **wheezes** | **`96` pts** (`64` COPD, `26` Healthy, `6` Pneumonia) | **`3,737` chunks** |
| **2** | **KAUH** | King Abdullah Univ. Hospital, Jordan | `.wav` (`4,000 Hz` native), Littmann 3200 (`EP` Extended mode) + `Data annotation.xlsx` | `112` raw patients (`EP*.wav` files) with diagnoses and lung sound types | **`48` pts** (`34` Healthy, `9` COPD, `5` Pneumonia) | **`185` chunks** |
| **3** | **BRACETS** | Portugal | `.wav` (`44.1 / 48 kHz`), Littmann 3200 (`EXTD` mode) + `Metadata.txt` | `1,097` physical auscultations (`TbDb + TbCS`) with diagnoses (`Healthy`, `COPD`, `Infection`, `Asthma`, `ILD`) | **`46` pts** (`32` COPD, `8` Healthy, `6` Pneumonia/Infection) | **`3,512` chunks** |
| — | **TOTAL (Combined)** | **3 Hospitals** | **Unified `4,000 Hz` mono `float32` `.wav`** | **All 4 classes saved (`9,730` chunks); active 3-class subset used for training** | **`190` clean patients** (`105` COPD, `68` Healthy, `17` Pneumonia) | **`7,434` chunks** |

### Why Did We Use 3 Hospitals Instead of Just 1?
- **ICBHI alone** only has `6` Pneumonia patients and `26` Healthy patients — way too small for an AI to generalize.
- Adding **KAUH** and **BRACETS** nearly **tripled** our Pneumonia patients (`6 → 17`) and **more than doubled** our Healthy patients (`26 → 68`), AND forced our AI to work across **different stethoscopes and hospitals** (realistic for rural clinics!).

### What We Intentionally EXCLUDED (And Why!)
1. **Excluded Dataset 3 (`RespiratoryDatabase@TR`):** It was not standard clinical stethoscope data and was heavily skewed toward COPD — including it would add non-stethoscope sensor noise and bias the AI.
2. **Excluded 3 Corrupted / Mislabeled KAUH Patients (`KAUH_005`, `KAUH_007`, `KAUH_076`):**
   - **`KAUH_005` & `KAUH_007`:** Their hospital label was **"Heart Failure + COPD"** (with wet inspiratory crackles `I C E W`, which sound like Pneumonia fluid!). Our old script accidentally matched `"copd"` in the filename and mislabeled them as pure `COPD`, confusing the COPD vs. Pneumonia boundary.
   - **`KAUH_076`:** During our technical audit (CRC32 hash check), we discovered `KAUH_076` (labeled `Healthy`) was **100% bitwise identical** to `KAUH_077` (labeled `Asthma`)! Keeping it would feed an Asthma lung recording labeled as Healthy!
   - **What would have gone wrong if we kept them?** The model would learn wrong medical patterns (thinking wet heart-failure crackles = pure COPD, and Asthma wheezes = Healthy).
3. **Standardized Stethoscope Filter Mode (`EP` in KAUH, `EXTD` in BRACETS):**
   - Electronic stethoscopes like Littmann 3200 save the same breath in 3 modes (Bell, Diaphragm, Extended). We kept **only Extended mode (`EP` / `EXTD`)** so we don't duplicate the exact same patient breath 3 times and we keep the widest lung frequency band (`20–2,000 Hz`).

---

## 3. Step-by-Step Pipeline: Every Stage the Audio Goes Through

Here is the exact journey of **one raw lung recording** from start to final `.zip`:

```text
Raw Hospital .wav (4 kHz – 48 kHz, varying length & loudness)
   │
   ▼  Stage 1: Load as Mono & Remove DC Offset
   │
   ▼  Stage 2: Resample Everything to Unified 4,000 Hz
   │
   ▼  Stage 3: 5th-Order Butterworth Bandpass Filter (100 Hz – 1,950 Hz)
   │
   ▼  Stage 4: Cut into Fixed 5.0-Second Windows (20,000 samples)
   │
   ▼  Stage 5: Uniform Zero-Padding + Track Exact `valid_samples` Mask
   │
   ▼  Stage 6: RMS Energy Normalization (on real audio only) + Clip [-10, +10]
   │
   ▼  Stage 7: Patient-Disjoint Splitting (Zero Patient Leakage!)
   │
   ▼  Stage 8: Merge All 3 Hospitals + 4 Automatic QC Gates -> Final .zip
```

Let's break down **every single stage** in simple English!

---

### Stage 1: Load as Mono & Remove DC Offset
- **What we do:** Read the `.wav` file as a single-channel (mono) array of `float32` numbers, then subtract the mean: `audio = audio - mean(audio)`.
- **What the data represents now:** A 1D wave of air-pressure vibrations centered cleanly at `0.0`.
- **Why we do it:** Cheap microphones/stethoscopes often have a tiny constant electrical bias (DC offset) that shifts the entire wave up or down from zero. Subtracting the mean centers the wave at zero.
- **What could go wrong if we skipped it?** A constant DC offset creates a huge fake spike at `0 Hz` in frequency analysis and messes up volume normalization.

---

### Stage 2: Resample Everything to Unified `4,000 Hz` (Nyquist–Shannon Sampling Theorem)
- **What we do:** Convert every recording (whether `44.1 kHz`, `48 kHz`, or `16 kHz`) to **`4,000 samples per second` (`4,000 Hz`)** using an anti-aliased resampler (`librosa.resample` / polyphase filtering).
- **The Nyquist–Shannon Sampling Theorem (Simple English):**
  - To capture a sound frequency up to $f_{\max}$ cleanly **without aliasing** (fake "ghost" frequencies folding back into your audio), your sampling rate must be at least **twice the highest frequency**:
    $$f_s \ge 2 \cdot f_{\max} \qquad \Longrightarrow \qquad f_{\text{Nyquist}} = \frac{f_s}{2}$$
  - At **`4,000 Hz`**, the Nyquist limit is **`2,000 Hz`**, which cleanly captures every real frequency from `0 Hz` to `2,000 Hz`.
- **Wait — wasn't Nyquist already applied when the `.wav` was recorded? Are we applying it twice?**
  - **No!** Here is what actually happens:
    1. **During hospital recording (hardware ADC):** When a stethoscope records at `44.1 kHz`, its hardware anti-aliasing filter protects up to `22,050 Hz`; when a `Littmann 3200` (`KAUH`) records at `4 kHz`, its hardware protects up to `2,000 Hz`.
    2. **During our downsampling (`44.1 kHz → 4 kHz`):** We are lowering the ceiling from `22,050 Hz` down to `2,000 Hz`, so our digital resampler **must** apply an anti-aliasing low-pass filter below `2,000 Hz` *before* dropping samples — otherwise any high-frequency room hiss (`> 2,000 Hz`) would fold back and corrupt our lung band!
    3. **For native `4 kHz` files (`KAUH` / `Littmann 3200`):** They are already at `4,000 Hz`, so no resampling happens at all.
- **What the data represents now:** Every 1 second of lung sound is represented by exactly **`4,000` numbers**, capturing all real clinical lung frequencies (`0–2,000 Hz`) with zero aliasing.
- **Why `4,000 Hz` instead of `16,000 Hz`? (HUGE insight from our audit!):**
  - Human lung sounds live almost entirely below `2,000 Hz`:
    - Normal breath sounds: `100 – 1,000 Hz`
    - Crackles (Pneumonia/fluid): `350 – 650 Hz`
    - Wheezes (COPD/Asthma): `400 – 1,600 Hz`
  - We ran a real FFT frequency test on our recordings and proved **`99.95% – 99.99%` of all lung acoustic energy is below `2,000 Hz`**!
  - Even more important: **KAUH's native stethoscope rate is `4,000 Hz`** — by Nyquist, upsampling a `4 kHz` recording to `16 kHz` can **never** recreate real frequencies above `2,000 Hz`!
- **What went wrong earlier when we used `16,000 Hz`?**
  1. Upsampling KAUH `4 kHz → 16 kHz` invented **75% empty silence** between `2 kHz` and `8 kHz` — wasting **4× compute and memory**!
  2. Worse: ICBHI/BRACETS had tiny high-frequency hiss above `2 kHz` while KAUH had dead silence above `2 kHz` — giving the AI a **"hospital shortcut"** to guess which hospital a recording came from instead of which disease the patient had!
  3. Making all 3 hospitals `4,000 Hz` completely removed that shortcut AND made training and CPU inference much faster.

---

### Stage 3: Clinical Bandpass Filter (`100 Hz – 1,950 Hz`)
- **What we do:** Pass the `4,000 Hz` audio through a **5th-order zero-phase Butterworth bandpass filter** (`scipy.signal.butter` + `sosfiltfilt`) keeping only frequencies between **`100 Hz` and `1,950 Hz`**.
- **What the data represents now:** Clean lung sounds only — heartbeats, chest thumps, and out-of-band noise are removed, with **zero time-shift** (because `sosfiltfilt` filters forward and backward).
- **Why these exact cutoffs?**
  - **Below `100 Hz` (removed):** Mostly **heartbeats (`20–100 Hz`)**, stethoscope-on-skin friction, and room hum — not lung disease.
  - **`100 Hz – 1,950 Hz` (kept):** Contains all normal vesicular breath sounds, Pneumonia crackles, and COPD wheezes.
  - **Why `1,950 Hz` instead of `2,000 Hz`?** At `4,000 Hz` sample rate, `2,000 Hz` is the exact mathematical Nyquist wall — `butter(..., 2000, fs=4000)` crashes! Setting `1,950 Hz` stays safely below Nyquist (`97.5%`).
- **What could go wrong if we skipped it?** Strong low-frequency heartbeats (`lub-dub`) can overpower quiet lung crackles, causing the AI to focus on heart rate instead of lung sounds.

---

### Stage 4: Slice Into Fixed `5.0`-Second Windows (`20,000` Samples)
- **What we do:** Cut each long recording into fixed, non-overlapping **`5.0`-second chunks** (`5.0 s × 4,000 Hz = 20,000 samples`):
  - **In ICBHI:** We use **annotation-aware chunking** — a 5s chunk is kept only if at least **`30%`** of it overlaps with doctor-annotated breathing cycles (drops dead silence at the start/end of recordings).
  - **In KAUH & BRACETS:** We cut continuously every `5.0` seconds and discard any tiny leftover piece shorter than **`1.0` second (`4,000` samples)**.
- **What the data represents now:** Standard `5.0`-second breathing clips (each long enough to capture **1 to 2 full inhale + exhale breath cycles**, since one adult breath takes `~3–4` seconds).
- **Why fixed `5.0`-second chunks?**
  - Neural networks train in batches (e.g., `32` clips at once), so every clip in a batch must have the exact same length (`20,000` samples).
  - `5.0` seconds is the clinical sweet spot: long enough to hear a full breath cycle (inhale crackles + exhale wheezes), short enough to stay fast on a laptop CPU.
- **What could go wrong if chunks were too short (e.g., 1 second) or too long (e.g., 30 seconds)?**
  - Too short (`1s`): You might cut a breath in half and miss the exhale wheeze!
  - Too long (`30s`): Short KAUH clips (`~5–10s`) would be 80% empty padding, and CPU latency would explode.

---

### Stage 5: Uniform Zero-Padding + `valid_samples` Mask Tracking
- **What we do:** If the last chunk of a recording is shorter than `5.0` seconds (say `3.2` seconds = `12,800` samples), we fill the remaining tail (`7,200` samples) with **zeros (`0.0`)** so its length is exactly `20,000` samples, AND we save **`valid_samples = 12800`** in `metadata.csv`.
- **What the data represents now:** A `20,000`-sample array where `[0 : valid_samples]` is 100% real lung audio and `[valid_samples : 20000]` is marked silence that our model's pooling layer ignores.
- **What went wrong earlier when we used Crossfade Looping on KAUH?**
  - Earlier, KAUH padded short clips by **looping/repeating** the audio with a `25 ms` crossfade, while ICBHI and BRACETS used zero-padding.
  - That created fake repeating splice rhythms **only in KAUH**, teaching the AI another hospital shortcut! Switching **all 3 hospitals to uniform zero-padding + `valid_samples`** fixed that completely.

---

### Stage 6: RMS Energy Normalization (Real Audio Only) + Clipping `[-10, +10]`
- **What we do:**
  1. Compute the loudness (Root Mean Square energy) **strictly on the real audio `[0 : valid_samples]`**:  
     `rms = sqrt(mean(valid_audio^2))`
  2. Divide the waveform by `(rms + 1e-6)` so every recording has the same standard loudness (`RMS = 1.0`).
  3. Clip extreme spikes (like a sudden microphone drop/pop) to **`[-10.0, +10.0]`** and save as `float32`.
- **What the data represents now:** Loudness-standardized lung audio where a quiet stethoscope and a loud stethoscope have the exact same energy scale, while keeping sudden crackles intact.
- **Why compute RMS ONLY on `[0 : valid_samples]` (and NOT on the zero-padded tail)?**
  - If you included the zero-padded tail in `rms`, a `2`-second clip padded to `5` seconds would look quieter than it really is, so dividing by a smaller `rms` would artificially **blast its volume too loud**!
- **What could go wrong if we skipped normalization?** Different stethoscopes have very different gain levels — the AI could fail on a slightly quieter or louder clinic stethoscope.

---

### Stage 7: Label Mapping & Zero-Leakage Patient-Level Splitting
- **What we do:**
  1. Map all hospital labels to a unified numeric system:
     - `0 = Healthy (Normal)`
     - `1 = COPD`
     - `2 = Pneumonia` *(in BRACETS, clinical `Infection` maps here — documented transparently as a dataset note)*
     - `3 = Other` *(Asthma, Bronchiectasis, URTI, ILD, etc. — stored in the zip for completeness, filtered out during our 3-class training)*
  2. Give every patient a unique hospital-prefixed ID (`ICBHI` numeric ID, `KAUH_001`, `BRACETS_001`) so two hospitals can never accidentally share a patient number.
  3. Split strictly **by `patient_id`** (`70%` train / `15%` validation / `15%` test on disk; and during Colab 5-fold CV, `StratifiedGroupKFold` grouped by `patient_id` with `seed=0`).
- **Why split by PATIENT (and NEVER by random chunks)?**
  - One patient often has `20–50` chunks recorded in the same clinic visit.
  - **What goes horribly wrong if you split randomly by chunk?** Chunk 1 of Patient X goes into Training, and Chunk 2 of Patient X goes into Testing! The AI memorizes Patient X's heartbeat/background room noise and gets a **fake `98%` accuracy** that collapses to `50%` on a real new patient!
  - Splitting strictly by `patient_id` guarantees **100% of test patients are completely unseen people**.

---

### Stage 8: Merge All 3 Hospitals + 4 Automatic QC Gates → Final `.zip`
- **What we do:** `build_combined_dataset.py` merges `ICBHI + KAUH + BRACETS` into one folder (`data_processed_combined/`) with one unified `metadata.csv`, runs **4 mandatory Quality Control (QC) assertions**, and packages **`data_processed_combined_4khz_clean.zip`** (`679.3 MB`):
  1. **QC Gate 1 (Zero Leakage):** Asserts `0` shared `patient_id`s across `train`, `validation`, and `test`.
  2. **QC Gate 2 (Clean Cohort):** Asserts `KAUH_005`, `KAUH_007`, and `KAUH_076` are completely absent.
  3. **QC Gate 3 (Zero Duplicates):** Computes CRC32 checksum of every `.wav` file and asserts **`0` bitwise duplicate WAVs**.
  4. **QC Gate 4 (Exact Audio Contract):** Verifies every checked WAV is **`4,000 Hz`**, exact shape **`(20000,)`**, and `float32`.

### What Is Inside the Final Zip (`data_processed_combined_4khz_clean.zip`)?
```text
data_processed_combined/
├── metadata.csv        (9,730 rows total | 7,434 active 3-class rows across 190 clean patients)
├── train/              (clean 4 kHz, 5.0s float32 .wav chunks)
├── validation/         (clean 4 kHz, 5.0s float32 .wav chunks)
└── test/               (clean 4 kHz, 5.0s float32 .wav chunks)
```
Each row in `metadata.csv` tracks: `filename`, `patient_id`, `source_dataset` (`ICBHI`/`KAUH`/`BRACETS`), `source_recording_id`, `channel_id`, `chunk_id`, `valid_samples`, `label` (`0/1/2/3`), and `split`.

---

## 4. 30-Second Defense Summary (How to Explain This Out Loud!)

> *"We combined three real multi-hospital stethoscope datasets — ICBHI, KAUH, and BRACETS — giving 190 clean patients across Healthy, COPD, and Pneumonia. First, we cleaned the cohort by removing two comorbid Heart-Failure+COPD patients and one duplicate Asthma recording mislabeled as Healthy. Next, we resampled all recordings to a unified 4,000 Hz — because our spectral audit proved over 99.95% of lung sound energy lies below 2,000 Hz, eliminating 4× wasted compute and preventing hospital sample-rate shortcuts. We applied a 5th-order zero-phase Butterworth bandpass filter from 100 to 1,950 Hz to strip heartbeats and skin friction, sliced recordings into 5-second windows (20,000 samples) to capture full breath cycles, used uniform zero-padding with exact `valid_samples` masks, and applied RMS loudness normalization strictly over real audio samples. Finally, we enforced strict patient-disjoint splitting and automated CRC32 duplicate and leakage checks before packaging the clean zip archive."*
