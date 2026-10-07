# Our FYP Audio Preprocessing Plan

This document defines the exact preprocessing steps we will follow to transform the raw ICBHI 2017 dataset into a clean, consistent format ready for our SincNet → 1D-CNN → Mamba-3 audio pipeline.

This plan was designed after carefully studying two published research papers that used the same dataset, understanding what our specific AI architecture requires, and thinking through the pros and cons of every decision.

---

## Context: What our AI pipeline expects

Our AI model (SincNet → 1D-CNN → Mamba-3) requires the following exact input:

* **Sample Rate:** 16 kHz
* **Channels:** Mono (1 channel)
* **Duration:** Exactly 5 seconds
* **Samples:** 16,000 × 5 = 80,000 samples per audio chunk
* **Tensor Shape:** `[batch_size, 1, 80000]`
* **Labels:** Integer `0, 1, 2, or 3` (Normal, COPD, Pneumonia, Others)

Everything in this preprocessing plan exists to produce data in exactly that format.

---

## What we learned from the two papers

| Decision | Paper 1 (1D-CNN CDSS) | Paper 2 (EasyNet) | Our FYP |
| :--- | :--- | :--- | :--- |
| Dataset | ICBHI 2017 | ICBHI 2017 + KAUH | ICBHI 2017 |
| Resample to | 4 kHz | 4 kHz | **16 kHz** |
| Segment duration | 2.7 sec cycles | 3 sec frames | **5 sec chunks** |
| Normalization | Not explicitly stated | Yes | **Yes** |
| Data balancing | SMOTE | Not stated | **Yes (method TBD)** |
| Bandpass filter | Not used | Not used | **Not used (SincNet handles this)** |
| Input to AI | 1D raw waveform | 1D raw waveform | **1D raw waveform** |

**Key takeaways that shaped our plan:**
1. Both papers confirmed that feeding raw 1D waveforms (not spectrograms) works for lung sound classification. This validates our raw-waveform approach.
2. Both papers resampled to a common rate. We do the same, but at 16 kHz instead of 4 kHz, because SincNet needs higher frequency resolution.
3. Both papers segmented into fixed-duration chunks. We do the same, but at 5 seconds to give Mamba-3 enough temporal context.
4. Neither paper applied a bandpass filter before their CNN. Since SincNet explicitly learns its own frequency bands during training, a hard bandpass filter before SincNet could remove useful information.
5. EasyNet normalized the waveforms. This is important because different stethoscopes record at different volumes.

---

## The Preprocessing Steps (In Order)

### Step 1: Load the Disease Labels

* **What we do:** Read `patient_diagnosis.csv` and map each Patient ID to one of our 4 target classes.
* **Mapping:**
  * `Healthy` → `0` (Normal)
  * `COPD` → `1` (COPD)
  * `Pneumonia` → `2` (Pneumonia)
  * `URTI, Bronchiectasis, Bronchiolitis, LRTI, Asthma` → `3` (Others)
* **Data Representation:** A Python dictionary: `{patient_id: integer_label}`
* **Why this is Step 1:** We need to know the label for every patient *before* we start processing their audio files. The label is determined by the patient ID, which is embedded in each `.wav` filename (e.g., `130_1p2_Pl_sc_AKGC417L.wav` → Patient 130).

**Pros:**
* Simple one-time read from a CSV.
* Cleanly reduces 8 diseases down to 4 actionable categories.

**Cons:**
* The "Others" class groups together 5 very different diseases. This could make the "Others" class acoustically noisy (different diseases sound different). However, this is intentional — our system is not designed to diagnose every possible disease, just COPD and Pneumonia specifically.

---

### Step 2: Load the Raw Audio

* **What we do:** For each of the 920 `.wav` files, load the raw audio waveform and its original sampling rate.
* **Data Representation:** A 1D array of amplitude values (e.g., `[0.02, -0.01, 0.04, ...]`) plus the original sample rate (which varies: 4 kHz, 10 kHz, or 44.1 kHz).
* **Why:** This is the starting point. The `.wav` files are the actual lung sound recordings.

**Pros:**
* We work with the original unmodified data.

**Cons:**
* Files have inconsistent sample rates and durations. This is exactly what the remaining steps fix.

---

### Step 3: Convert to Mono

* **What we do:** If any audio file has more than one channel (stereo), we convert it to mono by averaging the channels.
* **Data Representation:** Still a 1D waveform, but guaranteed to be single-channel.
* **Why:** Our pipeline expects exactly 1 channel. SincNet's first convolution operates on `[1, 80000]`, meaning it reads one channel of 80,000 samples. Multiple channels would break the input shape.

**Pros:**
* Ensures mathematical consistency.
* Reduces data size if any stereo files exist.

**Cons:**
* In practice, almost all ICBHI recordings are already mono (recorded from a single stethoscope microphone), so this step is mostly a safety check. But it costs nothing to include.

---

### Step 4: Resample to 16 kHz

* **What we do:** Convert every audio file to exactly **16,000 samples per second**.
* **Data Representation:** Still a 1D waveform, but now on a standardized 16 kHz grid. A 10-second recording will always contain exactly 160,000 samples.
* **Why we chose 16 kHz (not 4 kHz like the papers):**
  1. **SincNet needs higher frequency resolution.** SincNet's learnable filters have a kernel size of 251 samples. At 16 kHz, this corresponds to a ~15.7 ms analysis window — a very good resolution for capturing the fine structure of crackles and wheezes. At 4 kHz, the same 251 samples would cover ~62.8 ms, which is too coarse for fine-grained frequency learning.
  2. **Broader frequency range.** At 16 kHz, the Nyquist frequency is 8 kHz, meaning SincNet can explore frequencies up to 8 kHz. While most lung sounds are below 2 kHz, some high-pitched wheezes and bronchial sounds extend above 2 kHz. SincNet will *learn* which frequencies matter — we should not pre-limit its options with a low sample rate.
  3. **Both papers used 4 kHz because their CNNs were simple.** Their CNNs did not have a dedicated frequency-learning layer. Our SincNet is specifically designed to discover important frequency bands, so giving it a richer frequency space (up to 8 kHz) is the right decision.

**Pros:**
* Consistent temporal scale across all recordings.
* Rich frequency content for SincNet to explore.
* 16 kHz is a widely used standard in audio ML research.

**Cons:**
* Produces more samples per second than 4 kHz (4× more data). This increases storage and computation slightly, but is manageable for 920 recordings and is necessary for SincNet's frequency resolution.

---

### Step 5: Segment into 5-Second Chunks (with Padding)

* **What we do:** Cut every resampled audio file into non-overlapping chunks of exactly **5 seconds** (80,000 samples each).
  * If the remaining tail of a recording is **shorter than 5 seconds:** Pad it with zeros (silence) at the end to reach exactly 80,000 samples.
  * If the recording is **longer than 5 seconds:** Split it into multiple 5-second chunks. For example, a 20-second recording produces 4 chunks.
* **Data Representation:** Multiple fixed-length 1D waveforms, each exactly `[80,000]` samples.
* **Why we chose 5 seconds (not 2.7s or 3s like the papers):**
  1. **Mamba-3 needs sufficient temporal context.** Mamba-3's entire purpose is to model *long-range* temporal relationships across the recording. If we give it only 2.7 seconds of data, the sequence passed to Mamba (after SincNet + CNN compression) would be very short (~359 time positions instead of ~997). A 5-second window gives Mamba ~997 positions to work with, which is enough temporal context to capture meaningful long-range breathing patterns.
  2. **Disease-level classification needs more context.** Paper 1 classified individual crackles and wheezes (very short events). We classify entire *diseases* (COPD vs Pneumonia). Diseases manifest over multiple breathing cycles, so a longer window captures more diagnostic information per chunk.
  3. **Multiple chunks per patient increases training data.** Splitting longer recordings into 5-second chunks gives us more training examples without any artificial data generation.

**Pros:**
* Fixed input size — every chunk is exactly 80,000 samples.
* 5 seconds captures enough breathing cycles for disease-level patterns.
* Longer recordings produce multiple training examples naturally.

**Cons:**
* Padded chunks (from short recordings) contain silence at the end. The model may need to learn to ignore trailing zeros. However, this is a well-known and manageable issue in audio ML.
* No overlap between chunks means some diagnostic events sitting at chunk boundaries could be split in half. An alternative would be overlapping windows (e.g., 50% overlap), but this significantly increases the dataset size and is not necessary for a first implementation.

---

### Step 6: Amplitude Normalization

* **What we do:** Normalize each 5-second chunk so its amplitude values are scaled to a consistent range.
* **Method:** Per-chunk normalization. Divide each chunk's waveform by its maximum absolute amplitude value, scaling all values to the range `[-1.0, 1.0]`.
* **Data Representation:** Still a 1D waveform of 80,000 samples, but now the amplitude values are scaled.
* **Why (learned from Paper 2 — EasyNet):**
  1. **Different stethoscopes produce different volumes.** The ICBHI dataset was recorded using multiple devices (Meditron, AKG microphone, etc.). A recording from a high-sensitivity microphone could have amplitudes 10× larger than one from a basic stethoscope. Without normalization, the neural network might learn *"Loud = Disease"* instead of learning the actual acoustic pattern.
  2. **Stabilizes training.** Neural networks train faster and more reliably when the input values are in a consistent numerical range. Large amplitude swings between training examples can cause unstable gradients.
  3. **SincNet's internal batch normalization helps, but pre-normalization is still good practice.** While SincNet does apply batch normalization internally after its filters, starting with cleanly normalized input gives the first layer a more stable starting point.

**Pros:**
* Removes volume bias caused by different recording equipment.
* Training converges faster and more stably.
* Very simple to implement (one line of code per chunk).

**Cons:**
* If a chunk is mostly silence (e.g., a heavily padded short recording), the normalization could amplify background noise. Mitigation: we can add a small epsilon value to prevent division by near-zero (e.g., divide by `max(abs(chunk), 1e-6)`).

---

### Step 7: No Bandpass Filter (Deliberate Decision)

* **What we do:** We deliberately do **NOT** apply a bandpass filter (such as a 50–2000 Hz Butterworth filter).
* **Why this is a conscious decision:**
  1. **SincNet IS our frequency filter.** SincNet's entire purpose is to learn 80 optimal frequency bands directly from the data. If we manually cut off frequencies below 50 Hz or above 2000 Hz before SincNet even sees the data, we are making a human assumption about which frequencies matter. SincNet should decide this on its own during training.
  2. **Neither of the two papers we studied used a bandpass filter.** Both Paper 1 and Paper 2 did not report applying a bandpass filter before their CNNs, and both achieved strong results.
  3. **Risk of removing useful information.** Some high-pitched wheezes or subtle high-frequency bronchial sounds might sit above 2000 Hz. A hard bandpass filter would permanently destroy this information before SincNet can evaluate it.
  4. **The 16 kHz resampling already acts as a natural low-pass filter.** By resampling to 16 kHz, we inherently cannot represent frequencies above 8 kHz (Nyquist theorem). So extremely high-frequency noise is already removed.

**Pros:**
* SincNet retains full freedom to discover the most diagnostically useful frequency bands.
* No risk of accidentally removing important frequency information.
* Simpler preprocessing code.

**Cons:**
* Very low frequencies (below ~20 Hz), such as DC offset or vibration noise, will be present in the input. However, SincNet can learn to ignore these by not placing any filter in that range. If DC offset becomes a problem during training, we can revisit this decision and add a simple high-pass filter at a very low cutoff (e.g., 20 Hz) as a minimal intervention.

---

### Step 8: Patient-Level Train/Test Split

* **What we do:** Split the 126 patients into a training set and a testing set (e.g., 80% train, 20% test), then assign all audio chunks belonging to a patient to that patient's set.
* **Data Representation:** Two separate lists of audio chunk filenames with their labels.
* **Why this must be done by PATIENT, not by audio file:**
  1. **Preventing data leakage.** A single patient can have 5, 10, or even 20 audio recordings from different chest locations. If we randomly split by *file*, chunks from the same patient could end up in both the training and testing sets. The model would then partially "memorize" that patient's voice/breathing style during training, and unfairly recognize it during testing. This would give us a fake high accuracy that does not reflect real-world performance.
  2. **Both papers implicitly did this.** Proper medical AI research always ensures patient-level separation between train and test.
  3. **Stratified split.** We should additionally ensure each disease class is proportionally represented in both the train and test sets (stratified split), so the test set does not accidentally end up with zero Pneumonia patients.

**Pros:**
* Honest, unbiased evaluation of model performance.
* Results reflect real-world generalization to unseen patients.

**Cons:**
* With only 6 Pneumonia patients and 1 Asthma patient, the split is tricky. A stratified patient-level split helps, but with very few patients in some classes, the test set statistics will have high variance. This is a fundamental limitation of the ICBHI dataset, not a flaw in our approach.

---

### Step 9: Handle Class Imbalance

* **What we do:** After the train/test split, balance the *training set only* so the model sees roughly equal numbers of examples from each of the 4 classes.
* **When:** This is done AFTER the train/test split. We never touch the test set.
* **Possible methods (to be decided during implementation):**
  1. **Audio Data Augmentation:** Create new training examples by applying small random transformations to existing audio chunks (e.g., slight time-shifting, adding quiet Gaussian noise, small speed perturbation). This is the most natural approach for audio data because the augmented examples are still realistic lung sounds.
  2. **SMOTE on raw waveforms:** As used by Paper 1. SMOTE generates synthetic data points by interpolating between existing samples. However, SMOTE was originally designed for tabular feature vectors, and applying it directly to 80,000-sample raw waveforms is less standard.
  3. **Weighted Loss Function:** Instead of creating more data, tell the AI to pay *more attention* to mistakes on rare classes (like Pneumonia) by increasing their loss weight. This does not change the dataset at all but adjusts how the model learns.
  4. **Oversampling (simple duplication):** Simply copy the minority class examples multiple times. Easy to implement but can lead to overfitting on those exact duplicated examples.
* **Why this is critical (learned from Paper 1):**
  * Our dataset has: COPD = 64 patients, Healthy = 26, URTI = 14, Pneumonia = 6, Bronchiolitis = 6, Bronchiectasis = 7, LRTI = 2, Asthma = 1.
  * After mapping: COPD(1) dominates heavily. Without balancing, the model would learn to always predict "COPD" because that gives it the highest raw accuracy during training.

**Pros:**
* Prevents the model from being biased toward the majority class.
* Multiple methods available — we can experiment and pick the best one.

**Cons:**
* Augmentation adds complexity and computation to the training pipeline.
* Over-aggressive augmentation can create unrealistic audio that hurts model performance.
* The fundamental problem is that we have very few Pneumonia patients (only 6). No augmentation method can fully compensate for such a small original sample.

---

### Step 10: Save the Preprocessed Dataset

* **What we do:** Write the final cleaned data to disk in an organized structure.
* **Output Structure:**
  ```
  processed_audio/
  ├── train/
  │   ├── patient101_chunk1.wav
  │   ├── patient101_chunk2.wav
  │   ├── patient104_chunk1.wav
  │   └── ...
  ├── test/
  │   ├── patient110_chunk1.wav
  │   └── ...
  └── metadata.csv
  ```
* **The `metadata.csv` file contains:**
  | filename | patient_id | label | original_diagnosis | split |
  | :--- | :--- | :--- | :--- | :--- |
  | patient101_chunk1.wav | 101 | 3 | URTI | train |
  | patient104_chunk1.wav | 104 | 1 | COPD | train |
  | patient110_chunk1.wav | 110 | 0 | Healthy | test |
* **Why:** Having a clean folder of perfectly shaped `.wav` files and a single CSV file makes it extremely easy to build a PyTorch `Dataset` class that loads the data during training.

---

## Complete Pipeline Summary

```
ICBHI 2017 Raw Dataset
        │
        ▼
Step 1: Read patient_diagnosis.csv
        Map 8 diseases → 4 classes (0, 1, 2, 3)
        │
        ▼
Step 2: Load each .wav file
        │
        ▼
Step 3: Convert to Mono (safety check)
        │
        ▼
Step 4: Resample to 16 kHz
        │  (1D waveform, standardized time scale)
        ▼
Step 5: Segment into 5-second chunks
        │  Pad short recordings, split long ones
        │  Each chunk = 80,000 samples
        ▼
Step 6: Normalize amplitude to [-1.0, 1.0]
        │  (1D waveform, consistent volume)
        ▼
Step 7: No bandpass filter (SincNet handles this)
        │
        ▼
Step 8: Patient-level train/test split
        │  (Prevents data leakage)
        ▼
Step 9: Balance training set (augmentation or weighted loss)
        │
        ▼
Step 10: Save cleaned .wav files + metadata.csv
        │
        ▼
Ready for: SincNet → 1D-CNN → Mamba-3
           Input shape: [batch, 1, 80000]
```
