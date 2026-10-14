# FYP Audio Preprocessing Pipeline
## Working Technical Specification for the ICBHI 2017 Lung-Sound Module

> **Document status:** Current working specification
>
> **Purpose:** Context building, implementation reference, experiment tracking, and later code development.
>
> **Important:** This pipeline is intentionally **not permanently frozen**. The stages that are structural requirements are separated from the choices that should be validated experimentally. A later experiment may change a configurable choice without changing the overall project direction.

---

# 1. Purpose and Scope

This document defines the current audio-data processing pipeline for the FYP lung-sound module.

The source dataset is **ICBHI 2017**. The intended audio encoder is:

```text
Raw respiratory waveform
        ↓
     SincNet
        ↓
     1D-CNN
        ↓
     Mamba-3
        ↓
Temporal / sequence pooling
        ↓
Chunk-level representation
        ↓
Chunk / recording aggregation
        ↓
Patient / visit-level audio representation
```

The purpose of this document is to describe, in implementation-level detail, how the original ICBHI recordings should be transformed into suitable inputs for that encoder.

This document also records the reasoning behind each preprocessing choice, the limitations of each choice, and the alternatives that may be tested later.

The main principle is:

> **Build a correct and traceable data pipeline first, establish an FP32 baseline, and then change individual decisions through controlled experiments rather than changing several parts at once.**

---

# 2. Target Learning Problem

For the current FYP scope, the audio module uses four target labels:

| Label | Class |
|---:|---|
| `0` | Normal / Healthy |
| `1` | COPD |
| `2` | Pneumonia |
| `3` | Others |

The `Others` class contains the remaining ICBHI diagnoses that are outside the two main disease targets.

The intended interpretation is:

```text
0 = no target respiratory abnormality in the available ICBHI diagnosis
1 = COPD
2 = Pneumonia
3 = another respiratory condition outside the main target classes
```

`Others` should **not** be treated as a medically uniform disease. It is a catch-all classification category used so that conditions outside the main COPD/Pneumonia targets do not have to be forced into one of those specific disease classes.

---

# 3. Model Input Contract

For the current initial configuration, the audio encoder expects each model input to have the following properties:

| Property | Current target |
|---|---|
| Representation | Raw 1D waveform |
| Sample rate | **16,000 Hz** |
| Number of channels | **1** |
| Target duration | **5 seconds** |
| Samples per target chunk | **80,000** |
| Tensor shape for one chunk | `[1, 80000]` |
| Tensor shape for a batch | `[batch_size, 1, 80000]` |
| Amplitude | Centered and normalized |
| Label | Integer `0`, `1`, `2`, or `3` |

The values above define the current **initial configuration**, not a claim that every value is theoretically optimal.

In particular, the following are intentionally configurable research choices:

- target sample rate;
- window length;
- window overlap/hop;
- normalization method;
- annotation-overlap threshold;
- augmentation settings;
- some SincNet/CNN hyperparameters;
- the exact Mamba-3 configuration.

The patient-level split rule and leakage prevention rules are not optional hyperparameters. They are data-integrity requirements.

---

# 4. High-Level Pipeline

The current working data pipeline is:

```text
ICBHI 2017 raw dataset
        ↓
Dataset indexing and diagnosis mapping
        ↓
Patient-level Train / Validation / Test split
        ↓
Read WAV + associated respiratory annotation
        ↓
Handle channel / acquisition mode
        ↓
Center waveform by removing DC offset
        ↓
Resample to 16 kHz
        ↓
Use annotations to identify useful respiratory regions
        ↓
Create fixed 5-second windows
        ↓
Zero-pad short windows when necessary
        ↓
Store valid-length / padding information
        ↓
Amplitude normalization
        ↓
No fixed bandpass filter in the initial pipeline
        ↓
Quality-control checks
        ↓
Save processed audio + metadata
        ↓
Training-only balancing / augmentation
        ↓
SincNet → 1D-CNN → Mamba-3
        ↓
Masked temporal pooling
        ↓
Chunk embeddings
        ↓
Chunk / recording aggregation
        ↓
Patient / visit-level audio embedding
```

---

# 5. Important Distinction: Three Different Layers of the Pipeline

Some operations modify the waveform itself, while others organize the dataset or change the training procedure. Keeping these categories separate will make the implementation easier to reason about.

## 5.1 Signal-level processing

These operations directly change the audio signal:

```text
channel handling
DC offset removal
resampling
windowing / chunking
zero padding
amplitude normalization
```

## 5.2 Dataset organization

These operations determine which example belongs where:

```text
diagnosis mapping
patient grouping
train / validation / test split
metadata creation
```

## 5.3 Training-time balancing

These operations change how the model sees training examples or how errors are weighted:

```text
class-weighted loss
patient-aware sampling
augmentation
```

SMOTE, duplication, or oversampling are **not automatically part of the final preprocessing pipeline**. They are candidate balancing strategies and should only be used on the training portion after patient-level splitting.

---

# 6. Stage 0: Inspect and Index the Original Dataset

Before transforming any signal, create an index of the original ICBHI data.

## 6.1 What to collect

For every recording, keep at least:

- filename;
- patient ID;
- original recording ID if separately available;
- original sample rate;
- number of channels;
- acquisition mode if it can be identified from the filename or dataset structure;
- duration;
- associated annotation filename;
- original diagnosis;
- final four-class label.

## 6.2 Why this stage exists

ICBHI contains recordings with different acquisition settings, lengths, and sampling rates. The first implementation should not hide this information.

Keeping the original properties makes it possible to inspect the dataset later and determine whether a preprocessing decision is creating an unexpected bias.

## 6.3 Recommended record relationship

Every processed example should retain a trace back to:

```text
patient
  ↓
original recording
  ↓
original channel (if applicable)
  ↓
processed chunk
```

This relationship is important for leakage checking and patient-level evaluation.

---

# 7. Stage 1: Load the Disease Labels

## 7.1 Input

Read:

```text
patient_diagnosis.csv
```

## 7.2 Label mapping

Use the current four-class mapping:

```text
Healthy              → 0
COPD                 → 1
Pneumonia            → 2
URTI                 → 3
Bronchiectasis       → 3
Bronchiolitis        → 3
LRTI                 → 3
Asthma               → 3
```

A Python dictionary can be used:

```python
patient_to_label = {
    patient_id: label
}
```

## 7.3 Why the mapping is patient-based

The ICBHI diagnosis is associated with the patient, while one patient can have multiple recordings. The patient ID in the recording filename is therefore used to connect the audio to the diagnosis.

## 7.4 Advantage

The mapping is simple and gives a clear four-class target for the FYP.

## 7.5 Limitation

The `Others` group contains acoustically different conditions. A model may therefore have difficulty learning a single clean boundary for this class.

This limitation must be kept in mind when interpreting performance.

---

# 8. Stage 2: Create the Patient-Level Dataset Split

## 8.1 Current split

Use three groups:

```text
Train       ≈ 70%
Validation  ≈ 15%
Test        ≈ 15%
```

The exact percentages may be adjusted if the very small disease groups make a mathematically stable stratified split impossible.

## 8.2 The critical rule

The split must happen at the **patient level**.

For example:

```text
Patient 101
  recording 1 → Train
  recording 2 → Train
  recording 3 → Train
  all derived chunks → Train
```

A patient must never appear in more than one of:

```text
Train
Validation
Test
```

## 8.3 Why splitting by patient is required

A patient may have several recordings and several chunks. Audio from the same person can share speaker characteristics, recording conditions, anatomy, equipment, and other non-disease information.

If one patient's recordings appear in both training and test data, the model can partially learn patient-specific characteristics rather than general disease-related patterns.

That is data leakage.

## 8.4 Stratification

The split should attempt to preserve the class distribution at the patient level.

However, some original diagnoses have very small numbers of patients. Therefore exact proportional stratification may not always be possible.

The implementation should report the final number of patients per class in each split instead of assuming that every split will be perfectly balanced.

## 8.5 Why validation is required

The validation set is used during model development for choices such as:

- sample rate;
- SincNet kernel size;
- CNN stride;
- number of Mamba blocks;
- learning rate;
- normalization method;
- annotation threshold;
- augmentation strength;
- quantization configuration.

The test set should not be repeatedly used to make these decisions.

## 8.6 Fixed split

Once a development split has been chosen, save its patient IDs and the random seed.

For reproducibility, the split should be reusable by later versions of the preprocessing and training code.

## 8.7 Very-small-class limitation

The ICBHI patient distribution is highly imbalanced. In particular, there are very few patients for Pneumonia and some of the diagnoses grouped into `Others`.

A nominal 70/15/15 split can therefore produce unstable validation/test class counts.

If this becomes a serious problem, a patient-grouped cross-validation procedure can be used on the development portion while preserving a locked final test set.

---

# 9. Stage 3: Load the Raw WAV Recording

For every recording in a split, load:

```text
waveform
original sample rate
channel count
annotation information
```

Conceptually:

```python
waveform, sample_rate = load_wav(path)
```

At this point the waveform is still in its original representation.

## Why

The raw WAV is the source signal from which all later representations are produced.

## Advantages

- No unnecessary feature extraction before SincNet.
- Keeps the input compatible with a raw-waveform architecture.

## Problems at this stage

The recordings can differ in:

- sample rate;
- duration;
- channel structure;
- amplitude scale;
- recording conditions.

The following stages standardize these differences.

---

# 10. Stage 4: Handle Channels and Acquisition Mode

This stage needs more care than a generic "convert stereo to mono" rule.

## 10.1 Single-channel recordings

If the recording is genuinely single-channel, keep it as one waveform channel.

The eventual model input will be:

```text
[1, 80000]
```

for the current 16-kHz / 5-second configuration.

## 10.2 Multichannel recordings

ICBHI includes acquisition modes associated with single/sequential-channel and simultaneous multichannel recordings.

For a simultaneous multichannel recording, different channels may correspond to different stethoscope/chest positions.

Do **not** automatically calculate:

```text
mono = (channel_1 + channel_2 + ...) / number_of_channels
```

when the channels are separate physical chest-location recordings.

## 10.3 Current handling strategy

For multichannel recordings, initially treat each physical channel as a separate mono audio example while preserving:

- patient ID;
- original recording ID;
- channel ID;
- chest-location information when available;
- diagnosis label;
- annotation timing information when applicable.

These separate channel examples are still **not independent patients**.

## 10.4 Why

A localized abnormality may be more obvious at one chest position than another. Averaging different positions can dilute the abnormal sound.

## 10.5 Advantage

Preserves location-specific acoustic information.

## 10.6 Disadvantages

- More preprocessing logic.
- More derived examples from the same patient.
- Requires careful grouping during training and evaluation.

## 10.7 Implementation requirement

The patient split must already be fixed before these derived channel examples are assigned to train, validation, or test data.

---

# 11. Stage 5: Remove DC Offset

## 11.1 Operation

Center the waveform around zero by subtracting its mean.

For a waveform `x` with `N` samples:

```text
mean = (1/N) * sum(x[n])

x_centered[n] = x[n] - mean
```

In code:

```python
waveform = waveform - waveform.mean()
```

## 11.2 Why

A constant baseline shift is a recording artifact rather than respiratory information.

In the frequency domain, a DC offset corresponds to energy at 0 Hz.

Removing it prevents the model's front end from having to account for a simple baseline shift.

## 11.3 Advantages

- Very low computational cost.
- Centers the waveform around zero.
- Does not impose a broad hand-designed respiratory bandpass.

## 11.4 Disadvantages / caution

The same operation must be applied consistently to every recording/chunk. The implementation should not accidentally calculate statistics from test data together with training data in a way that creates leakage.

---

# 12. Stage 6: Resample to 16 kHz

## 12.1 Operation

Convert the centered waveform to:

```text
16,000 samples / second
```

For a 5-second target window:

```text
16,000 × 5 = 80,000 samples
```

## 12.2 Why 16 kHz is the current initial choice

The audio architecture uses learnable SincNet filters followed by temporal processing. A 16-kHz target gives the pipeline a finer sampling grid than 4 kHz and retains a higher representable frequency range when that information exists in the original recording.

The current SincNet kernel is approximately:

```text
251 samples
```

At 16 kHz this corresponds to approximately:

```text
251 / 16000 ≈ 15.7 ms
```

At 4 kHz the same 251 samples would correspond to:

```text
251 / 4000 ≈ 62.8 ms
```

Thus, the same kernel size has a much finer temporal support at 16 kHz.

## 12.3 Important limitation of the 16-kHz decision

Resampling does **not** create frequency information that was absent from the original recording.

For a recording originally sampled at 4 kHz:

```text
Nyquist frequency = 4 kHz / 2 = 2 kHz
```

After:

```text
4 kHz → 16 kHz
```

the waveform is represented on a 16-kHz grid, but genuine original information above 2 kHz has not been recreated.

Therefore:

> **16 kHz standardizes the data and gives a finer digital time grid. It preserves higher-frequency information where that information exists in the original recording, but it does not reconstruct missing frequencies from lower-rate recordings.**

## 12.4 Nyquist range at the target rate

For a 16-kHz sampled signal, the highest representable frequency is approximately:

```text
16 kHz / 2 = 8 kHz
```

This means the high-rate source recordings can retain content in that range after appropriate resampling.

## 12.5 Advantages

- Gives every recording the same time/sample grid.
- Makes the 5-second input exactly 80,000 samples.
- Provides finer sample-level temporal resolution than 4 kHz.
- Gives SincNet access to a wider representable frequency range when present in the original recordings.

## 12.6 Disadvantages

- Four times as many samples per second as 4 kHz.
- Increased storage and compute compared with a 4-kHz configuration.
- Does not recover information absent from originally low-sample-rate recordings.

## 12.7 Experimental status

16 kHz is the **initial working choice**, not an irreversible requirement of SincNet.

A later validation experiment may compare:

```text
4 kHz
8 kHz
16 kHz
```

using the same model logic and patient split.

The decision should be based on the accuracy/efficiency trade-off rather than on the assumption that 16 kHz must be best.

---

# 13. Stage 7: Read ICBHI Respiratory-Cycle Annotations

ICBHI provides annotation files associated with the recordings. These identify respiratory-cycle timing and indicate whether crackles and/or wheezes are present.

## 13.1 What to read

For each recording, parse the annotation information containing the cycle boundaries and event labels.

Conceptually:

```text
[start_time, end_time, crackle, wheeze]
```

The exact annotation format should be handled according to the dataset files used in implementation.

## 13.2 Why annotations are useful

Blindly dividing a complete recording into consecutive 5-second blocks can create windows containing:

- mostly silence;
- long non-respiratory intervals;
- movement/stethoscope noise;
- very little actual breathing.

If every such window receives the patient's disease label, the training data contain weakly informative or misleading examples.

## 13.3 Important conceptual choice

The annotations are used to make the **5-second windows more useful**.

The project is **not** switching to respiratory-cycle classification as the final model task.

The intended target window remains approximately 5 seconds so that the temporal encoder can observe multiple respiratory events/cycles where available.

---

# 14. Stage 8: Annotation-Aware 5-Second Window Construction

## 14.1 Target size

At 16 kHz:

```text
5 seconds × 16,000 samples/second
= 80,000 samples
```

Each model chunk therefore targets:

```text
80,000 samples
```

## 14.2 Basic windowing strategy

Create fixed-duration 5-second candidate windows from the resampled recording.

The initial approach is non-overlapping:

```text
0–5 sec
5–10 sec
10–15 sec
15–20 sec
...
```

## 14.3 Annotation filter

A candidate window is kept only if it overlaps meaningful annotated respiratory activity.

The current initial rule is:

> Keep the 5-second window if it overlaps at least one annotated respiratory cycle by a minimum overlap threshold. The current working threshold is **30%** of the window/cycle overlap criterion, subject to implementation and validation.

The exact overlap definition should be made explicit in code. For example, one possible implementation is to require at least 30% of the 5-second window to overlap the union of annotated respiratory-cycle intervals.

The exact definition is an implementation detail that must be fixed before running the experiment and then kept consistent for comparisons.

## 14.4 Why not simply use respiratory cycles as the model input?

The FYP architecture was designed around a 5-second temporal window rather than individual respiratory cycles.

A full 5-second window can contain several breathing events and gives Mamba-3 more temporal context.

Therefore the annotations are being used as a **selection aid**, not as a replacement for the 5-second input design.

## 14.5 Advantages

- Reduces completely irrelevant windows.
- Uses information already supplied by the dataset.
- Reduces weakly labeled silence-only examples.
- Retains the intended 5-second model input.

## 14.6 Disadvantages

- More complicated than blind chunking.
- Requires careful conversion between annotation timestamps and waveform sample indices.
- The annotation overlap threshold becomes another configurable parameter.
- Aggressive filtering could accidentally remove useful examples if the threshold is too strict.

## 14.7 Experimental option

The initial 30% threshold may later be changed after inspecting how many chunks are retained and whether the model performance improves.

---

# 15. Stage 9: Handle Short Windows with Zero Padding

## 15.1 Why padding is required

The target input is exactly 5 seconds / 80,000 samples.

If a valid candidate region is shorter than 5 seconds, the remaining samples are appended as zeros.

Example:

```text
actual audio = 3.5 sec
3.5 × 16,000 = 56,000 samples

required = 80,000 samples

padding = 24,000 zeros
```

Final chunk:

```text
56,000 real samples + 24,000 zero samples
= 80,000 samples
```

## 15.2 Where padding is placed

The initial rule is **end padding**:

```text
[real audio][zero padding]
```

This keeps the real signal in its original order and avoids introducing artificial sound.

## 15.3 Important metadata

For every padded chunk, store:

```text
valid_samples
```

For example:

```text
filename              valid_samples
patient101_chunk3.wav 59200
```

This means:

```text
59,200 real samples
20,800 padded samples
```

The metadata may also store:

```text
padded_samples
```

if useful, although it can be derived from `80000 - valid_samples`.

## 15.4 Why the mask matters

The downstream network should know which part of the sequence is real audio and which part is padding.

After SincNet/CNN compression, the sample-level validity information will need to be converted into an appropriate temporal mask for the Mamba/pooling stages.

The exact mapping from sample mask to compressed-token mask must be determined from the actual SincNet/CNN strides.

## 15.5 Important implementation point

It is not enough to store `valid_samples` and then ignore it.

The model or pooling operation should use the information so padded portions do not receive the same influence as real respiratory audio.

## 15.6 Advantages

- Provides a consistent tensor shape.
- Does not invent artificial respiratory content.
- Keeps the original timing of the available audio.

## 15.7 Disadvantages

- Large padding ratios can make examples weak.
- The model must explicitly handle the padding mask.
- Padding can still affect earlier convolution/filter stages unless its effect is controlled or the final temporal representation is masked appropriately.

## 15.8 Possible later policy

If too many retained windows contain very little real audio, a minimum-valid-duration policy may be tested instead of accepting heavily padded windows.

That decision should be based on actual dataset statistics.

---

# 16. Stage 10: Amplitude Normalization

Normalization is applied after the target waveform/window has been constructed and centered.

## 16.1 Original approach

The earlier plan used per-chunk peak normalization:

```python
waveform = waveform / max(abs(waveform), epsilon)
```

This produces values approximately within:

```text
[-1, 1]
```

## 16.2 Problem with peak normalization

Peak normalization uses one sample, or a very small number of samples, to determine the scale.

If a quiet respiratory recording contains a sudden artifact such as a stethoscope tap, cough, movement spike, or other transient noise, the spike can become the normalization reference.

The actual breathing waveform may then become relatively small after scaling.

## 16.3 Current working candidate: RMS-based normalization

A more robust starting candidate is RMS normalization:

```text
RMS = sqrt(mean(waveform²))

waveform_normalized = waveform / (RMS + epsilon)
```

This uses overall signal energy rather than a single peak.

## 16.4 Clipping

An optional clipping step may be tested after RMS normalization, for example:

```python
waveform = clamp(waveform, -3.0, 3.0)
```

The clipping threshold is an experimental value, not a proven requirement.

It should not be applied blindly before checking whether genuine respiratory peaks are being distorted.

## 16.5 Why normalize

Different recording devices and acquisition conditions can produce different amplitude scales.

The model should focus on acoustic structure rather than simply learning that one recording source is louder than another.

Normalization also keeps the numerical scale of the network input more consistent.

## 16.6 Advantages of RMS normalization

- Less dependent on one isolated peak.
- More robust to individual transient spikes than peak normalization.
- Gives a more consistent energy scale.

## 16.7 Disadvantages

- Can still be strongly affected if an entire window contains heavy noise.
- Dividing by a very small RMS value can amplify low-level noise, so an epsilon is required.
- An inappropriate clipping threshold can distort genuine respiratory signals.

## 16.8 Important experimental rule

Do not assume RMS must be better than peak normalization.

Treat these as validation candidates:

```text
Peak normalization
RMS normalization
possibly another robust normalization method
```

Keep the same patient split while comparing them.

---

# 17. Stage 11: No Fixed Bandpass Filter in the Initial Pipeline

## 17.1 Current decision

Do not apply a hand-designed bandpass such as:

```text
50–2000 Hz Butterworth
```

before SincNet in the initial pipeline.

## 17.2 Why

SincNet itself is intended to learn frequency-selective filters from the waveform.

The current front end uses learnable Sinc filters rather than a fixed frequency representation such as a Mel spectrogram.

A manually imposed bandpass would make a strong assumption about which frequencies are useful before SincNet has seen the signal.

## 17.3 Information-preservation argument

If a fixed filter removes a frequency region, SincNet cannot recover that information later.

Therefore the initial pipeline leaves the frequency selection to the learned front end, subject to the frequency limits already imposed by the original recordings and the chosen resampling rate.

## 17.4 What "no bandpass" does NOT mean

It does not mean:

```text
all recording noise will automatically disappear
```

SincNet is not a universal artifact-removal system.

DC offset is removed explicitly, while other low-frequency vibration, motion noise, clipping, or poor recording quality may still be present.

## 17.5 Advantages

- Preserves more of the original signal before learned filtering.
- Avoids committing to a fixed respiratory frequency range.
- Keeps the front end aligned with the SincNet design.

## 17.6 Disadvantages

- Low-frequency and other recording artifacts remain available to the model.
- SincNet may need to spend some filters learning to reject unwanted regions.
- A fixed preprocessing filter might eventually prove useful and should therefore remain a testable alternative.

## 17.7 Experimental alternative

If experiments show persistent low-frequency contamination, a very mild high-pass filter can be tested later. This should be treated as an ablation/configuration change rather than silently inserted into the pipeline.

---

# 18. Stage 12: Quality-Control Checks Before Saving

Before a processed chunk is accepted, perform basic data checks.

## 18.1 Shape checks

For the current configuration:

```text
channels == 1
samples == 80,000
```

## 18.2 Numerical checks

Check for:

- NaN values;
- infinite values;
- unexpected data types;
- excessively large values;
- empty signals.

## 18.3 Audio-quality checks

Record useful statistics such as:

- original duration;
- valid duration;
- padding duration;
- RMS / energy;
- peak amplitude;
- percentage of the window covered by valid respiratory annotations.

These statistics are useful later when investigating bad predictions.

## 18.4 Relationship checks

Every processed chunk must have valid:

```text
patient_id
recording_id
channel_id (when applicable)
original_diagnosis
label
split
source_filename
chunk_id
valid_samples
```

## 18.5 Leakage checks

Before training, verify programmatically that:

```text
set(train_patient_ids)
∩ set(validation_patient_ids)
= empty
```

and similarly for all pairwise split combinations.

This should be a mandatory preprocessing validation test.

---

# 19. Stage 13: Save the Processed Dataset and Metadata

The processed data should be saved in a structure that preserves both the model-ready WAV files and their provenance.

A possible structure is:

```text
processed_audio/
│
├── train/
│   ├── patient101_record01_ch1_chunk001.wav
│   ├── patient101_record01_ch1_chunk002.wav
│   ├── patient104_record03_ch1_chunk001.wav
│   └── ...
│
├── validation/
│   ├── ...
│
├── test/
│   ├── ...
│
└── metadata.csv
```

The exact filename convention can be simplified, but it should retain enough identifiers to trace the example back to its source.

---

# 20. Recommended Metadata Schema

The metadata file should contain enough information for both training and later analysis.

At minimum:

| Field | Purpose |
|---|---|
| `filename` | Path/name of processed chunk |
| `patient_id` | Patient grouping and evaluation |
| `recording_id` | Links chunk to original recording |
| `channel_id` | Identifies source channel for multichannel recordings |
| `label` | Integer target `0–3` |
| `original_diagnosis` | Original ICBHI diagnosis |
| `split` | `train`, `validation`, or `test` |
| `chunk_id` | Identifies chunk within a recording/channel |
| `valid_samples` | Number of real samples before padding |
| `original_sample_rate` | Original source sampling rate |
| `target_sample_rate` | Current processed rate, initially 16 kHz |
| `original_duration_sec` | Duration of original recording |
| `valid_duration_sec` | Real audio duration in the chunk |
| `padding_samples` | Number of appended zero samples |
| `annotation_overlap` | Amount of respiratory-cycle overlap used for selection |
| `acquisition_mode` | `sc` / `mc` where available |

Additional quality statistics can be stored as needed.

---

# 21. Training-Only Class Imbalance Handling

Class balancing is **not applied to the validation or test set**.

The training procedure should account for the strong class imbalance without destroying patient independence.

## 21.1 Why balancing is needed

The original patient distribution is highly uneven, with COPD having many more patients than Pneumonia and some of the other diagnoses.

If the training objective is dominated by the majority class, the model can become biased toward frequent classes.

## 21.2 Why chunk-count balancing alone is dangerous

A patient with many recordings can produce many more chunks than a patient with only a few recordings.

For example:

```text
Patient A, COPD:
20 recordings × 4 chunks = 80 chunks

Patient B, Pneumonia:
2 recordings × 1 chunk = 2 chunks
```

Equalizing chunk counts by repeatedly duplicating Patient B can make the model see the same patient's acoustic environment again and again.

This does not create new patient diversity.

## 21.3 Primary candidate: class-weighted loss

Use class weights in the training objective so rare-class errors have greater influence.

Focal loss may also be investigated, but it should not be assumed to be superior to ordinary class-weighted cross-entropy without testing.

## 21.4 Secondary candidate: patient-aware sampling

A sampler can be designed so that each training epoch contains a more balanced mixture of patients/classes rather than simply balancing raw chunks.

The exact sampler must ensure that examples from the same patient remain treated as one patient group for all leakage-sensitive decisions.

## 21.5 Audio augmentation

Light, physically plausible augmentations can be applied **only to training examples**.

Candidate operations include:

- small time shifts;
- low-level additive noise;
- modest speed perturbation / time stretching.

The strength should be kept small enough that respiratory content is not changed into an unrealistic signal.

Pitch shifting should be treated cautiously for medical respiratory audio because changing frequency structure can alter the very acoustic patterns being used for diagnosis. It should not be included automatically without a specific experiment.

## 21.6 SMOTE

SMOTE is not the preferred first option for the raw waveform.

Applying conventional SMOTE directly to an 80,000-dimensional waveform can generate interpolated sample values that do not necessarily correspond to physically plausible respiratory recordings.

Therefore the initial approach should prefer:

```text
class-weighted loss
+
patient-aware sampling where needed
+
light audio augmentation
```

with SMOTE kept out of the first implementation unless a specific feature-space version is justified and tested.

## 21.7 Important limitation

No balancing method creates new patient diversity.

Six Pneumonia patients remain six Pneumonia patients even if the training set contains many augmented versions of their recordings.

---

# 22. Chunk-Level Labels vs Patient-Level Disease Labels

This is an important conceptual issue in the dataset design.

The diagnosis comes from the patient, while the model receives a 5-second audio chunk.

Therefore the initial chunk labels are **patient-derived labels**, not labels independently assigned to each chunk by a clinician.

For example:

```text
Patient 130 = COPD

recording A
    ↓
chunk 1 → label 1
chunk 2 → label 1
chunk 3 → label 1
```

This does not mean every 5-second chunk will contain an equally strong COPD acoustic signature.

A patient can have:

- quieter breathing in one chunk;
- stronger wheeze in another;
- mostly normal-sounding portions;
- movement or recording artifacts.

Therefore individual chunk predictions should not automatically be interpreted as independent disease diagnoses.

---

# 23. Chunk / Recording Aggregation

Because multiple chunks may come from one recording or one patient, the audio system needs an aggregation stage.

The intended conceptual flow is:

```text
5-sec chunk 1 → encoder → embedding 1
5-sec chunk 2 → encoder → embedding 2
5-sec chunk 3 → encoder → embedding 3
...
                     ↓
             chunk aggregation
                     ↓
          patient / visit audio embedding
```

## 23.1 Chunk embedding

After SincNet + CNN + Mamba-3, a chunk produces a learned representation rather than necessarily making the final patient diagnosis immediately.

For the current architecture, the target representation is approximately:

```text
256-dimensional chunk embedding
```

## 23.2 Aggregation methods

The first implementation can use a simple mean as a baseline:

```text
patient_embedding = mean(chunk_embeddings)
```

A more expressive option is masked attention pooling:

```text
chunk embeddings
      ↓
attention weights
      ↓
weighted sum
      ↓
patient embedding
```

The attention mechanism can give more weight to chunks containing more informative respiratory sounds and less weight to poor-quality chunks.

## 23.3 Why aggregation is needed

The final disease interpretation is more naturally associated with the patient or clinical encounter than with one arbitrary 5-second window.

Aggregation also reduces the dependence of the final representation on one short chunk.

## 23.4 Important implementation issue

Different patients may produce different numbers of chunks.

Therefore the training/data-loader design must support variable numbers of chunks per patient/recording, or define a controlled sampling policy.

---

# 24. Temporal Pooling Inside the Encoder

The Mamba-3 output will contain a sequence of temporal representations.

The initial architecture uses temporal pooling to turn this variable-length sequence into a fixed-dimensional chunk representation.

## 24.1 Padding-aware pooling

Where padding exists, the pooling operation should not treat padded positions as ordinary real observations.

A mask should be propagated to the pooling stage.

## 24.2 Mean + standard deviation pooling

One possible design is:

```text
mean → 256 dimensions
std  → 256 dimensions
concatenate → 512 dimensions
```

If the final desired chunk embedding is 256 dimensions, a projection layer is then required:

```text
512 → Linear projection → 256
```

This dimensionality should be explicitly implemented rather than assuming mean + standard deviation somehow remains 256 dimensions.

## 24.3 Alternative

A simpler mean pooling can be used first as a baseline.

This is useful because it separates the question:

> Does the encoder learn useful information?

from the separate question:

> Does a more complex pooling method improve the representation?

---

# 25. Relationship to the SincNet → 1D-CNN → Mamba-3 Architecture

The preprocessing ends when the model receives:

```text
[batch_size, 1, 80000]
```

for the current 16-kHz / 5-second configuration.

The model then performs:

```text
Raw waveform
    ↓
SincNet
    ↓
learned frequency-band representation
    ↓
1D-CNN
    ↓
local feature extraction + temporal downsampling
    ↓
Mamba-3
    ↓
sequence modelling over compressed temporal positions
    ↓
masked temporal pooling
    ↓
chunk embedding
```

A final aggregation stage then combines multiple chunk embeddings into a patient/visit-level audio representation.

---

# 26. Expected Shape Development Through the Current Architecture

The exact tensor sizes must be verified from the actual PyTorch implementation.

The current conceptual calculation is:

```text
Input:
80,000 samples

SincNet:
251-sample kernel
stride ≈ 10

Approximate output length:
~7,975 positions
```

Then the 1D-CNN applies a combined temporal downsampling factor of approximately 8.

This gives an approximate sequence length:

```text
7,975 / 8 ≈ 997 positions
```

So the intended Mamba input is approximately:

```text
~997 temporal positions × 256 feature dimensions
```

However, the exact value depends on:

- kernel sizes;
- padding;
- stride;
- pooling;
- ordering of the CNN operations.

Therefore the implementation must calculate the actual shape rather than hard-code `997` in the model description.

---

# 27. Relationship Between Padding and the Compressed Sequence

A sample-level padding mask cannot simply be copied unchanged after convolution/downsampling.

Suppose:

```text
input = 80,000 samples
valid_samples = 59,200
```

After SincNet and CNN, many original samples contribute to each output position.

Therefore the implementation needs a rule for determining which compressed temporal positions are valid.

A practical approach is to propagate validity through the same receptive-field/stride operations or to derive a compressed mask based on the amount of valid input contributing to each output position.

This must be implemented carefully because:

```text
sample mask
      ≠
token mask automatically
```

This is especially important for the Mamba/pooling stage.

---

# 28. Data Leakage Rules

The following rules should be treated as hard requirements.

## Rule 1

A patient appears in only one of:

```text
Train
Validation
Test
```

## Rule 2

All channels belonging to a patient stay in the same split.

## Rule 3

All chunks derived from a patient's recording stay in the same split.

## Rule 4

Augmented versions of a training sample remain in the training split.

## Rule 5

Validation and test audio are never used to create augmentation samples.

## Rule 6

The test set is not used repeatedly for hyperparameter selection.

## Rule 7

Any normalization/statistical operation that learns dataset-level parameters must derive those parameters from training data only. Simple per-example operations such as mean subtraction can be applied independently to each example.

---

# 29. What Should Be Stored From the Original Dataset?

The processed files should not replace the original dataset.

Keep the original data untouched and create a separate processed-data directory.

For reproducibility, retain:

```text
original WAV
original annotation TXT
original diagnosis CSV
processed WAV
metadata CSV
split definition
preprocessing configuration
```

The preprocessing configuration should ideally be saved as a machine-readable file as well, for example:

```text
config.yaml
```

containing values such as:

```text
sample_rate: 16000
window_seconds: 5
window_samples: 80000
annotation_overlap_threshold: 0.30
normalization: rms
bandpass: none
padding: end_zero_pad
random_seed: <fixed value>
```

This allows a later experiment to reproduce the exact previous preprocessing version.

---

# 30. Recommended Output Directory

A practical project layout is:

```text
project/
│
├── data_raw/
│   └── ICBHI_2017/
│
├── data_processed/
│   ├── train/
│   ├── validation/
│   ├── test/
│   ├── metadata.csv
│   └── preprocessing_config.yaml
│
├── splits/
│   └── patient_split.csv
│
├── notebooks/
│   └── dataset_inspection.ipynb
│
└── src/
    └── preprocessing/
        ├── labels.py
        ├── audio_io.py
        ├── channels.py
        ├── annotations.py
        ├── resampling.py
        ├── chunking.py
        ├── normalization.py
        ├── quality_checks.py
        └── build_dataset.py
```

The exact code organization can change. The important requirement is that preprocessing remains modular enough that one decision can be changed without rewriting the entire pipeline.

---

# 31. Processing Order for the First Implementation

The first implementation should follow this sequence:

```text
1. Inspect the raw dataset
2. Read diagnosis mapping
3. Build and freeze patient-level train/validation/test split
4. Load original WAV
5. Identify acquisition/channel structure
6. Separate true physical channels when necessary
7. Remove DC offset
8. Resample to 16 kHz
9. Read respiratory annotations
10. Generate 5-second candidate windows
11. Apply annotation-overlap rule
12. Zero-pad short retained windows
13. Store valid_samples / padding information
14. Normalize amplitude using the selected method
15. Run quality-control checks
16. Save processed audio and metadata
17. During training only, apply balancing and augmentation
18. Load processed chunks into the PyTorch dataset
19. Feed `[batch, 1, 80000]` into the audio encoder
```

The exact numerical parameters should be loaded from the preprocessing configuration instead of being scattered throughout the code.

---

# 32. What Is Considered Stable vs Configurable?

It is useful to distinguish structural requirements from research choices.

## 32.1 Structural requirements

These should remain true unless the overall experiment design changes:

- Patient-level separation between splits.
- No train/test leakage.
- Training-only augmentation/balancing.
- Source-to-chunk provenance retained in metadata.
- One model input channel at the encoder interface.
- Explicit handling of padded regions.
- Final evaluation that can be aggregated to patient level.
- Original raw data preserved separately.

## 32.2 Current initial choices

These are the starting configuration:

- 16-kHz target sample rate.
- 5-second windows.
- 80,000 target samples.
- Non-overlapping windows.
- Annotation-aware selection.
- Initial annotation overlap threshold around 30%.
- End zero-padding.
- RMS normalization candidate.
- No fixed bandpass before SincNet.
- SincNet with approximately 80 learnable filters.
- SincNet kernel around 251 samples.
- CNN temporal compression leading to approximately 1,000 Mamba positions.
- Mamba-3 with current initial configuration around `d_model=256`, `d_state=16`, and four blocks.

These values are starting points and can be changed after validation experiments.

---

# 33. Recommended Experiment Sequence

The pipeline should be developed incrementally rather than changing every component simultaneously.

## Experiment 1: Dataset integrity

Verify:

- correct patient labels;
- correct sample rates;
- channel handling;
- annotation parsing;
- chunk counts;
- padding amounts;
- no patient overlap between splits.

## Experiment 2: Basic FP32 audio model

Use:

```text
SincNet → 1D-CNN → simple classifier
```

This determines whether the basic raw-waveform front end can learn useful information.

## Experiment 3: Add Mamba-3

Use:

```text
SincNet → 1D-CNN → Mamba-3 → pooling → classifier
```

Compare this with the simpler baseline.

## Experiment 4: Compare temporal models

A useful comparison is:

```text
SincNet → CNN → BiLSTM
```

versus:

```text
SincNet → CNN → Mamba-3
```

This tests whether Mamba-3 is providing a useful temporal modelling trade-off rather than simply adding complexity.

## Experiment 5: Preprocessing ablations

Keep the patient split fixed and compare one factor at a time, for example:

```text
4 kHz vs 8 kHz vs 16 kHz
peak vs RMS normalization
blind windows vs annotation-aware windows
5-sec non-overlap vs selected overlap
```

## Experiment 6: Quantization

Only after the FP32 architecture is known to work:

```text
FP32
  ↓
INT8 experiments
  ↓
W1.58A8 QAT experiments
```

---

# 34. Quantization Is Downstream of Correct Preprocessing

The preprocessing pipeline should first be validated using an FP32 model.

The reason is simple: if an aggressively quantized model performs badly, it is difficult to know whether the problem came from:

```text
bad labels
bad chunking
bad normalization
bad split
bad architecture
or quantization
```

An FP32 baseline provides a reference point.

## 34.1 Current quantization research direction

The planned target is approximately:

```text
W1.58A8
```

with ternary weights and INT8 activations where technically appropriate.

## 34.2 Important caution for Mamba-3

The Mamba-3 sequence model contains state-space recurrence components in addition to ordinary projections.

It should therefore not be assumed that every parameter can immediately be forced to ternary values without instability or major accuracy loss.

A practical QAT experiment may need to keep sensitive recurrent/state parameters at a higher precision while aggressively quantizing suitable linear projections.

This is an implementation/research issue for the model stage, not a reason to change the raw-audio preprocessing pipeline.

---

# 35. CPU Runtime Must Be Measured Empirically

The reason for using a state-space model includes its favourable sequence-complexity characteristics for long sequences.

However, theoretical complexity does not by itself guarantee the lowest wall-clock latency on the target CPU.

Actual runtime can depend on:

- implementation;
- PyTorch operators;
- kernel optimization;
- memory movement;
- CPU vectorization;
- model dimensions;
- batch size.

Therefore the project should measure the real inference time on the intended CPU hardware.

Relevant measurements include:

```text
model size
peak RAM
single-chunk latency
patient/visit aggregation latency
```

The result should be reported as an empirical measurement rather than assumed from Big-O notation alone.

---

# 36. Failure Modes to Monitor During Dataset Construction

The preprocessing code should explicitly detect or report the following cases.

## 36.1 Missing diagnosis

A WAV cannot be assigned a final label because the patient ID is absent or missing from the diagnosis table.

**Action:** report and exclude rather than guessing a label.

## 36.2 Missing annotation file

A recording has no associated respiratory annotation.

**Action:** record it separately and define whether it is excluded from annotation-aware training or processed using a documented fallback experiment.

Do not silently apply a different rule to only some recordings.

## 36.3 Unsupported channel structure

A recording has an unexpected number or arrangement of channels.

**Action:** flag it for inspection rather than automatically averaging it.

## 36.4 Extremely short audio

The audio is so short that most of a 5-second window would be padding.

**Action:** record its valid duration and consider a later minimum-valid-duration experiment.

## 36.5 Nearly silent chunk

RMS is extremely small.

**Action:** prevent numerical instability with epsilon and record the chunk for quality analysis.

## 36.6 Clipping

The waveform contains suspiciously large numbers of samples at the maximum/minimum amplitude.

**Action:** flag it for analysis. Do not automatically assume clipping is disease information.

## 36.7 NaN / infinity

**Action:** reject the chunk and log the source file.

## 36.8 Unexpected sample count

After target-length processing, a non-padded chunk is not exactly 80,000 samples.

**Action:** treat as a preprocessing bug.

---

# 37. What the Processed Dataset Represents

A processed chunk should be understood as:

```text
one fixed-size observation
from one patient
from one source recording
from one source channel when applicable
with a patient-derived disease label
```

It is **not** necessarily an independently diagnosed clinical case.

This distinction matters when the results are later aggregated.

---

# 38. Final Working Pipeline

The current recommended pipeline is:

```text
                         ICBHI 2017
                              │
                              ▼
                  Dataset inspection/indexing
                              │
                              ▼
                    Diagnosis mapping
                              │
                              ▼
             Patient-level Train/Val/Test split
                              │
                              ▼
                   Load raw WAV + TXT
                              │
                              ▼
             Channel / acquisition handling
                              │
                              ▼
                  Remove DC offset
                              │
                              ▼
                    Resample to 16 kHz
                              │
                              ▼
              Read respiratory-cycle annotations
                              │
                              ▼
             Annotation-aware 5-sec windows
                              │
                              ▼
                    Zero-pad if required
                              │
                              ▼
               Store valid_samples + mask info
                              │
                              ▼
                 RMS normalization candidate
                              │
                              ▼
                 No fixed bandpass initially
                              │
                              ▼
                     Quality-control checks
                              │
                              ▼
                   Save WAV + metadata
                              │
                 ┌────────────┴────────────┐
                 │                         │
              Training                Val / Test
                 │                         │
       balancing + augmentation          untouched
                 │                         │
                 └────────────┬────────────┘
                              ▼
                    SincNet front end
                              │
                              ▼
                         1D-CNN
                              │
                              ▼
                         Mamba-3
                              │
                              ▼
                 Padding-aware temporal pooling
                              │
                              ▼
                  256-D chunk representation
                              │
                              ▼
              Chunk / recording aggregation
                              │
                              ▼
             Patient / visit-level audio embedding
                              │
                              ▼
                    Later multimodal fusion
```

---

# 39. Current Decisions and Reasons at a Glance

| Decision | Current implementation | Main reason | Main concern | Status |
|---|---|---|---|---|
| Label mapping | 8 diagnoses → 4 classes | Focused target task | `Others` is heterogeneous | Working choice |
| Patient split | Train/Val/Test by patient | Prevent leakage | Very small rare classes | Required |
| Channel handling | Keep physical channels separate for `mc` | Preserve location information | More data-loader complexity | Working choice |
| DC removal | Subtract waveform mean | Remove 0-Hz offset | Minimal | Working choice |
| Sample rate | 16 kHz | Fine time grid + preserve high-rate source content | More compute; no new info for original 4-kHz files | Initial candidate |
| Window length | 5 sec | More temporal context | Weak labels within chunks | Initial candidate |
| Window selection | Annotation-aware | Reduce useless/silent chunks | More complex implementation | Initial candidate |
| Window overlap | None initially | Simpler, smaller dataset | Boundary events can be split | Initial candidate |
| Padding | End zero-padding | Fixed input size | Padding can dilute representation | Working method |
| Mask | Store `valid_samples` | Ignore padded regions later | Must propagate through compression | Required for padded cases |
| Normalization | RMS initial candidate | Less sensitive to isolated peaks | Can amplify very low-energy noise | Needs validation |
| Bandpass | None initially | Let SincNet learn frequency bands | Noise remains | Initial candidate |
| Balancing | Weighted loss + patient-aware sampling | Avoid minority-patient memorization | May still leave few unique patients | Initial candidate |
| Augmentation | Light, training-only | Improve training diversity | Can create unrealistic sounds if too strong | Optional candidate |
| SMOTE | Not first choice on raw waveform | Raw waveform interpolation may be unsuitable | Alternative feature-space strategies may differ | Deferred |
| Encoder baseline | FP32 first | Separate preprocessing/model/quantization effects | More temporary compute | Required |
| Quantization | INT8 then W1.58A8 | Measure degradation progressively | Mamba state may be sensitive | Research stage |
| Runtime | Empirical benchmark | Complexity does not guarantee CPU speed | Implementation-dependent | Required measurement |

---

# 40. How the Pipeline May Be Updated Later

This pipeline is intentionally versionable.

A later version may change one or more of the following if validation experiments justify it:

```text
sample rate
window duration
window overlap
annotation threshold
normalization method
padding policy
minimum valid duration
band filtering
augmentation
balancing method
SincNet kernel/stride
CNN downsampling
Mamba configuration
pooling/aggregation method
```

When a change is made, record:

1. the old configuration;
2. the new configuration;
3. why the change was made;
4. the validation result that motivated it;
5. the final test result only after the configuration is frozen.

Do not change multiple major preprocessing choices and then attribute a performance improvement to one particular change without an ablation.

---

# 41. Recommended First Implementation Configuration

Unless dataset inspection reveals an unexpected issue, the first implementation can use:

```text
Dataset:              ICBHI 2017
Task:                 4-class patient-derived audio labels
Channels:             1 per model example
Target sample rate:   16 kHz
Target window:        5 sec
Target samples:      80,000
Window overlap:       none initially
Annotation filtering: enabled
Initial overlap rule: ~30%
Short-window padding: end zero-padding
Padding metadata:     valid_samples
DC offset:            remove
Normalization:        RMS + epsilon
Clipping:             not mandatory; test separately
Fixed bandpass:       none initially
Split:                patient-level Train/Validation/Test
Balancing:            training-only
Primary balancing:   class-weighted loss
Augmentation:         light and training-only
Raw SMOTE:             not used initially
Model baseline:       FP32
Audio encoder:        SincNet → 1D-CNN → Mamba-3
Chunk representation: approximately 256-D
Patient aggregation: masked mean first, attention pooling as a candidate
```

The configuration above should be implemented through a configuration file rather than hard-coded values throughout the code.

---

# 42. Final Implementation Philosophy

The important goal is not to claim that every choice in this document is already optimal.

The goal is to have a **well-defined, traceable, reproducible starting pipeline** that is technically consistent with the planned raw-audio architecture and that allows individual decisions to be tested.

The expected development logic is:

```text
Correct dataset handling
        ↓
Correct patient split
        ↓
Correct waveform preprocessing
        ↓
Correct FP32 model
        ↓
Reliable baseline results
        ↓
Controlled preprocessing ablations
        ↓
Controlled architecture comparisons
        ↓
Quantization experiments
        ↓
Final efficiency / accuracy evaluation
```

A change in the pipeline later is acceptable and expected when an experiment shows that the current choice is not working well. The change should be treated as a documented research iteration, not as an unexplained modification of the data.

The current pipeline is therefore a **working specification for implementation and experimentation**, not a promise that every preprocessing parameter is final.
