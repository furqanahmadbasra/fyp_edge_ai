# FYP Audio Preprocessing Pipeline - Final Working Version 2

## 1. Purpose of This Document

This document defines the **current working preprocessing pipeline** for the FYP lung-sound module using the ICBHI 2017 respiratory-sound dataset.

The target neural pipeline is:

```text
Raw lung waveform
    ↓
SincNet
    ↓
1D-CNN
    ↓
Mamba-3
    ↓
Temporal pooling
    ↓
Chunk embedding
    ↓
Chunk / recording aggregation
    ↓
256-D audio embedding
```

The purpose of preprocessing is to convert heterogeneous ICBHI recordings into a consistent representation that this model can process reliably, while avoiding data leakage and unnecessary destruction of respiratory information.

This is a **working research pipeline, not a permanently frozen pipeline**. We intentionally make some choices configurable. Later experiments may show that a different sample rate, normalization method, chunk hop, augmentation strategy, or model configuration works better. When that happens, the pipeline can be updated and the change should be recorded as an experiment rather than silently changing the preprocessing.

---

# 2. Final Model Input Contract

The audio encoder is designed around the following target format:

| Property | Target |
|---|---|
| Input type | Raw 1D waveform |
| Sample rate | **16 kHz**, initial/default experiment |
| Channels | **1 mono channel per example** |
| Target duration | **5 seconds** |
| Samples per chunk | **80,000** |
| Expected tensor | `[batch, 1, 80000]` |
| Amplitude | Normalized, centered around zero |
| Label classes | `0, 1, 2, 3` |
| Class meaning | Normal, COPD, Pneumonia, Others |

The model should never receive arbitrary-length or multi-channel tensors directly. Preprocessing is responsible for creating the standard input representation.

---

# 3. Important Design Principles

The preprocessing pipeline follows these principles:

1. **Do not destroy useful respiratory information unnecessarily.**
2. **Do not create new frequency information that was absent from the original recording.**
3. **Keep patient identity separated across train, validation, and test sets.**
4. **Use ICBHI respiratory-cycle annotations to avoid training heavily on silence or irrelevant regions.**
5. **Keep padding information so the model can distinguish real audio from artificial zeros.**
6. **Apply balancing and augmentation only to the training data.**
7. **Evaluate the final system at patient level, not only at chunk level.**
8. **Keep experimental choices configurable so they can be changed based on measured results.**

---

# 4. Disease Label Preparation

## Step 1 - Read `patient_diagnosis.csv`

### What we do

Read the ICBHI diagnosis file and create a mapping from each patient ID to the four target classes.

Recommended mapping:

| Original diagnosis | Final label | Final meaning |
|---|---:|---|
| Healthy | `0` | Normal |
| COPD | `1` | COPD |
| Pneumonia | `2` | Pneumonia |
| URTI | `3` | Others |
| Bronchiectasis | `3` | Others |
| Bronchiolitis | `3` | Others |
| LRTI | `3` | Others |
| Asthma | `3` | Others |

The mapping can be represented in Python as:

```python
patient_to_label = {
    patient_id: label
}
```

### Why

The diagnosis is associated with the **patient**, while each patient can have several respiratory recordings. The patient ID is also embedded in the ICBHI filenames, so the diagnosis can be attached to the correct recording.

### Important interpretation of `Others`

`Others` is an **out-of-scope fallback class**, not a claim that all those diseases have the same acoustic signature.

The model is primarily intended to distinguish:

```text
Normal
COPD
Pneumonia
```

while giving an `Others` outcome for ICBHI respiratory conditions that are outside the main diagnostic targets.

### Advantage

The problem becomes a manageable four-class classification task instead of trying to build a separate classifier for every ICBHI diagnosis.

### Disadvantage

The `Others` class is acoustically heterogeneous. Asthma, URTI, LRTI, bronchiectasis, and bronchiolitis can sound different. Therefore, the `Others` class may be harder to learn and should not be interpreted as one medically uniform disease category.

---

# 5. Patient-Level Dataset Split Must Be Defined Early

## Step 2 - Create Patient-Level Train / Validation / Test Groups

### What we do

Before creating training examples, assign patient IDs to:

```text
Train       ≈ 70%
Validation  ≈ 15%
Test        ≈ 15%
```

Use a fixed random seed and keep the split unchanged after it has been created.

The split must be **patient-level**:

```text
Patient 101 → Train
ALL recordings/chunks from patient 101 → Train
```

not:

```text
Patient 101 recording 1 → Train
Patient 101 recording 2 → Test
```

### Why

A patient may have many recordings, chest locations, and chunks. Splitting individual files can allow information from the same person to appear in both training and testing data.

That would create data leakage and make the reported performance look better than the model's real ability to generalize to a new patient.

### Stratification

Try to preserve disease-class proportions at the **patient level**. However, exact stratification may not be possible because some diagnoses have very few patients, especially Pneumonia and some diseases inside `Others`.

Do not invent balanced patient counts when the dataset cannot support them. Report the actual number of patients in each split.

### Why validation is necessary

The validation set is used for decisions such as:

- 4 kHz vs 8 kHz vs 16 kHz
- SincNet kernel size
- CNN stride
- number of Mamba blocks
- learning rate
- normalization method
- augmentation strength
- quantization strategy

The **test set should remain untouched until the final evaluation**.

### Advantage

Gives a much more honest estimate of generalization to unseen patients.

### Disadvantage

With only a small number of patients in some classes, the validation and test statistics can have high variance.

### Small-dataset rule

If a strict 70/15/15 stratified patient split is mathematically unstable because of very small classes, document the limitation and consider **patient-grouped cross-validation on the development data**, while keeping a separate final test set locked.

---

# 6. Load the Raw Audio

## Step 3 - Load Each WAV File

### What we do

For every ICBHI WAV recording, load:

- raw amplitude samples
- original sample rate
- channel count
- filename / patient ID
- associated annotation file

At this point, do not assume that all recordings have the same sample rate or duration.

### Data representation

Conceptually:

```text
waveform = [x1, x2, x3, ..., xN]
original_sample_rate = Fs
```

### Why

This is the original recorded lung sound. All later preprocessing operations are applied to this source signal.

### Advantage

Keeps the original information available before standardization.

### Disadvantage

ICBHI recordings are heterogeneous, so this signal is not yet ready for the neural network.

---

# 7. Handle Channels Carefully

## Step 4 - Channel / Acquisition-Mode Handling

### Important correction

Do **not** automatically average every multi-channel recording into one mono signal.

ICBHI filenames distinguish acquisition modes such as:

```text
sc = single/sequential channel acquisition
mc = multichannel acquisition
```

For an `mc` recording, different channels can correspond to different stethoscope positions.

### Recommended handling

#### For single-channel recordings

Keep the waveform as one mono channel.

#### For true multichannel recordings

Treat each physical channel as a **separate mono example**, while keeping:

- the same patient ID
- the original recording ID
- the channel ID / chest-location information when available
- the same patient diagnosis
- the same respiratory-cycle timing annotations, when applicable

Example:

```text
patient 120 / recording A / channel 1
patient 120 / recording A / channel 2
```

are two audio examples from the same patient, not two independent patients.

### Why

Blindly calculating:

```text
(Left + Right) / 2
```

can dilute a localized respiratory abnormality. A sound that is strong at one chest location may become weaker after mixing it with another location.

### Advantage

Preserves chest-location-specific acoustic information and makes use of genuine multichannel observations.

### Disadvantage

The preprocessing code becomes more complicated, and channels from the same patient must remain grouped together during splitting and evaluation.

### Important anti-leakage rule

Splitting must be done by **patient first**, so different channels from the same patient can never cross train, validation, or test boundaries.

---

# 8. Remove DC Offset

## Step 5 - Center the Waveform Around Zero

### What we do

Subtract the mean of the signal:

```python
waveform = waveform - waveform.mean()
```

Conceptually:

```text
original waveform
      ↓
subtract average value
      ↓
waveform centered around zero
```

### Why

Some recording systems can introduce a constant baseline shift. This is not a respiratory sound. It appears as a 0-Hz / DC component and is not useful diagnostic information.

Removing it is a very small preprocessing operation and does not impose a strong respiratory-frequency bandpass.

### Advantage

- Very cheap computationally.
- Removes a simple hardware artifact.
- Provides a better-centered signal to SincNet.

### Disadvantage

The main caution is that it is still a preprocessing transformation, so it should be applied consistently to every recording/chunk.

---

# 9. Resample to the Common Sample Rate

## Step 6 - Resample to 16 kHz

### What we do

Convert every recording to:

```text
16,000 samples per second
```

A 5-second signal at 16 kHz contains:

```text
16,000 × 5 = 80,000 samples
```

### Why 16 kHz is the current choice

The project uses SincNet as a learnable frequency-filtering front end. A 16-kHz target gives a finer time/sample grid than 4 kHz and allows frequencies up to approximately 8 kHz to remain representable when they were present in the original recording.

For a 251-sample SincNet kernel:

```text
251 / 16000 ≈ 15.7 ms
```

At 4 kHz, the same number of samples would span approximately:

```text
251 / 4000 ≈ 62.8 ms
```

This is one reason 16 kHz is a reasonable candidate for the proposed SincNet front end.

### Critical technical clarification

Resampling **does not create missing frequency information**.

For an original 4-kHz recording:

```text
original Nyquist frequency = 2 kHz
```

Resampling:

```text
4 kHz → 16 kHz
```

does not recreate genuine 2-8 kHz acoustic information. The higher-rate file is an interpolated representation of the original sampled signal.

For a recording originally captured at 44.1 kHz, converting to 16 kHz can retain frequencies up to roughly 8 kHz, subject to the resampling filter.

### Correct project justification

Use this wording:

> **16 kHz provides a common, higher-resolution temporal sampling grid for our fixed-length neural network input and preserves higher-frequency information where that information exists in the original recordings. It does not create frequency information that was absent from lower-rate recordings.**

### Advantage

- One common sampling rate for the complete dataset.
- Easier tensor construction.
- Finer temporal sampling than a 4-kHz representation.
- Compatible with the planned SincNet front end.

### Disadvantage

16 kHz produces approximately four times as many samples per second as 4 kHz, so the raw input is larger and the front-end computation is higher.

### Experimental status

**16 kHz is a design choice, not a proven requirement of SincNet.**

Later, compare 4 kHz / 8 kHz / 16 kHz if resources allow. Select the final rate using validation performance, computational cost, and diagnostic usefulness.

---

# 10. Read and Use ICBHI Respiratory Annotations

## Step 7 - Annotation-Aware Region Selection

The ICBHI dataset provides annotation text files associated with recordings. These annotations contain respiratory-cycle timing information and indicate whether crackles and/or wheezes are present.

### What we do

For each recording:

1. Read its annotation file.
2. Extract respiratory-cycle start time.
3. Extract respiratory-cycle end time.
4. Record crackle / wheeze information when needed for analysis.
5. Convert the time values into positions on the resampled 16-kHz waveform when constructing windows.

The timing is fundamentally expressed in seconds, so resampling changes the sample indices but not the physical time locations.

### Why

Blindly dividing an entire recording into 5-second sections can produce:

- mostly empty sections
- long silence
- movement/noise regions
- windows with very little actual breathing

If these windows inherit the patient's disease label, they become weakly labeled or uninformative training samples.

### Recommended starting rule

A 5-second candidate window should be kept when it overlaps with meaningful annotated respiratory activity.

A configurable starting criterion is:

> **Keep the window when at least 30% of the 5-second window overlaps annotated respiratory-cycle activity.**

The 30% value is a **tunable project parameter**, not a universal medical rule. It can later be changed after inspecting how many usable chunks the dataset produces.

### Important distinction

We are **not** replacing the 5-second model input with individual respiratory cycles.

The annotations are being used to select useful regions, while the actual model input remains:

```text
5-second window
```

because the proposed SincNet → CNN → Mamba-3 design is intended to use several seconds of temporal context.

### Advantage

- Reduces useless silence-heavy samples.
- Makes the training set more focused on actual respiratory activity.
- Uses information already provided by the dataset.

### Disadvantage

- Preprocessing becomes more complex.
- The number of resulting windows depends on the annotation layout.
- The overlap threshold is another parameter that should be validated.

---

# 11. Create Fixed-Length 5-Second Windows

## Step 8 - Segment into 5-Second Chunks

### Target

Every neural-network chunk should contain:

```text
5 seconds
16,000 samples/second
= 80,000 samples
```

### Default segmentation

The initial implementation can use **non-overlapping 5-second windows**:

```text
0-5 s
5-10 s
10-15 s
15-20 s
...
```

subject to the annotation-aware selection rule.

### Why 5 seconds

#### Reason 1 - Temporal context

The CNN compresses the 80,000-sample waveform before Mamba-3. With the current intended stride configuration, the Mamba sequence is approximately on the order of 1,000 temporal positions.

That gives Mamba enough sequence length to model temporal structure without forcing it to process the original 80,000 raw samples directly.

#### Reason 2 - Disease-level information

A disease such as COPD or Pneumonia is not necessarily expressed in every tiny sound event. Several seconds can contain multiple respiratory cycles and multiple acoustic events.

#### Reason 3 - Practical fixed-size model input

A fixed 5-second window gives a clean tensor:

```text
[1, 80000]
```

### Advantage

- Fixed input size.
- Several seconds of respiratory context.
- Simple batching.
- Longer recordings naturally produce multiple candidate samples.

### Disadvantage

- A sound event can cross a window boundary.
- Some windows may still contain noise or silence.
- Longer windows increase computation compared with 2- or 3-second inputs.

### Possible later experiment

If non-overlapping windows miss too many important events, test an overlapping hop such as 2.5 seconds. Do not change to overlap automatically; it increases the dataset size and computation.

---

# 12. Handle Short and Long Windows

## Step 9 - Padding Policy

### Long recordings

For a recording longer than 5 seconds, create multiple 5-second candidate windows.

Example:

```text
20-second recording
      ↓
5 s + 5 s + 5 s + 5 s
      ↓
4 candidate chunks
```

### Short final segments

If a useful final segment is shorter than 5 seconds, append zeros at the end until it reaches 80,000 samples.

Example:

```text
3.7 sec real audio
+
1.3 sec zeros
=
5 sec total
```

### Do not pad meaningless silence blindly

Padding is useful for making tensor sizes consistent, but a short window that contains almost no useful respiratory information should not be kept just because it can be padded.

Use the annotation-aware selection rule and a configurable minimum-valid-content rule.

### Advantage

Fixed shape is maintained even for short valid segments.

### Disadvantage

Large amounts of zero padding can dilute the representation and can affect sequential models if the padding is treated as real input.

---

# 13. Store Padding / Valid-Length Information

## Step 10 - Create a Valid-Length Mask

For every padded chunk, store the number of real samples.

Example:

```text
valid_samples = 59200
```

means:

```text
59,200 real samples
20,800 padded samples
```

Recommended metadata fields include:

```text
valid_samples
valid_duration_sec
is_padded
```

### Why

A 5-second tensor containing 2 seconds of real audio and 3 seconds of zeros is not the same as a true 5-second recording.

The model should know which part is valid.

### Important implementation detail

It is **not enough** to save the mask in the CSV and then ignore it.

For the temporal model, the implementation should ensure padded positions do not contribute to the final representation.

For Mamba-3 this needs particular care because a standard recurrent/state-space scan may still process later padded positions even when their input values are zero.

Possible implementation strategies include:

- process only the valid sequence length when practical;
- stop / mask state updates after the valid region;
- mask padded positions before pooling and ensure padding cannot contaminate the recurrent state.

The exact mechanism depends on the chosen Mamba-3 implementation and must be tested in code.

### Advantage

Prevents padding from being interpreted as real respiratory evidence.

### Disadvantage

Adds implementation complexity to batching and the temporal model.

---

# 14. Normalize Amplitude

## Step 11 - Apply Consistent Amplitude Normalization

### Main issue with the original plan

Per-chunk peak normalization:

```python
chunk = chunk / max(abs(chunk))
```

is simple, but a single noise spike can become the maximum and control the scale of the entire chunk.

For noisy respiratory recordings, that can be undesirable.

### Preferred starting experiment

Use RMS-based normalization as the main candidate:

```python
rms = sqrt(mean(waveform ** 2))
waveform = waveform / (rms + epsilon)
```

where `epsilon` prevents division by a value close to zero.

### Why RMS is a useful candidate

RMS represents average signal energy rather than the single largest sample. It is therefore less sensitive to one isolated spike than peak normalization.

### Clipping

Do **not** automatically clip the waveform at an arbitrary value such as `[-3, 3]` without testing it.

A possible experimental configuration is:

```text
RMS normalization
        ↓
optional clipping threshold
```

but the clipping threshold should be measured and validated because aggressive clipping can distort genuine respiratory sounds.

### Required safety check

If RMS is extremely small, do not amplify the signal aggressively. Treat the chunk as near-silent / low-quality and decide whether to discard it according to the quality-control rule.

### Alternative experiment

Compare RMS normalization with the original peak normalization on the validation set.

### Advantage

- More robust to isolated amplitude spikes.
- Gives the model a more consistent numerical scale.

### Disadvantage

- Requires an additional choice of normalization behavior.
- If applied aggressively to nearly silent chunks, it can amplify noise.

---

# 15. Do Not Apply a Fixed Bandpass Filter in the Initial Pipeline

## Step 12 - No Manual Bandpass Before SincNet

### What we do

Do not initially apply a manually chosen filter such as:

```text
50 Hz - 2000 Hz Butterworth
```

before SincNet.

### Why

SincNet is itself intended to learn useful band-pass frequency responses from the raw waveform.

If we manually remove large frequency regions first, SincNet cannot learn from information that has already been discarded.

### Correct scientific position

This is an **experimental design choice**, not a claim that bandpass filtering is universally bad.

The correct statement is:

> **We initially avoid a fixed bandpass so that the learnable SincNet front end can determine useful frequency bands from the data. We will verify this choice experimentally if time and resources permit.**

### Advantage

- Preserves the raw waveform for the learnable frequency front end.
- Avoids imposing a hand-designed frequency range before SincNet.
- Keeps preprocessing simpler.

### Disadvantage

Very low-frequency artifacts, vibration, or other noise may remain. If inspection and validation show that this is harmful, a minimal filter such as a low-cut/high-pass filter can be evaluated later.

### Relationship to resampling

Resampling to 16 kHz limits the representable frequency range to approximately 0-8 kHz. That is a sampling constraint, not a manually chosen diagnostic bandpass.

---

# 16. Quality-Control Checks Before Saving

## Step 13 - Validate Every Processed Chunk

Before a processed chunk is accepted, check:

### Sample validity

- No NaN values.
- No infinite values.
- Waveform is numeric.

### Shape

After padding/truncation:

```text
exactly 80,000 samples
```

### Channel count

```text
exactly 1 channel per saved example
```

### Sample rate

```text
exactly 16,000 Hz
```

### Duration

```text
exactly 5 seconds
```

### Annotation consistency

Make sure annotation timestamps fall inside the source recording and that the selected window really overlaps the intended respiratory region.

### Amplitude

Verify that the normalization process behaved correctly and did not create extreme values from a near-silent chunk.

### Metadata consistency

Every saved WAV must have a corresponding metadata row with the same:

- patient ID
- recording ID
- channel ID if applicable
- chunk ID
- label
- split
- valid sample count
- padding status

### Why

These checks catch preprocessing bugs before expensive model training begins.

---

# 17. Training-Only Class Balancing

## Step 14 - Handle Class Imbalance After the Split

### Important rule

Only the training data may be balanced or augmented.

Do **not** modify the validation or test distribution to make it look balanced.

### Why

The original ICBHI patient distribution is strongly imbalanced. COPD has many more patients than Pneumonia, while some diagnoses have very few patients.

Without a balancing strategy, the model may learn to favor the majority class.

### Primary balancing approach

Use a **class-weighted loss** as the first balancing mechanism.

For example:

```text
rare class
    ↓
higher loss weight
    ↓
model is penalized more for missing it
```

Class-weighted cross-entropy is a simple first choice. Focal loss can be evaluated as a later experiment.

### Patient-aware sampling

If sampling is used, make it patient-aware rather than simply equalizing raw chunk counts.

The goal is to avoid a situation where one Pneumonia patient with two chunks is duplicated dozens of times while a COPD patient contributes many naturally occurring chunks.

### Audio augmentation

Use only on training data.

Possible light transformations include:

- small time shifts
- small speed changes
- low-level additive noise

Apply realistic, conservative transformations.

Avoid transformations that could destroy clinically relevant acoustic characteristics.

### Do not use raw-waveform SMOTE as the first method

SMOTE is designed primarily for feature vectors. Applying interpolation directly to an 80,000-sample respiratory waveform is not automatically acoustically meaningful.

Therefore:

```text
First choice:
class-weighted loss

Then consider:
patient-aware sampling
+
light audio augmentation
```

SMOTE should not be the default raw-waveform balancing method.

### Main limitation

No balancing technique can create genuinely new patients.

Six Pneumonia patients are still six Pneumonia patients even if augmentation produces many waveform variants.

This limitation must be acknowledged during evaluation.

---

# 18. Important Labeling Issue: Chunk Labels Are Weak Labels

## Step 15 - Distinguish Patient Diagnosis from Chunk-Level Evidence

This is a critical conceptual point.

The diagnosis belongs to the patient, but an individual 5-second chunk may not contain an obvious disease-specific sound.

For example:

```text
Patient = COPD

Chunk 1 → strong wheeze
Chunk 2 → normal-looking breathing
Chunk 3 → noise
Chunk 4 → wheeze
```

All four chunks inherit the same patient diagnosis if chunk labels are created directly from the patient diagnosis.

That means chunk-level disease labels are **weak supervision**.

### Correct model interpretation

The 5-second chunk should primarily produce a:

```text
Chunk Embedding
```

rather than being treated as a perfectly reliable final diagnosis.

This is one reason annotation-aware window selection and patient-level aggregation are important.

---

# 19. Add Chunk / Recording Aggregation

## Step 16 - Aggregate Multiple Audio Chunks

A patient may have many recordings and therefore many 5-second chunks.

Example:

```text
12 chunks
    ↓
12 × 256-D chunk embeddings
    ↓
aggregation
    ↓
1 × 256-D patient / visit audio embedding
```

### Recommended aggregation

Start with a simple baseline:

```text
mean pooling
```

Then evaluate a learnable method such as:

```text
masked attention pooling
```

The learned attention can assign more importance to informative respiratory chunks and less importance to weak/noisy chunks.

### Why

This reduces the weak-supervision problem. Not every chunk needs to look like the disease if the collection of chunks from the patient contains useful evidence.

### Example

```text
Chunk 1 → weak evidence
Chunk 2 → strong wheeze
Chunk 3 → noise
Chunk 4 → crackles
     ↓
attention / pooling
     ↓
patient-level audio representation
```

### Important distinction

Patient-level aggregation does **not** mean the model is allowed to mix patients. The grouping must remain:

```text
one patient's chunks → one patient's aggregate
```

### Advantage

- Better matches the fact that disease is patient-level.
- Can emphasize informative chunks.
- Produces the single audio embedding needed by the later multimodal fusion stage.

### Disadvantage

- Adds another architectural component.
- Variable numbers of chunks per patient require careful batching.
- The exact training strategy becomes more complex.

### Practical first implementation

Build the encoder first and verify chunk embeddings. Then add patient-level aggregation once the basic encoder is stable.

---

# 20. Proposed Audio Encoder Interface

After aggregation, the intended output is:

```text
Audio Encoder
    ↓
256-D audio embedding
```

with a possible additional:

```text
Audio reliability / quality score
```

for the later multimodal system.

The high-level audio path becomes:

```text
5-second waveform
[1, 80000]
        ↓
SincNet
80 learnable filters
        ↓
1D-CNN
80 → 96 → 128 → 192 channels
        ↓
approximately 997 temporal positions*
        ↓
Mamba-3
4 blocks, d_model=256, d_state=16*
        ↓
masked temporal pooling
        ↓
256-D chunk embedding
        ↓
chunk / recording aggregation
        ↓
256-D patient / visit audio embedding
```

`*` These are the current proposed starting values. Exact sequence length must be calculated from the final PyTorch layer definitions rather than assumed from a slide.

---

# 21. Save the Processed Dataset

## Step 17 - Save WAV Files and Metadata

Recommended structure:

```text
processed_audio/
│
├── train/
│   ├── patient101_recording01_ch1_chunk01.wav
│   ├── patient101_recording01_ch1_chunk02.wav
│   └── ...
│
├── validation/
│   ├── patient110_recording02_ch1_chunk01.wav
│   └── ...
│
├── test/
│   ├── patient115_recording01_ch1_chunk01.wav
│   └── ...
│
└── metadata.csv
```

### Recommended metadata fields

| Field | Purpose |
|---|---|
| `filename` | Processed WAV filename |
| `patient_id` | Patient grouping and leakage prevention |
| `recording_id` | Original recording identification |
| `channel_id` | Multichannel tracking |
| `original_sample_rate` | Original acquisition information |
| `processed_sample_rate` | Should be 16000 in the 16-kHz experiment |
| `chunk_id` | Identifies the chunk |
| `start_time_sec` | Original time location |
| `end_time_sec` | Original time location |
| `valid_samples` | Number of real samples |
| `valid_duration_sec` | Real audio duration |
| `is_padded` | Whether zero padding was added |
| `label` | 0/1/2/3 |
| `original_diagnosis` | Original ICBHI diagnosis |
| `split` | Train / validation / test |

If available, also preserve:

```text
crackle_present
wheeze_present
acquisition_mode
chest_location
```

These are useful for analysis even if they are not direct disease-class targets.

---

# 22. Complete Final Preprocessing Flow

```text
ICBHI 2017 Raw Dataset
        │
        ▼
1. Read patient_diagnosis.csv
        │
        ▼
2. Map diagnoses to 4 classes
   0 = Normal
   1 = COPD
   2 = Pneumonia
   3 = Others
        │
        ▼
3. Create fixed patient-level
   Train / Validation / Test split
        │
        ▼
4. Load original WAV + metadata
        │
        ▼
5. Handle channels carefully
   sc  → mono
   mc  → separate physical channels
        │
        ▼
6. Remove DC offset
   waveform - mean(waveform)
        │
        ▼
7. Resample to 16 kHz
        │
        ▼
8. Read respiratory annotations
        │
        ▼
9. Select annotation-aware 5-sec windows
   keep windows containing meaningful
   respiratory activity
        │
        ▼
10. Pad valid short windows with zeros
    when needed
        │
        ▼
11. Store valid_samples / padding mask
        │
        ▼
12. Normalize amplitude
    RMS normalization as initial candidate
        │
        ▼
13. No fixed bandpass in initial pipeline
        │
        ▼
14. Run quality-control checks
        │
        ▼
15. Save processed WAV + metadata
        │
        ├───────────────────────┐
        ▼                       ▼
Training data              Validation/Test
        │                       │
        ▼                       │
16. Training-only            untouched
    class balancing
    + augmentation
        │                       │
        └───────────┬───────────┘
                    ▼
        SincNet → 1D-CNN → Mamba-3
                    │
                    ▼
          Masked temporal pooling
                    │
                    ▼
          256-D chunk embeddings
                    │
                    ▼
        Chunk / recording aggregation
                    │
                    ▼
       256-D patient/visit audio embedding
                    │
                    ▼
          Later multimodal fusion
```

---

# 23. What Is Fixed vs. What Is Experimental?

This distinction is important for the FYP.

## Strongly fixed / required rules

These should not be casually changed:

- Patient-level separation.
- Test set remains locked until final evaluation.
- No training augmentation on validation/test data.
- One mono channel per model input.
- Final target tensor of `[1, 80000]` for the 16-kHz/5-sec configuration.
- Patient ID must remain attached to every derived example.
- Multichannel examples from one patient must stay in the same split.
- Metadata must preserve source/derived relationships.

## Initial design choices that must be validated experimentally

These may be changed later:

- 16 kHz vs 8 kHz vs 4 kHz.
- 5-second window length.
- 0% overlap vs overlapping windows.
- Annotation overlap threshold, initially 30%.
- RMS normalization vs peak normalization.
- Optional clipping threshold.
- Exact CNN strides.
- Number of Mamba blocks.
- Mamba state size.
- Aggregation method.
- Augmentation strength.
- Class-weighting strategy.
- Quantization strategy.

This is intentional. The FYP does not need to pretend that every hyperparameter is known in advance.

---

# 24. Quantization Must Be Treated as a Later Stage

The preprocessing pipeline should be validated using an **FP32 model first**.

Recommended development sequence:

```text
Correct preprocessing
        ↓
FP32 SincNet + CNN + Mamba-3
        ↓
Verify learning / data pipeline
        ↓
Establish FP32 baseline
        ↓
INT8 experiments
        ↓
W1.58A8 QAT experiments
```

Do not assume from the start that every Mamba-3 state-space parameter can safely become ternary.

The dynamic state-space components may be more sensitive than ordinary linear projection weights.

A practical quantization experiment should therefore allow sensitive state/recurrent components to remain at a higher precision if necessary, while testing ternary weights and INT8 activations where they are technically stable.

### Why this matters

The research question is not:

> "Can we force every parameter to ternary regardless of the result?"

It is:

> **"How much diagnostic accuracy can be retained while reducing the model's memory and computation through extreme quantization?"**

That is a much safer and more meaningful research question.

---

# 25. CPU Performance Must Be Measured, Not Assumed

The reason for using Mamba-3 is partly its efficient sequence-processing structure.

However:

```text
linear-time complexity
```

does not automatically mean:

```text
faster wall-clock CPU inference
```

Actual speed depends on implementation, kernels, memory access, CPU optimization, and tensor operations.

Therefore, the project should benchmark the final model on the intended CPU target rather than claiming that Mamba-3 will definitely be faster.

Measure at least:

- inference latency per audio chunk
- patient/visit audio aggregation latency
- peak RAM
- model size on disk

---

# 26. Required Baseline Experiments

The proposed model should not be the only model evaluated.

At minimum, use simple baselines to determine whether each major component is actually useful.

## Baseline A

```text
SincNet + 1D-CNN + Linear Classifier
```

Purpose:

> Tests whether the frequency-learning front end and local CNN features are already sufficient.

## Baseline B

```text
SincNet + 1D-CNN + BiLSTM
```

Purpose:

> Tests whether Mamba-3 provides an advantage over a conventional recurrent sequence model.

## Proposed model

```text
SincNet + 1D-CNN + Mamba-3
```

Purpose:

> Tests the proposed temporal architecture.

Then compare:

```text
FP32
vs
INT8
vs
W1.58A8
```

This creates a much stronger experimental story than only reporting one final model.

---

# 27. Evaluation Strategy

Accuracy alone should not be the main metric because of the severe class imbalance.

Report at least:

- **Macro-F1**
- **Per-class sensitivity / recall**
- **Per-class specificity**
- **Patient-level confusion matrix**
- **AUROC**, where appropriate
- **Inference latency**
- **Model size / memory footprint**

The most important final claim should be based on **patient-level evaluation**.

Chunk-level results can be reported as supporting information, but they should not be confused with final patient diagnosis performance.

---

# 28. Final Practical Implementation Order

Do not implement every advanced feature simultaneously.

Use this development sequence:

### Phase 1 - Dataset inspection

```text
Inspect filenames
Inspect sample rates
Inspect channel modes
Inspect annotations
Inspect recording lengths
Count patients/classes
```

### Phase 2 - Basic preprocessing

```text
Load
→ channel handling
→ DC removal
→ resample
→ 5-sec chunking
→ padding
→ normalization
```

### Phase 3 - Annotation integration

```text
Read respiratory annotations
→ keep useful windows
→ store valid lengths
```

### Phase 4 - Dataset integrity

```text
Patient split
→ QA checks
→ metadata
→ verify no patient leakage
```

### Phase 5 - Simple model

```text
SincNet
→ CNN
→ simple classifier
```

Make sure this learns before adding more complexity.

### Phase 6 - Mamba-3

```text
SincNet
→ CNN
→ Mamba-3
→ pooling
```

Check tensor shapes and CPU latency.

### Phase 7 - Patient aggregation

```text
chunk embeddings
→ aggregation
→ patient audio embedding
```

### Phase 8 - Quantization

```text
FP32
→ INT8
→ W1.58A8
```

### Phase 9 - Final benchmark

Compare accuracy, Macro-F1, sensitivity, specificity, model size, RAM, and CPU latency.

---

# 29. Main Risks That Must Be Monitored

| Risk | Severity | What to do |
|---|---|---|
| Patient leakage | **Critical** | Split by patient before derived samples cross splits |
| Weak chunk labels | **High** | Use annotation-aware selection and patient-level aggregation |
| Excessive padding | **High** | Store valid lengths and prevent padded positions from contaminating temporal modeling |
| Multi-channel mixing | **High** | Do not blindly average physical chest-location channels |
| Very few Pneumonia patients | **High** | Use patient-aware evaluation and report limitation |
| Peak normalization noise sensitivity | **Medium** | Test RMS vs peak normalization |
| 16-kHz computation | **Medium** | Compare sample-rate alternatives on validation data |
| Mamba-3 CPU latency | **Medium** | Benchmark on target hardware |
| W1.58A8 instability | **High** | Establish FP32 baseline before QAT and protect sensitive state parameters when required |
| Arbitrary bandpass choice | **Medium** | Start without fixed bandpass, then validate experimentally |

---

# 30. Final Recommended Pipeline

The final **current working** audio preprocessing pipeline is therefore:

```text
ICBHI 2017
    ↓
Patient diagnosis mapping
    ↓
Patient-level Train / Validation / Test split
    ↓
Load raw WAV + annotations
    ↓
Careful channel handling
    ↓
DC offset removal
    ↓
Resample to 16 kHz
    ↓
Annotation-aware candidate selection
    ↓
5-second windows
    ↓
Zero-pad valid short windows when necessary
    ↓
Store valid_samples / padding information
    ↓
RMS normalization (initial candidate)
    ↓
No fixed bandpass filter initially
    ↓
Quality-control checks
    ↓
Save processed WAV + metadata
    ↓
Training only:
class-weighted loss / patient-aware sampling / light augmentation
    ↓
SincNet
    ↓
1D-CNN
    ↓
Mamba-3
    ↓
Masked temporal pooling
    ↓
256-D chunk embedding
    ↓
Chunk / recording aggregation
    ↓
256-D patient / visit audio embedding
    ↓
Later multimodal fusion
```

---

# 31. Final Position of the Project

The proposed **SincNet → 1D-CNN → Mamba-3** audio architecture is retained.

The purpose of the preprocessing corrections is **not** to replace the architecture. The purpose is to make the data entering that architecture more scientifically valid and less vulnerable to leakage, noisy labels, padding effects, equipment differences, and class imbalance.

The project should therefore follow this philosophy:

> **Build the simplest correct version first, measure it, then add complexity only when the results justify it.**

The pipeline is intentionally updateable. If experiments show that 8 kHz works as well as 16 kHz while being substantially faster, the sample rate can be changed. If RMS normalization performs worse than peak normalization, peak normalization can be restored. If annotation-aware windows are too restrictive, the overlap threshold can be relaxed. If W1.58A8 damages the Mamba state dynamics, sensitive parameters can remain at higher precision.

These changes are not failures of the project. They are normal experimental decisions, provided every change is documented and evaluated on the validation data rather than chosen from the final test result.

---

# 32. One-Sentence Viva Explanation

> **We first separate patients into train, validation, and test sets to prevent leakage, then convert each ICBHI recording into carefully handled mono 16-kHz audio, remove DC offset, select useful respiratory regions using the provided annotations, form 5-second 80,000-sample windows with controlled padding, normalize the amplitude, keep padding information, avoid a fixed bandpass so SincNet can learn frequency bands, balance only the training data, and finally pass the standardized chunks through SincNet, 1D-CNN, and Mamba-3 before aggregating them into a patient-level audio representation.**
