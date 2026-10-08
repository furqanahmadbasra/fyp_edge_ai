# Audio Pipeline Implementation Roadmap
## Step-by-Step Guide for Building the FP32 Lung-Sound Audio Encoder

> **Purpose:** Practical implementation guide for `audio_pipeline_architecture_final.md`. This document starts after `preprocessing_final_2.md` and divides the model work into four ordered tasks.
>
> **Current precision:** FP32 only. INT8, W1.58A8, ternary weights, QAT, PTQ, and STE are deferred to a later phase.

---

# 1. How to Use This Guide

The architecture document describes **what the final model is**. This document describes **what to implement first, what to test, and when to move forward**.

The full implementation order is:

```text
TASK 1  Data input pipeline
        ↓
TASK 2  SincNet + residual 1D-CNN
        ↓
TASK 3  Mamba-3 + pooling + complete encoder
        ↓
TASK 4  Training + aggregation + evaluation + CPU benchmark
```

The main rule is:

> **Implement → test → verify → then continue.**

Do not write the whole neural network first and debug it all at once.

---

# 2. Target Architecture

The first FP32 implementation is:

```text
Processed 5-sec lung audio
        ↓
[B, 1, 80000]
        ↓
SincNet
80 filters, kernel 251, stride 10
        ↓
[B, 80, 7975]
        ↓
Residual 1D-CNN
80 → 96 → 128 → 192
stride 2 per block
        ↓
[B, 192, 997]
        ↓
Transpose + Linear 192→256
        ↓
[B, 997, 256]
        ↓
Mamba-3 × 4
d_model=256, d_state=16
expand=2, headdim=64
8 heads, SISO/rank 1 initially
        ↓
[B, 997, 256]
        ↓
Padding-aware masked mean pooling
        ↓
[B, 256]
        ↓
Chunk/recording/patient aggregation
        ↓
256-D audio embedding
        ↓
later multimodal fusion
```

For unimodal training only, add:

```text
256-D embedding → Linear(256,4) → 4-class logits
```

Classes:

```text
0 = Healthy / Normal
1 = COPD
2 = Pneumonia
3 = Others
```

---

# TASK 1: Build and Verify the Model Input Pipeline

## Goal

Make sure processed WAV files can be loaded into PyTorch with the exact information needed by the model.

Final Task 1 output:

```text
waveform      [B,1,80000] float32
valid_samples [B]
labels        [B]
metadata      patient/recording/channel/chunk IDs
```

## 1.1 Create the project structure

Suggested structure:

```text
project/
├── data/raw/
├── data/processed/
├── splits/
├── configs/
├── src/audio/
├── src/training/
├── src/utils/
├── tests/
└── experiments/
```

Audio modules should eventually include:

```text
dataset.py
sincnet.py
cnn_blocks.py
mamba3.py
pooling.py
aggregation.py
audio_encoder.py
```

## 1.2 Create one model configuration

Start with:

```yaml
audio:
  sample_rate: 16000
  window_seconds: 5
  input_samples: 80000
  channels: 1

sincnet:
  filters: 80
  kernel_size: 251
  stride: 10
  mel_init: true
  use_abs: true

cnn:
  channels: [96, 128, 192]
  kernel_size: 5
  stride: 2
  padding: 2

mamba:
  blocks: 4
  d_model: 256
  d_state: 16
  expand: 2
  headdim: 64
  mimo_rank: 1
  rope_fraction: 0.5
  use_short_conv: false

pooling:
  method: masked_mean

model:
  embedding_dim: 256
  num_classes: 4

training:
  precision: fp32
```

Treat this as the baseline configuration, not as permanent final values.

## 1.3 Implement `AudioChunkDataset`

The Dataset should only handle data access and metadata. It should not implement SincNet, CNN, or Mamba.

Each item should contain approximately:

```python
{
    "waveform": waveform,
    "valid_samples": valid_samples,
    "label": label,
    "patient_id": patient_id,
    "recording_id": recording_id,
    "channel_id": channel_id,
    "chunk_id": chunk_id,
}
```

## 1.4 Verify each loaded WAV

For the current contract, verify:

```text
sample rate = 16000
channels    = 1
samples     = 80000
dtype       = float32
```

If a processed file violates the contract, fail clearly or log the exact source instead of silently changing it.

## 1.5 Build the padding mask

From `valid_samples`, create:

```text
True  = real audio
False = padded samples
```

Example:

```text
valid_samples = 59200

0..59199     → real
59200..79999 → padding
```

Initial mask shape:

```text
[B,80000]
```

This mask must later be converted to the compressed temporal resolution.

## 1.6 Build the DataLoader

Start with batch size around 8 or 16, depending on memory. Do not optimize batch size yet.

First verify the batch structure:

```text
waveform      [B,1,80000]
valid_samples [B]
labels        [B]
metadata      [B] entries
```

## 1.7 Re-check patient split integrity

Before any training, programmatically verify:

```text
Train ∩ Validation = empty
Train ∩ Test       = empty
Validation ∩ Test  = empty
```

All chunks, recordings, and physical channels from a patient must remain in the same split.

## 1.8 Inspect the actual model inputs

Plot several processed examples from all four classes. Check:

```text
waveform amplitude
padding location
silence
clipping
obvious corruption
```

This is a data-integrity check, not a visual disease diagnosis.

## 1.9 Task 1 tests

Create tests for:

```text
[ ] float32 dtype
[ ] one model channel
[ ] 80000 samples
[ ] correct label
[ ] valid_samples correct
[ ] mask correct
[ ] no NaN
[ ] no infinity
[ ] patient splits do not overlap
```

### Task 1 completion gate

Do not start SincNet until this works:

```text
processed WAV → Dataset → DataLoader → [B,1,80000]
```

---

# TASK 2: Build and Verify SincNet + Residual 1D-CNN

## Goal

Build the complete front end and prove that it turns the waveform into a stable compressed sequence.

Final Task 2 output:

```text
[B,1,80000]
    ↓
SincNet
    ↓
[B,80,7975]
    ↓
CNN
    ↓
[B,192,997]
    ↓
transpose + projection
    ↓
[B,997,256]
```

# Part A: SincNet

## 2.1 Implement `SincConv1d`

Initial settings:

```text
in_channels  = 1
out_channels = 80
kernel       = 251
stride       = 10
padding      = 0
precision    = FP32
```

## 2.2 Implement constrained cutoff frequencies

Each filter has:

```text
f_low
f_high
```

Guarantee:

```text
f_low > 0
f_high > f_low
f_high <= 8000 Hz
```

Do not make raw unconstrained frequency parameters.

## 2.3 Use Mel-based initialization

Initialize filter boundaries with Mel-spaced frequencies. The filters remain fully learnable after initialization.

The purpose is only to start with sensible frequency coverage.

## 2.4 Construct the sinc band-pass filters

Conceptually:

```text
low-pass(f_high) - low-pass(f_low) = band-pass
```

Create finite 251-sample filters and apply the windowing used by the chosen SincNet reference formulation.

Vectorize this operation rather than using slow per-example Python loops.

## 2.5 Run SincNet

Input:

```text
[B,1,80000]
```

Expected output:

```text
[B,80,7975]
```

The length follows:

```text
floor((80000 - 251)/10) + 1 = 7975
```

## 2.6 Initial post-filter path

Use:

```text
SincConv
   ↓
abs
   ↓
BatchNorm1d
```

Do not add a fixed bandpass before SincNet in the initial baseline.

## 2.7 Verify SincNet gradients

After a forward/backward pass, confirm that the learnable cutoff parameters receive gradients.

Also save the starting and later cutoff values.

## 2.8 Inspect Sinc filters

Check for:

```text
valid frequency ranges
very narrow bands
duplicate filters
filter collapse into one region
```

These are diagnostics, not automatic failure conditions.

# Part B: Residual 1D-CNN

## 2.9 Implement one reusable residual block

Baseline block:

```text
main:     Conv1d(k=5,s=2,p=2) → BatchNorm → LeakyReLU
shortcut: Conv1d(k=1,s=2)     → BatchNorm
                    ↓
                  add
                    ↓
               LeakyReLU
```

The shortcut is necessary when channels or temporal length change.

## 2.10 Build Block 1

```text
80 → 96
stride = 2
kernel = 5
padding = 2
```

Expected:

```text
[B,80,7975] → [B,96,3988]
```

## 2.11 Build Block 2

```text
96 → 128
stride = 2
```

Expected:

```text
[B,96,3988] → [B,128,1994]
```

## 2.12 Build Block 3

```text
128 → 192
stride = 2
```

Expected:

```text
[B,128,1994] → [B,192,997]
```

## 2.13 Add the CNN-to-Mamba projection

CNN output:

```text
[B,192,997]
```

Transpose:

```text
[B,997,192]
```

Then:

```text
Linear(192,256)
```

Output:

```text
[B,997,256]
```

Use `.contiguous()` after transpose when needed by later operations.

## 2.14 Test the entire front end

Use an example such as:

```text
[2,1,80000]
```

Confirm the full shape chain:

```text
[2,1,80000]
→ [2,80,7975]
→ [2,96,3988]
→ [2,128,1994]
→ [2,192,997]
→ [2,997,256]
```

## 2.15 Run a front-end tiny overfit test

Temporarily attach:

```text
masked mean → Linear(256,4)
```

and verify the front end can reduce loss on a tiny subset.

The purpose is to test learning and gradients, not generalization.

### Task 2 completion gate

Do not start Mamba-3 until:

```text
SincNet shapes pass
CNN shapes pass
projection passes
cutoff gradients exist
CNN gradients exist
no NaN/inf
front-end tiny overfit test passes
```

---

# TASK 3: Build and Verify Mamba-3 + Pooling + Complete Encoder

## Goal

Take the verified sequence:

```text
[B,997,256]
```

and produce:

```text
[B,256]
```

using four FP32 Mamba-3 blocks and padding-aware pooling.

# Part A: Mamba-3

## 3.1 Implement a dedicated Mamba-3 module

The first implementation should be:

```text
FP32
SISO
rank = 1
```

Do not implement quantization at this stage. Do not start with MIMO.

## 3.2 Set the initial dimensions

```text
d_model    = 256
d_state    = 16
expand     = 2
d_inner    = 512
headdim     = 64
nheads      = 8
rope_frac   = 0.5
rank       = 1
short_conv = false initially
```

Check: 

```text
256 × 2 = 512
512 / 64 = 8 heads
```

## 3.3 Follow the Mamba-3 formulation

Do not substitute a generic recurrent block and call it Mamba-3. The implementation should preserve the selected Mamba-3 formulation, including the relevant:

```text
input projection
dt/state-dynamics parameters
trapezoidal discretization
complexified/rotary state update
state/output computation
skip contribution
SiLU-type gating
output projection
```

Follow the chosen Mamba-3 reference implementation/formulation for exact tensor organization and equations.

## 3.4 Keep state dynamics stable

Important constraints include:

```text
positive dt-related quantity
stable state decay
valid state/rotation dimensions
```

If NaNs appear, inspect the recurrence before changing unrelated parts of the model.

## 3.5 Build the outer residual block

Initial wrapper:

```text
x
↓
RMSNorm
↓
Mamba-3 mixer
↓
optional small dropout
↓
+ original x
↓
output
```

Input and output remain:

```text
[B,997,256]
```

## 3.6 Test one Mamba-3 block

Input:

```text
[2,997,256]
```

Expected:

```text
[2,997,256]
```

Verify:

```text
no NaN
no inf
gradients present
```

## 3.7 Stack four blocks

Create:

```text
Mamba block 1
Mamba block 2
Mamba block 3
Mamba block 4
```

The output after every block remains:

```text
[B,997,256]
```

## 3.8 Reset state per independent chunk

For the initial fixed-window model, each 5-second chunk is independent. Therefore the Mamba state starts fresh for each chunk.

Never allow hidden state to leak from one patient, recording, or unrelated batch item into another.

# Part B: Padding Mask

## 3.9 Convert the sample mask through SincNet

Original:

```text
[B,80000]
```

SincNet changes the resolution to:

```text
[B,7975]
```

Therefore the mask must be transformed to describe validity at the SincNet temporal positions.

The mask should represent how much real audio contributes to each output position rather than simply copying the original 80,000-element mask.

## 3.10 Convert the mask through the CNN

The temporal resolutions are:

```text
80000 → 7975 → 3988 → 1994 → 997
```

The final temporal mask should therefore be approximately:

```text
[B,997]
```

The exact threshold/receptive-field rule should be implemented consistently and documented.

## 3.11 Test the mask

Create a padded example and verify that changing only the padded tail does not materially change the pooled representation.

# Part C: Pooling

## 3.12 Implement `MaskedMeanPooling`

Input:

```text
features = [B,997,256]
mask     = [B,997]
```

Output:

```text
[B,256]
```

Only valid positions participate in the mean.

## 3.13 Test full-length audio

For:

```text
valid_samples = 80000
```

all temporal positions should be treated as valid.

## 3.14 Test padded audio

For:

```text
valid_samples < 80000
```

verify that padded positions do not contribute normally to the pooled embedding.

# Part D: Assemble the Encoder

## 3.15 Build `AudioEncoder`

The module should contain:

```text
SincNet
→ residual CNN stack
→ 192→256 projection
→ Mamba-3 × 4
→ masked pooling
```

Interface:

```text
input  = [B,1,80000]
output = [B,256]
```

## 3.16 Add `AudioClassifier`

For unimodal classification experiments:

```text
AudioEncoder
    ↓
[B,256]
    ↓
Linear(256,4)
    ↓
[B,4]
```

The classifier is separate from the encoder so the 256-D embedding can later be reused for multimodal fusion.

## 3.17 Run the complete architecture test

Confirm:

```text
[2,1,80000]
→ [2,80,7975]
→ [2,192,997]
→ [2,997,256]
→ [2,997,256]
→ [2,256]
→ [2,4]
```

## 3.18 Run a complete backward pass

Check gradients in:

```text
SincNet
CNN
projection
Mamba-3
classifier
```

## 3.19 Run the complete tiny overfit test

Use the full model on a tiny subset. The purpose is to verify:

```text
forward pass
backward pass
optimizer update
loss reduction
```

### Task 3 completion gate

Do not begin the full experiment until:

```text
Mamba-3 works
4-block stack works
mask alignment works
masked pooling works
encoder output = 256-D
classifier output = 4 logits
backward pass works
tiny overfit test passes
```

---

# TASK 4: Train, Aggregate, Evaluate, and Benchmark

## Goal

Turn the verified architecture into the first complete FP32 experimental system.

Final Task 4 output:

```text
trained FP32 encoder
+ patient-level aggregation
+ patient-level metrics
+ checkpoint
+ reproducible experiment record
+ CPU benchmark
```

# Part A: First FP32 Training

## 4.1 Create `train_audio.py`

Training script responsibilities:

```text
load config
load fixed patient split
create datasets/loaders
create model
calculate training class weights
create optimizer
train
validate
save best checkpoint
```

## 4.2 Set a fixed random seed

Store the seed in the experiment configuration.

## 4.3 Calculate class weights from training only

Use training patients only. Do not use validation/test labels to construct the training loss weights.

## 4.4 Use the first optimizer setup

Starting point:

```text
AdamW
learning rate = 3e-4
weight decay  = 1e-2
gradient clip = 1.0
```

These are initial hyperparameters and must be tuned using validation results.

## 4.5 First baseline should be simple

Start with:

```text
FP32
weighted CrossEntropyLoss
minimal or no augmentation
masked mean pooling
SISO Mamba-3
```

This produces the clean reference baseline.

## 4.6 Training forward path

```text
waveform
+ valid_samples
+ label
        ↓
build aligned mask
        ↓
optional training augmentation
        ↓
AudioEncoder
        ↓
256-D embedding
        ↓
Linear 256→4
        ↓
logits
        ↓
weighted CrossEntropyLoss
```

## 4.7 Validate without random augmentation

Use:

```text
model.eval()
```

and no random training augmentation.

Use validation Macro-F1 as the main development metric.

# Part B: Aggregation

## 4.8 Produce chunk embeddings

Each chunk produces:

```text
256-D embedding
```

A recording can therefore produce:

```text
N_chunks × 256
```

## 4.9 Recording-level aggregation

First baseline:

```text
mean of chunk embeddings
```

Output:

```text
recording embedding = 256-D
```

## 4.10 Patient/visit-level aggregation

Combine the relevant recording/channel embeddings for the same patient/visit.

First baseline:

```text
mean across recording embeddings
```

Later experiment:

```text
attention-based aggregation
```

## 4.11 Keep metadata during aggregation

Use:

```text
patient_id
recording_id
channel_id
chunk_id
```

to determine which vectors belong together.

Do not let the neural network infer these relationships.

# Part C: Patient-Level Classification

## 4.12 Produce the final patient embedding

Target:

```text
patient/visit → 256-D audio embedding
```

## 4.13 Produce the patient prediction

```text
256-D
  ↓
Linear(256,4)
  ↓
4 logits
  ↓
softmax
  ↓
four probabilities
```

The class with the largest probability is the predicted class.

# Part D: Evaluation

## 4.14 Evaluate at patient level

Do not treat all 5-second chunks as independent patients. Chunk labels are patient-derived.

The main reported disease-level result should be based on patient-level aggregation.

## 4.15 Required metrics

Report at least:

```text
Macro-F1
Accuracy
per-class recall/sensitivity
per-class specificity
AUROC
confusion matrix
```

## 4.16 Inspect minority classes

Explicitly check:

```text
Healthy
COPD
Pneumonia
Others
```

A strong overall number can hide poor Pneumonia or other minority-class recall.

## 4.17 Inspect individual patient predictions

For selected cases, save:

```text
patient ID
true class
number of chunks
number of recordings
chunk probabilities
recording embedding/prediction where useful
final patient probabilities
final prediction
```

This is useful for finding disagreement and aggregation problems.

# Part E: Checkpointing and Reproducibility

## 4.18 Save the best model

Store at least:

```text
model state
optimizer state
epoch
best validation metric
model config
training config
random seed
split version
```

## 4.19 Save experiment outputs

Recommended:

```text
best_model.pt
config.yaml
training_log.csv
validation_metrics.json
test_metrics.json
confusion_matrix.png
experiment_notes.md
Sinc filter information/plots
```

# Part F: CPU Benchmark

## 4.20 Run on CPU

Use the same FP32 model on the target CPU environment.

## 4.21 Use batch size 1

For deployment-style latency:

```text
batch size = 1
```

## 4.22 Warm up before timing

Run several warm-up inferences, then record multiple measurements. Report a robust statistic such as median latency.

Measure separately if practical:

```text
SincNet time
CNN time
Mamba time
pooling time
total model time
aggregation time
```

## 4.23 Measure memory

Record:

```text
parameter count
model parameter memory
CPU RAM
training GPU/VRAM if used
```

Do not assume a parameter-count estimate is exact. Let the implemented model report the actual count.

## 4.24 Freeze the FP32 baseline

After the configuration is stable, record:

```text
architecture configuration
training configuration
validation result
locked test result
CPU latency
memory
```

This is the reference model for later work.

---

# 5. After the First Baseline

Only after Task 4 has produced a stable FP32 baseline should controlled experiments begin.

## 5.1 Temporal-model comparison

Keep the same SincNet and CNN, and compare:

```text
SincNet → CNN → BiLSTM
```

against:

```text
SincNet → CNN → Mamba-3
```

Optionally add a Transformer comparison.

## 5.2 Pooling experiments

Compare one at a time:

```text
masked mean
mean + std + projection
attention pooling
```

## 5.3 Mamba depth

Compare:

```text
1 block
2 blocks
4 blocks
```

## 5.4 Mamba state size

Compare:

```text
d_state = 8
d_state = 16
d_state = 32
```

## 5.5 CNN compression

Test whether the approximately 997-position sequence is a good balance between temporal detail and compute.

## 5.6 SincNet settings

Possible later tests:

```text
filters: 40 / 80 / 120
kernel: 127 / 251 / 401
```

The initial 251-sample kernel corresponds to about 15.7 ms at 16 kHz. It is a starting point, not a proven optimum.

---

# 6. Rules for Experimental Changes

For every major experiment, record:

```text
experiment ID
old configuration
new configuration
what changed
why it changed
validation result
final result if test evaluation was justified
```

Do not change several major components and then attribute the improvement to one component.

Example of a controlled comparison:

```text
same dataset
same patient split
same preprocessing
same optimizer settings
same training budget
ONLY Mamba blocks: 2 → 4
```

---

# 7. Mandatory Verification Gates

## Gate 1: Input

Must produce:

```text
[B,1,80000]
```

## Gate 2: Front end

Must produce:

```text
[B,997,256]
```

## Gate 3: Complete encoder

Must produce:

```text
[B,256]
```

Classifier must produce:

```text
[B,4]
```

## Gate 4: Learning

The complete model must support:

```text
forward
backward
optimizer update
tiny-subset overfit test
```

## Gate 5: Baseline

Before ablations:

```text
FP32 model reproducible
patient-level evaluation reproducible
CPU benchmark recorded
```

---

# 8. Common Problems and Where to Look

## Wrong input shape

Check:

```text
WAV loader
channel dimension
DataLoader collation
```

Expected:

```text
[B,1,80000]
```

## Wrong SincNet length

Check:

```text
kernel=251
stride=10
padding=0
```

Expected:

```text
7975 positions
```

## Sinc filters do not learn

Check:

```text
cutoff parameters have requires_grad
optimizer contains them
non-zero gradients
valid frequency constraints
```

## Wrong CNN shape

Check:

```text
padding
stride
shortcut projection
```

Expected:

```text
7975 → 3988 → 1994 → 997
```

## Mamba errors or NaNs

Check:

```text
[B,L,D] ordering
d_model=256
d_inner=512
headdim=64
heads=8
d_state=16
dt/state parameterization
state reset
learning rate
dtype
```

## Padding affects embeddings

Check:

```text
valid_samples
mask transformation through downsampling
final [B,997] mask
masked pooling
```

## Bad classification results

First verify:

```text
labels
patient split
class weights
aggregation
```

Only then investigate architectural components.

---

# 9. Recommended File-by-File Coding Order

Implement in this order:

```text
1.  dataset.py
2.  test_dataset.py
3.  sincnet.py
4.  test_sincnet.py
5.  cnn_blocks.py
6.  test_cnn.py
7.  feature projection in audio_encoder.py
8.  mamba3.py
9.  test_mamba3.py
10. pooling.py
11. test_pooling.py
12. audio_encoder.py
13. test_encoder.py
14. temporary classifier
15. tiny overfit test
16. train_audio.py
17. evaluate.py
18. aggregation.py
19. patient-level evaluation
20. CPU benchmark
```

After each component:

```text
implement
→ run unit test
→ inspect output
→ fix
→ continue
```

---

# 10. What Is Explicitly NOT Part of This First Implementation

Do not include yet:

```text
INT8
W1.58A8
ternary weights
QAT
PTQ
STE
MIMO optimization as the baseline
streaming recurrent state
heavy augmentation
complex attention pooling
GPU-only deployment code
```

These can be introduced later as separate experiments.

The first objective is to establish a trustworthy FP32 reference model.

---

# 11. Complete Four-Task Master Checklist

## TASK 1 — DATA INPUT

```text
[ ] project structure created
[ ] configuration created
[ ] Dataset implemented
[ ] WAV loads correctly
[ ] float32 verified
[ ] [1,80000] verified
[ ] valid_samples loaded
[ ] padding mask created
[ ] labels verified
[ ] metadata retained
[ ] DataLoader works
[ ] patient split rechecked
[ ] sample waveforms inspected
[ ] unit tests pass
```

Output:

```text
[B,1,80000] + mask + labels + metadata
```

## TASK 2 — SINCNET + CNN

```text
[ ] SincConv implemented
[ ] 80 filters
[ ] kernel 251
[ ] stride 10
[ ] cutoff constraints
[ ] Mel initialization
[ ] Sinc output [B,80,7975]
[ ] Sinc gradients verified
[ ] filter diagnostics available
[ ] residual CNN block implemented
[ ] 80→96
[ ] 96→128
[ ] 128→192
[ ] stride 2 each block
[ ] [B,192,997] verified
[ ] transpose verified
[ ] 192→256 verified
[ ] [B,997,256] verified
[ ] front-end tests pass
```

Output:

```text
[B,997,256]
```

## TASK 3 — MAMBA-3 + POOLING

```text
[ ] FP32 Mamba-3 implemented
[ ] SISO/rank 1
[ ] d_model 256
[ ] d_state 16
[ ] expand 2
[ ] headdim 64
[ ] heads 8
[ ] 1-block test passes
[ ] 4-block stack passes
[ ] state resets per chunk
[ ] mask aligned to 997 positions
[ ] masked mean pooling implemented
[ ] pooling outputs 256-D
[ ] AudioEncoder assembled
[ ] AudioClassifier assembled
[ ] complete shape test passes
[ ] backward test passes
[ ] tiny overfit passes
```

Output:

```text
AudioEncoder [B,1,80000] → [B,256]
AudioClassifier [B,256] → [B,4]
```

## TASK 4 — TRAINING + EVALUATION

```text
[ ] training script
[ ] fixed seed
[ ] training-only class weights
[ ] AdamW
[ ] gradient clipping
[ ] first FP32 baseline trained
[ ] validation monitoring
[ ] chunk aggregation
[ ] recording aggregation
[ ] patient aggregation
[ ] patient-level prediction
[ ] Macro-F1
[ ] per-class recall/sensitivity
[ ] specificity
[ ] AUROC
[ ] confusion matrix
[ ] checkpoint saved
[ ] config saved
[ ] experiment log saved
[ ] CPU batch-1 latency measured
[ ] memory measured
[ ] FP32 baseline frozen
```

Output:

```text
Complete reproducible FP32 audio system
```

---

# 12. Final Master Flow

```text
START
 │
 ▼
TASK 1
Processed WAV + metadata
 │
 ├─ Dataset
 ├─ DataLoader
 ├─ mask
 ├─ labels
 └─ input verification
 │
 ▼
[B,1,80000]
 │
 ▼
TASK 2
SincNet
 │
 ▼
[B,80,7975]
 │
 ▼
Residual CNN ×3
 │
 ▼
[B,192,997]
 │
 ▼
Projection
 │
 ▼
[B,997,256]
 │
 ▼
TASK 3
Mamba-3 ×4
 │
 ▼
[B,997,256]
 │
 ▼
Mask + pooling
 │
 ▼
[B,256]
 │
 ▼
Classifier / aggregation
 │
 ▼
TASK 4
FP32 training
 │
 ▼
Patient-level evaluation
 │
 ▼
CPU benchmark
 │
 ▼
FP32 reference model
 │
 ▼
Later architecture ablations
 │
 ▼
Much later: quantization research
```

---

# 13. Final Rule for This Project

The implementation should always answer these questions before moving to the next stage:

```text
What goes in?
What shape is it?
What does this component do?
What should come out?
How do we know it worked?
What could go wrong?
```

For this audio architecture, the four major answers are:

```text
TASK 1
Correct data enters the network.

TASK 2
SincNet learns frequency-selective features and the CNN compresses local temporal information.

TASK 3
Mamba-3 models the compressed temporal sequence and pooling creates the 256-D chunk representation.

TASK 4
The model is trained in FP32, aggregated to the patient level, evaluated correctly, and benchmarked on CPU.
```

Only after these four tasks are complete should optimization techniques such as quantization become part of the research work.
