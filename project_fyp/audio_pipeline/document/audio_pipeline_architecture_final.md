# FYP Audio AI Pipeline
## Complete Implementation Specification for the ICBHI 2017 Lung-Sound Encoder

> **Document status:** Current working architecture and implementation specification  
> **Purpose:** Context building, implementation reference, code development, debugging, experiments, and reproducibility  
> **Scope:** The data-preprocessing stage is already completed according to `preprocessing_final_2.md`. This document starts at the point where model-ready audio enters the neural network.  
> **Numerical precision:** **FP32 only for the current implementation.** Audio-model quantization is explicitly out of scope for this version and will be investigated later as a separate research phase.

---

# 1. Purpose of This Document

The preprocessing document defines how the original ICBHI recordings are converted into clean, fixed-size model inputs.

This document begins **after that process is complete**.

The objective here is to define exactly what happens when the processed audio is loaded into PyTorch and passed through the proposed audio architecture:

```text
processed 5-second lung-sound waveform
        ↓
SincNet front end
        ↓
Residual 1D-CNN
        ↓
feature projection
        ↓
4-block Mamba-3 sequence model
        ↓
padding-aware temporal pooling
        ↓
256-D chunk embedding
        ↓
chunk / recording / patient aggregation
        ↓
256-D audio embedding
        ↓
later multimodal fusion
```

The architecture is intentionally divided into stages so that each stage has a clear responsibility:

```text
SincNet
    = learn useful frequency-selective filters from the raw waveform

1D-CNN
    = learn local acoustic patterns and reduce the very long time sequence

Mamba-3
    = model longer temporal relationships across the compressed sequence

Pooling
    = convert the temporal sequence into one fixed-size chunk representation

Aggregation
    = combine multiple chunks/recordings into one audio representation for a patient or visit
```

The first model implementation should be **correct and understandable before it is optimized**.

The development order is therefore:

```text
correct input
    ↓
correct shapes
    ↓
correct SincNet
    ↓
correct CNN
    ↓
correct Mamba-3
    ↓
correct pooling
    ↓
correct aggregation
    ↓
FP32 baseline result
    ↓
controlled experiments
    ↓
later efficiency / quantization work
```

---

# 2. Relationship With `preprocessing_final_2.md`

The preceding preprocessing document defines the current data contract.

The most important points carried into this model document are:

```text
Dataset:
    ICBHI 2017

Task:
    4-class patient-derived respiratory audio classification

Classes:
    0 = Healthy / Normal
    1 = COPD
    2 = Pneumonia
    3 = Others

Target sample rate:
    16 kHz

Target duration:
    5 seconds

Target samples:
    80,000

Model input:
    1-channel raw waveform

Training split:
    patient-level Train / Validation / Test

Padding:
    end zero-padding when required

Metadata:
    valid_samples must be retained

Initial normalization:
    RMS normalization candidate

Fixed bandpass:
    none initially

Windowing:
    annotation-aware 5-second windows

Precision for this model version:
    FP32
```

The preprocessing document explicitly treats some numerical settings as configurable research choices rather than permanent facts.

The same philosophy applies here.

The architecture should have a clearly defined first implementation, but individual values such as kernel sizes, number of filters, number of Mamba blocks, pooling method, or sample rate may later change if controlled experiments justify the change.

A later change should be documented as a new experiment or configuration version.

---

# 3. Model Input Contract

## 3.1 What the model actually receives

For one processed chunk:

```text
sample rate  = 16,000 Hz
duration     = 5 seconds
samples      = 80,000
channels     = 1
```

The PyTorch tensor should be:

```text
[1, 80000]
```

for one chunk.

For a batch:

```text
[B, 1, 80000]
```

where:

```text
B = batch size
1 = audio channel
80000 = waveform samples
```

Example:

```text
batch_size = 16

input shape:
[16, 1, 80000]
```

The model should not receive:

```text
[16, 80000, 1]
```

unless the implementation explicitly transposes it before the first convolution.

For the audio front end, the standard PyTorch `Conv1d` convention is:

```text
[batch, channels, time]
```

so the canonical input is:

```text
[B, 1, 80000]
```

---

# 4. What the Dataset Loader Should Return

A model-ready dataset item should contain more than the waveform.

A recommended item is:

```python
{
    "waveform": waveform,
    "valid_samples": valid_samples,
    "label": label,
    "patient_id": patient_id,
    "recording_id": recording_id,
    "channel_id": channel_id,
    "chunk_id": chunk_id
}
```

The IDs are not fed into the neural network.

They are required for:

- grouping;
- debugging;
- patient-level evaluation;
- leakage checks;
- aggregation;
- tracing a prediction back to the original recording.

## 4.1 Waveform

Expected:

```text
dtype: torch.float32
shape: [1, 80000]
```

## 4.2 Valid samples

Example:

```text
valid_samples = 59200
```

This means:

```text
59,200 real audio samples
20,800 padded samples
```

The model should convert this into a validity mask when required.

## 4.3 Label

Use:

```text
0, 1, 2, or 3
```

with `torch.long` when used for `CrossEntropyLoss`.

---

# 5. Data Loading Flow

The runtime flow should be:

```text
metadata.csv
     ↓
Dataset finds processed WAV
     ↓
WAV loaded as float32
     ↓
shape checked
     ↓
valid_samples read
     ↓
optional training augmentation
     ↓
waveform enters DataLoader
     ↓
batch assembled
     ↓
[B, 1, 80000]
     ↓
AudioEncoder
```

The DataLoader should not calculate complex signal features.

There should be no:

```text
MFCC
Mel spectrogram
STFT image
CQT
spectrogram PNG
```

inside the first audio model pipeline.

The architecture is a **raw-waveform model**.

SincNet is intentionally responsible for the first learned frequency-selective transformation.

---

# 6. Training-Time vs Validation/Test-Time Processing

The model input pipeline must maintain this separation:

```text
TRAIN
    processed waveform
        ↓
    optional light augmentation
        ↓
    model

VALIDATION
    processed waveform
        ↓
    no random augmentation
        ↓
    model

TEST
    processed waveform
        ↓
    no random augmentation
        ↓
    model
```

Do not augment validation or test data.

The reason is simple:

The validation and test sets should measure the model under the same input definition every time.

---

# 7. High-Level Neural Architecture

The current architecture is:

```text
Input
[B, 1, 80000]
       │
       ▼
┌───────────────────────────┐
│ SincNet                   │
│ 80 learnable band filters │
│ kernel = 251              │
│ stride = 10               │
└───────────────────────────┘
       │
       ▼
[B, 80, 7975]
       │
       ▼
┌───────────────────────────┐
│ Residual 1D-CNN Block 1   │
│ 80 → 96                   │
│ stride = 2                │
└───────────────────────────┘
       │
       ▼
[B, 96, 3988]
       │
       ▼
┌───────────────────────────┐
│ Residual 1D-CNN Block 2   │
│ 96 → 128                  │
│ stride = 2                │
└───────────────────────────┘
       │
       ▼
[B, 128, 1994]
       │
       ▼
┌───────────────────────────┐
│ Residual 1D-CNN Block 3   │
│ 128 → 192                 │
│ stride = 2                │
└───────────────────────────┘
       │
       ▼
[B, 192, 997]
       │
       ▼
feature projection
192 → 256
       │
       ▼
[B, 997, 256]
       │
       ▼
┌───────────────────────────┐
│ Mamba-3 Block 1           │
│ d_model = 256             │
│ d_state = 16              │
│ expand = 2                │
│ headdim = 64              │
│ heads = 8                 │
└───────────────────────────┘
       │
       ▼
[B, 997, 256]
       │
       ▼
Mamba-3 Block 2
       │
       ▼
[B, 997, 256]
       │
       ▼
Mamba-3 Block 3
       │
       ▼
[B, 997, 256]
       │
       ▼
Mamba-3 Block 4
       │
       ▼
[B, 997, 256]
       │
       ▼
padding-aware temporal pooling
       │
       ▼
[B, 256]
       │
       ▼
chunk / recording / patient aggregation
       │
       ▼
256-D audio embedding
       │
       ▼
later multimodal fusion
```

---

# 8. Why the Architecture Is Split Into Three Main Neural Stages

A raw 5-second audio waveform has:

```text
80,000 samples
```

It is too long to treat as a small set of semantic tokens directly.

The architecture therefore performs progressive abstraction.

## 8.1 SincNet

SincNet performs the first frequency-selective operation.

It answers:

> Which frequency regions are useful?

## 8.2 1D-CNN

The CNN looks at local patterns after frequency-selective processing.

It answers:

> What short acoustic structures appear over time?

Examples conceptually include:

```text
transient events
wheeze-like patterns
crackle-like events
repeated local structures
changes in local acoustic energy
```

The model does not receive these names as labels.

They are examples of acoustic patterns the network could potentially learn.

## 8.3 Mamba-3

After CNN compression, the sequence is approximately:

```text
997 positions
```

instead of:

```text
80,000 positions
```

Mamba-3 then models relationships across this longer temporal sequence.

It answers:

> How do acoustic events evolve and relate across the whole 5-second window?

---

# 9. Stage A: SincNet Front End

## 9.1 Role

SincNet is the first learned transformation applied directly to the raw waveform.

Instead of learning every sample of every first-layer convolution kernel independently, SincNet parameterizes each filter as a band-pass filter controlled primarily by its low and high cutoff frequencies.

The original SincNet work describes this as a compact, interpretable first layer in which the learned parameters have a direct frequency meaning. The reference implementation also uses 80 filters of length 251 samples in its original configuration. See the SincNet paper and reference implementation listed in the References section.

The important idea for this project is:

```text
raw waveform
      ↓
learnable frequency filters
      ↓
frequency-selective response channels
```

This is useful because lung sounds contain diagnostically relevant acoustic structure distributed across frequency.

---

# 10. SincNet Configuration

The initial configuration is:

| Parameter | Value |
|---|---:|
| Input channels | 1 |
| Number of filters | 80 |
| Filter length | 251 samples |
| Stride | 10 samples |
| Padding | 0 initially |
| Learnable cutoff parameters | 2 per filter |
| Total cutoff parameters | 160 |
| Initialization | Mel-scale based |
| Precision | FP32 |
| Post-filter processing | absolute value + normalization candidate |

The number of learned filter-bank parameters is therefore approximately:

```text
80 × 2 = 160
```

This is dramatically smaller than learning all weights of a conventional:

```text
Conv1d(1, 80, kernel_size=251)
```

which would contain roughly:

```text
80 × 1 × 251 = 20,080
```

kernel weights before considering biases.

The parameter reduction is not the primary reason for choosing SincNet.

The more important reason is the frequency-selective inductive structure.

---

# 11. SincNet Filter Concept

A SincNet filter is a finite representation of a band-pass filter.

Conceptually:

```text
low-pass(f_high)
        -
low-pass(f_low)
        =
band-pass(f_low, f_high)
```

Each filter therefore has two important learnable boundaries:

```text
f_low
f_high
```

The model learns these boundaries from training data.

A conceptual filter bank might look like:

```text
Filter 1:  low frequencies
Filter 2:  slightly higher band
Filter 3:  another band
...
Filter 80: higher-frequency band
```

The actual learned ranges are determined during training.

They should not be assumed in advance to correspond exactly to medically named frequency bands.

---

# 12. SincNet Filter Construction

For implementation, use the standard SincNet construction rather than an arbitrary normal convolution.

The idealized band-pass filter can be represented as the difference between two low-pass filters.

The finite discrete kernel is constructed over:

```text
L = 251 samples
```

and a window function is applied to reduce edge artifacts caused by truncating the ideal sinc response.

A Hamming window is consistent with the original SincNet formulation.

The implementation needs to handle:

```text
f_low > 0
f_high > f_low
f_high <= Nyquist
```

for every filter.

The cutoff parameters should be constrained so an optimizer cannot produce invalid filters.

---

# 13. Cutoff Parameterization

Do not directly allow unrestricted raw values such as:

```python
f_low = parameter
f_high = parameter
```

because training could produce:

```text
f_low < 0
f_high > Nyquist
f_high < f_low
```

Instead, use a constrained parameterization.

One practical approach is to learn unconstrained parameters and transform them through bounded functions such as sigmoid/softplus.

Conceptually:

```text
raw parameters
      ↓
bounded transformation
      ↓
valid f_low
      ↓
positive bandwidth
      ↓
valid f_high
```

The constraints should guarantee:

```text
minimum frequency ≤ f_low
f_high ≥ f_low + minimum bandwidth
f_high ≤ Nyquist
```

A small positive minimum bandwidth prevents a filter from collapsing into an almost zero-width band.

The exact parameterization can be implemented in one place in the Sinc layer so that it can be tested independently.

---

# 14. Mel-Scale Initialization

The initial SincNet cutoff frequencies should be initialized using a Mel-spaced frequency distribution rather than arbitrary random filters.

The purpose is not to force the filters to remain Mel filters.

It only provides a sensible starting point.

The process is:

```text
Mel-spaced initial cutoff locations
            ↓
convert to Hz
            ↓
initialize f_low / f_high parameters
            ↓
training changes them
```

The filters remain learnable.

---

# 15. SincNet Output Shape

Input:

```text
[B, 1, 80000]
```

With:

```text
kernel = 251
stride = 10
padding = 0
```

the temporal output length is:

```text
floor((80000 - 251) / 10) + 1
```

which gives:

```text
7975
```

Therefore:

```text
SincNet output:
[B, 80, 7975]
```

This shape should be verified programmatically.

Do not manually type `7975` into later layers.

Instead, use a shape test or compute the value from the layer configuration.

---

# 16. SincNet Output Processing

The initial front-end proposal is:

```text
SincConv
    ↓
absolute value
    ↓
BatchNorm1d
```

The absolute value is useful as a simple magnitude-like operation after the band-pass responses.

The normalization stabilizes the distribution entering the CNN.

This follows the general spirit of the original SincNet front end, while the exact downstream architecture here is customized for the lung-audio task.

### Important limitation

Taking:

```text
abs(response)
```

removes the sign of the filter response.

That can reduce phase information.

This is not automatically wrong, but it is a real architectural choice.

Therefore the first implementation should keep the possibility of an ablation:

```text
SincConv → abs → CNN
```

versus:

```text
SincConv → signed output → CNN
```

The first version can use the absolute-value path because it is simpler and aligned with the original SincNet design.

---

# 17. Why Not Use a Fixed Mel Spectrogram Here?

The proposed model is deliberately different from:

```text
waveform
    ↓
STFT
    ↓
Mel filter bank
    ↓
Mel spectrogram
    ↓
CNN
```

A Mel front end fixes the time-frequency representation before the learned model.

SincNet instead lets the first layer learn its frequency bands from the raw waveform.

For this FYP, that gives a clean architectural research question:

> Can a compact learned raw-waveform front end preserve useful respiratory information while avoiding a large spectrogram pipeline?

This does not mean Mel features are bad.

A Mel/CNN or log-Mel/Transformer model should remain a useful baseline.

The proposed model should be compared against simpler alternatives rather than assuming raw waveform is automatically better.

---

# 18. SincNet Failure Modes

The implementation should monitor:

## 18.1 Filter collapse

Several filters may learn almost identical frequency ranges.

Monitor:

```text
f_low
f_high
bandwidth
```

for all 80 filters.

A filter visualization should be saved during experiments.

## 18.2 Invalid frequency ranges

Catch:

```text
f_low <= 0
f_high <= f_low
f_high > Nyquist
```

after transformation.

## 18.3 Extremely narrow bandwidths

A filter can become nearly useless if its bandwidth approaches zero.

## 18.4 All filters concentrating in one region

This can indicate:

- poor initialization;
- optimization problems;
- an overly strong regularizer;
- a dataset problem.

It does not automatically indicate that the architecture is wrong.

---

# 19. Stage B: Residual 1D-CNN

## 19.1 Role

The CNN receives:

```text
[B, 80, 7975]
```

and progressively transforms it into:

```text
[B, 192, 997]
```

The CNN performs two things at the same time:

```text
local feature extraction
+
temporal downsampling
```

This is important.

Passing 7,975 positions directly into a larger sequence model would increase memory and compute.

The CNN acts as a learned compression stage before Mamba-3.

---

# 20. CNN Architecture

The initial CNN contains three residual blocks.

```text
Block 1:
80 → 96
kernel = 5
stride = 2

Block 2:
96 → 128
kernel = 5
stride = 2

Block 3:
128 → 192
kernel = 5
stride = 2
```

All three blocks use:

```text
padding = 2
```

so the stride-2 convolution approximately halves the temporal dimension.

The sequence length therefore becomes:

```text
7975
  ↓
3988
  ↓
1994
  ↓
997
```

---

# 21. Residual CNN Block Structure

A simple residual downsampling block can be:

```text
input
  │
  ├────────────── shortcut ──────────────┐
  │                                       │
  ▼                                       ▼
Conv1d(k=5,s=2,p=2)                 Conv1d(k=1,s=2)
  │                                       │
BatchNorm                               BatchNorm
  │                                       │
LeakyReLU                                │
  │                                       │
  └──────────────── add ◄────────────────┘
                    │
                    ▼
               LeakyReLU
```

The main path contains one 5-sample convolution.

The shortcut contains a 1-sample projection because the channel count and temporal length change.

The residual connection helps the block preserve information while learning a transformed representation.

---

# 22. CNN Block 1

Input:

```text
[B, 80, 7975]
```

Main path:

```python
Conv1d(
    in_channels=80,
    out_channels=96,
    kernel_size=5,
    stride=2,
    padding=2
)
```

Shortcut:

```python
Conv1d(
    in_channels=80,
    out_channels=96,
    kernel_size=1,
    stride=2
)
```

Output:

```text
[B, 96, 3988]
```

Reason:

The first block begins extracting local patterns from the learned SincNet frequency channels.

---

# 23. CNN Block 2

Input:

```text
[B, 96, 3988]
```

Main path:

```python
Conv1d(
    in_channels=96,
    out_channels=128,
    kernel_size=5,
    stride=2,
    padding=2
)
```

Shortcut:

```python
Conv1d(
    in_channels=96,
    out_channels=128,
    kernel_size=1,
    stride=2
)
```

Output:

```text
[B, 128, 1994]
```

Reason:

The network can represent increasingly complex local acoustic patterns while reducing the time resolution.

---

# 24. CNN Block 3

Input:

```text
[B, 128, 1994]
```

Main path:

```python
Conv1d(
    in_channels=128,
    out_channels=192,
    kernel_size=5,
    stride=2,
    padding=2
)
```

Shortcut:

```python
Conv1d(
    in_channels=128,
    out_channels=192,
    kernel_size=1,
    stride=2
)
```

Output:

```text
[B, 192, 997]
```

At this point the raw waveform has been transformed into a compressed learned sequence.

---

# 25. Why the CNN Does Not Downsample More Aggressively

The target sequence entering Mamba is approximately:

```text
997 positions
```

This is already a major reduction:

```text
80,000 raw samples
        ↓
7,975 SincNet positions
        ↓
997 CNN positions
```

A more aggressive reduction could produce:

```text
100 positions
```

or fewer.

That would make the Mamba stage cheaper, but it could also remove short-duration acoustic events.

Therefore the initial architecture deliberately keeps approximately 1,000 temporal positions.

This is a research trade-off.

It should later be validated rather than treated as mathematically optimal.

---

# 26. Receptive Field Consideration

Each CNN layer has:

```text
kernel = 5
stride = 2
```

The receptive field grows through the blocks.

This means one final CNN position represents a region of the SincNet sequence rather than one individual SincNet sample.

This is desirable because the model should gradually move from:

```text
raw samples
    ↓
frequency responses
    ↓
short acoustic patterns
    ↓
broader temporal patterns
```

The Mamba stage then operates over these already-compressed local representations.

---

# 27. Why Residual Connections Are Used

Residual connections provide a direct information path:

```text
input
  └──────────────► output
```

while allowing the main path to learn a transformation.

This can help training stability, especially as the number of layers grows.

The purpose here is not to make the architecture deep for its own sake.

The CNN is intentionally small.

The residual structure is used because it provides a stable way to increase channel capacity while downsampling.

---

# 28. CNN Activation

The current initial activation is:

```text
LeakyReLU
```

A LeakyReLU is used instead of an ordinary ReLU so negative activations are not completely discarded.

The negative slope can start around:

```text
0.1
```

but this is a configurable hyperparameter.

An alternative such as SiLU can later be tested.

Do not change the activation together with multiple other architecture choices if the goal is to measure its effect.

---

# 29. CNN Normalization

The initial CNN blocks use:

```text
BatchNorm1d
```

after convolution.

This helps stabilize channel distributions during training.

However, because batch size may be relatively small during audio training, BatchNorm behavior should be monitored.

If a small batch causes unstable statistics, alternatives such as GroupNorm can be evaluated.

The first implementation should remain simple and consistent.

---

# 30. Feature Projection Before Mamba-3

After CNN:

```text
[B, 192, 997]
```

Mamba-3 is specified with:

```text
d_model = 256
```

Therefore the channel dimension must be projected from:

```text
192 → 256
```

Before the projection, transpose the tensor:

```text
[B, 192, 997]
        ↓
[B, 997, 192]
```

Then apply:

```text
Linear(192, 256)
```

giving:

```text
[B, 997, 256]
```

This is the correct shape for the Mamba sequence model.

---

# 31. Why Mamba Receives `[B, L, D]`

CNNs and Mamba use different tensor conventions.

The CNN expects:

```text
[B, C, T]
```

where:

```text
C = channels
T = time
```

Mamba is most naturally represented as:

```text
[B, L, D]
```

where:

```text
L = sequence length
D = feature dimension
```

Therefore:

```text
CNN output:
[B, 192, 997]

transpose:
[B, 997, 192]

projection:
[B, 997, 256]
```

This transpose is a common implementation point where shape bugs occur.

Always print/assert the shape during development.

---

# 32. Stage C: Mamba-3 Sequence Model

## 32.1 Role

Mamba-3 is used after local acoustic processing.

The input is:

```text
[B, 997, 256]
```

The Mamba stage models temporal relationships across these 997 learned feature positions.

The current architecture uses:

```text
4 Mamba-3 blocks
d_model = 256
d_state = 16
expand = 2
headdim = 64
nheads = 8
```

The initial implementation uses:

```text
SISO / rank-1 Mamba-3
```

rather than enabling MIMO immediately.

This still uses the Mamba-3 SSM formulation.

MIMO can be investigated later after the correct FP32 SISO implementation is verified.

---

# 33. Important Current Mamba-3 Implementation Reality

The current official Mamba repository contains a Mamba-3 implementation that uses specialized accelerated components such as Triton and optional TileLang/CuTe kernels.

This is useful for optimized environments, but it is not the same thing as a simple dependency-free CPU PyTorch module.

Therefore, for this project, the recommended first implementation is:

```text
paper-faithful Mamba-3 SISO block
+
pure PyTorch reference operations
+
FP32
```

The objective of the first implementation is correctness and cross-platform reproducibility.

After that:

```text
pure PyTorch reference
        ↓
correctness tests
        ↓
benchmark
        ↓
optimized kernel option if justified
```

This avoids making the first model dependent on an acceleration stack that may be unsuitable for the target hardware.

---

# 34. Mamba-3 Block Configuration

Initial settings:

| Parameter | Initial value |
|---|---:|
| Number of blocks | 4 |
| `d_model` | 256 |
| `d_state` | 16 |
| `expand` | 2 |
| `d_inner` | 512 |
| `headdim` | 64 |
| `nheads` | 8 |
| MIMO rank | 1 initially |
| Rotary fraction | 0.5 |
| Short causal convolution | disabled initially |
| Dropout | small external dropout candidate |
| Input precision | FP32 |
| Recurrence/state precision | FP32 |

The key relationship is:

```text
d_inner = expand × d_model
        = 2 × 256
        = 512
```

and:

```text
nheads = d_inner / headdim
       = 512 / 64
       = 8
```

This gives:

```text
8 heads × 64 features/head = 512 internal features
```

---

# 35. What Happens Inside a Mamba-3 Block

A simplified conceptual view is:

```text
input sequence
      ↓
pre-normalization
      ↓
input projection
      ↓
split into:
    z
    x
    B
    C
    Δt-related values
    A-related values
    trapezoid gate
    rotation-angle values
      ↓
parameter transformations
      ↓
B/C normalization
      ↓
complex / rotary state transformation
      ↓
Mamba-3 state recurrence
      ↓
D skip connection
      ↓
SiLU gating
      ↓
output projection
      ↓
residual connection
```

The exact internal shapes are determined by:

```text
d_model
d_inner
d_state
nheads
headdim
MIMO rank
rotary fraction
```

---

# 36. Mamba-3 Improvement 1: Trapezoidal Discretization

Classical SSM discretization can be viewed as updating the state using the current input contribution.

Mamba-3 uses a more expressive trapezoidal-style update.

Conceptually:

```text
previous state
      +
previous input contribution
      +
current input contribution
      ↓
new state
```

Instead of relying only on the current term, the recurrence can combine information from adjacent time steps.

A simplified conceptual expression is:

```text
h_t =
    decay_t * h_(t-1)
    +
    weighted_previous_input
    +
    weighted_current_input
```

The weight controlling how much the current/previous contributions participate is learned.

The practical goal is a more expressive state update, especially when the step size is not extremely small.

---

# 37. Mamba-3 Improvement 2: Complex-Valued / Rotary State Update

Mamba-3 adds a complex-valued interpretation of the state update.

The practical implementation can use a rotary-style transformation rather than storing arbitrary complex tensors everywhere.

The important conceptual idea is:

```text
state does not only remember magnitude-like information
it can also represent rotational / oscillatory relationships
```

This is useful for sequences where phase-like or periodic relationships matter.

Respiratory audio naturally contains repeated temporal structure, although the benefit for this particular medical task must be demonstrated experimentally.

The model should not claim that complex state automatically means better lung-sound diagnosis.

---

# 38. Mamba-3 Improvement 3: MIMO Formulation

Mamba-3 also introduces a multi-input, multi-output formulation intended to improve hardware utilization and expressive power without increasing the state size in the same way.

However, MIMO introduces additional implementation complexity.

For the first FYP model:

```text
mimo_rank = 1
```

is recommended.

This gives a clean SISO implementation.

After the model is verified, a later experiment can compare:

```text
Mamba-3 SISO
vs
Mamba-3 MIMO
```

The MIMO experiment should be treated as a separate architecture variant.

---

# 39. Why `d_state = 16` Is a Reasonable Starting Point

The state dimension controls how much persistent information each state head can store.

A larger state can represent more temporal information, but it also increases compute and memory.

The current initial choice is:

```text
d_state = 16
```

This is intentionally small.

The goal is to test whether the compressed CNN sequence already contains enough information for a modest state size to model useful temporal relationships.

A later ablation can compare:

```text
d_state = 8
d_state = 16
d_state = 32
```

without changing the dataset split.

The model should not start with a very large state just because large sequence models sometimes use large dimensions.

---

# 40. Why Four Mamba-3 Blocks

The current design uses:

```text
4 sequential Mamba-3 blocks
```

The reason is to provide multiple stages of temporal processing without making the sequence model unnecessarily deep.

Conceptually:

```text
Block 1
    learns basic temporal interactions

Block 2
    refines temporal patterns

Block 3
    combines longer / richer patterns

Block 4
    produces the final contextualized sequence
```

These descriptions are conceptual rather than direct guarantees about exactly what each block learns.

The actual contribution of depth should be verified.

An ablation can later compare:

```text
1 block
2 blocks
4 blocks
```

---

# 41. Mamba-3 Residual Block Wrapper

The higher-level implementation should use a residual block structure.

Recommended conceptual structure:

```text
x
│
├──────────── residual ─────────────┐
│                                  │
▼                                  │
RMSNorm                             │
│                                  │
▼                                  │
Mamba-3 mixer                      │
│                                  │
optional dropout                   │
│                                  │
└────────────── add ◄──────────────┘
│
▼
output
```

This is a standard way of building stable deep sequence stacks.

The internal Mamba-3 module performs its own operations.

The outer wrapper controls:

```text
normalization
residual connection
optional dropout
```

The exact placement should be kept consistent across all four blocks.

---

# 42. Why There Is No Separate Positional Embedding

The Mamba recurrence is sequence-order aware.

The model processes:

```text
position 1
position 2
position 3
...
position 997
```

as an ordered sequence.

Therefore the first implementation does not need a Transformer-style learned positional embedding table.

Adding one automatically would introduce another architectural variable without an immediate need.

Mamba-3 itself also contains its own state-dependent mechanisms, including the rotary-style state transformation.

A separate positional embedding can be investigated later, but it should not be included in the baseline by default.

---

# 43. Optional Short Convolution Inside Mamba-3

The Mamba-3 paper allows the short convolution component to be optional.

For this FYP, the initial block should **disable an additional causal convolution inside Mamba-3**.

Reason:

The architecture already has:

```text
SincNet
+
three CNN blocks
```

providing local feature extraction.

Adding another local convolution inside every Mamba block may increase complexity without being necessary for the first experiment.

This is a deliberate simplification.

Later, if results justify it, the Mamba-3 block can be evaluated with a short convolution.

---

# 44. Simplified Per-Step Interpretation of Mamba-3

It is useful to understand the sequence update at a conceptual level.

At temporal position `t`:

```text
input feature x_t
        ↓
generate/update parameters
        ↓
determine step size Δt
        ↓
determine how strongly state decays
        ↓
transform B and C
        ↓
apply state rotation
        ↓
update hidden state
        ↓
produce output y_t
```

The state therefore acts as a compact running memory of the sequence.

A conceptual flow is:

```text
audio position 1
      ↓
state 1
      ↓
audio position 2
      ↓
state 2
      ↓
audio position 3
      ↓
state 3
      ↓
...
```

This is the central reason the module can model long temporal relationships without explicitly comparing every position with every other position as self-attention does.

---

# 45. Mamba-3 Input and Output Shape

Input:

```text
[B, 997, 256]
```

Each Mamba block preserves the sequence shape.

Therefore:

```text
Block 1:
[B, 997, 256]

Block 2:
[B, 997, 256]

Block 3:
[B, 997, 256]

Block 4:
[B, 997, 256]
```

The Mamba stage therefore does not change:

```text
997 = temporal positions
256 = feature dimension
```

Only the representation at each position becomes more contextualized.

---

# 46. Expected Mamba Internal Width

With:

```text
d_model = 256
expand = 2
```

the expanded internal dimension is:

```text
512
```

With:

```text
headdim = 64
```

the number of internal heads is:

```text
512 / 64 = 8
```

So conceptually:

```text
256-D input
      ↓
512-D internal representation
      ↓
8 heads × 64 features
      ↓
SSM processing
      ↓
512-D internal output
      ↓
256-D output projection
```

---

# 47. Mamba-3 Parameter Projections

The official implementation creates an input projection that generates several pieces required by the SSM mixer.

At a high level these include:

```text
z
x
B
C
dt-related values
A-related values
trapezoid-related values
rotation-angle values
```

For the initial SISO configuration:

```text
d_model = 256
d_inner = 512
d_state = 16
nheads = 8
num_rope_angles = 4
```

the official Mamba-3 implementation therefore uses an input projection whose output dimension is determined from these components rather than a single simple `256 → 512` projection.

This is one reason Mamba-3 should not be treated as a generic `Linear → SSM` block.

The model implementation must preserve the individual parameter groups.

---

# 48. Mamba-3 State Variables

A single sequence model has internal state variables that conceptually include:

```text
SSM state
B/K-like previous state contribution
x/V-like previous value
rotation-angle state
```

The exact cached layout depends on SISO vs MIMO implementation.

For the offline training case, the easiest approach is:

```text
process each 5-second chunk as a complete sequence
initialize the state at the start of the chunk
run the sequence
discard the final recurrent state
```

For a later streaming implementation:

```text
initialize state once
process successive chunks
carry state forward
```

Streaming inference is not required for the first FYP implementation.

---

# 49. Important Decision: Reset Mamba State Per Chunk

Because each 5-second chunk is treated as a separate model example, the Mamba state should be reset at the beginning of each chunk.

That means:

```text
chunk 1
    state starts clean

chunk 2
    state starts clean

chunk 3
    state starts clean
```

Do not let training batches accidentally carry recurrent state from one unrelated patient or recording into another.

That would create a serious data-consistency bug.

---

# 50. Padding Handling

The preprocessing document stores:

```text
valid_samples
```

because some 5-second chunks are padded at the end.

The current architecture is causal in its Mamba sequence processing.

Since padding is appended at the end:

```text
[real audio][zero padding]
```

the padded tail cannot influence earlier Mamba positions in a causal forward pass.

However, padded positions can still produce CNN/Sinc outputs near the boundary.

Therefore the final representation should use a validity mask.

The pooling stage must exclude padded temporal positions.

---

# 51. Propagating the Validity Mask

The original mask is:

```text
[B, 80000]
```

where:

```text
True  = real audio
False = padded samples
```

It cannot simply be reused after SincNet and CNN because the temporal resolution has changed.

The current chain is:

```text
80000 samples
    ↓ Sinc stride 10
7975 positions
    ↓ CNN stride 2
3988
    ↓ CNN stride 2
1994
    ↓ CNN stride 2
997
```

Therefore the mask must be downsampled too.

A robust implementation can propagate a floating validity signal through operations that match the corresponding kernel/stride.

Conceptually:

```text
sample mask
    ↓
Sinc receptive-field overlap
    ↓
Sinc position mask
    ↓
CNN block 1 overlap
    ↓
CNN mask
    ↓
CNN block 2 overlap
    ↓
CNN mask
    ↓
CNN block 3 overlap
    ↓
final temporal mask
```

The exact mask threshold can initially be:

```text
valid if at least 50% of the contributing input region is real audio
```

but this is configurable.

The important requirement is that padding information does not disappear.

---

# 52. Why Masking Only at the Final Pooling Stage Is Usually Enough Here

Because the current padding policy is:

```text
end zero-padding
```

and the Mamba sequence is causal, the padded tail occurs after the real audio.

Therefore padded positions do not propagate backward into earlier sequence states.

The main problem is that the model could still include padded tail positions when computing the global representation.

Thus:

```text
Mamba output
      ↓
mask
      ↓
pool only valid positions
```

is a useful baseline.

The mask should also be used for any future attention pooling.

---

# 53. Stage D: Temporal Pooling

After four Mamba blocks:

```text
[B, 997, 256]
```

The model needs one vector to represent the entire 5-second chunk.

The first pooling method should be simple:

```text
masked mean pooling
```

That gives:

```text
[B, 256]
```

---

# 54. Masked Mean Pooling

For each batch item:

```text
sequence:
997 × 256

mask:
997 × 1
```

Only valid positions participate.

Conceptually:

```text
sum(valid features)
-------------------
number of valid positions
```

This produces:

```text
256-dimensional chunk embedding
```

This is the preferred first implementation because it is:

- simple;
- deterministic;
- low parameter;
- easy to debug;
- easy to compare across experiments.

---

# 55. Why Mean Pooling Is a Good Baseline

A complex attention mechanism can learn to assign weights to positions.

That can be useful, but if the model is not working, it becomes difficult to determine whether the problem is:

```text
SincNet
CNN
Mamba
or attention pooling
```

Mean pooling removes this uncertainty.

The initial question becomes:

> Can SincNet + CNN + Mamba-3 produce a useful temporal representation at all?

Only after this works should a more complex pooling mechanism be introduced.

---

# 56. Mean + Standard Deviation Pooling

A candidate later pooling method is:

```text
mean
+
standard deviation
```

Each is:

```text
256-D
```

Concatenation gives:

```text
512-D
```

Therefore, if the final chunk embedding must remain 256-D:

```text
512
 ↓
Linear(512,256)
 ↓
256
```

This dimensionality change must be explicit.

Do not describe mean + standard deviation pooling as a 256-D operation unless the projection is included.

---

# 57. Attention Pooling as a Later Variant

A later candidate is:

```text
Mamba sequence
      ↓
attention score for each position
      ↓
masked softmax
      ↓
weighted sum
      ↓
256-D embedding
```

The purpose is to allow the model to give more importance to informative temporal regions.

This is potentially attractive for lung sounds because a short crackle or wheeze event may be more informative than a long quiet segment.

However:

```text
attention pooling
```

should be treated as a separate experiment.

It is not automatically better than mean pooling.

---

# 58. Chunk-Level Embedding

The output after pooling is:

```text
[B, 256]
```

for a batch.

For one chunk:

```text
256-D vector
```

This is the key intermediate representation of the audio encoder.

It should contain information learned from the entire 5-second audio window.

---

# 59. Optional Chunk-Level Classification Head

For unimodal experiments, attach:

```text
Linear(256, 4)
```

to the chunk embedding.

Output:

```text
[B, 4]
```

These are logits for:

```text
0 = Healthy
1 = COPD
2 = Pneumonia
3 = Others
```

During training:

```text
logits
  ↓
CrossEntropyLoss
```

The final probabilities are obtained with:

```text
softmax(logits, dim=-1)
```

during evaluation.

---

# 60. Important Difference Between Encoder and Classifier

The long-term multimodal FYP system needs:

```text
audio embedding
```

rather than only an audio class prediction.

Therefore the architecture should be structured as:

```text
AudioEncoder
    ↓
256-D audio embedding
```

with the 4-class classifier as an optional head:

```text
AudioEncoder
    ↓
256-D embedding
    ↓
AudioClassifier
    ↓
4 logits
```

This makes the encoder reusable later for:

```text
audio + image + clinical data
```

fusion.

---

# 61. Recording-Level Aggregation

One original recording can produce:

```text
chunk 1
chunk 2
chunk 3
...
```

Each chunk becomes:

```text
256-D
```

Therefore a recording produces:

```text
N_chunks × 256
```

The model needs a second aggregation stage.

The first aggregation baseline should be:

```text
masked mean across chunks
```

giving:

```text
1 × 256
```

for that recording.

---

# 62. Why Recording-Level Aggregation Is Important

A patient-derived diagnosis is not tied to one arbitrary 5-second segment.

For example:

```text
Patient = COPD

Recording:
    chunk 1 = mostly quiet breathing
    chunk 2 = stronger wheeze
    chunk 3 = movement noise
    chunk 4 = clearer breathing
```

Treating each chunk as an equally independent clinical case is misleading.

The encoder should therefore produce useful chunk representations that can later be combined.

---

# 63. Patient / Visit-Level Aggregation

The complete audio branch may have:

```text
multiple chunks
      ↓
multiple recordings
      ↓
multiple channels / chest positions
      ↓
one patient or visit
```

The intended higher-level structure is:

```text
chunk embeddings
      ↓
recording-level aggregation
      ↓
recording embeddings
      ↓
patient / visit aggregation
      ↓
256-D audio embedding
```

This is the representation that can later be sent to multimodal fusion.

---

# 64. Channel Aggregation Requires Care

If a patient has multiple physical chest-location channels:

```text
channel A
channel B
channel C
```

do not assume their signals are interchangeable.

A disease-related sound may be stronger at one location.

The first simple baseline can still aggregate the resulting embeddings, but the metadata must preserve:

```text
channel_id
chest location
recording_id
```

so later experiments can determine whether location-aware aggregation improves performance.

An attention-based aggregator is a natural later candidate for this reason.

---

# 65. Recommended First Aggregation Strategy

For the first end-to-end system:

```text
chunk embeddings
        ↓
masked mean
        ↓
recording embedding
        ↓
mean across recordings/channels
        ↓
patient/visit audio embedding
```

This is deliberately simple.

Later:

```text
masked attention over chunks
```

and/or:

```text
attention over recordings/channels
```

can be added.

---

# 66. Complete Tensor Shape Flow

The following table should be treated as the primary implementation shape reference.

| Stage | Shape |
|---|---|
| Raw input | `[B, 1, 80000]` |
| SincNet | `[B, 80, 7975]` |
| CNN block 1 | `[B, 96, 3988]` |
| CNN block 2 | `[B, 128, 1994]` |
| CNN block 3 | `[B, 192, 997]` |
| Transpose | `[B, 997, 192]` |
| Feature projection | `[B, 997, 256]` |
| Mamba block 1 | `[B, 997, 256]` |
| Mamba block 2 | `[B, 997, 256]` |
| Mamba block 3 | `[B, 997, 256]` |
| Mamba block 4 | `[B, 997, 256]` |
| Masked mean pooling | `[B, 256]` |
| Optional chunk classifier | `[B, 4]` |
| Recording aggregation | `[B_recordings, 256]` conceptually |
| Patient/visit aggregation | `[B_patients, 256]` conceptually |

The numbers must always be generated from the actual layer definitions.

This table is a specification, not a substitute for shape assertions in code.

---

# 67. Full Forward Pass

A clean model-level forward path should look conceptually like:

```python
def forward(self, waveform, sample_mask=None):
    x = self.sinc(waveform)

    x = self.cnn_blocks(x)

    x = x.transpose(1, 2)

    x = self.feature_proj(x)

    x = self.mamba_stack(x)

    x = self.masked_pool(x, sequence_mask)

    return x
```

The actual implementation must separately compute the sequence mask.

The conceptual architecture should remain this simple.

---

# 68. Recommended Module Structure

A clean Python project can be organized as:

```text
src/
│
├── audio/
│   ├── dataset.py
│   ├── sincnet.py
│   ├── cnn_blocks.py
│   ├── mamba3.py
│   ├── pooling.py
│   ├── aggregation.py
│   └── audio_encoder.py
│
├── training/
│   ├── train_audio.py
│   ├── losses.py
│   ├── metrics.py
│   └── evaluation.py
│
└── utils/
    ├── config.py
    ├── seed.py
    └── checkpoint.py
```

The exact structure is flexible.

The important requirement is modularity.

---

# 69. Recommended Class Responsibilities

## `AudioChunkDataset`

Responsible for:

```text
read metadata
load WAV
return waveform
return valid_samples
return labels/IDs
```

It should not contain the SincNet architecture.

## `SincConv1d`

Responsible for:

```text
learnable cutoff frequencies
filter construction
raw waveform convolution
```

## `ResidualConvBlock`

Responsible for:

```text
local feature extraction
channel expansion
temporal downsampling
residual shortcut
```

## `Mamba3Block`

Responsible for:

```text
Mamba-3 sequence processing
state update
gating
output projection
residual connection
```

## `MaskedPooling`

Responsible for:

```text
turn [B,L,256]
into [B,256]
```

while ignoring invalid temporal positions.

## `AudioEncoder`

Responsible for composing:

```text
SincNet
CNN
projection
Mamba
pooling
```

## `AudioClassifier`

Responsible for:

```text
256-D embedding
↓
4 logits
```

---

# 70. Recommended Top-Level Model Class

Conceptually:

```python
class AudioEncoder(nn.Module):
    def __init__(self, config):
        self.sinc = ...
        self.cnn = ...
        self.feature_proj = ...
        self.mamba = ...
        self.pool = ...

    def forward(self, waveform, sample_mask=None):
        ...
        return embedding
```

Then:

```python
class AudioClassifier(nn.Module):
    def __init__(self, encoder):
        self.encoder = encoder
        self.head = nn.Linear(256, 4)

    def forward(self, waveform, sample_mask=None):
        embedding = self.encoder(waveform, sample_mask)
        logits = self.head(embedding)
        return logits, embedding
```

This separation becomes important when integrating the multimodal fusion system later.

---

# 71. Recommended Configuration Object

Do not hard-code every number in separate Python files.

Use one configuration object.

For example:

```yaml
audio:
  sample_rate: 16000
  window_seconds: 5
  input_samples: 80000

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
  activation: leaky_relu
  negative_slope: 0.1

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

training:
  precision: fp32
```

The configuration should be saved with every experiment.

---

# 72. Precision Requirement for the Current Version

The current implementation is:

```text
FP32 weights
+
FP32 activations
+
FP32 state
```

There is no:

```text
INT8
W1.58
ternary weight
QAT
PTQ
STE
```

in the current audio model.

This is intentional.

The first question is:

> Does the proposed architecture work at all in normal floating-point precision?

Only after this is answered should quantization be studied.

---

# 73. Why Quantization Is Deferred

Suppose a final model performs poorly.

Possible causes include:

```text
label problem
chunk problem
normalization problem
SincNet problem
CNN problem
Mamba problem
pooling problem
aggregation problem
quantization problem
```

If quantization is included from the beginning, these causes become difficult to separate.

The cleaner development sequence is:

```text
FP32 preprocessing
      ↓
FP32 model
      ↓
baseline result
      ↓
architecture experiments
      ↓
stable final FP32 model
      ↓
quantization experiments later
```

This gives the quantization stage a trustworthy reference.

---

# 74. Recommended Loss for the First FP32 Baseline

For the four-class classification baseline:

```text
CrossEntropyLoss
```

is the first choice.

Because the class distribution is highly imbalanced, use class weights computed from the **training patients**.

Conceptually:

```python
loss = CrossEntropyLoss(weight=class_weights)
```

The exact class weights must be calculated from the training split only.

Do not compute them using validation or test labels.

---

# 75. Patient-Aware Sampling

Class weighting can be combined with controlled training sampling.

However, avoid naive chunk balancing such as:

```text
equal number of chunks per class
```

without considering how many patients produced those chunks.

A patient with many recordings may otherwise dominate the training set.

A better first strategy is:

```text
class-weighted loss
+
moderate patient-aware sampling if needed
```

This preserves the distinction between:

```text
more chunks
```

and:

```text
more independent patients
```

---

# 76. Training Objective: Two Useful Modes

There are two useful development modes.

## Mode A: Chunk classifier

```text
5-second chunk
   ↓
AudioEncoder
   ↓
256-D
   ↓
classifier
   ↓
4 logits
```

This is the easiest first model to debug.

## Mode B: Recording/patient classifier

```text
several chunks
   ↓
AudioEncoder
   ↓
several 256-D embeddings
   ↓
aggregation
   ↓
classifier
   ↓
4 logits
```

This is more aligned with the patient-derived label concept.

The recommended development path is:

```text
Mode A first
      ↓
verify the encoder
      ↓
Mode B
      ↓
final patient-level evaluation
```

---

# 77. Why Chunk-Level Training Is Not the Final Clinical Interpretation

A chunk is:

```text
5 seconds
```

but the label comes from the patient.

Therefore:

```text
chunk label = patient-derived supervision
```

not:

```text
clinician independently diagnosed this exact 5-second segment
```

Some chunks may contain:

```text
mostly normal breathing
silence
noise
weak disease evidence
```

The model can still learn under weak supervision, but chunk accuracy must not be presented as equivalent to patient-level clinical accuracy.

Final evaluation should aggregate chunks to the patient or visit level.

---

# 78. Recommended Final Evaluation Flow

For one patient:

```text
recording 1
    ↓
chunk embeddings
    ↓
recording embedding

recording 2
    ↓
chunk embeddings
    ↓
recording embedding

recording 3
    ↓
chunk embeddings
    ↓
recording embedding

all recording embeddings
    ↓
patient/visit aggregation
    ↓
patient-level 256-D embedding
    ↓
4-class classifier
    ↓
patient-level prediction
```

The main metrics should therefore be computed at the patient level.

Useful metrics include:

```text
Macro-F1
per-class recall/sensitivity
specificity
AUROC
confusion matrix
```

Accuracy can also be reported, but should not be the only metric.

---

# 79. Recommended Optimization Setup

The first reference training run can start with:

```text
Optimizer:
    AdamW

Learning rate:
    3e-4

Weight decay:
    1e-2

Gradient clipping:
    1.0

Epochs:
    start around 50 to 100

Early stopping:
    validation Macro-F1

Loss:
    weighted CrossEntropyLoss
```

These are starting hyperparameters, not established optimal values for ICBHI lung-sound classification with this exact architecture.

They should be tuned using the validation set.

---

# 80. Batch Size

A starting batch size could be:

```text
8 or 16
```

depending on available training memory.

The raw input itself is:

```text
B × 80,000
```

but intermediate tensors are much larger.

The SincNet output is:

```text
B × 80 × 7,975
```

and the Mamba representation is:

```text
B × 997 × 256
```

plus gradients and optimizer state during training.

Therefore batch size should be measured rather than assumed.

If necessary:

```text
smaller physical batch
+
gradient accumulation
```

can be used.

---

# 81. Reference Training Procedure

A typical training epoch should be:

```text
for batch in train_loader:

    waveform
    valid_samples
    labels
        ↓
    build mask
        ↓
    training-only augmentation
        ↓
    AudioEncoder
        ↓
    256-D embedding
        ↓
    classifier
        ↓
    logits
        ↓
    weighted CrossEntropyLoss
        ↓
    backward()
        ↓
    gradient clipping
        ↓
    optimizer.step()
```

The optimizer should update all FP32 model parameters.

---

# 82. Validation Procedure

During validation:

```text
model.eval()

for batch in validation_loader:

    no random augmentation
        ↓
    AudioEncoder
        ↓
    logits
        ↓
    probabilities
        ↓
    predictions
```

Aggregate results by patient before computing the final metrics.

Keep the validation pipeline deterministic.

---

# 83. Test Procedure

The test set should remain untouched during architecture selection.

Only after the FP32 configuration is frozen:

```text
best validation configuration
        ↓
locked test evaluation
```

The test procedure should use the same:

```text
sample rate
window definition
normalization
model weights
aggregation rule
```

as the final configuration.

---

# 84. Debugging Strategy: Do Not Start With Full Training

Before training on the complete dataset, build tests.

The model should first be able to pass:

```text
one batch
```

with:

```text
no NaN
correct shapes
finite loss
valid gradients
```

Then try:

```text
small subset of data
```

and verify the model can overfit it.

---

# 85. Mandatory Shape Test

A simple test should run:

```text
input:
[2, 1, 80000]
```

and verify:

```text
Sinc:
[2, 80, 7975]

CNN1:
[2, 96, 3988]

CNN2:
[2, 128, 1994]

CNN3:
[2, 192, 997]

projection:
[2, 997, 256]

Mamba:
[2, 997, 256]

pool:
[2, 256]

classifier:
[2, 4]
```

If any of these shapes are unexpected, fix the architecture before training.

---

# 86. Small-Batch Overfit Test

Take a very small training subset, for example:

```text
a handful of patients
```

and train only on those examples.

The model should be capable of reducing the training loss substantially.

The purpose is not to produce a meaningful medical result.

The purpose is to check:

```text
forward pass
backward pass
parameter updates
label flow
```

If the model cannot overfit a tiny subset at all, investigate implementation problems before scaling training.

---

# 87. Gradient Checks

Inspect gradients for:

```text
SincNet cutoff parameters
CNN weights
feature projection
Mamba input projection
Mamba SSM parameters
output projection
classifier
```

The Sinc cutoff parameters are especially important.

A model can appear to train while the Sinc filters barely move.

Track:

```text
initial cutoff values
final cutoff values
```

after a few epochs.

---

# 88. Sinc Filter Visualization

At regular intervals, save a plot showing:

```text
filter index
f_low
f_high
bandwidth
```

or visualize the corresponding frequency responses.

This helps determine whether the learned filter bank is:

```text
diverse
collapsed
too low-frequency
too high-frequency
```

The visualization is useful for understanding the model, even though it does not by itself prove clinical usefulness.

---

# 89. CNN Activation Diagnostics

Record basic statistics after each CNN block:

```text
mean
standard deviation
minimum
maximum
percentage of near-zero values
```

This can reveal:

```text
activation explosion
dead activations
normalization failure
```

Do this during debugging, not necessarily in every final training run.

---

# 90. Mamba Numerical Stability Checks

Monitor:

```text
loss
gradient norm
activation norm
state norm
```

for NaNs and infinities.

Mamba-3 contains recurrent state dynamics, so numerical stability is especially important.

If instability appears:

```text
check learning rate
check parameter initialization
check dt parameterization
check A parameterization
check recurrence implementation
check normalization
```

Do not immediately reduce model size without finding the actual cause.

---

# 91. Mamba State Initialization

For independent 5-second chunks:

```text
initial SSM state = zeros
```

is the simplest first configuration.

This makes every chunk independent at inference start.

Learned initial states can be studied later, but they should not be introduced into the first implementation because they add another parameterized component without a clear necessity.

---

# 92. Mamba `dt` and `A` Parameters

Two important elements of the SSM update are the time-step-related quantity and state dynamics.

The current official Mamba-3 implementation derives:

```text
Δt
```

through a positive transformation such as softplus and uses a constrained negative state-decay term.

The first implementation should preserve these stability properties.

In particular:

```text
Δt > 0
state decay should remain stable
```

The implementation should not treat them as arbitrary unconstrained matrices.

---

# 93. Mamba-3 Rotation Parameters

The Mamba-3 implementation contains data-dependent rotation-angle terms.

With:

```text
d_state = 16
rope_fraction = 0.5
```

the implementation uses:

```text
8
```

state dimensions for the rotary portion.

Because rotations operate in pairs:

```text
8 / 2 = 4
```

rotation angles are required per head in the corresponding reference formulation.

These values are generated from the sequence input and become part of the state update.

The exact tensor organization should follow the chosen implementation.

---

# 94. Mamba-3 Gating

The block contains a separate gate-like branch often represented as:

```text
z
```

The output is gated with a SiLU-type activation.

Conceptually:

```text
SSM output
     ×
SiLU(z)
     ↓
gated output
```

The gate allows the block to control how strongly a feature channel contributes to the output at a given time.

---

# 95. Mamba-3 Skip Parameter

The block also contains a learned skip-like contribution:

```text
D
```

Conceptually:

```text
SSM output
+
direct transformed input contribution
```

This gives the model a path that does not require all information to pass through long state recurrence.

---

# 96. Why the Mamba Stage Is After CNN

Do not feed all:

```text
80,000 raw samples
```

directly into Mamba.

Reasons:

- the sequence is unnecessarily long;
- raw samples contain low-level redundancy;
- the Mamba state would need to process a much larger sequence;
- training and inference would be heavier;
- local acoustic extraction is better handled by SincNet/CNN first.

The intended architecture is:

```text
raw waveform
    ↓
frequency filtering
    ↓
local feature extraction
    ↓
temporal sequence modeling
```

This separates local and longer-range responsibilities.

---

# 97. Why Not Use Mamba Directly on the Raw Waveform?

A direct raw-waveform Mamba would be approximately:

```text
80,000 sequence positions
```

for every 5-second chunk.

That is possible in principle, but it is not the target design.

The proposed model instead compresses to:

```text
997 positions
```

before Mamba.

This gives Mamba a more meaningful unit of processing.

Each sequence position after the CNN represents a learned local acoustic region rather than one raw sample.

---

# 98. Why Not Use a Transformer as the Main Temporal Block?

A Transformer could operate on the same:

```text
997 × 256
```

sequence.

However, the project is specifically investigating a state-space alternative for temporal modeling.

The intended comparison should therefore be:

```text
same SincNet
+
same CNN
+
BiLSTM
```

versus:

```text
same SincNet
+
same CNN
+
Mamba-3
```

and optionally:

```text
same SincNet
+
same CNN
+
Transformer
```

This keeps the comparison fair.

The encoder before the temporal model should remain the same.

---

# 99. Fair Baseline Design

A good experimental matrix is:

```text
Baseline A:
SincNet → CNN → Mean Pool → Classifier

Baseline B:
SincNet → CNN → BiLSTM → Mean Pool → Classifier

Baseline C:
SincNet → CNN → Transformer → Mean Pool → Classifier

Proposed:
SincNet → CNN → Mamba-3 → Mean Pool → Classifier
```

Keep:

```text
dataset split
input window
normalization
class weighting
evaluation
```

constant.

Then the temporal model is the main changing factor.

---

# 100. Later Pooling Ablation

After the baseline works:

```text
Mean
vs
Mean + Std
vs
Attention
```

can be compared.

Do not change Mamba depth at the same time.

---

# 101. Later CNN Ablation

Possible comparison:

```text
CNN downsampling ×8
vs
CNN downsampling ×4
vs
CNN downsampling ×16
```

This tests how much local temporal compression the model can tolerate.

The key question is:

> At what temporal resolution does the model still retain short respiratory events while remaining efficient?

---

# 102. Later SincNet Ablation

Possible comparisons:

```text
Sinc filters = 40
Sinc filters = 80
Sinc filters = 120
```

and:

```text
kernel = 127
kernel = 251
kernel = 401
```

The current:

```text
251 samples
```

is the first choice.

At 16 kHz:

```text
251 / 16000 ≈ 15.7 ms
```

This is a reasonable starting local filter support, but it should not be described as a guaranteed perfect duration for crackles or wheezes.

---

# 103. Important Short-Event Consideration

Respiratory crackles can be short.

Therefore there is a real risk that:

```text
too much temporal smoothing
```

could weaken short transient information.

The architecture avoids a very large initial convolution because:

```text
Sinc kernel = 251 samples
```

which is approximately:

```text
15.7 ms
```

at 16 kHz.

The CNN then progressively compresses the representation.

The model must therefore be validated for whether the full pipeline retains short events.

---

# 104. Recommended Data Visualization Before Training

Before running the full model, inspect:

```text
raw waveform
normalized waveform
Sinc filter responses
CNN output statistics
Mamba output statistics
```

For several classes:

```text
Healthy
COPD
Pneumonia
Others
```

Do not expect obvious disease separation in these plots.

The purpose is to catch:

```text
silent recordings
clipping
wrong labels
bad normalization
wrong sample rate
```

and to understand the input distribution.

---

# 105. Data Loader Test Cases

The dataset loader should be tested with:

## Case 1: Full 5-second chunk

```text
valid_samples = 80000
```

Expected:

```text
no padding
```

## Case 2: Short padded chunk

```text
valid_samples < 80000
```

Expected:

```text
correct padding
correct mask
```

## Case 3: Nearly silent chunk

Expected:

```text
no NaN
no infinite normalization
```

## Case 4: Invalid metadata

Expected:

```text
clear error
```

not silent recovery.

---

# 106. Audio Tensor Data Type

For the current model:

```text
torch.float32
```

should be the standard input type.

The dataset should avoid unnecessary conversion such as:

```text
float64
```

because it doubles memory relative to FP32.

The waveform should be converted once to:

```text
float32
```

before batching.

---

# 107. Contiguous Tensors

After transpose operations:

```python
x = x.transpose(1, 2)
```

the tensor may become non-contiguous.

Some operations handle this correctly, while others may perform less efficiently.

Where necessary:

```python
x = x.contiguous()
```

should be used.

Do not insert `.contiguous()` everywhere without reason.

Use it when the following operation or performance profile requires it.

---

# 108. Device Placement

Training:

```text
waveform
    ↓
CPU batch
    ↓
GPU if available
    ↓
model
```

Deployment:

```text
waveform
    ↓
CPU
    ↓
model
```

The first architecture implementation should work on CPU as well as the training GPU.

The goal is:

```text
same model logic
different device
```

not:

```text
different model for CPU
```

---

# 109. Training Hardware vs Deployment Hardware

Training and deployment have different requirements.

Training may use:

```text
GPU
```

for practical development speed.

Deployment is intended for:

```text
CPU-only
offline
low-cost hardware
```

The model therefore needs to avoid hidden dependencies on GPU-only kernels.

This is one reason the first Mamba-3 implementation should have a pure PyTorch reference path.

Later optimization can be hardware-specific if necessary.

---

# 110. CPU Runtime Benchmark

After the FP32 model is correct, benchmark on the intended target CPU.

Measure:

```text
load time
preprocessing time if included
SincNet time
CNN time
Mamba time
pooling time
aggregation time
total model latency
```

Use:

```text
batch size = 1
```

for deployment-style latency.

Run multiple warm-up iterations before measurement.

Report a stable statistic such as median latency rather than a single noisy timing.

---

# 111. Do Not Infer CPU Speed From Complexity Alone

Mamba-3 is designed around sub-quadratic sequence processing, but theoretical complexity is not a guarantee of lower wall-clock time on every CPU.

Actual latency depends on:

```text
implementation
operator efficiency
memory access
vectorization
kernel availability
sequence length
batch size
```

Therefore:

```text
Mamba is theoretically efficient
```

and:

```text
Mamba is empirically fast on the target CPU
```

are different claims.

Only the second one should be made after benchmarking.

---

# 112. Recommended Memory Measurements

For the final model, measure:

```text
parameter memory
peak activation memory
peak RAM
peak GPU VRAM during training
CPU inference RAM
```

The first FP32 model should establish the reference memory footprint.

Do not mix later quantized memory figures into the FP32 baseline.

---

# 113. Optional Parameter Count Check

The final code should report:

```python
sum(p.numel() for p in model.parameters())
```

at startup.

This avoids relying on hand calculations.

For the current configuration, a rough expectation is a **small few-million-parameter model**, depending on the exact Mamba-3 implementation and whether additional normalization/dropout/projection options are included.

The exact parameter count must come from the implemented model.

Do not claim a fixed number before the code exists.

---

# 114. Checkpointing

A training checkpoint should contain at least:

```text
model_state_dict
optimizer_state_dict
epoch
best_validation_metric
config
random_seed
dataset version
split version
```

The configuration is important.

A model checkpoint without its architecture configuration can become difficult to reproduce later.

---

# 115. Reproducibility

Store:

```text
random seed
PyTorch version
Python version
dataset split file
preprocessing configuration
model configuration
training configuration
best epoch
```

For each experiment, keep a unique experiment ID.

Example:

```text
audio_fp32_mamba3_v01
```

Later:

```text
audio_fp32_mamba3_v02_cnn4x
audio_fp32_mamba3_v03_dstate32
```

This prevents confusion when multiple variants are tested.

---

# 116. Recommended Experiment Log

For every experiment record:

```text
experiment_id
dataset version
split version
sample rate
window size
normalization
Sinc filter count
Sinc kernel
CNN channels
CNN stride
Mamba blocks
d_model
d_state
pooling
batch size
learning rate
loss
best validation Macro-F1
patient-level test result if the model was frozen
notes
```

This makes it possible to know exactly why a configuration changed.

---

# 117. First Implementation Milestones

The audio model should be implemented in this order.

## Milestone 1

Dataset loader:

```text
WAV → [1,80000]
```

with labels and `valid_samples`.

## Milestone 2

SincNet:

```text
[ B,1,80000 ]
→
[ B,80,7975 ]
```

## Milestone 3

CNN:

```text
[ B,80,7975 ]
→
[ B,192,997 ]
```

## Milestone 4

Projection:

```text
[ B,997,192 ]
→
[ B,997,256 ]
```

## Milestone 5

One Mamba-3 block:

```text
[ B,997,256 ]
→
[ B,997,256 ]
```

## Milestone 6

Four-block Mamba stack.

## Milestone 7

Masked pooling:

```text
[ B,997,256 ]
→
[ B,256 ]
```

## Milestone 8

Classifier:

```text
[ B,256 ]
→
[ B,4 ]
```

## Milestone 9

Training.

## Milestone 10

Patient-level aggregation and evaluation.

---

# 118. Recommended Code Validation Order

Before training the entire model:

```text
1. Run SincNet shape test
2. Run CNN shape test
3. Run projection shape test
4. Run one Mamba block shape test
5. Run four Mamba blocks
6. Run pooling
7. Run classifier
8. Run loss
9. Run backward
10. Overfit a tiny subset
11. Train full dataset
```

This isolates errors.

Do not debug the entire training system at once.

---

# 119. Common Shape Bugs

## Bug 1

Passing:

```text
[B,80000,1]
```

into `Conv1d`.

Correct:

```text
[B,1,80000]
```

## Bug 2

Forgetting the CNN-to-Mamba transpose.

Wrong:

```text
[B,192,997]
```

Correct for the sequence model:

```text
[B,997,192]
```

then:

```text
[B,997,256]
```

## Bug 3

Pooling over the feature dimension instead of time.

Correct:

```text
pool dim = sequence dimension
```

not:

```text
feature dimension
```

## Bug 4

Using a mask with shape:

```text
[B,80000]
```

directly against:

```text
[B,997,256]
```

The mask must be converted to the final temporal resolution first.

---

# 120. Common SincNet Bugs

## Bug 1

`f_high <= f_low`

Fix:

Use constrained frequency parameterization.

## Bug 2

Frequency parameters outside Nyquist.

Fix:

Bound against:

```text
sample_rate / 2
```

## Bug 3

Division instability in normalization.

Fix:

Use:

```text
epsilon
```

where required.

## Bug 4

Kernel constructed on CPU while model is on GPU.

Fix:

Ensure the filter kernel follows the input/device/dtype.

## Bug 5

Rebuilding the filter using Python loops for every channel and every example.

Fix:

Vectorize filter construction over the 80 filters.

---

# 121. Common CNN Bugs

## Bug 1

Wrong temporal length due to padding.

Fix:

Write automated output-shape checks.

## Bug 2

Residual dimensions do not match.

Fix:

Use the 1×1 shortcut projection when channels or stride change.

## Bug 3

BatchNorm instability from very small batches.

Fix:

Monitor training and consider GroupNorm as a controlled alternative.

---

# 122. Common Mamba-3 Bugs

## Bug 1

Using a generic Mamba-2 formula and calling it Mamba-3.

Mamba-3 has specific changes:

```text
trapezoidal discretization
complexified / rotary state update
MIMO formulation
architectural refinements
```

The implementation should preserve the relevant Mamba-3 formulation.

## Bug 2

Wrong `d_inner`.

With:

```text
d_model=256
expand=2
```

expect:

```text
512
```

## Bug 3

Wrong head count.

With:

```text
headdim=64
d_inner=512
```

expect:

```text
8 heads
```

## Bug 4

Wrong state size.

Current baseline:

```text
d_state=16
```

## Bug 5

State accidentally carried across unrelated batches.

Fix:

Reset state per independent chunk unless implementing deliberate streaming.

## Bug 6

NaNs in the recurrence.

Fix:

Check:

```text
dt transform
A stability
normalization
learning rate
dtype
```

---

# 123. Common Masking Bugs

## Bug 1

Mask stored but never used.

This defeats the purpose of `valid_samples`.

## Bug 2

Mask shape does not match sequence output.

Fix:

Propagate it through the same downsampling structure.

## Bug 3

All padded positions are treated as valid by pooling.

Fix:

Use boolean/float masked pooling.

## Bug 4

Very short audio creates almost entirely padded input.

Fix:

Use the quality-control statistics from preprocessing and consider a minimum-valid-duration policy later.

---

# 124. Common Label Bugs

The class mapping must remain:

```text
Healthy       → 0
COPD          → 1
Pneumonia     → 2
Others        → 3
```

The original disease name should also remain in metadata.

Do not replace:

```text
original_diagnosis
```

with:

```text
label
```

because later analysis needs both.

---

# 125. Important Dataset-Level Leakage Check

Because the model operates on chunks, one patient can otherwise appear many times.

The following must always remain true:

```text
all chunks from Patient X
        ↓
same split
```

For example:

```text
Patient 101
    recording A
        chunk 1
        chunk 2
    recording B
        chunk 1
        chunk 2

ALL → Train
```

Never allow:

```text
chunk 1 → Train
chunk 2 → Test
```

for the same patient.

---

# 126. Augmentation Rules

Light waveform augmentation can be applied only to training examples.

Candidate operations:

```text
small time shift
low-level additive noise
modest time stretch
```

The augmentation should preserve the medical acoustic structure.

Avoid automatically adding:

```text
large pitch shifts
extreme time warps
heavy synthetic noise
```

because those can change the frequency or temporal structure the model is supposed to learn.

---

# 127. Where Augmentation Happens

The preferred order is:

```text
processed waveform
    ↓
training-only augmentation
    ↓
SincNet
```

Do not augment the already learned SincNet representation in the first implementation.

The raw waveform is the physically meaningful place to apply audio perturbations.

---

# 128. Why Augmentation Should Not Be Saved as New Processed WAVs

The base processed dataset should remain deterministic.

Instead of permanently writing hundreds of augmented WAVs:

```text
original processed chunk
        ↓
random augmentation during training
        ↓
model
```

This keeps the processed dataset small and makes augmentation strength easy to change.

---

# 129. Final Audio Encoder Interface

The encoder should expose a clean interface:

```text
Input:
    waveform [B,1,80000]

Optional:
    valid_samples or sample_mask

Output:
    embedding [B,256]
```

Optional debug output can include:

```text
sinc_output
cnn_output
mamba_output
temporal_mask
```

but the normal forward path should only return what is required.

---

# 130. Recommended Debug Forward Mode

For development, it is useful to support:

```python
return_intermediates=True
```

which can return:

```python
{
    "sinc": ...,
    "cnn": ...,
    "mamba": ...,
    "mask": ...,
    "embedding": ...
}
```

This should be disabled in the final deployment inference path if memory or code simplicity matters.

---

# 131. Suggested `AudioEncoder.forward()` Logic

Conceptually:

```python
def forward(self, waveform, valid_samples=None):

    sample_mask = build_sample_mask(
        valid_samples,
        waveform.size(-1)
    )

    x = self.sinc(waveform)

    sinc_mask = downsample_mask_for_sinc(sample_mask)

    x = self.cnn(x)

    cnn_mask = downsample_mask_for_cnn(sinc_mask)

    x = x.transpose(1, 2).contiguous()

    x = self.feature_proj(x)

    x = self.mamba(x)

    embedding = self.pool(x, cnn_mask)

    return embedding
```

The exact implementation may combine the masks more efficiently.

The core logic should remain understandable.

---

# 132. Recommended `AudioClassifier.forward()` Logic

```python
def forward(self, waveform, valid_samples=None):

    embedding = self.encoder(
        waveform,
        valid_samples
    )

    logits = self.classifier(embedding)

    return logits, embedding
```

This keeps the classifier separate from the reusable encoder.

---

# 133. Patient Aggregator Interface

A second model component can accept:

```text
[N,256]
```

chunk or recording embeddings.

For the first version:

```python
patient_embedding = masked_mean(embeddings, mask)
```

The aggregator should know which embeddings belong to the same patient/recording from metadata, not from the neural network itself.

---

# 134. Why Aggregation Should Be Outside SincNet/CNN/Mamba

SincNet, CNN, and Mamba model the acoustic structure of a single chunk.

Aggregation solves a different problem:

```text
How do multiple observations from the same patient become one representation?
```

Keeping these separate allows:

```text
same encoder
+
different aggregation strategy
```

to be tested.

This is useful for the later multimodal model.

---

# 135. Final Multimodal Compatibility

The expected output is:

```text
audio embedding = 256-D
```

This can later be passed into the larger FYP architecture:

```text
Audio Encoder
    ↓
256-D audio embedding

Image Encoder
    ↓
256-D image embedding

Clinical Encoder
    ↓
256-D clinical embedding
        ↓
availability + reliability
        ↓
reliability-weighted fusion
        ↓
prediction head
```

The audio encoder therefore should not be designed around a final classification-only representation.

Its main reusable output is the 256-D embedding.

---

# 136. Audio Reliability Information

The 256-D embedding itself is not the same thing as:

```text
confidence
```

Later in the multimodal system, a separate reliability mechanism can estimate whether the available audio is trustworthy.

Potential signals include:

```text
recording quality
valid duration
signal statistics
model uncertainty
agreement among chunks
```

However, the first audio encoder implementation should focus on producing the embedding correctly.

Do not force the reliability system into this module before the basic encoder works.

---

# 137. Initial Architecture Summary

The first FP32 implementation is:

```text
Input
[ B, 1, 80000 ]

      ↓

SincNet
80 learnable band-pass filters
kernel 251
stride 10

      ↓

[ B, 80, 7975 ]

      ↓

Residual CNN block 1
80 → 96
k=5
s=2

      ↓

[ B, 96, 3988 ]

      ↓

Residual CNN block 2
96 → 128
k=5
s=2

      ↓

[ B, 128, 1994 ]

      ↓

Residual CNN block 3
128 → 192
k=5
s=2

      ↓

[ B, 192, 997 ]

      ↓

Transpose
[ B, 997, 192 ]

      ↓

Linear projection
192 → 256

      ↓

[ B, 997, 256 ]

      ↓

Mamba-3 × 4
d_model=256
d_state=16
expand=2
headdim=64
heads=8
rank=1 initially

      ↓

[ B, 997, 256 ]

      ↓

masked mean pooling

      ↓

[ B, 256 ]

      ↓

chunk/recording/patient aggregation

      ↓

256-D audio embedding

      ↓

later multimodal fusion
```

---

# 138. What Is Fixed for the First Implementation

The following should be used as the initial baseline:

```text
sample rate:
16 kHz

window:
5 sec

input:
80,000 samples

Sinc filters:
80

Sinc kernel:
251

Sinc stride:
10

CNN channels:
80 → 96 → 128 → 192

CNN kernel:
5

CNN stride:
2 per block

total CNN downsampling:
8

Mamba blocks:
4

Mamba d_model:
256

Mamba d_state:
16

Mamba expansion:
2

Mamba headdim:
64

Mamba heads:
8

Mamba rank:
1 / SISO

Mamba short convolution:
disabled initially

pooling:
masked mean

chunk embedding:
256-D

classifier:
256 → 4

precision:
FP32
```

---

# 139. What Is Not Fixed Permanently

These should remain experiment-controlled:

```text
sample rate
Sinc filter count
Sinc kernel length
Sinc absolute-value operation
CNN depth
CNN channel sizes
CNN downsampling factor
Mamba block count
Mamba state size
Mamba expansion
Mamba head dimension
MIMO rank
pooling method
augmentation strength
learning rate
batch size
loss function variant
```

The architecture is therefore a working baseline, not a claim that every value is optimal.

---

# 140. First Experimental Sequence

Do not begin by changing everything.

Use:

## Experiment A: Front-end sanity test

```text
SincNet → CNN → mean pooling → classifier
```

Goal:

```text
Can the raw waveform front end learn useful information?
```

## Experiment B: Add Mamba-3

```text
SincNet → CNN → Mamba-3 → pooling → classifier
```

Goal:

```text
Does long-range sequence modeling improve the representation?
```

## Experiment C: Temporal-model comparison

```text
SincNet → CNN → BiLSTM
```

versus:

```text
SincNet → CNN → Mamba-3
```

## Experiment D: Pooling comparison

```text
mean
vs
mean+std
vs
attention
```

## Experiment E: Mamba depth

```text
1
2
4
```

blocks.

---

# 141. Preprocessing Ablations Should Remain Separate

Once the architecture is stable, test:

```text
4 kHz
8 kHz
16 kHz

peak normalization
RMS normalization

blind 5-sec windows
annotation-aware 5-sec windows

different overlap policies
```

The patient-level split must remain identical across comparisons.

---

# 142. Important Attribution Rule

Suppose an experiment improves Macro-F1.

Do not conclude:

> The Mamba-3 block improved performance.

if the experiment changed:

```text
Mamba depth
+
normalization
+
window selection
+
learning rate
```

at the same time.

A fair attribution requires one major factor to change at a time.

---

# 143. Ablation Table Structure

Maintain a table like:

| Experiment | Main change | Validation Macro-F1 | Notes |
|---|---|---:|---|
| A | Sinc + CNN | ... | baseline |
| B | + Mamba-3 | ... | temporal model |
| C | BiLSTM instead of Mamba | ... | comparison |
| D | attention pooling | ... | pooling effect |
| E | d_state 32 | ... | state-size effect |

This becomes the core experimental record.

---

# 144. What the Model Should Be Able to Explain Internally

The architecture has several inspectable components:

```text
SincNet:
    learned frequency bands

CNN:
    local feature maps

Mamba:
    temporal contextualization

Pooling:
    temporal summarization

Aggregation:
    multiple observations → one audio representation
```

This provides useful interpretability opportunities without requiring a large explainability framework.

The model can at least expose:

```text
learned filter ranges
important temporal regions
chunk-level predictions
agreement/disagreement between chunks
```

---

# 145. Chunk Agreement as a Later Diagnostic

Suppose one patient has:

```text
chunk predictions:

COPD       0.90
COPD       0.87
Normal     0.55
COPD       0.92
```

while another patient has:

```text
COPD       0.26
Pneumonia  0.25
Normal     0.24
Others     0.25
```

The second patient has low-confidence, inconsistent evidence.

The later multimodal reliability layer could use this type of information.

However, this should remain outside the core encoder until the embedding pipeline is stable.

---

# 146. Recommended Unit Tests

At minimum:

```text
test_sinc_output_shape
test_sinc_cutoff_constraints
test_cnn_shapes
test_mamba_shape
test_mask_shape
test_masked_pooling
test_encoder_output_dimension
test_classifier_output_dimension
test_no_nan_forward
test_backward_pass
test_state_reset
```

These tests can save substantial debugging time later.

---

# 147. Recommended Assertions in the Model

Useful checks during development include:

```python
assert waveform.ndim == 3
assert waveform.shape[1] == 1
assert waveform.shape[2] == 80000
```

after Sinc:

```python
assert x.shape[1] == 80
assert x.shape[2] == 7975
```

after CNN:

```python
assert x.shape[1] == 192
assert x.shape[2] == 997
```

after projection:

```python
assert x.shape[-1] == 256
```

before pooling:

```python
assert x.shape[1] == 997
```

These can be disabled or reduced in the final optimized implementation.

---

# 148. Recommended Experiment Artifacts

Every completed experiment should save:

```text
best_model.pt
config.yaml
training_log.csv
validation_metrics.json
test_metrics.json if test was performed
confusion_matrix.png
Sinc filter visualization
README / experiment notes
```

This avoids losing the reasoning behind a result.

---

# 149. Deployment Inference Flow

At deployment, the audio path is:

```text
lung audio recording
        ↓
same preprocessing contract
        ↓
5-second chunk(s)
        ↓
waveform tensor
[B,1,80000]
        ↓
SincNet
        ↓
CNN
        ↓
Mamba-3
        ↓
masked pooling
        ↓
256-D chunk embeddings
        ↓
aggregation
        ↓
256-D audio embedding
        ↓
later multimodal fusion
```

The same trained FP32 weights are used.

There should not be a separate architecture hidden inside the deployment code.

---

# 150. Streaming Consideration

The first implementation does **not** need live streaming.

It should process:

```text
one fixed 5-second chunk
```

at a time.

Streaming can later be implemented by:

```text
chunk 1
    ↓
state
chunk 2
    ↓
same carried state
chunk 3
    ↓
...
```

but that requires careful recurrent-state management and boundary handling.

Do not add this complexity before the fixed-window model works.

---

# 151. Audio Pipeline in One Complete Diagram

```text
                          PROCESSED DATA
                               │
                               ▼
                    metadata + processed WAV
                               │
                               ▼
                     AudioChunkDataset
                               │
                               ▼
                  waveform [B,1,80000]
                               │
                               ▼
              training-only augmentation
                               │
                               ▼
                 ┌──────────────────────┐
                 │       SincNet        │
                 │ 80 learnable filters │
                 │ kernel 251           │
                 │ stride 10            │
                 └──────────────────────┘
                               │
                               ▼
                    [B,80,7975]
                               │
                               ▼
                 ┌──────────────────────┐
                 │ Residual CNN Block 1 │
                 │ 80 → 96, stride 2   │
                 └──────────────────────┘
                               │
                               ▼
                    [B,96,3988]
                               │
                               ▼
                 ┌──────────────────────┐
                 │ Residual CNN Block 2 │
                 │ 96 → 128, stride 2  │
                 └──────────────────────┘
                               │
                               ▼
                   [B,128,1994]
                               │
                               ▼
                 ┌──────────────────────┐
                 │ Residual CNN Block 3 │
                 │ 128 → 192, stride 2 │
                 └──────────────────────┘
                               │
                               ▼
                   [B,192,997]
                               │
                               ▼
                     transpose to
                    [B,997,192]
                               │
                               ▼
                    Linear 192 → 256
                               │
                               ▼
                    [B,997,256]
                               │
                               ▼
              ┌─────────────────────────┐
              │ Mamba-3 Block 1         │
              │ Mamba-3 Block 2         │
              │ Mamba-3 Block 3         │
              │ Mamba-3 Block 4         │
              └─────────────────────────┘
                               │
                               ▼
                    [B,997,256]
                               │
                               ▼
                     temporal mask
                               │
                               ▼
                    masked mean pool
                               │
                               ▼
                       [B,256]
                               │
                               ▼
                   chunk aggregation
                               │
                               ▼
                  recording / patient
                    audio embedding
                               │
                               ▼
                         [256-D]
                               │
                               ▼
                    later multimodal
                           fusion
```

---

# 152. Implementation Checklist

Before declaring the audio encoder implemented, verify all of the following.

## Input

```text
[batch, 1, 80000]
float32
```

## SincNet

```text
80 filters
251 kernel
stride 10
valid cutoff frequencies
expected output ≈ 7975
```

## CNN

```text
80 → 96 → 128 → 192
stride 2 each block
residual shortcuts
expected length 7975 → 3988 → 1994 → 997
```

## Projection

```text
192 → 256
```

## Mamba-3

```text
4 blocks
d_model 256
d_state 16
expand 2
headdim 64
8 heads
SISO rank 1
FP32
```

## Pooling

```text
padding-aware
output 256-D
```

## Classifier

```text
256 → 4
```

## Training

```text
weighted cross entropy
patient-level split
validation monitoring
patient-level evaluation
```

## Debugging

```text
no NaN
no shape mismatch
gradients present
small subset can overfit
```

---

# 153. Recommended First Implementation Configuration

The complete initial configuration is:

```text
DATA
-----
dataset                = ICBHI 2017
classes                = 4
sample_rate             = 16000
window_seconds          = 5
input_samples           = 80000
input_channels          = 1
split                   = patient-level Train/Validation/Test


SINCNET
-------
filters                 = 80
kernel                  = 251
stride                  = 10
padding                 = 0
cutoff_parameters       = 2 per filter
cutoff_init             = Mel-based
post_filter             = abs
normalization           = BatchNorm1d


CNN
---
type                    = residual 1D-CNN
channels                = 80 → 96 → 128 → 192
kernel                  = 5
stride                  = 2 per block
padding                 = 2
shortcut                = 1x1 projection
activation              = LeakyReLU
negative_slope          = 0.1
normalization           = BatchNorm1d
total temporal stride   = 8


PROJECTION
----------
192 → 256


MAMBA-3
-------
blocks                  = 4
d_model                 = 256
d_state                 = 16
expand                  = 2
headdim                 = 64
heads                   = 8
mimo_rank               = 1
rope_fraction           = 0.5
short_conv              = false
precision               = FP32


POOLING
-------
method                  = masked_mean
chunk_embedding         = 256-D


CLASSIFIER
----------
input                   = 256
output                  = 4
loss                    = weighted CrossEntropyLoss


CURRENTLY EXCLUDED
------------------
INT8                    = no
W1.58A8                 = no
QAT                     = no
PTQ                     = no
STE                     = no
MIMO optimization      = no initially
streaming state         = no initially
```

---

# 154. Final Development Philosophy

The model should be developed as a sequence of verified components.

The correct order is:

```text
processed waveform
      ↓
dataset loader verified
      ↓
SincNet verified
      ↓
CNN verified
      ↓
projection verified
      ↓
Mamba-3 verified
      ↓
pooling verified
      ↓
classifier verified
      ↓
small-data overfit test
      ↓
full FP32 training
      ↓
patient-level evaluation
      ↓
architecture ablations
      ↓
CPU benchmark
      ↓
final FP32 reference model
      ↓
later quantization research
```

The most important principle is:

> **Do not optimize or quantize an architecture that has not first been shown to work correctly in FP32.**

---

# 155. What Counts as a Successful First Implementation

The first implementation is successful when:

```text
1. Every processed chunk can be loaded correctly.

2. The tensor shapes match the planned architecture.

3. SincNet learns valid frequency boundaries.

4. The CNN produces the intended compressed sequence.

5. Mamba-3 runs stably in FP32.

6. Padded regions are excluded appropriately from pooling.

7. The model can overfit a small subset.

8. Full training produces stable validation results.

9. Predictions can be aggregated to patient/visit level.

10. The final 256-D audio embedding can be exported for later multimodal fusion.
```

A good accuracy number is not the first requirement.

Correctness is.

---

# 156. How This Document Should Evolve

This architecture is a working implementation specification.

It can change.

For example, validation may show:

```text
8 kHz works nearly as well as 16 kHz
```

or:

```text
mean pooling is better than attention
```

or:

```text
d_state = 8 is enough
```

or:

```text
the CNN downsamples too aggressively
```

or:

```text
SincNet with 80 filters is unnecessary
```

These are valid research findings.

When such a result occurs, update the configuration and record:

```text
previous setting
new setting
reason
validation evidence
experiment ID
```

Do not silently replace the architecture.

---

# 157. Final Reference Architecture

The current official working architecture for implementation is:

```text
ICBHI processed 5-sec lung audio
             │
             ▼
       [B, 1, 80000]
             │
             ▼
      SincNet, 80 filters
      kernel 251, stride 10
             │
             ▼
       [B, 80, 7975]
             │
             ▼
        Residual CNN
       80 → 96, stride 2
             │
             ▼
       [B, 96, 3988]
             │
             ▼
        Residual CNN
       96 → 128, stride 2
             │
             ▼
       [B, 128, 1994]
             │
             ▼
        Residual CNN
      128 → 192, stride 2
             │
             ▼
       [B, 192, 997]
             │
             ▼
       transpose + projection
        192 → 256
             │
             ▼
       [B, 997, 256]
             │
             ▼
       Mamba-3 × 4
       d_model = 256
       d_state = 16
       expand = 2
       headdim = 64
       heads = 8
       SISO rank = 1
             │
             ▼
       [B, 997, 256]
             │
             ▼
       masked mean pooling
             │
             ▼
          [B, 256]
             │
             ▼
    chunk / recording aggregation
             │
             ▼
       256-D audio embedding
             │
             ▼
        later multimodal fusion
```

---

# 158. Key References

## SincNet

Ravanelli, M., and Bengio, Y.  
**Speaker Recognition from Raw Waveform with SincNet.**  
Interspeech / arXiv, 2018.

Reference:
https://arxiv.org/abs/1808.00158

Official implementation:
https://github.com/mravanelli/SincNet

The original SincNet architecture uses a parameterized sinc convolution for the first layer and learns low/high cutoff frequencies rather than independently learning all filter coefficients.

---

## Mamba-3

Lahoti, A., Li, K. Y., Chen, B., Wang, C., Bick, A., Kolter, J. Z., Dao, T., and Gu, A.  
**Mamba-3: Improved Sequence Modeling using State Space Principles.**  
ICLR 2026.

Paper:
https://arxiv.org/abs/2603.15569

Official repository:
https://github.com/state-spaces/mamba

The Mamba-3 work introduces the trapezoidal SSM discretization, complexified/rotary state updates, and the MIMO formulation, along with architectural refinements.

The current official implementation also contains optimized components rather than being a pure dependency-free CPU implementation. The first FYP implementation therefore uses a small FP32 SISO reference implementation, with optimized kernels treated as a later engineering stage.

---

# 159. Final One-Line Description

The complete first-version audio encoder is:

> **16-kHz 5-second raw lung waveform → SincNet frequency filtering → residual 1D-CNN local feature extraction and ×8 temporal compression → 192-to-256 feature projection → four FP32 SISO Mamba-3 blocks for temporal modeling → padding-aware mean pooling → 256-D chunk embedding → recording/patient aggregation → 256-D audio embedding for later multimodal fusion.**

---

# 160. Final Important Boundary

This document intentionally stops before quantization research.

The current audio model is:

```text
FP32 only
```

The later research stage may evaluate:

```text
FP32
   ↓
INT8
   ↓
W1.58A8 / ternary-weight experiments
```

but those experiments must use the stable FP32 model defined here as the reference.

**Do not change the FP32 architecture because of quantization constraints yet.**
