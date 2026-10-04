# Detailed Architecture of the Ternary-Diagnostic Audio Pipeline

This document provides the complete, unsummarized, and highly detailed architectural breakdown of the audio processing pipeline. It includes exact tensor dimensions, text-based visual concepts, and the complete theoretical reasoning behind every design choice.

---

## 1. The Input Format

When we record one 5-second mono lung sound at a 16 kHz sampling rate, we get:
`16,000 Hz × 5 seconds = 80,000 samples`

At first, the raw waveform looks like a standard array of amplitude values:
`[0.02, 0.05, 0.08, 0.03, -0.04, -0.07, ...]`

In PyTorch, this is represented as a tensor. For a single recording, it is `[1, 80000]`, where `1` represents the single mono audio channel, and `80,000` represents the amplitude samples over time.

When processing multiple recordings together during training or batched inference, a batch dimension is added. For example, if we process 16 recordings at once, the input tensor is exactly:
**`[16, 1, 80000]`**

---

## 2. SincNet: Frequency Information Extraction

### What SincNet Receives and Does
SincNet receives the raw waveform values. It does not see labels like "pneumonia"—its sole job is to extract useful frequency information from the complex waveform.

Normal convolutions learn thousands of completely independent numbers for every filter. SincNet, instead, builds its filters using a sinc-function band-pass filter, where the most important learned parameters are simply the lower and upper cutoff frequencies. 

Conceptually:
```text
Raw waveform
     ↓
 ┌─────────┐
 │ Filter 1│ → frequency range 1
 ├─────────┤
 │ Filter 2│ → frequency range 2
 ├─────────┤
 │ Filter 3│ → frequency range 3
 ├─────────┤
 │   ...   │
 ├─────────┤
 │Filter 80│ → frequency range 80
 └─────────┘
```
Each filter asks: *"How much of this particular frequency range is present in the sound at each point in time?"*

### A Real Simple Example (The Wheeze)
Suppose a lung recording contains a wheeze, which has energy concentrated in specific frequency regions (e.g., around 300 Hz, 700 Hz, 1200 Hz).
SincNet has 80 different learned filters. For example:
- Filter 1 → 50–150 Hz
- Filter 2 → 150–300 Hz
- Filter 3 → 300–500 Hz
- Filter 4 → 500–800 Hz
- Filter 20 → 1000–1400 Hz

*(Note: These exact numbers are illustrations; the actual optimal bands are discovered by the network during training).*

A filter whose frequency range matches an important part of the lung sound will produce a stronger response. Thus, SincNet effectively converts one complicated raw waveform into 80 different frequency-focused versions of that waveform.

### Convolution Mechanics
The proposed SincNet filter kernel size is **251 samples**. At 16 kHz, 251 samples correspond to roughly **15.7 ms** of audio. So the filter examines a very small portion of the waveform at a time.
The stride is **10 samples**, meaning the filter moves forward 10 samples at a time.

Conceptually:
```text
Raw waveform
[xxxxxxxxxxxxxxxxxxxxxxxxx]   ← filter looks here
          ↓ move 10
          [xxxxxxxxxxxxxxxxxxxxxxxxx]
                    ↓ move 10
                    [xxxxxxxxxxxxxxxxxxxxxxxxx]
```

### The SincNet Output
Starting with `[16, 1, 80000]`, using 80 filters, a kernel size of 251, and a stride of 10, the convolution produces exactly 7,975 time positions.
The output shape becomes: **`[16, 80, 7975]`**

Instead of asking, *"What is the raw amplitude at sample 32,481?"* the data now represents: *"How strongly is frequency-band pattern 17 appearing around this point in time?"*

### Post-Processing Block
Inside the SincNet block, the filter outputs are refined:
1. **Absolute Value:** The raw filter response can be positive or negative. Taking the absolute value focuses the network purely on how *strong* the response is, ignoring its sign.
2. **Pooling / Low-pass:** This smooths the representation and removes unnecessary, very fast variations.
3. **Batch Normalization:** Keeps the feature values in a manageable range to stabilize training.
4. **LeakyReLU:** Adds a non-linear transformation so the network can learn more complex relationships.

### Deep Dive: Why exactly 80 Filters?
80 filters is a design choice (a hyperparameter), not a mathematically required number. It is chosen because it gives a reasonable balance:
- **Too few (e.g., 20 or 40):** Frequency information becomes too coarse. Different lung-sound frequencies may get mixed together in the same filter.
- **Too many (e.g., 120 or 160):** Provides finer frequency resolution, but wastes computation and creates unnecessarily large intermediate representations.
- **80:** Provides enough frequency resolution while keeping the model entirely lightweight for edge inference.

*Crucial Defense Point:* 80 is not chosen because the audio has 80 natural frequency ranges. The model dynamically *learns* the 80 most useful diagnostic frequency bands during training.

---

## 3. The 1D-CNN: Local Pattern Extraction

The CNN takes the `[16, 80, 7975]` output from SincNet. 
The CNN uses small filters that move along the time dimension, looking at a small group of nearby time positions. It learns patterns such as: *"This combination of frequency responses occurring close together looks like a useful lung-sound pattern."* 

The CNN creates new, higher-level acoustic features from the raw SincNet frequencies.

### CNN Architecture and Output
The CNN contains three blocks that expand the feature channels and compress the time length via stride:
- **Block 1:** Channels increase 80 → 96 (Shorter time length)
- **Block 2:** Channels increase 96 → 128 (Shorter time length)
- **Block 3:** Channels increase 128 → 192 (Much shorter time length)

Across these three blocks, a total stride of 8 is used. This reduces the time positions from 7,975 down to approximately 997.
The final CNN output is: **`[16, 192, 997]`**
- 16 = recordings
- 192 = learned higher-level audio features (local sound patterns)
- 997 = remaining time positions

### Deep Dive: Why a CNN and not an RNN?
If we used an RNN directly after SincNet, it would process position 1 and produce a hidden vector, then position 2 and produce a hidden vector, all the way to position 7,975. Unless we manually add pooling or downsampling (e.g., artificially keeping only every 4th vector), the RNN produces 7,975 hidden vectors. **An RNN does not automatically become compact.**
The 1D CNN is deliberately used because its architectural job is to extract local sound patterns *while* explicitly reducing the sequence length via stride, perfectly preparing the data for the next sequence-modeling stage.

---

## 4. Mamba-3: Long-Range Sequence Modeling

The CNN output is mapped to the Mamba dimension (192 → 256 channels).
Mamba receives: **`[16, 997, 256]`**

Mamba processes this sequence and carries useful information from earlier positions while processing later positions. Its exact job is to learn longer-range temporal relationships across the entire recording.

### Deep Dive: Why not use Mamba directly on raw audio?
Mamba *can* be used directly on the `[16, 1, 80000]` raw audio. It is a valid design. However, if we do that, Mamba would have to process a massive 80,000 time steps per recording. It would have to discover the basic frequency structures and local sound patterns entirely by itself. 

By using SincNet + 1D CNN first, we hand Mamba a sequence of only ~997 positions instead of 80,000 (about an 80× reduction in sequence length). Each part has a clear, isolated job:
- **SincNet:** explicitly learns frequency ranges.
- **1D CNN:** explicitly learns short/local patterns and shrinks the sequence.
- **Mamba:** explicitly learns long-range relationships across those high-level patterns.

### Deep Dive: Transformer vs. Mamba
- **Transformer:** Main operation is Self-Attention. It handles sequences by directly comparing every position to every other position. This direct access means its sequence processing cost scales quadratically **~O(T²)**.
- **Mamba:** Main operation is State-Space Sequence Processing. It maintains and continuously updates a learned state as it moves forward. The long-range information is passed through this state, meaning its computational cost scales linearly **~O(T)**. 
- *The Research Question:* Can a relatively small Mamba-based encoder retain enough information from lung-sound sequences to give good diagnostic accuracy while using much less computation and storage than a Transformer?

### Deep Dive: Low Parameters vs. High Accuracy
A low number of parameters does not automatically mean low accuracy. Accuracy depends heavily on what the model learns and how it is structured. A model can be small and highly accurate when:
1. The task has a limited number of classes (Normal, Pneumonia, COPD).
2. The input features are already informative (thanks to SincNet and CNN).
3. The architecture has a highly optimized structure for the exact task.
4. The model is trained properly.
Because the earlier layers in this pipeline already convert the raw 80,000 samples into a highly useful, compact representation, Mamba does not need millions of parameters to make sense of the data.

---

## 5. Global Pooling

We have 997 feature vectors (each 256-dimensional) for each recording. 
We combine them into a single 256-dimensional vector per recording.
The final output is: **`[16, 256]`**

This is the final audio embedding. It compactly represents all the important diagnostic information from the entire 5-second lung-sound recording, ready for classification or multimodal fusion.

---

## 6. Critical Clarifications for the Defense

### Parameter Count vs. Model Storage
Parameter count and model storage are two fundamentally different things. For example, 1 million standard FP32 parameters require approximately 4 MB of storage. 
Using the **1.58-bit ternary quantization approach** heavily reduces the *weight storage size* on disk (allowing the model to fit in 3.4 MB), but it does **not** magically reduce the *number of parameters* in the network. 

### The Complete Pipeline Summary Script
To easily explain the entire pipeline in the defense, state the following:

> "First, we take a 5-second, 16 kHz mono stethoscope recording, which gives us 80,000 raw samples. SincNet then learns 80 frequency bands using learnable lower and upper cutoff frequencies. It slides a 251-sample window across the audio and produces 80 frequency-response values at each time position, giving us a representation of about 80 by 7,975.
> 
> Next, a 1D CNN looks at nearby time positions and learns local lung-sound patterns. It increases the feature channels from 80 to 192 and reduces the sequence length to about 997 positions.
> 
> We then use Mamba-3 to model longer-range relationships across these 997 positions. Finally, we pool the sequence into a single 256-dimensional audio embedding, which is then used for classification or multimodal fusion."
