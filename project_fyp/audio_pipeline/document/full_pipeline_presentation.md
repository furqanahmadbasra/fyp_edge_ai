# Full Audio Pipeline and Architectural Choices

This document summarizes the final end-to-end audio processing pipeline and explains why specific architectural choices were made, providing a clear script for the defense presentation.

## 1. Why Not Use Mamba Directly on Raw Audio?
- **The Problem:** If fed directly to Mamba, the model would have to process a massive 80,000-step sequence per recording. It would also have to learn basic frequency extraction and local patterns entirely from scratch.
- **The Solution:** We use SincNet and a 1D CNN as feature extractors *before* Mamba. This compresses the sequence length down from 80,000 to ~997 steps (an 80x reduction) while providing Mamba with highly informative, pre-extracted lung sound patterns.

## 2. Why Not Use an RNN?
- An RNN does not automatically compress sequence lengths; it would output a hidden vector for every single input position (e.g., 7,975 vectors). 
- Using a 1D CNN is better because it specifically acts to extract *local sound patterns* while aggressively reducing the sequence length via stride, leaving Mamba to handle the *long-range sequence modeling*.

## 3. The Complete Audio Pipeline
Here is the step-by-step transformation of the data:

1. **Raw Audio (`[Batch, 1, 80000]`):** A 5-second mono recording at 16 kHz.
2. **SincNet (`[Batch, 80, 7975]`):** Applies 80 learnable filters to extract frequency information over time.
3. **1D CNN (`[Batch, 192, 997]`):** Looks at nearby time steps to learn local lung-sound patterns. Increases features to 192 and reduces the time steps to ~997.
4. **Mamba-3 (`[Batch, 997, 256]`):** Maps to a 256-dimension space. Models the long-range temporal relationships across the 997 sequence steps.
5. **Pooling (`[Batch, 256]`):** Combines the 997 steps into a single 256-dimensional vector. This is the final audio embedding used for classification.

## 4. What to Say in the Presentation (The Script)

**The Short Version to Remember:**
- **Raw audio**
- **SincNet:** What frequencies are present?
- **CNN:** What local sound patterns are present?
- **Mamba:** How do those patterns relate across time?
- **Pooling:** One 256-D representation for the whole recording.

**The Full Script for Defense:**
*"We first take a 5-second, 16 kHz mono stethoscope recording, which gives us 80,000 raw samples. SincNet then learns 80 frequency bands using learnable lower and upper cutoff frequencies, producing a frequency-response representation of about 80 by 7,975. Next, a 1D CNN looks at nearby time positions to learn local lung-sound patterns, increasing features to 192 and reducing the sequence length to about 997 positions. We then use Mamba-3 to model longer-range relationships across these 997 positions. Finally, we pool the sequence into a single 256-dimensional audio embedding, which is used for classification."*
