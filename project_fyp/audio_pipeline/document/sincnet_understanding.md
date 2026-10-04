# SincNet Audio Processing Pipeline

This document summarizes the pipeline for processing raw lung sound recordings using SincNet, prior to classification.

## 1. Input Format
- **Raw Data:** A 5-second mono lung sound recorded at 16 kHz yields 80,000 raw samples.
- **Tensor Representation:** This data is fed into the network as a 1D tensor with the shape `[Batch, 1, 80000]` (where 1 represents the single mono audio channel).

## 2. SincNet Core Operation
Instead of standard convolutions that learn thousands of independent weights, SincNet applies **80 learnable sinc-based band-pass filters**. 
- Each filter focuses on a specific frequency band (e.g., 50–150 Hz, 150–300 Hz).
- The filters are applied across the waveform to determine how strongly a specific frequency range is present at any given point in time.
- **Filter Specifications:** The filter size is 251 samples (~15.7 ms) with a stride of 10 samples.

## 3. Post-Processing Block
After the sinc filters are applied, the signal passes through several operations to refine the features:
1. **Absolute Value:** Focuses on the magnitude (strength) of the filter response rather than the sign.
2. **Pooling / Low-pass:** Smooths the signal and removes unnecessarily fast variations.
3. **Batch Normalization:** Stabilizes the feature values for better training.
4. **LeakyReLU:** Introduces non-linearity to allow the network to learn complex relationships.

## 4. Output to 1D-CNN
- **Output Shape:** After SincNet processing, the tensor shape becomes approximately `[Batch, 80, 7975]`. 
- **Meaning:** The single raw waveform has been transformed into 80 separate frequency-focused sequences over 7,975 time steps.
- **Next Steps:** SincNet does *not* make a diagnosis. It simply acts as an intelligent feature extractor. The `[B, 80, 7975]` tensor is subsequently passed to a **1D-CNN** which analyzes these learned acoustic features to make the final classification.

## Summary (The "Elevator Pitch")
*"SincNet takes the raw lung waveform and converts it into multiple learned frequency-based representations while preserving the temporal structure of the sound."*
