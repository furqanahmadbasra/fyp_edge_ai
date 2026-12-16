# Model Design Rationale: Filter Count and Mamba vs. Transformer

This document outlines the rationale behind specific design choices in the pipeline, specifically why 80 filters were chosen for SincNet, and why a small Mamba-based model can be both efficient and highly accurate compared to larger Transformers.

## 1. Why 80 Filters in SincNet?
- **Trade-off:** 80 filters is a design choice (a hyperparameter), balancing frequency resolution against computational cost. 
- **Too Few (e.g., 20 or 40):** The frequency representation becomes too coarse, causing distinct lung sounds to blend together.
- **Too Many (e.g., 120 or 160):** Provides finer resolution but wastes computation and inflates intermediate data sizes.
- **Learned Bands:** The 80 bands are not natural divisions in the audio; the network specifically *learns* the 80 most useful frequency ranges during training.

## 2. Accuracy in Low-Parameter Models
A model with a low number of parameters can still achieve high accuracy. Accuracy is driven by *what* the model learns and *how* it's structured, not just size. 
- **Efficient Pipeline:** Because SincNet and the CNN compress the raw 80,000 samples into highly informative, compact feature patterns, the Mamba model doesn't need millions of parameters to make sense of the data.
- **Conditions for Success:** Small models thrive when the task has a limited number of classes (Normal, Pneumonia, COPD), the input features are already highly informative, and the architecture fits the problem well.

## 3. Transformer vs. Mamba
- **Transformer:** Relies on self-attention, meaning it directly compares every sequence position to every other position. This makes its computational cost scale quadratically **~O(T²)**.
- **Mamba:** Uses state-space sequence processing. Instead of looking back at all past data simultaneously, it maintains and continuously updates a learned "state" as it moves forward. This drops the computational cost to scale linearly **~O(T)**.
- **The Core Research Question:** Can a lightweight Mamba encoder extract enough diagnostic information from lung-sound sequences to maintain high accuracy, while heavily minimizing compute and storage?

## 4. Parameter Count vs. Model Storage (1.58-bit Quantization)
It is crucial to distinguish between the *number* of parameters and the *storage size* of the model.
- 1 million standard parameters (FP32) take up about 4 MB.
- The **1.58-bit ternary approach** does not reduce the actual number of parameters; instead, it drastically shrinks the *amount of memory (storage)* each parameter takes. This is how the model achieves its extremely lightweight footprint while preserving its capacity to learn.
