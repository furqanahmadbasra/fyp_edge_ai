# Towards the Development of the Clinical Decision Support System for the Identification of Respiration Diseases via Lung Sound Classification Using 1D-CNN

This document summarizes the exact data preprocessing pipeline, the AI model, and the relevance of this paper to our FYP.

## 1. Complete Preprocessing Pipeline & Reasons

**Overall Flow:** ICBHI 2017 recordings → 4 kHz Resampling → Respiratory Cycle Extraction → 2.7s Standardization → Short Segmentation → Spectrogram Validation → Remove Invalid Segments → SMOTE → 1D-CNN

Here is the step-by-step breakdown of what they did to the data and why:

### Step 1: Start with the ICBHI Recordings
* **What:** The dataset contains 920 lung-sound recordings from 128 participants (6,898 annotated respiratory cycles). The original recordings vary in sampling rate from 4 kHz to 44.1 kHz.
* **Format:** Raw 1D audio waveform.

### Step 2: Resample everything to 4 kHz
* **What:** Convert all audio recordings to exactly 4,000 samples per second.
* **Reason:** The authors considered the useful respiratory-sound frequency range to be below 2 kHz. Due to the Nyquist theorem, a 4 kHz sampling rate is enough to capture this intended signal range while ensuring every recording has a mathematically consistent sampling rate.

### Step 3: Separate into Respiratory Cycles
* **What:** Use the dataset's `.txt` annotations to divide the continuous audio recordings into individual breathing cycles (one inhale + one exhale).
* **Reason:** Instead of feeding the neural network an entire long recording containing multiple overlapping breaths, breaking it down allows the network to process distinct, individual breathing cycles.

### Step 4: Make Cycle Lengths Consistent (Truncation)
* **What:** The cycles range from 0.2 s to 16 s (mean 2.7 s). They use 2.7 seconds as a consistent maximum duration. If a cycle is longer than 2.7 seconds, they truncate it (keep only the first 2.7 seconds).
* **Reason:** To reduce large variations in input length and make the respiratory-cycle arrays mathematically consistent for the neural network. (A 2.7-second waveform at 4 kHz equals 10,800 samples).

### Step 5: Divide into Very Short Segments
* **What:** The 2.7s signals are further divided into micro-samples of approximately 20–25 ms.
* **Reason:** Crackles and wheezes are localized, short-lived events in a respiratory signal. Breaking the signal into very short pieces helps heavily isolate these specific abnormal sounds.

### Step 6: Spectrogram Checking (Validation)
* **What:** They generate a 2D spectrogram for the short audio segments to check if the segment actually contains a crackle, wheeze, or normal sound.
* **Crucial Note:** *The spectrogram is used purely for validation by humans/scripts, it is NOT the input to the 1D-CNN.*

### Step 7: Remove Unwanted/Invalid Segments
* **What:** Segments considered invalid (e.g., they contained environmental artifact noises instead of useful lung sounds) were discarded.
* **Reason:** To filter out useless noise and leave a highly reliable, clean collection of lung-sound samples for training.

### Step 8: Handle Class Imbalance with SMOTE
* **What:** The four classes (Normal, Crackles, Wheezes, Crackles+Wheezes) are heavily imbalanced. They apply SMOTE (Synthetic Minority Over-sampling Technique) to the training data.
* **Reason:** Without balancing, the AI model becomes biased toward predicting the majority class. SMOTE creates synthetic examples of the minority classes so the AI learns equally.

---

## 2. The AI Pipeline

### 1D-CNN (One-Dimensional Convolutional Neural Network)
* **What:** After preprocessing, the balanced 1D numerical waveforms are fed directly into a 1D-CNN. The model consists of convolutional layers, max pooling, residual (skip) connections, batch normalization, dropout, and fully connected layers. 
* *(Note: The paper's model table reports an input shape of 8000 × 1, meaning it ultimately expects a 1D signal with 8,000 values).*
* **Why:** 1D-CNNs can learn hierarchical features directly from raw audio waveforms. This avoids the heavy computational cost of converting audio to 2D images (like Mel-spectrograms), making the model lightweight and efficient for clinical decision support systems.

---

## 3. Important Takeaways for our FYP

### What they did NOT report doing:
* They did **not** use a 50–2000 Hz Butterworth bandpass filter.
* They did **not** use an explicit heart-sound removal filter.
* They did **not** use Mel-spectrograms as the CNN input.

### How this paper helps our FYP:
This paper serves as **strong supporting evidence** that raw lung audio can be processed as a 1D waveform and successfully passed to a lightweight 1D-CNN.

* **Similarities to our FYP:** We both use ICBHI 2017, we both use 1D raw waveforms, we both use resampling for standardization, and we both do segmentation.
* **Differences from our FYP:** 
  * They resampled to 4 kHz; we resample to **16 kHz**.
  * They predict Crackle/Wheeze; we predict **Normal/COPD/Pneumonia/Other**.
  * They use a standard 1D-CNN; we use **SincNet + 1D-CNN + Mamba-3**.

**Final Verdict:** We can use this paper to justify our decision to feed 1D raw waveforms to a 1D-CNN (instead of using spectrograms). However, we should *not* claim we are following their exact preprocessing pipeline, because our architecture and target predictions are different.
