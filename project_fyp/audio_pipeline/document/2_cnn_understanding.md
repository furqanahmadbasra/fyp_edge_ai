# 1D-CNN Audio Processing Pipeline

This document outlines the 1D-CNN stage of the audio pipeline, which immediately follows the SincNet processing.

## 1. Input to the CNN
- **Input Shape:** `[Batch, 80, 7975]`
- **Meaning:** It takes the output directly from SincNet. For each audio recording in the batch, the CNN receives 80 learned frequency features across 7,975 time positions.

## 2. Role of the CNN
The CNN's job is to analyze how the frequency responses change over time. By looking at small groups of nearby time positions, it learns to identify specific, localized combinations of frequencies that form **meaningful lung-sound patterns**.

## 3. Network Architecture
The CNN consists of 3 sequential blocks that gradually increase the number of feature channels while reducing the time resolution (using a total stride of 8):
- **CNN Block 1:** Increases channels from 80 to 96. Time length shortens.
- **CNN Block 2:** Increases channels from 96 to 128. Time length shortens further.
- **CNN Block 3:** Increases channels from 128 to 192. Time length shortens even more.

## 4. Output of the CNN
- **Final Shape:** Approximately `[Batch, 192, 997]`
- **Meaning:** 
  - **192**: The number of learned higher-level audio features.
  - **997**: The remaining time positions (reduced from 7,975 due to the stride).

## 5. Summary of the Flow
1. **SincNet:** Converts raw audio into frequency information over time.
2. **CNN:** Converts that frequency information into meaningful, higher-level lung-sound patterns over time.
3. **Mamba (Next Step):** Takes the CNN's output to learn longer-range, global relationships across the entire audio recording.
