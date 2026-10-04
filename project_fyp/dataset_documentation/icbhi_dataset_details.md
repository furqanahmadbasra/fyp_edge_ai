# ICBHI 2017 Respiratory Sound Database (Kaggle Dataset)

This document contains a simplified breakdown of the main audio dataset used in the Ternary-Diagnostic FYP, explaining what each file does and how it will be used to train the AI.

## 1. Relevant Research Papers
* **Creation of the Dataset:** *"An open access database for the evaluation of respiratory sound classification algorithms"* (Rocha et al., Ref [15]).
* **Examples of Models using it:** *"Patch-Mix contrastive learning with audio spectrogram transformer"* (Bae et al., Ref [7]) and *"AST: Audio spectrogram transformer"* (Gong et al., Ref [12]).

## 2. What is inside the Dataset?

### The Audio Folder (`audio_and_txt_files/`)
This is the "training material" for the AI. It contains 920 audio recordings (`.wav` files) of real patients breathing into a stethoscope. 
For every `.wav` file, there is a matching text file (`.txt`) that acts like **subtitles**. It marks the exact timestamps for when a patient breathes in and out, and whether that specific breath had abnormal sounds like a "crackle" or a "wheeze".

### The Answer Key (`patient_diagnosis.csv`)
This file is the "Ground Truth". It has two columns: Patient ID and the official diagnosis (like COPD, Pneumonia, URTI, or Healthy). 
During training, the AI will listen to the audio files, make a guess about the disease, and check this file to see if it was correct. 

### The Patient Background (`demographic_info.txt`)
A list containing the age, gender, and BMI of the patients. This data can be fed into the "clinical checklist" (text branch) of our multimodal AI. Knowing a patient's age and background helps the AI make smarter predictions.

## 3. The Numbers: 126 Patients vs. 920 Recordings
The `patient_diagnosis.csv` file only contains **126 patients** (numbered 101 to 226). 
However, there are **920 audio recordings**. 
This is because a doctor listens to multiple spots on the chest (front, back, left, right). Therefore, one patient will have multiple `.wav` files recorded from different angles. This benefits the AI because it learns what a disease sounds like from all parts of the lungs.

## 4. The Filename Code (`filename_format.txt`)
Every `.wav` and `.txt` file has a strict 5-part naming format separated by underscores: 

**`[Patient ID]_[Recording Index]_[Chest Location]_[Mode]_[Equipment].wav`**

* **Patient ID:** 101 to 226.
* **Recording Index:** The recording session number (e.g., `1b1`, `1p2`).
* **Chest Location:** Where the stethoscope was placed on the body:
  * `Tc` = Trachea (throat)
  * `Al` / `Ar` = Anterior Left / Right (Front chest)
  * `Pl` / `Pr` = Posterior Left / Right (Back chest)
  * `Ll` / `Lr` = Lateral Left / Right (Side under arm)
* **Mode:** 
  * `sc` = Single channel
  * `mc` = Multichannel
* **Equipment (Examples):** 
  * `Meditron` (WelchAllyn electronic stethoscope)
  * `AKGC417L` (AKG microphone)

### Filename Example
If Python reads a file named: **`130_1p2_Pl_sc_AKGC417L.wav`**
* **130**: Patient 130
* **1p2**: Recording session index
* **Pl**: Recorded on the Posterior Left (Back left side)
* **sc**: Single channel recording
* **AKGC417L**: Recorded using the AKG microphone.
