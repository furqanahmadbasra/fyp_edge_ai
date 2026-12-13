# Lung disease detection using EasyNet (2024)

**Authors:** Umaisa Hassan, Amit Singhal, Priyanshu Chaudhary
**Journal:** Biomedical Signal Processing and Control (Vol 91, May 2024)
**Datasets Used:** ICBHI 2017 + KAUH dataset

This paper is highly relevant to our FYP because it utilizes a **pure raw-waveform approach**. Unlike many other studies, the authors did not convert the audio into 2D images (like Mel-spectrograms) or complex features (like MFCCs). They fed the raw audio directly into their AI model. 

Below is the highly detailed breakdown of the exact preprocessing pipeline the audio passed through before entering the AI, including the data representation at each step and the deep signal-processing reason for doing it.

---

## 1. The Preprocessing Pipeline in Detail

### Stage 1: Starting Point (Original Raw Audio)
* **What happens:** The original lung sound recordings are loaded from the datasets (`.wav` files). The datasets contain recordings of drastically different lengths (ranging from 5 seconds to 90 seconds) and completely different sampling rates (4 kHz, 10 kHz, and 44.1 kHz).
* **Data Representation:** A **1D time-domain waveform**. It is simply a long sequence of raw amplitude numbers measuring air pressure over time (e.g., `0.02, -0.01, 0.04...`).
* **Deep Reason this needs fixing:** An AI model cannot easily process inputs that are mathematically inconsistent. If one second of sound contains 4,000 numbers in one file, but 44,100 numbers in another file, the AI cannot establish a common temporal scale.

### Stage 2: Resampling to 4 kHz
* **What happens:** Every single audio recording is mathematically converted to a common sampling rate of **4,000 samples per second (4 kHz)**. A 10-second audio clip will now contain exactly 40,000 samples.
* **Data Representation:** Still a **1D time-domain waveform**. It has not been converted into an image or a feature set. It is just the exact same audio wave represented on a new, standardized grid.
* **Deep Reason:** 
  1. **Mathematical Consistency:** By forcing everything to 4 kHz, 1 second of audio will *always* equal exactly 4,000 numbers, regardless of the stethoscope used to record it.
  2. **Manageable Input Size:** Processing audio at 44.1 kHz requires massive computing power. 4 kHz is chosen because it comfortably captures all the important lung sound frequencies (which live below 2 kHz) while keeping the data size lightweight and efficient. *(Note: Resampling is not feature extraction, it is simply standardizing the time scale).*

### Stage 3: Segmentation (3-Second Framing)
* **What happens:** The long, continuous 4 kHz waveform is chopped up into small, fixed pieces called "frames" that are exactly **3 seconds long**. 
* **Data Representation:** Short, disconnected **1D raw waveforms**. Because 4,000 samples/sec × 3 seconds = 12,000, each 3-second frame is an exact array of **12,000 raw amplitude samples**. 
* **Deep Reason:**
  1. **Computational Cost:** Feeding an entire 60-second audio file (240,000 samples) into a CNN all at once is computationally overwhelming. Chopping it into 12,000-sample chunks makes model training highly manageable.
  2. **Fixed-Duration Training:** AI models need fixed-size inputs. Since original files ranged from 5 to 90 seconds, chopping them ensures the model always receives the exact same input size.
  3. **Non-stationary Lung Sounds:** Respiratory sounds change over time. A patient might breathe normally for 5 seconds and then wheeze for 2 seconds. Breaking the file into short 3-second windows forces the AI to focus on localized acoustic events (like a sudden crackle) rather than getting lost in a massive 90-second recording.

### Stage 4: Normalization
* **What happens:** The numerical amplitude values inside each 3-second frame are rescaled/normalized so that the volume/magnitude is consistent across all frames.
* **Data Representation:** Still a **1D raw waveform** of 12,000 samples, but the numerical scale of the numbers has been adjusted.
* **Deep Reason:** Different recordings have different raw volumes. A doctor might press a stethoscope harder against a patient's chest, resulting in large amplitude numbers, while another recording might be very quiet. Without normalization, the AI might wrongly learn a bias like *"Loud sounds = Disease"*. Normalization forces the neural network to ignore the raw volume and focus entirely on the actual *shape and acoustic pattern* of the lung sound.

---

## 2. The Final AI Pipeline (In Short)

After the raw audio undergoes the strict preprocessing above, it enters the AI model. 

* **Pipeline Flow:** 
  Normalized 3-second raw lung waveform (12,000 numbers) ➔ **EasyNet 1D-CNN (a simple 2-layer Convolutional Neural Network)** ➔ Disease Classification Output.

---

## 3. Why this matters for our FYP

This paper strongly proves that you do **not** need to manually extract features or convert audio into Mel-spectrogram images to detect respiratory diseases. 

However, where EasyNet relies purely on a basic CNN to figure out the raw waveform on its own, *our* FYP pipeline is far more advanced:
* EasyNet: `Raw 1D Waveform ➔ 1D-CNN`
* Our FYP: `Raw 1D Waveform ➔ SincNet (to explicitly learn frequency bands) ➔ 1D-CNN (for local patterns) ➔ Mamba-3 (for long-range temporal understanding)`.
