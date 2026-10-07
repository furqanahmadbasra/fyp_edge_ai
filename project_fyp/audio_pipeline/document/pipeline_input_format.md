# Pipeline Input Format & Data Preprocessing Requirements

To successfully feed the ICBHI dataset into our SincNet → 1D-CNN → Mamba-3 pipeline, the raw data must be standardized. Because SincNet extracts frequencies directly from raw audio waveforms (rather than using images like spectrograms), the input data shape must be mathematically perfect.

Here is the exact format our preprocessed data must take:

## 1. The Audio Data (The Input / "X" Data)

Every single audio file passed into the neural network must be identical in shape and quality:

* **Sample Rate:** Exactly **16,000 Hz (16 kHz)**. Any audio recorded at higher or lower rates must be resampled.
* **Channels:** Exactly **Mono (1 channel)**. No stereo files are allowed.
* **Duration:** Exactly **5 seconds** per audio clip.
  * *If shorter than 5 seconds:* We must pad the end of the audio with silence (zeros).
  * *If longer than 5 seconds:* We must cut it down. (We can extract the first 5 seconds, or split a 15-second file into three separate 5-second chunks).
* **Final Tensor Shape:** 
  Since 5 seconds of audio at 16,000 Hz equals 80,000 samples, a single recording is represented as `[1, 80000]`. 
  When passing a batch (e.g., 16 files) into the model, the final PyTorch tensor must be: **`[16, 1, 80000]`**.

## 2. The Labels (The Targets / "Y" Data)

We must map the original 8 text-based diseases from the dataset into 4 numerical integers so the AI can calculate mathematical loss:

* **`0` = Normal** (Healthy patients)
* **`1` = COPD**
* **`2` = Pneumonia**
* **`3` = Others** (Includes URTI, Bronchiectasis, Bronchiolitis, LRTI, and Asthma)

## 3. Physical Storage Structure

To make loading the data into PyTorch as efficient as possible, the preprocessing script should generate a final dataset structured like this on the hard drive:

1. **Cleaned Audio Folder:** A new directory containing only the standardized, perfectly shaped 5-second `.wav` files.
2. **Dataset Mapping (CSV):** A simple `metadata.csv` file that maps each new audio chunk to its corresponding integer label. 

**Example of the ideal `metadata.csv`:**
| filename | label | original_diagnosis |
| :--- | :--- | :--- |
| `patient101_chunk1.wav` | `3` | URTI |
| `patient102_chunk1.wav` | `0` | Healthy |
| `patient103_chunk1.wav` | `1` | COPD |
| `patient103_chunk2.wav` | `1` | COPD |

*(Note: Patient 103 has multiple chunks because their original recording was longer than 5 seconds, giving us more data to train on.)*
