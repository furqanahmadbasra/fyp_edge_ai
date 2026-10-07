# Possible Improvements & Corrections to Our Preprocessing Plan

This document lists specific issues and improvements identified through a critical architecture review. Each point below is something our current `preprocessing_plan.md` either gets wrong, overlooks, or could handle better. These should be considered before we start writing the Python code.

---

## 1. Our 16 kHz Justification Has a Technical Mistake

**The problem:** Our plan says *"16 kHz gives SincNet a richer frequency space."* This is only true for recordings that were **originally recorded at high sample rates** (like 44.1 kHz). 

For recordings originally captured at **4 kHz**, their Nyquist frequency is 2 kHz. That means the original recording physically contains NO frequency information above 2 kHz. When we resample from 4 kHz → 16 kHz, we are just **interpolating** (mathematically filling in gaps). We are NOT magically recreating real frequency content between 2–8 kHz. Those frequencies were never captured by the microphone in the first place.

**The fix:** Change our justification to: *"16 kHz provides a common higher-resolution time grid and preserves higher-frequency information **where it exists** in the original recordings (primarily the 44.1 kHz files). For originally 4 kHz recordings, it standardizes the sampling grid without adding new frequency content."*

**Why this matters:** If a defense examiner asks *"How does resampling a 4 kHz file to 16 kHz give you more frequency information?"* — our current answer would be technically wrong.

---

## 2. We Should Add DC Offset Removal (New Step)

**The problem:** Our plan says "No bandpass filter" and leaves the raw waveform completely untouched before SincNet. However, there is one extremely safe, minimal operation we should add: **DC offset removal** (subtracting the mean of the waveform).

**What DC offset is:** Some recordings have a constant voltage shift, meaning the waveform is not centered around zero. For example, instead of oscillating between -0.5 and +0.5, it might oscillate between 0.0 and +1.0. This is caused by recording equipment, not by the patient's lungs.

**The fix:** Before normalization, subtract the mean of each chunk:
```
waveform = waveform - mean(waveform)
```

**Why this matters:** DC offset is not a lung sound. It is a hardware artifact. Removing it is NOT the same as applying a bandpass filter — it is a single subtraction that centers the waveform around zero. SincNet should not waste a learned filter on something this trivial.

---

## 3. Multi-Channel Handling Needs More Care (Improvement to Step 3)

**The problem:** Our plan says *"If stereo, average the channels to mono."* But the ICBHI dataset has two acquisition modes:
* `sc` = Single channel
* `mc` = Multichannel (simultaneous recordings from different chest positions)

In multichannel mode, each channel may represent a **different physical chest location** (e.g., Channel 1 = front chest, Channel 2 = back chest). Blindly averaging these channels would **destroy spatial/location-specific information** by mixing sounds from different body regions into one blurred waveform.

**The fix:** Before averaging:
1. Check the acquisition mode from the filename (`sc` vs `mc`).
2. For `sc` files: they are already mono, no action needed.
3. For `mc` files: treat each channel as a **separate recording** (a separate training example), rather than averaging them. This also increases our training data naturally.

**Why this matters:** If a multichannel recording has a clear wheeze on the back-left channel but normal breathing on the front-right, averaging them would dilute the wheeze signal, making the training example weaker.

---

## 4. Use Respiratory Annotations for Smarter Chunking (Improvement to Step 5)

**The problem:** Our plan does blind 5-second chunking — we just chop the recording into consecutive 5-second windows without checking what is inside them. But the ICBHI dataset provides `.txt` annotation files that mark the **exact start and end times** of each respiratory cycle, plus whether crackles/wheezes are present.

Our current approach can produce chunks that are:
* Entirely silence (between breathing events)
* Mostly noise (stethoscope rubbing, movement artifacts)
* A mix of useful breathing + long silence

These weak/useless chunks all get labeled with the patient's disease, creating **noisy training data**.

**The fix:** Make the chunking **annotation-aware**:
1. Read the `.txt` file for each recording.
2. Identify where actual respiratory cycles occur.
3. Only create 5-second windows that **overlap with at least one annotated respiratory cycle**.
4. Discard windows that contain no annotated respiratory activity.

This does NOT mean we switch to respiratory-cycle-level segmentation (like Paper 1's 2.7s cycles). We still use 5-second windows for Mamba-3's temporal context. We just make sure those windows contain actual breathing, not dead air.

**Why this matters:** Training the model on chunks of pure silence labeled as "COPD" teaches the model nothing useful and adds noise to the learning process.

---

## 5. Store a Valid-Length Mask for Padded Chunks (New Metadata)

**The problem:** When a recording's tail is shorter than 5 seconds, we pad it with zeros. Our plan acknowledges this but does not store **how much of each chunk is real audio vs. padding**.

Without this information, the model's final pooling layer (Global Pooling) treats the padded zeros as if they are real audio, diluting the actual signal.

**The fix:** For every chunk, store the number of valid (non-padded) samples in the metadata:

| filename | label | valid_samples |
| :--- | :--- | :--- |
| patient101_chunk3.wav | 1 | 59200 |

This means: 59,200 samples are real audio, and the remaining 20,800 are zero-padding. Later, the model's pooling layer can use a **mask** to ignore the padded positions entirely.

**Why this matters:** A chunk with 1 second of real audio and 4 seconds of silence should not be treated identically to a chunk with 5 seconds of rich breathing sounds during pooling.

---

## 6. We Need Train / Validation / Test (Not Just Train / Test)

**The problem:** Our plan splits the data into only **Train** and **Test**. This is incomplete.

During development, we will need to make many decisions:
* SincNet kernel size: 127 or 251?
* Resample rate: 4 kHz, 8 kHz, or 16 kHz?
* Number of Mamba blocks: 3 or 4?
* Learning rate, augmentation strength, etc.

If we keep checking the **Test set** to make these decisions, the test set gradually becomes part of our development process. The final test accuracy becomes **biased** because we indirectly optimized for it.

**The fix:** Split into three patient-level groups:
* **Train** (~70%): Used to train the model.
* **Validation** (~15%): Used to tune hyperparameters and make design decisions.
* **Test** (~15%): Touched ONLY at the very end to report final results.

All three must have **patient-level separation** (no patient appears in more than one set) and **stratified class distribution**.

**Why this matters:** Without a validation set, our reported test accuracy is not a true measure of generalization. Any defense examiner familiar with ML will ask about this.

---

## 7. Reconsider Peak Normalization (Improvement to Step 6)

**The problem:** Our plan uses per-chunk peak normalization: `chunk / max(abs(chunk))`. While simple, this method is vulnerable to **noise spikes**.

Imagine a chunk where the actual lung sound is very quiet, but there is one single noise spike (a stethoscope tap, a cough artifact). Peak normalization sees that one spike as the "loudest point" and scales everything relative to it. The actual lung sound becomes tiny, and the spike becomes 1.0.

**The fix:** Consider testing **RMS normalization** (or standard-deviation normalization) as an alternative:
```
waveform = waveform / (rms(waveform) + epsilon)
```

RMS normalization uses the *average energy* of the signal rather than a single peak value, making it much more robust to isolated noise spikes.

We don't need to commit to one method now. But our plan should acknowledge that peak normalization is the **starting point**, and RMS normalization is an **alternative to test**.

**Why this matters:** If even a small number of training chunks are badly normalized due to noise spikes, those chunks become misleading training examples.

---

## 8. Class Balancing Should Be Patient-Aware (Improvement to Step 9)

**The problem:** Our plan talks about balancing the 4 classes by chunk count. But patients have vastly different numbers of recordings and therefore vastly different numbers of chunks.

Example:
* Patient A (COPD): 20 recordings × 4 chunks each = **80 chunks**
* Patient B (Pneumonia): 2 recordings × 1 chunk each = **2 chunks**

If we just balance by total chunk count, we might duplicate Patient B's 2 chunks 40 times. The model would effectively **memorize** Patient B rather than learning what Pneumonia sounds like.

**The fix:** Balance at the **patient level**, not just the chunk level:
1. Use a **class-weighted loss function** as the primary balancing mechanism (no data duplication needed).
2. If augmentation is used, spread it across **multiple patients**, not just the ones with the fewest chunks.
3. Use a **patient-aware sampler** that ensures each training epoch sees a balanced mix of patients, not just a balanced mix of chunks.

**Why this matters:** With only 6 Pneumonia patients, aggressive chunk-level oversampling would cause the model to memorize those 6 individuals rather than learning generalizable Pneumonia patterns.

---

## Summary: What to Update in Our Plan

| Issue | Current Plan | Recommended Change |
| :--- | :--- | :--- |
| 16 kHz justification | "Gives richer frequency space" | Fix: only true for originally high-rate files |
| DC offset removal | Not mentioned | Add: `waveform - mean(waveform)` |
| Multi-channel handling | "Average to mono" | Fix: treat `mc` channels as separate examples |
| Annotation-aware chunking | Blind 5-sec windows | Improve: only keep windows with respiratory activity |
| Valid-length mask | Not stored | Add: store valid_samples in metadata |
| Train/Val/Test split | Only Train/Test | Fix: add a Validation set |
| Normalization method | Peak normalization only | Improve: test RMS normalization as alternative |
| Class balancing | Chunk-level balancing | Fix: patient-aware balancing + weighted loss |
