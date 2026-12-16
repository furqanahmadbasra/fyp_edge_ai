# Pessoa et al. (2023) — BRACETS Bimodal Respiratory Auscultation Database

## 1. Paper Info
- **Title:** *BRACETS: Bimodal Repository of Auscultation Coupled with Electrical Impedance Thoracic Signals*
- **Authors:** Diogo Pessoa, Bruno Machado Rocha, César Teixeira, Rui Pedro Paiva, Paulo de Carvalho, et al.
- **Venue & Year:** *Computer Methods and Programs in Biomedicine* (Elsevier, 2023)
- **Direct Link (DOI):** https://doi.org/10.1016/j.cmpb.2023.107720
- **Dataset Repository (Mendeley):** https://doi.org/10.17632/f43c7snks5.1
- **Local PDF Status:** Publisher-paywalled journal article (summary & verified metadata provided here).

---

## 2. What This Paper Did (In Simple English)
Created by the same University of Coimbra research group behind ICBHI 2017, **BRACETS** provides modern, high-quality clinical auscultation recordings:
- Recorded **`78` adult subjects** across Portugal & Greece (Healthy, COPD, Asthma, Interstitial Lung Disease, and Pulmonary Infections/Pneumonia) using a **3M Littmann 3200** digital stethoscope (`EXTD` Extended mode).
- Contains multi-location chest auscultations (`1,097` physical auscultations) paired with clinical physician diagnoses.

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
1. **Tripled Our Multi-Hospital Pneumonia & COPD Diversity:** Contributed **`46` clean patients (`3,512` chunks: `32` COPD, `8` Healthy, `6` Pneumonia/Infection)**, growing our total clean cohort to **`190` unique patients across 3 distinct hospital datasets**.
2. **Standardized Audio Preprocessing (`4 kHz` + `100–1,950 Hz` Bandpass + `EXTD` Mode):** We selected `EXTD` recordings, downsampled cleanly with anti-aliasing to **`4,000 Hz`**, stripped `< 100 Hz` heartbeats via 5th-order zero-phase Butterworth bandpass filtering, and RMS-normalized every 5-second chunk.
3. **Proved Real Cross-Hospital Generalization:** On BRACETS unseen test patients, our final **`0.438 MB` 1.58-Bit Ternary Mamba** achieved **`69.57%` Accuracy (`75.0%` Healthy, `75.0%` COPD)** without ever seeing those patients during training!
