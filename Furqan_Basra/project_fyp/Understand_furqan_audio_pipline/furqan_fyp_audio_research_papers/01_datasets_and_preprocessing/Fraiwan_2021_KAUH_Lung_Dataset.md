# Fraiwan et al. (2021) — KAUH Electronic Stethoscope Lung Sound Dataset

## 1. Paper Info
- **Title:** *A dataset of lung sounds recorded from the chest wall using an electronic stethoscope*
- **Authors:** Mohammad Fraiwan, Luay Fraiwan, Basheer Khassawneh, Ali Ibnian
- **Venue & Year:** *Data in Brief*, Vol. 35, 106913 (2021) *(Companion article: Biocybernetics & Biomedical Engineering, 2021)*
- **Direct Open-Access Link (PMC):** https://pmc.ncbi.nlm.nih.gov/articles/PMC7937981/
- **DOI:** https://doi.org/10.1016/j.dib.2021.106913 | **Dataset Mendeley DOI:** https://doi.org/10.17632/jwyy9np4gv.3
- **Local PDF Status:** Open-access via PubMed Central link above (complete project summary provided here).

---

## 2. What This Paper Did (In Simple English)
This paper introduces the **KAUH (King Abdullah University Hospital, Jordan)** clinical stethoscope dataset:
- Recorded **`112` subjects** (`35` Healthy + `77` diseased across COPD, Pneumonia, Asthma, Heart Failure, Bronchitis, Pleural Effusion, Lung Fibrosis) using a **3M Littmann Model 3200 electronic stethoscope** at a **native `4,000 Hz` sampling rate**.
- Saved each patient's recording under **3 stethoscope filter modes**: **Bell (`B`, `20–200 Hz`)**, **Diaphragm (`D`, `100–500 Hz`)**, and **Extended Range (`EP`, `50–500+ Hz` widest band)**.

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
1. **Expanded Our Healthy & Rare Pneumonia Patients:** Added **`48` clean unseen patients (`185` chunks)** — specifically adding **`34` Healthy** and **`5` Pneumonia** patients from a completely different hospital & country (Jordan!), preventing our AI from overfitting only to European ICBHI patients.
2. **Proved Why We Must Use `4,000 Hz` (NOT `16 kHz`):** Reading this paper's hardware specification revealed that KAUH files are **natively `4,000 Hz`**! That directly caught our early `16 kHz` upsampling flaw and locked our entire clean pipeline to **`4,000 Hz`**.
3. **Prevented 3× Data Duplication (`EP` Mode Only):** Knowing Littmann 3200 saves the same recording in Bell/Diaphragm/Extended modes, we kept **strictly Extended (`EP`) mode** so no patient breath was duplicated across filter modes.
4. **QC Audit Catch (`KAUH_005`, `KAUH_007`, `KAUH_076`):** Checking KAUH's exact metadata & audio hashes caught 2 comorbid Heart-Failure+COPD patients and 1 bitwise-duplicate Asthma/Healthy file (`KAUH_076`), which we removed cleanly — helping our final `0.438 MB` 1.58-Bit model reach **`70.83%` KAUH Accuracy** and **`80.0%` (`4/5`) KAUH Pneumonia Recall**!
