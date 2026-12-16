# Rocha et al. (2019) — ICBHI 2017 Respiratory Sound Database

## 1. Paper Info
- **Title:** *An open access database for the evaluation of respiratory sound classification algorithms*
- **Authors:** Bruno M. Rocha, Dimitris Filos, Luís Mendes, Gorkem Serbes, Sezer Ulukaya, Yasemin P. Kahya, et al.
- **Venue & Year:** *Physiological Measurement*, Vol. 40, No. 3, 035001 (2019)
- **Direct Link (DOI):** https://doi.org/10.1088/1361-6579/ab03ea
- **Official Challenge Portal:** https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge
- **Local PDF Status:** Publisher-paywalled journal article (summary & verified metadata provided here).

---

## 2. What This Paper Did (In Simple English)
This is the **official reference paper** for the **ICBHI 2017 Respiratory Sound Database** — the #1 most widely used global benchmark for lung sound AI:
- Collected **`920` audio recordings** from **`126` clinical patients** across hospitals in **Portugal and Greece**.
- Used **4 different recording devices** (3M Littmann 3200, Littmann Classic II SE, Welch Allyn Meditron, AKG C417L) at native sampling rates ranging from **`4,000 Hz` up to `44,100 Hz`**.
- Experts manually annotated **`6,898` individual breathing cycles** for **crackles** and **wheezes** plus patient-level clinical diagnoses (dominated by COPD and Healthy, with smaller Pneumonia, URTI, Bronchiectasis, etc.).
- Defined the **Official ICBHI Score** = $(\text{Sensitivity} + \text{Specificity}) / 2$ and strict **patient-disjoint evaluation** (never splitting one patient's recordings across train and test!).

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
1. **Core Training & Benchmark Dataset:** Provides **`96` clean patients (`3,737` chunks)** out of our `190`-patient multi-hospital cohort (`64` COPD, `26` Healthy, `6` Pneumonia).
2. **Justified `4,000 Hz` Standard Sampling Rate:** Because Littmann 3200 recordings inside ICBHI are natively `4 kHz` and `99.95%+` of clinical lung acoustics live below `2,000 Hz`, resampled standardization to **`4,000 Hz`** matches real clinical stethoscopes without artificial upsampling!
3. **Auxiliary Crackle/Wheeze Multi-Task Supervision (`0.20 * Aux-BCE`):** We used ICBHI's exact `.txt` cycle crackle/wheeze tags as an auxiliary training head so our Mamba Student learns real clinical biomarkers alongside disease diagnosis!
4. **Zero-Leakage Standard & Patient-Level ICBHI Screening Score:** On the `96` unseen ICBHI patients inside our 3-class (`Healthy / COPD / Pneumonia`) evaluation, our final **`0.438 MB` 1.58-Bit Ternary Mamba** achieved **`84.38%` 3-class exact accuracy** and **`87.03%` Patient-Level ICBHI Screening Score** (`Healthy` vs. `Any Disease`: `97.1%` Abnormal Sensitivity, `76.9%` Healthy Specificity). *(Note: This is patient-level disease screening — distinct from 4-class breath-cycle sound-event detection reported at `62–65.5%` in cycle-level papers!)*
