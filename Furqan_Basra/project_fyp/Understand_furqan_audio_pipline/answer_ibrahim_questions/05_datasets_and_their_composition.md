# 5. Datasets and Their Composition (Names, Counts, Labels, Cleaning & Why We Merged 3 Hospitals)

> **Purpose of this guide:** Give a crystal-clear breakdown of every clinical stethoscope dataset in our project — **exact names, countries, stethoscope devices, raw recordings, clean patient & chunk counts, label mapping, class imbalance, what we intentionally excluded (and why!), and how we split data with zero patient leakage.**

---

## 1. The 3 Public Clinical Stethoscope Datasets We Combined

We merged **3 real, peer-reviewed clinical respiratory sound datasets** from **3 different hospitals/countries** into one unified, leak-free archive (`data_processed_combined_4khz_clean.zip`, `679.3 MB`):

| # | Dataset Name | Location / Hospital | Stethoscopes & Raw Sample Rates | Raw Size | Clean 3-Class Patients Kept | Clean 3-Class 5s Chunks Kept |
| :-: | :--- | :--- | :--- | :--- | :---: | :---: |
| **1** | **ICBHI 2017** *(Respiratory Sound Database)* | Portugal & Greece | 4 devices (AKG C417L, Littmann Classic II SE, Littmann 3200, Meditron) • `4 kHz – 44.1 kHz` | `920` recordings (`126` raw patients, `6,898` breathing cycles + crackle/wheeze `.txt` tags) | **`96` pts** (`64` COPD, `26` Healthy, `6` Pneumonia) | **`3,737` chunks** |
| **2** | **KAUH** *(King Abdullah Univ. Hospital)* | Jordan | 3M Littmann 3200 (`EP` Extended mode kept) • `4,000 Hz` native | `112` raw patients (`EP*.wav` + `Data annotation.xlsx`) | **`48` pts** (`34` Healthy, `9` COPD, `5` Pneumonia) | **`185` chunks** |
| **3** | **BRACETS** *(TbDb + TbCS)* | Portugal | 3M Littmann 3200 (`EXTD` Extended mode kept) • `44.1 / 48 kHz` | `1,097` physical auscultations + `Metadata.txt` | **`46` pts** (`32` COPD, `8` Healthy, `6` Pneumonia/Infection) | **`3,512` chunks** |
| — | **COMBINED TOTAL** | **3 Hospitals** | **Unified `4,000 Hz` mono `float32` `.wav`** | `9,730` total chunks archived (`4` classes = **`13.51 hrs (810.8 min)`**) | **`190` clean patients** | **`7,434` active 3-class chunks (`10.33 hrs / 619.5 min`)** |

---

## 2. Exact Class & Label Distribution (Our Active 3-Class Clinical Task)

Every hospital used slightly different text labels; we mapped them into one unified numeric label scheme:

| Numeric Label | Disease Class | Total Patients (`%` of `190`) | ICBHI Pts | KAUH Pts | BRACETS Pts | Total 5s Chunks (`%` of `7,434`) | Clinical Meaning |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0`** | **Healthy (Normal)** | **`68`** (`35.8%`) | `26` | `34` | `8` | **`1,255`** (`16.9%`) | Normal vesicular breath sounds; no lung pathology |
| **`1`** | **COPD** | **`105`** (`55.3%`) | `64` | `9` | `32` | **`5,253`** (`70.7%`) | Chronic obstructive disease (typically sustained expiratory wheezes) |
| **`2`** | **Pneumonia** | **`17`** (`8.9%`) | `6` | `5` | `6` | **`926`** (`12.5%`) | Acute lung infection (typically fine/coarse inspiratory crackles)* |
| **`3`** *(Filtered Out)* | **Other** *(Asthma, Bronchiectasis, URTI, ILD, etc.)* | Stored in archive (`2,296` chunks), excluded from 3-class training | — | — | — | `2,296` *(archived only)* | Kept in `metadata.csv` for transparency; outside our 3-class clinical scope |

*\*Transparent Dataset Note:* In **BRACETS**, the clinical `"Infection"` category maps to class `2` (`Pneumonia`) to align with our 3-class rural respiratory screening scope (`Healthy / COPD / Pneumonia`), and we document this explicitly.  
*Bonus Supervision:* **ICBHI** recordings also include doctor-annotated `[has_crackle, has_wheeze]` labels, which we use as an auxiliary training concept signal (masked to `0` on KAUH and BRACETS so missing tags never hurt training).

### Verified Final Clean `4 kHz` Proof (NOT `16 kHz`): Why We Excluded the 4th `Other` Class (Proven on BOTH Small Student AND Massive `29.5M` Teacher!)
To prove empirically why `Other` (Asthma, URTI, Bronchiectasis, Heart Failure, ILD) should NOT be a 4th class, we tested **all 4 classes** on BOTH our **`1.21M` `Mamba v2` From-Scratch Student (`3` folds, `185` pts)** AND our **`29.5M` (`112.71 MB`) Pretrained `Audio DASS-Small` Teacher (`4` folds, `249` pts)** vs. our **3-Class** models:

| Final Clean `4 kHz` Experiment (Patient-Disjoint, `0` Leakage) | Accuracy | Argmax Macro-F1 | Macro AUROC | ECE *(Confidence Error)* | Key Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **4-Class `Mamba v2` Scratch** *(`1.21M`, `H/C/P/Other`, 3F `185` pts, FP32, NO KD)* | `51.35%` | `0.4552` | `0.7596` | `0.1628` | **`43/79` (`54.4%`) `Other` pts scattered into H/C/P!** |
| **4-Class `Audio DASS` Teacher** *(`29.5M`, `H/C/P/Other`, F1–F4 `249` pts, Pretrained FP32)* | `62.65%` (`-14.72%` vs 3-Class!) | `0.5584` (`-0.1132` vs 3-Class!) | `0.8251` *(Mean)* | — | **Even `112.7 MB` Teacher dropped COPD `-22.5%` (`20/80` → `Other`) & Pneu Prec to `13.9%` (`31` FP)!** |
| **3-Class `Mamba v2` Scratch** *(`1.21M`, `H/C/P`, 5F `190` pts, FP32, NO KD)* | **`72.11%`** (`+20.76%`) | **`0.5693`** (`+0.1141`) | **`0.8448`** | **`0.0587`** | Clean acoustic boundaries! |
| **3-Class `Audio DASS` Teacher** *(`29.5M`, `H/C/P`, 5F `190` pts, Pretrained FP32)* | **`77.37%`** | **`0.6716`** | **`0.8680`** | — | Strong 3-class Teacher (`83.8%` COPD recall)! |
| **3-Class `Stage 5B-2` FINAL** *(`0.438 MB`, `H/C/P`, 5F `190` pts, **1.58-Bit QAT + KD**)* | **`77.37%`** | **`0.6784`** | **`0.8625`** | **`0.0466`** | **`86.67%` Acc / `0.7452` F1** with `0.65` Referral Gate! |

Because `Other` mixes Asthma wheezes (like COPD), URTI normal breaths (like Healthy), and Heart-Failure crackles (like Pneumonia), **even a massive `29.5M` AudioSet-pretrained Teacher drops `-14.72%` Accuracy and `-22.5%` COPD recall when forced to learn `Other`!** Handling out-of-scope / ambiguous patients via our **`0.65` Confidence Referral Gate (`UNCERTAIN_REFER_TO_DOCTOR`)** is both cleaner and clinically safer!

---

## 3. WHY We Merged 3 Hospitals (Instead of Using Only ICBHI 2017)

1. **Solves Severe Pneumonia & Healthy Scarcity:**
   - **ICBHI alone** only has **`6` Pneumonia patients** and `26` Healthy patients — impossible to train or test a 5-fold cross-validation model reliably (`~1` Pneumonia test patient per fold!).
   - Merging **ICBHI + KAUH + BRACETS** nearly **tripled Pneumonia (`6 → 17` patients)** and **more than doubled Healthy (`26 → 68` patients)**, giving `3–4` unseen Pneumonia patients in every single fold.
2. **Forces True Real-World Generalization:**
   - A model trained on 1 hospital often cheats by memorizing that clinic's room noise or stethoscope. Training and evaluating across **3 hospitals in 3 countries with different stethoscopes** proves our AI works in real rural clinics.

---

## 4. What We Intentionally EXCLUDED (And What Would Have Gone Wrong If We Kept It!)

During our strict technical data audit, we found and removed **4 major data hazards**:

1. **Removed `KAUH_005` & `KAUH_007` (Comorbid Heart Failure + COPD):**
   - **What was wrong:** Their hospital diagnosis was **"Heart Failure + COPD"** (with wet inspiratory crackles that sound like Pneumonia fluid!). Our early script matched the substring `"copd"` and mislabeled them as pure `COPD`.
   - **What would go wrong if kept:** Teaches the AI that wet Pneumonia-like crackles mean pure COPD — confusing the COPD vs. Pneumonia boundary.
2. **Removed `KAUH_076` (Exact Duplicate Audio With Wrong Label!):**
   - **What was wrong:** A CRC32 bitwise checksum audit discovered `KAUH_076` (labeled **`Healthy`**) was **100% byte-for-byte identical** to `KAUH_077` (labeled **`Asthma`**)!
   - **What would go wrong if kept:** Feeds a diseased Asthma lung recording labeled as Healthy directly into training or testing!
3. **Kept ONLY Extended Stethoscope Mode (`EP` in KAUH, `EXTD` in BRACETS):**
   - **What was wrong:** Littmann 3200 saves the exact same breath in 3 modes (Bell, Diaphragm, Extended).
   - **What would go wrong if kept:** Triples duplicate breaths per patient (inflating accuracy via leakage) and Bell/Diaphragm modes clip out high-frequency lung sounds, whereas **Extended (`20–2,000 Hz`)** preserves the full lung band.
4. **Excluded `RespiratoryDatabase@TR`:**
   - Not standard clinical stethoscope recordings and heavily skewed toward COPD — would add non-stethoscope sensor bias.

---

## 5. Severe Class & Chunk Imbalance — And How We Handled It

Look closely at the distribution table above:
- **By Patient:** `COPD = 55.3%`, `Healthy = 35.8%`, **`Pneumonia = only 8.9%` (`17` patients)**.
- **By Chunk:** `COPD = 70.7%` (`5,253` chunks), `Healthy = 16.9%`, `Pneumonia = 12.5%` — AND individual ICBHI/BRACETS patients can have `50–100+` chunks while KAUH patients have only `1–4` chunks!

**What went wrong when we ignored this or trained without Teacher guidance:**
- Without Teacher distillation, even a balanced clean `4 kHz` from-scratch model (`Mamba v2` Scratch) stays conservative on rare Pneumonia (`17.6%` Argmax recall / `52.9%` Calibrated).
- When we tried uncapped `Hospital×Class` oversampling early on, it repeated tiny KAUH recordings `10×`, memorizing single KAUH patients and collapsing Pneumonia recall!

**Our Verified Solution:**
1. **Patient-Capped `WeightedRandomSampler`** (`dampen_power = 0.5`, `max_patient_ratio = 8.0`): Balances disease exposure (`~33%` each) while preventing any single patient from dominating a batch.
2. **Logit-Adjusted Cross-Entropy (`tau = 0.35`):** Mathematically shifts training logits using class priors so rare Pneumonia receives strong gradient protection.
3. **Strict Patient-Disjoint 5-Fold Cross-Validation (`StratifiedGroupKFold`, `seed = 0`):** Stratified by `hospital + disease` with **`0` shared patients** across Train (`~114` pts), Validation (`~38` pts), and Test (`~38` pts) in every fold, verified by automated runtime assertions!

---

## 6. 30-Second Summary to Explain Out Loud
> *"We combined three public clinical stethoscope datasets — ICBHI 2017, KAUH, and BRACETS — to get 190 clean patients and 7,434 5-second lung clips across Healthy (68 pts), COPD (105 pts), and Pneumonia (17 pts). Merging three hospitals nearly tripled our rare Pneumonia cases and forced cross-stethoscope generalization. Before training, our data audit removed two mislabeled Heart-Failure+COPD patients, one bitwise-duplicate Asthma file mislabeled as Healthy, and duplicate Bell/Diaphragm filter modes. Finally, we enforced strict 5-fold patient-disjoint splitting with zero patient overlap and balanced training using a patient-capped sampler plus Logit Adjustment."*
