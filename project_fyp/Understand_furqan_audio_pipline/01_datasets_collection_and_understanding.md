# 01. Dataset Collection & Clinical Cohort Understanding (ICBHI + KAUH + BRACETS)

> **Position in Pipeline:** **Chapter 01 of 14** — Before touching a single line of preprocessing or AI code, you must understand **what raw datasets we collected, where they came from, what is inside them, what problems they had, and why we combined 3 hospitals into one clean `190`-patient cohort.**

---

## 1. Why Did We Combine 3 Different Hospital Datasets?

Most student projects train on just **one** dataset (like ICBHI alone). That is dangerous in real clinical AI because a model trained on one hospital can secretly memorize **that hospital's stethoscope or room noise** instead of learning real lung disease!

To build an offline rural-clinic diagnostic model that truly generalizes across clinics and stethoscopes, we combined **3 peer-reviewed clinical stethoscope datasets from 3 different countries**:

| Dataset | Country / Clinic | Recording Hardware | Native Sample Rates | Role in Our FYP |
|---|---|---|---|---|
| **1. ICBHI 2017** *(Rocha et al., 2019)* | Portugal & Greece | 4 stethoscopes (`Littmann 3200`, `Classic II SE`, `Meditron`, `AKG C417L`) | `4,000 Hz` – `44,100 Hz` | Core cohort (`96` active patients) + **Crackle & Wheeze** auxiliary labels |
| **2. KAUH** *(Fraiwan et al., 2021)* | Jordan *(King Abdullah Univ. Hospital)* | Digital electronic stethoscope | **`4,000 Hz` native** | Adds strong **Healthy** & **Pneumonia** diversity (`48` clean patients) |
| **3. BRACETS** *(Pessoa et al., 2023)* | Portugal *(TbDb + TbCS)* | Digital clinical stethoscope | `44,100 Hz` | Adds extra **Healthy**, **COPD**, and **Pneumonia** (`46` patients) |

---

## 2. Exact Clean 3-Class Cohort Composition (`190` Unique Patients | `7,434` Chunks | `10.33 Hours (619.5 Minutes)`)

Our active FYP audio classification task predicts **3 primary respiratory classes**:
- **Class `0` — `Healthy` (Normal breathing)**
- **Class `1` — `COPD` (Chronic Obstructive Pulmonary Disease)**
- **Class `2` — `Pneumonia` (Acute lung infection — high clinical urgency!)**

*(Note: Rare non-target conditions like Asthma/URTI/Bronchiectasis were separated as Class `3` = `Other` (`2,296` chunks = `3.19 hours (191.3 minutes)`), bringing the full 4-class archived zip to **`9,730` chunks = `13.51 hours (810.8 minutes)`** total.)*

### Table 1: Unique Patients, Chunks & Total Audio Duration (`Hospital × Disease`)
| Hospital Cohort | Healthy (`0`) | COPD (`1`) | Pneumonia (`2`) | **Total Patients** | **5s Chunks** | **Total Duration (`Hours (Minutes)`)** |
|---|---:|---:|---:|---:|---:|---:|
| **ICBHI 2017** | `26` | `64` | `6` | **`96`** | `3,737` | **`5.19 hrs (311.4 min)`** |
| **KAUH** *(after QC exclusions)* | `34` | `9` | `5` | **`48`** | `185` | **`0.26 hrs (15.4 min)`** |
| **BRACETS** | `8` | `32` | `6` | **`46`** | `3,512` | **`4.88 hrs (292.7 min)`** |
| **TOTAL Active 3-Class** | **`68` (`35.8%`)** | **`105` (`55.3%`)** | **`17` (`8.9%`)** | **`190` (`100%`)** | **`7,434`** | **`10.33 hrs (619.5 min)`** |
| *(Full 4-Class Archive incl. `Other`)* | — | — | — | — | `9,730` | **`13.51 hrs (810.8 min)`** |

### Table 2: Key Clinical Realities Inside This Data (Must Know for Defense!)
1. **Severe Natural Class Imbalance:** `COPD` is `55.3%` (`105` pts), `Healthy` is `35.8%` (`68` pts), and **`Pneumonia` is only `8.9%` (`17` pts)**. That is why plain Accuracy is misleading and we track **Macro-F1**, **AUROC**, and **Pneumonia Sensitivity**!
2. **Unequal Recordings Per Patient:** Some `COPD` patients have `100+` five-second chunks while other patients have only `5` chunks (`7,434` active 3-class chunks across `190` patients). That is why we **never** evaluate at the chunk level — we aggregate **Chunk → Channel → Recording → Patient** so every patient gets **1 equal vote**.
3. **Strict Quality Control (`KAUH_005`, `KAUH_007`, `KAUH_076` Excluded):** During manual data auditing, we found 3 KAUH patient files with corrupted/unusable audio or conflicting clinical annotations (`KAUH_005`, `KAUH_007`, `KAUH_076`). We explicitly removed them inside `config.py` and added an automated `assert` check in every training notebook so they can never sneak back in!
4. **Why `4,000 Hz` Was the Right Universal Sample Rate:** Because `KAUH` and `Littmann 3200` inside `ICBHI` are **natively recorded at `4,000 Hz`** (Nyquist limit = `2,000 Hz`, covering >99.95% of real lung acoustics), standardizing all 3 hospitals to **`4,000 Hz`** prevents the model from cheating by recognizing high-frequency sample-rate shortcuts (`44.1 kHz` vs `4 kHz`)!

---

## 3. Zero-Leakage Patient-Disjoint 5-Fold Cross-Validation (`seed = 0`)

- **The #1 mistake in respiratory AI papers** (like `EasyNet` or random-chunk splits reporting fake `99%` accuracy) is splitting 5-second audio chunks randomly into Train and Test — which puts the **same patient** in both Train and Test!
- **Our Strict Rule:** We split **strictly by `patient_id`** into **5 Stratified Patient-Disjoint Folds (`seed = 0`)**:
  - Every fold trains on `~120` patients, validates on `~33` patients, and tests on `35–40` **100% unseen patients**.
  - Every single notebook runs an automated assertion: `assert train_pts.isdisjoint(val_pts) and train_pts.isdisjoint(test_pts) and val_pts.isdisjoint(test_pts)`.
  - Pooling all 5 unseen test folds evaluates every single one of our **`190 / 190` unique patients** strictly out-of-fold with **`0` patient leakage**.

---

**Next Chapter:** [02_how_we_did_data_preprocessing.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/02_how_we_did_data_preprocessing.md) — How we cleaned, filtered (`100–1,950 Hz`), zero-padded, and packaged these 3 datasets into `data_processed_combined_4khz_clean.zip`.
