# Investigation of External Pneumonia & Healthy Auscultation Datasets for FYP Pipeline

**Last Updated:** 2026-11-27  
**Document Status:** Audited & Grounded Clinical / Technical Reference  
**Current Model Architecture:** 1D `SincNet (100–2,000 Hz) + 1D-CNN + Mamba-3` (`16 kHz` standardized raw waveforms)  
**Outreach Templates & Emails:** See [datarequest.md](file:///c:/0_fyp/project_fyp/audio_papers/asking_for_request_for_dataset/datarequest.md)

---

## 1. Current Active Dataset Baseline (`1 + 2 + 4` Combined)

Our local preprocessed corpus (`data_processed_combined`, `9,744` chunks across 3 open patient-labeled stethoscope cohorts) already integrates:
1. **ICBHI 2017:** `3,957` chunks (`26` Healthy pts / `139` chunks, `64` COPD pts / `3,450` chunks, `6` Pneumonia pts / `148` chunks, `220` Others) — Devices: `Meditron`, `AKGC417L`, `Litt3200`, `LittC2SE`.
2. **KAUH (Fraiwan et al. 2021, Mendeley `10.17632/jwyy9np4gv.3`):** `415` chunks (`35` Healthy pts / `133` chunks, `11` COPD pts / `45` chunks, `5` Pneumonia pts / `21` chunks, `216` Others) — Device: `3M Littmann 3200` (`4 kHz`).
3. **BRACETS (Pessoa et al. 2023, Mendeley `10.17632/f43c7snks5.1` — already downloaded & integrated):** `5,372` chunks (`8` Healthy pts / `986` chunks, `32` COPD pts / `1,769` chunks, `6` Pneumonia pts / `757` chunks, `1,860` Others) — Device: `3M Littmann 3200` (`4 kHz`).

> **Note:** `Respiratory@TR` was deliberately excluded (`12-channel chest vest`, non-stethoscope hardware, `0` Pneumonia).

**Current 3-Class Active Patient Totals (`193` patients):**
* **Healthy:** `69` patients (`1,258` chunks)
* **COPD:** `107` patients (`5,264` chunks)
* **Pneumonia:** `17` patients (`926` chunks)  ← **Primary Generalization Bottleneck**

---

## 2. Strict Inclusion Criteria for External Request Targets

Only external targets passing **all five criteria** were retained for outreach:
1. **Modality:** Real human **chest-wall electronic/digital stethoscope auscultation** of continuous breathing (excludes mobile phone/airborne mics, cough datasets, and manikin simulators like `HLS-CMDS`).
2. **Disease Ground Truth:** Confirmed **patient-level clinical Pneumonia diagnoses** (plus Healthy/COPD where available) — excludes pure acoustic crackle/wheeze datasets or review-only papers.
3. **Patient IDs:** Subject/patient identifiers available so `StratifiedGroupKFold` enforces zero patient leakage.
4. **Hardware / Shortcut Safety:** Must either match our **3M Littmann 3200 (`4 kHz`)** signature OR include both Healthy and diseased cases on that device so `SincNet` cannot learn a single-class microphone shortcut.
5. **Actionable Contact / Access Path:** Verified PI email or formal repository access form (`available upon reasonable request` / restricted Zenodo / institutional DUA).

---

## 3. Verified External Targets Eligible for Data Requests (`6` Groups)

### Target 1 (Tier 1 — Exact Hardware Match): Peking University (PKU) Open Auscultation Dataset
* **Paper:** *"An open auscultation dataset for machine learning-based respiratory diagnosis studies"* (*JASA Express Letters*, Vol. 4, Issue 5, 052001, **May 2024**; PMID: `38717466`)
* **Link:** [https://doi.org/10.1121/10.0025851](https://doi.org/10.1121/10.0025851)
* **Authors & Emails:** Xun Huang (`huangxun@pku.edu.cn`), Xiaoguang Li (`lixiaoguangpuh3@bjmu.edu.cn`), Chengjian Liu (`pku_lcj@pku.edu.cn`), Guanyu Zhou, Sicong Liang, Ruichen Wang
* **Forms / Access:** Email corresponding authors; PKU / PKU Third Hospital **DTA** if required.
* **Dataset Specs & Integration Rule:**
  * `20` hospitalized patients (including **Pneumonia** and **COPD**) recorded using **3M Littmann 3200 at `4 kHz`** — **exact hardware match** to our `KAUH + BRACETS + Littmann ICBHI` data.
  * **Critical Caveat:** Do **not** merge their separate `20` healthy controls (recorded on an *Exagiga ETZ-1A* stethoscope at `44 kHz`) to avoid a device shortcut.

### Target 2 (Tier 1 — Exact Hardware Match): EPFL / LiGHT Lab (`DeepBreath`)
* **Paper:** *"DeepBreath—automated detection of respiratory pathology from lung auscultation in 572 pediatric outpatients across 5 countries"* (*npj Digital Medicine*, Vol. 6, Issue 1, Article 104, **June 2, 2023**)
* **Links:** [https://doi.org/10.1038/s41746-023-00838-3](https://doi.org/10.1038/s41746-023-00838-3) | [GitHub: EPFLiGHT/DeepBreath-NatMed23](https://github.com/EPFLiGHT/DeepBreath-NatMed23)
* **Lead Contact & Email:** Dr. Mary-Anne Hartley (`mary-anne.hartley@epfl.ch`) & the Pneumoscope Study Group
* **Forms / Access:** Email request aligned with pediatric respiratory diagnosis + EPFL **DTA** / consent compliance.
* **Dataset Specs & Integration Rule:**
  * **572 pediatric outpatients** across 5 countries: **29% Healthy controls**, **71% pathological** (**Pneumonia**, wheezing disorders/bronchitis/asthma, bronchiolitis), recorded at 8 chest sites with explicit patient IDs.
  * **Hardware:** **3M Littmann 3200 at `4,000 Hz`, 16-bit (`Bell` filter mode)** — same stethoscope and sample rate as our active pipeline. *(Account for pediatric domain + Bell low-frequency emphasis during cross-validation.)*

### Target 3 (Tier 2): Shanghai Jiao Tong University (`SPRSound`)
* **Paper:** *"SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database"* (*IEEE TBioCAS*, Vol. 16, No. 5, pp. 867–881, **Oct. 2022**)
* **Links:** [https://doi.org/10.1109/TBCAS.2022.3204910](https://doi.org/10.1109/TBCAS.2022.3204910) | [GitHub: SJTU-YONGFU-RESEARCH-GRP/SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound)
* **Contacts & Emails:** Prof. Yong Lian (`yong.lian@sjtu.edu.cn`), Dr. Qing Zhang (`zhangqing_1996@sjtu.edu.cn`)
* **Forms / Access:** `.wav` files are already public on GitHub; email to request **patient diagnosis mapping CSV/Excel** + SJTU **DTA** if required.
* **Dataset Specs & Integration Rule:**
  * **292 pediatric participants** (ages 1 month–18 years), **2,683 `.wav` files**, `Yunting Model II` stethoscope (`8 kHz`), explicit patient IDs in filenames (`[PatientID]_[Age]_[Gender]_[Loc]_[Rec].wav`).
  * Public JSONs have only acoustic events (`Normal`, `CAS`, `DAS`, etc.) — requires their clinical diagnosis table before using for disease classification.

### Target 4 (Tier 2): Jimma University Medical Center (JUMC — Tessema et al.)
* **Paper:** *"Acquisition and Classification of Lung Sounds for Improving the Efficacy of Auscultation Diagnosis of Pulmonary Diseases"* (*Medical Devices: Evidence and Research*, Vol. 15, pp. 89–102, **April 2022**)
* **Link:** [https://doi.org/10.2147/MDER.S362407](https://doi.org/10.2147/MDER.S362407)
* **Authors & Emails:** Hundessa Daba Nemomssa (`hundedb@gmail.com`), Gizeaddis Lamesgin Simegn (`gizeaddis.lamesgin@ju.edu.et`), Biruk Abera Tessema (`biruk.abera@haramaya.edu.et`)
* **Forms / Access:** Email corresponding author ("available from the corresponding author on reasonable request").
* **Dataset Specs & Integration Rule:**
  * **47 hospital participants** recorded on a custom electronic stethoscope covering **all 3 target classes**: **Pneumonia (`4` pts, 23 signals)**, **COPD (`6` pts, 15 signals)**, **Healthy (`6` pts, 30 signals)**, plus Asthma (`9`), Bronchiectasis (`6`), LRTI (`7`), Bronchiolitis (`6`), URTI (`3`).

### Target 5 (Tier 2): MSCAD — Medsensio-Sanolla Cardiopulmonary Auscultation Dataset
* **Record:** Medsensio-Sanolla Cardiopulmonary Auscultation Dataset / PyXy Consortium Anonymised Lung & Heart Sound Database (**May 19, 2023; updated Jan 18, 2024**)
* **Link:** [https://doi.org/10.5281/zenodo.7857970](https://doi.org/10.5281/zenodo.7857970)
* **Contacts & Emails:** PyXy Consortium (Medsensio AS, Sanolla Ltd., Rudolf Riester GmbH, Helgeland Hospital Trust) — `support@medsens.io`, `sales@medsens.io`
* **Forms / Access:** Submit Zenodo **"Request Access"** form at DOI URL + GDPR non-commercial academic follow-up email.
* **Dataset Specs & Integration Rule:**
  * Digital/infrasound stethoscopes (`Sanolla VoqX/PyXy`, `Riester ri-sonic`); covers COPD, Pneumonia, COVID-19, and Healthy baselines. Verify exact Pneumonia sample size once approved.

### Target 6 (Tier 2 — Slow Formal DUA): Johns Hopkins / IVAC (`PERCH` Study)
* **Papers:**
  * *"Digitally recorded and remotely classified lung auscultation compared with conventional stethoscope classifications among children aged 1–59 months enrolled in the Pneumonia Etiology Research for Child Health (PERCH) case–control study"* (*BMJ Open Respiratory Research*, Vol. 9, Issue 1, e001144, **May 16, 2022**; DOI: [10.1136/bmjresp-2021-001144](https://doi.org/10.1136/bmjresp-2021-001144))
  * *"Listening panel agreement and characteristics of lung sounds digitally recorded from children aged 1–59 months enrolled in the Pneumonia Etiology Research for Child Health (PERCH) case-control study"* (*BMJ Open Respiratory Research*, 2017; DOI: [10.1136/bmjresp-2017-000193](https://doi.org/10.1136/bmjresp-2017-000193))
* **Contacts & Emails:** Dr. Eric D. McCollum (`emccoll3@jhmi.edu`), Dr. Maria Deloria Knoll (`mknoll@jhsph.edu`), *(Projahnmo Bangladesh option: Prof. Mounya Elhilali, `mounya@jhu.edu`)*
* **Forms / Access:** Formal Johns Hopkins / IVAC **Research Proposal + Institutional DUA** (slow review timeline).
* **Dataset Specs:** **4,000+ pediatric subjects** (1–59 months) across 7 LMIC sites with WHO severe pneumonia, CXR confirmation, and healthy controls.

---

## 4. Comparative Feasibility Matrix

| Dataset | Institutions | Pneumonia + Healthy? | Stethoscope Hardware | Access / Form Required | Fit for `1+2+4` (`SincNet + Mamba-3`) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **PKU (2024)** | Peking Univ. / PKU 3rd Hosp. | **Yes** (`20` inpts: Pneumonia/COPD) | **3M Littmann 3200 (`4 kHz`)** | Email + DTA | ⭐⭐⭐⭐⭐ (**5/5** — Exact hardware match) |
| **DeepBreath (2023)** | EPFL / LiGHT Lab | **Yes** (`572` pts: ~29% Healthy, Pneumonia, etc.) | **3M Littmann 3200 (`4 kHz`, Bell)** | Email + EPFL DTA | ⭐⭐⭐⭐⭐ (**5/5** — Exact hardware match, pediatric) |
| **SPRSound (2022)** | SJTU / SCMC | **On CSV Request** (`292` pediatric pts) | `Yunting II` (`8 kHz`) | GitHub audio + Email for CSV | ⭐⭐⭐⭐ (**4/5** — Pediatric, different stetho) |
| **JUMC (2022)** | Jimma Univ. (Ethiopia) | **Yes** (`4` Pneum, `6` COPD, `6` Healthy) | Custom e-stethoscope | Email request | ⭐⭐⭐⭐ (**4/5** — All 3 classes on 1 device, small) |
| **MSCAD (2023–24)** | Medsensio / PyXy | **Yes** (COPD, Pneumonia, Healthy) | `Sanolla VoqX` / `Riester` | Zenodo Access Form + Email | ⭐⭐⭐ (**3/5** — GDPR gated, new hardware) |
| **PERCH (2017/22)** | Johns Hopkins / IVAC | **Yes** (`4,000+` pediatric) | Digital stethoscope | Proposal + JHU DUA | ⭐⭐⭐ (**3/5** — Slow approval, pediatric) |

---

## 5. Strategic Outreach Execution Plan

1. **Immediate Wave (Send Today):** Email **PKU** (`Target 1`), **DeepBreath / EPFL** (`Target 2`), and **SPRSound / SJTU** (`Target 3`) using the vetted templates in [datarequest.md](file:///c:/0_fyp/project_fyp/audio_papers/asking_for_request_for_dataset/datarequest.md).
2. **Secondary Wave (This Week):** Email **Jimma Univ.** (`Target 4`) and submit the **Zenodo Request Access form** for **MSCAD** (`Target 5`).
3. **Optional Long-Lead Wave:** Submit **PERCH** (`Target 6`) inquiry only if project schedule accommodates a multi-week DUA process.
