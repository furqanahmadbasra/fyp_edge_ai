# Master Academic Data Request Dossier: Verified Pneumonia & Healthy Auscultation Datasets

**Last Updated:** 2026-11-27  
**Document Purpose:** Clean, fact-checked academic outreach directory containing **only** verified external lung auscultation datasets eligible for email/portal requests for our Final Year Project (FYP). Invalid, commercial-only, non-stethoscope, sound-event-only, or wrong-DOI targets have been removed.  
**Target Architecture:** Raw 1D Waveform Classifier (`SincNet 100–2,000 Hz + 1D-CNN + Mamba-3`, `16 kHz` target / `4 kHz+` input)  
**Active Local Baseline (`1+2+4` Combined):** `ICBHI 2017 + KAUH + BRACETS` (`9,744` chunks; `193` 3-class patients: **Healthy `69` (`1,258` chunks)**, **COPD `107` (`5,264` chunks)**, **Pneumonia `17` (`926` chunks)**)  
**Primary Bottleneck:** Pneumonia patient scarcity (`17` patients) and hardware-safe expansion without introducing device shortcuts.

---

## Table of Contents
1. [Outreach Rules & Shortcut Safety Rules](#1-outreach-rules--shortcut-safety-rules)
2. [Master Target Directory (At-a-Glance)](#2-master-target-directory-at-a-glance)
3. [Target 1 (Tier 1): Peking University (PKU) Open Auscultation Dataset](#3-target-1-tier-1-peking-university-pku-open-auscultation-dataset)
4. [Target 2 (Tier 1): EPFL / LiGHT Lab — DeepBreath Pediatric Cohort](#4-target-2-tier-1-epfl--light-lab--deepbreath-pediatric-cohort)
5. [Target 3 (Tier 2): Shanghai Jiao Tong University (SJTU) — SPRSound Diagnosis Labels](#5-target-3-tier-2-shanghai-jiao-tong-university-sjtu--sprsound-diagnosis-labels)
6. [Target 4 (Tier 2): Jimma University Medical Center (JUMC) Pulmonary Dataset](#6-target-4-tier-2-jimma-university-medical-center-jumc-pulmonary-dataset)
7. [Target 5 (Tier 2): MSCAD — Medsensio-Sanolla Cardiopulmonary Dataset](#7-target-5-tier-2-mscad--medsensio-sanolla-cardiopulmonary-dataset)
8. [Target 6 (Tier 2 — Slow DUA): Johns Hopkins / IVAC — PERCH Study](#8-target-6-tier-2--slow-dua-johns-hopkins--ivac--perch-study)
9. [Pre-Flight Checklist](#9-pre-flight-checklist)

---

## 1. Outreach Rules & Shortcut Safety Rules

1. **Send from your Official University Email (`.edu` / `.edu.pk`):** Medical PIs routinely ignore personal Gmail/Outlook requests.
2. **Always CC Your Project Supervisor:** Including your faculty supervisor on CC significantly raises response rates.
3. **Avoid Microphone Shortcuts (`SincNet` Guardrail):** Never request or merge a **Healthy-only** subset recorded on an unseen stethoscope model (for example, PKU's `ETZ-1A` healthy volunteers). Only merge audio that either matches our **3M Littmann 3200 (`4 kHz`)** hardware or includes both Healthy and diseased subjects on that hardware.
4. **Forms & Agreements:** Be ready to sign an institutional **Data Transfer Agreement (DTA)** or **Data Use Agreement (DUA)** if requested by the host university or IRB.

---

## 2. Master Target Directory (At-a-Glance)

| Priority | Dataset / Institution | Paper Publication Date | Verified Contacts (`To:` / `CC:`) | Access Forms / Procedure | Dataset Info & Stethoscope Match |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **Tier 1 (#1)** | **Peking University (PKU)** | May 2024 | `huangxun@pku.edu.cn`<br>`lixiaoguangpuh3@bjmu.edu.cn`<br>CC: `pku_lcj@pku.edu.cn` | Direct email request; institutional **DTA** if required | **20 hospitalized pts** (Pneumonia, COPD) on **3M Littmann 3200 (`4 kHz`)**. *(Exclude their 20 `ETZ-1A` healthy controls.)* |
| **Tier 1 (#2)** | **EPFL / LiGHT Lab (`DeepBreath`)** | June 2, 2023 | `mary-anne.hartley@epfl.ch` | Direct email inquiry + **EPFL DTA / Consent Compliance** | **572 pediatric outpatients** across 5 countries (**29% Healthy**, **71% Pneumonia / wheezing / bronchiolitis**) on **3M Littmann 3200 (`4 kHz`, 16-bit, Bell)** |
| **Tier 2 (#3)** | **SJTU (`SPRSound`)** | Oct. 2022 | `yong.lian@sjtu.edu.cn`<br>`zhangqing_1996@sjtu.edu.cn` | Audio already public on GitHub; email for **patient diagnosis CSV** + SJTU **DTA** if required | **292 pediatric pts** (1 mo–18 yr), **2,683 `.wav` files** on `Yunting II` stethoscope (`8 kHz`); Pneumonia, Bronchitis, Asthma, Controls |
| **Tier 2 (#4)** | **Jimma Univ. (JUMC)** | April 2022 | `hundedb@gmail.com`<br>`gizeaddis.lamesgin@ju.edu.et`<br>`biruk.abera@haramaya.edu.et` | Direct email ("available upon reasonable request") | **47 pts** on custom e-stethoscope covering all 3 classes: **4 Pneumonia (23 clips)**, **6 COPD (15 clips)**, **6 Healthy (30 clips)** + others |
| **Tier 2 (#5)** | **Medsensio-Sanolla (`MSCAD`)** | May 19, 2023 *(upd. Jan 18, 2024)* | `support@medsens.io`<br>`sales@medsens.io` + Zenodo portal | Click **"Request Access"** on Zenodo (`10.5281/zenodo.7857970`) + GDPR justification | Digital stethoscope (`Sanolla VoqX` / `Riester ri-sonic`) lung & heart sounds: COPD, Pneumonia, COVID-19, Healthy |
| **Tier 2 (#6)** | **Johns Hopkins / IVAC (`PERCH`)** | May 16, 2022 *(2022 / 2017 papers)* | `emccoll3@jhmi.edu`<br>`mknoll@jhsph.edu`<br>*(Projahnmo: `mounya@jhu.edu`)* | Formal **Research Proposal + JHU/IVAC DUA** (slow turnaround: weeks–months) | **4,000+ pediatric participants** (1–59 mo) across 7 LMIC sites; severe pneumonia w/ CXR + community healthy controls |

---

## 3. Target 1 (Tier 1): Peking University (PKU) Open Auscultation Dataset

* **Paper Title:** *"An open auscultation dataset for machine learning-based respiratory diagnosis studies"*
* **Journal:** *JASA Express Letters* (Acoustical Society of America), Vol. 4, Issue 5, 052001
* **Publication Date:** May 2024 *(PubMed PMID: `38717466`)*
* **Verified Link (DOI):** [https://doi.org/10.1121/10.0025851](https://doi.org/10.1121/10.0025851)
* **Authors:** Guanyu Zhou, Chengjian Liu, Xiaoguang Li, Sicong Liang, Ruichen Wang, Xun Huang
* **Contacts & Emails:**
  * **Prof. Xun Huang** (Corresponding Author, Peking University): `huangxun@pku.edu.cn`
  * **Dr. Xiaoguang Li** (Clinical Lead, Peking University Third Hospital): `lixiaoguangpuh3@bjmu.edu.cn`
  * **Chengjian Liu** (First Author / Data Contact, Peking University): `pku_lcj@pku.edu.cn`
* **Required Forms / Process:** Academic email request citing DOI; sign PKU / Peking University Third Hospital **Data Transfer Agreement (DTA)** if requested.
* **Dataset Info & FYP Compatibility:**
  * **Total Cohort:** 40 East Asian participants (`20` hospitalized patients + `20` healthy volunteers).
  * **Hospitalized Patients (`20` pts — REQUEST THIS):** Pulmonary patients including **Pneumonia** and **COPD**, recorded with **3M Littmann Electronic Stethoscope Model 3200 at `4 kHz`** — exact hardware match to our `KAUH`, `BRACETS`, and Littmann `ICBHI` subsets.
  * **Healthy Volunteers (`20` pts — DO NOT MERGE):** Recorded with an *Exagiga Electric ETZ-1A* stethoscope (`44 kHz`). Leave these out of our training/test sets to avoid a device shortcut.

### Email Template 1 (PKU)
```text
To: huangxun@pku.edu.cn, lixiaoguangpuh3@bjmu.edu.cn
CC: pku_lcj@pku.edu.cn, [Supervisor Institutional Email]
Subject: Academic Data Access Request: PKU Open Auscultation Dataset (JASA Express Lett. 2024, DOI: 10.1121/10.0025851)

Dear Prof. Xun Huang and Dr. Xiaoguang Li,

I hope this email finds you well.

My name is [Your Full Name], an undergraduate researcher in the Department of [Your Department] at [Your University Name], working under the academic supervision of Prof. [Supervisor Full Name] (CC'd). For our Final Year Project (FYP), we are developing a deep learning framework for computerized respiratory disease diagnosis using raw 1D auscultation waveforms (SincNet and Mamba state-space architectures).

We studied with great appreciation your publication, "An open auscultation dataset for machine learning-based respiratory diagnosis studies," in JASA Express Letters (Vol. 4, Issue 5, 052001, May 2024; DOI: 10.1121/10.0025851). In our own benchmarks combining public 3M Littmann 3200 cohorts, we observed the exact same severe underrepresentation of pneumonia cases relative to COPD highlighted in your paper.

As noted in your publication's Data Availability statement ("available from the corresponding author upon reasonable request"), we respectfully request academic access to:
1. The auscultation audio recordings (.wav) of the 20 hospitalized patients collected via the 3M Littmann Electronic Stethoscope Model 3200 (sampled at 4 kHz).
2. The corresponding anonymized clinical annotation metadata table specifying participant IDs, confirmed clinical diagnoses (e.g., Pneumonia, COPD), and chest recording locations.

We formally provide the following commitments:
1. Strict Non-Commercial Academic Use: Used solely for our university Final Year Project.
2. Data Security: Stored securely on password-protected institutional workstations with zero redistribution.
3. Citation & Attribution: Your JASA Express Letters publication will be prominently cited in our thesis and any resulting manuscripts.
4. Institutional Forms / DTA: My supervisor and I are prepared to complete and sign any Data Transfer Agreement (DTA) required by Peking University or Peking University Third Hospital immediately.

Thank you very much for your time and consideration.

Sincerely,

[Your Full Name]
Final Year Undergraduate Researcher, Department of [Your Department]
[Your University Name] | Email: [Your University Email]

Prof. [Supervisor Full Name]
[Supervisor Academic Title], Department of [Your Department]
[Your University Name] | Email: [Supervisor Institutional Email]
```

---

## 4. Target 2 (Tier 1): EPFL / LiGHT Lab — DeepBreath Pediatric Cohort

* **Paper Title:** *"DeepBreath—automated detection of respiratory pathology from lung auscultation in 572 pediatric outpatients across 5 countries"*
* **Journal:** *npj Digital Medicine*, Vol. 6, Issue 1, Article 104
* **Publication Date:** June 2, 2023
* **Verified Links:**
  * Paper (DOI): [https://doi.org/10.1038/s41746-023-00838-3](https://doi.org/10.1038/s41746-023-00838-3)
  * Official GitHub (Code & Access Policy): [https://github.com/EPFLiGHT/DeepBreath-NatMed23](https://github.com/EPFLiGHT/DeepBreath-NatMed23)
* **Authors:** J. Heitmann, A. Glangetas, J. Doenz, J. Dervaux, D. M. Shama, D. H. Garcia, M. R. Benissa, A. Cantais, A. Perez, D. Müller, T. Chavdarova, I. Ruchonnet-Métrailler, J. N. Siebert, L. Lacroix, M. Jaggi, A. Gervaix, Mary-Anne Hartley, & the Pneumoscope Study Group
* **Contact & Email:**
  * **Dr. Mary-Anne Hartley** (Corresponding Author, EPFL Intelligent Global Health / LiGHT Lab): `mary-anne.hartley@epfl.ch`
* **Required Forms / Process:** Academic email request aligned with pediatric respiratory diagnostic research; subject to informed-consent restrictions and any EPFL / multi-site **Data Transfer Agreement (DTA)**.
* **Dataset Info & FYP Compatibility:**
  * **Total Cohort:** **572 pediatric outpatients** across 5 countries (Switzerland, Brazil, Senegal, Cameroon, Morocco).
  * **Labels:** **29% Healthy controls** (`~166` subjects) and **71% pathological** (**Pneumonia**, wheezing disorders/bronchitis/asthma, bronchiolitis), recorded at 8 thoracic sites per patient with **explicit patient IDs**.
  * **Hardware & Format:** **3M Littmann 3200 electronic stethoscope at `4,000 Hz`, 16-bit (`Bell` filter mode via StethAssist v1.3)** — **100% hardware-matched** to KAUH, BRACETS, and Littmann ICBHI. *(Note: Pediatric population and `Bell` filter emphasis `20–200 Hz` require attention during cross-cohort validation.)*

### Email Template 2 (`DeepBreath` — EPFL)
```text
To: mary-anne.hartley@epfl.ch
CC: [Supervisor Institutional Email]
Subject: Academic Data Access Inquiry: DeepBreath Pediatric Auscultation Dataset (npj Digital Medicine 2023, DOI: 10.1038/s41746-023-00838-3)

Dear Dr. Mary-Anne Hartley,

I hope this email finds you well.

My name is [Your Full Name], an undergraduate researcher in the Department of [Your Department] at [Your University Name], working under the academic supervision of Prof. [Supervisor Full Name] (CC'd). For our Final Year Project, we are developing deep learning models (SincNet + Mamba state-space architectures) for automated pneumonia screening from raw 4 kHz 3M Littmann 3200 chest auscultation audio.

We read with great admiration your study in npj Digital Medicine ("DeepBreath—automated detection of respiratory pathology from lung auscultation in 572 pediatric outpatients across 5 countries", June 2023; DOI: 10.1038/s41746-023-00838-3). Because our current pipeline combines public 3M Littmann 3200 datasets (ICBHI, KAUH, and BRACETS), we suffer from severe pneumonia patient scarcity (only 17 pneumonia patients globally across those cohorts).

As noted in your publication and official repository (EPFLiGHT/DeepBreath-NatMed23) that anonymized data may be made available upon reasonable request where aligned with pediatric respiratory diagnostic research, we respectfully inquire about the procedure and required institutional agreements to request an anonymized research subset (specifically confirmed Pneumonia cases and Healthy controls) for non-commercial university thesis research.

We formally commit to:
1. Strict Non-Commercial Research Use: Solely for university undergraduate thesis work.
2. Ethical & Security Compliance: Encrypted local university storage with zero sharing or redistribution.
3. Institutional Agreements: Prompt execution of any EPFL Data Transfer Agreement (DTA) or ethics forms required.
4. Full Attribution: Prominent citation of your npj Digital Medicine publication.

Thank you very much for your time, consideration, and impactful work in global respiratory health.

Sincerely,

[Your Full Name]
Final Year Undergraduate Researcher, Department of [Your Department]
[Your University Name] | Email: [Your University Email]

Prof. [Supervisor Full Name]
[Supervisor Academic Title], Department of [Your Department]
[Your University Name] | Email: [Supervisor Institutional Email]
```

---

## 5. Target 3 (Tier 2): Shanghai Jiao Tong University (SJTU) — SPRSound Diagnosis Labels

* **Paper Title:** *"SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database"*
* **Journal:** *IEEE Transactions on Biomedical Circuits and Systems (TBioCAS)*, Vol. 16, No. 5, pp. 867–881
* **Publication Date:** October 2022
* **Verified Links:**
  * Paper (DOI): [https://doi.org/10.1109/TBCAS.2022.3204910](https://doi.org/10.1109/TBCAS.2022.3204910)
  * Public Audio Repo: [https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound)
* **Contacts & Emails:**
  * **Prof. Yong Lian** (Corresponding Author, IEEE Fellow, Chair Professor, SJTU): `yong.lian@sjtu.edu.cn`
  * **Dr. Qing Zhang** (Lead Author, Yongfu Research Group, SJTU): `zhangqing_1996@sjtu.edu.cn`
* **Required Forms / Process:** Audio `.wav` files are already downloadable from GitHub; email to request the **patient-level clinical diagnosis CSV/Excel table** + sign an SJTU **DTA** if required.
* **Dataset Info & FYP Compatibility:**
  * **Total Cohort:** **292 pediatric participants** (ages 1 month – 18 years), **2,683 `.wav` records**, **9,089 annotated respiratory events**.
  * **Hardware & Filenames:** *Yunting Model II* electronic stethoscope (`8 kHz`, mono `.wav`). Every filename encodes `[PatientID]_[Age]_[Gender]_[Location]_[RecNum].wav`.
  * **Caveat:** Public JSONs only contain acoustic event tags (`Normal`, `CAS`, `DAS`, `Wheeze`, `Crackle`, etc.) — **do NOT use `record_annotation == "Normal"` as patient-level Healthy without obtaining their clinical diagnosis sheet.** Also pediatric-only (`0 COPD`, unseen `Yunting II` device), so monitor cross-domain effects.

### Email Template 3 (`SPRSound` — SJTU)
```text
To: yong.lian@sjtu.edu.cn, zhangqing_1996@sjtu.edu.cn
CC: [Supervisor Institutional Email]
Subject: Academic Inquiry: Patient Diagnosis Mapping for SPRSound Database (IEEE TBioCAS 2022, DOI: 10.1109/TBCAS.2022.3204910)

Dear Prof. Yong Lian and Dr. Qing Zhang,

I hope this email finds you well.

My name is [Your Full Name], an undergraduate researcher in the Department of [Your Department] at [Your University Name], working under the supervision of Prof. [Supervisor Full Name] (CC'd). For our Final Year Project, we are developing deep learning models for automated respiratory disease screening using raw 1D chest auscultation audio.

We have studied your open-source database and IEEE TBioCAS publication, "SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database" (Vol. 16, No. 5, Oct. 2022; DOI: 10.1109/TBCAS.2022.3204910), and we have already downloaded the .wav recordings and JSON event annotations from your official GitHub repository.

In our project, we evaluate patient-level disease diagnosis (Pneumonia vs. Healthy controls). Since the public challenge repository provides event- and record-level adventitious sound tags (Normal, CAS, DAS, wheezes, fine/coarse crackles), we would be deeply grateful if you could share the anonymized patient-level clinical diagnosis mapping table (a lightweight CSV or Excel file linking participant IDs to clinical diagnoses such as Pneumonia, Bronchitis, Asthma, or Healthy controls) for academic research use.

We emphasize that no audio file transfers are needed, as we already obtained the audio from GitHub. We formally commit to strict non-commercial academic use, confidential local storage without redistribution, prominent citation of your IEEE TBioCAS paper, and signing any required SJTU Data Transfer Agreement (DTA).

Thank you very much for your time and support.

Warm regards,

[Your Full Name]
Final Year Undergraduate Researcher, Department of [Your Department]
[Your University Name] | Email: [Your University Email]

Prof. [Supervisor Full Name]
[Supervisor Academic Title], Department of [Your Department]
[Your University Name] | Email: [Supervisor Institutional Email]
```

---

## 6. Target 4 (Tier 2): Jimma University Medical Center (JUMC) Pulmonary Dataset

* **Paper Title:** *"Acquisition and Classification of Lung Sounds for Improving the Efficacy of Auscultation Diagnosis of Pulmonary Diseases"*
* **Journal:** *Medical Devices: Evidence and Research*, Vol. 15, pp. 89–102
* **Publication Date:** April 2022
* **Verified Link (DOI):** [https://doi.org/10.2147/MDER.S362407](https://doi.org/10.2147/MDER.S362407)
* **Authors & Institutional Contacts:**
  * **Hundessa Daba Nemomssa** (Corresponding Author, Jimma Institute of Technology, Jimma University): `hundedb@gmail.com`
  * **Gizeaddis Lamesgin Simegn** (Jimma Institute of Technology, Jimma University): `gizeaddis.lamesgin@ju.edu.et`
  * **Biruk Abera Tessema** (Jimma University / Haramaya University): `biruk.abera@haramaya.edu.et`
* **Required Forms / Process:** Direct academic email request ("The datasets used and/or analyzed during the current study are available from the corresponding author on reasonable request").
* **Dataset Info & FYP Compatibility:**
  * **Total Cohort (`JUMC` Hospital):** **47 participants** covering all 3 of our target classes on the same custom-built electronic stethoscope:
    * **Pneumonia:** `4` patients (`23` lung sound signals)
    * **COPD:** `6` patients (`15` lung sound signals)
    * **Healthy:** `6` participants (`30` lung sound signals)
    * *Others:* Asthma (`9` pts / `60` signals), Bronchiectasis (`6` / `49`), LRTI (`7` / `48`), Bronchiolitis (`6` / `47`), URTI (`3` / `15`).
  * **Why useful / Caveat:** Includes **Healthy + COPD + Pneumonia** recorded on the same stethoscope (avoiding a single-class device shortcut), though the Pneumonia subset is small (`4` patients) and uses custom hardware.

### Email Template 4 (`JUMC` — Tessema et al.)
```text
To: hundedb@gmail.com, gizeaddis.lamesgin@ju.edu.et, biruk.abera@haramaya.edu.et
CC: [Supervisor Institutional Email]
Subject: Academic Data Request: JUMC Pulmonary Lung Sound Dataset (Med. Devices 2022, DOI: 10.2147/MDER.S362407)

Dear Dr. Hundessa Daba Nemomssa, Dr. Gizeaddis Lamesgin Simegn, and Dr. Biruk Abera Tessema,

I hope this email finds you well.

My name is [Your Full Name], an undergraduate researcher in the Department of [Your Department] at [Your University Name], working under the supervision of Prof. [Supervisor Full Name] (CC'd). For our Final Year Project, we are developing raw-waveform deep learning models (SincNet + Mamba-3) for 3-class respiratory diagnosis (Healthy, COPD, and Pneumonia) from electronic stethoscope recordings.

We read with great interest your 2022 study in Medical Devices: Evidence and Research, "Acquisition and Classification of Lung Sounds for Improving the Efficacy of Auscultation Diagnosis of Pulmonary Diseases" (Vol. 15, pp. 89–102; DOI: 10.2147/MDER.S362407). Your Jimma University Medical Center cohort uniquely contains confirmed Pneumonia, COPD, and Healthy controls captured on the same electronic stethoscope.

In accordance with your publication's Data Availability statement ("available from the corresponding author on reasonable request"), we respectfully request academic access to your de-identified JUMC lung sound recordings (.wav) and participant-level diagnosis metadata table.

We formally commit to strict non-commercial university research use, secure local storage with zero redistribution, prominent citation of your paper, and signing any required institutional form.

Thank you very much for your time and consideration.

Sincerely,

[Your Full Name]
Final Year Undergraduate Researcher, Department of [Your Department]
[Your University Name] | Email: [Your University Email]

Prof. [Supervisor Full Name]
[Supervisor Academic Title], Department of [Your Department]
[Your University Name] | Email: [Supervisor Institutional Email]
```

---

## 7. Target 5 (Tier 2): MSCAD — Medsensio-Sanolla Cardiopulmonary Dataset

* **Dataset Title:** *Medsensio-Sanolla Cardiopulmonary Auscultation Dataset (MSCAD)* / PyXy Consortium Anonymised Lung and Heart Sound Recordings Database
* **Contributors:** PyXy Consortium (Medsensio AS, Sanolla Ltd., Rudolf Riester GmbH, Helgeland Hospital Trust, Philonmed GmbH, Benevit Holding GmbH, Natali Ltd.)
* **Publication / Update Dates:** Published May 19, 2023; Updated January 18, 2024
* **Verified Link (Restricted Zenodo Record):** [https://doi.org/10.5281/zenodo.7857970](https://doi.org/10.5281/zenodo.7857970)
* **Contacts & Emails:** `support@medsens.io`, `sales@medsens.io` (Medsensio AS, Gaustadalléen 21, 0349 Oslo, Norway)
* **Required Forms / Process:**
  1. Log into Zenodo with your academic account and submit the **"Request Access"** form directly on [https://doi.org/10.5281/zenodo.7857970](https://doi.org/10.5281/zenodo.7857970).
  2. Follow up via email (`support@medsens.io`) stating your non-commercial academic FYP scope and GDPR compliance.
* **Dataset Info & FYP Compatibility:**
  * **Hardware & Modalities:** Digital/infrasound stethoscopes (**Sanolla VoqX/PyXy** and **Riester ri-sonic**) recording chest lung & heart sounds paired with clinical metadata (vital signs, medications, medical history).
  * **Clinical Scope:** Covers **COPD, Pneumonia, COVID-19, and Healthy** baselines. *(Verify exact Pneumonia subject count & usable sampling specs once Zenodo access is approved.)*

### Email Template 5 (`MSCAD` Follow-Up to Zenodo Access Form)
```text
To: support@medsens.io, sales@medsens.io
CC: [Supervisor Institutional Email]
Subject: Academic Access Request Follow-Up: Medsensio-Sanolla Auscultation Dataset (Zenodo DOI: 10.5281/zenodo.7857970)

Dear Medsensio / PyXy Consortium Team,

I hope this email finds you well.

My name is [Your Full Name], a final-year undergraduate researcher in the Department of [Your Department] at [Your University Name], working under the supervision of Prof. [Supervisor Full Name] (CC'd). We have submitted an access request via Zenodo for the Medsensio-Sanolla Cardiopulmonary Auscultation Dataset (DOI: 10.5281/zenodo.7857970).

Our Final Year Project investigates raw-waveform deep learning architectures (SincNet + Mamba-3) for automated screening of Pneumonia, COPD, and Healthy lung auscultation sounds.

We formally confirm that any approved access will be restricted to non-commercial academic thesis research on encrypted university machines, with strict GDPR-compliant confidentiality, zero redistribution, and full attribution to the PyXy consortium. Please let us know if any additional institutional form or DUA is required to process our Zenodo request.

Thank you very much for your time and support.

Sincerely,

[Your Full Name]
Final Year Undergraduate Researcher, Department of [Your Department]
[Your University Name] | Email: [Your University Email]

Prof. [Supervisor Full Name]
[Supervisor Academic Title], Department of [Your Department]
[Your University Name] | Email: [Supervisor Institutional Email]
```

---

## 8. Target 6 (Tier 2 — Slow DUA): Johns Hopkins / IVAC — PERCH Study

* **Primary Auscultation Paper:** *"Digitally recorded and remotely classified lung auscultation compared with conventional stethoscope classifications among children aged 1–59 months enrolled in the Pneumonia Etiology Research for Child Health (PERCH) case–control study"* (*BMJ Open Respiratory Research*, Vol. 9, Issue 1, e001144 — **Published May 16, 2022**; DOI: [10.1136/bmjresp-2021-001144](https://doi.org/10.1136/bmjresp-2021-001144))
* **Validation Paper:** *"Listening panel agreement and characteristics of lung sounds digitally recorded from children aged 1–59 months enrolled in the Pneumonia Etiology Research for Child Health (PERCH) case-control study"* (*BMJ Open Respiratory Research*, 2017; DOI: [10.1136/bmjresp-2017-000193](https://doi.org/10.1136/bmjresp-2017-000193))
* **Authors / Clinical PIs:** Daniel E. Park, ..., Mounya Elhilali, Maria Deloria Knoll, Eric D. McCollum
* **Contacts & Emails:**
  * **Dr. Eric D. McCollum, MD, MPH** (Johns Hopkins Medicine, Lead Auscultation Investigator): `emccoll3@jhmi.edu`
  * **Dr. Maria Deloria Knoll, PhD** (IVAC / Johns Hopkins Bloomberg School of Public Health): `mknoll@jhsph.edu`
  * *(Optional for JHU/Projahnmo Bangladesh field study)* **Prof. Mounya Elhilali** (Johns Hopkins ECE): `mounya@jhu.edu`
* **Required Forms / Process:** Formal academic **Research Proposal + Institutional Data Use Agreement (DUA)** through Johns Hopkins / IVAC. *(Expect weeks to months for governance review; only worth pursuing if timeline permits.)*
* **Dataset Info & FYP Compatibility:**
  * **Cohort:** **4,000+ pediatric participants** aged 1–59 months across 7 LMIC sites presenting with WHO-defined severe pneumonia alongside age-matched community healthy controls, confirmed by standardized Chest X-Ray (CXR) and international listening panel review.
  * **Caveat:** Pediatric-only (1–59 months), `0` adult COPD, slow institutional DUA turnaround.

### Email Template 6 (`PERCH` — Johns Hopkins / IVAC)
```text
To: emccoll3@jhmi.edu, mknoll@jhsph.edu
CC: [Supervisor Institutional Email]
Subject: Non-Commercial Academic Data Access Inquiry: PERCH Digital Auscultation Sub-Study (DOI: 10.1136/bmjresp-2021-001144)

Dear Dr. McCollum and Dr. Deloria Knoll,

I hope this email finds you well.

I am writing on behalf of our academic research team at [Your University Name], where I am completing my senior undergraduate thesis in the Department of [Your Department] under the supervision of Prof. [Supervisor Full Name] (CC'd). Our research focuses on automated deep learning screening for pneumonia from raw digital stethoscope audio.

As demonstrated in your publications in BMJ Open Respiratory Research (DOI: 10.1136/bmjresp-2021-001144; DOI: 10.1136/bmjresp-2017-000193), the PERCH digital auscultation substudy represents the benchmark cohort for radiographically confirmed childhood pneumonia and community healthy control lung recordings.

We would like to formally inquire about the current application portal, research proposal guidelines, and Data Use Agreement (DUA) requirements for requesting an anonymized academic research subset of digital stethoscope audio recordings (.wav) and diagnostic metadata from the PERCH substudy for strictly non-commercial thesis research.

Thank you very much for your time, guidance, and leadership in pediatric respiratory health.

Respectfully yours,

[Your Full Name]
Final Year Undergraduate Researcher, Department of [Your Department]
[Your University Name] | Email: [Your University Email]

Prof. [Supervisor Full Name]
[Supervisor Academic Title], Department of [Your Department]
[Your University Name] | Email: [Supervisor Institutional Email]
```

---

## 9. Pre-Flight Checklist

- [ ] Send from your official `.edu` / university student email address (never personal Gmail).
- [ ] CC your FYP supervisor's official university email on every request.
- [ ] Replace all `[Bracketed Placeholders]` before sending.
- [ ] **Send Today:** Target 1 (`PKU`), Target 2 (`DeepBreath`), and Target 3 (`SPRSound`).
- [ ] **Send / Submit This Week if Needed:** Target 4 (`Jimma Univ.`), Target 5 (`MSCAD` Zenodo "Request Access" form + email), and Target 6 (`PERCH` only if timeline allows multi-week DUA review).
- [ ] **Follow-up:** Wait **10 business days** before sending a polite one-paragraph follow-up on the same thread.
