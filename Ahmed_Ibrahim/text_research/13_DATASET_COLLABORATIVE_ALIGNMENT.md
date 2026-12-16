# REALISTIC DATASET STRATEGY FOR MULTIMODAL COLLABORATION

## 1. The "Small Language Model" (SLM) Size Paradox Explained
- In Cloud AI Research (OpenAI, Meta, Google):
  - A 70B to 405B parameter model (LLaMA-70B, GPT-4) is called an "LLM" (Large Language Model).
  - In that world, a 7B or 8B model (like Meerkat-7B or Mistral-7B) is called an "SLM" (Small Language Model).
- In Our Edge Multi-Modal GPU Reality:
  - A 7B parameter model takes 14 Gigabytes of VRAM in FP16 (or ~4 GB in INT4).
  - In our FYP, our local GPU must run THREE modalities simultaneously:
    1. Vision: Chest X-ray 2D Vision Transformer / CNN
    2. Audio: Stethoscope Mel-spectrogram CNN
    3. Text: Clinical Symptoms Transformer
  - If the text model alone takes 4 GB to 14 GB of VRAM, the GPU crashes with Out-Of-Memory (OOM), leaving zero VRAM for Vision or Audio!
  - Therefore, for our multimodal pipeline to collaborate on our GPU, our text model must be an **Ultra-Compact Micro-Transformer (~2.5M parameters, ~700 KB in W1.58A8)**.

---

## 2. Comparing Paper 3 vs. Paper 4 Datasets

### Paper 3 Dataset (Meerkat: MedQA, PubMedQA, MedMCQA)
- What it contains: Multiple-choice medical board examination questions (USMLE) and textbook excerpts.
- Input Format: Long narrative clinical exam vignettes followed by 4 multiple-choice options (A, B, C, D) testing medical theory (e.g., pharmacology, biochemistry, genetics).
- Can we use it directly for frontline triage?
  - NO for the final triage model: A frontline triage nurse does not answer USMLE multiple-choice questions; they record vital signs and symptoms.
  - BUT YES for the Teacher: ClinicalBERT and PubMedBERT were already pretrained on PubMed and medical literature. That medical knowledge is already baked into our teacher model.

### Paper 4 Dataset (TIMCI Primary Care Cohort)
- What it contains: Over 100,000 real pediatric patient clinic visits across primary care facilities in India, Kenya, Senegal, and Tanzania.
- Input Format: Digital checklist of frontline vitals (respiratory rate, SpO2 pulse oximetry, fever duration, chest indrawing, stridor).
- Can we use it?
  - YES for the Token Schema: It dictates our exact 32-token vocabulary.

---

## 3. The Multimodal Collaborative Reality: The 4 Common Classes
In our FYP, all three modalities must work collaboratively to produce a unified patient diagnosis.

Look at the labels of the other two modalities:
- Audio Modality (ICBHI / KAUH Dataset): Labeled for Healthy, Pneumonia, COPD, URTI / Bronchiectasis.
- Vision Modality (Pediatric Chest X-Ray / Kermany Cell 2018): Labeled for Normal, Bacterial Pneumonia, Viral Pneumonia.

If the Text dataset is trained on USMLE multiple-choice questions (A, B, C, D), it CANNOT collaborate or fuse with Audio and Vision!

To achieve multimodal collaboration, all three modalities must output representations for the **SAME 4 TARGET CLASSES**:
- Class 0: Healthy / Normal
- Class 1: Pneumonia
- Class 2: Chronic Obstructive Pulmonary Disease (COPD)
- Class 3: Other Respiratory Abnormality

---

## 4. The Master Dataset Solution: MIMIC-IV-ED with TIMCI Schema
To solve both requirements (frontline checklist inputs AND collaborative 4-class respiratory labels), we use:

MIMIC-IV-ED (Filtered Respiratory Cohort, ~42,500 patient encounters):
1. Input Features: Frontline triage vitals (SpO2, respiratory rate, temperature) + chief complaints (cough, dyspnea, fever), structured according to the TIMCI token schema.
2. Ground-Truth Labels: Official ICD-9 and ICD-10 diagnostic codes mapped directly to our 4 collaborative classes:
   - Normal: ICD-10 J06.9 / non-respiratory cleared
   - Pneumonia: ICD-10 J18.9, J15, J12; ICD-9 486
   - COPD: ICD-10 J44.0, J44.1, J44.9; ICD-9 496
   - Other Respiratory: Asthma (J45), Acute Bronchitis (J20)

---

## 5. How Both Paper 3 and Paper 4 Contribute to the Final System
We do NOT throw either paper away. They collaborate inside the pipeline:
1. Paper 3's Knowledge: Already lives inside our pretrained ClinicalBERT teacher model (pretrained on PubMed / clinical text).
2. Paper 4's Schema: Provides the verified frontline triage token dictionary (vitals, danger signs, SpO2).
3. MIMIC-IV-ED: Provides the ~42,500 real emergency triage patient records with the exact 4 collaborative disease labels.
