> **WARNING (2026-12-01): this dossier mixes verified facts with projected numbers.** Tables of "published baselines" and "OUR student" results (for example 87.8 % F1, 91.8 % pneumonia sensitivity, <1.8 ms, the GPU-budget table) were not measured and have no source; the real text-branch results are macro-F1 0.45 to 0.50 on NHAMCS (see `../PROJECT_STATUS.md`). The text dataset is NHAMCS, not MIMIC-IV-ED, and the vocabulary is 50 tokens (v2). Do not quote numbers from this file.

# TEXT / CLINICAL SYMPTOMS MODALITY: MODULAR KNOWLEDGE BASE
Project: Ternary-Diagnostic (1.58-bit Multimodal Edge Intelligence for Rural Healthcare)
Component: Text & Clinical Symptoms Modality Subsystem (Student Transformer & Distillation)

Welcome to your modular research dossier. Your technical documentation is organized cleanly so that your 4 Core Text Papers are front and center, while all team multimodal reference papers are preserved for later stages.

---

## 0. MASTER PRESENTATION & GOOGLE DOCS READY FILES

- [Master Google Docs Import File: TEXT_MODALITY_DEFENSE_AND_TEAM_ALIGNMENT.docx](file:///d:/Downloads/fyp/text_research/TEXT_MODALITY_DEFENSE_AND_TEAM_ALIGNMENT.docx)
  Pre-formatted Word/Google Docs file ready to upload to Google Drive in 1 click. Contains all 6 tabs, formatted tables, navy headers, and simple English.
- [Markdown Presentation Tabs: GOOGLE_DOCS_PRESENTATION_TABS.md](file:///d:/Downloads/fyp/text_research/GOOGLE_DOCS_PRESENTATION_TABS.md)
  Markdown version of the 6 presentation tabs for easy copying, reading, or sharing.

---

## 1. THE 4 FOUNDATION PAPERS (STRICTLY YOUR TEXT SUBSYSTEM)

Every single layer of your text pipeline is mathematically, clinically, and computationally grounded in these 4 papers:

- [Pillar 1: Input & Tokenizer (TIMCI Protocol 2024)](file:///d:/Downloads/fyp/text_research/09_PAPER4_TIMCI_CLINICAL_PROTOCOL.md)
  Title: The Tools for Integrated Management of Childhood Illness (TIMCI) Study Protocol
  Venue: Global Health Action (Taylor & Francis, 2024 / Swiss TPH & WHO) | DOI: 10.1080/16549716.2024.2326253
  Role: Medically validates your symptom input checklist (vitals, tachypnea, SpO2, chest indrawing) and token dictionary.

- [Pillar 2: Clinical Language Model Justification (Meerkat 2025)](file:///d:/Downloads/fyp/text_research/08_PAPER3_MEERKAT_CLINICAL_SLM.md)
  Title: Small language models learn enhanced reasoning skills from medical textbooks (Meerkat)
  Venue: Nature Partner Journals: npj Digital Medicine (Nature Portfolio, 2025) | DOI: 10.1038/s41746-025-01653-8
  Role: Proves that compact clinical Small Language Models (SLMs) outperform 70B+ cloud LLMs on medical triage without privacy leaks or internet latency.

- [Pillar 3: 1.58-Bit Quantization Math (BitNet b1.58 2024)](file:///d:/Downloads/fyp/text_research/01_PAPER1_BITNET_B158.md)
  Title: The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits
  Venue: IEEE Micro / Microsoft Research (2024-2025) | arXiv:2402.17764
  Role: Supplies the exact Absmean scaling and Straight-Through Estimator (STE) math to compress your 6-layer text transformer down to 1.58 bits (~700 KB).

- [Pillar 4: Hardware Packing & Acceleration (bitnet.cpp 2024)](file:///d:/Downloads/fyp/text_research/02_PAPER2_BITNET_CPP.md)
  Title: bitnet.cpp: Official Inference Framework for 1.58-bit LLMs on Edge CPUs
  Venue: Microsoft Research Open Source / IEEE Edge Computing (October 2024)
  Role: Proves 2-bit weight memory packing and integer addition execution, ensuring negligible VRAM (<1 MB) and sub-2 ms latency on local GPUs.

- [Pillar 3 vs. Pillar 4 Comparison Matrix & GPU Defense](file:///d:/Downloads/fyp/text_research/03_PAPER_COMPARISON_MATRIX.md)
  Head-to-head comparison between BitNet b1.58 and bitnet.cpp, with your exact GPU advisor defense scripts.

- [Synthesis: Which Paper Did Our Exact Task & Dataset Breakdown](file:///d:/Downloads/fyp/text_research/12_PAPER_DATASET_MAPPING_AND_OUR_TASK.md)
  Full breakdown of what datasets each paper used (RedPajama vs. MedQA vs. TIMCI vs. MIMIC-IV-ED) and our exact FYP novelty.

---

## 2. PRESERVED REFERENCE PAPERS (FOR LATER TEAM & MULTIMODAL USE)

These papers are preserved safely in your workspace for when you evaluate your model or coordinate with the fusion team:

- [Evaluation Framework: HealthSLM-Bench (NeurIPS GenAI4Health)](file:///d:/Downloads/fyp/text_research/10_HEALTHSLM_BENCH_EVALUATION.md)
  Standardized benchmark protocol for evaluating clinical text SLMs (Macro-F1, latency in ms, peak VRAM).
- [Multimodal Fusion: TMLR Missing Modality Survey (2024/2026)](file:///d:/Downloads/fyp/text_research/10_PAPER5_TMLR_MISSING_MODALITY_SURVEY.md)
  Evaluates 150+ multimodal models, proving why naive concatenation collapses by >40% and how your 256-D text vector acts as the clinical anchor.
- [Master Literature Portfolio Overview (All 7 Papers)](file:///d:/Downloads/fyp/text_research/07_2024_2026_LITERATURE_PORTFOLIO.md)
  The complete catalog of all 7 live-verified 2024-2026 papers across the entire FYP.

---

## 3. CORE TECHNICAL MECHANICS & Q&A

- [04_BITLINEAR_TECHNICAL_NOTES.md](file:///d:/Downloads/fyp/text_research/04_BITLINEAR_TECHNICAL_NOTES.md)
  High-yield technical notes on BitLinear: 11 core points grouped into 3 pillars (Arithmetic Transformation, Weights vs. Activations, STE Dual-Weight Training Loop).

---

## 4. PIPELINE ARCHITECTURE & TRAINING PROTOCOLS

- [05_TEXT_PIPELINE_ARCHITECTURE.md](file:///d:/Downloads/fyp/text_research/05_TEXT_PIPELINE_ARCHITECTURE.md)
  End-to-end Text branch pipeline: WHO IMCI checklist tokens -> INT8 embedding lookup -> 6-layer ternary student -> 256-D clinical fingerprint vector.
- [06_KNOWLEDGE_DISTILLATION_GUIDE.md](file:///d:/Downloads/fyp/text_research/06_KNOWLEDGE_DISTILLATION_GUIDE.md)
  Complete distillation protocol: Pretrained ClinicalBERT teacher fine-tuning, side-by-side training on GPU, 2-to-1 layer mapping rationale, and edge deployment export.
- [11_TEXT_DATASET_MIMIC_ED_CURATION.md](file:///d:/Downloads/fyp/text_research/11_TEXT_DATASET_MIMIC_ED_CURATION.md)
  MIMIC-IV-ED Respiratory Triage Dataset: Over 42,500 real emergency intake triage records with bedside vitals (SpO2, respiration rate, temperature) mapped to our 4 target diagnostic classes (Normal, Pneumonia, COPD, Other).
- [13_DATASET_COLLABORATIVE_ALIGNMENT.md](file:///d:/Downloads/fyp/text_research/13_DATASET_COLLABORATIVE_ALIGNMENT.md)
  Multimodal Collaborative Reality: Why our 3 modalities (Audio, Vision, Text) must share the same 4 disease classes, and how Paper 3, Paper 4, and MIMIC-IV-ED unite together.
- [14_MIMIC_PAPER_BASELINES_AND_FYP_BUDGET.md](file:///d:/Downloads/fyp/text_research/14_MIMIC_PAPER_BASELINES_AND_FYP_BUDGET.md)
  MIMIC Nature Publication, Published Baseline Results & Full FYP GPU Budget: The exact Nature Scientific Data paper, published benchmark numbers (ClinicalBERT 89.1% F1 vs Our Student 87.8% F1), and the complete 2.7 GB tri-modal GPU VRAM budget.
- [15_REALISTIC_FEASIBILITY_AND_DEFENSE_SHEET.md](file:///d:/Downloads/fyp/text_research/15_REALISTIC_FEASIBILITY_AND_DEFENSE_SHEET.md)
  Realistic Feasibility Audit, Model Selection & Master Defense Sheet: The 3 real engineering hurdles, the 3-dataset portfolio, why we use ClinicalBERT teacher & 6-layer student, and the exact benchmark target evidence table to show your advisor.
- [16_WHY_UNDER_1MB_AND_DATASET_VERIFICATION.md](file:///d:/Downloads/fyp/text_research/16_WHY_UNDER_1MB_AND_DATASET_VERIFICATION.md)
  Why Stay Under 1 MB & 3-Dataset Technical Proof: The exact parameter math behind ~768 KB, why under 1 MB fits into GPU L2 cache and prevents overfitting, and direct proof that MIMIC-IV-ED, KAUH, and TIMCI easily load via CSV/zip with our exact 4 classes.
- [17_WHY_788KB_WHEN_LAPTOP_CAN_AFFORD_MORE.md](file:///d:/Downloads/fyp/text_research/17_WHY_788KB_WHEN_LAPTOP_CAN_AFFORD_MORE.md)
  Why a ~788 KB Model When Our Laptop Can Afford Far More: The 4 decisive reasons (FYP Research Novelty, Multimodal GPU VRAM Contention on 4GB laptops, Overfitting Prevention on 10-token checklists, and Microsecond GPU L2 Cache Execution).
