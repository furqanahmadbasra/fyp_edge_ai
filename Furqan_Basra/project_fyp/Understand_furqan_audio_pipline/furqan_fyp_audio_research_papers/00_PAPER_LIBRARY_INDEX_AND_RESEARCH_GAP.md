# Master Research Paper Library & Edge-AI Research Gap (Audio Branch FYP)

**Project:** *Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare* (NUST SEECS)  
**Audio Branch Lead:** Furqan Ahmad Basra  
**Library Location:** `D:\0_fyp\project_fyp\Understand_furqan_audio_pipline\furqan_fyp_audio_research_papers\`  
**Contents:** **`16` Peer-Reviewed / arXiv Core Papers** organized into **`5` structured subfolders** — including **`13` downloaded open-access PDFs** (`0` missing/broken) and **`16` plain-English study guides** written specifically to connect every paper directly to our FYP pipeline and defense!

---

## 1. The Exact Research Gap Our FYP Solves (Read This First!)

When examiners ask **"What is the research gap you identified, and how is your FYP real progress for the future?"**, here is the exact **3-Way Research Gap** backed by the 16 papers in this folder:

```
  GAP 1: Clinical Lung Audio Papers                GAP 2: Edge Respiratory KD Papers
  (Patch-Mix AST '23, OPERA '24, ADD-RSC '25)      (Toikkanen & Kim '25)
  ─────────────────────────────────────────        ──────────────────────────────────
  • Strong accuracy on lung sounds                 • Distill heavy teachers to small
  • BUT rely on 30M–86M FP32 Cloud GPUs              students for edge clinics
    (112 MB – 340 MB), O(T²) Transformers          • BUT stop at full-precision FP32
  • Usually evaluated on 1 dataset (ICBHI)           (multi-MB, FP32 MACs) & no SSM
                       \                                      /
                        \                                    /
                         ▼                                  ▼
                  ╔══════════════════════════════════════════════════╗
                  ║   OUR FYP: TERNARY-DIAGNOSTIC (AUDIO BRANCH)     ║
                  ║  ──────────────────────────────────────────────  ║
                  ║  • Clean 4 kHz Multi-Hospital Pipeline (3 sites) ║
                  ║  • 50–2,000 Hz Slaney Log-Mel + Conv1d + Mamba   ║
                  ║  • Fold-Locked Audio DASS KD (0 Patient Leakage) ║
                  ║  • 1.58-Bit Ternary QAT ({-1, 0, +1}) + Real     ║
                  ║    2-Bit Packed Edge File: 0.438 MB (438 KB!)    ║
                  ║  • 47.7 ms CPU | 77.37% Acc | 0.6784 Macro-F1    ║
                  ║    (Beats its 112.71 MB Teacher's 0.6716 F1!)    ║
                  ╚══════════════════════════════════════════════════╝
                                           ▲
                                           │
                  GAP 3: 1.58-Bit Ternary & 1-Bit Mamba Papers
                  (BitNet b1.58 '24, Bi-Mamba '24)
                  ────────────────────────────────────────────
                  • Proved {-1, 0, +1} ternary & 1-bit Mamba work
                    without losing accuracy
                  • BUT tested ONLY on giant Text LLMs (780M–3B+) —
                    NEVER on clinical lung auscultation or medical
                    sub-megabyte edge audio!
```

### In 4 Simple Bullet Points (Ready to Say in Your Defense):
1. **Cloud Respiratory SOTA is too heavy for rural clinics:** Top lung-sound models like `Patch-Mix AST` (`86M`, `~340 MB`), `ADD-RSC` (Interspeech 2025, `~86M`), and our own `Audio DASS` Teacher (`29.5M`, `112.71 MB`, `>1,500 ms` CPU) cannot run offline on entry-level rural Basic Health Unit (BHU) hardware — especially inside a **multimodal** system alongside Vision and Tabular models.
2. **Existing 2025 Edge Respiratory KD stops at `FP32`:** Recent 2025 work (`Toikkanen & Kim, 2025`) recognizes the edge bottleneck and uses Knowledge Distillation, yet leaves students in `32-bit` floating point — never combining **linear-time Mamba SSMs** with **sub-2-bit (`1.58-bit`) ternary quantization**.
3. **1.58-Bit Ternary & 1-Bit Mamba were only proven on Text LLMs:** `BitNet b1.58` (Microsoft, 2024) and `Bi-Mamba` (2024) demonstrated multiplication-free `{-1, 0, +1}` weights on billion-parameter language models, **never** on noisy multi-hospital medical audio.
4. **Why our FYP is genuine progress for the future of rural Edge AI:** We are among the first to unify **clean `4 kHz` multi-hospital clinical auscultation (`ICBHI + KAUH + BRACETS`, `190` unseen patients, `0` leakage)** + **AudioSet Teacher Distillation (`Audio DASS`)** + **real 2-bit packed `1.58-bit` Ternary Mamba (`0.438 MB`, `47.7 ms` CPU)** — proving that **`257.3×` compression does NOT hurt clinical accuracy** (`77.37%` Acc, `0.6784` Macro-F1, beating the `112.71 MB` Teacher's `0.6716` Macro-F1!).

---

## 2. Complete Map of All 16 Papers Across the 5 Subfolders

### Folder `01_datasets_and_preprocessing/` — Why Our 3 Datasets & `4 kHz` / `100–1,950 Hz` DSP Are Scientifically Correct
*(Note: These 3 journal articles are published by IOP / Elsevier; canonical DOI & PMC links are inside each `.md` guide.)*

| # | Paper | PDF Status | Study Guide (`.md`) | Why We Read & Used It |
|---:|---|---|---|---|
| 1 | **Rocha et al. (2019)** — *ICBHI 2017 Respiratory Sound Database* (`Physiological Measurement`) | DOI Link (`10.1088/1361-6579/ab03ea`) | [Rocha_2019_ICBHI_Database.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/01_datasets_and_preprocessing/Rocha_2019_ICBHI_Database.md) | Our primary cohort (`96` active patients across 4 stethoscopes), source of `Crackle`/`Wheeze` auxiliary labels, `84.38%` 3-class ICBHI accuracy, and `87.03%` patient-level Healthy-vs-Diseased ICBHI screening score *(distinct from 4-class cycle-level scores `62–65.5%`)*. |
| 2 | **Fraiwan et al. (2021)** — *KAUH Lung Sound Dataset* (`Data in Brief`) | Open PMC (`PMC7937981`) | [Fraiwan_2021_KAUH_Lung_Dataset.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/01_datasets_and_preprocessing/Fraiwan_2021_KAUH_Lung_Dataset.md) | Our 2nd hospital cohort (`48` clean patients after excluding `KAUH_005/007/076`), natively recorded at **`4 kHz`** — directly motivating our `4 kHz` clean Nyquist standard (`0–2,000 Hz`). |
| 3 | **Pessoa et al. (2023)** — *BRACETS Lung Auscultation Dataset* (`CMPB`) | DOI Link (`10.1016/j.cmpb.2023.107720`) | [Pessoa_2023_BRACETS_Dataset.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/01_datasets_and_preprocessing/Pessoa_2023_BRACETS_Dataset.md) | Our 3rd hospital cohort (`46` patients) adding `Healthy`, `COPD`, and crucial extra `Pneumonia` diversity so our model generalizes across 3 countries/hospitals. |

---

### Folder `02_spectrogram_and_cnn_stem_choices/` — Why We Chose `50–2,000 Hz` Slaney Log-Mel + `Conv1d` Stem (and Tested Raw `SincNet` & Dual-Window STFT)

| # | Paper | Local PDF | Study Guide (`.md`) | Why We Read & Used It |
|---:|---|---|---|---|
| 4 | **Gairola et al. (2021)** — *RespireNet: Log-Mel + CNN on ICBHI* (`arXiv:2011.00196`) | [PDF (1.1 MB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/Gairola_2021_RespireNet_LogMel_ICBHI.pdf) | [Gairola_2021_RespireNet_LogMel_ICBHI.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/Gairola_2021_RespireNet_LogMel_ICBHI.md) | Established the **Log-Mel + CNN** gold standard for ICBHI lung sounds, proving local convolutional feature extraction on Mel spectrograms handles multi-stethoscope noise cleanly. |
| 5 | **He et al. (IEEE ICASSP 2024)** — *MVST: Multi-View Spectrogram Transformer* (`arXiv:2311.09655`) | [PDF (1.5 MB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/He_2024_MVST_MultiView_Spectrogram_Transformer.pdf) | [He_2024_MVST_MultiView_Spectrogram_Transformer.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/He_2024_MVST_MultiView_Spectrogram_Transformer.md) | Proved square `16×16` vision patches break lung-audio physics (vertical crackles vs. horizontal wheezes) while still keeping Log-Mel — directly justifying our full-frequency `Conv1d` stem (`64 → 192`). |
| 6 | **Ravanelli & Bengio (2018)** — *SincNet: Raw Waveform Interpretable CNN* (`arXiv:1808.00158`) | [PDF (413 KB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/Ravanelli_2018_SincNet_Raw_Waveform.pdf) | [Ravanelli_2018_SincNet_Raw_Waveform.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/Ravanelli_2018_SincNet_Raw_Waveform.md) | Basis of our **raw-waveform `SincNet` comparison** (both Fixed `4 kHz` SincNet+Mamba `0.6518` F1 / `110.3 ms` AND `Transformer v3` `0.6601` F1) — proving experimentally why `50–2,000 Hz` Slaney Log-Mel beats raw `SincNet` on small clinical datasets. |

---

### Folder `03_mamba_vs_transformer_and_audio_backbone/` — Why We Chose Mamba over Transformer & `Audio DASS` over `OPERA`

| # | Paper | Local PDF | Study Guide (`.md`) | Why We Read & Used It |
|---:|---|---|---|---|
| 7 | **Gu & Dao (2023)** — *Mamba: Linear-Time Selective State Spaces* (`arXiv:2312.00752`) | [PDF (1.1 MB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Gu_Dao_2023_Mamba_Linear_Time_SSM.pdf) | [Gu_Dao_2023_Mamba_Linear_Time_SSM.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Gu_Dao_2023_Mamba_Linear_Time_SSM.md) | Core $O(T)$ Selective State Space architecture inside our `CompactStudentMamba`, outperforming our matched `1.21M` Transformer (`Transformer v2`) across folds (`80.36%` vs `72.32%` 3-fold Acc). |
| 8 | **Bhati et al. (2024)** — *Audio DASS: Distilled Audio State Space Models* (`arXiv:2407.04082`) | [PDF (1.1 MB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Bhati_2024_DASS_Distilled_Audio_State_Space.pdf) | [Bhati_2024_DASS_Distilled_Audio_State_Space.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Bhati_2024_DASS_Distilled_Audio_State_Space.md) | **Our EXACT Stage 3 Teacher (`saurabhati/DASS_small_AudioSet_50.1`)** — proves Audio SSMs beat `86M` AST Transformers with 1/3 the parameters (`29.5M`) and gave us `0.6716` F1 / `0.8680` AUROC across `190` patients. |
| 9 | **Bae et al. (2023)** — *Patch-Mix AST Transformer on ICBHI* (`arXiv:2305.14032`) | [PDF (909 KB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Bae_2023_PatchMix_AST_Transformer_ICBHI.pdf) | [Bae_2023_PatchMix_AST_Transformer_ICBHI.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Bae_2023_PatchMix_AST_Transformer_ICBHI.md) | Landmark `86M` (`~340 MB`) Cloud Transformer SOTA on ICBHI — validates `50–2,000 Hz` Log-Mel + AudioSet pretraining while highlighting why cloud Transformers fail rural offline clinics. |
| 10 | **Zhang et al. (NeurIPS 2024)** — *OPERA: Respiratory Foundation Models* (`arXiv:2406.16148`) | [PDF (11.0 MB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Zhang_2024_OPERA_Respiratory_Foundation_Models.pdf) | [Zhang_2024_OPERA_Respiratory_Foundation_Models.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Zhang_2024_OPERA_Respiratory_Foundation_Models.md) | Our **Stage 4 Baseline (`OPERA-CE`, `4.02M`)** and source of `64`-bin Slaney Log-Mel. Testing it head-to-head proved `BatchNorm` multi-hospital collapse (`0.4700` F1 vs our Mamba's `0.6784` F1). |
| 11 | **Niizumi et al. (Interspeech 2025)** — *M2D+Resp: AudioSet vs. Respiratory Pretraining* (`arXiv:2505.15307`) | [PDF (210 KB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Niizumi_2025_M2D_Resp_AudioSet_vs_Respiratory.pdf) | [Niizumi_2025_M2D_Resp_AudioSet_vs_Respiratory.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Niizumi_2025_M2D_Resp_AudioSet_vs_Respiratory.md) | Independent 2025 proof across 21 models that **AudioSet pretraining beats respiratory-only pretraining** (`0.814` vs `0.733` AUROC) — validating our exact `Audio DASS >> OPERA` finding! |

---

### Folder `04_knowledge_distillation_and_1_58bit_quantization/` — How We Shrunk `112.71 MB` → `0.438 MB` Without Losing Accuracy

| # | Paper | Local PDF | Study Guide (`.md`) | Why We Read & Used It |
|---:|---|---|---|---|
| 12 | **Hinton, Vinyals & Dean (2015)** — *Knowledge Distillation* (`arXiv:1503.02531`) | [PDF (104 KB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Hinton_2015_Knowledge_Distillation.pdf) | [Hinton_2015_Knowledge_Distillation.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Hinton_2015_Knowledge_Distillation.md) | Foundational Temperature-$T$ soft-label KL divergence (`T = 3.0`) driving both **Stage 5A (FP32 KD)** and **Stage 5B-2 (1.58-Bit QAT KD)**. |
| 13 | **Ma et al. (Microsoft, 2024)** — *BitNet b1.58: Era of 1.58-Bit Models* (`arXiv:2402.17764`) | [PDF (453 KB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Ma_2024_BitNet_b1_58_Ternary_LLM.pdf) | [Ma_2024_BitNet_b1_58_Ternary_LLM.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Ma_2024_BitNet_b1_58_Ternary_LLM.md) | **Exact math of our Stage 5B-2 `BitLinear` / `BitConv1d` layers** (`Absmean` `{-1, 0, +1}` + INT8 activations + STE), packing our final model to **`0.438 MB`**! |
| 14 | **Tang et al. (2024)** — *Bi-Mamba: 1-Bit State Space Models* (`arXiv:2411.11843`) | [PDF (6.3 MB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Tang_2024_BiMamba_1Bit_State_Space_Models.pdf) | [Tang_2024_BiMamba_1Bit_State_Space_Models.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Tang_2024_BiMamba_1Bit_State_Space_Models.md) | Justifies our **mixed-precision Mamba safety split** (`93.7%` projections in `1.58-bit` ternary; `6.3%` sensitive SSM `A_log`/`D`/norms in FP16) and exposes the medical-audio novelty gap. |

---

### Folder `05_research_gap_and_edge_ai_future_work/` — Proving Our FYP Is Cutting-Edge 2025+ Edge-AI Progress

| # | Paper | Local PDF | Study Guide (`.md`) | Why We Read & Used It |
|---:|---|---|---|---|
| 15 | **Toikkanen & Kim (2025)** — *KD for Edge Respiratory Sound Classification* (`arXiv:2505.22027`) | [PDF (376 KB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/05_research_gap_and_edge_ai_future_work/Toikkanen_Kim_2025_KD_Respiratory_Edge.pdf) | [Toikkanen_Kim_2025_KD_Respiratory_Edge.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/05_research_gap_and_edge_ai_future_work/Toikkanen_Kim_2025_KD_Respiratory_Edge.md) | Proves respiratory Edge KD is a hot 2025 research direction — yet stops at `FP32`, proving our **`0.438 MB` `1.58-bit` Ternary Mamba** pushes directly beyond 2025 SOTA! |
| 16 | **Dong et al. (Interspeech 2025)** — *ADD-RSC: Denoising + Cloud AST* (`arXiv:2506.02505`) | [PDF (321 KB)](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/05_research_gap_and_edge_ai_future_work/Dong_2025_ADD_RSC_Interspeech2025.pdf) | [Dong_2025_ADD_RSC_Interspeech2025.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/05_research_gap_and_edge_ai_future_work/Dong_2025_ADD_RSC_Interspeech2025.md) | Confirms 2025 clinical SOTA still depends on Log-Mel spectrograms AND heavy `~86M` cloud Transformers — reinforcing the real-world clinical need for our offline rural edge pipeline. |

---

## 3. Quick Cheat Sheet: Which Paper Answers Which FYP Defense Question?

| Examiner Question | Point Directly To These Papers |
|---|---|
| *"Why did you downsample to `4 kHz` and filter `100–1,950 Hz`?"* | **Fraiwan et al. (2021)** (`KAUH` is natively `4 kHz`) + **Rocha et al. (2019)** (`ICBHI` clinical band) + Nyquist (`2,000 Hz` covers >99.9% lung energy). |
| *"Why `50–2,000 Hz` Slaney Log-Mel + `Conv1d` instead of raw audio (`SincNet`) or dual STFT?"* | **Gairola et al. (2021)** (`RespireNet`), **He et al. (2024)** (`MVST`: keep Log-Mel + respect full-frequency vertical crackles & horizontal wheezes), **Bae et al. (2023)**, **Zhang et al. (2024)** (`OPERA` Slaney Mel), contrasted experimentally against **Ravanelli (2018)** (`SincNet`) & our own lossless Dual-Window STFT ablation. |
| *"Why Mamba instead of a Transformer?"* | **Gu & Dao (2023)** ($O(T)$ linear SSM), **Bhati et al. (2024)** (`DASS` beats `AST` with 1/3 params), plus our matched `1.21M` `Transformer v2` ablation (`80.36%` vs `72.32%` 3-fold Acc). |
| *"Why use `Audio DASS` (AudioSet) instead of `OPERA` (respiratory pretrained)?"* | **Zhang et al. (2024)** (our Stage 4 test: `OPERA-CE` dropped to `0.4700` F1 via `BatchNorm` drift) + **Niizumi et al. (Interspeech 2025)** (`M2D+Resp` independently proved AudioSet beats respiratory-only pretraining!). |
| *"How did you compress `112.71 MB` to `0.438 MB` and STILL beat the Teacher's Macro-F1?"* | **Hinton et al. (2015)** (KD) + **Ma et al. (2024)** (`BitNet b1.58` `{-1, 0, +1}`) + **Tang et al. (2024)** (`Bi-Mamba` mixed-precision SSM safety). |
| *"What is actually new here? What gap does your FYP fill for future Edge AI?"* | **Toikkanen & Kim (2025)** (Edge respiratory KD stops at `FP32`) + **Dong et al. (Interspeech 2025)** (cloud `86M` AST) + **Tang et al. (2024)** (1-bit Mamba only on text LLMs) → **Our FYP unites all three into a real `0.438 MB`, `47.7 ms` CPU, 3-hospital `1.58-bit` Ternary Mamba!** |
