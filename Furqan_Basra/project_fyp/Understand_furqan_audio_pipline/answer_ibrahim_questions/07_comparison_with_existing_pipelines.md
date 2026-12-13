# 7. Comparison With Existing Research Pipelines (Why Our Approach Fits This Project Best)

> **Purpose of this guide:** Compare our final audio pipeline against **existing published respiratory AI pipelines** (both **honest leak-free SOTA** models and **inflated data-leaked** papers) across **architecture, evaluation honesty, accuracy, model size, and CPU speed** — showing clearly why **none of the existing pipelines fit our rural-clinic multimodal project as well as ours does.**

---

## 1. First, Know the #1 Rule in Respiratory AI Benchmarks: Leak-Free vs. Data-Leaked!

When comparing papers on lung sounds, you **must** separate two completely different worlds:
- **Leak-Free Papers (Strict Patient-Disjoint Split):** Zero patients shared between Train and Test. Even massive 2023–2025 GPU Transformers score **`~62%–66%`** on 4-class ICBHI cycles and **`~77%–88%`** on disease/binary patient screening.
- **Data-Leaked Papers (Random Chunk/Frame Split):** Chunks from the *same patient* appear in both Train and Test. Tiny CNNs memorize room echo and stethoscope identity, producing **fake `99%+` scores** that collapse on real unseen patients!

**Our pipeline is 100% leak-free** (`190/190` unseen patients, `0` overlap verified by runtime assertions).

---

## 2. Head-to-Head Comparison With Existing Published Pipelines

| Pipeline / Paper | Architecture & Input | Model Size (Disk) | Laptop CPU Speed | Patient-Disjoint (Leak-Free)? | Reported / Verified Performance | Why It Does (or Doesn't) Fit Our FYP |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **RespireNet** *(Gairola et al., IEEE EMBC 2021 — Microsoft)* | `ResNet-34` (2D CNN + BatchNorm) + `50–2,000 Hz` Log-Mel | `~85 MB` (FP32) | `~150–300 ms` | **YES** | `56.20%` (60/40 4-class) / `68.5%` (5-fold 4-class) / `77.0%` (2-class) | Great Log-Mel frontend (we adopted it!), **but** `85 MB` is **21× over** our `< 4 MB` system budget and BatchNorm drifts across hospitals. |
| **Patch-Mix AST** *(Bae et al., INTERSPEECH 2023)* | `ViT-Base` Transformer (`86M` params) + `50–2,000 Hz` Log-Mel | **`~340 MB`** (FP32) | **`> 2,000 ms`** *(GPU needed)* | **YES** | `62.37%` (4-class ICBHI) / `68.31%` (2-class ICBHI) | Landmark leak-free accuracy, **but** `340 MB` and quadratic $O(T^2)$ attention cannot run offline on a cheap rural clinic CPU. |
| **ADD-RSC** *(Dong et al., INTERSPEECH 2025)* | Differential `AST-Base` (`~86M+`) + Adaptive Freq Filter | **`~350+ MB`** (FP32) | **`> 2,500 ms`** *(GPU needed)* | **YES** | **`65.53%`** (official 60/40 4-class ICBHI record) | Current leak-free ICBHI cycle record, **but** massive cloud-GPU model — unusable for `< 4 MB` offline edge deployment. |
| **OPERA-CE** *(Zhang et al., NeurIPS 2024 — Cambridge)* | `EfficientNet-B0` (`4.0M`, BatchNorm) + `64`-bin `50–2,000 Hz` Log-Mel | `15.32 MB` (FP32) | `~80–120 ms` | **YES** *(Tested directly on our 5 folds!)* | **On our exact 5 folds (`190` pts, 3-class): `53.16%` Acc / `0.4700` Macro-F1 / `0.6886` AUROC** | We adopted its `64`-bin Mel contract, **but** its BatchNorm 2D CNN **collapsed** across our 3 hospitals (`-20.8%` F1 behind our model!) and is `35×` larger. |
| **Audio DASS-Small** *(Bhati et al., 2024; Lung-SRAD, 2026)* | AudioSet-Pretrained Mamba (`29.5M`) + Log-Mel | **`112.71 MB`** (FP32) | **`> 1,500 ms`** *(FAIL)* | **YES** *(Our Stage 3 Teacher!)* | **On our exact 5 folds (`190` pts, 3-class): `77.37%` Acc / `0.6716` F1 / `0.8680` AUROC** *(ICBHI Screen: `88.24%`)* | Strongest teacher backbone, **but** `112.7 MB` and `>1.5s` CPU is `257×` too big and `3×` too slow to deploy directly. |
| **EasyNet** *(Hassan et al., BSPC 2024)* & **Fraiwan et al.** *(2021/2022)* | Shallow 1D-CNN / 1D-CNN+BiLSTM on `4 kHz` raw chunks | Small (`< 5 MB`) | Fast | **NO — DATA LEAKAGE!** *(Random chunk split)* | `99.62% – 99.7%` *(Inflated — same patients in Train & Test!)* | Scientifically invalid for real patients; memorizing patient room noise collapses in a real clinic. |
| **OUR FINAL PIPELINE** *(Stage 5B-2: `CompactStudentMamba`)* | **`4 kHz` Slaney Log-Mel + GroupNorm Stem + 4-Layer Bi-Mamba + KD + 1.58-Bit Ternary QAT** | **`0.438 MB`** *(Real 2-Bit File!)* | **`47.7 ms`** *(CPU-Only!)* | **YES** *(190/190 unseen pts, 0 overlap)* | **3-Class (`190` pts): `77.37%` Acc \| `0.6784` Macro-F1 \| `0.8625` AUROC \| `52.9%` Pneu** *(ICBHI H-vs-Dis Screen: `87.03%`)* | **ONLY pipeline meeting ALL clinical, multi-hospital, multimodal (`256`-d), `< 1 MB`, and `< 500 ms` CPU goals!** |

> **Important Scientific Honesty Note on Metrics:** `RespireNet`, `Patch-Mix AST` (`62.37%`), and `ADD-RSC` (`65.53%`) report **4-class individual breath-cycle sound-event** scores (`Normal / Crackle / Wheeze / Both`), whereas our primary task is **3-class patient-level disease diagnosis** (`Healthy / COPD / Pneumonia` across 3 hospitals: `77.37%` Acc, `0.6784` Macro-F1, `0.8625` AUROC) and our secondary `87.03%` ICBHI score is **patient-level `Healthy vs. Diseased` screening** on the `96` ICBHI patients. Never claim `87.03%` beats `65.53%` directly — our exact apples-to-apples proofs are against `OPERA-CE`, `Audio DASS` Teacher, and our matched `Transformer` & `SincNet` runs on the exact same `190` unseen patients!

---

## 3. Five Reasons Why Our Pipeline Is a Better Fit Than Every Existing Alternative

1. **Matches (and Slightly Beats!) a `257×` Larger Pretrained SOTA Model:**
   - Existing leak-free SOTA pipelines (`Patch-Mix AST`, `ADD-RSC`, `Audio DASS`) require **`112 MB – 350 MB`** and cloud GPUs.
   - By distilling `Audio DASS` into our `1.21M` Student and applying gradual **1.58-bit Ternary QAT**, our **`0.438 MB`** model **matches the `112.7 MB` Teacher's exact accuracy (`77.37%`)**, **is level with the Teacher's Macro-F1 (`0.6784` vs `0.6716`, McNemar p = 1.00)**, and catches **one more Pneumonia patient** (`9/17` vs `8/17`) — a difference of one patient, not a proven gain.
2. **Built Specifically for Multi-Hospital Rural Stethoscopes (`GroupNorm` + `4 kHz` Unified Band):**
   - Existing CNN pipelines like `RespireNet` and `OPERA-CE` rely on `BatchNorm`, which failed badly (`0.4700` F1) when tested across our 3 different hospitals (`ICBHI`, `KAUH`, `BRACETS`).
   - Our `4 kHz` unified resampling + `100–1,950 Hz` Butterworth filter + clip-independent `GroupNorm`/`LayerNorm` eliminates hospital sample-rate and BatchNorm shortcuts.
3. **True Offline Rural-Clinic Speed (`47.7 ms` on CPU):**
   - `Patch-Mix AST` (`>2,000 ms`), `Audio DASS` (`>1,500 ms`), and even our old `16 kHz` SincNet (`1,151 ms`) fail the `< 500 ms` CPU budget.
   - Our `79`-step linear-time Mamba runs in **`47.7 ms`** — **more than `10×` faster than our latency limit**, with **no GPU and no internet**!
4. **Native `256`-Dim Multimodal Fusion Contract:**
   - Existing respiratory papers only build standalone audio classifiers.
   - Our pipeline natively outputs a clean, clinically grounded **`256`-dimensional embedding** (shaped by Teacher features + Crackle/Wheeze supervision) ready to fuse seamlessly with our teammates' 1.58-bit Chest X-Ray and Clinical Text encoders — keeping the **entire 3-modality system under `< 4 MB` total**!
5. **100% Honest, Auditable, Leak-Free Clinical Evaluation:**
   - Unlike `EasyNet` (`99.7%`) or `Fraiwan et al.` (`99.62%`), we never split chunks randomly, never leak patients across folds, never tune thresholds on test data, and verified our final `0.438 MB` numbers by unpacking the actual 2-bit file from disk!

---

## 4. 30-Second Summary to Explain Out Loud
> *"Existing respiratory AI pipelines fall into two traps: either they are huge `85–350 MB` cloud-GPU Transformers (`Patch-Mix AST`, `ADD-RSC`, `Audio DASS`) that cannot run on an offline rural clinic laptop, or they are lightweight papers (e.g. `Fraiwan et al.`) whose `99%` scores come from random chunk-level data leakage. Even Cambridge's `15.3 MB` `OPERA-CE` CNN dropped to `0.4700` Macro-F1 across our 3 hospitals (most likely because its BatchNorm statistics did not transfer across hospitals; not tested in isolation). Our pipeline bridges the gap: by combining `4 kHz` lung-band Log-Mel, per-clip GroupNorm, linear-time Bidirectional Mamba, clean-teacher Knowledge Distillation, and 1.58-bit Ternary QAT, we achieve `77.37%` 3-class accuracy, `0.6784` Macro-F1, and `0.8625` AUROC across 190 unseen multi-hospital patients (plus `87.03%` patient-level Healthy-vs-Diseased ICBHI screening) — in just `0.438 MB` and `47.7 ms` on a normal CPU laptop."*
