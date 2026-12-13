# Paper Guide: Knowledge Distillation for Edge Respiratory Sound Classification (2025)

## 1. Paper Info
- **Title:** Improving Respiratory Sound Classification with Architecture-Agnostic Knowledge Distillation from Ensembles
- **Authors:** Miika Toikkanen, June-Woo Kim (RSC LAB, MODULABS & Wonkwang University Hospital, Republic of Korea)
- **Venue / Year:** INTERSPEECH 2025 / arXiv (`2505.22027`) — Official patient-disjoint 60/40 ICBHI split (`0` patient leakage; `64.39` ICBHI Score)
- **Official Link:** https://arxiv.org/abs/2505.22027
- **Local PDF Copy:** [Toikkanen_Kim_2025_KD_Respiratory_Edge.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/05_research_gap_and_edge_ai_future_work/Toikkanen_Kim_2025_KD_Respiratory_Edge.pdf)
- **Role in Our FYP:** **Direct 2025 State-of-the-Art Edge-AI Reference** proving that distilling heavy cloud respiratory teachers into lightweight edge students is an **active, urgent 2025 research frontier** — AND showing the **exact remaining gap** our `1.58-bit` Ternary Mamba solves!

---

## 2. What This Paper Did (In Simple English)
Recent respiratory AI papers kept making models bigger and heavier (`86M`-param Transformers or ensembles of multiple large models) just to squeeze out +1% on ICBHI.

Toikkanen & Kim (2025) directly called out this **clinical deployment crisis**:
1. **The Problem:** Large cloud ensembles cannot run on real-world **point-of-care / edge medical devices** (clinics, portable stethoscopes, low-power laptops) because of strict memory, latency, and power limits.
2. **Their Solution:** They used **Architecture-Agnostic Knowledge Distillation (KD)** — transferring soft-target knowledge from heavy cloud respiratory teacher models into smaller, faster student architectures (like CNNs / lightweight audio models).
3. **Their Key Finding:** A compact distilled student can **retain (or even improve upon) heavy teacher accuracy** while cutting compute and memory dramatically — proving KD is the right path for deployable respiratory AI.
4. **What They Left Open for Future Work:**
   - Their distilled students still stay in **full 32-bit floating-point (`FP32`)** (multiple megabytes, still requiring heavy floating-point MAC operations).
   - They did **not** explore **linear-time Mamba State Space Models** or **extreme sub-2-bit (`1.58-bit` ternary) Quantization-Aware Training** with real 2-bit bit-packed deployment.
   - Like most ICBHI papers, evaluation centers primarily on a single benchmark rather than a unified **3-hospital multi-cohort patient-disjoint clinical pipeline**.

---

## 3. Why We Read It & How Our FYP Advances Beyond It
This 2025 paper is **pure gold for our FYP Defense** because it shows our project is **directly aligned with cutting-edge 2025 clinical Edge-AI research — and pushes one giant step further!**

| Capability | Toikkanen & Kim (2025) | Our FYP (`Ternary-Diagnostic` Audio Branch) |
|---|---|---|
| **Core Idea** | Distill heavy respiratory teacher → compact student for Edge AI | Distill heavy `Audio DASS` (`112.71 MB`) → `CompactStudentMamba` |
| **Student Backbone** | Standard lightweight CNN / audio student | **Linear-time `Mamba` SSM ($O(T)$)** |
| **Final Weight Precision** | **`FP32` (32-bit floats)** — leaves ultra-low-bit edge compression as future work | **`1.58-Bit` Ternary QAT (`{-1, 0, +1}`)** + real 2-bit packing |
| **Real Edge Disk Footprint** | Multi-MB FP32 checkpoints | **`0.438 MB` (`438 KB`!)** — **257.3× smaller** than Teacher |
| **Clinical Validation** | ICBHI benchmark | **3 Hospitals (`ICBHI + KAUH + BRACETS`), `190` unseen patients, `0` leakage** |
| **Result vs. Teacher** | Compact student approaches teacher | **`77.37%` Acc & `0.6784` Macro-F1** (beats `0.6716` Teacher F1!) in **`47.7 ms` CPU** |

---

## 4. Key Takeaway for FYP Defense
**Defense Soundbite:** *"Even the latest 2025 respiratory Edge-AI literature (`Toikkanen & Kim, 2025`) confirms that Knowledge Distillation from large teachers into small students is essential for clinical deployment — yet stops at full-precision `FP32` students. Our FYP advances this frontier by combining Teacher Distillation with `1.58-bit` Ternary Quantization-Aware Training on a linear-time Mamba backbone, delivering a real `0.438 MB` offline model that actually beats its `112.71 MB` Teacher's Macro-F1 across 3 hospitals."*
