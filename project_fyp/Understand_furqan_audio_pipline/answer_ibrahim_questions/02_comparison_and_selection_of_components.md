# 2. Comparison and Selection of Components (Why We Chose Each Piece & Rejected Alternatives)

> **Purpose of this guide:** Explain **every major design choice** in our audio pipeline by comparing what we tested, **why we picked our final component**, and **exactly what went wrong when we tried the rejected alternatives** — backed by our real experimental results.

---

## 1. Frontend Choice: `4 kHz` Lung-Band Log-Mel vs. `SincNet` vs. Default Speech Mel vs. Wavelets

### What We Considered
1. **Learnable `SincNet` (`SincConv1d` + `DualScale 1D-CNN`) @ `16 kHz`** *(Tested in Runs 1–16)*
2. **Fixed `SincNet` (`SincConv1d` + `GroupNorm DualScale CNN`) @ `4 kHz`** *(Tested in Dec 10 Ablation)*
3. **Default Speech Log-Mel (`0–8 kHz` or `0–22 kHz`)**
4. **Continuous Wavelet Transform (CWT Scalograms)**
5. **Selected: `4 kHz` Slaney Log-Mel (`50–2,000 Hz`, `64` bins) + `2-Layer GroupNorm Conv1d Stem`**

### Head-to-Head Evidence

| Frontend Tested | Sequence Length Into Backbone | CPU Latency (5s Clip) | Fold 1 / 5-Fold Result | Verdict |
| :--- | :---: | :---: | :--- | :--- |
| **Old `16 kHz` SincNet + CNN** *(Run 14, 5-Fold)* | `997` steps | **`1,151.1 ms`** *(FAIL)* | `0.5698` F1 / `23.5%` Pneu | **REJECTED** |
| **Fixed `4 kHz` SincNet + CNN** *(Scratch, Fold 1)* | `248` steps | `110.3 ms` | `78.38%` Acc / `0.6518` F1 / `33.3%` Pneu | **REJECTED** |
| **Log-Mel + DualScale CNN** *(Scratch, Fold 1)* | `79` steps | `~35 ms` | **`83.78%` Acc / `0.6956` F1 / `0.9154` AUROC** | Better from scratch |
| **Selected: `4 kHz` Slaney Log-Mel + GroupNorm Stem** *(Distilled + 1.58-Bit, 5-Fold)* | **`79` steps** | **`34.0–47.7 ms`** *(PASS!)* | **`77.37%` Acc / `0.6784` F1 / `52.9%` Pneu / `87.03%` ICBHI** | **SELECTED** |

### WHY We Rejected the Alternatives (What Actually Went Wrong)
1. **Why we rejected `16 kHz` SincNet:**
   - **Physics violation (Rayleigh Limit):** Packing 80 narrow lung filters (`25–48 Hz` wide) into a `251`-tap filter at `16 kHz` physically broke the `63.75 Hz` FIR resolution limit — smearing filters and crushing passband loudness down to `0.215`!
   - **Never learned:** Across Runs 11–16, SincNet's "learnable" cutoffs moved by **`< 0.01 Hz`** (essentially frozen while burning `160 MMACs`).
   - **Too slow & broke ONNX export:** `1,151.1 ms` on CPU (failed our `< 500 ms` target by `2.3×`) and crashed `torch.onnx.export` (`aten::sinc` unsupported).
2. **Why we STILL rejected Fixed `4 kHz` SincNet (even after fixing the DSP bug!):**
   - We ran a dedicated Fold 1 ablation with a properly fixed `4 kHz` SincNet (filters *did* move `~24 Hz` and speed improved `10×` to `110.3 ms`).
   - Yet **Log-Mel + CNN still beat it on every metric from scratch** (`83.78% vs 78.38%` Acc, `0.6956 vs 0.6518` F1, `0.9154 vs 0.8884` AUROC) AND is **~3× faster on CPU** (`34–48 ms` vs `110.3 ms`). On small medical data (`190` patients), deterministic lung-band Log-Mel beats learnable waveform filters.
3. **Why we rejected Default Speech Log-Mel (`0–8 kHz`):** Wastes `44–50%` of frequency bins above `2,000 Hz` where lung sounds have `< 0.05%` energy, making low-frequency lung bands `2×` blurrier. Our **`50–2,000 Hz` Slaney Log-Mel** wastes **`0` bins** and is **100% strictly linear below `1,000 Hz`** (`25 Hz/bin`).
4. **Why we rejected CWT Wavelets:** `10–30×` slower on CPU than FFT-based Log-Mel, hurting offline rural-clinic latency.
5. **Why we kept a small `2-Layer Conv1d Stem` after Log-Mel (instead of pure Log-Mel → Mamba):** In our Run 15 v2 ablation, adding the lightweight Conv1d stem boosted AUROC (`0.8258 → 0.8575`), captured `~160–224 ms` crackle/wheeze primitives, and halved Mamba's sequence length (`157 → 79` = `2×` faster CPU).

---

## 2. Normalization Layer: `GroupNorm` vs. `BatchNorm`

- **What went wrong with `BatchNorm`:** Our dataset combines **3 different hospitals and stethoscopes** (`ICBHI`, `KAUH`, `BRACETS`). `BatchNorm` computes running averages across mixed batches; when tested on an unseen hospital/stethoscope, those batch statistics drift badly. This directly caused pretrained `OPERA-CE` (an EfficientNet-B0 with BatchNorm) to collapse to **`0.4700` Macro-F1** on our 5-fold benchmark!
- **Why we selected `GroupNorm` (in the CNN stem) + `LayerNorm` (in Mamba):** Both normalize **each single audio clip independently**, making the model 100% immune to batch size and cross-hospital stethoscope shifts.

---

## 3. Sequence Backbone: `Mamba (SSM)` vs. `Transformer` vs. `2D CNN` vs. `RNN/LSTM`

| Backbone Considered | Complexity | Edge Quantization Fit | Our Experimental Evidence | Verdict |
| :--- | :---: | :---: | :--- | :--- |
| **2D CNN (`OPERA-CE`, EfficientNet-B0)** | $O(T)$ | Medium (depthwise convs sensitive) | **Collapsed to `0.4700` Macro-F1 / `0.7091` AUROC** on 5-fold multi-hospital test (BatchNorm drift) | **REJECTED** |
| **Transformer (`Transformer v1`, Pre-LN)** | $O(T^2)$ | Harder (attention softmax + QKV sensitivity) | From scratch (3-fold): `0.6710` F1 — hit the exact same `30%` Pneumonia data wall as scratch Mamba, with quadratic $O(T^2)$ cost | **REJECTED** |
| **LSTM / Bi-GRU** | $O(T)$ | Poor parallelism during training | Slower sequential training and weaker long-range selective filtering than Mamba | **REJECTED** |
| **Selected: Alternating Bidirectional `CompactStudentMamba`** | **$O(T)$ linear** | **Excellent (`93.7%` weights in `BitLinear`/`BitConv1d`)** | **`0.6784` Macro-F1, `0.8625` AUROC, `0.438 MB`, `47.7 ms` CPU** (after KD + 1.58-bit QAT) | **SELECTED** |

- **Why Alternating Directions (`Fwd → Bwd → Fwd → Bwd`):** Lung clips are fixed 5-second recordings (not live word-by-word text). Alternating forward and backward layers gives full-breath bidirectional context at **half the parameters and 2× the speed** of running dual branches in every layer.

---

## 4. Training Strategy: `From Scratch` vs. `Large Pretrained` vs. `Teacher → Student Distillation`

### Why From-Scratch Training Failed (Proven Backbone-Independent!)
With only **`17` Pneumonia patients** total (`~10–11` training Pneumonia patients per fold):
- **From-Scratch Mamba-3 (5-Fold, Run 14):** `0.5698` Macro-F1, **`23.5%` (`4/17`) Pneumonia recall**.
- **From-Scratch Transformer v1 (3-Fold):** `0.6710` F1, **`30%` Pneumonia recall**.
- **From-Scratch Compact Mamba (`Compact v2`, `458k` params):** Severely underfit — `0.5649` F1, **`10%` Pneumonia recall**!
- **Aggressive Oversampling + MixStyle (`Run 16`):** Memorized tiny KAUH clips and **collapsed** to `0.5928` F1 and `10%` Argmax Pneumonia!

**Conclusion:** Random weights cannot learn rich lung acoustics from 10 Pneumonia patients, no matter which backbone you pick.

### Why Deploying a Huge Pretrained Model Directly Also Failed
- **`Audio DASS-Small` (`29.5M` params, AudioSet-pretrained Mamba)** solved the accuracy problem: **`0.6716` Macro-F1, `0.8680` AUROC, `47.1%` Pneumonia recall** (beating `OPERA-CE` by **`+20.2%` Macro-F1**!).
- **The catch:** `Audio DASS` is **`112.71 MB`** and takes **`> 1,500 ms` on CPU** — **28× too big** and **3× too slow** for a rural clinic laptop!

### Why We Selected `Fold-Matched Clean-Teacher Knowledge Distillation`
- We used `Audio DASS-Small` **strictly as a frozen Teacher inside each fold's training set** (`0` patient leakage!) to train our tiny `1.21M`-param Student with soft probabilities (`50% KL`) + `768`-d feature alignment (`30% CosFeat`).
- **Result:** Jumped **+8.72% Macro-F1** over from-scratch (`0.5698 → 0.6570`), **more than doubled Pneumonia recall** (`23.5% → 52.9%`, even beating the Teacher's `47.1%`!), shrank disk size **`24.2×`** (`112.7 MB → 4.66 MB`), and sped up CPU **`>44×`** (`>1,500 ms → 34.0 ms`)!

---

## 5. Pooling & Imbalance Handling: Why Every Small Piece Matters

| Component | Rejected Option & What Went Wrong | Selected Option & Why It Won |
| :--- | :--- | :--- |
| **Temporal Pooling** | **Plain Mean Pooling:** Brief `0.3s` Pneumonia crackles got diluted by `4.7s` of normal breath; unmasked padding corrupted short clips. | **`MaskedMeanTopKPooling` (`70%` Mean + `30%` Top-8):** Captures both sustained COPD wheezes AND brief Pneumonia crackles while ignoring zero-padded tails. |
| **Class Imbalance** | **Uncapped `Hospital×Class` Oversampling (Run 16):** Repeated tiny KAUH clips `10×` $\rightarrow$ memorized KAUH patients and collapsed Pneumonia recall to `10–20%`. | **Patient-Capped `WeightedRandomSampler` (`max_patient_ratio=8.0`) + Logit Adjustment (`tau=0.35`):** Balances disease exposure without letting any single patient dominate. |
| **Compression Method** | **Blind 8-Bit Dynamic PTQ (Stage 5B-1):** Rounding weights without retraining dropped Accuracy `-5.26%` (`70.00%`) and Macro-F1 `-3.62%` (`0.6208`), and only compressed `2.66×` (`1.75 MB`). | **Gradual 1.58-Bit Ternary QAT + KD (Stage 5B-2):** Retraining with `{-1, 0, +1}` + Teacher guidance compressed **`10.63×`** (`0.438 MB`) AND **boosted** Macro-F1 to **`0.6784`** (`+2.14%` above FP32)! |

---

## 6. 30-Second Summary to Explain Out Loud
> *"Every component in our pipeline was selected through real ablations rather than guesses. We rejected 16 kHz and 4 kHz SincNet because 4 kHz Slaney Log-Mel proved both more accurate and 3×–34× faster on CPU. We rejected BatchNorm because cross-hospital stethoscope shift caused OPERA-CE to collapse to 0.47 F1, choosing clip-independent GroupNorm/LayerNorm instead. We rejected from-scratch training because 17 Pneumonia patients hit a hard 0.57 F1 ceiling across every backbone, and rejected deploying the 112.7 MB Teacher directly because it took >1,500 ms on CPU. Combining Audio DASS Knowledge Distillation with our 4-layer Bidirectional Student Mamba and 1.58-bit Ternary QAT solved every bottleneck simultaneously: 0.438 MB, 47.7 ms CPU, and 0.6784 Macro-F1."*
