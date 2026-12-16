# Why We Chose Mamba Over Transformer for Edge Lung-Sound AI (Complete Plain-English Defence Guide)

**Project:** *Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare* (Audio Branch)  
**Purpose:** A crystal-clear, honest, jargon-free guide to defending **why we chose Mamba over Transformer** when examiners ask tough cross-examination questions about **speed, parameter count, Big-O scaling, RAM, disk size, and diagnostic accuracy**.

---

## Plain-English Decoder (For Anyone Reading This First Time)

| Term | What It Means in Simple Everyday Words |
|---|---|
| **Parameters (`1.21M`)** | The number of adjustable memory knobs inside the AI brain (`1.21 million`). Comparing Mamba and Transformer with the exact same `~1.21M` knobs makes the test 100% fair. |
| **Transformer (`O(T²)`)** | An AI design that compares **every moment in an audio clip against every other moment**. If the audio gets `10×` longer, the work jumps `10 × 10 = 100×` (`O(T²)`). |
| **Mamba (`O(T)`)** | A newer State-Space Model (SSM) that listens **step-by-step from start to finish** while keeping a running summary of important sounds. If the audio gets `10×` longer, the work only increases `10×` (`O(T)`). |
| **5-Second Clip (`79` frames)** | Every `5.0`-second stethoscope recording is turned into a `64 × 157` spectrogram image, then shrunk by our `Conv1d` stem into **`79` short time steps**. |
| **32-Bit (`FP32`) vs `1.58-Bit`** | Normal AI saves weights as `32-bit` decimals (`~4.66 MB`). Our `1.58-bit` AI simplifies weights to just **`{-1, 0, +1}`**, shrinking the file to **`0.438 MB`**. |
| **Teacher (`Audio DASS`) & KD** | Using a giant `112.71 MB` AI model to teach our tiny `1.21M` model during training (**Knowledge Distillation / KD**), then throwing the giant Teacher away. |

---

## 1. The 4 Hard Questions Examiners Ask (And Our Short Answer)

If an examiner looks at our benchmarks and says:
1. *"Your Transformer and Mamba both have `~1.21M` parameters — aren't they basically the same size and accuracy?"*
2. *"Transformer ran in **`3.56 ms`** on your laptop CPU while Mamba took **`60.9–105.3 ms`** — why didn't you just pick the faster Transformer?"*
3. *"How can you claim Mamba's `$O(T)$` beats Transformer's `$O(T²)$` if Transformer was faster on your dataset?"*
4. *"Why was Transformer's estimated ternary size **`1.28 MB`** while Mamba was **`0.438 MB`**?"*

**Short Answer:** We never bluff. Transformer really *was* faster on short `5`-second clips (`3.56 ms` vs `60.9–105.3 ms`), **and both easily pass our `< 500 ms` limit**. But at the **exact same `1.21M` size and Teacher**, **Mamba diagnosed patients better (`+4.21%` Accuracy, `+0.0426` Macro-F1, higher Pneumonia recall, far fewer false alarms)**, was genuinely packed and verified down to **`0.438 MB` (`1.58-bit`)**, and scales linearly (`$O(T)$`) for real 30–60 second clinic exams. In healthcare, **`+4.21%` higher accuracy in `0.06` seconds beats `-4.21%` worse diagnosis in `0.004` seconds.**

---

## 2. Question 1: "Are Parameters and Accuracy Really the Same?" → **NO!**

We ran **two completely fair, controlled experiments** where both architectures were locked to **`~1.21M` parameters**, fed the **exact same clean `4 kHz` Slaney Log-Mel spectrograms**, and tested on the **exact same unseen patients** (`0` leakage):

### Test A — Trained From Scratch (No Teacher, `112` Patients across Folds 1–3)

| Model (`~1.21M` Params, FP32, No Teacher) | Overall Accuracy (Folds 1–3) | Fold 2 Stability | False Pneumonia Alarms | Verdict |
|---|---:|---:|---:|---|
| **`Transformer v2`** | `72.32%` | **`60.00%`** *(crashed!)* | **`19` false alarms** (`26.9%` prec) | Unstable |
| **`Mamba v2`** | `72.32%` | **`80.00%`** | Much fewer false alarms | Stable |

### Test B — Both Trained With the Exact Same Teacher (`Audio DASS` KD, ALL `190` Patients across 5 Folds)

| Model (All 5 Folds · `190` Unseen Pts) | Params | Disk Size | Accuracy | Balanced Score (F1) | AUROC | Pneumonia Caught | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Transformer v2` (FP32 + Teacher KD)** | `1.21M` | `4.61 MB` | `73.16%` | `0.6358` | `0.8369` | `47.1%` (`21` false alarms) | **Loses Acc & Size** |
| **`Our Mamba` (FP32 + Teacher KD)** | `1.21M` | `4.66 MB` | **`75.26%`** | **`0.6570`** | **`0.8492`** | **`52.9%`** | Beats Transformer |
| **`★ Final Mamba` (`1.58-Bit` QAT + KD)** | **`1.21M`** | **`0.438 MB`** | **`77.37%`** | **`0.6784`** | **`0.8625`** | **`52.9%` (`58.8%` cal)** | **#1 Winner Overall** |

### Why Did Mamba Beat Transformer With the Exact Same `1.21M` Parameters?
- **Lung sounds are continuous physics waves, not words:** In a lung recording, breathing follows a continuous flow over time (air flows in smoothly, COPD airways narrow into continuous wheezes, or Pneumonia air sacs pop into sharp crackles).
- **Mamba's natural fit (`Inductive Bias`):** Mamba updates a continuous hidden state (`h_t = A·h_{t-1} + B·x_t`) step by step, acting like a smart learnable digital filter that remembers recent breath sounds and fades out older background noise.
- **Transformer's weakness on small medical datasets:** Self-attention treats all `79` time steps equally without any built-in notion of time order. With only `190` patients (`150` in training per fold), a `1.21M` Transformer overfits random pairs of noisy frames — causing Fold 2 crashes (`60%`) and `21` false Pneumonia alerts even with Teacher help.

---

## 3. Question 2: "Why Was Transformer Faster on CPU (`3.5 ms` vs `61–105 ms`), and Why Keep Mamba?"

### The Exact Technical Reason Transformer Ran Faster on Your Laptop
We measured both models live across **30 real 5.0-second clips** (`10 ICBHI + 10 KAUH + 10 BRACETS`) on a Windows 11 Intel CPU:

| Model & Runtime | Mean Latency (5s clip) | P95 Latency | NFR Budget (`< 500 ms`) |
|---|---:|---:|:---:|
| **`Transformer v2` (FP32, Eager PyTorch)** | **`3.56 ms`** | `4.39 ms` | **PASS** |
| **`Final 1.58-Bit Mamba` (Eager Python loop)** | **`105.33 ms`** | `125.71 ms` | **PASS (`4.7×` under limit)** |
| **`Final 1.58-Bit Mamba` (C++ TorchScript JIT)** | **`60.86 ms`** | `65.38 ms` | **PASS (`8.2×` under limit)** |

- **Why the gap?**
  1. **Mamba runs sequentially on Windows CPU:** PyTorch on Windows CPU does not have the custom CUDA `mamba_ssm` hardware scan kernel. So Eager Python loops step-by-step (`4 layers × 79 steps = 316 Python iterations`), spending most of its time in **loop overhead**, not math. Compiling the loop with PyTorch's **C++ TorchScript (`torch.jit.trace`)** already cuts it from `105 ms` down to **`60.86 ms`**.
  2. **Transformer runs in parallel:** `nn.TransformerEncoder` computes all `79` frames at the exact same time inside one pre-optimized C++/Intel-MKL matrix multiplication (`3.56 ms`).

### Why `60.9 ms` (`0.06 s`) Instead of `3.56 ms` Does NOT Make Transformer the Better Choice
1. **Our latency requirement is `< 500 ms` (half a second):** Both `60.9 ms` (`8.2×` faster than budget) and `105.3 ms` (`4.7×` faster than budget) pass easily. In a real rural clinic, a nurse or doctor cannot even blink in `0.06` seconds — saving `0.05` seconds is invisible to humans.
2. **Missing disease is NOT invisible:** Losing **`-4.21%` Accuracy (`73.16%` vs `77.37%`)**, losing **`-5.8%` Pneumonia Recall**, and generating **`21` false Pneumonia alarms** hurts real patients.

---

## 4. Question 3: "How Do We Defend `$O(T)$` vs `$O(T²)$` Honestly?"

Never claim *"$O(T)$ made our 5-second clip faster than Transformer"* — because at `5` seconds (`79` frames), `$79^2 = 6,241$` is tiny, so `$O(T^2)$` hasn't become a bottleneck yet!

Here is the **honest, textbook defence** of `$O(T)$` vs `$O(T^2)$`:

| Audio Length | Frames (`T`) | Transformer Attention Pairs (`T²`) | Mamba Scan Steps (`T`) | What Happens on Low-End Edge Hardware |
|---|---:|---:|---:|---|
| **5 seconds** *(current clip)* | `79` | `6,241` *(tiny)* | `79` | Parallel C++ attention is faster (`3.56 ms` vs `60.9 ms`) |
| **30 seconds** *(6-spot clinic exam)* | `474` | `224,676` (`36×` larger) | `474` (`6×` larger) | Attention starts consuming heavy RAM |
| **60 seconds** *(continuous monitoring)* | `948` | `898,704` (`144×` larger) | `948` (`12×` larger) | Mamba keeps `$O(1)$` constant memory state; `$O(T²)$` balloons |
| **Raw long audio (`Gu & Dao 2023`, p. 15)** | `16,000` | `256,000,000` *(OOM!)* | `16,000` | Transformers crashed / couldn't even run in outer blocks |

**How to say it to an examiner:**  
*"We agree that at `5` seconds (`T = 79`), quadratic attention `$O(T²)$` is tiny enough to run very fast in C++. We chose Mamba's linear `$O(T)$` architecture for two real reasons: first, it achieved `+4.21%` higher accuracy at the exact same `1.21M` size; second, when rural clinics scale from single `5s` clips to full `30–60s` continuous chest exams on cheap laptops, Mamba's memory stays flat (`O(1)` recurrent state) instead of blowing up quadratically."*

---

## 5. Question 4: "What About RAM Usage, Disk Size & Why Transformer Estimated `1.28 MB`?"

### 1. Measured Python Allocation RAM (`tracemalloc` on Laptop CPU)
During model loading + 30-clip inference (`NFR_MASTER_SUMMARY.txt`):
- **`Our Mamba (FP32, KD)`:** `0.20 MB` peak Python alloc RAM
- **`★ Final 1.58-Bit Mamba`:** `0.26 MB` peak Python alloc RAM *(includes unpacking buffers)*
- **`Transformer v2 (FP32, KD)`:** `0.26 MB` peak Python alloc RAM
*(Honest note: `tracemalloc` measures Python-heap allocations during load/inference; PyTorch C++ weight tensors add `~4.6–5.6 MB` inside OS RSS memory for FP32 models.)*

### 2. Why Did Transformer Estimate `1.28 MB` While Mamba Packed to `0.438 MB`?
In `stage5a_fp32_student_transformer_v2_distill_5fold_colab_pipeline.ipynb` (Cell 8), the script estimated theoretical ternary size using:
```python
proj_ternary_mb = (linear_params * 0.25 + (deploy_params - linear_params) * 2.0) / (1024 ** 2)
```
- **Why `1.28 MB` happened:** Inside PyTorch's `nn.TransformerEncoderLayer`, the `Q/K/V` attention weights (`442,368` params) are stored inside `MultiheadAttention.in_proj_weight` — **not** as separate `nn.Linear` layers — so the loop missed them (plus `PositionalEncoding` and `Conv1d` stem) and priced `~590K` params at `2.0` bytes (`FP16`) instead of `0.25` bytes (`2-bit`).
- **Be 100% honest about this in your defence:** Do **not** claim *"Transformers mathematically cannot shrink below `1.28 MB`."* If someone manually rewrote `MultiheadAttention` `Q/K/V` and `Conv1d` into custom `BitLinear`/`BitConv1d` modules and ran full `1.58-bit` QAT on Transformer, its disk size would also be around `~0.44–0.48 MB`.
- **Our real advantage:** We **actually built, QAT-trained, 2-bit packed, unpacked, and 5-fold verified** our Mamba at **`0.438 MB`** (`1,130,496` ternary weights = `93.7%` in `0.270 MB`, `76,419` FP16/other params = `6.3%`), and even against the **FP32** Transformer, our `0.438 MB` Mamba is **`10.5×` smaller AND `+4.21%` more accurate**.

---

## 6. Ready-to-Memorize Defence Scripts

### Short 20-Second Answer (If Time Is Tight)
> *"We tested a parameter-matched `1.21M` Transformer trained with the exact same Teacher across all `190` unseen patients. While Transformer ran faster on short `5`-second clips (`3.5 ms` vs `61–105 ms` — both well within our `< 500 ms` limit), Transformer scored **`73.16%`** with `21` false Pneumonia alarms, whereas our `0.438 MB` `1.58-bit` Mamba reached **`77.37%` (`+4.21%`)** and **`0.6784` F1**. In clinical triage, higher accuracy in `0.06` seconds on a `0.438 MB` offline model beats a less accurate model that finishes `0.05` seconds earlier."*

### Follow-Up Cheat Sheet

| Examiner Pushback | Your Exact 1-Line Answer |
|---|---|
| *"If accuracy is only `+4%` apart, isn't `3.5 ms` better?"* | *"Our target is `< 500 ms`. `61–105 ms` already passes easily, and `+4.21%` accuracy (`+0.0426` F1) with fewer missed Pneumonia cases is clinically much more valuable than saving `50 ms`."* |
| *"Why didn't `$O(T)$` beat `$O(T²)$` in speed?"* | *"Because `5s` is only `79` frames (`79²` is tiny) and Windows CPU runs C++ attention vs PyTorch's Python scan loop. `$O(T)$` wins when exams scale to `30–60s` (`1,000+` frames) or run on a fused C++ scan kernel."* |
| *"Could a `1.58-bit` Transformer also be `0.44 MB`?"* | *"Yes, theoretically ~`0.45 MB` if its attention `Q/K/V` weights were rewritten with `BitLinear`, though PyTorch's default layer left our script's estimate at `1.28 MB`. Either way, Mamba outperformed Transformer at the exact same `1.21M` scale."* |


---

## 7. Why Mamba Settles / Converges More Easily on This Dataset

- **Self-attention needs huge datasets; clinical auscultation is small (`190` patients):** Transformers have no built-in sense of time ordering, so on noisy multi-hospital recordings they easily overfit isolated frames. Across Folds 1–3 from scratch, Transformer crashed to **`60.0%` on Fold 2** with **`19` false Pneumonia alarms** (`26.9%` precision), whereas Mamba stayed rock-solid at **`80%–85%`**.
- **Built-in continuous audio bias:** Mamba's sequential recurrence (`h_t = A·h_{t-1} + B·x_t`) acts like a natural continuous filter over inhale/exhale waveforms, letting it settle more smoothly across folds — beating Transformer even when both receive identical **Teacher Distillation (`KD`)** (`75.26%` FP32 / **`77.37%` `1.58-Bit`** vs Transformer's `73.16%`).

---

## 8. Direct 3-Step Speed Defence (`61–105 ms` vs `3.5 ms`)

1. **Budget Already Passed (`< 500 ms` NFR):** Mamba runs in **`60.9 ms` (C++ TorchScript)** / **`105.3 ms` (Python)** on a plain Windows laptop CPU — **`5×–8×` faster** than required. A clinician waiting `0.06 s` vs `0.004 s` feels zero difference.
2. **Runtime Artifact, Not Architecture Flaw:** PyTorch executes Transformer with a pre-compiled C++/MKL matrix kernel on `79` short frames, whereas Windows CPU lacks a fused C++ Mamba scan kernel. *(TorchScript tracing already cut Mamba by `1.5×` without writing any C++.)*
3. **Clinical Priority:** In rural medical screening, you never trade away **`+4.21%` higher accuracy (`77.37%` vs `73.16%`)**, higher Pneumonia stability, and verified **`0.438 MB`** offline deployment just to save **`0.05` seconds** on a test that already runs in under a tenth of a second.
