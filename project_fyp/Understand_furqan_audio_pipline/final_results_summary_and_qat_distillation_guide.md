# Final Results Summary (`32-Bit Scratch` vs. `32-Bit Distilled` vs. `1.58-Bit Ternary`) & How QAT + Distillation Worked

> **Purpose of this guide:** Give you **one clean master cheat sheet** of our most important 5-fold results (`190` unseen patients, `0` leakage), **one simple line explaining how to read every metric**, and a **crystal-clear answer** on whether we used **Quantization-Aware Training (QAT)**, **Knowledge Distillation (KD)**, or **both**.

---

## Part 1: Most Important Results Table (Full 5-Fold CV — All `190` Unseen Patients)

| Important Metric | **32-Bit From Scratch** *(Run 14: SincNet + Mamba-3)* | **32-Bit Distilled** *(Stage 5A: Log-Mel + Student Mamba)* | **1.58-Bit Ternary** *(Stage 5B-2: QAT + KD, Packed 2-Bit)* |
| :--- | :---: | :---: | :---: |
| **Real Model Size on Disk** | `7.30 MB` | `4.66 MB` *(24× smaller than Teacher)* | **`0.438 MB`** *(**10.63×** smaller than FP32, **257×** smaller than Teacher!)* |
| **CPU Speed (5s Lung Clip)** | `1,151.1 ms` *(FAILS `< 500 ms`)* | **`34.0 ms`** *(PASS!)* | **`47.7 ms`** *(PASS — `24×` faster than Run 14!)* |
| **Overall Accuracy** | `74.61%` | `75.26%` (`143/190`) | **`77.37%`** (`147/190`) *(Matches `112.7 MB` Teacher!)* |
| **Pooled Macro-F1** *(Main Metric)* | `0.5698` | `0.6570` *(+8.72% vs Scratch)* | **`0.6784`** *(**#1 Best Overall** — beats FP32 & Teacher!)* |
| **Pooled AUROC** | `0.8344` | `0.8492` *(Mean `0.8656`)* | **`0.8625`** *(Mean **`0.8822`**!)* |
| **Pneumonia Sensitivity (`17` pts)** | `23.5%` (`4/17`) | **`52.9%`** (`9/17`) *(2.25× higher!)* | **`52.9%`** (`9/17`) *(Calib `58.8%`; `0%` drop vs FP32!)* |
| **Official ICBHI Score** | — | `83.19%` | **`87.03%`** *(Se `97.1%`, Sp `76.9%`)* |

*(Bonus reference: Our **8-Bit INT8 Post-Training Quantization** baseline — zero retraining — scored **`1.75 MB`**, **`32.9 ms` CPU**, **`70.00%` Acc**, **`0.6208` Macro-F1**, **`0.8411` AUROC**, **`64.7%` Pneumonia**, and **`85.11%` ICBHI Score**.)*

---

## Part 2: How to Read Every Row (One Clear Line Per Metric!)

1. **Real Model Size on Disk (`7.30 MB → 4.66 MB → 0.438 MB`):**
   - **How to read it:** Smaller means easier to store and load on a cheap rural clinic laptop; **`0.438 MB`** is a **real 2-bit packed file** (`4` weights per byte) that is **`10.63×` smaller than 32-bit FP32** (passing our Proposal's `>= 10×` and `< 4 MB` goal!).
2. **CPU Speed (`1,151.1 ms → 34.0 ms → 47.7 ms`):**
   - **How to read it:** Time to diagnose one 5-second lung recording on a normal laptop CPU (no GPU); our old model took over `1.1` seconds (too slow), while our final 1.58-bit model takes **`47.7 ms` — `10×` faster than our `< 500 ms` limit!**
3. **Overall Accuracy (`74.61% → 75.26% → 77.37%`):**
   - **How to read it:** Out of `190` completely unseen patients across 3 hospitals, our final `0.438 MB` 1.58-bit model gets **`147` patients right (`77.37%`)** — matching the `257×` bigger `Audio DASS` Teacher!
4. **Pooled Macro-F1 (`0.5698 → 0.6570 → 0.6784`):**
   - **How to read it:** The fairest single score because Healthy, COPD, and rare Pneumonia each count equally (`1/3`); jumping from **`0.5698` (from scratch) → `0.6570` (distilled) → `0.6784` (1.58-bit ternary)** proves Distillation gave a huge `+8.7%` boost AND 1.58-bit QAT actually **improved** another `+2.1%`!
5. **Pooled AUROC (`0.8344 → 0.8492 → 0.8625`):**
   - **How to read it:** Measures how cleanly the model ranks sick vs. healthy patients across all thresholds (`0.50` = guessing, `1.00` = perfect); **`0.8625` pooled (`0.8822` fold average)** means strong, reliable disease separation across all 3 hospitals.
6. **Pneumonia Sensitivity (`23.5% → 52.9% → 52.9%`):**
   - **How to read it:** Out of `17` dangerous Pneumonia patients, from-scratch only caught `4` (`23.5%`), whereas both our Distilled FP32 and 1.58-Bit Ternary models caught **`9/17` (`52.9%` Argmax, `10/17` = `58.8%` Calib)** — more than **double** from-scratch and **`0%` drop** after ternary quantization (passes our `<= 3%` drop limit!).
7. **Official ICBHI Score (`83.19% → 87.03%`):**
   - **How to read it:** Average of sick-patient detection (`97.1%`) and healthy-patient clearance (`76.9%`) on the standard ICBHI 2017 benchmark; **`87.03%`** proves strong clinical reliability on the official literature dataset.

---

## Part 3: Did We Use QAT, Knowledge Distillation, or Both? (Simple English!)

**Short Answer: In our final 1.58-Bit Ternary model, we used BOTH — Quantization-Aware Training (QAT) AND Knowledge Distillation (KD) TOGETHER!**

Here is the exact breakdown of what each stage used:

| Model Stage | Did We Use **Knowledge Distillation (KD)**? | Did We Use **Quantization**? | Exact Method Name |
| :--- | :---: | :---: | :--- |
| **32-Bit From Scratch (`Run 14`)** | No | No (FP32) | Standard Supervised Training |
| **32-Bit Distilled (`Stage 5A`)** | **YES** *(from `Audio DASS` Teacher)* | No (FP32) | **Knowledge Distillation (KD) only** |
| **8-Bit INT8 (`Stage 5B Part 1`)** | No *(no retraining)* | **YES** *(8-bit)* | **Post-Training Quantization (PTQ) only** |
| **1.58-Bit Ternary (`Stage 5B Part 2`)** | **YES** *(from `Audio DASS` Teacher)* | **YES** *(`{-1, 0, +1}` + INT8 acts)* | **BOTH: Gradual QAT + Knowledge Distillation!** |

### How **QAT + KD** Worked Together in Simple English (Why `1.58-Bit` Beat `8-Bit` AND `32-Bit`!)
1. **Why Blind `8-Bit PTQ` Dropped (`0.6570 → 0.6208`):**
   - In **Post-Training Quantization (`PTQ`)**, we took the trained 32-bit weights and rounded them blindly to 8-bit **without retraining**. The model couldn't adjust to the rounding error, so accuracy dipped slightly (`-3.6%` F1).
2. **Why `1.58-Bit QAT + KD` Actually IMPROVED (`0.6570 → 0.6784`)!**
   - **Warm-Start:** Instead of starting from random numbers, we started from our already-good **Stage 5A 32-bit Student weights**.
   - **Quantization-Aware Training (`QAT`):** During the forward pass, `93.7%` of weights (`1,130,496` parameters inside `BitLinear` and `BitConv1d`) are forced into ONLY three values **`{-1, 0, +1}`** (and activations into 8-bit integers). During the backward pass, the **Straight-Through Estimator (`STE`)** lets gradients flow cleanly back to shadow 32-bit copies so weights learn *how to perform well while restricted to `{-1, 0, +1}`*!
   - **Gradual Warmup (Proposal Table 7 Fix):** For Epochs `1–4`, we slowly blended ternary strength (`0.25 → 0.50 → 0.75 → 1.00`) so the model never shocked or collapsed; for Epochs `5–20`, it trained at **100% pure ternary (`q = 1.0`)**.
   - **Knowledge Distillation (`KD`) During QAT:** At every step of QAT, the frozen `Audio DASS` Teacher kept guiding the Student with soft probabilities (`55% KL`) + `768`-dim feature alignment (`30% CosFeat`), preventing quantization noise from breaking the decision boundary!
   - **Why did `1.58-Bit` beat `32-Bit` (`0.6784` vs `0.6570`)?** Because forcing weights to `{-1, 0, +1}` naturally sets **`~31%` of weights to exact `0`**, acting like a built-in regularizer that stops overfitting on our small `190`-patient dataset!
   - **Real 2-Bit Disk Packing:** After QAT finished, we threw away the shadow 32-bit copies, packed `4` ternary weights into each single `uint8` byte (`0.438 MB` on disk!), reloaded that tiny file from disk, and proved it achieves **`77.37%` Acc / `0.6784` Macro-F1**!

---

## 20-Second Defense Summary (Say This Out Loud!)

> *"We didn't just round our weights after training — for our final 1.58-bit audio encoder, we combined **gradual Quantization-Aware Training (QAT)** with **Knowledge Distillation (KD)** from our Audio DASS Teacher. Starting from our distilled 32-bit Student (`4.66 MB`, `0.6570` Macro-F1), QAT+KD compressed 93.7% of weights into `{-1, 0, +1}` and packed them into a real **`0.438 MB`** 2-bit file (`10.63×` smaller than 32-bit, `257×` smaller than the Teacher). Thanks to ternary regularization and Teacher guidance, our `0.438 MB` 1.58-bit model actually **improved** Macro-F1 to **`0.6784`**, accuracy to **`77.37%`**, and ICBHI score to **`87.03%`** — running in **`47.7 ms`** on a normal CPU laptop."*
