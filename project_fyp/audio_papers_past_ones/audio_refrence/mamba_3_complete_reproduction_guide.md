# Mamba-3 Complete Technical Reference & From-Scratch Reproduction Guide

---

## 1. Research Selection & Verification Overview

### 1.1 Foundational Paper Metadata
* **Exact Paper Title:** *Mamba-3: Improved Sequence Modeling using State Space Principles*
* **Authors:** Aakash Lahoti\*, Kevin Y. Li\*, Berlin Chen\*, Caitlin Wang\*, Aviv Bick, J. Zico Kolter, Tri Dao†, and Albert Gu† (\*Equal Contribution, †Equal Advising; Carnegie Mellon University, Princeton University, Together AI, Cartesia AI).
* **Publication Date & Venue:** March 16, 2026 (arXiv v1); Published in *Proceedings of the International Conference on Learning Representations (ICLR 2026)*.
* **Direct Paper Links:**
  * arXiv Abstract: https://arxiv.org/abs/2603.15569
  * Direct PDF: https://arxiv.org/pdf/2603.15569
  * Full HTML Paper: https://arxiv.org/html/2603.15569v1
  * OpenReview ICLR 2026 PDF: https://openreview.net/pdf?id=HwCvaJOiCj
  * Authors' Official Technical Blog: https://goombalab.github.io/blog/2026/mamba3-part1/ and https://goombalab.github.io/blog/2026/mamba3-part2/
  * DOI: `10.48550/arXiv.2603.15569`
* **Official GitHub Repository & Implementation Files:**
  * Repository Root: https://github.com/state-spaces/mamba
  * Production Mamba-3 Module: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba3.py
  * Language Model Backbone Wrapper: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/models/mixer_seq_simple.py
  * Standalone Readable Pure-PyTorch Implementation: https://github.com/rishikksh20/mamba3-pytorch
* **Official Pretrained Language Model Checkpoints (Hugging Face — 8 Models Total):**
  * **SISO Family ($R = 1$):**
    * `state-spaces/mamba3-siso-187m`: https://huggingface.co/state-spaces/mamba3-siso-187m
    * `state-spaces/mamba3-siso-443m`: https://huggingface.co/state-spaces/mamba3-siso-443m
    * `state-spaces/mamba3-siso-893m`: https://huggingface.co/state-spaces/mamba3-siso-893m
    * `state-spaces/mamba3-siso-1.5b`: https://huggingface.co/state-spaces/mamba3-siso-1.5b
  * **MIMO Family ($R = 4$):**
    * `state-spaces/mamba3-mimo-187m`: https://huggingface.co/state-spaces/mamba3-mimo-187m
    * `state-spaces/mamba3-mimo-444m`: https://huggingface.co/state-spaces/mamba3-mimo-444m
    * `state-spaces/mamba3-mimo-894m`: https://huggingface.co/state-spaces/mamba3-mimo-894m
    * `state-spaces/mamba3-mimo-1.5b`: https://huggingface.co/state-spaces/mamba3-mimo-1.5b

---

### 1.2 Three-Tier Verification Matrix: Paper vs. Official Code vs. Recommendations

| Component | Explicitly Reported in Paper (`arXiv:2603.15569`) | Verified in Official Codebase (`mamba3.py` & HF `config.json`) | Engineering Recommendation for Custom Reproduction |
| :--- | :--- | :--- | :--- |
| **Data-Dependent $A_t$ vs. Static $A$** | Remark 1 states Mamba-3 switches to data-dependent $A_t \lt 0$ so all SSM parameters are data-dependent (with similar empirical performance to static $A$). | `mamba3.py` projects `A_raw` per token and enforces negativity via `-F.softplus(A_raw).clamp(min=A_floor)` with `"A_floor": 0.0001`. | Clamp $-\text{Softplus}(A_{\text{raw}}) \le -10^{-4}$ in `FP32` to guarantee $\alpha_t \in (0, 1)$. |
| **Elimination of `Conv1d`** | Section 3.1 proves Exponential-Trapezoidal discretization induces a 2-tap state-input convolution that, paired with $\mathbf{B},\mathbf{C}$ biases, replaces the external `Conv1d`. | Official HF `config.json` files omit `d_conv` entirely and initialize `B_bias = 1.0`, `C_bias = 1.0` applied *after* `RMSNorm` on $\mathbf{B}$ and $\mathbf{C}$. | Omit `Conv1d` in pure Mamba-3 models; initialize `B_bias` and `C_bias` to **all ones (`1.0`)**, not zeros! |
| **Rotary Fraction (`rope_fraction`)** | Proposes complex-valued state transition via data-dependent RoPE on $\mathbf{B}_t$ and $\mathbf{C}_t$. | `config.json` sets `"rope_fraction": 0.5` ($64$ rotated dims + $64$ unrotated dims for $N=128$). | Use `rope_fraction = 0.5` so the model retains both oscillatory (underdamped) and non-oscillatory decay channels. |
| **Macro Architecture (`Mamba-3 + SwiGLU`)** | Section 3.4 specifies alternating Mamba-3 and SwiGLU MLP blocks with pre-norm (Llama-style). | `config.json` sets `n_layer = 24` and `d_intermediate = 4096` (SISO 1.5B) vs. `3824` (MIMO 1.5B) to keep total parameters identical. | Include the interleaved SwiGLU MLP block (`d_intermediate = 2 * d_model` for SISO) when building a Mamba-3 LM. |
| **Inference Cache Structure** | Notes that trapezoidal update depends on $\mathbf{B}_{t-1}x_{t-1}$ and RoPE accumulates angles. | `allocate_inference_cache` in `mamba3.py` returns a **4-tuple**: `(angle_dt_state, ssm_state, k_state, v_state)`. | Carry all recurrent states across decoding steps so `step()` matches `forward()`. |

---

## 2. Research Objectives, Mathematical Theory & Complete Architecture

### 2.1 Why Mamba-3 Was Needed (The Inference-First Paradigm)
While Mamba-2 optimized training speed by mapping the SSM to Tensor Core matrix multiplications, the authors of Mamba-3 identified three fundamental limitations in Mamba-2:
1. **First-Order Discretization Error ($O(\Delta_t^2)$):** Mamba-1 and Mamba-2 approximated the continuous state-input integral using right-endpoint **Exponential-Euler** integration ($\mathbf{h}_t = e^{\Delta_t A_t}\mathbf{h}_{t-1} + \Delta_t \mathbf{B}_t x_t$). This loses accuracy when $\Delta_t$ is large and cannot perform local token mixing without an external `Conv1d` layer.
2. **Inability to Track Oscillatory or Parity States:** Restricting the state transition matrix to a positive real decay scalar $\alpha_t = e^{\Delta_t A_t} \in (0, 1)$ means the hidden state can only shrink in magnitude along a fixed direction—it can never negate or rotate its phase. Consequently, Mamba-2 completely fails (`~50%` random guessing) on basic state-tracking tasks such as running parity or modular arithmetic.
3. **Low Arithmetic Intensity During Decoding:** During autoregressive generation ($T = 1$), a single Mamba-2 head loads its $P \times N$ state from HBM memory, performs a rank-1 outer product $\mathbf{x}_t \mathbf{B}_t^\top$ ($\sim 2.5$ ops/byte), and writes the state back. Because an NVIDIA H100 SXM5 GPU has a compute-to-memory-bandwidth ratio of $\sim 295$ ops/byte in `BF16`, $>98\%$ of the GPU's compute units sit idle waiting on memory bandwidth during Mamba-2 decoding.

---

### 2.2 Complete Mathematical Formulations of Mamba-3's Three Core Innovations

#### 1. Innovation 1: Exponential-Trapezoidal Discretization (Proposition 1)
Consider the continuous-time linear time-varying (LTV) state space ODE:
$$\dot{\mathbf{h}}(t) = A(t)\mathbf{h}(t) + \mathbf{B}(t)x(t), \qquad y(t) = \mathbf{C}(t)^\top \mathbf{h}(t)$$
Applying the exact **Variation of Constants** formula over time step interval $[\tau_{t-1}, \tau_t]$ of width $\Delta_t = \tau_t - \tau_{t-1}$ with right-hand transition approximation $A(s) \approx A_t \lt 0$ yields:
$$\mathbf{h}_t = \exp(\Delta_t A_t)\mathbf{h}_{t-1} + \int_{\tau_{t-1}}^{\tau_t} \exp\left((\tau_t - \tau)A_t\right)\mathbf{B}(\tau)x(\tau)\,d\tau$$

Instead of approximating the integral using only the right endpoint $\tau = \tau_t$ (Exponential-Euler), **Mamba-3 approximates the integrand as a data-dependent convex combination of both endpoints** $\tau_{t-1}$ (where the exponential factor is $e^{\Delta_t A_t}$) and $\tau_t$ (where the exponential factor is $e^0 = 1$), controlled by a learned sigmoid gate $\lambda_t = \sigma(\text{trap}_t) \in [0, 1]$:
$$\mathbf{h}_t = \alpha_t \mathbf{h}_{t-1} + \beta_t \mathbf{B}_{t-1}x_{t-1} + \gamma_t \mathbf{B}_t x_t$$
where:
$$\alpha_t = \exp(\Delta_t A_t) \in (0, 1), \qquad \beta_t = (1 - \lambda_t)\,\Delta_t\,\exp(\Delta_t A_t), \qquad \gamma_t = \lambda_t\,\Delta_t$$

**Table 2.1: Discretization Comparison (Paper Table 1)**

| Discretization Scheme | $\alpha_t$ (State Decay) | $\beta_t$ (Previous Input Weight) | $\gamma_t$ (Current Input Weight) | Local Truncation Error | Models Using It |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Forward Euler** | $1 + \Delta_t A_t$ | $0$ | $\Delta_t$ | $O(\Delta_t^2)$ | Classical ODE |
| **Zero-Order Hold (ZOH)** | $\exp(\Delta_t A_t)$ | $0$ | $A_t^{-1}(\exp(\Delta_t A_t) - 1)$ | $O(\Delta_t^2)$ | S4D, S5 |
| **Exponential-Euler** | $\exp(\Delta_t A_t)$ | $0$ | $\Delta_t$ | $O(\Delta_t^2)$ | **Mamba-1, Mamba-2** |
| **Exponential-Trapezoidal** | $\exp(\Delta_t A_t)$ | $(1 - \lambda_t)\Delta_t \exp(\Delta_t A_t)$ | $\lambda_t \Delta_t$ | **$O(\Delta_t^3)$** | **Mamba-3** |

**Dual SSD Matrix Mask Decomposition of Mamba-3:**
Unrolling the Exponential-Trapezoidal recurrence from $\mathbf{h}_0 = \gamma_0 \mathbf{B}_0 x_0$ produces the exact SSD matrix form $\mathbf{Y} = (\mathbf{L}_{\text{Mamba3}} \odot (\mathbf{C}\mathbf{B}^\top))\mathbf{X}$ where $\mathbf{L}_{\text{Mamba3}} \in \mathbb{R}^{T \times T}$ factors into a product of Mamba-2's lower-triangular decay mask and a lower-bidiagonal size-2 convolution matrix:
$$\mathbf{L}_{\text{Mamba3}} = \begin{bmatrix} 1 & & & \\ \alpha_1 & 1 & & \\ \vdots & \ddots & \ddots & \\ \alpha_{T\cdots 1} & \cdots & \alpha_T & 1 \end{bmatrix} \begin{bmatrix} \gamma_0 & & & \\ \beta_1 & \gamma_1 & & \\ & \ddots & \ddots & \\ & & \beta_T & \gamma_T \end{bmatrix}$$

---

#### 2. Innovation 2: Complex-Valued State Space via Data-Dependent RoPE ("The RoPE Trick" — Proposition 2)
By allowing the continuous state transition matrix to be complex-diagonal $\text{Diag}(A_t \mathbf{I} + i \boldsymbol{\theta}_t)$ with $\boldsymbol{\theta}_t \in \mathbb{R}^{N/2}$, Proposition 2 proves that a complex SSM of dimension $N/2$ is isomorphic to a real SSM of dimension $N$ whose transition matrix is a scalar-decayed block-diagonal matrix of $2 \times 2$ rotation matrices $\exp(\Delta_t A_t)\mathbf{R}(\Delta_t \boldsymbol{\theta}_t)$:
$$\mathbf{h}_t = \alpha_t \mathbf{R}_t \mathbf{h}_{t-1} + \beta_t \mathbf{R}_t \mathbf{B}_{t-1} x_{t-1} + \gamma_t \mathbf{B}_t x_t, \qquad y_t = \mathbf{C}_t^\top \mathbf{h}_t$$
where $\mathbf{R}_t = \text{Diag}_{n=1}^{N/2} \begin{bmatrix} \cos(\Delta_t \theta_{t,n}) & -\sin(\Delta_t \theta_{t,n}) \\ \sin(\Delta_t \theta_{t,n}) & \cos(\Delta_t \theta_{t,n}) \end{bmatrix}$.

By defining the cumulative rotation matrix $\bar{\mathbf{R}}_t = \prod_{s=0}^{t} \mathbf{R}_s^\top = \mathbf{R}\left(-\sum_{s=0}^{t} \Delta_s \boldsymbol{\theta}_s\right)$ and applying a change of basis $\tilde{\mathbf{h}}_t = \bar{\mathbf{R}}_t \mathbf{h}_t$, the rotation disappears from the state transition and is absorbed directly into **data-dependent Rotary Position Embeddings (RoPE)** on $\mathbf{B}_t$ and $\mathbf{C}_t$:
$$\tilde{\mathbf{B}}_t = \left(\prod_{s=0}^{t} \mathbf{R}_s^\top\right) \mathbf{B}_t, \qquad \tilde{\mathbf{C}}_t = \left(\prod_{s=0}^{t} \mathbf{R}_s^\top\right) \mathbf{C}_t$$
$$\tilde{\mathbf{h}}_t = \alpha_t \tilde{\mathbf{h}}_{t-1} + \beta_t \tilde{\mathbf{B}}_{t-1} x_{t-1} + \gamma_t \tilde{\mathbf{B}}_t x_t, \qquad y_t = \tilde{\mathbf{C}}_t^\top \tilde{\mathbf{h}}_t$$
Thus, Mamba-3 computes a complex oscillatory SSM using the exact same real-valued SSD Tensor Core kernels simply by rotating $\mathbf{B}_t$ and $\mathbf{C}_t$ prior to the scan!

---

#### 3. Innovation 3: Multi-Input Multi-Output (MIMO) Rank-$R$ Recurrence
In SISO Mamba-2/3, $\mathbf{x}_t \in \mathbb{R}^P$ and $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$. In **Mamba-3 MIMO** with rank $R$ ($R = 4$), each head projects rank-$R$ matrices:
$$\mathbf{X}_t \in \mathbb{R}^{P \times R}, \qquad \tilde{\mathbf{B}}_t \in \mathbb{R}^{N \times R}, \qquad \tilde{\mathbf{C}}_t \in \mathbb{R}^{N \times R}$$
* **Rank-$R$ State Update (Same $P \times N$ State Shape!):**
  $$\mathbf{H}_t = \alpha_t \mathbf{H}_{t-1} + \beta_t \left(\mathbf{X}_{t-1} \tilde{\mathbf{B}}_{t-1}^\top\right) + \gamma_t \left(\mathbf{X}_t \tilde{\mathbf{B}}_t^\top\right) \in \mathbb{R}^{P \times N}$$
* **Rank-$R$ Readout, Gating & Reduction:**
  $$\mathbf{Y}_t = \mathbf{H}_t \tilde{\mathbf{C}}_t + \mathbf{D} \odot \mathbf{X}_t \in \mathbb{R}^{P \times R}$$
  $$\mathbf{y}_t = \left(\mathbf{Y}_t \odot \text{SiLU}(\mathbf{Z}_t)\right) \mathbf{w}_{\text{mimo\_o}} \in \mathbb{R}^P$$
* **FLOPs & Arithmetic Intensity Scaling:** Setting chunk size $C$ such that $C \cdot R = N = P$ yields a total chunk scan FLOP count of **$8 T R N^2$**—an exact **$R$-fold ($4\times$) increase in compute FLOPs** and arithmetic intensity while keeping the HBM state size $P \times N$ completely unchanged.

---

### 2.3 Complete Model Configurations (`187M` to `1.5B` SISO & MIMO)

Unlike Mamba-2 (`d_intermediate = 0`), Mamba-3 adopts the Llama macro-architecture where each layer $l \in \{1, \dots, n_{\text{layer}}\}$ alternates **1 Mamba-3 Mixer block** and **1 SwiGLU Gated MLP block** with pre-layer `RMSNorm`:
$$\mathbf{u}_{\text{mid}} = \mathbf{u} + \text{Mamba3}\left(\text{RMSNorm}(\mathbf{u})\right)$$
$$\mathbf{u}_{\text{out}} = \mathbf{u}_{\text{mid}} + \text{SwiGLU}\left(\text{RMSNorm}(\mathbf{u}_{\text{mid}})\right)$$

**Table 2.2: Exact Configurations from Official Hugging Face `config.json` Files (`state-spaces/mamba3-*`)**

| Model Checkpoint | Variant | Total Params | `n_layer` | `d_model` ($D$) | `d_inner` ($2D$) | `d_intermediate` (SwiGLU MLP) | `nheads` ($H$) | `headdim` ($P$) | `d_state` ($N$) | `mimo_rank` ($R$) | `chunk_size` ($Q$) | `rope_fraction` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mamba3-siso-187m`** | SISO | $187\text{M}$ | $12$ | $768$ | $1,536$ | $1,536$ | $24$ | $64$ | $128$ | $1$ | $64$ | $0.5$ |
| **`mamba3-mimo-187m`** | MIMO | $187\text{M}$ | $12$ | $768$ | $1,536$ | $1,344$ | $24$ | $64$ | $128$ | $4$ | $16$ | $0.5$ |
| **`mamba3-siso-443m`** | SISO | $443\text{M}$ | $24$ | $1,024$ | $2,048$ | $2,048$ | $32$ | $64$ | $128$ | $1$ | $64$ | $0.5$ |
| **`mamba3-mimo-444m`** | MIMO | $444\text{M}$ | $24$ | $1,024$ | $2,048$ | $1,856$ | $32$ | $64$ | $128$ | $4$ | $16$ | $0.5$ |
| **`mamba3-siso-893m`** | SISO | $893\text{M}$ | $24$ | $1,536$ | $3,072$ | $3,072$ | $48$ | $64$ | $128$ | $1$ | $64$ | $0.5$ |
| **`mamba3-mimo-894m`** | MIMO | $894\text{M}$ | $24$ | $1,536$ | $3,072$ | $2,816$ | $48$ | $64$ | $128$ | $4$ | $16$ | $0.5$ |
| **`mamba3-siso-1.5b`** | SISO | $1.49\text{B}$ | $24$ | $2,048$ | $4,096$ | $4,096$ | $64$ | $64$ | $128$ | $1$ | $64$ | $0.5$ |
| **`mamba3-mimo-1.5b`** | MIMO | $1.50\text{B}$ | $24$ | $2,048$ | $4,096$ | $3,824$ | $64$ | $64$ | $128$ | $4$ | $16$ | $0.5$ |

*(Note: Notice how $Q \times R = 64 \times 1 = 16 \times 4 = 64 = P$ across all SISO and MIMO models, satisfying the optimal Tensor Core tiling condition $C \cdot R = P$ derived in Section 3.3 of the paper!)*

---

## 3. Dataset and Complete Data Preparation Pipeline

### 3.1 Pretraining Dataset: FineWeb-Edu (`100B` Tokens)
* **Dataset Name:** **FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`, subset `sample-100BT`).
* **Direct Link:** https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
* **Filtering & Curation:** Filtered from $1.3\text{ Trillion}$ tokens of CommonCrawl using an educational quality classifier distilled from `Llama-3-70B-Instruct`, retaining only web pages scoring $\ge 3$ on a 5-point educational rubric, followed by MinHash deduplication.
* **Tokenization (`meta-llama/Llama-3.1-8B`):**
  * Uses the official **Llama-3 Tiktoken BPE Tokenizer** with vocabulary size **$V = 128,256$** (`128,000` base BPE tokens + `256` reserved special tokens; `<|end_of_text|>` ID = `128001`).
  * Because $V = 128,256 > 65,535$, pre-tokenized binary shards **must be stored as `np.uint32` (4 bytes/token)** rather than `np.uint16`.
* **Context Length & Packing:** Packed into contiguous sequences of length **$T = 2,048$ tokens** (`2,049` before input/target shift).

### 3.2 Synthetic State-Tracking & Retrieval Evaluation Datasets
1. **Parity & Modular Arithmetic (Section 4.5 & Appendix):**
   * **Parity:** Input is a sequence of bits $u_1, \dots, u_T \in \{0, 1\}$; target at every step $t$ is $y_t = (\sum_{s=1}^t u_s) \bmod 2$.
   * **Training Curriculum:** Trained with sequence length curriculum rising from $T = 40$ to $T = 160$, and evaluated on out-of-distribution length **$T = 256$** using scaled accuracy ($\frac{\text{Acc} - \text{Chance}}{1 - \text{Chance}} \times 100$).
2. **Real-World Extractive Retrieval (`2K` Cloze Format — Section 4.2):**
   * **SWDE** (Structured Web Data Extraction), **SQuAD**, **FDA**, **TriviaQA**, **NaturalQuestions (NQ)**, and **DROP**, truncated to match the $2,048$ training context window, alongside synthetic **Needle-In-A-Haystack (`NIAH-1`, `NIAH-2`, `NIAH-3`)**.

---

## 4. Complete Pretraining Pipeline From Scratch

1. **Initialization of Mamba-3 Specific Parameters (`mamba3.py`):**
   * **`B_bias` and `C_bias`:** Shape `(R, H, N)`, initialized to **all ones (`torch.ones`)**, applied *after* `RMSNorm(d_state)` (`BCNorm`) and group expansion. Marked `_no_weight_decay = True`.
   * **`dt_bias`:** Initialized via inverse softplus of log-uniform samples in $[0.001, 0.1]$ (`dt_min = 0.001`, `dt_max = 0.1`, `dt_init_floor = 0.0001`).
   * **`A_floor`:** Minimum positive clamp $10^{-4}$ applied to $\text{Softplus}(A_{\text{raw}})$ so $A_t = -\max(\text{Softplus}(A_{\text{raw}}), 10^{-4}) \le -10^{-4}$.
   * **`D` and `mimo_o`:** Skip connection $\mathbf{D}$ initialized to ones; MIMO rank reduction weight initialized so average across $R$ streams is preserved at step 0.
2. **Optimization & Precision:**
   * **Objective:** Standard Cross-Entropy loss over $V = 128,256$ vocabulary classes.
   * **Optimizer:** `AdamW` ($\beta_1 = 0.9, \beta_2 = 0.95$, `weight_decay = 0.1` on 2D weights, `0.0` on biases/norms/SSM scalars).
   * **Schedule:** Linear warmup followed by Cosine Annealing decay over **$100\text{B}$ tokens** ($T = 2,048$).
   * **Precision:** `BF16` mixed precision for matmuls, with `residual_in_fp32 = True` and `FP32` accumulation inside the Trapezoidal/RoPE scan.

---

## 5. Post-Training Analysis

* **Did the authors perform SFT, Instruction Tuning, or RLHF/DPO in the Mamba-3 paper?**
  * **No.** Like Mamba-2, all 8 official Mamba-3 checkpoints (`mamba3-siso-*` and `mamba3-mimo-*`) are **pure base pretrained models** trained on $100\text{B}$ tokens of FineWeb-Edu and evaluated zero-shot.
* **Architectural Post-Pretraining Experiments Conducted in the Paper (Section 4.3 — Hybridization & Length Extrapolation):**
  * The authors additionally trained and evaluated **Hybrid Mamba-3 + Attention models** (interleaving a small fraction of Multi-Head Attention layers with Mamba-3 layers) and investigated how internal normalization (`is_outproj_norm`) affects context-length extrapolation from $2\text{K}$ up to $16\text{K}$ tokens.

---

## 6. Evaluation Methodology and Complete Published Results

### 6.1 Complete Scaling Benchmark Across All 4 Model Sizes (`180M` to `1.5B` on `100B` FineWeb-Edu Tokens — Paper Table 3)

| Architecture Variant | `180M` FW-Edu PPL $\downarrow$ | `180M` 7-Task Avg (%) $\uparrow$ | `440M` FW-Edu PPL $\downarrow$ | `440M` 7-Task Avg (%) $\uparrow$ | `880M` FW-Edu PPL $\downarrow$ | `880M` 7-Task Avg (%) $\uparrow$ | `1.5B` FW-Edu PPL $\downarrow$ | `1.5B` 7-Task Avg (%) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer++** (Llama-style) | $16.89$ | $42.8$ | $13.03$ | $49.6$ | $11.42$ | $52.8$ | $10.51$ | $55.4$ |
| **Gated DeltaNet (GDN)** | **$16.52$** | $43.2$ | $13.01$ | $49.7$ | $11.37$ | $53.7$ | $10.45$ | $55.8$ |
| **Mamba-2** | $16.76$ | $42.9$ | $13.00$ | $49.6$ | $11.35$ | $53.4$ | $10.47$ | $55.7$ |
| **Mamba-3 (SISO, $R=1$)** | $16.59$ | **$43.4$** | **$12.87$** | **$49.8$** | **$11.23$** | **$54.4$** | **$10.35$** | **$56.4$** |
| **Mamba-3 (MIMO, $R=4$)** | **$16.46$** | **$43.5$** | **$12.72$** | **$51.0$** | **$11.11$** | **$55.3$** | **$10.24$** | **$57.6$** |

---

### 6.2 Complete Per-Task Breakdown at `1.5B` Scale (`100B` FineWeb-Edu Tokens — Paper Table 3)

| Model (`1.5B` Scale, $100\text{B}$ Tokens) | FW-Edu PPL $\downarrow$ | LAMBADA PPL $\downarrow$ | LAMBADA Acc (%) $\uparrow$ | HellaSwag Acc (%) $\uparrow$ | PIQA Acc (%) $\uparrow$ | ARC-Easy Acc (%) $\uparrow$ | ARC-Chal Acc (%) $\uparrow$ | WinoGrande Acc (%) $\uparrow$ | OpenBookQA Acc (%) $\uparrow$ | **7-Task Average (%) $\uparrow$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer-1.5B** | $10.51$ | — | — | — | — | — | — | — | — | $55.4$ |
| **Gated DeltaNet-1.5B** | $10.45$ | $10.9$ | $49.2$ | $61.3$ | $74.3$ | $75.3$ | $41.2$ | $58.0$ | $31.6$ | $55.8$ |
| **Mamba-2-1.5B** | $10.47$ | $12.0$ | $47.8$ | $61.4$ | $73.6$ | $75.3$ | $41.8$ | $57.5$ | $32.6$ | $55.7$ |
| **Mamba-3-SISO-1.5B** | **$10.35$** | **$10.9$** | **$49.4$** | **$61.9$** | **$73.6$** | **$75.9$** | **$42.7$** | **$59.4$** | **$32.0$** | **$56.4$** |
| **Mamba-3-MIMO-1.5B ($R=4$)** | **$10.24$** | **$10.2$** | **$51.7$** | **$62.3$** | **$75.3$** | **$76.5$** | **$44.5$** | **$60.6$** | **$32.6$** | **$57.6$** |

---

### 6.3 Ablation Studies: Discretization, Conv1d Replacement & Complex RoPE State Tracking

**Table 6.3A: Ablation of Exponential-Trapezoidal Rule, B/C Bias, and Short Causal Convolution (`440M` Scale — Section 4.4)**

| Model Configuration (`440M` Scale) | Validation Perplexity (PPL $\downarrow$) | Key Takeaway |
| :--- | :---: | :--- |
| Mamba-3 **without** $\mathbf{B},\mathbf{C}$ Bias and **without** Trapezoidal Update (Euler) | $16.68$ | Degrades significantly when both `Conv1d` and Trapezoidal/Bias are absent |
| Mamba-3 **with** Trapezoidal Update, **without** $\mathbf{B},\mathbf{C}$ Bias | $16.49$ | Trapezoidal 2-tap integration improves over Euler by $-0.19$ PPL |
| **Full Mamba-3 (Trapezoidal + $\mathbf{B},\mathbf{C}$ Bias, NO `Conv1d`)** | **$15.72$** | **Best overall perplexity ($-0.96$ PPL improvement without needing `Conv1d`!)** |
| Full Mamba-3 **plus** External Short Causal `Conv1d` | $15.85$ | Adding `Conv1d` back is completely redundant and slightly worse ($+0.13$ PPL) |

**Table 6.3B: Synthetic State-Tracking (Parity Evaluation at $T = 256$ — Section 4.5)**

| Model / Rotation Variant | Parity Scaled Accuracy (%) $\uparrow$ | State-Tracking Capability |
| :--- | :---: | :--- |
| **Mamba-2** (Real Positive Eigenvalues) | $0.90\%$ | Fails (Random Guessing) |
| **Mamba-3 without RoPE** (Real Positive Eigenvalues) | $2.27\%$ | Fails (Random Guessing) |
| **Mamba-3 with Fixed Position-Only RoPE** (Input-Independent Angles) | $1.56\%$ | Fails (Data-dependence is mandatory) |
| **Full Mamba-3 with Data-Dependent Complex RoPE** | **$100.00\%$** | **Perfect State Tracking** |

---

## 7. Complete End-to-End Reproduction Guide

### 7.1 Hardware & Software Setup
~~~bash
# 1. Create clean Python 3.10 environment
conda create -n mamba3_repro python=3.10 -y
conda activate mamba3_repro

# 2. Install PyTorch 2.3+ with CUDA 12.1
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Compile and install official Mamba-3 kernels from state-spaces/mamba main branch
pip install packaging ninja triton>=2.3.0 einops transformers datasets accelerate
MAMBA_FORCE_BUILD=TRUE MAMBA_KEEP_CUDA_BUILD=TRUE pip install git+https://github.com/state-spaces/mamba.git --no-build-isolation
~~~

---

### 7.2 Step 1: FineWeb-Edu Streaming & Llama-3.1 Tokenization Script (`data/prepare_fineweb_edu.py`)
~~~python
import os
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer

def prepare_fineweb_edu_100bt(
    output_dir: str = "./data_fineweb",
    seq_len: int = 2048,
    max_train_tokens: int = 50_000_000  # Set to 100_000_000_000 for full 100B run
):
    os.makedirs(output_dir, exist_ok=True)
    # Requires HF login with access to meta-llama/Llama-3.1-8B tokenizer (vocab_size = 128256)
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
    eos_id = tokenizer.eos_token_id  # 128001

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-100BT",
        split="train",
        streaming=True
    )

    train_bin = os.path.join(output_dir, "fineweb_train_uint32.bin")
    val_bin = os.path.join(output_dir, "fineweb_val_uint32.bin")
    val_target = min(2_000_000, max_train_tokens // 20)

    buffer = []
    val_count = 0
    train_count = 0
    chunk_len = seq_len + 1

    with open(val_bin, "wb") as f_val, open(train_bin, "wb") as f_train:
        pbar = tqdm(total=max_train_tokens, unit="tok", desc="Tokenizing FineWeb-Edu (uint32)")
        for row in ds:
            ids = tokenizer.encode(row["text"], add_special_tokens=False)
            ids.append(eos_id)
            buffer.extend(ids)

            while len(buffer) >= chunk_len:
                # CRITICAL: Must use uint32 because Llama-3 vocab_size (128,256) > 65,535
                arr = np.array(buffer[:chunk_len], dtype=np.uint32)
                buffer = buffer[chunk_len:]
                if val_count < val_target:
                    f_val.write(arr.tobytes())
                    val_count += chunk_len
                else:
                    f_train.write(arr.tobytes())
                    train_count += chunk_len
                    pbar.update(chunk_len)
                if train_count >= max_train_tokens:
                    break
            if train_count >= max_train_tokens:
                break
        pbar.close()

if __name__ == "__main__":
    prepare_fineweb_edu_100bt()
~~~

---

### 7.3 Step 2: Complete Pure-PyTorch Mamba-3 Language Model (`src/mamba3_lm_complete.py`)
Below is the complete, self-contained PyTorch implementation of **Mamba-3 (both SISO $R=1$ and MIMO $R=4$)** including:
* **Exponential-Trapezoidal Discretization** ($\alpha_t, \beta_t, \gamma_t$)
* **`BCNorm` (`RMSNorm`) + Learnable $\mathbf{B},\mathbf{C}$ Biases initialized to `1.0`** (no `Conv1d`)
* **Data-Dependent Complex RoPE** (`rope_fraction = 0.5`)
* **Interleaved Llama-style `SwiGLU` Gated MLP blocks**
* **Both parallel sequence `forward()` and stateful single-token `step(u, angle_state, ssm_state, bx_prev)`**

~~~python
import math
from dataclasses import dataclass
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Mamba3Config:
    d_model: int = 768
    n_layer: int = 12
    d_intermediate: int = 1536      # 1536 for SISO-187M, 1344 for MIMO-187M
    vocab_size: int = 128256
    d_state: int = 128
    expand: int = 2
    headdim: int = 64
    ngroups: int = 1
    rope_fraction: float = 0.5
    is_mimo: bool = True
    mimo_rank: int = 4
    A_floor: float = 1e-4
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init_floor: float = 1e-4
    norm_eps: float = 1e-5
    tie_embeddings: bool = True


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
        self.weight._no_weight_decay = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class SwiGLUMLP(nn.Module):
    """Llama-style SwiGLU Gated MLP interleaved with every Mamba-3 Mixer block."""
    def __init__(self, d_model: int, d_intermediate: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(d_model, 2 * d_intermediate, bias=False)
        self.down_proj = nn.Linear(d_intermediate, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


def apply_rotary_emb_bc(
    tensor: torch.Tensor,
    cos_phi: torch.Tensor,
    sin_phi: torch.Tensor,
    rope_dims: int
) -> torch.Tensor:
    """
    Rotates the first `rope_dims` state coordinates of B or C by cumulative angle phi.
    tensor shape:  (B, T, H, N, R)
    cos_phi shape: (B, T, H, rope_dims // 2, 1)
    """
    t_rot = tensor[:, :, :, :rope_dims, :]
    t_rest = tensor[:, :, :, rope_dims:, :]

    B_sz, T, H, _, R = t_rot.shape
    pairs = t_rot.view(B_sz, T, H, rope_dims // 2, 2, R)
    x0, x1 = pairs[:, :, :, :, 0, :], pairs[:, :, :, :, 1, :]

    rx0 = x0 * cos_phi - x1 * sin_phi
    rx1 = x0 * sin_phi + x1 * cos_phi
    rotated = torch.stack([rx0, rx1], dim=-2).reshape(B_sz, T, H, rope_dims, R)
    return torch.cat([rotated, t_rest], dim=3)


class Mamba3Mixer(nn.Module):
    def __init__(self, cfg: Mamba3Config, layer_idx: int = 0):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.d_model = cfg.d_model
        self.d_state = cfg.d_state
        self.d_inner = cfg.expand * cfg.d_model
        self.headdim = cfg.headdim
        self.ngroups = cfg.ngroups
        self.nheads = self.d_inner // self.headdim
        self.R = cfg.mimo_rank if cfg.is_mimo else 1
        self.A_floor = cfg.A_floor

        self.rope_dims = int(self.d_state * cfg.rope_fraction)
        assert self.rope_dims % 2 == 0, "rope_dims must be even"
        self.n_angles = self.rope_dims // 2

        self.d_zx = self.d_inner * self.R
        self.d_bc = self.ngroups * self.d_state * self.R
        self.d_angles = self.nheads * self.n_angles
        d_in_proj = 2 * self.d_zx + 2 * self.d_bc + 3 * self.nheads + self.d_angles

        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False)

        # BCNorm + Learnable Bias initialized to 1.0 (Replaces Conv1d)
        self.b_norm = RMSNorm(self.d_state, eps=cfg.norm_eps)
        self.c_norm = RMSNorm(self.d_state, eps=cfg.norm_eps)
        self.B_bias = nn.Parameter(torch.ones(self.R, self.nheads, self.d_state))
        self.C_bias = nn.Parameter(torch.ones(self.R, self.nheads, self.d_state))
        self.B_bias._no_weight_decay = True
        self.C_bias._no_weight_decay = True

        # Step-size inverse softplus initialization
        dt = torch.exp(
            torch.rand(self.nheads, dtype=torch.float32) * (math.log(cfg.dt_max) - math.log(cfg.dt_min))
            + math.log(cfg.dt_min)
        ).clamp(min=cfg.dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.nheads, self.headdim, self.R, dtype=torch.float32))
        self.D._no_weight_decay = True
        if self.R > 1:
            self.mimo_o = nn.Parameter(torch.full((self.nheads, self.headdim, self.R), 1.0 / self.R))
            self.mimo_o._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def allocate_inference_cache(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Allocates the 3 persistent recurrent caches required for O(1) Mamba-3 decoding:
          1. angle_state: (B, H, n_angles, 1)  — Cumulative RoPE angle Φ_{t-1}
          2. ssm_state:   (B, H, P, N)         — Recurrent state matrix H_{t-1}
          3. bx_prev:     (B, H, P, N)         — Previous input outer product X_{t-1} B_{t-1}^T
        """
        angle_state = torch.zeros(batch_size, self.nheads, self.n_angles, 1, device=device, dtype=torch.float32)
        ssm_state = torch.zeros(batch_size, self.nheads, self.headdim, self.d_state, device=device, dtype=torch.float32)
        bx_prev = torch.zeros(batch_size, self.nheads, self.headdim, self.d_state, device=device, dtype=torch.float32)
        return angle_state, ssm_state, bx_prev

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B_sz, T, _ = u.shape
        proj = self.in_proj(u)
        z, x, B_raw, C_raw, dt_raw, A_raw, trap_raw, angle_raw = torch.split(
            proj,
            [self.d_zx, self.d_zx, self.d_bc, self.d_bc, self.nheads, self.nheads, self.nheads, self.d_angles],
            dim=-1
        )

        z = z.view(B_sz, T, self.nheads, self.headdim, self.R).float()
        x = x.view(B_sz, T, self.nheads, self.headdim, self.R).float()

        B_mat = self.b_norm(B_raw.view(B_sz, T, self.ngroups, self.R, self.d_state))
        C_mat = self.c_norm(C_raw.view(B_sz, T, self.ngroups, self.R, self.d_state))
        if self.ngroups < self.nheads:
            rep = self.nheads // self.ngroups
            B_mat = B_mat.repeat_interleave(rep, dim=2)
            C_mat = C_mat.repeat_interleave(rep, dim=2)

        B_mat = (B_mat + self.B_bias.permute(1, 0, 2)[None, None]).permute(0, 1, 2, 4, 3).float()
        C_mat = (C_mat + self.C_bias.permute(1, 0, 2)[None, None]).permute(0, 1, 2, 4, 3).float()

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())
        A_neg = -F.softplus(A_raw.float()).clamp(min=self.A_floor)
        alpha = torch.exp(dt * A_neg)
        lam = torch.sigmoid(trap_raw.float())
        beta = (1.0 - lam) * dt * alpha
        gamma = lam * dt

        angle_step = dt.unsqueeze(-1) * torch.tanh(angle_raw.float()).view(B_sz, T, self.nheads, self.n_angles)
        phi = torch.cumsum(angle_step, dim=1).unsqueeze(-1)
        B_rot = apply_rotary_emb_bc(B_mat, torch.cos(phi), torch.sin(phi), self.rope_dims)
        C_rot = apply_rotary_emb_bc(C_mat, torch.cos(phi), torch.sin(phi), self.rope_dims)

        h_state = torch.zeros(B_sz, self.nheads, self.headdim, self.d_state, device=u.device, dtype=torch.float32)
        bx_prev = torch.zeros(B_sz, self.nheads, self.headdim, self.d_state, device=u.device, dtype=torch.float32)
        y_list = []

        for t in range(T):
            a_t = alpha[:, t, :, None, None]
            b_t = beta[:, t, :, None, None]
            g_t = gamma[:, t, :, None, None]

            bx_curr = torch.matmul(x[:, t], B_rot[:, t].transpose(-1, -2))
            h_state = a_t * h_state + b_t * bx_prev + g_t * bx_curr
            bx_prev = bx_curr

            y_t = torch.matmul(h_state, C_rot[:, t]) + self.D[None] * x[:, t]
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1) * F.silu(z)
        y_out = (y * self.mimo_o[None, None]).sum(dim=-1) if self.R > 1 else y.squeeze(-1)
        return self.out_proj(y_out.reshape(B_sz, T, self.d_inner).to(u.dtype))

    def step(
        self,
        u_step: torch.Tensor,
        angle_state: torch.Tensor,
        ssm_state: torch.Tensor,
        bx_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-token O(1) autoregressive decoding step matching forward() exactly."""
        B_sz = u_step.shape[0]
        out_seq, angle_state, ssm_state, bx_prev = self._step_impl(u_step.unsqueeze(1), angle_state, ssm_state, bx_prev)
        return out_seq.squeeze(1), angle_state, ssm_state, bx_prev

    def _step_impl(self, u, angle_state, ssm_state, bx_prev):
        B_sz, _, _ = u.shape
        proj = self.in_proj(u)
        z, x, B_raw, C_raw, dt_raw, A_raw, trap_raw, angle_raw = torch.split(
            proj,
            [self.d_zx, self.d_zx, self.d_bc, self.d_bc, self.nheads, self.nheads, self.nheads, self.d_angles],
            dim=-1
        )
        z = z.view(B_sz, 1, self.nheads, self.headdim, self.R).float()
        x = x.view(B_sz, 1, self.nheads, self.headdim, self.R).float()

        B_mat = self.b_norm(B_raw.view(B_sz, 1, self.ngroups, self.R, self.d_state))
        C_mat = self.c_norm(C_raw.view(B_sz, 1, self.ngroups, self.R, self.d_state))
        if self.ngroups < self.nheads:
            rep = self.nheads // self.ngroups
            B_mat = B_mat.repeat_interleave(rep, dim=2)
            C_mat = C_mat.repeat_interleave(rep, dim=2)

        B_mat = (B_mat + self.B_bias.permute(1, 0, 2)[None, None]).permute(0, 1, 2, 4, 3).float()
        C_mat = (C_mat + self.C_bias.permute(1, 0, 2)[None, None]).permute(0, 1, 2, 4, 3).float()

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())
        A_neg = -F.softplus(A_raw.float()).clamp(min=self.A_floor)
        alpha = torch.exp(dt * A_neg)
        lam = torch.sigmoid(trap_raw.float())
        beta = (1.0 - lam) * dt * alpha
        gamma = lam * dt

        angle_inc = (dt.unsqueeze(-1) * torch.tanh(angle_raw.float()).view(B_sz, 1, self.nheads, self.n_angles)).squeeze(1).unsqueeze(-1)
        angle_state = angle_state + angle_inc
        phi = angle_state.unsqueeze(1)
        B_rot = apply_rotary_emb_bc(B_mat, torch.cos(phi), torch.sin(phi), self.rope_dims)
        C_rot = apply_rotary_emb_bc(C_mat, torch.cos(phi), torch.sin(phi), self.rope_dims)

        bx_curr = torch.matmul(x[:, 0], B_rot[:, 0].transpose(-1, -2))
        ssm_state = alpha[:, 0, :, None, None] * ssm_state + beta[:, 0, :, None, None] * bx_prev + gamma[:, 0, :, None, None] * bx_curr
        bx_prev = bx_curr

        y_t = (torch.matmul(ssm_state, C_rot[:, 0]) + self.D[None] * x[:, 0]).unsqueeze(1) * F.silu(z)
        y_out = (y_t * self.mimo_o[None, None]).sum(dim=-1) if self.R > 1 else y_t.squeeze(-1)
        return self.out_proj(y_out.reshape(B_sz, 1, self.d_inner).to(u.dtype)), angle_state, ssm_state, bx_prev


class Mamba3LMHeadModel(nn.Module):
    def __init__(self, cfg: Mamba3Config):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "mixer_norm": RMSNorm(cfg.d_model, eps=cfg.norm_eps),
                "mixer": Mamba3Mixer(cfg, layer_idx=i),
                "mlp_norm": RMSNorm(cfg.d_model, eps=cfg.norm_eps),
                "mlp": SwiGLUMLP(cfg.d_model, cfg.d_intermediate)
            })
            for i in range(cfg.n_layer)
        ])
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        residual = self.embedding(input_ids).float()
        for layer in self.layers:
            # 1. Mamba-3 Mixer Sub-Block
            h_mix = layer["mixer"](layer["mixer_norm"](residual.to(self.embedding.weight.dtype)))
            residual = residual + h_mix.float()
            # 2. SwiGLU Gated MLP Sub-Block
            h_mlp = layer["mlp"](layer["mlp_norm"](residual.to(self.embedding.weight.dtype)))
            residual = residual + h_mlp.float()

        hidden = self.norm_f(residual.to(self.embedding.weight.dtype))
        return self.lm_head(hidden)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Mamba3Config(d_model=256, n_layer=2, d_intermediate=512, vocab_size=4096, is_mimo=True, mimo_rank=4)
    model = Mamba3LMHeadModel(cfg).to(device).eval()

    # Verify Exact Equivalence Between Parallel Forward and Token-by-Token Step
    B_test, T_test = 2, 16
    x_seq = torch.randn(B_test, T_test, cfg.d_model, device=device)
    mixer = model.layers[0]["mixer"]

    with torch.no_grad():
        y_parallel = mixer(x_seq)
        angle_st, ssm_st, bx_st = mixer.allocate_inference_cache(B_test, device)
        y_steps = []
        for t in range(T_test):
            y_t, angle_st, ssm_st, bx_st = mixer.step(x_seq[:, t], angle_st, ssm_st, bx_st)
            y_steps.append(y_t)
        y_recurrent = torch.stack(y_steps, dim=1)
        max_diff = (y_parallel - y_recurrent).abs().max().item()
        print(f"[Mamba-3 MIMO Forward vs. Step Equivalence Check] Max Absolute Diff: {max_diff:.2e}")
~~~

---

### 7.4 Step 3: Reproducibility Checklist & Verification Tests
- [ ] **Parallel vs. Recurrent Equivalence Check:** Running `python src/mamba3_lm_complete.py` prints `Max Absolute Diff < 1e-5`, proving that the parallel forward pass and single-token autoregressive `step()` compute the exact same mathematical recurrence.
- [ ] **No `Conv1d` Verification:** Confirm no `nn.Conv1d` exists inside `Mamba3Mixer`; local context is handled by `beta_t * bx_prev + gamma_t * bx_curr` and `B_bias = 1.0, C_bias = 1.0`.
- [ ] **RoPE Fraction Verification:** Confirm `rope_dims = int(d_state * 0.5) = 64` rotates the first $64$ coordinates ($32$ complex pairs) of $\mathbf{B}_t$ and $\mathbf{C}_t$ while leaving the remaining $64$ coordinates as pure real decay channels.
- [ ] **MIMO Persistent State Invariance:** Confirm `ssm_state` has shape `(B, H, P, N)` for both `is_mimo=False` ($R=1$) and `is_mimo=True` ($R=4$).
- [ ] **Tokenizer `uint32` Check:** Confirm FineWeb-Edu binary token shards use `np.uint32` ($4$ bytes per token) to prevent integer overflow on Llama-3 token IDs $\ge 65,536$.