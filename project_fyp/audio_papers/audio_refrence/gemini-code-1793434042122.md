# Mamba-2 & Mamba-3 Technical Reference Manual (File 1 of 2): Research Selection & Complete Breakdown of Paper 1 (Mamba-2 / SSD)

---

## 1. Research Methodology and Selection of the Best Two Papers

### 1.1 Why Understanding Mamba-2 and Mamba-3 at the Low Level is Essential
Selective State Space Models (SSMs) have replaced quadratic self-attention ($O(T^2)$ compute and $O(T)$ KV-cache memory) with linear-time sequence modeling ($O(T)$ training compute and $O(1)$ constant inference state memory). However, implementing, training, or quantizing **Mamba-2** and **Mamba-3** from scratch—whether for autoregressive Language Modeling (LM) or as bidirectional sequence blocks inside your Final Year Project (**Ternary-Diagnostic**)—requires navigating critical architectural transitions between generations:

1. **From Mamba-1 (S6) to Mamba-2 (SSD):** Mamba-1 (`Gu & Dao, 2023`) computed selective parameters $(\Delta, \mathbf{B}, \mathbf{C})$ *sequentially* after the input projection and relied on a custom hardware-specific associative parallel scan (`selective_scan_cuda`) with head dimension $P = 1$ and diagonal state transition $\mathbf{A} \in \mathbb{R}^{D \times N}$. Because it could not use GPU Tensor Cores (`matmul` units), Mamba-1 was difficult to scale with Tensor Parallelism (TP) and slow at large state sizes ($N > 16$). **Mamba-2** reformulated the SSM through **Structured State Space Duality (SSD)**, proving that a selective SSM with scalar-times-identity state transition ($\mathbf{A}_t = a_t \mathbf{I}$) is mathematically equivalent to masked Semi-Separable Matrix Multiplication ($\mathbf{Y} = (\mathbf{L} \odot \mathbf{C}\mathbf{B}^\top)\mathbf{X}$). This allowed Mamba-2 to move all projections $(\mathbf{z}, \mathbf{x}, \mathbf{B}, \mathbf{C}, \Delta)$ into a single parallel input projection, expand head dimension to $P = 64$, increase state size $8\times$ to $N = 128$, and run $2\text{–}8\times$ faster on Tensor Cores.
2. **From Mamba-2 (SSD) to Mamba-3 (Exponential-Trapezoidal, Complex RoPE, MIMO):** While Mamba-2 achieved massive training speedups, simplifying $\mathbf{A}_t$ to a real positive scalar decay $e^{\Delta_t A_t} \in (0, 1)$ and using a 1st-order Euler input discretization caused two bottlenecks:
   * **Expressivity Loss:** Real-valued scalar decay cannot track parity, modular arithmetic, or rotational/oscillatory state dynamics, and requires a preceding `Conv1d(kernel_size=4)` layer to perform basic local token shifts.
   * **Memory-Bandwidth Bottleneck at Inference:** Standard Single-Input Single-Output (SISO) outer-product state updates have low arithmetic intensity ($\text{FLOPs/Byte} = O(1)$), leaving GPU compute units idle during autoregressive decoding.
   **Mamba-3** solves both problems by introducing **(1) 2nd-Order Exponential-Trapezoidal Discretization** (which together with learnable $\mathbf{B}, \mathbf{C}$ biases eliminates the `Conv1d` layer entirely), **(2) Complex-Valued State Tracking via Data-Dependent Rotary Embeddings (RoPE)** on $\mathbf{B}$ and $\mathbf{C}$, and **(3) Multi-Input Multi-Output (MIMO)** rank-$R$ state updates that increase decoding FLOPs by $4\times$ without increasing wall-clock latency.

---

### 1.2 Selected Paper 1: Mamba-2 (Structured State Space Duality)
* **Exact Paper Title:** *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*
* **Authors and Publication Year:** Tri Dao\* and Albert Gu\* (2024).
* **Direct Links to the Paper:**
  * arXiv Abstract Page: [https://arxiv.org/abs/2405.21060](https://arxiv.org/abs/2405.21060)
  * Direct PDF Download: [https://arxiv.org/pdf/2405.21060](https://arxiv.org/pdf/2405.21060)
  * Full HTML Text: [https://arxiv.org/html/2405.21060v1](https://arxiv.org/html/2405.21060v1)
* **Publication Venue & DOI:**
  * *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR Vol. 235, Vienna, Austria, 2024.
  * DOI: `10.48550/arXiv.2405.21060`
* **Official GitHub Repository & Pretrained Checkpoints:**
  * Official Repository: [https://github.com/state-spaces/mamba](https://github.com/state-spaces/mamba)
  * Core Mamba-2 Module (`mamba2.py`): [https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)
  * Minimal Pure-PyTorch Reference (`mamba2_simple.py`): [https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py)
  * Official Hugging Face Checkpoints (`130M`, `370M`, `780M`, `1.3B`, `2.7B`): [https://huggingface.co/state-spaces](https://huggingface.co/state-spaces)
* **Research Objective & Tasks Evaluated:**
  * Establish theoretical equivalence (Structured State Space Duality) between State Space Models and Masked Linear Attention via $N$-semiseparable matrices.
  * Train a complete family of autoregressive Causal Language Models (`130M` to `2.7B` parameters) from scratch on **300 Billion tokens of The Pile**, alongside synthetic associative recall (MQAR) and Chinchilla scaling law evaluations.
* **Why This Paper is a Strong Choice for Your FYP:**
  1. Provides the foundational **SSD block chunking algorithm** (`chunk_size = 256` or `64`) that makes both Mamba-2 and Mamba-3 trainable on GPUs using standard matrix multiplications.
  2. Its `mamba2_simple.py` implementation runs in pure PyTorch without custom CUDA kernels—matching your FYP Proposal (`Section 5.5`: *"the state-space blocks are written in plain PyTorch to avoid custom GPU kernels"*).
  3. Serves as the exact architectural fallback specified in **Table 7 (Risks & Mitigation)** of your FYP Proposal.

---

### 1.3 Selected Paper 2: Mamba-3 (State Space Principles, Trapezoidal, RoPE & MIMO)
* **Exact Paper Title:** *Mamba-3: Improved Sequence Modeling using State Space Principles*
* **Authors and Publication Year:** Aakash Lahoti\*, Kevin Y. Li\*, Berlin Chen\*, Caitlin Wang\*, Aviv Bick, J. Zico Kolter, Tri Dao†, and Albert Gu† (2026).
* **Direct Links to the Paper:**
  * arXiv Abstract Page: [https://arxiv.org/abs/2603.15569](https://arxiv.org/abs/2603.15569)
  * Direct PDF Download: [https://arxiv.org/pdf/2603.15569](https://arxiv.org/pdf/2603.15569)
  * Full HTML Text: [https://arxiv.org/html/2603.15569v1](https://arxiv.org/html/2603.15569v1)
  * OpenReview ICLR 2026 Portal: [https://openreview.net/pdf?id=HwCvaJOiCj](https://openreview.net/pdf?id=HwCvaJOiCj)
* **Publication Venue & DOI:**
  * *Proceedings of the International Conference on Learning Representations (ICLR 2026)*.
  * DOI: `10.48550/arXiv.2603.15569`
* **Official GitHub Repository & Pretrained Checkpoints:**
  * Official Repository: [https://github.com/state-spaces/mamba](https://github.com/state-spaces/mamba)
  * Core Mamba-3 Module (`mamba3.py`): [https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba3.py](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba3.py)
  * Standalone Pure-PyTorch Reference (`mamba3-pytorch`): [https://github.com/rishikksh20/mamba3-pytorch](https://github.com/rishikksh20/mamba3-pytorch)
  * Official Hugging Face Checkpoints (SISO & MIMO from `187M` to `1.5B`):
    * `state-spaces/mamba3-siso-187m` | `state-spaces/mamba3-mimo-187m`
    * `state-spaces/mamba3-siso-443m` | `state-spaces/mamba3-mimo-444m`
    * `state-spaces/mamba3-siso-893m` | `state-spaces/mamba3-mimo-894m`
    * `state-spaces/mamba3-siso-1.5b` | `state-spaces/mamba3-mimo-1.5b`
* **Research Objective & Tasks Evaluated:**
  * Redesign the SSM layer from an inference-first perspective using three principled upgrades: (1) 2nd-order **Exponential-Trapezoidal Discretization**, (2) **Complex-Valued SSM State** implemented via data-dependent Rotary Position Embeddings (RoPE), and (3) **Multi-Input Multi-Output (MIMO)** rank-$R$ projections.
  * Pretrain a full family of Causal Language Models (`187M`, `443M`, `893M`, `1.5B`) on **100 Billion tokens of FineWeb-Edu**, evaluating language modeling perplexity, zero-shot reasoning, synthetic state-tracking (parity/arithmetic), and long-context retrieval (NIAH / SWDE / SQuAD).
* **Why This Paper is a Strong Choice for Your FYP:**
  1. You explicitly cited this paper (`[18] Lahoti et al., ICLR 2026`) in **Section 3.1, Section 5.2, and Section 9** of your FYP Proposal as the core sequence modeling block of your audio branch (*"Four bidirectional state-space blocks following Mamba-3 [18] model the breathing cycle"*).
  2. Mamba-3's **Complex-Valued RoPE state transition** models periodic/oscillatory phase dynamics directly in state space—making it vastly superior to real-valued Mamba-2 for modeling periodic respiratory cycles and sinusoidal wheezes.
  3. Mamba-3 achieves equivalent modeling quality to Mamba-2 at **half the state size** ($N = 64$ vs. $N = 128$), cutting runtime RAM and CPU latency in half on rural clinic laptops.

---

### 1.4 Paper Report vs. Official Codebase Verification Matrix

| Technical Dimension | Explicitly Reported in Papers (Mamba-2 / Mamba-3) | Verified / Recovered from Official Code (`state-spaces/mamba` & HF `config.json`) |
| :--- | :--- | :--- |
| **Discretization Formula in Mamba-1/2** | Mamba-1 paper stated Zero-Order Hold (ZOH): $\bar{\mathbf{B}}_t = \mathbf{A}^{-1}(\exp(\Delta_t \mathbf{A}) - \mathbf{I})\mathbf{B}_t$ | Mamba-3 Paper (Sec 3.1) & `mamba2.py` confirm Mamba-1 and Mamba-2 actually implemented **Exponential-Euler**: $\bar{\mathbf{A}}_t = \exp(\Delta_t A_t), \bar{\mathbf{B}}_t = \Delta_t \mathbf{B}_t$ |
| **Gated RMSNorm Placement in Mamba-2** | Mentions extra normalization layer inspired by NormFormer before output projection | `mamba2.py` uses custom `RMSNormGated(y, z, norm_before_gate=False)`, meaning $y \leftarrow \text{RMSNorm}(y \odot \text{SiLU}(z))$ in default config |
| **Short Causal Conv1d in Mamba-3** | Paper states exponential-trapezoidal + $\mathbf{B},\mathbf{C}$ biases can replace `Conv1d` | Official HF `config.json` for `mamba3-siso-*` and `mamba3-mimo-*` completely omits `Conv1d` and initializes `B_bias = 1.0`, `C_bias = 1.0` after `BCNorm` |
| **Block Structure (Pure SSM vs. SSM+MLP)** | Mamba-2 uses `2 × Mamba2` per layer (`d_intermediate = 0`); Mamba-3 uses `Mamba3 + Gated MLP` | Verified in HF `config.json`: `mamba2-2.7b` has `n_layer=64, d_intermediate=0`; `mamba3-siso-1.5b` has `n_layer=24, d_intermediate=4096` (`3824` for MIMO `R=4`) |
| **RoPE Fraction & Chunk Size in Mamba-3** | Describes data-dependent rotary angles on $\mathbf{B}, \mathbf{C}$ | `config.json` specifies `"rope_fraction": 0.5`, `"A_floor": 0.0001`, `"dt_init_floor": 0.0001`, `"chunk_size": 64` (SISO) / `16` (MIMO) |

---

## 2. Complete Technical Breakdown of Paper 1 (Mamba-2: Structured State Space Duality)

### 2.A Dataset and Original Data Format (Mamba-2 Pretraining & Evaluation)

#### 1. Pretraining Corpus: The Pile (`300B` Tokens)
* **Dataset Name:** **The Pile** (`Gao et al., 2020`, EleutherAI), an `825 GiB` curated open-source English text corpus combining **22 diverse high-quality subsets** (Pile-CC, PubMed Central, Books3, OpenWebText2, ArXiv, GitHub, FreeLaw, StackExchange, USPTO Backgrounds, PubMed Abstracts, Gutenberg, OpenSubtitles, Wikipedia, DM Mathematics, Ubuntu IRC, BookCorpus2, EuroParl, HackerNews, YoutubeSubtitles, PhilPapers, NIH ExPorter, Enron Emails).
* **Why The Pile Was Used:** Enables strict apples-to-apples architectural comparison against **Mamba-1** (`Gu & Dao, 2023`) and EleutherAI's **Pythia** suite (`Biderman et al., 2023`), which were trained on the exact same dataset and tokenizer.
* **Total Training Token Budget:** Every main Mamba-2 model (`130M`, `370M`, `780M`, `1.3B`, `2.7B`) is pretrained for **`300 Billion (300B)` tokens** (slightly more than 1 full epoch of The Pile's ~300B tokenized corpus).
* **Chinchilla Scaling Law Subset:** For scaling law curves (Figure 8 in the paper), models ranging from `125M` to `1.3B` parameters are trained on compute-optimal token budgets (`~20 tokens per parameter`, from `2.5B` to `26B` tokens) on The Pile.

#### 2. Synthetic Benchmark Dataset: Multi-Query Associative Recall (MQAR)
* **Structure:** Synthetic key-value token sequence pairs (`Zoology` benchmark, `Arora et al., 2023`) where the model is presented with multiple key-value pairs $(k_1, v_1), (k_2, v_2), \dots$ followed by filler noise tokens, and must recall the exact value $v_i$ whenever queried with $k_i$ later in the sequence.
* **Sequence Lengths & Vocab:** Evaluated across sequence lengths $L \in \{64, 128, 256, 512, 1024\}$ with vocabulary size `8,192` and varying numbers of key-value pairs (`4` to `256` pairs), testing the memory capacity of state size $N \in \{16, 64, 256\}$.

#### 3. Exact Classification / Modeling Target
* **Task:** **Autoregressive Next-Token Prediction (Causal Language Modeling)**.
* **Input & Target Alignment:** Given a packed sequence of token IDs $\mathbf{u} = (u_1, u_2, \dots, u_T) \in \{0, \dots, V-1\}^T$ of context length $T = 2048$, the input to the network is $\mathbf{u}_{1:T-1}$ and the ground-truth classification target at each position $t$ is the next token $u_{t+1}$.

---

### 2.B Complete Data Preparation Pipeline (Mamba-2)

#### Stage 1: Raw Text Ingestion & Deduplication
1. **What is done:** Raw JSONL shards (`00.jsonl.zst` to `29.jsonl.zst`) from The Pile are streamed and parsed to extract raw UTF-8 document strings.
2. **Why it is necessary:** Converts compressed multi-domain text archives into sequential document streams.
3. **Input / Output Format:** Compressed `.jsonl.zst` files $\rightarrow$ UTF-8 text strings.

#### Stage 2: Byte-Pair Encoding (BPE) Tokenization
1. **What is done:** Every document string is tokenized into integer token IDs using the **GPT-NeoX-20B BPE Tokenizer** (`EleutherAI/gpt-neox-20b`).
2. **Why it is necessary:** Converts variable-length characters/words into subword integer indices matching Mamba-1 and Pythia.
3. **Exact Parameters & Vocabulary Padding (`config.json`):**
   * **Raw Tokenizer Vocabulary Size:** `50,257` tokens (`<|endoftext|>` token ID = `0`).
   * **Model Vocabulary Size (`vocab_size`):** `50,277` in configuration, rounded up at model instantiation using `pad_vocab_size_multiple = 16` to **`50,288` (`3143 × 16`)**.
   * **Why Vocabulary Padding is Necessary:** Tensor Core matrix multiplications in the embedding and LM head layers (`FP16`/`BF16`) achieve peak throughput only when matrix dimensions are divisible by `8` or `16`. The extra `31` dummy token rows (`50257` to `50287`) are never sampled in the data loader and receive large negative logits during training.

#### Stage 3: Document Concatenation & Context Packing (`T = 2048`)
1. **What is done:** Tokenized documents are separated by the `<|endoftext|>` (`EOS`) token, concatenated into a single continuous 1D token stream, and sliced into fixed-length chunks of **`T = 2048` tokens** (actually `2049` tokens before shifting into `input_ids = chunk[:-1]` of length `2048` and `labels = chunk[1:]` of length `2048`).
2. **Why it is necessary:** Eliminates wasted compute on `<pad>` tokens during pretraining.
3. **Variable-Length Fine-Tuning Without Padding (`Section 8.3` of Paper 1):**
   * When fine-tuning on variable-length sequences without packing (or preventing cross-document state contamination), Mamba-2 passes a **`seq_idx` tensor** of shape `(B, T)` containing integer document IDs (e.g., `[0, 0, 0, 1, 1, 2, 2, 2]`).
   * Inside the SSD kernel, whenever `seq_idx[b, t] != seq_idx[b, t-1]`, the decay transition $\alpha_t$ is zeroed out, instantaneously resetting the recurrent hidden state $\mathbf{h}_{t-1} \leftarrow \mathbf{0}$ at document boundaries without needing `<pad>` tokens!

---

### 2.C Exact Dataset Split (Mamba-2)

1. **Training Split:** The Pile official training split (`30` compressed shards, sampled for `300B` tokens total).
2. **Validation Split:** The Pile official validation split (`val.jsonl.zst`, `~374 MB` uncompressed text), used strictly to compute **Validation Perplexity (`Pile ppl`)**.
3. **Downstream Zero-Shot Evaluation Splits:** Evaluated using EleutherAI's `lm-evaluation-harness` (`v0.4.2`) on the official held-out test/validation splits of:
   * **LAMBADA** (`lambada_openai` — Perplexity & Accuracy)
   * **HellaSwag** (`hellaswag` — 10-shot / 0-shot normalized accuracy)
   * **PIQA** (`piqa` — accuracy)
   * **ARC-Easy** (`arc_easy` — accuracy) and **ARC-Challenge** (`arc_challenge` — normalized accuracy)
   * **WinoGrande** (`winogrande` — accuracy)
   * **OpenBookQA** (`openbookqa` — normalized accuracy)

---

### 2.D AI Model Architecture (Mamba-2 — Layer-by-Layer & Mathematical Formulation)

#### 1. Mathematical Formulation of Structured State Space Duality (SSD)
In Mamba-2, each head $h \in \{1, \dots, H\}$ has head dimension $P$ (default $P = 64$) and state dimension $N$ (default $N = 128$). For a single head at time step $t \in \{1, \dots, T\}$:
* Input vector: $\mathbf{x}_t \in \mathbb{R}^P$
* State-input projection: $\mathbf{B}_t \in \mathbb{R}^N$
* State-output projection: $\mathbf{C}_t \in \mathbb{R}^N$
* Step size scalar: $\Delta_t = \text{Softplus}(\hat{\Delta}_t + b_\Delta) \in \mathbb{R}_{>0}$
* Learned negative scalar decay rate: $A = -\exp(A_{\text{log}}) \in \mathbb{R}_{<0}$

**A. Discrete Recurrent Form ($O(1)$ Memory Inference Step):**
Define the scalar decay multiplier $a_t = \exp(\Delta_t A) \in (0, 1)$ and scaled input vector $\bar{\mathbf{B}}_t = \Delta_t \mathbf{B}_t \in \mathbb{R}^N$. The hidden state $\mathbf{H}_t \in \mathbb{R}^{P \times N}$ updates via a scalar decay plus a rank-1 outer product:
$$\mathbf{H}_t = a_t \mathbf{H}_{t-1} + \mathbf{x}_t \bar{\mathbf{B}}_t^\top \in \mathbb{R}^{P \times N}$$
$$\mathbf{y}_t = \mathbf{H}_t \mathbf{C}_t + d \cdot \mathbf{x}_t \in \mathbb{R}^P$$
where $d \in \mathbb{R}$ is a learnable skip-connection parameter (`self.D`).

**B. Dual Matrix / Quadratic Form (1-Semiseparable Matrix Representation):**
Unrolling the recurrence over sequence length $T$ from $\mathbf{H}_0 = \mathbf{0}$ yields the exact closed-form matrix equation:
$$\mathbf{Y} = (\mathbf{L} \odot (\mathbf{C}\mathbf{B}^\top))\mathbf{X} + d \cdot \mathbf{X} \in \mathbb{R}^{T \times P}$$
where $\mathbf{L} \in \mathbb{R}^{T \times T}$ is the lower-triangular **1-semiseparable decay mask**:
$$L_{t, s} = \begin{cases} a_t a_{t-1} \cdots a_{s+1} = \exp\left(\sum_{k=s+1}^{t} \Delta_k A\right) & \text{if } t \ge s \\ 0 & \text{if } t < s \end{cases}$$

**C. Hardware-Aware Block-Decomposition Algorithm (SSD Chunk Scan — Paper Section 6):**
Computing the full $T \times T$ matrix $\mathbf{L}$ takes $O(T^2)$ memory. Mamba-2 partitions the sequence of length $T$ into $T / Q$ contiguous chunks of length $Q$ (default `chunk_size` $Q = 256$). Within each chunk $c$ and across chunks, SSD decomposes into **4 pure matrix-multiplication steps** (executed on GPU Tensor Cores):
1. **Step 1 (Intra-Chunk Diagonal Output $\mathbf{Y}_{\text{diag}}$):** Compute attention-like quadratic output *within* each $Q \times Q$ chunk:
   $$\mathbf{Y}_{\text{diag}}^{(c)} = \left(\mathbf{L}_{\text{chunk}}^{(c)} \odot \left(\mathbf{C}^{(c)} (\bar{\mathbf{B}}^{(c)})^\top\right)\right) \mathbf{X}^{(c)}$$
2. **Step 2 (Chunk-Level Input-to-State Accumulation $\mathbf{S}_{\text{chunk}}$):** Decay and sum inputs within each chunk to reach the right boundary of chunk $c$:
   $$\mathbf{S}_{\text{chunk}}^{(c)} = (\mathbf{X}^{(c)})^\top \text{Diag}(\text{decay\_to\_end}^{(c)}) \bar{\mathbf{B}}^{(c)} \in \mathbb{R}^{P \times N}$$
3. **Step 3 (Inter-Chunk State Recurrence $\mathbf{H}^{(c)}$):** Pass the $P \times N$ chunk states across the $T/Q$ chunks sequentially (a tiny recurrence of length $2048 / 256 = 8$ steps!):
   $$\mathbf{H}^{(c)} = A_{\text{total}}^{(c)} \mathbf{H}^{(c-1)} + \mathbf{S}_{\text{chunk}}^{(c)}$$
4. **Step 4 (Off-Diagonal State-to-Output Readout $\mathbf{Y}_{\text{off}}$):** Project the incoming chunk state $\mathbf{H}^{(c-1)}$ onto the current chunk's queries $\mathbf{C}^{(c)}$:
   $$\mathbf{Y}_{\text{off}}^{(c)} = \text{Diag}(\text{decay\_from\_start}^{(c)}) \mathbf{C}^{(c)} (\mathbf{H}^{(c-1)})^\top$$
   **Final Chunk Output:** $\mathbf{Y}^{(c)} = \mathbf{Y}_{\text{diag}}^{(c)} + \mathbf{Y}_{\text{off}}^{(c)} + d \cdot \mathbf{X}^{(c)}$.

#### 2. Text-Based Layer-by-Layer Architecture Diagram of a Mamba-2 Block
```text
====================================================================================================
MAMBA-2 BLOCK ARCHITECTURE (mamba_ssm/modules/mamba2_simple.py)
 Notation: B = Batch, T = SeqLen (2048), D = d_model, E = expand (2), D_inner = E*D = 2*D,
           P = headdim (64), H = nheads = D_inner / P, G = ngroups (1), N = d_state (128)
====================================================================================================

Input Residual Stream: u ∈ R^(B × T × D)
  │
  ├────────────────────────────────────────────────────────────────────────┐ (Residual Skip Path)
  ▼                                                                        │
[1. Pre-Normalization: RMSNorm(D, eps=1e-5)]                               │
  │ u_norm ∈ R^(B × T × D)                                                 │
  ▼                                                                        │
[2. Single Parallel Input Projection: nn.Linear(D ──► d_in_proj, bias=False)]
  │ where d_in_proj = 2 * D_inner + 2 * G * N + H
  │ Splits along channel dim into 3 parallel tensors:
  ├──► z      ∈ R^(B × T × D_inner)          [Gating Branch]
  ├──► xBC    ∈ R^(B × T × (D_inner + 2*G*N))[SSM Input + B + C Branch]
  └──► dt_raw ∈ R^(B × T × H)                [Step-Size Branch]
        │
        ├──► (On xBC Branch):
        │    [3. Short Causal Depthwise 1D Convolution]
        │      • Transpose to (B, D_inner + 2*G*N, T)
        │      • Conv1d(in=D_inner+2*G*N, out=D_inner+2*G*N, kernel_size=4, padding=3, groups=D_inner+2*G*N)
        │      • Slice [:, :, :T] (Causal truncation) ──► SiLU() Activation
        │      • Split into:
        │          x ∈ R^(B × T × H × P)     (where H * P = D_inner)
        │          B ∈ R^(B × T × G × N)     (broadcast across H/G heads)
        │          C ∈ R^(B × T × G × N)     (broadcast across H/G heads)
        │
        ├──► (On dt_raw Branch):
        │    [4. Step-Size Softplus Activation]
        │      • dt = Softplus(dt_raw + dt_bias) ∈ R^(B × T × H)
        │      • Learnable A = -exp(A_log) ∈ R^(H)
        │
        ▼
[5. SSD (Structured State Space Duality) Core Layer (Chunk Size Q = 256)]
  │ • Computes Y_ssd = SSD_Chunk_Scan(x * dt, A * dt, B, C) + D_skip * x
  │ • Output shape: y ∈ R^(B × T × H × P) ──► Reshape to (B × T × D_inner)
  ▼
[6. Gated RMSNorm (NormFormer Stability Layer: RMSNormGated)]
  │ • Multiplies gate and normalizes: y_gated = RMSNorm(y ⊙ SiLU(z)) ∈ R^(B × T × D_inner)
  ▼
[7. Output Projection: nn.Linear(D_inner ──► D, bias=False)]
  │ • out ∈ R^(B × T × D)
  ▼
[8. Residual Addition: u_next = u + out ∈ R^(B × T × D)] ◄─────────────────┘
```

#### 3. Exact Model Family Configurations (`130M` to `2.7B` — Official Hugging Face `config.json`)
In Mamba-2, `d_intermediate = 0` (no separate SwiGLU MLP block is used; instead, just like Mamba-1, **2 Mamba-2 blocks** replace 1 Transformer `MHA + MLP` layer, so a 24-layer Transformer corresponds to `n_layer = 48` or `64` Mamba-2 blocks). Across all 5 official models:
* `expand` ($E$) = `2` (`d_inner = 2 * d_model`)
* `d_state` ($N$) = `128`
* `d_conv` = `4`
* `headdim` ($P$) = `64`
* `ngroups` ($G$) = `1` (Multi-Value Attention / Grouped-Value pattern where 1 $\mathbf{B}, \mathbf{C}$ head is shared across all $\mathbf{X}$ heads; `ngroups = 8` is used in TP-optimized checkpoints)
* `chunk_size` ($Q$) = `256`
* `vocab_size` = `50,277` (padded to `50,288` via `pad_vocab_size_multiple = 16`)
* `tie_embeddings` = `True` (input token embedding matrix $W_E \in \mathbb{R}^{50288 \times D}$ is tied with output `lm_head` linear layer)

**Table 2.1: Complete Architectural Specifications of the Official Mamba-2 Model Family**

| Model Checkpoint ID | Total Params | `n_layer` ($L_{\text{blocks}}$) | `d_model` ($D$) | `d_inner` ($2D$) | `nheads` ($H = 2D/64$) | `headdim` ($P$) | `d_state` ($N$) | `in_proj` Output Dim ($2D_{\text{in}} + 2GN + H$) | Peak Learning Rate | Batch Size (Tokens) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mamba2-130m`** | `130M` | `24` | `768` | `1536` | `24` | `64` | `128` | `3,352` | `3.0e-3` (`6e-4` base) | `0.5M` (`256 × 2048`) |
| **`mamba2-370m`** | `370M` | `48` | `1024` | `2048` | `32` | `64` | `128` | `4,384` | `1.5e-3` | `0.5M` (`256 × 2048`) |
| **`mamba2-780m`** | `780M` | `48` | `1536` | `3072` | `48` | `64` | `128` | `6,448` | `1.0e-3` | `0.5M` (`256 × 2048`) |
| **`mamba2-1.3b`** | `1.3B` | `48` | `2048` | `4096` | `64` | `64` | `128` | `8,512` | `1.0e-3` | `1.0M` (`512 × 2048`) |
| **`mamba2-2.7b`** | `2.7B` | `64` | `2560` | `5120` | `80` | `64` | `128` | `10,576` | `0.8e-3` (`8e-4`) | `1.0M` (`512 × 2048`) |

#### 4. Parameter Initialization Rules (`mamba2.py` & `mixer_seq_simple.py`)
1. **`A_log` Initialization:** For each head $h \in \{1, \dots, H\}$, $A_h$ is sampled uniformly from $[1, 16]$ (`A_init_range = (1, 16)`), and stored as `A_log = torch.log(A)` with `A_log._no_weight_decay = True`.
2. **`dt_bias` Initialization (Inverse Softplus):** Sample $dt \in [\text{dt\_min}, \text{dt\_max}] = [0.001, 0.1]$ log-uniformly:
   $$dt = \exp(\mathcal{U}(\ln(0.001), \ln(0.1))), \quad \text{clamped to } \ge \text{dt\_init\_floor } (10^{-4})$$
   Then set `dt_bias` to the **inverse softplus** of $dt$:
   $$\text{dt\_bias} = dt + \ln(-\text{expm1}(-dt)), \quad \text{with } \text{dt\_bias.\_no\_weight\_decay} = \text{True}$$
3. **Skip Parameter `D` Initialization:** Initialized to all ones `torch.ones(nheads)` with `D._no_weight_decay = True`.
4. **Output Projection Residual Scaling (`out_proj.weight`):** Following GPT-2/GPT-3 initialization (`_init_weights` in `mixer_seq_simple.py`), `out_proj.weight` is scaled by $\frac{1}{\sqrt{2 \cdot N_{\text{layers}}}}$ so residual variance does not explode at initialization across 64 layers.

---

### 2.E Training Procedure (Mamba-2)

1. **Loss Function:** Autoregressive Cross-Entropy loss over vocabulary $V = 50,257$ (computed in `float32` via fused cross-entropy):
   $$\mathcal{L}_{\text{LM}} = -\frac{1}{B \cdot T} \sum_{b=1}^{B} \sum_{t=1}^{T} \log P_\theta(u_{b, t+1} \mid u_{b, 1:t})$$
2. **Optimizer & Regularization:**
   * **Optimizer:** `AdamW` with $\beta_1 = 0.9, \beta_2 = 0.95$, $\epsilon = 10^{-8}$.
   * **Weight Decay:** `0.1` applied to all 2D weight matrices (`in_proj`, `out_proj`, embeddings), **explicitly excluding** 1D bias/norm/SSM parameters (`dt_bias`, `A_log`, `D`, `conv1d.bias`, `RMSNorm.weight`).
   * **Gradient Clipping:** Global $L_2$ gradient norm clipped at `1.0`.
   * **Dropout:** `0.0` (no dropout used during 300B-token pretraining).
3. **Learning Rate Schedule & Steps:**
   * **Warmup:** Linear warmup over the first `10%` of steps (or `2,000` steps in standard GPT-3 schedule).
   * **Decay:** Cosine annealing decay down to `10%` of peak LR (`eta_min = 0.1 * lr`).
   * **Total Training Steps:**
     * For `130M`, `370M`, `780M` (`batch_size = 0.5M` tokens = `256` sequences $\times$ `2048` tokens): `600,000` gradient steps (`300B` tokens).
     * For `1.3B`, `2.7B` (`batch_size = 1.0M` tokens = `512` sequences $\times$ `2048` tokens): `300,000` gradient steps (`300B` tokens).
4. **Mixed Precision & Residual Accumulation:**
   * Trained with **PyTorch Automatic Mixed Precision (AMP)** in `bfloat16` (`BF16`), while keeping master weights, `A_log`, `dt_bias`, and the **inter-layer residual stream in `float32`** (`residual_in_fp32 = True`).

---

### 2.F Testing and Evaluation Results (Mamba-2)

**Table 2.2: Official Mamba-2 Zero-Shot Evaluation Results on The Pile (300B Tokens — Paper 1, Table 3 & Table 10)**
*(All models evaluated using `lm-evaluation-harness` on the exact same GPT-NeoX-20B tokenizer and 300B Pile token budget)*

| Model Size & Architecture | Pile Val PPL $\downarrow$ | LAMBADA PPL $\downarrow$ | LAMBADA Acc (%) $\uparrow$ | HellaSwag Acc (%) $\uparrow$ | PIQA Acc (%) $\uparrow$ | ARC-Easy Acc (%) $\uparrow$ | ARC-Chal Acc (%) $\uparrow$ | WinoGrande Acc (%) $\uparrow$ | OpenBookQA Acc (%) $\uparrow$ | **Average Acc (%) $\uparrow$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pythia-160M** (Transformer) | `29.64` | `38.10` | `33.0` | `30.2` | `61.4` | `43.4` | `24.1` | `52.0` | `26.8` | `38.7` |
| **Mamba-130M** (Mamba-1) | `10.56` | `16.07` | `44.3` | `35.3` | `64.5` | `48.0` | `24.3` | `51.9` | `28.8` | `42.4` |
| **Mamba-2-130M** (Proposed) | **`10.45`** | **`14.96`** | **`43.9`** | **`35.4`** | **`64.9`** | **`47.4`** | **`24.2`** | **`52.2`** | **`30.6`** | **`42.7`** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Pythia-410M** (Transformer) | `9.95` | `10.84` | `51.4` | `40.6` | `66.9` | `52.1` | `24.6` | `53.8` | `29.2` | `45.5` |
| **Mamba-370M** (Mamba-1) | `8.28` | `8.14` | `55.6` | `46.5` | `69.5` | `55.1` | `28.0` | `55.3` | `30.8` | `48.7` |
| **Mamba-2-370M** (Proposed) | **`8.15`** | **`7.92`** | **`56.0`** | **`47.2`** | **`70.5`** | **`54.9`** | **`26.9`** | **`55.7`** | **`32.4`** | **`49.1`** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Pythia-1.0B** (Transformer) | `7.82` | `7.92` | `56.1` | `47.2` | `70.7` | `57.0` | `27.1` | `53.5` | `31.4` | `49.0` |
| **Mamba-790M** (Mamba-1) | `7.33` | `6.02` | `62.7` | `55.1` | `72.1` | `61.2` | `29.5` | `56.1` | `34.2` | `53.0` |
| **Mamba-2-780M** (Proposed) | **`7.26`** | **`5.86`** | **`61.7`** | **`54.9`** | **`72.0`** | **`61.0`** | **`28.5`** | **`60.2`** | **`36.2`** | **`53.5`** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Pythia-1.4B** (Transformer) | `7.51` | `6.08` | `61.7` | `52.1` | `71.0` | `60.5` | `28.5` | `57.2` | `33.2` | `52.0` |
| **Mamba-1.4B** (Mamba-1) | `6.80` | `5.04` | `64.9` | `59.1` | `74.2` | `65.5` | `32.8` | `61.5` | `36.4` | `56.3` |
| **Mamba-2-1.3B** (Proposed) | **`6.66`** | **`5.02`** | **`65.7`** | **`59.9`** | **`73.2`** | **`64.3`** | **`33.3`** | **`60.9`** | **`37.8`** | **`56.4`** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Pythia-2.8B** (Transformer) | `6.73` | `5.04` | `64.7` | `59.3` | `74.0` | `64.1` | `32.9` | `59.7` | `35.2` | `55.7` |
| **Pythia-6.9B** (Transformer) | `6.51` | `4.45` | `67.1` | `64.0` | `75.2` | `67.3` | `35.5` | `61.3` | `36.6` | `58.1` |
| **Mamba-2.8B** (Mamba-1) | `6.22` | `4.23` | `69.2` | `66.1` | `75.2` | `69.7` | `36.3` | `63.5` | `39.6` | `59.9` |
| **Mamba-2-2.7B** (Proposed) | **`6.09`** | **`4.10`** | **`69.7`** | **`66.6`** | **`76.4`** | **`69.6`** | **`36.4`** | **`64.0`** | **`38.8`** | **`60.2`** |

---

### 2.G Complete Reproduction Instructions (Mamba-2)

#### 1. Environment & Package Installation
```bash
conda create -n mamba_env python=3.10 -y
conda activate mamba_env

# Install PyTorch with CUDA support
pip install torch==2.3.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install causal-conv1d and mamba-ssm (includes Triton SSD kernels for Mamba-2)
pip install causal-conv1d>=1.4.0
pip install mamba-ssm>=2.2.2

# Install Hugging Face & Evaluation Harness for Zero-Shot Benchmarks
pip install transformers datasets accelerate einops triton lm-eval==0.4.2
```

#### 2. Running Inference & Generation Benchmark on Pretrained Mamba-2
```bash
git clone https://github.com/state-spaces/mamba.git
cd mamba

# Autodownloads state-spaces/mamba2-2.7b and benchmarks generation speed
python benchmarks/benchmark_generation_mamba_simple.py \
    --model-name "state-spaces/mamba2-2.7b" \
    --prompt "The state space duality between linear recurrence and attention shows that" \
    --topp 0.9 \
    --temperature 0.7 \
    --repetition-penalty 1.2
```

#### 3. Reproducing Table 2.2 Zero-Shot Benchmarks (`lm-evaluation-harness`)
```bash
lm_eval --model mamba_ssm \
    --model_args pretrained=state-spaces/mamba2-2.7b \
    --tasks lambada_openai,hellaswag,piqa,arc_easy,arc_challenge,winogrande,openbookqa \
    --device cuda \
    --batch_size 64
```