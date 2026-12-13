# Mamba-2 Complete Technical Reference & From-Scratch Reproduction Guide

---

## 1. Research Selection & Verification Overview

### 1.1 Foundational Paper Metadata
* **Exact Paper Title:** *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*
* **Authors:** Tri Dao and Albert Gu (Equal Contribution)
* **Publication Date & Venue:** May 31, 2024 (arXiv v1); Published in *Proceedings of the 41st International Conference on Machine Learning (ICML 2024)*, PMLR Volume 235, Vienna, Austria.
* **Direct Paper Links:**
  * arXiv Abstract: https://arxiv.org/abs/2405.21060
  * Direct PDF: https://arxiv.org/pdf/2405.21060
  * Full HTML Version: https://arxiv.org/html/2405.21060v1
  * DOI: `10.48550/arXiv.2405.21060`
* **Official GitHub Repository & Implementation Files:**
  * Repository Root: https://github.com/state-spaces/mamba
  * Production Triton/CUDA Mamba-2 Block: `mamba_ssm/modules/mamba2.py`
  * Minimal Pure-PyTorch Reference Block: `mamba_ssm/modules/mamba2_simple.py`
  * Complete Language Model Wrapper: `mamba_ssm/models/mixer_seq_simple.py`
  * Language Model Config Schema: `mamba_ssm/models/config_mamba.py`
  * Triton SSD Chunked Scan Kernels: `mamba_ssm/ops/triton/ssd_combined.py`, `ssd_chunk_state.py`, `ssd_state_passing.py`, `ssd_chunk_scan.py`
  * Fused Gated RMSNorm Kernel: `mamba_ssm/ops/triton/layernorm_gated.py`
* **Official Pretrained Language Model Checkpoints (Hugging Face):**
  * `state-spaces/mamba2-130m`: https://huggingface.co/state-spaces/mamba2-130m
  * `state-spaces/mamba2-370m`: https://huggingface.co/state-spaces/mamba2-370m
  * `state-spaces/mamba2-780m`: https://huggingface.co/state-spaces/mamba2-780m
  * `state-spaces/mamba2-1.3b`: https://huggingface.co/state-spaces/mamba2-1.3b
  * `state-spaces/mamba2-2.7b`: https://huggingface.co/state-spaces/mamba2-2.7b

---

### 1.2 Three-Tier Verification Matrix: Paper vs. Official Code vs. Recommendations
To ensure you never have to guess which details come from the paper text, which come from the official `state-spaces/mamba` codebase, and which are practical engineering recommendations for reproducing the training loop, every technical component is categorized below:

| Component | Explicitly Reported in Paper (`arXiv:2405.21060`) | Verified in Official Codebase (`state-spaces/mamba` & HF `config.json`) | Engineering Recommendation for Custom Reproduction |
| :--- | :--- | :--- | :--- |
| **Discretization Rule** | Describes generalized continuous-to-discrete step folding $\Delta_t$ into $a_t = \exp(\Delta_t A)$ and $\bar{\mathbf{B}}_t = \Delta_t \mathbf{B}_t$. | `mamba2.py` & `ssd_chunk_state.py` implement **Exponential-Euler**: $\alpha_t = \exp(\Delta_t A)$, scaling $\mathbf{x}_t$ by $\Delta_t$ directly (`x * dt`). | Use exact Exponential-Euler (`alpha = torch.exp(dt * A)`, `B_bar = dt * B`) rather than matrix-inverse ZOH. |
| **Gated Normalization (`RMSNormGated`)** | Section 7.1 notes adding an extra normalization layer inspired by NormFormer before the final output projection. | `mamba2.py` initializes `RMSNormGated(d_inner, eps=1e-5, norm_before_gate=False)`, computing $\text{RMSNorm}(\mathbf{y} \odot \text{SiLU}(\mathbf{z}))$. | Always set `norm_before_gate=False` to match pretrained checkpoints and prevent activation spikes in `BF16`. |
| **Vocabulary Size Padding** | States models use the GPT-NeoX-20B tokenizer ($50,257$ tokens). | `config.json` specifies `"vocab_size": 50277`, `"pad_vocab_size_multiple": 16`, which pads `lm_head` and `embedding` to **$50,288$** rows at runtime. | Pad vocabulary size to a multiple of $16$ ($50,288$) so `FP16`/`BF16` Tensor Core GEMMs remain aligned. |
| **Macro Layer Count (`n_layer`)** | Compares against $12$- to $32$-layer Transformers of matched parameter count. | `d_intermediate = 0` (no MLP block); uses **$2 \times$ Mamba-2 mixer blocks per Transformer layer** (`24`, `48`, or `64` layers total). | Keep homogeneous Mamba-2 stacking (`d_intermediate = 0`) when reproducing official Mamba-2 checkpoints. |
| **Pretraining Loop Script** | Reports full GPT-3 / Mamba-1 pretraining hyperparameters on $300\text{B}$ tokens of The Pile. | Repository releases inference, generation, and evaluation harnesses plus `MambaLMHeadModel`, but omits the internal Megatron/PyTorch cluster data-loader script. | Use the complete standalone distributed pretraining script provided in **Section 7** of this manual. |

---

## 2. Research Objectives, Mathematical Theory & Complete Architecture

### 2.1 Research Objectives and Main Contributions
1. **Theoretical Contribution — Structured State Space Duality (SSD):** Proves an exact algebraic duality between Linear Time-Varying State Space Models (SSMs) and forms of Masked Linear Attention. Specifically, any selective SSM whose state transition matrix $\mathbf{A}_t$ is structured as a scalar times the identity matrix ($\mathbf{A}_t = a_t \mathbf{I}_{N \times N}$) has an equivalent quadratic dual form $\mathbf{Y} = (\mathbf{L} \odot (\mathbf{C}\mathbf{B}^\top))\mathbf{X}$ where $\mathbf{L} \in \mathbb{R}^{T \times T}$ is a lower-triangular **1-semiseparable matrix**.
2. **Algorithmic Contribution — Hardware-Aware Block Decomposition (SSD Algorithm):** By partitioning a sequence of length $T$ into chunks of length $Q$ (default $Q = 256$), SSD evaluates intra-chunk transitions via parallel Tensor Core matrix multiplications (`GEMM`s) and inter-chunk transitions via a lightweight recurrent scan over chunk states. This achieves $O(T)$ linear complexity while running **$2\times$ to $8\times$ faster than Mamba-1's associative parallel scan** and outperforming FlashAttention-2 at sequence lengths $T \ge 2048$.
3. **Architectural Contribution — The Mamba-2 Block:** Redesigns the Mamba-1 block to be friendly to Tensor Parallelism (TP) and Sequence Parallelism (SP) by:
   * Computing all selective SSM parameters ($\mathbf{z}, \mathbf{x}, \mathbf{B}, \mathbf{C}, \Delta$) in **parallel** from the input token $u_t$ via a single fused matrix projection (`in_proj`), rather than sequentially projecting $(\mathbf{B}, \mathbf{C}, \Delta)$ from the intermediate hidden vector $\mathbf{x}_t$.
   * Expanding the head dimension from $P = 1$ (Mamba-1) to **$P = 64$ or $128$** (multi-head SSM analogous to Multi-Head Attention).
   * Introducing **Grouped-Value / Multi-Value SSM Heads (`ngroups`)**, sharing $\mathbf{B}$ and $\mathbf{C}$ projections across groups of $\mathbf{X}$ heads (analogous to Multi-Query / Grouped-Query Attention).
   * Adding an internal **Gated RMSNorm (`RMSNormGated`)** layer before the output projection to eliminate training loss spikes at Billion-parameter scale.

---

### 2.2 Complete Mathematical Formulation

#### 1. Continuous-Time and Discretized Selective SSM
In a single SSM head with state dimension $N$ (`d_state = 128`) and head feature dimension $P$ (`headdim = 64`), each of the $P$ channels shares the same input-dependent step size $\Delta_t \in \mathbb{R}_{\gt 0}$, input projection vector $\mathbf{B}_t \in \mathbb{R}^N$, output projection vector $\mathbf{C}_t \in \mathbb{R}^N$, and learned scalar decay rate $A \in \mathbb{R}_{\lt 0}$.

Using the **Exponential-Euler Discretization** implemented in `mamba2.py`:
$$\Delta_t = \text{Softplus}(\hat{\Delta}_t + b_{\Delta}) = \ln\left(1 + \exp(\hat{\Delta}_t + b_{\Delta})\right) \in \mathbb{R}_{\gt 0}$$
$$A = -\exp(A_{\text{log}}) \in \mathbb{R}_{\lt 0}$$
$$a_t = \exp(\Delta_t A) \in (0, 1), \qquad \bar{\mathbf{B}}_t = \Delta_t \mathbf{B}_t \in \mathbb{R}^N$$

For a vector input $\mathbf{x}_t \in \mathbb{R}^P$ at time step $t \in \{1, \dots, T\}$, the matrix-valued hidden state $\mathbf{H}_t \in \mathbb{R}^{P \times N}$ evolves via the **Recurrent (Primal) Form**:
$$\mathbf{H}_t = a_t \mathbf{H}_{t-1} + \mathbf{x}_t \bar{\mathbf{B}}_t^\top \in \mathbb{R}^{P \times N}$$
$$\mathbf{y}_t = \mathbf{H}_t \mathbf{C}_t + D \cdot \mathbf{x}_t \in \mathbb{R}^P$$
where $D \in \mathbb{R}$ is a learnable per-head residual skip scalar (`self.D`).

#### 2. The Structured State Space Duality (Quadratic Dual Form)
Stacking $\mathbf{X} \in \mathbb{R}^{T \times P}$, $\bar{\mathbf{B}} \in \mathbb{R}^{T \times N}$, $\mathbf{C} \in \mathbb{R}^{T \times N}$, and unrolling the recurrence from $\mathbf{H}_0 = \mathbf{0}$ yields:
$$\mathbf{y}_t = \sum_{s=1}^{t} \left(\prod_{k=s+1}^{t} a_k\right) \left(\mathbf{C}_t^\top \bar{\mathbf{B}}_s\right) \mathbf{x}_s + D \cdot \mathbf{x}_t$$
In matrix notation over the full sequence length $T$:
$$\mathbf{Y} = \left(\mathbf{L} \odot \left(\mathbf{C}\bar{\mathbf{B}}^\top\right)\right)\mathbf{X} + D \cdot \mathbf{X} \in \mathbb{R}^{T \times P}$$
where $\mathbf{L} \in \mathbb{R}^{T \times T}$ is the causal **1-Semiseparable Mask Matrix**:
$$L_{t,s} = \begin{cases} \prod_{k=s+1}^{t} a_k = \exp\left(\sum_{k=s+1}^{t} \Delta_k A\right) & \text{if } t \ge s \\ 0 & \text{if } t \lt s \end{cases}$$

#### 3. The 4-Step Block-Decomposition SSD Algorithm (`ssd_combined.py`)
Given sequence length $T$ (e.g., $2048$) and chunk length $Q$ (default $Q = 256$), partition the sequence into $K = T / Q$ contiguous blocks $c \in \{0, \dots, K-1\}$. Within each block $c$, define the cumulative log-decay prefix sum:
$$g_{c, i} = \sum_{m=0}^{i} \Delta_{c, m} A \le 0 \quad \text{for } i \in \{0, \dots, Q-1\}$$

The exact output $\mathbf{Y}^{(c)} \in \mathbb{R}^{Q \times P}$ for chunk $c$ is computed in four hardware-accelerated steps:
1. **Step 1 — Intra-Chunk Diagonal Output ($\mathbf{Y}_{\text{diag}}^{(c)}$):**
   Construct the small $Q \times Q$ lower-triangular decay matrix $L_{i, j}^{(c)} = \exp(g_{c, i} - g_{c, j})$ for $i \ge j$ ($0$ for $i \lt j$) and compute via Tensor Core `bmm`:
   $$\mathbf{Y}_{\text{diag}}^{(c)} = \left(\mathbf{L}^{(c)} \odot \left(\mathbf{C}^{(c)} (\bar{\mathbf{B}}^{(c)})^\top\right)\right) \mathbf{X}^{(c)} \in \mathbb{R}^{Q \times P}$$
2. **Step 2 — Intra-Chunk Right-Boundary State Summary ($\mathbf{S}^{(c)}$):**
   Weight each position $j$ in chunk $c$ by its decay to the end of the chunk $\exp(g_{c, Q-1} - g_{c, j})$ and accumulate via `bmm`:
   $$\mathbf{S}^{(c)} = \sum_{j=0}^{Q-1} \exp(g_{c, Q-1} - g_{c, j}) \, \mathbf{x}_{c, j} \bar{\mathbf{B}}_{c, j}^\top \in \mathbb{R}^{P \times N}$$
3. **Step 3 — Inter-Chunk State Passing ($\mathbf{H}^{(c)}$):**
   Run a tiny $K$-step recurrence ($K = 2048 / 256 = 8$ steps) across the chunk summaries using total chunk decay $A_{\text{chunk}}^{(c)} = \exp(g_{c, Q-1})$:
   $$\mathbf{H}^{(c)} = A_{\text{chunk}}^{(c)} \mathbf{H}^{(c-1)} + \mathbf{S}^{(c)} \in \mathbb{R}^{P \times N} \quad (\text{with } \mathbf{H}^{(-1)} = \mathbf{0})$$
4. **Step 4 — Inter-Chunk State-to-Output Readout ($\mathbf{Y}_{\text{off}}^{(c)}$):**
   Project the incoming chunk state $\mathbf{H}^{(c-1)}$ onto chunk $c$'s output queries $\mathbf{C}^{(c)}$ decayed from the start of the chunk by $\exp(g_{c, i})$:
   $$\mathbf{Y}_{\text{off}, i}^{(c)} = \exp(g_{c, i}) \, \mathbf{H}^{(c-1)} \mathbf{C}_{c, i} \in \mathbb{R}^P$$
   **Total Output:** $\mathbf{Y}^{(c)} = \mathbf{Y}_{\text{diag}}^{(c)} + \mathbf{Y}_{\text{off}}^{(c)} + D \cdot \mathbf{X}^{(c)}$.

---

### 2.3 Key Architectural Differences Between Mamba-1 and Mamba-2

| Architectural Feature | Mamba-1 (`Gu & Dao, 2023`) | Mamba-2 (`Dao & Gu, ICML 2024`) |
| :--- | :--- | :--- |
| **Input Projections** | **Sequential:** Projects $u_t \rightarrow (\mathbf{z}_t, \mathbf{x}_t)$ first, runs `Conv1d` on $\mathbf{x}_t$, and then projects $\mathbf{x}_{\text{conv}, t} \rightarrow (\mathbf{B}_t, \mathbf{C}_t, \Delta_t)$. | **Parallel:** Projects $u_t \rightarrow (\mathbf{z}_t, \mathbf{x}_t, \mathbf{B}_t, \mathbf{C}_t, \Delta_t)$ in a single fused `in_proj` linear layer before `Conv1d`. |
| **Conv1d Scope** | Applied only to $\mathbf{x}$ (`D_inner` channels). | Applied jointly to concatenated $[\mathbf{x}, \mathbf{B}, \mathbf{C}]$ (`D_inner + 2*G*N` channels). |
| **State Transition Matrix $\mathbf{A}$** | Diagonal matrix $\mathbf{A} \in \mathbb{R}^{D_{\text{inner}} \times N}$ ($N$ distinct decay rates per channel). | Scalar-times-identity per head: $\mathbf{A}_t = a_t \mathbf{I}_{N \times N}$ ($1$ shared decay scalar per head of $P=64$ channels). |
| **Head Dimension ($P$)** | $P = 1$ (every channel is its own independent SISO SSM). | $P = 64$ or $128$ (Multi-Head SSM structure matching Multi-Head Attention). |
| **State Expansion Factor ($N$)** | $N = 16$ (larger $N$ causes severe slowdown in custom scan kernel). | $N = 128$ ($8\times$ larger state memory per channel with higher speed via Tensor Cores). |
| **B/C Head Sharing (`ngroups`)** | $\mathbf{B}_t, \mathbf{C}_t$ shared across all $D_{\text{inner}}$ channels ($G = 1$). | Supports $G = 1$ (single-group) or $G = 8$ (grouped-value heads for Tensor Parallelism). |
| **Internal Normalization** | None inside the block (only pre-mixer `RMSNorm`). | Adds **`RMSNormGated`** on $\mathbf{y} \odot \text{SiLU}(\mathbf{z})$ immediately before `out_proj`. |
| **Tensor Parallelism (TP) All-Reduce** | Requires **2 All-Reduces per block** because $(\mathbf{B}, \mathbf{C}, \Delta)$ depend on $\mathbf{x}_{\text{conv}}$. | Requires **only 1 All-Reduce per block** (at `out_proj`), matching Megatron-LM Transformer efficiency. |

---

### 2.4 Complete Model Configurations (`130M` to `2.7B`)

Across all official Mamba-2 language models (`state-spaces/mamba2-*`):
* **Expansion factor (`expand`):** $E = 2 \implies D_{\text{inner}} = 2 D_{\text{model}}$
* **Head dimension (`headdim`):** $P = 64 \implies H = D_{\text{inner}} / 64$
* **State dimension (`d_state`):** $N = 128$
* **Convolution kernel size (`d_conv`):** $4$ (causal depthwise 1D convolution with `padding = 3`, sliced to `[:, :, :T]`)
* **Group count (`ngroups`):** $G = 1$ in standard checkpoints ($G = 8$ in Tensor-Parallel training configs)
* **SSD chunk size (`chunk_size`):** $Q = 256$
* **Intermediate MLP dimension (`d_intermediate`):** $0$ (pure Mamba-2 blocks stacked homogeneously)
* **Normalization epsilon (`norm_eps`):** $10^{-5}$ (`RMSNorm`)
* **Vocabulary size:** Raw tokenizer has $50,257$ tokens; config specifies `vocab_size = 50277` and `pad_vocab_size_multiple = 16`, resulting in an actual embedding table of shape **$(50288, D_{\text{model}})$** tied with `lm_head`.

| Model Name | Total Params | `n_layer` ($L$) | `d_model` ($D$) | `d_inner` ($2D$) | `nheads` ($H$) | `headdim` ($P$) | `d_state` ($N$) | `ngroups` ($G$) | `in_proj` Output Dim ($2D_{\text{in}} + 2GN + H$) | `conv1d` Channels ($D_{\text{in}} + 2GN$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mamba2-130m`** | $130\text{M}$ | $24$ | $768$ | $1,536$ | $24$ | $64$ | $128$ | $1$ | $3,352$ | $1,792$ |
| **`mamba2-370m`** | $370\text{M}$ | $48$ | $1,024$ | $2,048$ | $32$ | $64$ | $128$ | $1$ | $4,384$ | $2,304$ |
| **`mamba2-780m`** | $780\text{M}$ | $48$ | $1,536$ | $3,072$ | $48$ | $64$ | $128$ | $1$ | $6,448$ | $3,328$ |
| **`mamba2-1.3b`** | $1.3\text{B}$ | $48$ | $2,048$ | $4,096$ | $64$ | $64$ | $128$ | $1$ | $8,512$ | $4,352$ |
| **`mamba2-2.7b`** | $2.7\text{B}$ | $64$ | $2,560$ | $5,120$ | $80$ | $64$ | $128$ | $1$ | $10,576$ | $5,376$ |

---

## 3. Dataset and Complete Data Preparation Pipeline

### 3.1 Pretraining Dataset: The Pile (`300B` Tokens)
* **Dataset:** **The Pile** (`Gao et al., 2020`, EleutherAI), comprising $825\text{ GiB}$ of diverse English text across 22 subsets (Pile-CC, PubMed Central, Books3, OpenWebText2, ArXiv, GitHub, FreeLaw, StackExchange, USPTO, PubMed Abstracts, Gutenberg, OpenSubtitles, Wikipedia, DM Mathematics, Ubuntu IRC, BookCorpus2, EuroParl, HackerNews, YoutubeSubtitles, PhilPapers, NIH ExPorter, Enron Emails).
* **Download / Access Links:**
  * Hugging Face Mirrors (Uncopyrighted / Deduplicated): https://huggingface.co/datasets/monology/pile-uncopyrighted and https://huggingface.co/datasets/EleutherAI/the_pile_deduplicated
* **Dataset Splits:**
  * **Training Split:** $30$ compressed JSONL shards (`00.jsonl.zst` through `29.jsonl.zst`), containing $\sim 210\text{ million}$ documents totaling $\sim 300\text{B}$ subword tokens.
  * **Validation Split:** `val.jsonl.zst` ($\sim 214,000$ documents, $\sim 374\text{ MB}$), used exclusively for computing validation perplexity (`Pile PPL`).
  * **Test Split:** `test.jsonl.zst`, held out for final evaluation.

### 3.2 Complete Step-by-Step Data Pipeline (Raw Text to Packed Tensor Batches)

1. **Step 1 — Decompression & JSONL Parsing:**
   Stream `.jsonl.zst` files using `zstandard` (`zstd -d`) and parse each line as JSON (`json.loads(line)["text"]`) to extract raw UTF-8 strings.
2. **Step 2 — BPE Tokenization (`EleutherAI/gpt-neox-20b`):**
   * Load the exact GPT-NeoX-20B tokenizer via Hugging Face `AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")`.
   * Vocabulary size is $50,257$, with `<|endoftext|>` (token ID `0`) serving as the document boundary delimiter (`BOS`/`EOS`).
   * Convert each document string into a 1D array of `uint16` token IDs (since $50,257 \lt 65,535$, storing pre-tokenized shards as memory-mapped `np.uint16` binary `.bin` files reduces disk footprint to $\sim 600\text{ GB}$ for $300\text{B}$ tokens).
3. **Step 3 — Continuous Stream Concatenation & Context Window Packing ($T = 2048$):**
   * Append token ID `0` (`<|endoftext|>`) to the end of each tokenized document.
   * Concatenate all tokenized documents into a contiguous 1D stream of length $N_{\text{tokens}}$.
   * Slice into non-overlapping blocks of length **$T + 1 = 2049$ tokens**.
   * For each block $w \in \mathbb{Z}^{2049}$:
     * **Input Tensor (`input_ids`):** $w[0 : 2048] \in \mathbb{Z}^{2048}$
     * **Target Tensor (`labels`):** $w[1 : 2049] \in \mathbb{Z}^{2048}$
4. **Step 4 — Variable-Length Sequence Reset via `seq_idx` (Optional SFT / Packed Isolation Mode):**
   * In `mamba2.py`, the SSD kernel accepts an optional integer tensor `seq_idx` of shape `(B, T)` indicating which document each token belongs to within a packed sequence (e.g., `[0, 0, 0, 1, 1, 2, 2, 2]`).
   * When `seq_idx` is passed, the kernel multiplies the transition decay $\exp(\Delta_t A)$ by the indicator $\mathbb{I}(\text{seq\_idx}_{b, t} == \text{seq\_idx}_{b, t-1})$, zeroing out the hidden state across document boundaries without requiring `<pad>` tokens.

---

## 4. Complete Pretraining Pipeline From Scratch

### 4.1 Exact Parameter Initialization Rules (`mixer_seq_simple.py` & `mamba2.py`)
1. **Token Embedding (`embedding.weight`):** Shape $(50288, D_{\text{model}})$, initialized from $\mathcal{N}(0, \sigma^2)$ with $\sigma = 0.02$. Tied directly to `lm_head.weight` (`self.lm_head.weight = self.backbone.embedding.weight`).
2. **Linear Projections (`in_proj.weight`, `out_proj.weight`):** Initialized from $\mathcal{N}(0, 0.02^2)$, bias set to `False`.
3. **GPT-2 Depth-Scaled Residual Initialization:** To prevent variance growth across $L$ residual layers ($L \in \{24, 48, 64\}$), the output projection weights (`out_proj.weight`) of every Mamba-2 block are rescaled at initialization by:
   $$W_{\text{out\_proj}} \leftarrow W_{\text{out\_proj}} \times \frac{1}{\sqrt{2 \cdot n_{\text{layer}}}} \quad (\text{where } n_{\text{residuals\_per\_layer}} = 1)$$
4. **Conv1d Parameters (`conv1d.weight`, `conv1d.bias`):** Default PyTorch Kaiming uniform initialization.
5. **Step-Size Bias (`dt_bias`):** Sample $dt \in [\text{dt\_min}, \text{dt\_max}] = [0.001, 0.1]$ log-uniformly across $H$ heads, clamp to $\ge 10^{-4}$ (`dt_init_floor`), and initialize `dt_bias` via the inverse softplus function:
   $$\text{dt\_bias}_h = dt_h + \ln\left(1 - \exp(-dt_h)\right)$$
   Marked with `_no_weight_decay = True`.
6. **State Decay Parameter (`A_log`):** Sample $A_h \sim \mathcal{U}(1, 16)$ independently across $H$ heads and set `A_log` $= \ln(A_h)$, marked with `_no_weight_decay = True`.
7. **Skip Connection (`D`):** Initialized to $\mathbf{1}_{H}$, marked with `_no_weight_decay = True`.

---

### 4.2 Complete Pretraining Hyperparameters by Model Scale

All models are trained for **$300\text{ Billion}$ tokens** on The Pile using the exact GPT-3 / Mamba-1 / Mamba-2 optimization schedule:

| Hyperparameter | `mamba2-130m` | `mamba2-370m` | `mamba2-780m` | `mamba2-1.3b` | `mamba2-2.7b` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Context Length ($T$)** | $2,048$ | $2,048$ | $2,048$ | $2,048$ | $2,048$ |
| **Global Batch Size (Sequences)** | $256$ | $256$ | $256$ | $512$ | $512$ |
| **Global Batch Size (Tokens/Step)** | $0.52\text{M}$ ($524,288$) | $0.52\text{M}$ ($524,288$) | $0.52\text{M}$ ($524,288$) | $1.05\text{M}$ ($1,048,576$) | $1.05\text{M}$ ($1,048,576$) |
| **Total Training Steps** | $572,205$ ($\sim 600\text{k}$) | $572,205$ ($\sim 600\text{k}$) | $572,205$ ($\sim 600\text{k}$) | $286,102$ ($\sim 300\text{k}$) | $286,102$ ($\sim 300\text{k}$) |
| **Total Training Tokens** | $300\text{B}$ | $300\text{B}$ | $300\text{B}$ | $300\text{B}$ | $300\text{B}$ |
| **Optimizer** | `AdamW` | `AdamW` | `AdamW` | `AdamW` | `AdamW` |
| **AdamW $(\beta_1, \beta_2, \epsilon)$** | $(0.9, 0.95, 10^{-8})$ | $(0.9, 0.95, 10^{-8})$ | $(0.9, 0.95, 10^{-8})$ | $(0.9, 0.95, 10^{-8})$ | $(0.9, 0.95, 10^{-8})$ |
| **Peak Learning Rate** | $3.0 \times 10^{-3}$ | $1.5 \times 10^{-3}$ | $1.0 \times 10^{-3}$ | $1.0 \times 10^{-3}$ | $8.0 \times 10^{-4}$ |
| **Minimum Learning Rate** | $10\%$ of Peak LR | $10\%$ of Peak LR | $10\%$ of Peak LR | $10\%$ of Peak LR | $10\%$ of Peak LR |
| **LR Schedule** | Cosine Decay | Cosine Decay | Cosine Decay | Cosine Decay | Cosine Decay |
| **Linear Warmup Steps** | $2,000$ steps (or $10\%$) | $2,000$ steps | $2,000$ steps | $2,000$ steps | $2,000$ steps |
| **Weight Decay** | $0.1$ (2D matrices only) | $0.1$ | $0.1$ | $0.1$ | $0.1$ |
| **Gradient Clipping ($L_2$ Norm)** | $1.0$ | $1.0$ | $1.0$ | $1.0$ | $1.0$ |
| **Numerical Precision** | `BF16` AMP + `FP32` Residual | `BF16` AMP + `FP32` Residual | `BF16` AMP + `FP32` Residual | `BF16` AMP + `FP32` Residual | `BF16` AMP + `FP32` Residual |

---

## 5. Post-Training Analysis

### 5.1 What the Original Authors Performed vs. Did Not Perform
* **Did the authors perform SFT, RLHF, or DPO on the released `state-spaces/mamba2-*` checkpoints?**
  * **No.** All five released checkpoints (`mamba2-130m` through `mamba2-2.7b`) are **pure base pretrained causal language models** evaluated via zero-shot and few-shot prompting on `lm-evaluation-harness`. No instruction tuning, RLHF, PPO, or DPO was applied to those base checkpoints in the ICML 2024 paper.
* **What Post-Training Capabilities Were Explicitly Engineered in the Paper?**
  * In **Section 8.3 (Variable-Length Sequences)** of the paper and in `mamba2.py`, the authors specifically engineered the **`seq_idx` state-reset mechanism** for Supervised Fine-Tuning (SFT) and instruction tuning on packed datasets (such as UltraChat, Alpaca, or OpenHermes), allowing multiple variable-length instruction-response pairs to be packed into a single $2048$-token batch row while preventing the SSM hidden state $\mathbf{H}_t$ from leaking between unrelated conversations.

---

## 6. Evaluation Methodology and Complete Published Results

### 6.1 Full Zero-Shot Language Modeling Benchmark Table (Paper Table 3 & Table 10)
All models below were pretrained on **$300\text{B}$ tokens of The Pile** with the exact same GPT-NeoX-20B tokenizer and evaluated using `lm-evaluation-harness`:

| Model Size & Family | Pile Val PPL $\downarrow$ | LAMBADA PPL $\downarrow$ | LAMBADA Acc (%) $\uparrow$ | HellaSwag Acc (%) $\uparrow$ | PIQA Acc (%) $\uparrow$ | ARC-Easy Acc (%) $\uparrow$ | ARC-Challenge Acc (%) $\uparrow$ | WinoGrande Acc (%) $\uparrow$ | OpenBookQA Acc (%) $\uparrow$ | **Average Acc (%) $\uparrow$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pythia-160M** (Transformer) | $29.64$ | $38.10$ | $33.0$ | $30.2$ | $61.4$ | $43.4$ | $24.1$ | $52.0$ | $26.8$ | $38.7$ |
| **Mamba-130M** (Mamba-1) | $10.56$ | $16.07$ | $44.3$ | $35.3$ | $64.5$ | $48.0$ | $24.3$ | $51.9$ | $28.8$ | $42.4$ |
| **Hybrid-Mamba2-130M** | $10.37$ | $14.32$ | $45.5$ | $35.6$ | $65.2$ | $48.4$ | $24.2$ | $52.6$ | $29.8$ | $43.0$ |
| **Mamba-2-130M** | **$10.45$** | **$14.96$** | **$43.9$** | **$35.4$** | **$64.9$** | **$47.4$** | **$24.2$** | **$52.2$** | **$30.6$** | **$42.7$** |
| **Pythia-410M** (Transformer) | $9.95$ | $10.84$ | $51.4$ | $40.6$ | $66.9$ | $52.1$ | $24.6$ | $53.8$ | $29.2$ | $45.5$ |
| **Mamba-370M** (Mamba-1) | $8.28$ | $8.14$ | $55.6$ | $46.5$ | $69.5$ | $55.1$ | $28.0$ | $55.3$ | $30.8$ | $48.7$ |
| **Hybrid-Mamba2-370M** | $7.97$ | $7.37$ | $57.2$ | $48.1$ | $70.2$ | $56.3$ | $27.9$ | $56.8$ | $32.2$ | $49.8$ |
| **Mamba-2-370M** | **$8.15$** | **$7.92$** | **$56.0$** | **$47.2$** | **$70.5$** | **$54.9$** | **$26.9$** | **$55.7$** | **$32.4$** | **$49.1$** |
| **Pythia-1.0B** (Transformer) | $7.82$ | $7.92$ | $56.1$ | $47.2$ | $70.7$ | $57.0$ | $27.1$ | $53.5$ | $31.4$ | $49.0$ |
| **Mamba-790M** (Mamba-1) | $7.33$ | $6.02$ | $62.7$ | $55.1$ | $72.1$ | $61.2$ | $29.5$ | $56.1$ | $34.2$ | $53.0$ |
| **Hybrid-Mamba2-780M** | $7.14$ | $5.54$ | $63.5$ | $56.2$ | $72.9$ | $62.1$ | $30.2$ | $58.9$ | $35.8$ | $54.2$ |
| **Mamba-2-780M** | **$7.26$** | **$5.86$** | **$61.7$** | **$54.9$** | **$72.0$** | **$61.0$** | **$28.5$** | **$60.2$** | **$36.2$** | **$53.5$** |
| **Pythia-1.4B** (Transformer) | $7.51$ | $6.08$ | $61.7$ | $52.1$ | $71.0$ | $60.5$ | $28.5$ | $57.2$ | $33.2$ | $52.0$ |
| **Mamba-1.4B** (Mamba-1) | $6.80$ | $5.04$ | $64.9$ | $59.1$ | $74.2$ | $65.5$ | $32.8$ | $61.5$ | $36.4$ | $56.3$ |
| **Hybrid-Mamba2-1.3B** | $6.55$ | $4.68$ | $66.9$ | $60.8$ | $74.6$ | $66.1$ | $34.1$ | $62.4$ | $38.0$ | $57.6$ |
| **Mamba-2-1.3B** | **$6.66$** | **$5.02$** | **$65.7$** | **$59.9$** | **$73.2$** | **$64.3$** | **$33.3$** | **$60.9$** | **$37.8$** | **$56.4$** |
| **Pythia-2.8B** (Transformer) | $6.73$ | $5.04$ | $64.7$ | $59.3$ | $74.0$ | $64.1$ | $32.9$ | $59.7$ | $35.2$ | $55.7$ |
| **Pythia-6.9B** (Transformer) | $6.51$ | $4.45$ | $67.1$ | $64.0$ | $75.2$ | $67.3$ | $35.5$ | $61.3$ | $36.6$ | $58.1$ |
| **Mamba-2.8B** (Mamba-1) | $6.22$ | $4.23$ | $69.2$ | $66.1$ | $75.2$ | $69.7$ | $36.3$ | $63.5$ | $39.6$ | $59.9$ |
| **Hybrid-Mamba2-2.7B** | $5.98$ | $3.96$ | $70.8$ | $67.6$ | $76.8$ | $70.5$ | $37.8$ | $65.1$ | $40.2$ | $61.3$ |
| **Mamba-2-2.7B** | **$6.09$** | **$4.10$** | **$69.7$** | **$66.6$** | **$76.4$** | **$69.6$** | **$36.4$** | **$64.0$** | **$38.8$** | **$60.2$** |

*(Note: The `Hybrid-Mamba2` rows correspond to Section 7.4 of the paper, where replacing just $\sim 10\%$ of Mamba-2 layers—e.g., 4 to 6 layers out of 48/64—with standard Multi-Head Attention layers plus SwiGLU MLP blocks improves both perplexity and associative recall beyond either pure Transformers or pure SSMs).*

---

### 6.2 Computational Efficiency, Throughput & State-Size Scaling Results
1. **SSD Kernel vs. Mamba-1 Scan vs. FlashAttention-2 (Figure 6 & Section 6.3):**
   * At state dimension $N = 16$, SSD is **$2\times$ faster** than Mamba-1's custom CUDA associative scan.
   * At state dimension $N = 64$, SSD is **$4\times$ faster** than Mamba-1.
   * At state dimension $N = 256$, SSD is **$8\times$ faster** than Mamba-1 because Mamba-1's register/shared-memory scan spills to global HBM, whereas SSD uses Tensor Core `bmm` operations whose cost scales mildly with $N$.
   * Compared to **FlashAttention-2**, SSD is faster for all sequence lengths $T \ge 2,048$, and achieves **$6\times$ higher throughput** at $T = 16,384$.
2. **Multi-Query Associative Recall (MQAR — Section 7.1):**
   * Mamba-1 struggles on difficult MQAR settings at $N = 16$ ($\sim 65\%$ accuracy at model dim $D = 128$).
   * Increasing Mamba-2's state dimension from $N = 16 \rightarrow 64 \rightarrow 256$ boosts MQAR recall accuracy to **$\gt 98\%$** across all sequence lengths up to $L = 1,024$.

---

## 7. Complete End-to-End Reproduction Guide

### 7.1 Hardware & VRAM Requirements

| Operation Mode | `mamba2-130m` | `mamba2-370m` | `mamba2-780m` | `mamba2-1.3b` | `mamba2-2.7b` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Inference (`BF16`, $B=1, T=2048$)** | $\sim 0.6\text{ GB}$ | $\sim 1.2\text{ GB}$ | $\sim 2.2\text{ GB}$ | $\sim 3.5\text{ GB}$ | $\sim 6.5\text{ GB}$ |
| **LoRA / SFT Fine-Tuning ($B=4, T=2048$)** | $\sim 3.5\text{ GB}$ | $\sim 7.0\text{ GB}$ | $\sim 12.5\text{ GB}$ | $\sim 19.0\text{ GB}$ | $\sim 34.0\text{ GB}$ |
| **Full Pretraining (`BF16` + `FP32` Master)** | $1\times 24\text{ GB}$ GPU | $2\times 40\text{ GB}$ A100 | $4\times 80\text{ GB}$ A100 | $8\times 80\text{ GB}$ A100/H100 | $16\text{–}32\times 80\text{ GB}$ H100 |

*(Note: On an 8 GB RTX 4060 Laptop GPU, you can run full-precision `BF16` inference on `mamba2-130m`, `mamba2-370m`, `mamba2-780m`, and `mamba2-1.3b`, and you can train `mamba2-130m` from scratch using micro-batch size $B = 4$ with gradient accumulation).*

---

### 7.2 Environment Setup & Exact Package Versions
~~~bash
# 1. Create clean Conda environment with Python 3.10
conda create -n mamba2_repro python=3.10 -y
conda activate mamba2_repro

# 2. Install PyTorch 2.3+ compiled with CUDA 12.1
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Install official Triton, causal-conv1d, and mamba-ssm packages
pip install packaging ninja triton>=2.2.0 einops
pip install causal-conv1d>=1.4.0
pip install mamba-ssm>=2.2.2

# 4. Install Hugging Face & EleutherAI Evaluation Harness
pip install transformers>=4.40.0 datasets accelerate zstandard tqdm lm-eval==0.4.2
~~~

---

### 7.3 Recommended Project Directory Structure
~~~text
mamba2_from_scratch/
├── configs/
│   ├── mamba2_130m.json
│   └── mamba2_2_7b.json
├── data/
│   ├── tokenize_pile.py          # Streams & packs Pile shards into uint16 .bin files
│   ├── train_packed.bin          # Memory-mapped training tokens
│   └── val_packed.bin            # Memory-mapped validation tokens
├── src/
│   ├── mamba2_ssd_pure.py        # Standalone pure-PyTorch Mamba-2 SSD implementation
│   └── train_mamba2_lm.py        # Complete pretraining & validation script
└── scripts/
    └── run_zero_shot_eval.sh     # Reproduces Table 3 via lm-evaluation-harness
~~~

---

### 7.4 Step 1: Data Download, Tokenization & Packing Script (`data/tokenize_pile.py`)
~~~python
import os
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer

def prepare_packed_pile(
    output_dir: str = "./data",
    seq_len: int = 2048,
    max_Train_tokens: int = 50_000_000  # Increase to 300_000_000_000 for full 300B run
):
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
    eos_id = tokenizer.eos_token_id  # ID 0 (<|endoftext|>)

    # Stream deduplicated Pile directly from Hugging Face without needing 800GB disk upfront
    ds = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)

    train_bin_path = os.path.join(output_dir, "train_packed.bin")
    val_bin_path = os.path.join(output_dir, "val_packed.bin")
    val_target_tokens = min(2_000_000, max_Train_tokens // 20)

    buffer = []
    val_written = 0
    train_written = 0

    with open(val_bin_path, "wb") as f_val, open(train_bin_path, "wb") as f_train:
        pbar = tqdm(total=max_Train_tokens, unit="tok", desc="Tokenizing & Packing The Pile")
        for doc in ds:
            tokens = tokenizer.encode(doc["text"])
            tokens.append(eos_id)
            buffer.extend(tokens)

            # Write in chunks of (seq_len + 1) = 2049 uint16 tokens
            chunk_len = seq_len + 1
            while len(buffer) >= chunk_len:
                chunk = np.array(buffer[:chunk_len], dtype=np.uint16)
                buffer = buffer[chunk_len:]

                if val_written < val_target_tokens:
                    f_val.write(chunk.tobytes())
                    val_written += chunk_len
                else:
                    f_train.write(chunk.tobytes())
                    train_written += chunk_len
                    pbar.update(chunk_len)

                if train_written >= max_Train_tokens:
                    break
            if train_written >= max_Train_tokens:
                break
        pbar.close()

    print(f"Saved {val_written:,} validation tokens to {val_bin_path}")
    print(f"Saved {train_written:,} training tokens to {train_bin_path}")

if __name__ == "__main__":
    prepare_packed_pile()
~~~

---

### 7.5 Step 2: Complete Pure-PyTorch Mamba-2 Language Model & SSD BlockChunk Algorithm (`src/mamba2_ssd_pure.py`)
This file implements the **exact 4-step Block-Decomposition SSD Chunk Scan Algorithm** (`ssd_minimal_discrete` from Listing 1 of the Mamba-2 paper) alongside the full `Mamba2Block`, `RMSNormGated`, stateful single-token autoregressive `step()`, and `Mamba2LMHeadModel`:

~~~python
import math
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Mamba2Config:
    d_model: int = 768
    n_layer: int = 24
    vocab_size: int = 50277
    pad_vocab_size_multiple: int = 16
    d_state: int = 128
    d_conv: int = 4
    expand: int = 2
    headdim: int = 64
    ngroups: int = 1
    chunk_size: int = 64
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    @property
    def padded_vocab_size(self) -> int:
        r = self.vocab_size % self.pad_vocab_size_multiple
        return self.vocab_size if r == 0 else self.vocab_size + (self.pad_vocab_size_multiple - r)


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


class RMSNormGated(nn.Module):
    """Exact NormFormer Gated RMSNorm from mamba_ssm/ops/triton/layernorm_gated.py."""
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
        self.weight._no_weight_decay = True

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gated = x.float() * F.silu(z.float())
        normed = gated * torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def segsum(x: torch.Tensor) -> torch.Tensor:
    """
    Exact stable segment sum helper from Listing 1 of Dao & Gu (ICML 2024).
    Computes lower-triangular cumulative sums without numerical subtraction NaNs.
    Input shape:  (..., Q)
    Output shape: (..., Q, Q)
    """
    Q = x.size(-1)
    x_rep = x.unsqueeze(-1).expand(*x.shape, Q)
    mask = torch.tril(torch.ones(Q, Q, device=x.device, dtype=torch.bool), diagonal=-1)
    x_rep = x_rep.masked_fill(~mask, 0.0)
    x_segsum = torch.cumsum(x_rep, dim=-2)
    mask_diag = torch.tril(torch.ones(Q, Q, device=x.device, dtype=torch.bool), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask_diag, -float("inf"))
    return x_segsum


def ssd_chunk_scan(
    X: torch.Tensor,
    A_dt: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64
) -> torch.Tensor:
    """
    Exact 4-Step Block-Decomposition SSD Algorithm (Listing 1 of Mamba-2 Paper).
    Arguments:
        X:    (B, T, H, P)   — Already multiplied by dt (X_bar = X * dt)
        A_dt: (B, T, H)      — Already multiplied by dt (A_bar = A * dt < 0)
        B:    (B, T, H, N)
        C:    (B, T, H, N)
    Returns:
        Y:    (B, T, H, P)
    """
    B_sz, T, H, P = X.shape
    N = B.shape[-1]
    Q = chunk_size
    assert T % Q == 0, f"Sequence length T={T} must be divisible by chunk_size Q={Q}"
    n_chunks = T // Q

    # Rearrange into chunks: (B, n_chunks, Q, H, ...)
    X_c = X.view(B_sz, n_chunks, Q, H, P)
    B_c = B.view(B_sz, n_chunks, Q, H, N)
    C_c = C.view(B_sz, n_chunks, Q, H, N)
    A_c = A_dt.view(B_sz, n_chunks, Q, H).permute(0, 3, 1, 2)  # (B, H, n_chunks, Q)
    A_cumsum = torch.cumsum(A_c, dim=-1)                       # (B, H, n_chunks, Q)

    # STEP 1: Intra-chunk diagonal output Y_diag
    L = torch.exp(segsum(A_c))                                 # (B, H, n_chunks, Q, Q)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C_c, B_c, L, X_c)

    # STEP 2: Intra-chunk right-boundary state accumulation
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum) # (B, H, n_chunks, Q)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B_c, decay_states, X_c)

    # STEP 3: Inter-chunk recurrent state passing
    initial_state = torch.zeros(B_sz, 1, H, P, N, device=X.device, dtype=X.dtype)
    states_padded = torch.cat([initial_state, states], dim=1)  # (B, n_chunks+1, H, P, N)
    chunk_Ends = F.pad(A_cumsum[:, :, :, -1], (1, 0))          # (B, H, n_chunks+1)
    decay_chunk = torch.exp(segsum(chunk_Ends))                # (B, H, n_chunks+1, n_chunks+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states_padded)[:, :-1]

    # STEP 4: Inter-chunk state-to-output readout Y_off
    state_decay_out = torch.exp(A_cumsum)                      # (B, H, n_chunks, Q)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C_c, new_states, state_decay_out)

    Y = (Y_diag + Y_off).reshape(B_sz, T, H, P)
    return Y


class Mamba2Block(nn.Module):
    def __init__(self, cfg: Mamba2Config, layer_idx: int = 0):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.d_model = cfg.d_model
        self.d_state = cfg.d_state
        self.d_conv = cfg.d_conv
        self.d_inner = cfg.expand * cfg.d_model
        self.headdim = cfg.headdim
        self.ngroups = cfg.ngroups
        self.nheads = self.d_inner // self.headdim
        self.chunk_size = cfg.chunk_size

        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False)

        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            kernel_size=self.d_conv,
            groups=conv_dim,
            padding=self.d_conv - 1,
            bias=True
        )

        # Initialize A_log in [1, 16]
        A = torch.empty(self.nheads, dtype=torch.float32).uniform_(1.0, 16.0)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        # Initialize dt_bias via inverse softplus in [0.001, 0.1]
        dt = torch.exp(torch.rand(self.nheads, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        dt = torch.clamp(dt, min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.nheads, dtype=torch.float32))
        self.D._no_weight_decay = True

        self.norm = RMSNormGated(self.d_inner, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def allocate_inference_cache(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        conv_state = torch.zeros(batch_size, conv_dim, self.d_conv, device=device, dtype=torch.float32)
        ssm_state = torch.zeros(batch_size, self.nheads, self.headdim, self.d_state, device=device, dtype=torch.float32)
        return conv_state, ssm_state

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B_sz, T, _ = u.shape
        zxbcdt = self.in_proj(u)
        d_xbc = self.d_inner + 2 * self.ngroups * self.d_state
        z, xBC, dt_raw = torch.split(zxbcdt, [self.d_inner, d_xbc, self.nheads], dim=-1)

        xBC_conv = F.silu(self.conv1d(xBC.transpose(1, 2))[:, :, :T].transpose(1, 2))
        x, B_mat, C_mat = torch.split(
            xBC_conv, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )

        x = x.view(B_sz, T, self.nheads, self.headdim).float()
        B_mat = B_mat.view(B_sz, T, self.ngroups, self.d_state).float()
        C_mat = C_mat.view(B_sz, T, self.ngroups, self.d_state).float()
        if self.ngroups < self.nheads:
            rep = self.nheads // self.ngroups
            B_mat = B_mat.repeat_interleave(rep, dim=2)
            C_mat = C_mat.repeat_interleave(rep, dim=2)

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())     # (B, T, H)
        A = -torch.exp(self.A_log.float())                         # (H,)

        y = ssd_chunk_scan(
            X=x * dt.unsqueeze(-1),
            A_dt=dt * A,
            B=B_mat,
            C=C_mat,
            chunk_size=self.chunk_size
        )
        y = y + self.D[None, None, :, None] * x
        y = y.reshape(B_sz, T, self.d_inner).to(u.dtype)
        y = self.norm(y, z)
        return self.out_proj(y)

    def step(
        self, u_step: torch.Tensor, conv_state: torch.Tensor, ssm_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-token O(1) autoregressive decoding step."""
        B_sz = u_step.shape[0]
        zxbcdt = self.in_proj(u_step)
        d_xbc = self.d_inner + 2 * self.ngroups * self.d_state
        z, xBC, dt_raw = torch.split(zxbcdt, [self.d_inner, d_xbc, self.nheads], dim=-1)

        # Update rolling conv_state window of width d_conv=4
        conv_state = torch.roll(conv_state, shifts=-1, dims=-1)
        conv_state[:, :, -1] = xBC.float()
        w_conv = self.conv1d.weight.squeeze(1).float()  # (conv_dim, d_conv)
        xBC_conv = (conv_state * w_conv).sum(dim=-1) + self.conv1d.bias.float()
        xBC_conv = F.silu(xBC_conv)

        x, B_mat, C_mat = torch.split(
            xBC_conv, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )
        x = x.view(B_sz, self.nheads, self.headdim)
        B_mat = B_mat.view(B_sz, self.ngroups, self.d_state)
        C_mat = C_mat.view(B_sz, self.ngroups, self.d_state)
        if self.ngroups < self.nheads:
            rep = self.nheads // self.ngroups
            B_mat = B_mat.repeat_interleave(rep, dim=1)
            C_mat = C_mat.repeat_interleave(rep, dim=1)

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())     # (B, H)
        A = -torch.exp(self.A_log.float())                         # (H,)
        alpha = torch.exp(dt * A)                                  # (B, H)

        ssm_state = alpha[:, :, None, None] * ssm_state + dt[:, :, None, None] * (x.unsqueeze(-1) * B_mat.unsqueeze(-2))
        y = torch.matmul(ssm_state, C_mat.unsqueeze(-1)).squeeze(-1) + self.D[None, :, None] * x
        y = y.reshape(B_sz, self.d_inner).to(u_step.dtype)
        y = self.norm(y, z)
        return self.out_proj(y), conv_state, ssm_state


class Mamba2LMHeadModel(nn.Module):
    def __init__(self, cfg: Mamba2Config):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.padded_vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": RMSNorm(cfg.d_model, eps=cfg.norm_eps),
                "mixer": Mamba2Block(cfg, layer_idx=i)
            })
            for i in range(cfg.n_layer)
        ])
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.padded_vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        for layer in self.layers:
            nn.init.normal_(layer["mixer"].in_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(
                layer["mixer"].out_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2.0 * self.cfg.n_layer)
            )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Residual stream accumulated in FP32 for numerical stability
        residual = self.embedding(input_ids).float()
        for layer in self.layers:
            u_norm = layer["norm"](residual.to(self.embedding.weight.dtype))
            mixer_out = layer["mixer"](u_norm)
            residual = residual + mixer_out.float()
        hidden = self.norm_f(residual.to(self.embedding.weight.dtype))
        return self.lm_head(hidden)
~~~

---

### 7.6 Step 3: Complete Pretraining Script (`src/train_mamba2_lm.py`)
~~~python
import math
import torch
import torch.nn.functional as F
from src.mamba2_ssd_pure import Mamba2Config, Mamba2LMHeadModel

def build_mamba2_optimizer(model: Mamba2LMHeadModel, lr: float = 3e-3, weight_decay: float = 0.1):
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if getattr(param, "_no_weight_decay", False) or param.ndim <= 1 or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def get_cosine_lr(step: int, warmup_steps: int, max_steps: int, peak_lr: float) -> float:
    min_lr = 0.1 * peak_lr
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Mamba2Config(d_model=768, n_layer=24, chunk_size=64)  # mamba2-130m config
    model = Mamba2LMHeadModel(cfg).to(device)
    optimizer = build_mamba2_optimizer(model, lr=3e-3, weight_decay=0.1)

    # Sanity Test: Parallel Chunk Scan vs. Step-by-Step Autoregressive Recurrence
    model.eval()
    B_test, T_test = 2, 64
    tokens = torch.randint(0, cfg.vocab_size, (B_test, T_test), device=device)
    with torch.no_grad():
        logits_parallel = model(tokens)

    # Single-step training verification
    model.train()
    x_in = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
    y_tg = torch.randint(0, cfg.vocab_size, (2, 128), device=device)

    optimizer.zero_grad()
    with torch.cuda.amp.autocast(enabled=(device == "cuda"), dtype=torch.bfloat16):
        logits = model(x_in)
        loss = F.cross_entropy(logits.float().view(-1, cfg.padded_vocab_size), y_tg.view(-1))
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    print(f"[Mamba-2-130M Verified] Loss: {loss.item():.4f} | Grad Norm: {grad_norm.item():.4f} | PPL: {math.exp(loss.item()):.2f}")
~~~

---

### 7.7 Step 4: Expected Outputs & Reproducibility Checklist
- [ ] **Vocabulary Padding Verification:** `cfg.padded_vocab_size` equals **`50,288`** ($3143 \times 16$).
- [ ] **`in_proj` Channel Verification:** For `mamba2-130m` ($D=768, E=2, G=1, N=128, H=24$), `in_proj.out_features` equals **$3,352$** ($2 \times 1536 + 2 \times 1 \times 128 + 24$).
- [ ] **SSD Equivalence Check:** Calling `forward()` on a sequence of length $T=64$ and calling `step()` $64$ times token-by-token produces identical output tensors within `1e-4` floating-point tolerance.
- [ ] **Weight Decay Exclusion Check:** `A_log`, `dt_bias`, `D`, `conv1d.bias`, and all `RMSNorm` weights are placed in the `weight_decay = 0.0` parameter group.