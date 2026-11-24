# TEXT / CLINICAL SYMPTOMS MODALITY: PIPELINE ARCHITECTURE

## 1. System Overview
The Text & Clinical Symptoms Modality Subsystem processes frontline triage checklist inputs (vital signs and clinical symptoms) and outputs a dense 256-dimensional clinical fingerprint vector for multimodal fusion with audio and chest X-rays.

- Model Type: Distilled 6-Layer Student Transformer with BitLinear layers.
- Execution Target: Sub-2 milliseconds latency on local workstation/laptop GPU (CUDA acceleration) with negligible VRAM overhead (<1 MB).

---

## 2. Six-Step Pipeline Walkthrough

### Step 1: Frontline Clinical Input
A rural health worker checks symptom boxes on an offline tablet or mobile interface:
- WHO IMCI / TIMCI Danger Signs: Age group, respiratory rate (breaths per minute), fever duration, cough duration, chest indrawing, stridor in calm child, pulse oximetry (SpO2 percentage).

### Step 2: Clinical Tokenizer
- Converts the discrete checklist selections into an ordered sequence of integer Token IDs.
- Example: [Age: <1yr, Tachypnea: Yes, SpO2: 89%, Chest_Indrawing: Yes, Stridor: No]
- Token Sequence: [02, 12, 34, 07, 51]
- Maximum sequence length: 32 tokens (ultra-compact and zero-padded only if necessary).

### Step 3: INT8 Quantized Embedding Lookup Table
- Token IDs index into an 8-bit integer embedding table of dimension d_model = 256.
- The table converts each integer token into a 256-D continuous feature vector.
- Storage Footprint: ~250 Kilobytes for our curated clinical vocabulary.

### Step 4: 6-Layer Ternary Student Transformer
- Architecture: 6 Transformer blocks, hidden dimension 256, 4 self-attention heads, intermediate feed-forward dimension 512.
- Weight Representation: All projection and feed-forward matrices utilize ternary weights W in {-1, 0, +1}.
- Arithmetic: Replaces floating-point matrix multiplications with integer additions and subtractions on INT8 activations.
- Dynamic Attention: Computes contextual cross-attention across symptoms (e.g., attending heavily to chest indrawing when combined with low SpO2).

### Step 5: Masked Mean Pooling
- Aggregates the 6-layer contextualized token representations across the sequence into a single 256-dimensional embedding:
  z_text = Mean(Layer6_Output, mask=valid_tokens)

### Step 6: Modality Projection & Dynamic Set-Fusion
- Sends the 256-D clinical fingerprint vector to the multimodal prototype set-fusion module.
- If audio (stethoscope) and X-ray are present, all three are combined.
- If X-ray or audio is missing (common in rural primary care clinics), the text representation ensures the diagnostic triage model retains high sensitivity (>92%) for urgent patient referral.

---

## 3. Parameter and Footprint Breakdown

| Component | Precision | Parameters | Memory Size |
| :--- | :--- | :--- | :--- |
| **Embedding Layer** | INT8 (8-bit) | ~250k | ~250 KB |
| **6 Transformer Layers** | 1.58-bit Ternary | ~2.3M | ~450 KB |
| **LayerNorm & Biases** | FP16/INT8 | ~10k | ~20 KB |
| **Total Text Student** | W1.58A8 | **~2.56M** | **~720 KB** |
