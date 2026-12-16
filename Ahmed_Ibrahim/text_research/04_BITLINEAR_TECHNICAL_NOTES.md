# BITNET b1.58 / BITLINEAR: HIGH-YIELD TECHNICAL NOTES

## PILLAR I: ARITHMETIC TRANSFORMATION & THE POWER OF TERNARY

### 1. The Core Problem (Why standard linear layers fail on the edge)
- Standard Transformer Layer: Y = X * W (where X is activation, W is weight matrix).
- The Bottleneck: In FP16/FP32 models, every linear layer relies on dense floating-point Multiply-Accumulate (MAC) units. Multipliers consume up to 90% of arithmetic energy and drain edge batteries.
- BitNet Solution: Completely eliminates floating-point multipliers from matrix multiplication by restricting weights to ternary {-1, 0, +1} and activations to INT8.

### 2. Why Ternary Multiplication is Cheap (Add, Subtract, Skip)
- Instead of computing floating-point multiplication (x_i * w_i):
  - If w_i = +1: Output is +x_i (Identity / Integer Addition)
  - If w_i = -1: Output is -x_i (Negation / Integer Subtraction)
  - If w_i = 0:  Output is 0    (Null / Skip Connection)
- Hardware Reality: Multiplications completely vanish. Matrix multiplication collapses into pure integer additions and subtractions, running directly on standard CPU integer ALUs.

### 3. Why the "0" State is Critical (Ternary vs. Binary)
- Binary Networks (1-bit): Weights are restricted to {-1, +1} only. The model is forced to assign an active positive or negative vote to every single feature, introducing noise and causing severe accuracy collapse.
- Ternary Networks (1.58-bit): Weights are {-1, 0, +1} (since log2(3) = 1.58 bits).
- Functional Impact: The zero state acts as an explicit feature selector and pruner. The model can completely silence weak, uninformative, or noisy symptom connections, preserving full representational intelligence.

---

## PILLAR II: WEIGHTS VS. ACTIVATIONS & SCALING PRESERVATION

### 4. Weights vs. Activations (W1.58A8)
- Weights (W):
  - Nature: Static, learned model parameters stored permanently on disk.
  - Quantization: Quantized to 1.58 bits {-1, 0, +1}.
  - Purpose: Slashes model size by 32x (from FP32 down to ~700 KB) and reduces memory transfer bandwidth by 3.8x.
- Activations (X):
  - Nature: Dynamic, intermediate tensors computed on-the-fly for each specific patient.
  - Quantization: Quantized to 8-bit integers (INT8, range -128 to 127).
  - Purpose: Slashes peak activation RAM footprint and enables SIMD 8-bit integer vector addition instructions.

### 5. Preserving Numerical Scales (Dynamic Range Restoration)
- Quantization does not throw away magnitude; it isolates magnitude into two single scalar values:
  - Weight Scale (Absmean): gamma = (1 / N) * sum(|W_i|)
    W_approx = gamma * W_quant
  - Activation Scale (Per-Token Absmax): beta = max(|X|)
    X_approx = (beta / 127) * X_quant
- Full Layer Calculation:
  Y = X * W is approximated by: [ (beta * gamma) / 127 ] * (X_quant * W_quant)
- Execution Reality: The massive matrix product (X_quant * W_quant) runs as ultra-fast integer additions. The outer scalar [ (beta * gamma) / 127 ] is multiplied just once per layer to restore the correct physical magnitude.

---

## PILLAR III: THE TRAINING PARADOX & THE STE ENGINE

### 6. The Non-Differentiability Paradox (Why naive quantization fails)
- The Problem: Rounding and clipping to {-1, 0, +1} are step functions.
- The Mathematical Conflict: The true derivative of a step function is zero everywhere (and undefined at steps).
- Consequence: In standard backpropagation, the gradient of the loss with respect to weights becomes zero (grad_W = 0). Gradients vanish, the optimizer cannot update parameters, and the model cannot learn.

### 7. The Straight-Through Estimator (STE) Solution
- The Solution: During the backward pass, STE mathematically bypasses the non-differentiable step function by treating the gradient as an identity:
  d(W_quant) / dW is treated as approximately 1.0 (within clipping boundaries).
- Consequence: Gradients flow straight back to the underlying high-precision weights without getting blocked by the quantization operator.

### 8. The Dual-Weight System During Training
- During training, every weight exists in two forms simultaneously:
  - Latent Weight (W): High-precision (FP32), e.g., W = +0.63.
  - Forward Weight (W_quant): Quantized ternary, e.g., W_quant = +1.
- Optimizer Mechanics:
  - The forward pass uses W_quant to compute predictions and loss.
  - The backward pass computes gradients via STE.
  - The AdamW optimizer updates the latent high-precision weight W.
  - Over successive mini-batches, small gradient updates accumulate on latent W until it crosses the threshold and switches its ternary state.

### 9. Complete End-to-End Training Loop
1. Start with high-precision latent weights W (FP32).
2. Calculate Absmean scale: gamma = Mean(|W|).
3. Discretize weights to ternary: W_quant in {-1, 0, +1}.
4. Execute forward pass using integer additions on INT8 activations.
5. Compute task loss and distillation loss against the ClinicalBERT teacher.
6. Run STE backward pass, letting gradients bypass the rounding operator.
7. Update high-precision latent weights W using AdamW.
8. Repeat until convergence.
9. Discard the latent FP32 weights and export only the ternary W_quant (~700 KB) for deployment.
