# Mamba-3 MIMO Boilerplate for the Lung-Audio FYP

This folder contains a starter implementation for the **FP32 SincNet → 1D-CNN → official Mamba-3 MIMO** pipeline. It is a smoke-test scaffold, not yet the complete data-training application.

## Files

- `audio_mamba3_mimo_boilerplate.py`: SincNet, residual CNN, 4-block official Mamba-3 MIMO stack, masked mean pooling, 4-class head, and CUDA forward/backward smoke test.
- `requirements_mamba3_mimo.txt`: Python package starting point.

## Target model contract

- Processed input waveform: `[batch, 1, 80000]`
- Sample rate: 16 kHz; each chunk is 5 seconds
- `valid_samples`: number of real, non-padding samples per chunk
- Encoder output: `[batch, 256]`
- Classification logits: `[batch, 4]`
- Current precision: FP32; no INT8, BF16, W1.58A8, QAT, or PTQ
- Mamba mode: `is_mimo=True`, `mimo_rank=4`
- For the FP32 MIMO path, this starter uses `chunk_size=8`, matching the current official README guidance of `32 / mimo_rank` for non-BF16 inputs.

## Hardware note: RTX 4060

The RTX 4060 has CUDA compute capability 8.9. PyTorch will use the GPU when the model and input tensors are placed on `cuda`. You do not select individual CUDA cores manually. Start with batch size 2 for the smoke test; only increase batch size after measuring VRAM use.

## Recommended environment

Use **Linux or Ubuntu under WSL2** for the first attempt. The Mamba repository's current installation documentation lists Linux as its supported environment, and Mamba-3 MIMO depends on the TileLang kernel path. TileLang has separate platform/toolchain requirements, so native Windows should be treated as a possible compatibility/build risk rather than assumed to work.

Have a recent NVIDIA driver installed and verify the GPU first:

```bash
nvidia-smi
```

Create and activate a clean Python environment. Python 3.11 is a reasonable starting point:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install a CUDA-enabled PyTorch build. This example uses the official CUDA 12.8 wheel index; if the current PyTorch instructions recommend a different wheel for your environment, use the official selector instead.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Install TileLang and the current Mamba source tree. Mamba-3 is part of the latest source tree, so install from the official Git repository rather than relying on an older release package:

```bash
python -m pip install tilelang einops
python -m pip install --no-build-isolation git+https://github.com/state-spaces/mamba.git
```

If TileLang's first JIT compile complains about a missing CUDA compiler/toolchain, follow TileLang's official installation guide for your OS and CUDA version. A GPU driver alone is not the same thing as a CUDA compiler toolkit.

Optional packages for the wider project (dataset/loading/metrics/plots):

```bash
python -m pip install torchaudio soundfile pandas scikit-learn matplotlib pyyaml
```

After installing, do not blindly upgrade PyTorch or TileLang mid-project; version changes can affect compiled-kernel compatibility.

## Verify GPU and imports

Run this in the same environment:

```bash
python -c "import torch; print('torch:', torch.__version__); print('torch CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not found'); import tilelang; print('tilelang:', tilelang.__version__); from mamba_ssm import Mamba3; print('Mamba3 import OK')"
```

CUDA availability must print `True`, and the GPU should identify as an RTX 4060. If `from mamba_ssm import Mamba3` fails or MIMO gives a TileLang import/kernel error, fix the environment before connecting this code to the dataset.

## Run the smoke test

Place both files in the same project directory, then run:

```bash
python audio_mamba3_mimo_boilerplate.py
```

The test:

1. checks CUDA is available;
2. prints GPU name, capability, and VRAM;
3. creates a small fake batch with shape `[2, 1, 80000]`;
4. runs the SincNet, CNN, MIMO Mamba-3, pooling, and classifier;
5. calculates a loss and runs backpropagation;
6. prints tensor shapes, parameter count, loss, and peak GPU memory.

The first execution can take extra time because TileLang may JIT-compile the MIMO kernels. A successful import alone does not prove that the MIMO forward and backward kernels are usable; the smoke test checks both.

Expected shapes:

```text
input       [2, 1, 80000]
sinc        [2, 80, 7975]
cnn1        [2, 96, 3988]
cnn2        [2, 128, 1994]
cnn3        [2, 192, 997]
projection  [2, 997, 256]
mamba_1     [2, 997, 256]
mamba_2     [2, 997, 256]
mamba_3     [2, 997, 256]
mamba_4     [2, 997, 256]
embedding   [2, 256]
logits      [2, 4]
```

Shapes are expected from this starter configuration; the test must be run in the actual target environment to establish compatibility.

## How to connect your real data later

Your `Dataset` should return at least:

```python
{
    "waveform": float32_tensor_of_shape_1_by_80000,
    "valid_samples": integer_real_sample_count,
    "label": integer_from_0_to_3,
    "patient_id": patient_id,
    "recording_id": recording_id,
}
```

A training batch should be stacked into `[B, 1, 80000]`. Move all model inputs to the same CUDA device:

```python
waveform = batch["waveform"].to("cuda", dtype=torch.float32)
valid_samples = batch["valid_samples"].to("cuda")
labels = batch["label"].to("cuda", dtype=torch.long)
logits, embeddings = model(waveform, valid_samples)
loss = criterion(logits, labels)
```

Use patient-level splitting and report patient-level metrics, because chunk labels are inherited from patients. This boilerplate currently returns chunk embeddings and chunk logits; recording/patient aggregation is a separate next implementation step.

## Official code references

- Mamba-3 class and MIMO selection: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba3.py
- Official MIMO kernel path: https://github.com/state-spaces/mamba/tree/main/mamba_ssm/ops/tilelang/mamba3
- Mamba official README and Mamba-3 MIMO usage example: https://github.com/state-spaces/mamba/blob/main/README.md
- TileLang installation guide: https://github.com/tile-ai/tilelang/blob/main/docs/get_started/Installation.md
- PyTorch previous-version install commands: https://pytorch.org/get-started/previous-versions/
- NVIDIA RTX 4060 specifications / CUDA capability: https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/

## Important limitations

- This is starter code and has **not been executed on your RTX 4060** from this chat. Run the smoke test before using real audio.
- The SincConv layer is a compact project implementation for getting the pipeline wired up; compare its filter initialization/response against the reference SincNet implementation before using it for final experiments.
- The MIMO path can fail if the installed Mamba source and TileLang/compiler versions are incompatible. Preserve the complete error message if this happens.
- Do not start full-dataset training until the smoke test succeeds.
- Quantization is not implemented here.
