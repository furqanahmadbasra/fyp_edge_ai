import os
import sys
import torch
import torch.nn as nn

# Add code directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from audio.audio_classifier import AudioClassifier

def cuda_smoke_test() -> None:
    """Run once to verify the environment, MIMO kernel, forward, and backward."""
    if not torch.cuda.is_available():
        print("Warning: CUDA is not available. This test requires CUDA to run the Mamba-3 MIMO kernels.")
        print("Skipping execution, but module structure is validated.")
        return

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    print(f"GPU: {props.name}")
    print(f"CUDA capability: {capability[0]}.{capability[1]}")
    print(f"VRAM: {props.total_memory / (1024 ** 3):.2f} GiB")

    # Keep the first test small. Compilation of MIMO kernels may take time on first use.
    batch_size = 2
    waveform = torch.randn(batch_size, 1, 80000, device=device, dtype=torch.float32)
    valid_samples = torch.tensor([80000, 59200], device=device, dtype=torch.long)
    labels = torch.tensor([0, 1], device=device, dtype=torch.long)

    model = AudioClassifier(num_classes=4, num_mamba_blocks=4, mimo_rank=4)
    model = model.to(device=device, dtype=torch.float32)
    model.train()

    torch.cuda.reset_peak_memory_stats(device)
    logits, embedding, shapes = model(waveform, valid_samples, return_shapes=True)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    torch.cuda.synchronize(device)

    assert logits.shape == (batch_size, 4), logits.shape
    assert embedding.shape == (batch_size, 256), embedding.shape
    assert torch.isfinite(logits).all(), "Non-finite logits found."
    assert torch.isfinite(loss), "Non-finite loss found."

    print("\nTensor shapes:")
    for name, shape in shapes.items():
        print(f"  {name:>12}: {shape}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nParameters: {n_params:,}")
    print(f"Smoke-test loss: {loss.item():.6f}")
    print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated(device) / (1024 ** 3):.2f} GiB")
    print("MIMO forward/backward smoke test passed.")

if __name__ == "__main__":
    print("Running Task 3 Smoke Test...")
    cuda_smoke_test()
