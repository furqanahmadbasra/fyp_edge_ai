import os
import sys
import torch
import time

# Add code directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from audio_architecture_mutation_3.transformer_alone_classifier import (
        AudioTransformerAloneClassifier,
    )
except ImportError:
    from transformer_alone_classifier import AudioTransformerAloneClassifier


def run_cpu_benchmark():
    print("Starting CPU batch-1 latency benchmark for Audio Transformer Architecture (Mutation 3)...")

    # Force CPU
    device = torch.device("cpu")

    model = AudioTransformerAloneClassifier(
        num_classes=4,
        embedding_dim=256,
        input_samples=80000,
        sample_rate=16000,
        patch_size=80,
        patch_stride=80,
        num_layers=3,
        nhead=4,
        dim_feedforward=512,
        encoder_dropout=0.1,
        classifier_dropout=0.3,
    ).to(device)
    model.eval()

    # Batch size 1, 5-second audio chunk
    waveform = torch.randn(1, 1, 80000, device=device, dtype=torch.float32)
    valid_samples = torch.tensor([80000], device=device, dtype=torch.long)

    # Warmup
    print("Warming up (5 runs)...")
    with torch.no_grad():
        for _ in range(5):
            _ = model(waveform, valid_samples)

    # Benchmark
    print("Measuring latency (50 iterations)...")
    latencies = []
    with torch.no_grad():
        for _ in range(50):
            start_time = time.perf_counter()
            _ = model(waveform, valid_samples)
            latencies.append((time.perf_counter() - start_time) * 1000)

    avg_latency = sum(latencies) / len(latencies)
    print(f"Average CPU Latency (Batch=1): {avg_latency:.2f} ms")


if __name__ == "__main__":
    run_cpu_benchmark()
