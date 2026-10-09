import os
import sys
import torch
import time

# Add code directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from audio.audio_classifier import AudioClassifier

def run_cpu_benchmark():
    print("Starting CPU batch-1 latency benchmark...")
    
    # Force CPU
    device = torch.device("cpu")
    
    try:
        model = AudioClassifier(num_classes=4, num_mamba_blocks=4, mimo_rank=4).to(device)
        model.eval()
        
        # Batch size 1, 5-second audio chunk
        waveform = torch.randn(1, 1, 80000, device=device, dtype=torch.float32)
        valid_samples = torch.tensor([80000], device=device, dtype=torch.long)
        
        # Warmup
        print("Warming up...")
        with torch.no_grad():
            for _ in range(5):
                _ = model(waveform, valid_samples)
                
        # Benchmark
        print("Measuring latency (100 iterations)...")
        latencies = []
        with torch.no_grad():
            for _ in range(100):
                start_time = time.time()
                _ = model(waveform, valid_samples)
                latencies.append((time.time() - start_time) * 1000) # in ms
                
        avg_latency = sum(latencies) / len(latencies)
        print(f"Average CPU Latency (Batch=1): {avg_latency:.2f} ms")
        
    except Exception as e:
        print(f"CPU Benchmark failed. Note: The official Mamba-3 MIMO kernels may require CUDA to execute.\nError: {e}")

if __name__ == "__main__":
    run_cpu_benchmark()
