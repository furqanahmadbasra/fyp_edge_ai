import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim

# Add code directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from audio.sincnet import SincNetFrontEnd
from audio.cnn_blocks import ResidualCNNEncoder

def test_front_end_shapes():
    print("Testing Front-End Shapes...")
    
    batch_size = 2
    x = torch.randn(batch_size, 1, 80000)
    print(f"Input: {x.shape}")
    
    sincnet = SincNetFrontEnd(out_channels=80, kernel_size=251, stride=10, sample_rate=16000)
    cnn_encoder = ResidualCNNEncoder(in_channels=80, channels=[96, 128, 192], kernel_size=5, stride=2, padding=2)
    
    # Run through SincNet
    out_sinc = sincnet(x)
    print(f"After SincNet: {out_sinc.shape}")
    assert out_sinc.shape == (batch_size, 80, 7975), f"SincNet shape mismatch: {out_sinc.shape}"
    
    # Run through CNN
    out_cnn = cnn_encoder(out_sinc)
    print(f"After CNN & Projection: {out_cnn.shape}")
    assert out_cnn.shape == (batch_size, 997, 256), f"CNN shape mismatch: {out_cnn.shape}"
    
    assert not torch.isnan(out_cnn).any(), "Found NaN in output"
    assert not torch.isinf(out_cnn).any(), "Found Infinity in output"
    
    print("✓ All shape tests passed!\n")

def test_tiny_overfit():
    print("Running Tiny Overfit Test (Gradient verification)...")
    
    torch.manual_seed(42)
    
    # Mock data: 4 items in batch, length 80,000
    batch_size = 4
    x = torch.randn(batch_size, 1, 80000)
    labels = torch.tensor([0, 1, 2, 3]) # Mock labels for 4 classes
    
    # Combine SincNet + CNN + Simple Mean + Classifier for testing
    class FrontEndTestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.sincnet = SincNetFrontEnd(out_channels=80, kernel_size=251, stride=10, sample_rate=16000)
            self.cnn_encoder = ResidualCNNEncoder(in_channels=80, channels=[96, 128, 192], kernel_size=5, stride=2, padding=2)
            self.classifier = nn.Linear(256, 4)
            
        def forward(self, x):
            x = self.sincnet(x)
            x = self.cnn_encoder(x)
            # Temporary mean pooling over time dimension (dim 1 since shape is [B, T, C])
            x = x.mean(dim=1)
            x = self.classifier(x)
            return x

    model = FrontEndTestModel()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # Get initial cutoff params
    sinc_layer = model.sincnet.sinc_conv
    initial_p_low = sinc_layer.p_low.clone().detach()
    
    initial_loss = None
    for epoch in range(10):
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        
        if epoch == 0:
            initial_loss = loss.item()
            print(f"Initial Loss: {initial_loss:.4f}")
            
            # Verify gradients exist
            assert sinc_layer.p_low.grad is not None, "No gradients for SincNet cutoff frequencies!"
            assert model.cnn_encoder.cnn_blocks[0].main_path[0].weight.grad is not None, "No gradients for CNN!"
            print("✓ Gradients successfully flowed backward")
            
    final_loss = loss.item()
    print(f"Final Loss after 10 epochs: {final_loss:.4f}")
    
    assert final_loss < initial_loss, "Model failed to reduce loss (failed to learn)"
    print("✓ Model successfully learned on tiny dataset (Loss reduced)")
    
    # Verify SincNet parameters actually changed
    assert not torch.allclose(sinc_layer.p_low, initial_p_low), "SincNet filter boundaries did not update during training!"
    print("✓ SincNet learnable filters updated during training")
    
    print("\nAll Task 2 tests passed!")

if __name__ == "__main__":
    test_front_end_shapes()
    test_tiny_overfit()
