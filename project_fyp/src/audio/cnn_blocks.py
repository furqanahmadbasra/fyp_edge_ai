import torch
import torch.nn as nn

class ResidualBlock1D(nn.Module):
    """
    A reusable 1D Residual Convolutional Block.
    Performs local pattern extraction and compresses the sequence length.
    """
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=2, padding=2):
        super(ResidualBlock1D, self).__init__()
        
        # Main processing path
        self.main_path = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(negative_slope=0.1)
        )
        
        # Shortcut connection (needed because channels change and stride > 1)
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm1d(out_channels)
        )
        
        self.final_relu = nn.LeakyReLU(negative_slope=0.1)
        
    def forward(self, x):
        residual = self.shortcut(x)
        out = self.main_path(x)
        out = out + residual
        out = self.final_relu(out)
        return out


class ResidualCNNEncoder(nn.Module):
    """
    The full CNN pipeline that compresses the long time sequence and extracts short/local acoustic patterns.
    """
    def __init__(self, in_channels=80, channels=[96, 128, 192], kernel_size=5, stride=2, padding=2):
        super(ResidualCNNEncoder, self).__init__()
        
        blocks = []
        current_channels = in_channels
        
        # Build the 3 residual blocks dynamically
        for out_channels in channels:
            blocks.append(
                ResidualBlock1D(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding
                )
            )
            current_channels = out_channels
            
        self.cnn_blocks = nn.Sequential(*blocks)
        
        # Final projection to match Mamba-3's expected dimension (d_model = 256)
        # 192 -> 256
        self.projection = nn.Linear(channels[-1], 256)
        
    def forward(self, x):
        # Input: [B, 80, 7975]
        x = self.cnn_blocks(x)
        # Output after CNN: [B, 192, 997]
        
        # Prepare for sequence modeling (Mamba expects [B, Length, Channels])
        x = x.transpose(1, 2).contiguous()
        # Shape: [B, 997, 192]
        
        # Project to Mamba dimension
        x = self.projection(x)
        # Shape: [B, 997, 256]
        
        return x
