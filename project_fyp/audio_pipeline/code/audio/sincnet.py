import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

class SincConv1d(nn.Module):
    """
    Sinc-based 1D convolution layer.
    Extracts frequency information by learning strictly bounded band-pass filters.
    """
    def __init__(self, out_channels=80, kernel_size=251, stride=10, sample_rate=16000, min_freq=50.0, min_bandwidth=50.0):
        super(SincConv1d, self).__init__()
        
        self.out_channels = out_channels
        self.kernel_size = kernel_size if kernel_size % 2 != 0 else kernel_size + 1 # Ensure odd kernel size
        self.stride = stride
        self.sample_rate = sample_rate
        self.nyquist = sample_rate / 2.0
        self.min_freq_norm = min_freq / self.nyquist
        self.min_bandwidth_norm = min_bandwidth / self.nyquist
        
        # 1. Mel-spaced frequency initialization
        mel_min = hz_to_mel(min_freq)
        mel_max = hz_to_mel(self.nyquist - min_bandwidth)
        mel_points = np.linspace(mel_min, mel_max, self.out_channels + 1)
        hz_points = mel_to_hz(mel_points)
        
        f_low_init = hz_points[:-1] / self.nyquist
        f_band_init = (hz_points[1:] - hz_points[:-1]) / self.nyquist
        
        # 2. Learnable cutoff parameters (initialized with Mel bounds)
        # We store them as raw parameters to be optimized
        self.p_low = nn.Parameter(torch.FloatTensor(f_low_init).view(-1, 1))
        self.p_band = nn.Parameter(torch.FloatTensor(f_band_init).view(-1, 1))
        
        # 3. Hamming Window and time axis
        n = torch.arange(-(self.kernel_size - 1) / 2.0, (self.kernel_size - 1) / 2.0 + 1)
        window = 0.54 - 0.46 * torch.cos(2 * math.pi * (n + (self.kernel_size - 1) / 2.0) / (self.kernel_size - 1))
        
        self.register_buffer('window', window.view(1, -1))
        self.register_buffer('n', n.view(1, -1))

    def forward(self, x):
        # Enforce boundary constraints safely to prevent impossible filters
        # f_low > 0
        f_low = torch.clamp(torch.abs(self.p_low), min=self.min_freq_norm)
        # f_band > min_bandwidth
        f_band = torch.clamp(torch.abs(self.p_band), min=self.min_bandwidth_norm)
        # f_high <= Nyquist (normalized to 1.0)
        f_high = torch.clamp(f_low + f_band, max=0.99)
        
        # Convert back to bounded ranges
        f_low = f_high - f_band
        
        # Band-pass filter construction (Difference of low-passes)
        # Ideal digital low pass response is: 2 * f_c * sinc(2 * pi * f_c * n)
        # Where f_c is frequency in [0, 0.5] (Hz / sample_rate).
        # Since our f_high is in [0, 1] (Hz / Nyquist), f_c = f_high / 2
        # Therefore, substituting f_c gives: sin(pi * f_high * n) / (pi * n)
        
        n_safe = self.n.clone()
        n_safe[n_safe == 0] = 1e-8 # Prevent division by zero
        
        # Low-pass filter for f_high
        low_pass_high = torch.sin(math.pi * f_high * n_safe) / (math.pi * n_safe)
        
        # Low-pass filter for f_low
        low_pass_low = torch.sin(math.pi * f_low * n_safe) / (math.pi * n_safe)
        
        # Band-pass filter
        band_pass = low_pass_high - low_pass_low
        
        # Apply window to reduce artifacts at edges
        filters = band_pass * self.window
        
        # Shape output to match Conv1d weights: [out_channels, in_channels, kernel_size]
        filters = filters.view(self.out_channels, 1, self.kernel_size)
        
        # Convolution
        out = F.conv1d(x, filters, stride=self.stride, padding=0)
        return out


class SincNetFrontEnd(nn.Module):
    """
    Complete SincNet module including the post-filter absolute value and batch normalization.
    """
    def __init__(self, out_channels=80, kernel_size=251, stride=10, sample_rate=16000):
        super(SincNetFrontEnd, self).__init__()
        self.sinc_conv = SincConv1d(out_channels=out_channels, kernel_size=kernel_size, 
                                    stride=stride, sample_rate=sample_rate)
        self.bn = nn.BatchNorm1d(out_channels)
        
    def forward(self, x):
        # 1. Learnable Frequency Extraction
        x = self.sinc_conv(x)
        # 2. Magnitude / Absolute Value (ignore phase, focus on strength)
        x = torch.abs(x)
        # 3. Batch Normalization
        x = self.bn(x)
        return x
