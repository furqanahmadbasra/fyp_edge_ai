import torch
import torch.nn as nn
from audio.audio_encoder import AudioEncoder

class AudioClassifier(nn.Module):
    def __init__(self, num_classes: int = 4, num_mamba_blocks: int = 4,
                 mimo_rank: int = 1, embedding_dim: int = 256,
                 input_samples: int = 80000, sample_rate: int = 16000,
                 sinc_filters: int = 80, sinc_kernel_size: int = 251,
                 sinc_stride: int = 10, use_abs: bool = True,
                 cnn_channels: tuple[int, int, int] = (96, 128, 192),
                 cnn_kernel_size: int = 5, cnn_stride: int = 2,
                 cnn_padding: int = 2, d_state: int = 16, expand: int = 2,
                 headdim: int = 64, rope_fraction: float = 0.5,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = AudioEncoder(
            input_samples=input_samples,
            sample_rate=sample_rate,
            sinc_filters=sinc_filters,
            sinc_kernel_size=sinc_kernel_size,
            sinc_stride=sinc_stride,
            use_abs=use_abs,
            cnn_channels=cnn_channels,
            cnn_kernel_size=cnn_kernel_size,
            cnn_stride=cnn_stride,
            cnn_padding=cnn_padding,
            embedding_dim=embedding_dim,
            num_mamba_blocks=num_mamba_blocks,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            mimo_rank=mimo_rank,
            rope_fraction=rope_fraction,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, waveform: torch.Tensor,
                valid_samples: torch.Tensor | None = None,
                return_shapes: bool = False):
        if return_shapes:
            embedding, shapes = self.encoder(waveform, valid_samples, return_shapes=True)
            embedding = self.dropout(embedding)
            logits = self.classifier(embedding)
            shapes["logits"] = tuple(logits.shape)
            return logits, embedding, shapes
        embedding = self.encoder(waveform, valid_samples)
        embedding = self.dropout(embedding)
        return self.classifier(embedding), embedding
