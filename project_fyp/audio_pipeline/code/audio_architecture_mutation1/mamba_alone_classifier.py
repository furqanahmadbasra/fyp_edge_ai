import torch
import torch.nn as nn

try:
    from audio_architecture_mutation1.mamba_alone_encoder import AudioMambaAloneEncoder
except ImportError:
    try:
        from .mamba_alone_encoder import AudioMambaAloneEncoder
    except ImportError:
        from mamba_alone_encoder import AudioMambaAloneEncoder


class AudioMambaAloneClassifier(nn.Module):
    """
    Audio classification architecture using Mamba-3 alone directly on
    preprocessed raw audio chunks, bypassing SincNet and CNN layers.
    """

    def __init__(
        self,
        num_classes: int = 4,
        num_mamba_blocks: int = 4,
        mimo_rank: int = 1,
        embedding_dim: int = 256,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        patch_size: int = 80,
        patch_stride: int = 80,
        d_state: int = 16,
        expand: int = 2,
        headdim: int = 64,
        rope_fraction: float = 0.5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = AudioMambaAloneEncoder(
            input_samples=input_samples,
            sample_rate=sample_rate,
            patch_size=patch_size,
            patch_stride=patch_stride,
            embedding_dim=embedding_dim,
            num_mamba_blocks=num_mamba_blocks,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            mimo_rank=mimo_rank,
            rope_fraction=rope_fraction,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(
        self,
        waveform: torch.Tensor,
        valid_samples: torch.Tensor | None = None,
        return_shapes: bool = False,
    ):
        if return_shapes:
            embedding, shapes = self.encoder(waveform, valid_samples, return_shapes=True)
            embedding = self.dropout(embedding)
            logits = self.classifier(embedding)
            shapes["logits"] = tuple(logits.shape)
            return logits, embedding, shapes

        embedding = self.encoder(waveform, valid_samples)
        embedding = self.dropout(embedding)
        return self.classifier(embedding), embedding
