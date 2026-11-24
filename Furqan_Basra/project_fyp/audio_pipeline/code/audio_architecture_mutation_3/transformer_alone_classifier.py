import torch
import torch.nn as nn

try:
    from audio_architecture_mutation_3.transformer_alone_encoder import (
        AudioTransformerAloneEncoder,
    )
except ImportError:
    try:
        from .transformer_alone_encoder import AudioTransformerAloneEncoder
    except ImportError:
        from transformer_alone_encoder import AudioTransformerAloneEncoder


class AudioTransformerAloneClassifier(nn.Module):
    """
    Audio classification architecture using only a 1D Transformer directly on
    audio data chunks, completely bypassing SincNet, CNNs, and Mamba.
    """

    def __init__(
        self,
        num_classes: int = 4,
        embedding_dim: int = 256,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        patch_size: int = 80,
        patch_stride: int = 80,
        num_layers: int = 3,
        nhead: int = 4,
        dim_feedforward: int = 512,
        encoder_dropout: float = 0.1,
        classifier_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = AudioTransformerAloneEncoder(
            input_samples=input_samples,
            sample_rate=sample_rate,
            patch_size=patch_size,
            patch_stride=patch_stride,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=encoder_dropout,
        )
        self.dropout = nn.Dropout(classifier_dropout)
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
