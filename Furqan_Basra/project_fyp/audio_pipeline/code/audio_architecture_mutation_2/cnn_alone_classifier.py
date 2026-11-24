import torch
import torch.nn as nn

try:
    from audio_architecture_mutation_2.cnn_alone_encoder import AudioCNNAloneEncoder
except ImportError:
    try:
        from .cnn_alone_encoder import AudioCNNAloneEncoder
    except ImportError:
        from cnn_alone_encoder import AudioCNNAloneEncoder


class AudioCNNAloneClassifier(nn.Module):
    """
    Audio classification architecture using only 1D Convolutional Neural Networks
    directly on raw audio data chunks, bypassing SincNet and Mamba.
    """

    def __init__(
        self,
        num_classes: int = 4,
        embedding_dim: int = 256,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        stem_channels: int = 64,
        stem_kernel_size: int = 11,
        stem_stride: int = 5,
        stage_channels: tuple[int, ...] = (96, 128, 192, 256, 256),
        stage_strides: tuple[int, ...] = (2, 2, 2, 2, 2),
        num_refinement_blocks: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = AudioCNNAloneEncoder(
            input_samples=input_samples,
            sample_rate=sample_rate,
            stem_channels=stem_channels,
            stem_kernel_size=stem_kernel_size,
            stem_stride=stem_stride,
            stage_channels=stage_channels,
            stage_strides=stage_strides,
            num_refinement_blocks=num_refinement_blocks,
            embedding_dim=embedding_dim,
            kernel_size=kernel_size,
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
