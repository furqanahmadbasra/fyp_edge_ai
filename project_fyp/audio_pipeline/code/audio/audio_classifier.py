import torch
import torch.nn as nn
from audio.audio_encoder import AudioEncoder

class AudioClassifier(nn.Module):
    def __init__(self, num_classes: int = 4, num_mamba_blocks: int = 4,
                 mimo_rank: int = 4) -> None:
        super().__init__()
        self.encoder = AudioEncoder(num_mamba_blocks=num_mamba_blocks,
                                    mimo_rank=mimo_rank)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, waveform: torch.Tensor,
                valid_samples: torch.Tensor | None = None,
                return_shapes: bool = False):
        if return_shapes:
            embedding, shapes = self.encoder(waveform, valid_samples, return_shapes=True)
            logits = self.classifier(embedding)
            shapes["logits"] = tuple(logits.shape)
            return logits, embedding, shapes
        embedding = self.encoder(waveform, valid_samples)
        return self.classifier(embedding), embedding
