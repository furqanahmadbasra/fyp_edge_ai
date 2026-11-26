import torch
import torch.nn as nn
from audio.audio_encoder import AudioEncoder

class AudioClassifier(nn.Module):
    """
    Complete Respiratory Disease Classifier.
    - SincNet [80, 2200] Hz + MaskedGlobalChunkNorm + BatchNorm1d DualScale CNN + Mamba-3
    - MaskedMean + Top-K Pooling
    - Disease Classifier Head (Healthy, COPD, Pneumonia)
    - Masked Auxiliary Concept Head (has_crackle, has_wheeze)
    """

    def __init__(
        self,
        num_classes: int = 3,
        num_mamba_blocks: int = 4,
        mimo_rank: int = 1,
        embedding_dim: int = 256,
        input_samples: int = 80000,
        sample_rate: int = 16000,
        sinc_filters: int = 80,
        sinc_kernel_size: int = 251,
        sinc_stride: int = 10,
        sinc_min_low_hz: float = 80.0,
        sinc_min_band_hz: float = 20.0,
        sinc_max_high_hz: float | None = 2200.0,
        use_abs: bool = True,
        fast_channels: tuple[int, int, int] = (48, 64, 96),
        slow_channels: tuple[int, int, int] = (48, 64, 96),
        fused_channels: int = 192,
        d_state: int = 16,
        expand: int = 2,
        headdim: int = 64,
        rope_fraction: float = 0.5,
        mamba_dropout: float = 0.1,
        pooling_method: str = "mean_topk",
        pooling_top_k: int = 32,
        pooling_mean_weight: float = 0.7,
        pooling_topk_weight: float = 0.3,
        attn_hidden: int = 64,
        dropout: float = 0.2,
        # Backward compatibility parameters
        cnn_channels: tuple[int, int, int] | None = None,
        cnn_kernel_size: int = 5,
        cnn_stride: int = 2,
        cnn_padding: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = AudioEncoder(
            input_samples=input_samples,
            sample_rate=sample_rate,
            sinc_filters=sinc_filters,
            sinc_kernel_size=sinc_kernel_size,
            sinc_stride=sinc_stride,
            sinc_min_low_hz=sinc_min_low_hz,
            sinc_min_band_hz=sinc_min_band_hz,
            sinc_max_high_hz=sinc_max_high_hz,
            use_abs=use_abs,
            fast_channels=fast_channels,
            slow_channels=slow_channels,
            fused_channels=fused_channels,
            embedding_dim=embedding_dim,
            num_mamba_blocks=num_mamba_blocks,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            mimo_rank=mimo_rank,
            rope_fraction=rope_fraction,
            mamba_dropout=mamba_dropout,
            pooling_method=pooling_method,
            pooling_top_k=pooling_top_k,
            pooling_mean_weight=pooling_mean_weight,
            pooling_topk_weight=pooling_topk_weight,
            attn_hidden=attn_hidden,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        # Auxiliary binary concept head: [crackle, wheeze]
        self.concept_head = nn.Linear(embedding_dim, 2)

    def forward(
        self,
        waveform: torch.Tensor,
        valid_samples: torch.Tensor | None = None,
        return_shapes: bool = False,
        return_attention: bool = False,
        return_concepts: bool = False,
    ):
        if return_shapes:
            embedding, shapes = self.encoder(waveform, valid_samples, return_shapes=True)
            emb_drop = self.dropout(embedding)
            logits = self.classifier(emb_drop)
            shapes["logits"] = tuple(logits.shape)
            return logits, embedding, shapes

        if return_attention:
            embedding, attn_weights = self.encoder(waveform, valid_samples, return_attention=True)
            emb_drop = self.dropout(embedding)
            logits = self.classifier(emb_drop)
            if return_concepts:
                concept_logits = self.concept_head(emb_drop)
                return logits, embedding, attn_weights, concept_logits
            return logits, embedding, attn_weights

        embedding = self.encoder(waveform, valid_samples)
        emb_drop = self.dropout(embedding)
        logits = self.classifier(emb_drop)
        if return_concepts:
            concept_logits = self.concept_head(emb_drop)
            return logits, embedding, concept_logits
        return logits, embedding
