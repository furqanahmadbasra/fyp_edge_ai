import torch

from ternary_diagnostic.models import AudioEncoder, ImageEncoder, TextEncoder
from ternary_diagnostic.models.audio import SincConv1d


def test_sinc_filters_are_band_pass_and_within_nyquist():
    sinc = SincConv1d(16, 51, 16000, stride=10)
    cutoffs = sinc.cutoffs_hz()
    assert cutoffs.shape == (16, 2)
    assert (cutoffs[:, 0] >= 0).all() and (cutoffs[:, 1] <= 8000).all() and (cutoffs[:, 1] > cutoffs[:, 0]).all()
    assert sinc(torch.randn(2, 1, 1000)).shape == (2, 16, 100)


def test_audio_encoder_shapes_and_token_count(cfg):
    encoder = AudioEncoder(cfg.audio, cfg.quant)
    waveform = torch.randn(2, cfg.audio.window_samples) * 0.1
    tokens = encoder.tokens(waveform)
    assert tokens.shape == (2, encoder.num_tokens(cfg.audio.window_samples), cfg.audio.d_model)
    assert encoder(waveform).shape == (2, cfg.audio.embed_dim)


def test_default_audio_window_gives_1000_tokens():
    from ternary_diagnostic.config import AudioConfig

    cfg = AudioConfig()
    assert cfg.window_samples == 80_000
    assert AudioEncoder(cfg).num_tokens(cfg.window_samples) == 1000


def test_image_encoder_shape(cfg):
    encoder = ImageEncoder(cfg.image, cfg.quant)
    images = torch.randn(3, cfg.image.in_channels, cfg.image.image_size, cfg.image.image_size)
    assert encoder(images).shape == (3, cfg.image.embed_dim)


def test_text_encoder_ignores_padding_and_order(cfg):
    encoder = TextEncoder(cfg.text, cfg.quant).eval()
    ids = torch.tensor([[3, 7, 12, 0, 0]])
    mask = ids != 0
    out = encoder(ids, mask)
    longer = encoder(torch.tensor([[3, 7, 12, 0, 0, 0, 0]]), torch.tensor([[1, 1, 1, 0, 0, 0, 0]]).bool())
    shuffled = encoder(torch.tensor([[12, 3, 7, 0, 0]]), mask)
    assert torch.allclose(out, longer, atol=1e-5)
    assert torch.allclose(out, shuffled, atol=1e-5)  # no positional embeddings: the record is a set


def test_text_encoder_handles_empty_records_and_hidden_states(cfg):
    encoder = TextEncoder(cfg.text, cfg.quant).eval()
    ids = torch.tensor([[5, 9], [0, 0]])
    z, hidden = encoder(ids, ids != 0, return_hidden=True)
    assert torch.isfinite(z).all()
    assert len(hidden) == cfg.text.depth and hidden[0].shape == (2, cfg.text.dim)
