import pytest
import torch

from ternary_diagnostic.constants import MODALITIES
from ternary_diagnostic.evaluation import ALL_SUBSETS, availability_mask
from ternary_diagnostic.models import MultimodalBatch, TernaryDiagnostic
from ternary_diagnostic.models.fusion import (
    AvailabilityAwareFusion,
    TemperatureScaler,
    availability_weights,
    detect_conflict,
    fit_temperature,
)


def _batch(cfg, available: torch.Tensor) -> MultimodalBatch:
    b = available.shape[0]
    return MultimodalBatch(
        available=available, quality=torch.rand(b, 3, cfg.fusion.quality_features),
        waveform=torch.randn(b, cfg.audio.window_samples) * 0.1,
        image=torch.randn(b, 1, cfg.image.image_size, cfg.image.image_size),
        ids=torch.randint(1, 32, (b, 6)), mask=torch.ones(b, 6, dtype=torch.bool), labels=torch.zeros(b).long(),
    )


def test_weights_are_a_softmax_over_available_modalities_only():
    scores = torch.tensor([[2.0, 5.0, -1.0], [0.3, 0.1, 0.2], [1.0, 1.0, 1.0]], requires_grad=True)
    available = torch.tensor([[1, 0, 1], [0, 0, 0], [1, 1, 1]]).bool()
    weights = availability_weights(scores, available)
    expected = torch.softmax(torch.tensor([2.0, -1.0]), 0)
    assert torch.allclose(weights[0], torch.stack([expected[0], torch.tensor(0.0), expected[1]]))
    assert torch.equal(weights[1], torch.zeros(3))
    assert torch.allclose(weights[2], torch.full((3,), 1 / 3))
    weights.sum().backward()
    assert torch.isfinite(scores.grad).all()


def test_fusion_is_invariant_to_the_order_of_the_set():
    fusion = AvailabilityAwareFusion(beta=0.3)
    e, r = torch.randn(4, 3, 8), torch.randn(4, 3)
    available = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 0, 0]]).bool()
    perm = torch.tensor([2, 0, 1])
    fused, _ = fusion(e, r, available)
    permuted, _ = fusion(e[:, perm], r[:, perm], available[:, perm])
    assert torch.allclose(fused, permuted, atol=1e-6)
    logits = torch.randn(4, 3, 4)
    shared = torch.randn(4, 4)
    _, weights = fusion(e, r, available)
    final = fusion.combine(shared, logits, weights)
    assert torch.allclose(final, 0.3 * shared + 0.7 * (weights.unsqueeze(-1) * logits).sum(1))


def test_conflict_needs_two_confident_disagreeing_branches():
    probs = torch.tensor([
        [[0.9, 0.05, 0.03, 0.02], [0.05, 0.9, 0.03, 0.02], [0.25, 0.25, 0.25, 0.25]],   # conflict
        [[0.9, 0.05, 0.03, 0.02], [0.8, 0.1, 0.05, 0.05], [0.25, 0.25, 0.25, 0.25]],    # agree
        [[0.9, 0.05, 0.03, 0.02], [0.3, 0.6, 0.05, 0.05], [0.25, 0.25, 0.25, 0.25]],    # one not confident
        [[0.9, 0.05, 0.03, 0.02], [0.05, 0.9, 0.03, 0.02], [0.25, 0.25, 0.25, 0.25]],   # second missing
    ])
    available = torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 0, 1]]).bool()
    assert detect_conflict(probs, available, 0.7).tolist() == [True, False, False, False]


def test_temperature_fit_recovers_overconfidence():
    torch.manual_seed(0)
    true_logits = torch.randn(4000, 4) * 1.5
    labels = torch.distributions.Categorical(logits=true_logits).sample()
    assert fit_temperature(true_logits * 3.0, labels) == pytest.approx(3.0, rel=0.15)
    scaler = TemperatureScaler(3)
    scaler.set_temperature(1, 2.0)
    assert torch.allclose(scaler(torch.ones(1, 3, 4))[0, 1], torch.full((4,), 0.5))


@pytest.mark.parametrize("subset", ALL_SUBSETS, ids=["+".join(s) for s in ALL_SUBSETS])
def test_system_accepts_every_input_combination(cfg, subset):
    system = TernaryDiagnostic(cfg).eval()
    available = availability_mask(subset, 2)
    with torch.no_grad():
        out = system(_batch(cfg, available))
    assert out.logits.shape == (2, 4) and torch.isfinite(out.logits).all()
    assert torch.allclose(out.probs.sum(-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(out.weights.sum(-1), torch.ones(2), atol=1e-5)
    assert (out.weights[~available] == 0).all()


def test_missing_inputs_do_not_influence_the_output(cfg):
    system = TernaryDiagnostic(cfg).eval()
    available = torch.tensor([[1, 0, 1]]).bool()
    batch = _batch(cfg, available)
    other = _batch(cfg, available)
    other.waveform, other.ids, other.mask, other.quality = batch.waveform, batch.ids, batch.mask, batch.quality.clone()
    other.quality[:, 1] = 99.0
    with torch.no_grad():
        assert torch.allclose(system(batch).logits, system(other).logits, atol=1e-6)


def test_encoders_run_only_on_available_rows(cfg):
    system = TernaryDiagnostic(cfg).eval()
    calls = []
    system.branches["image"].encoder.register_forward_hook(lambda m, i, o: calls.append(i[0].shape[0]))
    with torch.no_grad():
        system(_batch(cfg, torch.tensor([[1, 1, 0], [1, 0, 0], [0, 1, 1]]).bool()))
    assert calls == [2]


def test_modality_forward_outputs(cfg):
    system = TernaryDiagnostic(cfg)
    out = system.modality_forward("text", {"ids": torch.randint(1, 32, (3, 5)), "mask": torch.ones(3, 5).bool()})
    assert set(out) >= {"embedding", "logits", "shared_embedding", "shared_logits", "prototype_logits"}
    assert out["prototype_logits"].shape == (3, 4)
    assert tuple(MODALITIES) == ("audio", "image", "text")
