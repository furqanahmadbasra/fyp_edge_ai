import pytest
import torch

from ternary_diagnostic.models.audio.ssm import (
    SelectiveScanMixer,
    SSDMixer,
    SSMLayer,
    segsum,
    selective_mix,
    selective_mix_reference,
    ssd_scan,
    ssd_scan_reference,
)


def _inputs(b=2, length=37, heads=3, p=4, n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, length, heads, p, generator=g, dtype=torch.float64)
    dt = torch.rand(b, length, heads, generator=g, dtype=torch.float64) * 0.5 + 0.05
    A = -torch.rand(heads, generator=g, dtype=torch.float64) * 2 - 0.1
    B = torch.randn(b, length, heads, n, generator=g, dtype=torch.float64)
    C = torch.randn(b, length, heads, n, generator=g, dtype=torch.float64)
    lam = torch.rand(b, length, heads, generator=g, dtype=torch.float64)
    omega = torch.rand(heads, n // 2, generator=g, dtype=torch.float64)
    return x, dt, A, B, C, lam, omega


def test_segsum_definition():
    x = torch.tensor([1.0, 2.0, 3.0])
    out = segsum(x)
    assert out[2, 0] == 5.0 and out[2, 2] == 0.0 and out[1, 0] == 2.0
    assert torch.isinf(out[0, 1])


@pytest.mark.parametrize("chunk", [1, 5, 8, 37, 64])
def test_chunked_scan_matches_recurrence(chunk):
    x, dt, A, B, C, _, _ = _inputs()
    y, _ = ssd_scan(x, dt * A, B, C, chunk)
    assert torch.allclose(y, ssd_scan_reference(x, dt * A, B, C), atol=1e-9)


def test_final_state_continues_the_scan():
    x, dt, A, B, C, _, _ = _inputs(length=24)
    full, _ = ssd_scan(x, dt * A, B, C, 8)
    first, state = ssd_scan(x[:, :10], (dt * A)[:, :10], B[:, :10], C[:, :10], 4)
    second, _ = ssd_scan(x[:, 10:], (dt * A)[:, 10:], B[:, 10:], C[:, 10:], 4, initial_state=state)
    assert torch.allclose(torch.cat([first, second], dim=1), full, atol=1e-9)


@pytest.mark.parametrize("trapezoid,rotary", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("chunk", [4, 16])
def test_mamba3_mixing_matches_explicit_recurrence(trapezoid, rotary, chunk):
    x, dt, A, B, C, lam, omega = _inputs()
    lam = lam if trapezoid else None
    omega = omega if rotary else None
    fast = selective_mix(x, dt, A, B, C, lam, omega, chunk)
    assert torch.allclose(fast, selective_mix_reference(x, dt, A, B, C, lam, omega), atol=1e-8)


@pytest.mark.parametrize("variant", ["mamba2", "mamba3"])
def test_ssd_mixer_is_causal(variant):
    mixer = SSDMixer(16, d_state=4, expand=2, head_dim=8, d_conv=4, chunk_size=8, variant=variant).double()
    u = torch.randn(1, 30, 16, dtype=torch.float64)
    changed = u.clone()
    changed[:, 20:] += 1.0
    assert torch.allclose(mixer(u)[:, :20], mixer(changed)[:, :20], atol=1e-10)


def test_selective_scan_mixer_shape_and_causality():
    mixer = SelectiveScanMixer(16, d_state=4).double()
    u = torch.randn(2, 12, 16, dtype=torch.float64)
    changed = u.clone()
    changed[:, 8:] -= 2.0
    out = mixer(u)
    assert out.shape == u.shape
    assert torch.allclose(out[:, :8], mixer(changed)[:, :8], atol=1e-10)


@pytest.mark.parametrize("variant", ["mamba", "mamba2", "mamba3"])
def test_bidirectional_layer_sees_both_directions(variant):
    layer = SSMLayer(16, variant, bidirectional=True, d_state=4, head_dim=8, chunk_size=8).double()
    u = torch.randn(1, 20, 16, dtype=torch.float64)
    changed = u.clone()
    changed[:, 15:] += 1.0
    out = layer(u)
    assert out.shape == u.shape and torch.isfinite(out).all()
    assert not torch.allclose(out[:, :10], layer(changed)[:, :10])
