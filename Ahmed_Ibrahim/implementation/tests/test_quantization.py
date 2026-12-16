import pytest
import torch
import torch.nn.functional as F

from ternary_diagnostic.quantization import (
    BitConv1d,
    BitLinear,
    activation_quantize,
    freeze_ternary,
    int8_quantize_per_channel,
    pack_ternary,
    set_quantization,
    ternary_fake_quant,
    ternary_quantize,
    unfreeze_ternary,
    unpack_ternary,
)


def test_ternary_values_and_absmean_scale():
    w = torch.randn(64, 32)
    q, scale = ternary_quantize(w)
    assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert torch.isclose(scale, w.abs().mean())


def test_straight_through_gradient_is_identity():
    w = torch.randn(8, 8, requires_grad=True)
    ternary_fake_quant(w).sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))


def test_activation_quantization_range_and_error():
    x = torch.randn(4, 10, 32) * 3
    q, step = activation_quantize(x, bits=8, dim=-1)
    assert q.min() >= -128 and q.max() <= 127
    assert (q * step - x).abs().max() <= step.max() / 2 + 1e-6


@pytest.mark.parametrize("bias", [False, True])
def test_bitlinear_integer_path_matches_fake_quant(bias):
    layer = BitLinear(32, 16, bias=bias)
    x = torch.randn(3, 7, 32)
    simulated = layer(x)
    layer.freeze()
    assert layer.frozen
    assert torch.allclose(layer(x), simulated, atol=1e-4)
    assert set(layer.ternary_weight.unique().tolist()) <= {-1.0, 0.0, 1.0}


def test_bitconv_integer_path_matches_fake_quant():
    layer = BitConv1d(8, 12, kernel_size=5, stride=2, padding=2)
    x = torch.randn(2, 8, 40)
    simulated = layer(x)
    layer.freeze()
    assert torch.allclose(layer(x), simulated, atol=1e-4)


def test_quantization_can_be_switched_off():
    model = torch.nn.Sequential(BitLinear(16, 16), torch.nn.GELU(), BitLinear(16, 4))
    x = torch.randn(5, 16)
    assert set_quantization(model, False) == 2
    assert torch.allclose(model(x), model[2](F.gelu(F.linear(x, model[0].weight))), atol=1e-6)
    assert torch.allclose(model[0](x), F.linear(x, model[0].weight))
    set_quantization(model, True)
    assert not torch.allclose(model[0](x), F.linear(x, model[0].weight))


def test_freeze_and_unfreeze_whole_model():
    model = torch.nn.Sequential(BitLinear(16, 16), BitLinear(16, 4))
    assert freeze_ternary(model) == 2
    assert all(m.frozen for m in model)
    unfreeze_ternary(model)
    assert not any(m.frozen for m in model)


def test_int8_per_channel_round_trip():
    w = torch.randn(10, 3, 5)
    q, scale = int8_quantize_per_channel(w)
    assert q.dtype == torch.int8 and scale.shape == (10, 1, 1)
    assert (q.float() * scale - w).abs().max() <= scale.max() / 2 + 1e-6


@pytest.mark.parametrize("shape", [(1,), (3,), (4,), (5, 7), (16, 33), (2, 3, 5)])
def test_pack_unpack_round_trip(shape):
    values = torch.randint(-1, 2, shape).float()
    packed = pack_ternary(values)
    assert packed.dtype == torch.uint8
    assert packed.numel() == -(-values.numel() // 4)
    assert torch.equal(unpack_ternary(packed, shape).float(), values)
