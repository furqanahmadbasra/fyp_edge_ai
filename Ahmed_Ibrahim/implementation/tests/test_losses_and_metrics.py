import numpy as np
import pytest
import torch

from ternary_diagnostic.config import LossConfig
from ternary_diagnostic.evaluation import (
    auroc_one_vs_rest,
    binary_auroc,
    bootstrap_ci,
    classification_metrics,
    expected_calibration_error,
    icbhi_score,
    macro_f1,
)
from ternary_diagnostic.losses import (
    LayerMatching,
    alignment_loss,
    classification_loss,
    covariance_loss,
    kd_loss,
    member_loss,
    one_hot,
    reliability_loss,
    variance_loss,
)


def test_soft_and_hard_cross_entropy_agree():
    logits, labels = torch.randn(6, 4), torch.tensor([0, 1, 2, 3, 1, 0])
    assert torch.allclose(classification_loss(logits, labels), classification_loss(logits, one_hot(labels, 4)))


def test_all_ignored_labels_give_zero_loss_with_gradient():
    logits = torch.randn(3, 4, requires_grad=True)
    loss = classification_loss(logits, torch.full((3,), -100))
    loss.backward()
    assert loss.item() == 0.0 and logits.grad is not None


def test_distillation_terms():
    logits = torch.randn(5, 4)
    assert kd_loss(logits, logits).abs() < 1e-6
    assert kd_loss(logits, torch.randn(5, 4)) > 0
    matching = LayerMatching(8, 12, num_layers=3, ratio=2)
    student = [torch.randn(4, 8) for _ in range(3)]
    teacher = [torch.randn(4, 12) for _ in range(7)]
    loss = matching(student, teacher)
    loss.backward()
    assert loss > 0 and matching.projections[0].weight.grad is not None
    with pytest.raises(ValueError):
        matching(student, teacher[:5])


def test_vicreg_terms():
    constant = torch.ones(32, 8)
    spread = torch.randn(512, 8) * 2
    assert variance_loss(constant) > 0.9 and variance_loss(spread) < 0.05
    assert covariance_loss(torch.randn(4096, 8)) < 0.01
    correlated = torch.randn(512, 1).repeat(1, 8)
    assert covariance_loss(correlated) > 1.0


def test_alignment_loss_backpropagates():
    e = torch.randn(8, 16, requires_grad=True)
    outputs = {"shared_logits": e[:, :4], "prototype_logits": e[:, 4:8], "logits": e[:, 8:12], "shared_embedding": e}
    loss, parts = alignment_loss(outputs, torch.randint(0, 4, (8,)), LossConfig())
    loss.backward()
    assert set(parts) == {"shared", "proto", "unimodal", "var", "cov"} and torch.isfinite(e.grad).all()


def test_reliability_and_member_losses_respect_availability():
    logits = torch.tensor([[[5.0, 0, 0, 0], [0, 5.0, 0, 0], [0, 0, 5.0, 0]]])
    labels = torch.tensor([0])
    available = torch.tensor([[True, True, False]])
    confident_right = torch.tensor([[10.0, -10.0, 0.0]])
    assert reliability_loss(confident_right, logits, labels, available) < 1e-3
    assert member_loss(logits, torch.tensor([[0, 1, -100]])) < 0.05


def test_metrics_against_hand_computed_values():
    labels = np.array([0, 0, 1, 1, 2, 2])
    preds = np.array([0, 1, 1, 1, 2, 0])
    # F1 per class: 0 -> 0.5, 1 -> 0.8, 2 -> 0.667
    assert macro_f1(labels, preds, 4) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert binary_auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert binary_auroc(np.array([0.5, 0.5]), np.array([0, 1])) == pytest.approx(0.5)


def test_metrics_match_scikit_learn():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, 500)
    probs = rng.dirichlet(np.ones(4), 500)
    probs[np.arange(500), labels] += 0.3
    probs /= probs.sum(1, keepdims=True)
    report = classification_metrics(probs, labels)
    assert report["macro_f1"] == pytest.approx(sklearn.f1_score(labels, probs.argmax(1), average="macro"))
    assert auroc_one_vs_rest(probs, labels).mean() == pytest.approx(
        sklearn.roc_auc_score(labels, probs, multi_class="ovr", average="macro"))


def test_icbhi_score_definition():
    labels = np.array([0, 0, 0, 1, 2, 3, 3])
    preds = np.array([0, 0, 1, 1, 3, 3, 0])
    score = icbhi_score(labels, preds)
    assert score["specificity"] == pytest.approx(2 / 3)
    assert score["sensitivity"] == pytest.approx(2 / 4)
    assert score["score"] == pytest.approx((2 / 3 + 0.5) / 2)


def test_ece_and_bootstrap():
    labels = np.array([0, 1] * 50)
    perfect = np.eye(2)[labels]
    assert expected_calibration_error(perfect, labels) == pytest.approx(0.0)
    assert expected_calibration_error(np.full((100, 2), 0.5), labels) == pytest.approx(0.0)
    interval = bootstrap_ci(lambda p, y: float((p.argmax(1) == y).mean()), perfect * 0.8 + 0.1, labels,
                            num_resamples=200, groups=[f"p{i // 4}" for i in range(100)])
    assert interval["low"] <= interval["point"] <= interval["high"]


def test_relative_layer_loss_is_scale_free():
    matching = LayerMatching(8, 8, num_layers=2, ratio=2, mode="relative")
    for projection in matching.projections:
        torch.nn.init.zeros_(projection.weight)
        torch.nn.init.zeros_(projection.bias)
    student = [torch.randn(5, 8) for _ in range(2)]
    teacher = [torch.randn(5, 8) for _ in range(5)]
    assert matching(student, teacher).item() == pytest.approx(1.0)                  # predicting zero = 100% error
    assert matching(student, [t * 50 for t in teacher]).item() == pytest.approx(1.0)  # independent of the teacher's scale
    sums = LayerMatching(8, 8, num_layers=2, ratio=2, mode="sum")
    for projection in sums.projections:
        torch.nn.init.zeros_(projection.weight)
        torch.nn.init.zeros_(projection.bias)
    assert sums(student, [t * 50 for t in teacher]).item() > 1000                      # the original loss grows with scale


def test_relative_layer_loss_is_zero_for_a_perfect_match():
    matching = LayerMatching(8, 8, num_layers=2, ratio=1, mode="relative")
    for projection in matching.projections:
        with torch.no_grad():
            projection.weight.copy_(torch.eye(8))
            projection.bias.zero_()
    states = [torch.randn(4, 8) for _ in range(3)]
    assert matching(states[1:3], states).item() == pytest.approx(0.0, abs=1e-10)
    with pytest.raises(ValueError):
        LayerMatching(8, 8, 2, mode="nonsense")
