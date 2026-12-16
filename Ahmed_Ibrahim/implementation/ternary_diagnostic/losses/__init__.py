from .alignment import alignment_loss, covariance_loss, prototype_loss, variance_loss
from .classification import classification_loss, one_hot, soft_cross_entropy
from .distillation import LayerMatching, feature_loss, kd_loss
from .fusion import fusion_loss, member_loss, reliability_loss, reliability_targets

__all__ = [
    "LayerMatching",
    "alignment_loss",
    "classification_loss",
    "covariance_loss",
    "feature_loss",
    "fusion_loss",
    "kd_loss",
    "member_loss",
    "one_hot",
    "prototype_loss",
    "reliability_loss",
    "reliability_targets",
    "soft_cross_entropy",
    "variance_loss",
]
