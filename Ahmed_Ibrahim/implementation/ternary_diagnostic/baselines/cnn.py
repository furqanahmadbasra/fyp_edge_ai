"""Full-precision radiograph baselines: ResNet-18 and DenseNet-121 (CheXNet backbone)."""

import torch
from torch import nn

from ..constants import NUM_CLASSES

ARCHITECTURES = ("resnet18", "densenet121")


def _adapt_first_conv(conv: nn.Conv2d, in_channels: int, pretrained: bool) -> nn.Conv2d:
    new = nn.Conv2d(in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
    if pretrained:
        with torch.no_grad():
            new.weight.copy_(conv.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1))
    return new


def build_cnn_baseline(arch: str = "resnet18", num_classes: int = NUM_CLASSES, in_channels: int = 1,
                       pretrained: bool = False) -> nn.Module:
    """`pretrained=True` downloads ImageNet weights through torchvision; it is off by default."""
    try:
        import torchvision
    except ImportError as exc:
        raise ImportError("the CNN baselines need torchvision (see requirements.txt)") from exc
    if arch == "resnet18":
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.conv1 = _adapt_first_conv(model.conv1, in_channels, pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "densenet121":
        model = torchvision.models.densenet121(
            weights=torchvision.models.DenseNet121_Weights.DEFAULT if pretrained else None)
        model.features.conv0 = _adapt_first_conv(model.features.conv0, in_channels, pretrained)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    raise ValueError(f"unknown architecture {arch!r}; expected one of {ARCHITECTURES}")
