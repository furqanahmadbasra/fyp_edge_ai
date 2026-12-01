"""Gradient reversal (Ganin and Lempitsky, 2015) for removing dataset identity from the audio embedding.

In ICBHI, 122 of 126 patients were recorded with one device, so device and diagnosis are confounded and a model can learn
the device. A small head is trained to predict the dataset from the embedding; its gradient is reversed on the way back
into the encoder, so the encoder is pushed to make the dataset unrecognisable. Evidence from the literature is that this
reduces, but does not remove, device information, so it is an optional mitigation next to the per-dataset evaluation.
"""

import torch


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, strength: float) -> torch.Tensor:
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return -ctx.strength * grad, None


def grad_reverse(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Identity in the forward pass; multiplies the gradient by -strength in the backward pass."""
    return _GradientReversal.apply(x, strength)
