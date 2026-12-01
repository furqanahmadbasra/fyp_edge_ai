"""Temperature scaling (Guo et al., 2017), with one temperature per modality."""

import torch
import torch.nn.functional as F
from torch import nn


class TemperatureScaler(nn.Module):
    """Divides the unimodal logits of modality m by T_m; temperatures are fitted on validation data."""

    def __init__(self, num_modalities: int) -> None:
        super().__init__()
        self.register_buffer("temperature", torch.ones(num_modalities))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """logits [B, M, C] -> calibrated logits."""
        return logits / self.temperature.view(1, -1, 1).to(logits.dtype)

    def scale(self, modality_index: int, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature[modality_index].to(logits.dtype)

    @torch.no_grad()
    def set_temperature(self, modality_index: int, value: float) -> None:
        self.temperature[modality_index] = value


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200,
                    bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """Returns the temperature that minimises the negative log-likelihood of `labels`."""
    logits = logits.detach().float().cpu()
    labels = labels.detach().long().cpu()
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().clamp(*bounds))
