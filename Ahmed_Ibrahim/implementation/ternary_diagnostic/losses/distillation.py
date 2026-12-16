"""Knowledge distillation: softened logits (Hinton et al.) and pooled layer matching (TinyBERT style)."""

import torch
import torch.nn.functional as F
from torch import nn


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """T^2 * KL(p_teacher || p_student) with both distributions softened by temperature T."""
    t = temperature
    log_student = torch.log_softmax(student_logits.float() / t, dim=-1)
    log_teacher = torch.log_softmax(teacher_logits.float().detach() / t, dim=-1)
    return F.kl_div(log_student, log_teacher, log_target=True, reduction="batchmean") * t * t


def feature_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Mean squared error between embeddings of a student and a teacher of the same architecture."""
    return F.mse_loss(student.float(), teacher.float().detach())


LAYER_LOSS_MODES = ("relative", "sum")


class LayerMatching(nn.Module):
    """Matching of pooled layer states (Equation 3): student layer l is compared with teacher state ratio*l.

    Student layer l (1-based) is matched with teacher hidden state index ratio*l, where index 0 is the
    teacher's embedding output. The projections W_l exist only during training.

    mode="sum":      sum over layers of ||W_l h_s(l) - h_t(ratio*l)||^2. The size depends on the teacher's
                     hidden width and state norms: in the first text run it was about 40, against 1.1 for the
                     label loss, so it dominated training.
    mode="relative": mean over layers of ||W_l h_s(l) - h_t(ratio*l)||^2 / ||h_t(ratio*l)||^2. This is the
                     squared error as a fraction of the target (about 1 at the start, falling towards 0), so
                     its weight can be set on the same scale as the other terms.
    """

    def __init__(self, student_dim: int, teacher_dim: int, num_layers: int, ratio: int = 2,
                 mode: str = "relative") -> None:
        super().__init__()
        if mode not in LAYER_LOSS_MODES:
            raise ValueError(f"mode must be one of {LAYER_LOSS_MODES}, got {mode!r}")
        self.ratio = ratio
        self.mode = mode
        self.projections = nn.ModuleList([nn.Linear(student_dim, teacher_dim) for _ in range(num_layers)])

    def forward(self, student_hidden: list[torch.Tensor], teacher_hidden: list[torch.Tensor]) -> torch.Tensor:
        if len(student_hidden) != len(self.projections):
            raise ValueError(f"expected {len(self.projections)} student layers, got {len(student_hidden)}")
        needed = self.ratio * len(student_hidden)
        if len(teacher_hidden) <= needed:
            raise ValueError(f"teacher provides {len(teacher_hidden) - 1} layers, {needed} are needed")
        total = student_hidden[0].new_zeros((), dtype=torch.float32)
        for layer, (projection, h_s) in enumerate(zip(self.projections, student_hidden), start=1):
            target = teacher_hidden[self.ratio * layer].float().detach()
            error = (projection(h_s.float()) - target).pow(2).sum(-1)
            if self.mode == "relative":
                error = error / target.pow(2).sum(-1).clamp_min(1e-6)
            total = total + error.mean()
        return total / len(student_hidden) if self.mode == "relative" else total
