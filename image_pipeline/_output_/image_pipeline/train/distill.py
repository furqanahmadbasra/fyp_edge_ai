"""Distillation loss: a ternary student learns from labels AND from a frozen FP32 teacher.

loss = (1 - alpha) * cross_entropy(student, labels)
     +      alpha  * T^2 * KL(teacher_soft || student_soft)        (Hinton et al., soft labels)
     +  emb_weight * (1 - cosine(z_student, z_teacher))            (optional embedding match)

T (temperature) softens both distributions so the student also sees how the teacher ranks the
wrong classes. The T^2 factor keeps the gradient size comparable when T changes.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def distillation_loss(student_logits, teacher_logits, labels, alpha: float = 0.5,
                      temperature: float = 2.0, z_student=None, z_teacher=None,
                      emb_weight: float = 0.0):
    s = student_logits.float()
    t = teacher_logits.float().detach()
    ce = F.cross_entropy(s, labels)
    kd = F.kl_div(F.log_softmax(s / temperature, dim=1), F.softmax(t / temperature, dim=1),
                  reduction="batchmean") * (temperature ** 2)
    loss = (1.0 - alpha) * ce + alpha * kd
    emb = torch.zeros((), device=s.device)
    if emb_weight > 0 and z_student is not None and z_teacher is not None:
        emb = (1.0 - F.cosine_similarity(z_student.float(), z_teacher.float().detach(), dim=1)).mean()
        loss = loss + emb_weight * emb
    return loss, {"ce": float(ce.detach()), "kd": float(kd.detach()), "emb": float(emb.detach())}
