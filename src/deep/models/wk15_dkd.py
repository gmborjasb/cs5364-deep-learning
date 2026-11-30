"""DKD (Decoupled Knowledge Distillation): separa KL en TCKD (clase objetivo) y NCKD (no objetivo)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def dkd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 8.0,
    tau: float = 4.0,
) -> torch.Tensor:
    # student_logits, teacher_logits: [B, K] | labels: [B]
    ce = F.cross_entropy(student_logits, labels)
    mask = F.one_hot(labels, num_classes=student_logits.size(1)).bool()  # [B, K]

    # Distribuciones del Teacher (sin gradientes)
    with torch.no_grad():
        probs_t = F.softmax(teacher_logits / tau, dim=1)
        pt_t = probs_t[mask].unsqueeze(1)                                # [B, 1]
        b_t = torch.cat([pt_t, 1.0 - pt_t], dim=1)                       # [B, 2]
        # Enmascarar clase objetivo (-1e9) para obtener distribución sobre no-objetivo
        p_hat_t = F.softmax((teacher_logits - mask.float() * 1e9) / tau, dim=1)

    # Distribuciones del Student
    probs_s = F.softmax(student_logits / tau, dim=1)
    pt_s = probs_s[mask].unsqueeze(1)                                    # [B, 1]
    b_s = torch.cat([pt_s, 1.0 - pt_s], dim=1)                           # [B, 2]

    # TCKD: divergencia binaria [p_target, 1 - p_target]
    tckd = F.kl_div(torch.log(b_s.clamp(min=1e-8)), b_t, reduction="batchmean") * (tau**2)

    # NCKD: divergencia entre clases negativas ("dark knowledge")
    log_p_hat_s = F.log_softmax((student_logits - mask.float() * 1e9) / tau, dim=1)
    nckd = F.kl_div(log_p_hat_s, p_hat_t, reduction="batchmean") * (tau**2)

    return ce + alpha * tckd + beta * nckd


def train_dkd_step(
    student: nn.Module,
    teacher: nn.Module,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    # Solo se entrena el Student; el Teacher permanece congelado
    teacher.eval()
    student.train()
    with torch.no_grad():
        teacher_logits = teacher(images)
    student_logits = student(images)

    loss = dkd_loss(student_logits, teacher_logits, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
