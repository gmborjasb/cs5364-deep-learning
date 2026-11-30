"""iBOT (Image BERT Pre-Training with Online Tokenizer): pérdida global [CLS] + parches enmascarados."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_patch_mask(
    B: int, n_patches: int, mask_ratio: float = 0.4, device: str | torch.device = "cpu"
) -> torch.Tensor:
    """Máscara booleana aleatoria [B, L] con proporción `mask_ratio` en True."""
    n_masked = max(1, int(mask_ratio * n_patches))
    mask = torch.zeros(B, n_patches, dtype=torch.bool, device=device)
    for i in range(B):
        idx = torch.randperm(n_patches, device=device)[:n_masked]
        mask[i, idx] = True
    return mask


class iBOTHead(nn.Module):
    """Cabeza MLP hacia K prototipos normalizados L2 (funciona en [B, D] y [B, L, D])."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp(x), p=2, dim=-1)


@torch.no_grad()
def momentum_update(student: nn.Module, teacher: nn.Module, m: float = 0.996) -> None:
    """Actualización EMA in-place: theta_t <- m * theta_t + (1 - m) * theta_s."""
    for param_s, param_t in zip(student.parameters(), teacher.parameters()):
        param_t.data.mul_(m).add_(param_s.data, alpha=1.0 - m)


@torch.no_grad()
def update_centers(
    t_cls_logits: torch.Tensor,
    t_patch_logits: torch.Tensor,
    cls_center: torch.Tensor,
    patch_center: torch.Tensor,
    center_momentum: float = 0.9,
) -> None:
    # t_cls_logits: [B, K] -> [1, K] | t_patch_logits: [B, L, K] -> [1, 1, K]
    cls_mean = t_cls_logits.mean(dim=0, keepdim=True)
    patch_mean = t_patch_logits.mean(dim=(0, 1), keepdim=True)

    cls_center.mul_(center_momentum).add_(cls_mean, alpha=1.0 - center_momentum)
    patch_center.mul_(center_momentum).add_(patch_mean, alpha=1.0 - center_momentum)


def ibot_loss(
    s_cls_logits: torch.Tensor,
    s_patch_logits: torch.Tensor,
    t_cls_logits: torch.Tensor,
    t_patch_logits: torch.Tensor,
    mask: torch.Tensor,
    cls_center: torch.Tensor,
    patch_center: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
) -> torch.Tensor:
    # Teacher: centering + sharpening sin gradientes
    with torch.no_grad():
        t_cls_prob = F.softmax((t_cls_logits - cls_center) / teacher_temp, dim=-1)
        t_patch_prob = F.softmax((t_patch_logits - patch_center) / teacher_temp, dim=-1)

    # Student: log-probabilidades
    s_cls_logprob = F.log_softmax(s_cls_logits / student_temp, dim=-1)
    s_patch_logprob = F.log_softmax(s_patch_logits / student_temp, dim=-1)

    loss_cls = -(t_cls_prob * s_cls_logprob).sum(dim=-1).mean()
    patch_loss = -(t_patch_prob * s_patch_logprob).sum(dim=-1)  # [B, L]
    loss_patch = patch_loss[mask].mean()                        # Solo parches enmascarados
    return loss_cls + loss_patch


def train_ibot_step(
    student: nn.Module,
    teacher: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_student: torch.Tensor,
    x_teacher: torch.Tensor,
    mask: torch.Tensor,
    cls_center: torch.Tensor,
    patch_center: torch.Tensor,
    momentum: float = 0.996,
    center_momentum: float = 0.9,
) -> float:
    # Student recibe vista con parches enmascarados; Teacher ve la imagen completa
    s_cls_logits, s_patch_logits = student(x_student, mask=mask)
    with torch.no_grad():
        t_cls_logits, t_patch_logits = teacher(x_teacher, mask=None)

    loss = ibot_loss(
        s_cls_logits, s_patch_logits, t_cls_logits, t_patch_logits, mask, cls_center, patch_center
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    momentum_update(student, teacher, m=momentum)
    update_centers(t_cls_logits, t_patch_logits, cls_center, patch_center, center_momentum)
    return loss.item()
