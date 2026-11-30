"""Paradigmas Teacher-Student y SSL: KD clásica, DeiT, BYOL, DINO y DINOv2."""

import torch
import torch.nn as nn
import torch.nn.functional as F


# === Actualización EMA (compartida por BYOL, DINO y DINOv2) ===

@torch.no_grad()
def momentum_update(
    student: nn.Module, teacher: nn.Module, m: float = 0.996
) -> None:
    """theta_t <- m * theta_t + (1 - m) * theta_s"""
    for param_s, param_t in zip(student.parameters(), teacher.parameters()):
        param_t.data.mul_(m).add_(param_s.data, alpha=1.0 - m)


# === 1. Knowledge Distillation (KD clásica) ===

def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.5,
    temperature: float = 4.0,
) -> torch.Tensor:
    # student_logits, teacher_logits: [B, K] | labels: [B]
    loss_ce = F.cross_entropy(student_logits, labels)

    # F.kl_div recibe (log_probs_student, probs_teacher); T^2 compensa la escala de gradientes
    log_prob_s = F.log_softmax(student_logits / temperature, dim=1)
    with torch.no_grad():
        prob_t = F.softmax(teacher_logits / temperature, dim=1)

    loss_kd = F.kl_div(log_prob_s, prob_t, reduction="batchmean") * (temperature**2)
    return (1.0 - alpha) * loss_ce + alpha * loss_kd


def train_kd_step(
    student: nn.Module,
    teacher: nn.Module,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    teacher.eval()
    student.train()
    with torch.no_grad():
        teacher_logits = teacher(images)
    student_logits = student(images)

    loss = distillation_loss(student_logits, teacher_logits, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


# === 2. DeiT (tokens [CLS] y [DIST]) ===

def deit_loss(
    cls_logits: torch.Tensor,
    dist_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.5,
    temperature: float = 4.0,
) -> torch.Tensor:
    # [CLS] aprende de etiquetas reales; [DIST] aprende del Teacher
    loss_ce = F.cross_entropy(cls_logits, labels)
    with torch.no_grad():
        prob_t = F.softmax(teacher_logits / temperature, dim=1)
    log_prob_dist = F.log_softmax(dist_logits / temperature, dim=1)

    loss_kd = F.kl_div(log_prob_dist, prob_t, reduction="batchmean") * (temperature**2)
    return (1.0 - alpha) * loss_ce + alpha * loss_kd


def train_deit_step(
    deit: nn.Module,
    teacher: nn.Module,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    # En inferencia se promedian ambas cabezas: (cls_logits + dist_logits) / 2
    teacher.eval()
    deit.train()
    cls_logits, dist_logits = deit(images)
    with torch.no_grad():
        teacher_logits = teacher(images)

    loss = deit_loss(cls_logits, dist_logits, teacher_logits, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


# === 3. BYOL (Bootstrap Your Own Latent) ===

def byol_loss(p: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    # p, z_target: [B, D] -> equivalente a 2 - 2 * cos_sim(p, z)
    p_norm = F.normalize(p, dim=-1)
    z_norm = F.normalize(z_target.detach(), dim=-1)
    return ((p_norm - z_norm) ** 2).sum(dim=-1).mean()


def train_byol_step(
    encoder_online: nn.Module,
    proj_online: nn.Module,
    predictor: nn.Module,
    encoder_target: nn.Module,
    proj_target: nn.Module,
    optimizer: torch.optim.Optimizer,
    x1: torch.Tensor,
    x2: torch.Tensor,
    momentum: float = 0.996,
) -> float:
    # Rama Online (con predictor y gradientes)
    p1 = predictor(proj_online(encoder_online(x1)))
    p2 = predictor(proj_online(encoder_online(x2)))

    # Rama Target (sin predictor ni gradientes -> evita colapso)
    with torch.no_grad():
        z1_target = proj_target(encoder_target(x1))
        z2_target = proj_target(encoder_target(x2))

    loss = byol_loss(p1, z2_target) + byol_loss(p2, z1_target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    momentum_update(encoder_online, encoder_target, m=momentum)
    momentum_update(proj_online, proj_target, m=momentum)
    return loss.item()


# === 4. DINO (Multi-crop + Centering + Sharpening) ===

@torch.no_grad()
def update_dino_center(
    center: torch.Tensor,
    teacher_logits: list[torch.Tensor],
    center_momentum: float = 0.9,
) -> torch.Tensor:
    # center: [1, K] | teacher_logits: lista de vistas globales [B, K]
    batch_mean = torch.cat(teacher_logits, dim=0).mean(dim=0, keepdim=True)
    center.mul_(center_momentum).add_(batch_mean, alpha=1.0 - center_momentum)
    return center


def dino_loss(
    student_logits: list[torch.Tensor],
    teacher_logits: list[torch.Tensor],
    center: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
) -> torch.Tensor:
    with torch.no_grad():
        teacher_probs = [
            F.softmax((t_logits - center) / teacher_temp, dim=-1)
            for t_logits in teacher_logits
        ]

    total_loss = torch.tensor(0.0, device=student_logits[0].device)
    n_terms = 0
    for i, q in enumerate(teacher_probs):
        for j, s_logits in enumerate(student_logits):
            if i == j:  # Omitir la misma vista
                continue
            log_p = F.log_softmax(s_logits / student_temp, dim=-1)
            total_loss = total_loss + (-(q * log_p).sum(dim=-1).mean())
            n_terms += 1

    return total_loss / max(1, n_terms)


# === 5. DINOv2 (Sinkhorn-Knopp + iBOT Patch Loss + KoLeo) ===

@torch.no_grad()
def sinkhorn_knopp(
    teacher_logits: torch.Tensor, teacher_temp: float = 0.04, n_iters: int = 3
) -> torch.Tensor:
    """Reemplaza centering+softmax en DINOv2 equilibrando asignaciones [B, K]."""
    q = torch.exp(teacher_logits / teacher_temp).T          # [K, B]
    n_proto, B = q.shape
    for _ in range(n_iters):
        q = q / q.sum(dim=1, keepdim=True) / n_proto
        q = q / q.sum(dim=0, keepdim=True) / B
    return (q * B).T                                        # [B, K]


def dino_cross_entropy(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
) -> torch.Tensor:
    with torch.no_grad():
        prob_t = sinkhorn_knopp(teacher_logits, teacher_temp=teacher_temp)
    log_prob_s = F.log_softmax(student_logits / student_temp, dim=-1)
    return -(prob_t * log_prob_s).sum(dim=-1).mean()


def ibot_patch_loss(
    student_patch_logits: torch.Tensor,
    teacher_patch_logits: torch.Tensor,
    mask: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
) -> torch.Tensor:
    # patch_logits: [B, L, K] | mask: [B, L] (True = parche enmascarado)
    with torch.no_grad():
        prob_t = F.softmax(teacher_patch_logits / teacher_temp, dim=-1)
    log_prob_s = F.log_softmax(student_patch_logits / student_temp, dim=-1)
    patch_loss = -(prob_t * log_prob_s).sum(dim=-1)         # [B, L]
    return patch_loss[mask].mean()


def koleo_regularizer(features: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Promueve dispersión uniforme en la hiperesfera unitaria (features: [B, D])."""
    features = F.normalize(features, dim=1)
    distances = torch.cdist(features, features, p=2)        # [B, B]
    # Enmascarar la diagonal (=0) para encontrar el vecino distinto más cercano
    distances = distances + torch.eye(features.size(0), device=features.device) * 1e6
    return -torch.log(distances.min(dim=1).values + eps).mean()


def dinov2_loss(
    student_cls_logits: torch.Tensor,
    teacher_cls_logits: torch.Tensor,
    student_patch_logits: torch.Tensor,
    teacher_patch_logits: torch.Tensor,
    student_features: torch.Tensor,
    mask: torch.Tensor,
    koleo_weight: float = 0.1,
) -> torch.Tensor:
    loss_cls = dino_cross_entropy(student_cls_logits, teacher_cls_logits)
    loss_patch = ibot_patch_loss(student_patch_logits, teacher_patch_logits, mask)
    loss_koleo = koleo_regularizer(student_features)
    return loss_cls + loss_patch + koleo_weight * loss_koleo
