"""CLIP (Contrastive Language-Image Pre-training): alineación contrastiva imagen-texto."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def clip_loss(
    images: torch.Tensor,
    texts: torch.Tensor,
    img_encoder: nn.Module,
    text_encoder: nn.Module,
    log_tau: nn.Parameter,
) -> torch.Tensor:
    # Codificar y normalizar L2 al espacio compartido -> [B, D]
    img_norm = F.normalize(img_encoder(images), dim=-1)
    text_norm = F.normalize(text_encoder(texts), dim=-1)

    # Matriz de similitud coseno escalada por temperatura aprendible -> [B, B]
    tau = torch.exp(log_tau).clamp(min=0.01, max=100.0)
    logits = (img_norm @ text_norm.T) / tau

    # Diagonal = pares positivos [0, 1, ..., B - 1]
    labels = torch.arange(images.size(0), device=images.device)

    # Cross-Entropy simétrica: imagen -> texto (filas) y texto -> imagen (columnas)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_i2t + loss_t2i)


def train_clip_step(
    images: torch.Tensor,
    texts: torch.Tensor,
    img_encoder: nn.Module,
    text_encoder: nn.Module,
    log_tau: nn.Parameter,
    optimizer: torch.optim.Optimizer,
) -> float:
    loss = clip_loss(images, texts, img_encoder, text_encoder, log_tau)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
