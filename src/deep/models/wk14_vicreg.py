"""VICReg (Variance-Invariance-Covariance Regularization): SSL sin pares negativos."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def invariance_loss(z_1: torch.Tensor, z_2: torch.Tensor) -> torch.Tensor:
    """Invarianza: acerca las proyecciones [B, D] de dos vistas aumentadas."""
    return F.mse_loss(z_1, z_2)


def variance_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Varianza: exige desviación estándar >= 1 por dimensión para evitar colapso."""
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)    # [D]
    return F.relu(1.0 - std).mean()


def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """Covarianza: decorrelaciona pares de dimensiones distintas (fuera de la diagonal)."""
    B, D = z.shape
    z_bar = z - z.mean(dim=0, keepdim=True)                 # [B, D]
    cov = (z_bar.T @ z_bar) / (B - 1)                       # [D, D]
    off_diag_sq = (cov**2).sum() - (cov.diag() ** 2).sum()
    return off_diag_sq / D


def vicreg_loss(
    z_1: torch.Tensor,
    z_2: torch.Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
) -> torch.Tensor:
    loss_inv = invariance_loss(z_1, z_2)
    loss_var = 0.5 * (variance_loss(z_1) + variance_loss(z_2))
    loss_cov = covariance_loss(z_1) + covariance_loss(z_2)
    return sim_coeff * loss_inv + std_coeff * loss_var + cov_coeff * loss_cov


def train_vicreg_step(
    encoder: nn.Module,
    expander: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_1: torch.Tensor,
    x_2: torch.Tensor,
) -> float:
    # Dos ramas simétricas: x -> encoder -> expander -> z [B, D]
    z_1 = expander(encoder(x_1))
    z_2 = expander(encoder(x_2))

    loss = vicreg_loss(z_1, z_2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
