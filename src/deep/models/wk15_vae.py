"""VAE (Variational Autoencoder): Encoder, Reparameterization Trick, Decoder y pérdida -ELBO."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(
        self, encoder: nn.Module, decoder: nn.Module, feat_dim: int, z_dim: int
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.fc_mu = nn.Linear(feat_dim, z_dim)
        self.fc_logvar = nn.Linear(feat_dim, z_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # z = mu + sigma * eps, eps ~ N(0, I) -> permite backprop a través del muestreo
        std = torch.exp(0.5 * logvar)                   # [B, z_dim]
        return mu + std * torch.randn_like(std)         # [B, z_dim]

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)                             # [B, feat_dim]
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)   # 2 x [B, z_dim]
        z = self.reparameterize(mu, logvar)             # [B, z_dim]
        x_hat = self.decoder(z)                         # Misma forma que x
        return x_hat, mu, logvar


def vae_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    # -ELBO = Reconstrucción (MSE por muestra) + beta * D_KL(N(mu, sigma^2) || N(0, I))
    recon_loss = F.mse_loss(x_hat, x, reduction="sum") / x.size(0)
    kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
    return recon_loss + beta * kl_loss


def train_vae_step(
    model: VAE, optimizer: torch.optim.Optimizer, x: torch.Tensor, beta: float = 1.0
) -> float:
    model.train()
    x_hat, mu, logvar = model(x)
    loss = vae_loss(x, x_hat, mu, logvar, beta=beta)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
