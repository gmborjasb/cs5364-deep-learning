"""R3GAN: pérdida relativista r = D(real) - D(fake) con regularización R1 y R2."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def train_r3gan_step(
    D: nn.Module,
    G: nn.Module,
    opt_D: torch.optim.Optimizer,
    opt_G: torch.optim.Optimizer,
    real: torch.Tensor,
    z_dim: int,
    gamma: float = 1.0,
) -> tuple[float, float]:
    device, B = real.device, real.size(0)

    # === Entrenar Discriminador (relativista + R1 sobre real + R2 sobre fake) ===
    for p in D.parameters():
        p.requires_grad = True
    opt_D.zero_grad()

    real_req = real.detach().requires_grad_(True)
    logits_real = D(real_req).view(-1)                  # [B]

    with torch.no_grad():
        fake = G(torch.randn(B, z_dim, device=device))
    fake_req = fake.detach().requires_grad_(True)
    logits_fake = D(fake_req).view(-1)                  # [B]

    # Margen relativista: queremos logits_real > logits_fake (r > 0)
    r = logits_real - logits_fake

    grad_real = torch.autograd.grad(logits_real.sum(), real_req, create_graph=True)[0]
    grad_fake = torch.autograd.grad(logits_fake.sum(), fake_req, create_graph=True)[0]
    r1 = grad_real.flatten(1).pow(2).sum(dim=1)         # [B]
    r2 = grad_fake.flatten(1).pow(2).sum(dim=1)         # [B]

    loss_D = (F.softplus(-r) + (gamma / 2.0) * (r1 + r2)).mean()
    loss_D.backward()
    opt_D.step()

    # === Entrenar Generador (busca logits_fake > logits_real minimizando softplus(r)) ===
    for p in D.parameters():
        p.requires_grad = False
    opt_G.zero_grad()

    with torch.no_grad():
        logits_real = D(real).view(-1)
    fake = G(torch.randn(B, z_dim, device=device))
    logits_fake = D(fake).view(-1)

    loss_G = F.softplus(logits_real - logits_fake).mean()
    loss_G.backward()
    opt_G.step()
    return loss_D.item(), loss_G.item()
