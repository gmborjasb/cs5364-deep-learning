"""GANs: arquitecturas DCGAN y 4 entrenamientos (Vanilla, WGAN, WGAN-GP y SN-GAN)."""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


# === Arquitecturas DCGAN (imágenes 64x64) ===

class Generator(nn.Module):
    """Espacio latente z [B, z_dim] -> imagen [B, chan_img, 64, 64]."""

    def __init__(self, z_dim: int = 100, chan_img: int = 3, features_g: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # [B, z_dim, 1, 1] -> [B, 8*fg, 4, 4]
            nn.ConvTranspose2d(z_dim, 8 * features_g, 4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(8 * features_g),
            nn.ReLU(inplace=True),
            # [B, 8*fg, 4, 4] -> [B, 4*fg, 8, 8]
            nn.ConvTranspose2d(8 * features_g, 4 * features_g, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(4 * features_g),
            nn.ReLU(inplace=True),
            # [B, 4*fg, 8, 8] -> [B, 2*fg, 16, 16]
            nn.ConvTranspose2d(4 * features_g, 2 * features_g, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(2 * features_g),
            nn.ReLU(inplace=True),
            # [B, 2*fg, 16, 16] -> [B, fg, 32, 32]
            nn.ConvTranspose2d(2 * features_g, features_g, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_g),
            nn.ReLU(inplace=True),
            # [B, fg, 32, 32] -> [B, chan_img, 64, 64] (sin BN; Tanh acota a [-1, 1])
            nn.ConvTranspose2d(features_g, chan_img, 4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            z = z.unsqueeze(-1).unsqueeze(-1)           # [B, z_dim, 1, 1]
        return self.net(z)                              # [B, chan_img, 64, 64]


class Discriminator(nn.Module):
    """Imagen [B, chan_img, 64, 64] -> logit/score crudo [B, 1] (sin Sigmoid ni Tanh)."""

    def __init__(
        self,
        chan_img: int = 3,
        features_d: int = 64,
        use_bn: bool = True,
        use_sn: bool = False,
    ) -> None:
        super().__init__()

        def maybe_sn(layer: nn.Module) -> nn.Module:
            return spectral_norm(layer) if use_sn else layer

        def block(in_c: int, out_c: int, normalize: bool) -> list[nn.Module]:
            layers: list[nn.Module] = [
                maybe_sn(nn.Conv2d(in_c, out_c, 4, stride=2, padding=1, bias=not normalize))
            ]
            if normalize:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(chan_img, features_d, normalize=False),          # 64 -> 32
            *block(features_d, 2 * features_d, normalize=use_bn),   # 32 -> 16
            *block(2 * features_d, 4 * features_d, normalize=use_bn),  # 16 -> 8
            *block(4 * features_d, 8 * features_d, normalize=use_bn),  # 8  -> 4
            maybe_sn(nn.Conv2d(8 * features_d, 1, 4, stride=1, padding=0, bias=False)),  # 4 -> 1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.size(0), 1)           # [B, 1]


# === 1. Vanilla GAN (BCEWithLogitsLoss) ===

def train_vanilla_gan_step(
    D: nn.Module,
    G: nn.Module,
    opt_D: torch.optim.Optimizer,
    opt_G: torch.optim.Optimizer,
    real: torch.Tensor,
    z_dim: int,
) -> tuple[float, float]:
    loss_fn = nn.BCEWithLogitsLoss()
    device, B = real.device, real.size(0)

    # === Entrenar Discriminador ===
    # Real: -log(D(x)) -> label 1 | Fake: -log(1 - D(G(z))) -> label 0
    for p in D.parameters():
        p.requires_grad = True
    opt_D.zero_grad()

    logits_real = D(real)
    loss_D_real = loss_fn(logits_real, torch.ones_like(logits_real))

    with torch.no_grad():  # No pasa gradiente hacia G
        fake = G(torch.randn(B, z_dim, device=device))
    logits_fake = D(fake)
    loss_D_fake = loss_fn(logits_fake, torch.zeros_like(logits_fake))

    loss_D = loss_D_real + loss_D_fake
    loss_D.backward()
    opt_D.step()

    # === Entrenar Generador ===
    # Congelamos D para no actualizar sus pesos; el gradiente sí fluye hacia G(z)
    for p in D.parameters():
        p.requires_grad = False
    opt_G.zero_grad()

    fake = G(torch.randn(B, z_dim, device=device))
    logits_fake = D(fake)
    loss_G = loss_fn(logits_fake, torch.ones_like(logits_fake))  # Engañar a D (label 1)

    loss_G.backward()
    opt_G.step()
    return loss_D.item(), loss_G.item()


# === 2. WGAN (Wasserstein + Weight Clipping) ===

def train_wgan_step(
    C: nn.Module,
    G: nn.Module,
    opt_C: torch.optim.Optimizer,
    opt_G: torch.optim.Optimizer,
    real: torch.Tensor,
    z_dim: int,
    n_critic: int = 5,
    clip_value: float = 0.01,
) -> tuple[float, float]:
    device, B = real.device, real.size(0)
    loss_C_val = 0.0

    # === Entrenar Crítico (n_critic veces para aproximar el óptimo de Wasserstein) ===
    for p in C.parameters():
        p.requires_grad = True

    for _ in range(n_critic):
        opt_C.zero_grad()
        with torch.no_grad():
            fake = G(torch.randn(B, z_dim, device=device))

        real_score = C(real).view(-1)                   # [B]
        fake_score = C(fake).view(-1)                   # [B]
        loss_C = -(real_score.mean() - fake_score.mean())
        loss_C.backward()
        opt_C.step()

        # Weight clipping fuerza de forma aproximada la condición 1-Lipschitz
        for p in C.parameters():
            p.data.clamp_(-clip_value, clip_value)
        loss_C_val = loss_C.item()

    # === Entrenar Generador ===
    for p in C.parameters():
        p.requires_grad = False
    opt_G.zero_grad()

    fake = G(torch.randn(B, z_dim, device=device))
    loss_G = -C(fake).view(-1).mean()
    loss_G.backward()
    opt_G.step()
    return loss_C_val, loss_G.item()


# === 3. WGAN-GP (Wasserstein + Gradient Penalty) ===

def gradient_penalty(C: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    """Penaliza (||grad_x C(x_interp)||_2 - 1)^2 para imponer 1-Lipschitz sin clipping."""
    B = real.size(0)
    alpha = torch.rand(B, 1, 1, 1, device=real.device)
    interp = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)

    c_interp = C(interp).view(-1)                       # [B]
    grads = torch.autograd.grad(
        outputs=c_interp.sum(),
        inputs=interp,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return ((grads.view(B, -1).norm(2, dim=1) - 1.0) ** 2).mean()


def train_wgan_gp_step(
    C: nn.Module,
    G: nn.Module,
    opt_C: torch.optim.Optimizer,
    opt_G: torch.optim.Optimizer,
    real: torch.Tensor,
    z_dim: int,
    n_critic: int = 5,
    lambda_gp: float = 10.0,
) -> tuple[float, float]:
    device, B = real.device, real.size(0)
    loss_C_val = 0.0

    # === Entrenar Crítico (usar Discriminator con use_bn=False) ===
    for p in C.parameters():
        p.requires_grad = True

    for _ in range(n_critic):
        opt_C.zero_grad()
        with torch.no_grad():
            fake = G(torch.randn(B, z_dim, device=device))

        real_score = C(real).view(-1)
        fake_score = C(fake).view(-1)
        gp = gradient_penalty(C, real, fake)

        loss_C = fake_score.mean() - real_score.mean() + lambda_gp * gp
        loss_C.backward()
        opt_C.step()
        loss_C_val = loss_C.item()

    # === Entrenar Generador ===
    for p in C.parameters():
        p.requires_grad = False
    opt_G.zero_grad()

    fake = G(torch.randn(B, z_dim, device=device))
    loss_G = -C(fake).view(-1).mean()
    loss_G.backward()
    opt_G.step()
    return loss_C_val, loss_G.item()


# === 4. SN-GAN (Spectral Normalization + Hinge Loss) ===

def train_sngan_step(
    D: nn.Module,
    G: nn.Module,
    opt_D: torch.optim.Optimizer,
    opt_G: torch.optim.Optimizer,
    real: torch.Tensor,
    z_dim: int,
) -> tuple[float, float]:
    # Spectral Norm controla Lipschitz en cada paso -> basta 1 paso de D por paso de G
    device, B = real.device, real.size(0)

    # === Entrenar Discriminador (Hinge Loss: D(real) >= +1, D(fake) <= -1) ===
    for p in D.parameters():
        p.requires_grad = True
    opt_D.zero_grad()

    with torch.no_grad():
        fake = G(torch.randn(B, z_dim, device=device))

    real_logits = D(real).view(-1)
    fake_logits = D(fake).view(-1)
    loss_D = torch.relu(1.0 - real_logits).mean() + torch.relu(1.0 + fake_logits).mean()
    loss_D.backward()
    opt_D.step()

    # === Entrenar Generador ===
    for p in D.parameters():
        p.requires_grad = False
    opt_G.zero_grad()

    fake = G(torch.randn(B, z_dim, device=device))
    loss_G = -D(fake).view(-1).mean()
    loss_G.backward()
    opt_G.step()
    return loss_D.item(), loss_G.item()
