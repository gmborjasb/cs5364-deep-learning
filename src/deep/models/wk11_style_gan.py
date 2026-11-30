"""StyleGAN y StyleGAN2: Mapping Network, AdaIN, R1 Penalty, ModDemod y Path Length."""

import torch
import torch.nn as nn
import torch.nn.functional as F


# === Bloques de StyleGAN ===

class MappingNetwork(nn.Module):
    """MLP de 8 capas que proyecta z (espacio Z) al espacio de estilo desenredado W."""

    def __init__(self, z_dim: int = 512, w_dim: int = 512, n_layers: int = 8) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = z_dim
        for _ in range(n_layers):
            layers.extend([nn.Linear(in_dim, w_dim), nn.LeakyReLU(0.2, inplace=True)])
            in_dim = w_dim
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Pixel-norm sobre z: [B, z_dim] -> [B, w_dim]
        return self.net(F.normalize(z, p=2, dim=-1))


class AdaIN(nn.Module):
    """Adaptive Instance Normalization: inyecta estilo w mediante (gamma, beta)."""

    def __init__(self, channels: int, w_dim: int = 512) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.style_proj = nn.Linear(w_dim, channels * 2)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W], w: [B, w_dim]
        style = self.style_proj(w).unsqueeze(-1).unsqueeze(-1)  # [B, 2*C, 1, 1]
        gamma, beta = style.chunk(2, dim=1)                     # 2 x [B, C, 1, 1]
        return (1.0 + gamma) * self.norm(x) + beta


class SynthesisBlock(nn.Module):
    def __init__(self, in_chan: int, out_chan: int, w_dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=3, padding=1)
        self.adain = AdaIN(out_chan, w_dim)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.noise_scale = nn.Parameter(torch.zeros(1, out_chan, 1, 1))

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, H, W] -> [B, C_out, H, W]
        x = self.conv(x)
        noise = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        x = self.act(x + noise * self.noise_scale)
        return self.adain(x, w)


class StyleGANGenerator(nn.Module):
    """Generador progresivo desde constante aprendible 4x4 hasta RGB 32x32."""

    def __init__(self, z_dim: int = 512, w_dim: int = 512) -> None:
        super().__init__()
        self.mapping = MappingNetwork(z_dim, w_dim)
        self.const = nn.Parameter(torch.randn(1, 512, 4, 4))

        self.block_4x4 = SynthesisBlock(512, 512, w_dim)
        self.block_8x8 = SynthesisBlock(512, 256, w_dim)
        self.block_16x16 = SynthesisBlock(256, 128, w_dim)
        self.block_32x32 = SynthesisBlock(128, 64, w_dim)
        self.to_rgb = nn.Conv2d(64, 3, kernel_size=1)

    def synthesize(self, w: torch.Tensor) -> torch.Tensor:
        B = w.size(0)
        x = self.const.repeat(B, 1, 1, 1)               # [B, 512, 4, 4]
        x = self.block_4x4(x, w)                        # [B, 512, 4, 4]
        x = self.block_8x8(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), w)    # [B, 256, 8, 8]
        x = self.block_16x16(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), w)  # [B, 128, 16, 16]
        x = self.block_32x32(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), w)  # [B, 64, 32, 32]
        return torch.tanh(self.to_rgb(x))               # [B, 3, 32, 32]

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.synthesize(self.mapping(z))


class StyleGANDiscriminator(nn.Module):
    def __init__(self, channels_img: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels_img, base_channels, 4, stride=2, padding=1),       # 32 -> 16
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),  # 16 -> 8
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),  # 8 -> 4
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, 1, 4, stride=1, padding=0),              # 4 -> 1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.size(0), 1)           # [B, 1]


def train_stylegan_step(
    D: nn.Module,
    G: nn.Module,
    opt_D: torch.optim.Optimizer,
    opt_G: torch.optim.Optimizer,
    real: torch.Tensor,
    z_dim: int = 512,
    r1_gamma: float = 10.0,
) -> tuple[float, float]:
    device, B = real.device, real.size(0)

    # === Entrenar Discriminador (logística no saturante + penalización R1) ===
    for p in D.parameters():
        p.requires_grad = True
    opt_D.zero_grad()

    real_req = real.detach().requires_grad_(True)
    real_logits = D(real_req)
    loss_D_real = F.softplus(-real_logits).mean()

    grad_real = torch.autograd.grad(
        outputs=real_logits.sum(), inputs=real_req, create_graph=True
    )[0]
    r1_penalty = (grad_real.view(B, -1).norm(2, dim=1) ** 2).mean()

    with torch.no_grad():
        fake = G(torch.randn(B, z_dim, device=device))
    loss_D_fake = F.softplus(D(fake)).mean()

    loss_D = loss_D_real + loss_D_fake + (r1_gamma / 2.0) * r1_penalty
    loss_D.backward()
    opt_D.step()

    # === Entrenar Generador ===
    for p in D.parameters():
        p.requires_grad = False
    opt_G.zero_grad()

    fake = G(torch.randn(B, z_dim, device=device))
    loss_G = F.softplus(-D(fake)).mean()
    loss_G.backward()
    opt_G.step()
    return loss_D.item(), loss_G.item()


# === Componentes de StyleGAN2: ModDemod y Path Length Penalty ===

class ModDemodConv2d(nn.Module):
    """Convolución modulada y demodulada (reemplaza a AdaIN eliminando artefactos de gota)."""

    def __init__(self, in_chan: int, out_chan: int, w_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.out_chan = out_chan
        self.padding = kernel_size // 2
        self.weight = nn.Parameter(torch.randn(1, out_chan, in_chan, kernel_size, kernel_size))
        self.affine = nn.Linear(w_dim, in_chan)

    def forward(self, x: torch.Tensor, w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        # x: [B, C_in, H, W], w: [B, w_dim]
        B, C_in, H, W = x.shape

        # 1. Modulación por muestra y demodulación por filtro
        s = (1.0 + self.affine(w)).view(B, 1, C_in, 1, 1)
        weights = self.weight * s                                             # [B, C_out, C_in, K, K]
        sigma = torch.rsqrt(weights.pow(2).sum(dim=(2, 3, 4), keepdim=True) + eps)
        weights = weights * sigma

        # 2. Conv agrupada (groups=B) para aplicar un kernel distinto a cada muestra
        x_grp = x.view(1, B * C_in, H, W)
        w_grp = weights.view(B * self.out_chan, C_in, weights.size(3), weights.size(4))
        return F.conv2d(x_grp, w_grp, padding=self.padding, groups=B).view(B, self.out_chan, H, W)


def path_length_penalty(
    G: StyleGANGenerator, w: torch.Tensor, mean_path_length: float, beta: float = 0.99
) -> tuple[torch.Tensor, float]:
    """Promueve que pasos uniformes en W produzcan cambios de magnitud constante en la imagen."""
    w_req = w.requires_grad_(True)
    fake = G.synthesize(w_req)                                                # [B, 3, H, W]

    noise = torch.randn_like(fake) / (fake.size(2) * fake.size(3)) ** 0.5
    grad = torch.autograd.grad(
        outputs=(fake * noise).sum(), inputs=w_req, create_graph=True, retain_graph=True
    )[0]

    path_lengths = grad.norm(2, dim=1)                                        # [B]
    new_mean = beta * mean_path_length + (1.0 - beta) * path_lengths.mean().item()
    loss_plr = ((path_lengths - new_mean) ** 2).mean()
    return loss_plr, new_mean
