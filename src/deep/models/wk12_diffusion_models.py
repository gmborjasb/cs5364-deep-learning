"""Modelos de Difusión: scheduler lineal, entrenamiento DDPM y muestreo DDPM / DDIM."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DDPMScheduler:
    """Programador lineal de varianzas beta_t para el proceso forward q(x_t | x_0)."""

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str | torch.device = "cpu",
    ) -> None:
        self.timesteps = timesteps
        self.device = torch.device(device)

        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device)  # [T]
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)                           # alpha_bar_t
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def add_noise(
        self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        # x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
        # x_0, noise: [B, C, H, W] | t: [B]
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_alpha * x_0 + sqrt_one_minus * noise


# === Entrenamiento DDPM ===

def train_ddpm_step(
    model: nn.Module,
    scheduler: DDPMScheduler,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
) -> float:
    model.train()
    images = images.to(scheduler.device)
    B = images.size(0)

    t = torch.randint(0, scheduler.timesteps, (B,), device=scheduler.device).long()
    noise = torch.randn_like(images)                        # eps ~ N(0, I)
    x_t = scheduler.add_noise(images, t, noise)             # [B, C, H, W]

    optimizer.zero_grad()
    pred_noise = model(x_t, t)
    loss = F.mse_loss(pred_noise, noise)
    loss.backward()
    optimizer.step()
    return loss.item()


# === Muestreo inverso DDPM (T pasos estocásticos) ===

@torch.no_grad()
def generate_ddpm(
    model: nn.Module, scheduler: DDPMScheduler, image_shape: tuple[int, ...]
) -> torch.Tensor:
    model.eval()
    device = scheduler.device
    x = torch.randn(image_shape, device=device)             # x_T ~ N(0, I)

    for t_idx in reversed(range(scheduler.timesteps)):
        t = torch.full((image_shape[0],), t_idx, device=device, dtype=torch.long)
        pred_noise = model(x, t)

        alpha = scheduler.alphas[t_idx]
        alpha_bar = scheduler.alphas_cumprod[t_idx]
        beta = scheduler.betas[t_idx]

        # Media inversa mu_theta(x_t, t)
        mean = (1.0 / torch.sqrt(alpha)) * (
            x - (beta / torch.sqrt(1.0 - alpha_bar)) * pred_noise
        )
        # Ruido estocástico solo para t > 0
        x = mean + torch.sqrt(beta) * torch.randn_like(x) if t_idx > 0 else mean

    return x


# === Muestreo acelerado DDIM (eta=0 determinista, eta=1 estocástico) ===

@torch.no_grad()
def generate_ddim(
    model: nn.Module,
    scheduler: DDPMScheduler,
    image_shape: tuple[int, ...],
    ddim_steps: int = 50,
    eta: float = 0.0,
) -> torch.Tensor:
    model.eval()
    device = scheduler.device
    x = torch.randn(image_shape, device=device)

    step_ratio = max(1, scheduler.timesteps // ddim_steps)
    timesteps = list(reversed(range(0, scheduler.timesteps, step_ratio)))

    for i in range(len(timesteps) - 1):
        t_curr, t_prev = timesteps[i], timesteps[i + 1]
        t_tensor = torch.full((image_shape[0],), t_curr, device=device, dtype=torch.long)
        pred_noise = model(x, t_tensor)

        alpha_bar_curr = scheduler.alphas_cumprod[t_curr]
        alpha_bar_prev = scheduler.alphas_cumprod[t_prev]

        # 1. Estimación de x_0 limpio
        pred_x0 = (x - torch.sqrt(1.0 - alpha_bar_curr) * pred_noise) / torch.sqrt(alpha_bar_curr)

        # 2. Varianza controlada por eta
        if eta > 0.0:
            sigma_t = eta * torch.sqrt(
                ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_curr))
                * (1.0 - alpha_bar_curr / alpha_bar_prev)
            )
            z = torch.randn_like(x)
        else:
            sigma_t = torch.tensor(0.0, device=device)
            z = torch.zeros_like(x)

        # 3. Paso hacia x_{t_prev}
        dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma_t**2, min=0.0)) * pred_noise
        x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma_t * z

    return x
