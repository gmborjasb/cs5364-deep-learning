"""Flow Matching: OT-CFM, Rectified Flow y muestreo ODE (RK4 y torchdiffeq)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchdiffeq


# === 1. Optimal Transport Conditional Flow Matching (OT-CFM) ===

def ot_psi_t(
    x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, sigma_min: float = 0.01
) -> torch.Tensor:
    # Trayectoria: psi_t = (1 - (1 - sigma_min) * t) * x0 + t * x1
    return (1.0 - (1.0 - sigma_min) * t) * x0 + t * x1


def ot_u_target(
    xt: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, sigma_min: float = 0.01
) -> torch.Tensor:
    # Campo vectorial objetivo condicional u_t(x_t | x_1)
    denom = 1.0 - (1.0 - sigma_min) * t
    return (x1 - (1.0 - sigma_min) * xt) / denom


def train_ot_cfm_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x1: torch.Tensor,
    sigma_min: float = 0.01,
) -> float:
    model.train()
    B = x1.size(0)
    x0 = torch.randn_like(x1)                           # Ruido inicial [B, C, H, W]
    t = torch.rand(B, 1, 1, 1, device=x1.device)        # t ~ U[0, 1]

    xt = ot_psi_t(x0, x1, t, sigma_min)
    ut = ot_u_target(xt, x1, t, sigma_min)
    vt = model(xt, t.view(-1))

    loss = F.mse_loss(vt, ut)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


# === 2. Rectified Flow ===
# Trayectoria recta: x_t = (1 - t) * x_0 + t * x_1
# Despejando x_0:    u_t = x_1 - x_0 = (x_1 - x_t) / (1 - t)

def rectified_psi_t(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (1.0 - t) * x0 + t * x1


def rectified_u_target(
    xt: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    return (x1 - xt) / torch.clamp(1.0 - t, min=eps)


def train_rectified_flow_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, x1: torch.Tensor
) -> float:
    model.train()
    B = x1.size(0)
    x0 = torch.randn_like(x1)
    t = torch.rand(B, 1, 1, 1, device=x1.device)

    xt = rectified_psi_t(x0, x1, t)
    ut = rectified_u_target(xt.detach(), x1, t)
    vt = model(xt, t.view(-1))

    loss = F.mse_loss(vt, ut)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()


# === 3. Muestreo ODE (dx/dt = v_theta(x, t) desde t=0 hasta t=1) ===

@torch.no_grad()
def sample_rk4(
    model: nn.Module,
    shape: tuple[int, ...],
    n_steps: int = 50,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Integración Runge-Kutta de orden 4 (paso fijo h = 1 / n_steps)."""
    model.eval()
    x = torch.randn(shape, device=device)
    h = 1.0 / n_steps

    for n in range(n_steps):
        t_val = n * h
        t = torch.full((shape[0],), t_val, device=device)

        k1 = model(x, t)
        k2 = model(x + 0.5 * h * k1, torch.full_like(t, t_val + 0.5 * h))
        k3 = model(x + 0.5 * h * k2, torch.full_like(t, t_val + 0.5 * h))
        k4 = model(x + h * k3, torch.full_like(t, t_val + h))
        x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return x.clamp(-1.0, 1.0)


@torch.no_grad()
def sample_ode_int(
    model: nn.Module,
    shape: tuple[int, ...],
    n_steps: int = 50,
    method: str = "rk4",
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    model.eval()
    x0 = torch.randn(shape, device=device)
    timesteps = torch.linspace(0.0, 1.0, n_steps + 1, device=device)

    ode_func = lambda t, x: model(x, t.expand(x.size(0)))
    trajectory = torchdiffeq.odeint(ode_func, x0, timesteps, method=method)
    return trajectory[-1]                               # Estado final en t = 1
