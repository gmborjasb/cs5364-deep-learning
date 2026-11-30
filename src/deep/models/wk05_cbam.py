"""CBAM (Convolutional Block Attention Module): Atención de Canal + Atención Espacial."""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """¿Qué canales son relevantes? Produce pesos [B, C, 1, 1]."""

    def __init__(self, n_chan: int, reduction_ratio: int = 4) -> None:
        super().__init__()
        hidden = max(1, n_chan // reduction_ratio)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # MLP compartido implementado con Conv 1x1
        self.mlp = nn.Sequential(
            nn.Conv2d(n_chan, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, n_chan, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> avg/max: [B, C, 1, 1]
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return torch.sigmoid(avg_out + max_out)         # [B, C, 1, 1]


class SpatialAttention(nn.Module):
    """¿Dónde están las regiones relevantes? Produce mapa [B, 1, H, W]."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Agregación sobre el eje de canales C (dim=1) -> [B, 1, H, W]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)

        cat = torch.cat([avg_pool, max_pool], dim=1)    # [B, 2, H, W]
        return torch.sigmoid(self.conv(cat))            # [B, 1, H, W]


class CBAM(nn.Module):
    def __init__(self, n_chan: int, reduction_ratio: int = 4, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(n_chan, reduction_ratio=reduction_ratio)
        self.spatial = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        x = x * self.channel(x)                         # Broadcasting [B, C, 1, 1]
        x = x * self.spatial(x)                         # Broadcasting [B, 1, H, W]
        return x
