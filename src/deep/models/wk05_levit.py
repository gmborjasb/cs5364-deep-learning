"""LeViT: Vision Transformer híbrido (CNN stem + atención con downsampling jerárquico)."""

import math
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_chan: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_chan, 2 * in_chan, kernel_size=1),
            nn.BatchNorm2d(2 * in_chan),
            nn.Hardswish(),
            nn.Conv2d(2 * in_chan, in_chan, kernel_size=1),
            nn.BatchNorm2d(in_chan),
            nn.Hardswish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)                        # [B, C, H, W]


class ConvBlock(nn.Module):
    def __init__(self, in_chan: int, out_chan: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_chan),
            nn.Hardswish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)                            # [B, C_out, H/2, W/2]


class ConvPatchEmbedding(nn.Module):
    """Stem convolucional: reduce resolución espacial 16x ([B, 3, 224, 224] -> [B, 256, 14, 14])."""

    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(3, 32),       # 224 -> 112
            ConvBlock(32, 64),      # 112 -> 56
            ConvBlock(64, 128),     # 56  -> 28
            ConvBlock(128, 256),    # 28  -> 14
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionHeads(nn.Module):
    """Atención multi-cabeza con bias posicional aprendible [1, H, L_q, L_k]."""

    def __init__(self, n_heads: int, l_q: int, l_k: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, n_heads, l_q, l_k))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q: [B, H, L_q, d_k], k: [B, H, L_k, d_k], v: [B, H, L_k, d_v]
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # [B, H, L_q, L_k]
        attn = torch.softmax(scores + self.bias, dim=-1)
        return torch.matmul(attn, v)                                     # [B, H, L_q, d_v]


class RegAttentionBlock(nn.Module):
    """Bloque de atención regular (preserva H x W y C)."""

    def __init__(
        self, n_chan: int, n_heads: int, hw: int, dim_k: int = 16, dim_v: int = 32
    ) -> None:
        super().__init__()
        self.n_heads, self.dim_k, self.dim_v = n_heads, dim_k, dim_v

        self.conv_q = nn.Sequential(nn.Conv2d(n_chan, n_heads * dim_k, 1), nn.BatchNorm2d(n_heads * dim_k))
        self.conv_k = nn.Sequential(nn.Conv2d(n_chan, n_heads * dim_k, 1), nn.BatchNorm2d(n_heads * dim_k))
        self.conv_v = nn.Sequential(nn.Conv2d(n_chan, n_heads * dim_v, 1), nn.BatchNorm2d(n_heads * dim_v))
        self.attention = AttentionHeads(n_heads, hw, hw)
        self.projection = nn.Sequential(
            nn.Hardswish(),
            nn.Conv2d(n_heads * dim_v, n_chan, 1),
            nn.BatchNorm2d(n_chan),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        B, _, H, W = x.size()
        L = H * W

        # [B, H_heads*d, H, W] -> [B, H_heads, d, L] -> [B, H_heads, L, d]
        q = self.conv_q(x).view(B, self.n_heads, self.dim_k, L).transpose(-1, -2)
        k = self.conv_k(x).view(B, self.n_heads, self.dim_k, L).transpose(-1, -2)
        v = self.conv_v(x).view(B, self.n_heads, self.dim_v, L).transpose(-1, -2)

        # Atención [B, H_heads, L, d_v] -> mapa 2D [B, H_heads*d_v, H, W]
        out = self.attention(q, k, v)
        out = out.transpose(-1, -2).contiguous().view(B, self.n_heads * self.dim_v, H, W)
        return x + self.projection(out)                 # [B, C, H, W]


class DownAttentionBlock(nn.Module):
    """Atención con downsampling en Q (ceil(H/2) x ceil(W/2)) atendiendo sobre K, V (H x W)."""

    def __init__(
        self,
        n_chan: int,
        n_heads: int,
        h_in: int,
        w_in: int,
        out_chan: int,
        dim_k: int = 16,
        dim_v: int = 32,
    ) -> None:
        super().__init__()
        self.n_heads, self.dim_k, self.dim_v = n_heads, dim_k, dim_v
        l_q = math.ceil(h_in / 2) * math.ceil(w_in / 2)
        l_k = h_in * w_in

        self.conv_k = nn.Sequential(nn.Conv2d(n_chan, n_heads * dim_k, 1), nn.BatchNorm2d(n_heads * dim_k))
        self.conv_q = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True),
            nn.Conv2d(n_chan, n_heads * dim_k, 1),
            nn.BatchNorm2d(n_heads * dim_k),
        )
        self.conv_v = nn.Sequential(nn.Conv2d(n_chan, n_heads * dim_v, 1), nn.BatchNorm2d(n_heads * dim_v))
        self.attention = AttentionHeads(n_heads, l_q, l_k)
        self.projection = nn.Sequential(
            nn.Hardswish(),
            nn.Conv2d(n_heads * dim_v, out_chan, 1),
            nn.BatchNorm2d(out_chan),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, H, W]
        B, _, H, W = x.size()
        q_map = self.conv_q(x)                          # [B, H_heads*d_k, H_out, W_out]
        H_out, W_out = q_map.size(2), q_map.size(3)

        q = q_map.view(B, self.n_heads, self.dim_k, H_out * W_out).transpose(-1, -2)
        k = self.conv_k(x).view(B, self.n_heads, self.dim_k, H * W).transpose(-1, -2)
        v = self.conv_v(x).view(B, self.n_heads, self.dim_v, H * W).transpose(-1, -2)

        out = self.attention(q, k, v)                   # [B, H_heads, H_out*W_out, d_v]
        out = out.transpose(-1, -2).contiguous().view(B, self.n_heads * self.dim_v, H_out, W_out)
        return self.projection(out)                     # [B, C_out, H_out, W_out]


class LeViT(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv_embed = ConvPatchEmbedding()
        self.stage1 = nn.Sequential(*[nn.Sequential(RegAttentionBlock(256, 4, hw=14 * 14), MLP(256)) for _ in range(4)])
        self.down1 = DownAttentionBlock(256, 8, h_in=14, w_in=14, out_chan=384)
        self.stage2 = nn.Sequential(*[nn.Sequential(RegAttentionBlock(384, 6, hw=7 * 7), MLP(384)) for _ in range(4)])
        self.down2 = DownAttentionBlock(384, 12, h_in=7, w_in=7, out_chan=512)
        self.stage3 = nn.Sequential(*[nn.Sequential(RegAttentionBlock(512, 8, hw=4 * 4), MLP(512)) for _ in range(4)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_embed(x)  # [B, 256, 14, 14]
        x = self.stage1(x)      # [B, 256, 14, 14]
        x = self.down1(x)       # [B, 384, 7, 7]
        x = self.stage2(x)      # [B, 384, 7, 7]
        x = self.down2(x)       # [B, 512, 4, 4]
        x = self.stage3(x)      # [B, 512, 4, 4]
        x = self.pool(x).flatten(1)
        return self.classifier(x)  # [B, num_classes]
