"""Bloques arquitectónicos estilo YOLO moderno: Conv, Bottleneck, C3K, C3K2, SPPF y PSA."""

import math
import torch
import torch.nn as nn


class Conv(nn.Module):
    """Bloque estándar CBS: Conv2d + BatchNorm2d + SiLU."""

    def __init__(
        self, in_chan: int, out_chan: int, k: int = 1, p: int = 0, s: int = 1
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_chan, out_chan, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Bottleneck(nn.Module):
    def __init__(self, in_chan: int, shortcut: bool = True) -> None:
        super().__init__()
        self.shortcut = shortcut
        self.conv = nn.Sequential(
            Conv(in_chan, in_chan, k=3, p=1),
            Conv(in_chan, in_chan, k=3, p=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return x + out if self.shortcut else out                # [B, C, H, W]


class C3K(nn.Module):
    """Concatena la entrada con n Bottlenecks secuenciales y proyecta con Conv 1x1."""

    def __init__(self, in_chan: int, k: int = 3, p: int = 1, n: int = 4) -> None:
        super().__init__()
        self.conv = Conv(in_chan, in_chan, k=k, p=p)
        self.bottle = nn.ModuleList([Bottleneck(in_chan) for _ in range(n)])
        self.conv_out = Conv((n + 1) * in_chan, in_chan, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)                                      # [B, C, H, W]
        out_list = [out]
        for block in self.bottle:
            out = block(out)
            out_list.append(out)
        # [B, (n + 1)*C, H, W] -> [B, C, H, W]
        return self.conv_out(torch.cat(out_list, dim=1))


class C3K2(nn.Module):
    """Bloque CSP: divide los canales en dos mitades y procesa solo una rama con C3K."""

    def __init__(self, in_chan: int, n: int = 2) -> None:
        super().__init__()
        assert in_chan % 2 == 0, "in_chan debe ser par"
        half = in_chan // 2
        self.conv1 = Conv(in_chan, in_chan, k=1, p=0)
        self.bottle = nn.Sequential(*[C3K(half, k=3, p=1, n=2) for _ in range(n)])
        self.conv2 = Conv(in_chan, in_chan, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.conv1(x).chunk(2, dim=1)                    # 2 x [B, C/2, H, W]
        out = torch.cat([a, self.bottle(b)], dim=1)             # [B, C, H, W]
        return self.conv2(out)


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast: encadena 3 MaxPool 5x5 para contexto multiescala."""

    def __init__(self, in_chan: int) -> None:
        super().__init__()
        self.conv1 = Conv(in_chan, in_chan, k=1, p=0)
        self.max_pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.conv2 = Conv(4 * in_chan, in_chan, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.conv1(x)
        y1 = self.max_pool(y0)                                  # Campo receptivo 5x5
        y2 = self.max_pool(y1)                                  # Campo receptivo 9x9
        y3 = self.max_pool(y2)                                  # Campo receptivo 13x13
        return self.conv2(torch.cat([y0, y1, y2, y3], dim=1))   # [B, 4*C, H, W] -> [B, C, H, W]


class Attention(nn.Module):
    """Atención espacial multi-cabeza + rama posicional convolucional 3x3 sobre V."""

    def __init__(self, in_chan: int, n_heads: int) -> None:
        super().__init__()
        assert in_chan % n_heads == 0, "in_chan debe ser divisible entre n_heads"
        self.in_chan = in_chan
        self.n_heads = n_heads
        self.d_k = in_chan // n_heads

        self.conv1 = Conv(in_chan, in_chan, k=1, p=0)
        self.qkv = nn.Linear(in_chan, 3 * in_chan)
        self.pe_conv = Conv(in_chan, in_chan, k=3, p=1)
        self.proj = Conv(in_chan, in_chan, k=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        x = self.conv1(x)
        B, C, H, W = x.size()
        L = H * W

        # Aplanar a tokens: [B, C, H, W] -> [B, L, C]
        tokens = x.view(B, C, L).transpose(1, 2)
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)             # 3 x [B, L, C]
        v_map = v.transpose(1, 2).contiguous().view(B, C, H, W) # [B, C, H, W]

        # Separar en cabezas: [B, L, C] -> [B, H_heads, L, d_k]
        q = q.view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        # Q @ K^T -> [B, H_heads, L, L] -> Att @ V -> [B, C, H, W]
        att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_k), dim=-1)
        out_attn = (
            torch.matmul(att, v)
            .transpose(1, 2)
            .contiguous()
            .view(B, L, C)
            .transpose(1, 2)
            .contiguous()
            .view(B, C, H, W)
        )
        return self.proj(out_attn + self.pe_conv(v_map))        # [B, C, H, W]


class PSABlock(nn.Module):
    """Position-Sensitive Attention Block: Attention + FFN con conexiones residuales."""

    def __init__(self, in_chan: int, n_heads: int = 4, ffn_expansion: int = 2) -> None:
        super().__init__()
        self.attn = Attention(in_chan, n_heads=n_heads)
        self.ffn = nn.Sequential(
            Conv(in_chan, in_chan * ffn_expansion, k=1, p=0),
            nn.Conv2d(in_chan * ffn_expansion, in_chan, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_chan),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)                                    # [B, C, H, W]
        x = x + self.ffn(x)                                     # [B, C, H, W]
        return x
