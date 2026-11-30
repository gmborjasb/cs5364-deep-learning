"""Arquitectura Transformer: Multi-Head Attention, Encoder y Decoder."""

import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """Scaled Dot-Product Attention multi-cabeza (Self-Attention y Cross-Attention)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model debe ser divisible entre n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # q_in: [B, L_q, D], kv_in: [B, L_k, D] (si None -> Self-Attention)
        if kv_in is None:
            kv_in = q_in
        B, L_q, _ = q_in.size()
        L_k = kv_in.size(1)

        # Proyección y separación en cabezas: [B, L, D] -> [B, L, H, d_k] -> [B, H, L, d_k]
        q = self.w_q(q_in).view(B, L_q, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(kv_in).view(B, L_k, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(kv_in).view(B, L_k, self.n_heads, self.d_k).transpose(1, 2)

        # Q @ K^T / sqrt(d_k): [B, H, L_q, d_k] @ [B, H, d_k, L_k] -> [B, H, L_q, L_k]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = torch.softmax(scores, dim=-1)                    # [B, H, L_q, L_k]

        # Att @ V -> [B, H, L_q, d_k] -> [B, L_q, H, d_k] -> [B, L_q, D]
        out = (
            torch.matmul(attn, v)
            .transpose(1, 2)
            .contiguous()
            .view(B, L_q, self.d_model)
        )
        return self.w_o(out)                                    # [B, L_q, D]


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, expansion: int = 4) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.ReLU(),
            nn.Linear(expansion * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, src_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # x: [B, L_src, D]
        x = self.norm1(x + self.attention(x, kv_in=x, mask=src_mask))
        x = self.norm2(x + self.ffn(x))
        return x


class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, expansion: int = 4) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        self.cross_attention = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.ReLU(),
            nn.Linear(expansion * d_model, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        encoder_out: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [B, L_tgt, D], encoder_out: [B, L_src, D]
        x = self.norm1(x + self.self_attention(x, kv_in=x, mask=tgt_mask))          # Masked Self-Attention
        x = self.norm2(x + self.cross_attention(x, kv_in=encoder_out, mask=src_mask))  # Cross-Attention
        x = self.norm3(x + self.ffn(x))
        return x


def make_causal_mask(seq_len: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Máscara triangular inferior [1, 1, L, L] para evitar atender tokens futuros."""
    return torch.tril(torch.ones(1, 1, seq_len, seq_len, device=device))
