"""DETR (DEtection TRansformer): detección de objetos End-to-End con Transformers."""

import torch
import torch.nn as nn


class DETREncoderLayer(nn.Module):
    """En DETR el positional encoding se suma solo a Q y K (no a V)."""

    def __init__(self, d_model: int, n_heads: int, dim_ffn: int = 2048) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ffn),
            nn.ReLU(inplace=True),
            nn.Linear(dim_ffn, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pos_encoding: torch.Tensor) -> torch.Tensor:
        # x, pos_encoding: [B, H*W, D]
        q = k = x + pos_encoding
        attn_out, _ = self.attention(query=q, key=k, value=x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


class DETRDecoderLayer(nn.Module):
    """Self-Attention entre object queries + Cross-Attention contra features del encoder."""

    def __init__(self, d_model: int, n_heads: int, dim_ffn: int = 2048) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ffn),
            nn.ReLU(inplace=True),
            nn.Linear(dim_ffn, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        pos_encoding: torch.Tensor,
        query_pos: torch.Tensor,
        encoder_out: torch.Tensor,
    ) -> torch.Tensor:
        # tgt, query_pos: [B, N_q, D] | encoder_out, pos_encoding: [B, H*W, D]
        q = k = tgt + query_pos
        out1, _ = self.self_attn(query=q, key=k, value=tgt)
        tgt = self.norm1(tgt + out1)

        out2, _ = self.cross_attn(
            query=tgt + query_pos,
            key=encoder_out + pos_encoding,
            value=encoder_out,
        )
        tgt = self.norm2(tgt + out2)
        tgt = self.norm3(tgt + self.ffn(tgt))
        return tgt


class DETR(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        backbone_channels: int,
        pos_encoding: nn.Module,
        d_model: int,
        n_heads: int,
        n_classes: int,
        num_queries: int = 100,
        n_bounding: int = 4,
        dim_ffn: int = 2048,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.input_proj = nn.Conv2d(backbone_channels, d_model, kernel_size=1)
        self.pos_encoding = pos_encoding
        self.query_embed = nn.Embedding(num_queries, d_model)

        self.encoder = DETREncoderLayer(d_model, n_heads, dim_ffn=dim_ffn)
        self.decoder = DETRDecoderLayer(d_model, n_heads, dim_ffn=dim_ffn)

        # Cajas normalizadas [cx, cy, w, h] y clases (+1 clase "sin objeto")
        self.bbox_head = nn.Sequential(
            nn.Linear(d_model, dim_ffn),
            nn.ReLU(inplace=True),
            nn.Linear(dim_ffn, n_bounding),
        )
        self.class_head = nn.Sequential(
            nn.Linear(d_model, dim_ffn),
            nn.ReLU(inplace=True),
            nn.Linear(dim_ffn, n_classes + 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 3, H_img, W_img] -> feat: [B, D, H, W]
        B = x.size(0)
        feat = self.input_proj(self.backbone(x))
        pos = self.pos_encoding(feat)

        # Aplanar mapa espacial a secuencia: [B, D, H, W] -> [B, H*W, D]
        src = feat.flatten(2).transpose(1, 2)
        pos_seq = pos.flatten(2).transpose(1, 2)

        memory = self.encoder(src, pos_seq)                                # [B, H*W, D]
        query_pos = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1) # [B, N_q, D]
        hs = self.decoder(torch.zeros_like(query_pos), pos_seq, query_pos, memory)

        pred_boxes = torch.sigmoid(self.bbox_head(hs))                     # [B, N_q, 4]
        pred_logits = self.class_head(hs)                                  # [B, N_q, C + 1]
        return pred_boxes, pred_logits
