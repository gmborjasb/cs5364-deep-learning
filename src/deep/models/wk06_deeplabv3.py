"""DeepLabV3+: segmentación semántica con ASPP (Atrous Spatial Pyramid Pooling)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPP(nn.Module):
    """5 ramas multiescala en paralelo: 1x1, atrous (d=6, 12, 18) e image pooling global."""

    def __init__(self, in_chan: int, out_chan: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_chan, out_chan, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_chan, out_chan, kernel_size=3, dilation=6, padding=6, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_chan, out_chan, kernel_size=3, dilation=12, padding=12, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_chan, out_chan, kernel_size=3, dilation=18, padding=18, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.ReLU(inplace=True),
        )
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_chan, out_chan, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, H', W']
        h, w = x.shape[2], x.shape[3]
        out1 = self.conv1(x)
        out2 = self.conv2(x)
        out3 = self.conv3(x)
        out4 = self.conv4(x)
        # Pooling global [B, C_out, 1, 1] -> upsample a [B, C_out, H', W']
        out5 = F.interpolate(self.image_pool(x), size=(h, w), mode="bilinear", align_corners=False)

        return torch.cat([out1, out2, out3, out4, out5], dim=1)  # [B, 5*C_out, H', W']


class DeepLabEncoder(nn.Module):
    def __init__(
        self, backbone: nn.Module, high_chan: int, hidden_chan: int, out_chan: int
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.aspp = ASPP(high_chan, hidden_chan)
        self.proj = nn.Sequential(
            nn.Conv2d(5 * hidden_chan, out_chan, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # backbone -> low_level [B, C_low, H/4, W/4], high_level [B, C_high, H/16, W/16]
        low_level, high_level = self.backbone(x)
        enc_out = self.proj(self.aspp(high_level))              # [B, C_enc, H/16, W/16]
        return low_level, enc_out


class DeepLabDecoder(nn.Module):
    """Fusiona features de bajo nivel (H/4) con la salida del encoder (H/16 -> H/4 -> H)."""

    def __init__(self, chans: list[int], chan_encoder: int) -> None:
        super().__init__()
        # chans: [C_low_in, C_low_proj, C_mid1, C_mid2, num_classes]
        self.conv1 = nn.Sequential(
            nn.Conv2d(chans[0], chans[1], kernel_size=1, bias=False),
            nn.BatchNorm2d(chans[1]),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(chans[1] + chan_encoder, chans[2], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(chans[2]),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(chans[2], chans[3], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(chans[3]),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(chans[3], chans[4], kernel_size=1)

    def forward(
        self, low_level: torch.Tensor, out_encoder: torch.Tensor, target_size: tuple[int, int]
    ) -> torch.Tensor:
        upsample = F.interpolate(
            out_encoder, size=low_level.shape[2:], mode="bilinear", align_corners=False
        )                                                       # [B, C_enc, H/4, W/4]
        x = torch.cat([self.conv1(low_level), upsample], dim=1) # [B, C_low_proj + C_enc, H/4, W/4]
        x = self.conv3(self.conv2(x))
        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return self.classifier(x)                               # [B, num_classes, H, W]


class DeepLabV3Plus(nn.Module):
    def __init__(
        self,
        chans_encoder: tuple[int, int, int],
        chans_decoder: list[int],
        backbone: nn.Module,
    ) -> None:
        super().__init__()
        high_chan, hidden_chan, out_chan = chans_encoder
        self.encoder = DeepLabEncoder(backbone, high_chan, hidden_chan, out_chan)
        self.decoder = DeepLabDecoder(chans_decoder, out_chan)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, H, W] -> [B, num_classes, H, W]
        low_level, enc_out = self.encoder(x)
        return self.decoder(low_level, enc_out, target_size=(x.shape[2], x.shape[3]))
