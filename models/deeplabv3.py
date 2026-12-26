import torch
import torch.nn.functional as F
from torch import nn

# ==================== DeepLabV3+ (Pure PyTorch) ====================


class ASPPConv(nn.Module):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ASPPPooling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        size = x.shape[-2:]
        x = self.relu(self.bn(self.conv(self.gap(x))))
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    def __init__(self, in_channels, atrous_rates=(6, 12, 18)):
        super().__init__()
        out_ch = 256
        modules = [ASPPConv(in_channels, out_ch, r) for r in atrous_rates]
        modules.append(ASPPPooling(in_channels, out_ch))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x):
        res = [conv(x) for conv in self.convs]
        return self.project(torch.cat(res, dim=1))


class MobileNetV2Encoder(nn.Module):
    """Упрощенный энкодер на базе инвертированных остаточных блоков"""

    def __init__(self):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )

        # Low-level features (для skip connection декодера)
        self.low_level = nn.Sequential(
            self._inv_res(32, 16, 1), self._inv_res(16, 24, 2), self._inv_res(24, 24, 1)
        )

        # High-level features (для ASPP)
        blocks = [
            self._inv_res(24, 32, 2),
            self._inv_res(32, 32, 1),
            self._inv_res(32, 64, 2),
            self._inv_res(64, 64, 1),
            self._inv_res(64, 64, 1),
            self._inv_res(64, 96, 2),
            self._inv_res(96, 96, 1),
            self._inv_res(96, 96, 1),
        ]
        self.high_level = nn.Sequential(*blocks)

    def _inv_res(self, in_ch, out_ch, stride):
        exp_ch = in_ch * 6
        layers = [
            nn.Conv2d(in_ch, exp_ch, 1, bias=False),
            nn.BatchNorm2d(exp_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(
                exp_ch, exp_ch, 3, stride=stride, padding=1, groups=exp_ch, bias=False
            ),
            nn.BatchNorm2d(exp_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(exp_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if stride == 1 and in_ch == out_ch:
            # Shortcut connection для residual block
            return nn.Sequential(*layers)
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.initial(x)
        low = self.low_level(x)  # /4 resolution, 24 channels
        high = self.high_level(low)  # /32 resolution, 96 channels
        return low, high


class DeepLabDecoder(nn.Module):
    def __init__(self, low_ch=24, aspp_ch=256):
        super().__init__()
        self.low_proj = nn.Sequential(
            nn.Conv2d(low_ch, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(aspp_ch + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, 1, 1),
        )

    def forward(self, low_feat, high_feat):
        high_up = F.interpolate(
            high_feat, size=low_feat.shape[-2:], mode="bilinear", align_corners=False
        )
        low_proj = self.low_proj(low_feat)
        x = torch.cat([high_up, low_proj], dim=1)
        x = self.classifier(x)
        return F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)


class DeepLabV3Plus(nn.Module):
    def __init__(self, in_channels=3, num_classes=1):
        super().__init__()
        self.encoder = MobileNetV2Encoder()
        self.aspp = ASPP(in_channels=96, atrous_rates=(6, 12, 18))
        self.decoder = DeepLabDecoder(low_ch=24, aspp_ch=256)

    def forward(self, x):
        low_feat, high_feat = self.encoder(x)
        aspp_out = self.aspp(high_feat)
        return self.decoder(low_feat, aspp_out)
