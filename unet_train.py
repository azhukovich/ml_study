import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Базовый блок: две свертки 3x3 + BatchNorm + ReLU"""
    
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """Классическая архитектура U-Net для бинарной сегментации"""
    
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()

        # === ENCODER (Downsampling path) ===
        self.encoder1 = DoubleConv(in_channels, 64)   # 256 -> 128
        self.encoder2 = DoubleConv(64, 128)           # 128 -> 64
        self.encoder3 = DoubleConv(128, 256)          # 64 -> 32
        self.encoder4 = DoubleConv(256, 512)          # 32 -> 16
        
        # === BOTTLENECK ===
        self.bottleneck = DoubleConv(512, 1024)       # 16 -> 16
        
        # === DECODER (Upsampling path) ===
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.decoder4 = DoubleConv(1024, 512)         # 16+16 -> 32
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder3 = DoubleConv(512, 256)          # 32+32 -> 64
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(256, 128)          # 64+64 -> 128
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(128, 64)           # 128+128 -> 256
        
        # === OUTPUT ===
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        
        # Общий пулинг для энкодера
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        # Encoder: сохраняем фичи для skip-connections
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))
        
        # Bottleneck: самое глубокое представление
        bottleneck = self.bottleneck(self.pool(enc4))
        
        # Decoder: апсемплинг + конкатенация с encoder'ом
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)  # Skip connection
        dec4 = self.decoder4(dec4)
        
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)  # Skip connection
        dec3 = self.decoder3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)  # Skip connection
        dec2 = self.decoder2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)  # Skip connection
        dec1 = self.decoder1(dec1)
        
        return self.final_conv(dec1)