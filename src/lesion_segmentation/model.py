
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet34, ResNet34_Weights

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class UNetResNet34(nn.Module):

    def __init__(self, out_channels=4, pretrained=True):

        super().__init__()

        weights = (
            ResNet34_Weights.DEFAULT
            if pretrained else None
        )

        encoder = resnet34(weights=weights)

        # ResNet34 encoder

        self.stem = nn.Sequential(
            encoder.conv1,
            encoder.bn1,
            encoder.relu
        )

        self.pool = encoder.maxpool

        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        # U-Net decoder

        self.center = ConvBlock(512, 512)

        self.up4 = ConvBlock(768, 256)

        self.up3 = ConvBlock(384, 128)

        self.up2 = ConvBlock(192, 64)

        self.up1 = ConvBlock(128, 64)

        self.up0 = ConvBlock(64, 32)

        # Final segmentation layer

        self.final = nn.Conv2d(
            32,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        # Encoder

        x0 = self.stem(x)

        x1 = self.layer1(
            self.pool(x0)
        )

        x2 = self.layer2(x1)

        x3 = self.layer3(x2)

        x4 = self.layer4(x3)

        # Decoder

        z = self.center(x4)

        z = F.interpolate(
            z,
            size=x3.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        z = self.up4(
            torch.cat([z, x3], dim=1)
        )

        z = F.interpolate(
            z,
            size=x2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        z = self.up3(
            torch.cat([z, x2], dim=1)
        )

        z = F.interpolate(
            z,
            size=x1.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        z = self.up2(
            torch.cat([z, x1], dim=1)
        )

        z = F.interpolate(
            z,
            size=x0.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        z = self.up1(
            torch.cat([z, x0], dim=1)
        )

        z = F.interpolate(
            z,
            size=(
                x.shape[-2] // 2,
                x.shape[-1] // 2
            ),
            mode="bilinear",
            align_corners=False
        )

        z = self.up0(z)

        z = F.interpolate(
            z,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        return self.final(z)