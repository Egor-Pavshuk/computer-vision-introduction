import torch
from .blocks import EncoderBlock, DecoderBlock, Conv2dBlock

class UNet(torch.nn.Module):
    def __init__(self, in_channels=3, num_classes=3):
        super().__init__()

        self.encoder1 = EncoderBlock(in_channels, 64)
        self.encoder2 = EncoderBlock(64, 128)
        self.encoder3 = EncoderBlock(128, 256)
        self.encoder4 = EncoderBlock(256, 512)

        self.conv1 = Conv2dBlock(512, 1024)
        self.conv2 = Conv2dBlock(1024, 1024)

        self.decoder1 = DecoderBlock(1024, 512, 512)
        self.decoder2 = DecoderBlock(512, 256, 256)
        self.decoder3 = DecoderBlock(256, 128, 128)
        self.decoder4 = DecoderBlock(128, 64, 64)

        self.final_conv = torch.nn.Conv2d(64, num_classes, 1)

    
    def forward(self, x):
        skip1, pooled1 = self.encoder1(x)
        skip2, pooled2 = self.encoder2(pooled1)
        skip3, pooled3 = self.encoder3(pooled2)
        skip4, pooled4 = self.encoder4(pooled3)

        conv1 = self.conv1(pooled4)
        conv2 = self.conv2(conv1)

        up1 = self.decoder1(conv2, skip4)
        up2 = self.decoder2(up1, skip3)
        up3 = self.decoder3(up2, skip2)
        up4 = self.decoder4(up3, skip1)

        final = self.final_conv(up4)

        return final