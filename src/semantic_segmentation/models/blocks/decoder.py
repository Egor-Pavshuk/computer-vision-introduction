import torch
from .conv import Conv2dBlock

class DecoderBlock(torch.nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.up = torch.nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = Conv2dBlock(skip_channels + out_channels, out_channels, kernel_size=3)
        self.conv2 = Conv2dBlock(out_channels, out_channels, kernel_size=3)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)

        return x