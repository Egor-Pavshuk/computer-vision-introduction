import torch
from .conv import Conv2dBlock

class EncoderBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()

        self.conv1 = Conv2dBlock(in_channels, out_channels, kernel_size, stride, padding)
        self.conv2 = Conv2dBlock(out_channels, out_channels, kernel_size, stride, padding)
        self.pool = torch.nn.MaxPool2d(2)

    def forward(self, x):
        first_conv = self.conv1(x)
        features = self.conv2(first_conv)
        pooled = self.pool(features)
        return features, pooled