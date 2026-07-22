from .unet import UNet

class ModelFactory():
    def __init__(self, mode, device):
        if mode == "train":
            self.model = UNet(
                in_channels=1,
                num_classes=2,
            ).to(device)
        else:
            pass

    def get_model(self):
        return self.model