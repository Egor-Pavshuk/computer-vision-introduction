import torch
from .unet import UNet
from ..engine.enums import ModelMode
from..configs import CHECKPOINT_NAME

class ModelFactory():
    def __init__(self, mode, device, loss="CrossEntropyLoss"):
        if mode == ModelMode.TRAIN:
            self.model = UNet(
                in_channels=3,
                num_classes=3,
            ).to(device)
        else:
            self.model = UNet().to(device)
            checkpoint = torch.load(f"{loss}_checkpoint", map_location=device)
            self.model.load_state_dict(checkpoint[CHECKPOINT_NAME])
            self.model.eval()

    def get_model(self):
        return self.model