from PIL import Image
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
import torch

class OxfordPetDataset(Dataset):
    def __init__(self, image_dir, mask_dir, split_file, image_transform, mask_transform):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)

        self.image_transform = image_transform
        self.mask_transform = mask_transform

        with open(split_file, "r") as file:
            self.image_names = [
                line.strip().split()[0]
                for line in file
            ]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        image_name = self.image_names[index]

        image_path = (
            self.image_dir /
            f"{image_name}.jpg"
        )

        mask_path = (
            self.mask_dir /
            f"{image_name}.png"
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        mask = Image.open(
            mask_path
        )

        if self.image_transform:
            image = self.image_transform(image)

        if self.mask_transform:
            mask = self.mask_transform(mask)

        mask = np.array(mask)

        mask = (mask == 1).astype(np.int64)

        mask = torch.from_numpy(mask)

        return image, mask