import torch
import torchvision.transforms as T
from torch.utils.data import random_split
from .dataset import OxfordPetDataset
from ..configs import MASK_DATA_PATH, IMAGES_DATA_PATH, TRAINVAL_SPLIT_PATH, TEST_SPLIT_PATH

class DataLoader():
    def __init__(self, batch_size):
        self.batch_size = batch_size

    image_transform = T.Compose([
                T.Resize((256, 256),
                    interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(),
            ])
    
    mask_transform = T.Compose([
        T.Resize((256, 256),
            interpolation=T.InterpolationMode.NEAREST),
    ])

    def load_train_val_datasets(self):
        full_dataset = OxfordPetDataset(IMAGES_DATA_PATH, MASK_DATA_PATH, TRAINVAL_SPLIT_PATH, self.image_transform, self.mask_transform)

        generator = torch.Generator().manual_seed(42)

        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

        return train_dataset, val_dataset

    def load_test_dataset(self):
        test_dataset = OxfordPetDataset(IMAGES_DATA_PATH, MASK_DATA_PATH, TEST_SPLIT_PATH, self.image_transform, self.mask_transform)

        return test_dataset

    def create_data_loaders(self):
        train_dataset, val_dataset = self.load_train_val_datasets()
        test_dataset = self.load_test_dataset()

        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)

        return train_loader, val_loader, test_loader