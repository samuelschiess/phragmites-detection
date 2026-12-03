# multilabel_dataset.py
import torch
from torchvision.datasets import ImageFolder

class MultiLabelImageFolder(ImageFolder):
    def __init__(self, root, transform=None, loader=None, ignore_class="background_tiles"):
        if loader is None:
            super().__init__(root, transform=transform)
        else:
            super().__init__(root, transform=transform, loader=loader)
        self.ignore_idx = self.class_to_idx.get(ignore_class, None)
        self.num_plant_classes = len(self.classes) - (1 if self.ignore_idx is not None else 0)

    def __getitem__(self, index):
        img, target_idx = super().__getitem__(index)
        one_hot = torch.zeros(self.num_plant_classes, dtype=torch.float32)
        if target_idx != self.ignore_idx:
            adj_idx = target_idx - 1 if (self.ignore_idx is not None and target_idx > self.ignore_idx) else target_idx
            one_hot[adj_idx] = 1.0
        return img, one_hot