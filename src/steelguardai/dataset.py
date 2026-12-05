"""Custom Dataset for NEU-DET: loads images and returns (tensor, label)."""
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}


class SteelGuardDataset(Dataset):
    """Loads images from a class-folder structure.

    Expected structure:
        root_dir/
            crazing/*.jpg
            inclusion/*.jpg
            ...
    """

    def __init__(self, root_dir: str | Path, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        # Walk all class folders and collect (image_path, label) pairs
        self.samples: list[tuple[Path, int]] = []
        for class_name in CLASSES:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    self.samples.append((img_path, CLASS_TO_IDX[class_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")  # ensure 3 channels
        if self.transform:
            img = self.transform(img)
        return img, label