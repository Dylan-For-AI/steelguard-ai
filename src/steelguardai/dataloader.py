"""DataLoader factory: wraps the Dataset with batching and shuffling."""
from pathlib import Path
from torch.utils.data import DataLoader

from src.steelguardai.dataset import SteelGuardDataset
from src.steelguardai.transforms import get_train_transform, get_val_transform


TRAIN_DIR = Path("data/raw/NEU-DET/train/images")
VAL_DIR   = Path("data/raw/NEU-DET/validation/images")

BATCH_SIZE = 32


def get_train_loader() -> DataLoader:
    ds = SteelGuardDataset(TRAIN_DIR, transform=get_train_transform())
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,       # shuffle for training
        num_workers=0,      # 0 for Windows safety; change later if needed
    )


def get_val_loader() -> DataLoader:
    ds = SteelGuardDataset(VAL_DIR, transform=get_val_transform())
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,      # NO shuffle for validation (deterministic eval)
        num_workers=0,
    )