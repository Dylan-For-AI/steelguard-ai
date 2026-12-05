"""Sanity check: do our DataLoaders actually produce valid batches?"""
import torch
from collections import Counter

from src.steelguardai.dataloader import get_train_loader, get_val_loader


def inspect_loader(name: str, loader):
    images, labels = next(iter(loader))
    print(f"\n=== {name} ===")
    print(f"Batch images shape: {tuple(images.shape)}")
    print(f"Batch labels shape: {tuple(labels.shape)}")
    print(f"Images dtype:       {images.dtype}")
    print(f"Labels dtype:       {labels.dtype}")
    print(f"Images min/max:     {images.min():.3f} / {images.max():.3f}")
    print(f"Unique labels in batch: {sorted(set(labels.tolist()))}")
    print(f"Total size of loader:   {len(loader.dataset)}")
    print(f"Number of batches:      {len(loader)}")


train_loader = get_train_loader()
val_loader   = get_val_loader()

inspect_loader("TRAIN", train_loader)
inspect_loader("VALIDATION", val_loader)