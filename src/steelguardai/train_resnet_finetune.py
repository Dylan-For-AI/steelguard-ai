"""Fine-tune the full ResNet18 (backbone unfrozen).

Difference vs train_resnet.py:
    - freeze_backbone=False: backbone weights are now trainable
    - LEARNING_RATE = 1e-4 (100x lower than feature extraction)
    - NUM_EPOCHS = 5 (fewer, because each epoch is ~3x slower on CPU)
    - Different save path: best_model_resnet_ft.pt
"""
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from src.steelguardai.dataloader import get_train_loader, get_val_loader
from src.steelguardai.transfer import SteelGuardResNet
from src.steelguardai.train import train_one_epoch, evaluate


NUM_EPOCHS = 5
LEARNING_RATE = 1e-4                    # ← critical: 100x lower
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

SAVE_PATH = MODEL_DIR / "best_model_resnet_ft.pt"   # ← new filename, don't overwrite frozen version


def main():
    print(f"Device: {DEVICE}")
    print(f"Model:  ResNet18 (FULL fine-tune)")
    print(f"Epochs: {NUM_EPOCHS}, LR: {LEARNING_RATE}\n")

    train_loader = get_train_loader()
    val_loader = get_val_loader()
    print(f"Train: {len(train_loader.dataset)} images, {len(train_loader)} batches")
    print(f"Val:   {len(val_loader.dataset)} images, {len(val_loader)} batches\n")

    # Key change: freeze_backbone=False
    model = SteelGuardResNet(num_classes=6, freeze_backbone=False).to(DEVICE)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_trainable:,}\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    start = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:2d}/{NUM_EPOCHS} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} | "
            f"{elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  ⭐ New best val_acc: {val_acc:.3f} — saved to {SAVE_PATH.name}")

    total = time.time() - start
    print(f"\nFine-tune done in {total/60:.1f} min. Best val_acc: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()