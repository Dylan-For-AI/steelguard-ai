"""Training loop for SteelGuardAI — ResNet18 transfer learning version.

Same training logic as train.py, but uses a pretrained ResNet18 backbone
with a frozen convolutional part and a custom 6-class head.
"""
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from src.steelguardai.dataloader import get_train_loader, get_val_loader
from src.steelguardai.transfer import SteelGuardResNet   # ← CHANGED
from src.steelguardai.train import train_one_epoch, evaluate  # ← REUSE


# --- Configuration ---
NUM_EPOCHS = 10                    # ← was 10, still 10, but faster per epoch
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

SAVE_PATH = MODEL_DIR / "best_model_resnet.pt"   # ← DIFFERENT filename


def main():
    print(f"Device: {DEVICE}")
    print(f"Model:  ResNet18 (frozen backbone)")
    print(f"Epochs: {NUM_EPOCHS}, LR: {LEARNING_RATE}\n")

    # --- Data ---
    train_loader = get_train_loader()
    val_loader = get_val_loader()
    print(f"Train: {len(train_loader.dataset)} images, {len(train_loader)} batches")
    print(f"Val:   {len(val_loader.dataset)} images, {len(val_loader)} batches\n")

    # --- Model, loss, optimizer ---
    model = SteelGuardResNet(num_classes=6, freeze_backbone=True).to(DEVICE)  # ← CHANGED
    criterion = nn.CrossEntropyLoss()
    # Only the head's params are optimized (backbone is frozen)
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

    # --- Training loop ---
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
            torch.save(model.state_dict(), SAVE_PATH)   # ← CHANGED
            print(f"  ⭐ New best val_acc: {val_acc:.3f} — saved to {SAVE_PATH.name}")

    total = time.time() - start
    print(f"\nTraining done in {total/60:.1f} min. Best val_acc: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()