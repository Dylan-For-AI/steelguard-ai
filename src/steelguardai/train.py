"""Training loop for SteelGuardAI baseline CNN."""
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from src.steelguardai.dataloader import get_train_loader, get_val_loader
from src.steelguardai.model import SteelGuardCNN


# --- Configuration ---
NUM_EPOCHS = 3
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one full pass over the training set. Returns (loss, accuracy)."""
    model.train()  # enables dropout + batchnorm (if present) in training mode

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        # 1. Forward pass
        logits = model(images)
        loss = criterion(logits, labels)

        # 2. Backward pass + weight update
        optimizer.zero_grad()   # reset gradients from previous step
        loss.backward()         # compute gradients
        optimizer.step()        # update weights

        # 3. Track metrics
        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)   # pick the class with the highest logit
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()  # disables gradient tracking — faster, no memory buildup
def evaluate(model, loader, criterion, device):
    """Run one pass over the validation set. Returns (loss, accuracy)."""
    model.eval()  # disables dropout

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def main():
    print(f"Device: {DEVICE}")
    print(f"Epochs: {NUM_EPOCHS}, LR: {LEARNING_RATE}\n")

    # --- Data ---
    train_loader = get_train_loader()
    val_loader = get_val_loader()
    print(f"Train: {len(train_loader.dataset)} images, {len(train_loader)} batches")
    print(f"Val:   {len(val_loader.dataset)} images, {len(val_loader)} batches\n")

    # --- Model, loss, optimizer ---
    model = SteelGuardCNN(num_classes=6).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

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

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_DIR / "best_model.pt")
            print(f"  ⭐ New best val_acc: {val_acc:.3f} — saved.")

    total = time.time() - start
    print(f"\nTraining done in {total/60:.1f} min. Best val_acc: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()