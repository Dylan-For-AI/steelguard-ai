"""Evaluate the trained SteelGuard model on the validation set.

Produces:
    - Overall accuracy
    - Per-class precision, recall, F1
    - Confusion matrix (printed + saved as PNG)
"""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score

from src.steelguardai.dataloader import get_val_loader
from src.steelguardai.model import SteelGuardCNN
from src.steelguardai.dataset import CLASSES


MODEL_PATH = Path("models/best_model.pt")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def collect_predictions(model, loader, device):
    """Run the model on the entire validation set. Returns (preds, labels) as numpy arrays."""
    model.eval()
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def main():
    # 1. Load the trained model
    print(f"Loading model from {MODEL_PATH}...")
    model = SteelGuardCNN(num_classes=6).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # 2. Get the validation set
    val_loader = get_val_loader()
    print(f"Validation set: {len(val_loader.dataset)} images\n")

    # 3. Run inference
    print("Running inference...")
    preds, labels = collect_predictions(model, val_loader, DEVICE)

    # 4. Overall accuracy
    acc = (preds == labels).mean()
    print(f"\nOverall accuracy: {acc:.4f}")

    # 5. Per-class precision, recall, F1
    print("\nPer-class metrics:")
    print(classification_report(labels, preds, target_names=CLASSES, digits=3))

    # 6. Confusion matrix
    cm = confusion_matrix(labels, preds)
    print("Confusion matrix (raw counts):")
    print(cm)

    # 7. Plot and save
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASSES, yticklabels=CLASSES, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — val_acc = {acc:.3f}")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    out_path = REPORTS_DIR / "confusion_matrix.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")
    plt.show()

    # 8. Per-class F1 summary
    f1_per_class = f1_score(labels, preds, average=None)
    print("\nF1-score per class:")
    for cls, f1 in zip(CLASSES, f1_per_class):
        print(f"  {cls:20s}  {f1:.3f}")


if __name__ == "__main__":
    main()