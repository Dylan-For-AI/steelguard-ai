"""Evaluate ResNet18 transfer model on the validation set."""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score

from src.steelguardai.dataloader import get_val_loader
from src.steelguardai.transfer import SteelGuardResNet         # ← CHANGED
from src.steelguardai.dataset import CLASSES
from src.steelguardai.evaluate import collect_predictions      # ← REUSE


MODEL_PATH = Path("models/best_model_resnet.pt")               # ← CHANGED
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    import torch as _t  # local import to avoid confusion
    print(f"Loading model from {MODEL_PATH}...")
    model = SteelGuardResNet(num_classes=6, freeze_backbone=True).to(DEVICE)
    model.load_state_dict(_t.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    val_loader = get_val_loader()
    print(f"Validation set: {len(val_loader.dataset)} images\n")

    print("Running inference...")
    preds, labels = collect_predictions(model, val_loader, DEVICE)

    acc = (preds == labels).mean()
    print(f"\nOverall accuracy: {acc:.4f}")

    print("\nPer-class metrics:")
    print(classification_report(labels, preds, target_names=CLASSES, digits=3))

    cm = confusion_matrix(labels, preds)
    print("Confusion matrix (raw counts):")
    print(cm)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASSES, yticklabels=CLASSES, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"ResNet18 Confusion matrix — val_acc = {acc:.3f}")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    out = REPORTS_DIR / "confusion_matrix_resnet.png"
    plt.savefig(out, dpi=150)
    print(f"\nSaved plot to {out}")
    plt.show()

    f1_per_class = f1_score(labels, preds, average=None)
    print("\nF1-score per class:")
    for cls, f1 in zip(CLASSES, f1_per_class):
        print(f"  {cls:20s}  {f1:.3f}")


if __name__ == "__main__":
    main()