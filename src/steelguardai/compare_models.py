"""Compare the 3 trained models on the validation set.

Outputs: accuracy + F1 macro for each model, side by side.
"""
from pathlib import Path

import torch
from sklearn.metrics import f1_score, accuracy_score

from src.steelguardai.dataloader import get_val_loader
from src.steelguardai.model import SteelGuardCNN
from src.steelguardai.transfer import SteelGuardResNet
from src.steelguardai.evaluate import collect_predictions


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_class, checkpoint, **model_kwargs):
    model = model_class(**model_kwargs).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()
    return model


def evaluate_model(name, model, loader):
    preds, labels = collect_predictions(model, loader, DEVICE)
    acc = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    print(f"{name:40s}  acc={acc:.4f}  f1_macro={f1_macro:.4f}")
    return acc, f1_macro


def main():
    loader = get_val_loader()

    print("=" * 80)
    print(f"{'Model':40s}  {'Accuracy':<10s}  {'F1 macro':<10s}")
    print("=" * 80)

    cnn = load_model(SteelGuardCNN, "models/best_model.pt", num_classes=6)
    evaluate_model("CNN from scratch (baseline)", cnn, loader)

    resnet_frozen = load_model(
        SteelGuardResNet, "models/best_model_resnet.pt",
        num_classes=6, freeze_backbone=True,
    )
    evaluate_model("ResNet18 (frozen backbone)", resnet_frozen, loader)

    if Path("models/best_model_resnet_ft.pt").exists():
        resnet_ft = load_model(
            SteelGuardResNet, "models/best_model_resnet_ft.pt",
            num_classes=6, freeze_backbone=False,
        )
        evaluate_model("ResNet18 (full fine-tune)", resnet_ft, loader)
    else:
        print("ResNet18 (full fine-tune):              not trained yet")


if __name__ == "__main__":
    main()