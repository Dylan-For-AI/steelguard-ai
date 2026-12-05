"""CNN architecture for SteelGuardAI.

Baseline from-scratch model. No pretrained weights.
Designed to be simple enough to understand, strong enough to beat a dummy baseline.
"""
import torch
import torch.nn as nn


class SteelGuardCNN(nn.Module):
    """A 3-block CNN for 6-class surface defect classification."""

    def __init__(self, num_classes: int = 6):
        super().__init__()  # calls nn.Module's __init__ — required

        # --- Block 1: (3, 200, 200) -> (32, 100, 100) ---
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # halves H and W
        )

        # --- Block 2: (32, 100, 100) -> (64, 50, 50) ---
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        # --- Block 3: (64, 50, 50) -> (128, 25, 25) ---
        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        # --- Classifier head: (128, 25, 25) -> flattened -> 6 ---
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=128 * 25 * 25, out_features=128),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=128, out_features=num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. x shape: (batch_size, 3, 200, 200). Output: (batch_size, 6)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x