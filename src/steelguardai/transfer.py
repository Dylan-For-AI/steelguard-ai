"""Transfer learning with ResNet18 pretrained on ImageNet.

Strategy:
    1. Load ResNet18 with pretrained weights.
    2. Freeze all convolutional layers (backbone).
    3. Replace the final classifier head with our own (512 -> 6).
    4. Only the new head is trained.
"""
import torch
import torch.nn as nn
from torchvision import models


class SteelGuardResNet(nn.Module):
    """ResNet18 with a custom 6-class head, backbone frozen."""

    def __init__(self, num_classes: int = 6, freeze_backbone: bool = True):
        super().__init__()

        # 1. Load pretrained ResNet18
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # 2. Freeze backbone weights (they won't be updated during training)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 3. Replace the final FC layer (originally 512 -> 1000 for ImageNet)
        #    The head is automatically trainable because it's created after freezing.
        in_features = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)