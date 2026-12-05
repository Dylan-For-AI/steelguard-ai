"""Sanity check for ResNet18 transfer model."""
import torch
from src.steelguardai.transfer import SteelGuardResNet

model = SteelGuardResNet(num_classes=6, freeze_backbone=True)

dummy = torch.randn(4, 3, 200, 200)
out = model(dummy)

print(f"Output shape:      {tuple(out.shape)}")   # expect (4, 6)
print(f"Total params:      {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable params:  {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
print(f"Frozen params:     {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")