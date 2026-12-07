"""Sanity check for the CNN: does it accept the right input and produce the right output?"""
import torch
from src.steelguardai.model import SteelGuardCNN

# Create the model
model = SteelGuardCNN(num_classes=6)

# Simulate a batch of 4 images (random noise — we just test shapes)
# In real training this will be a real batch from the DataLoader
dummy_input = torch.randn(4, 3, 200, 200)  # (batch_size, channels, H, W)

# Forward pass
output = model(dummy_input)

print(f"Model created:        {type(model).__name__}")
print(f"Input shape:          {tuple(dummy_input.shape)}")
print(f"Output shape:         {tuple(output.shape)}")  # expect: (4, 6)
print(f"Output dtype:         {output.dtype}")
print(f"Expected output:      4 rows (one per image), 6 logits each")
print(f"Parameter count:      {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable params:     {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")