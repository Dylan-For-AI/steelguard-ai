"""Sanity check: does PyTorch see our data correctly?

Run with: python -m src.steelguard.sanity_check
"""
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms

# 1. PyTorch installed correctly?
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:             {torch.cuda.get_device_name(0)}")

# 2. Dataset still there?
DATA_DIR = Path("data/raw/NEU-DET/train/images")
print(f"\nDataset path exists: {DATA_DIR.exists()}")

# 3. How many classes?
classes = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])
print(f"Classes found:       {classes}")

# 4. Load one image with PyTorch transforms
sample = sorted((DATA_DIR / "crazing").iterdir())[0]
img = Image.open(sample)

transform = transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor(),  # PIL Image (0-255) -> tensor float (0.0-1.0)
])

tensor = transform(img)
print(f"\nSample image:        {sample.name}")
print(f"Original size:       {img.size}")
print(f"Tensor shape:        {tuple(tensor.shape)}")  # expect: (3, 200, 200)
print(f"Tensor dtype:        {tensor.dtype}")          # expect: torch.float32
print(f"Min / Max values:    {tensor.min():.3f} / {tensor.max():.3f}")  # expect: ~0.0 / ~1.0