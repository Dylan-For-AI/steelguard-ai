"""FastAPI service for SteelGuardAI.

Exposes:
    GET  /              → HTML UI (static)
    GET  /api           → API metadata (JSON)
    POST /predict       → classify an uploaded image
    GET  /docs          → auto-generated Swagger UI
"""
from pathlib import Path
from contextlib import asynccontextmanager
import io

import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

from src.steelguardai.transfer import SteelGuardResNet
from src.steelguardai.dataset import CLASSES


# --- Configuration ---
STATIC_DIR = Path(__file__).parent / "static"
MODEL_PATH = Path("models/best_model_resnet.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


# --- Response schema ---
class TopClass(BaseModel):
    class_name: str
    confidence: float


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    top3: list[TopClass]
    model_version: str


# --- Model holder (loaded once at startup) ---
class ModelHolder:
    model: SteelGuardResNet | None = None
    transform: transforms.Compose | None = None


holder = ModelHolder()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model at startup, free it at shutdown."""
    print(f"Loading model from {MODEL_PATH}...")
    model = SteelGuardResNet(num_classes=6, freeze_backbone=True).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    holder.model = model
    holder.transform = transforms.Compose([
        transforms.Resize((200, 200)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    print("Model ready.")
    yield
    holder.model = None
    print("Shutdown.")



app = FastAPI(
    title="SteelGuardAI API",
    description="Surface defect classification on metal surfaces — 6 classes.",
    version="0.1.0",
    lifespan=lifespan,
)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --- Routes ---
@app.get("/")
def root():
    """Serve the HTML UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api")
def api_info():
    """API metadata (useful for programmatic clients)."""
    return {
        "service": "SteelGuardAI",
        "version": "0.1.0",
        "classes": CLASSES,
        "endpoints": {"predict": "POST /predict", "docs": "/docs"},
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """Classify an uploaded image into one of the 6 surface defect classes."""
    if holder.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"File must be an image, got {file.content_type}")

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")

    x = holder.transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = holder.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    top3_probs, top3_idx = torch.topk(probs, k=3)
    top3 = [
        TopClass(class_name=CLASSES[int(i)], confidence=float(p))
        for p, i in zip(top3_probs, top3_idx)
    ]

    return PredictionResponse(
        predicted_class=top3[0].class_name,
        confidence=top3[0].confidence,
        top3=top3,
        model_version="resnet18-frozen-v1",
    )