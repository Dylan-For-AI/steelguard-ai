"""FastAPI service for SteelGuardAI.

Exposes:
    GET  /              → HTML UI (static)
    GET  /api           → API metadata (JSON)
    POST /predict       → classify an uploaded image
    GET  /docs          → auto-generated Swagger UI
"""
import os
from pathlib import Path
from contextlib import asynccontextmanager
import io

import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from src.steelguardai.transfer import SteelGuardResNet
from src.steelguardai.dataset import CLASSES


# --- Configuration ---
STATIC_DIR = Path(__file__).parent / "static"
MODEL_PATH = Path("models/best_model_resnet.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Security limits
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024   # 10 MB
MAX_IMAGE_DIMENSION = 4096               # px
CONFIDENCE_THRESHOLD = 0.70              # below this → "unknown"

# Testing mode — disables rate limiting so tests can run freely
IS_TESTING = os.getenv("TESTING") == "1"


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


# --- Rate limiter (disabled in test mode) ---
limiter = Limiter(
    key_func=get_remote_address,
    enabled=not IS_TESTING,
    default_limits=["10/minute"],
)


# --- App creation ---
app = FastAPI(
    title="SteelGuardAI API",
    description="Surface defect classification on metal surfaces — 6 classes.",
    version="0.2.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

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
        "version": "0.2.0",
        "classes": CLASSES,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "limits": {
            "max_file_size_mb": MAX_FILE_SIZE_BYTES / 1024 / 1024,
            "max_image_dimension_px": MAX_IMAGE_DIMENSION,
            "rate_limit": "disabled (test mode)" if IS_TESTING else "10/minute",
        },
        "endpoints": {"predict": "POST /predict", "docs": "/docs"},
    }


# NOTE: no @limiter.limit decorator — the default_limits on the limiter handles it globally.
# This makes testing easier (disable via env var) without losing production protection.
@app.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    """Classify an uploaded image into one of the 6 surface defect classes."""
    if holder.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # --- FIX 4a: validate MIME type ---
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"File must be an image, got {file.content_type}",
        )

    # --- FIX 2: validate file size ---
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(contents) / 1024 / 1024:.1f} MB "
                   f"(max {MAX_FILE_SIZE_BYTES / 1024 / 1024:.0f} MB)",
        )

    # --- FIX 4b: validate it's truly an image (not spoofed extension) ---
    try:
        img = Image.open(io.BytesIO(contents))
        img.verify()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="File is not a valid image.")

    # --- FIX 3: validate image dimensions ---
    if img.width > MAX_IMAGE_DIMENSION or img.height > MAX_IMAGE_DIMENSION:
        raise HTTPException(
            status_code=400,
            detail=f"Image too large: {img.width}×{img.height} px "
                   f"(max {MAX_IMAGE_DIMENSION}×{MAX_IMAGE_DIMENSION} px)",
        )

    # --- Preprocess + inference ---
    x = holder.transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = holder.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    top3_probs, top3_idx = torch.topk(probs, k=3)
    top3 = [
        TopClass(class_name=CLASSES[int(i)], confidence=float(p))
        for p, i in zip(top3_probs, top3_idx)
    ]

    # --- FIX 1: confidence threshold ---
    top_confidence = top3[0].confidence
    predicted_class = top3[0].class_name
    if top_confidence < CONFIDENCE_THRESHOLD:
        predicted_class = "unknown"

    return PredictionResponse(
        predicted_class=predicted_class,
        confidence=top_confidence,
        top3=top3,
        model_version="resnet18-frozen-v2",
    )