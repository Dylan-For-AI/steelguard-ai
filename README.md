# SteelGuardAI — Surface Defect Classification

A production-style image classifier for industrial surface defect detection, served via FastAPI with a custom cyberpunk UI. Trained on the NEU-DET dataset (6 defect classes), reaching **97.5% validation accuracy** with a frozen ResNet18 backbone.

> **Live demo:** [https://steelguard-ai-aqzo.onrender.com](https://steelguard-ai-aqzo.onrender.com)
> *(Note: hosted on Render's free tier, first request may take up to 50s to wake up the instance)*

---

## Results

| Model | Params trained | Val accuracy | F1 macro | Training time (CPU) |
|---|---|---|---|---|
| CNN from scratch | 10.3M | 84.4% | 0.84 | 7 min / 10 epochs |
| **ResNet18 (frozen)** | **3,078** | **97.5%** | **0.975** | 7 min / 10 epochs |
| ResNet18 (full fine-tune) | 11M | 100.0% | 1.0 | 8 min / 5 epochs |

**Key insight:** 3,078 parameters beat 10.3M — that's the power of transfer learning. The fine-tuned model reaches 100% on this validation set, but **fails under 15° rotation on the `inclusion` class** (verified with a robustness test). The 100% is memorization, not understanding. The frozen ResNet18 at 97.5% is the honest baseline.

### Per-class performance (frozen ResNet18)

| Class | F1 |
|---|---|
| crazing | 0.992 |
| inclusion | 0.930 |
| patches | 0.992 |
| pitted_surface | 0.983 |
| rolled-in_scale | 1.000 |
| scratches | 0.952 |

The only meaningful residual confusion is `inclusion → scratches` (6 errors out of 360 images), which matches what a human would expect: some inclusions are thin and elongated, visually close to scratches.

---

## Architecture

```mermaid
flowchart TD
    A[Client / Browser] -->|POST /predict| B[FastAPI<br/>src/steelguardai/api.py]
    A -->|GET /| B
    A -->|GET /api| B

    B -->|static files| S[index.html<br/>style.css<br/>script.js]

    B -->|load once at startup| M[ResNet18<br/>frozen backbone +<br/>custom 6-class head]

    M -->|inference| R[Top-3 predictions<br/>JSON]
    R --> A

    subgraph Training pipeline
        D1[NEU-DET dataset<br/>1440 train / 360 val] --> D2[SteelGuardDataset]
        D2 --> D3[DataLoader<br/>batch=32]
        D3 --> D4[train_resnet.py<br/>frozen backbone]
        D4 --> D5[best_model_resnet.pt<br/>41 MB]
        D5 --> M
    end
```

**Pipeline summary:**
- **Training:** raw images → Dataset → DataLoader → frozen ResNet18 → saved `.pt`
- **Serving:** FastAPI loads the `.pt` once at startup → serves predictions via `/predict`
- **UI:** static HTML/CSS/JS (no framework), calls `/predict` via `fetch()`

---

## Tech stack

Python 3.12 · PyTorch · torchvision · FastAPI · Pydantic · scikit-learn · pytest · Docker · HTML/CSS/JS

---

## Quickstart

### Local (pip)

```bash
pip install -r requirements.txt
uvicorn src.steelguardai.api:app --host 0.0.0.0 --port 7860
```

Then open http://localhost:7860

### Docker

```bash
docker build -t steelguard-ai:latest .
docker run --rm -p 7860:7860 steelguard-ai:latest
```

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

---

## Training (reproducible)

```bash
# 1. Download NEU-DET dataset into data/raw/
#    https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database

# 2. Train ResNet18 (frozen backbone)
python -m src.steelguardai.train_resnet

# 3. Evaluate
python -m src.steelguardai.evaluate_resnet
```

---

## Limitations

- **Academic dataset, not real factory data.** NEU-DET images are clean, centered, and uniformly lit. Real industrial images will have motion blur, variable lighting, and off-center defects. Expect lower performance in a real deployment.
- **The fine-tuned model overfits orientation.** Reaching 100% on validation sounds great, but a 15° rotation breaks the `inclusion` class. I ship the frozen model instead.
- **No uncertainty threshold in production.** The API returns top-3 confidences, but no logic to flag "low confidence" predictions for human review. A real deployment should add this.
- **CPU-only.** Trained on CPU (no GPU available). Fine for 1440 images, would be impractical for larger datasets.
- **Model weights are in the repo (41 MB).** For a portfolio project this is acceptable; in production you would use a model registry (HF Hub, S3, MLflow).

---

## What I learned

1. **Transfer learning wins, hard.** 3K parameters with a pretrained backbone beat 10M from scratch by 13 points.
2. **100% accuracy is a red flag, not a trophy.** Always run a robustness test (rotation, crop, brightness) before celebrating.
3. **Evaluation > training.** The confusion matrix and per-class F1 told me more about my model than the accuracy ever did.
4. **Serving a model is a different skill from training one.** FastAPI + Docker + static serving + tests = a real ML engineer's day-to-day.

---

## License

MIT