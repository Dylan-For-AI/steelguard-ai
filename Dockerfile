# SteelGuardAI — FastAPI + static UI
FROM python:3.12-slim

# System deps (torch needs some C libs, uvicorn needs nothing extra)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Install Python deps first (Docker cache: only re-runs if requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Copy app code
COPY src/ ./src/
COPY models/ ./models/

# 3. Expose port (HF Spaces uses 7860; local docker-compose can map 8000→7860)
EXPOSE 7860

# 4. Healthcheck so Docker/HF Spaces knows if the container is alive
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/api')" || exit 1

# 5. Run
CMD ["sh", "-c", "uvicorn src.steelguardai.api:app --host 0.0.0.0 --port ${PORT:-7860}"]