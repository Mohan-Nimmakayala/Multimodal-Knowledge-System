# Stage 1: Build React + Vite production frontend
FROM node:22-alpine AS frontend-build

WORKDIR /frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./

ENV VITE_API_BASE_URL=/api
RUN npm run build


# Stage 2: Lightweight Python 3.12 FastAPI backend + Tesseract OCR + compiled React SPA
# Uses requirements-render.txt (excludes PyTorch / Sentence-Transformers for Render Free 512 MB RAM).
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    APP_PROFILE=community_cloud \
    DEPLOYMENT_PROFILE=render_free_demo \
    APP_DATA_DIR=/tmp/mkis-data \
    FRONTEND_DIST_DIR=/app/frontend/dist \
    EMBEDDING_PROVIDER=gemini \
    GEMINI_EMBEDDING_MODEL=gemini-embedding-001 \
    GEMINI_EMBEDDING_DIMENSIONS=768 \
    RERANKER_ENABLED=false \
    PDF_TABLE_DETECTION_ENABLED=false \
    PYTHONPATH=/app/backend \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

COPY requirements-render.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt

COPY backend/ ./backend/
COPY --from=frontend-build /frontend/dist ./frontend/dist

RUN mkdir -p /tmp/mkis-data \
    && chown -R appuser:appuser /app /tmp/mkis-data

USER appuser

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '10000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/api/health', timeout=5)" || exit 1

CMD ["sh", "-c", "exec uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
