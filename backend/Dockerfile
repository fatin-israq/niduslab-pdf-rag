# ==============================================================================
# NidusLab PDF RAG Chatbot — FastAPI Backend Image
# Supports both local Docker Compose (PORT=8000) and Hugging Face Spaces Docker
# SDK (PORT=7860, non-root UID 1000) with pre-warmed local ONNX models.
#
# Build from repository root:
#   docker build -f backend/Dockerfile -t niduslab-rag-backend .
# ==============================================================================

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    PORT=8000 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HOME=/home/user

# System libraries required by faiss-cpu (OpenMP) and container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root UID 1000 user (required by Hugging Face Spaces Docker SDK)
RUN useradd -m -u 1000 user

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r /app/backend/requirements.txt

# Pre-warm local fastembed ONNX models during image build so cold starts are instant
RUN mkdir -p "${FASTEMBED_CACHE_PATH}" && python -c "\
from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
cache = '/app/.cache/fastembed'; \
list(TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir=cache).query_embed(['warmup'])); \
list(TextCrossEncoder(model_name='Xenova/ms-marco-MiniLM-L-6-v2', cache_dir=cache).rerank('warmup', ['warmup passage'])); \
print('Pre-warmed fastembed ONNX embedding and reranker models successfully.')"

# Copy source PDF, backend application code, and committed RAG artifacts
COPY Machine_Learning_Essentials.pdf /app/Machine_Learning_Essentials.pdf
COPY backend/app /app/backend/app
COPY backend/data /app/backend/data
COPY backend/scripts /app/backend/scripts

# Ensure runtime directories and SQLite fallback path are writable by UID 1000
RUN mkdir -p /app/runtime_data \
    && chown -R user:user /app /home/user

USER user

EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD sh -c "curl -fsS http://127.0.0.1:${PORT:-8000}/health >/dev/null || exit 1"

# Respect PORT env var: 8000 locally via Docker Compose, 7860 on Hugging Face Spaces
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
