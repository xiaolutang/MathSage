# RAG Demo Backend - Multi-stage build with uv
# Stage 1: Builder
FROM python:3.13-slim AS builder

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/tmp/uv-cache

WORKDIR /app

# Install system deps for compiling native extensions
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# Copy project definition and lock file
COPY backend/pyproject.toml backend/uv.lock ./

# Install dependencies (no project itself, no dev, no cache reuse from host)
RUN uv sync --frozen --no-install-project --no-dev && \
    rm -rf /tmp/uv-cache

# Copy application code
COPY backend/ .

# Stage 2: Runtime
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Copy app + venv from builder
COPY --from=builder /app /app

# Create data directories
RUN mkdir -p data/chroma_db data/raw data/parsed data/images

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
