# RAG Demo - 单容器构建（前端 + 后端 + 静态文件服务）
# 使用方式: bash deploy/build.sh [--no-cache]

# Stage 1: Build frontend
FROM node:22-slim AS frontend-builder

WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ .


RUN npm run build

# Stage 2: Install Python dependencies
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/tmp/uv-cache

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev && \
    rm -rf /tmp/uv-cache

COPY backend/app /app/app

# Stage 3: Runtime (production)
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    STATIC_DIR=/app/static/frontend

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/app /app/app
COPY --from=frontend-builder /app/dist /app/static/frontend
COPY deploy/static_app.py /app/static_app.py

RUN mkdir -p data/chroma_db data/raw data/parsed data/images static/videos

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential g++ \
    libcairo2-dev libpango1.0-dev ffmpeg \
    texlive-latex-base texlive-latex-extra texlive-fonts-recommended \
    dvisvgm \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN uv pip install --python /app/.venv/bin/python manim

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "static_app:app", "--host", "0.0.0.0", "--port", "8000"]

# Stage 4: Test runtime (继承 runtime，仅追加测试依赖)
# 使用: bash deploy/build-test.sh
FROM runtime AS test-runtime

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN uv pip install --python /app/.venv/bin/python pytest httpx
