# Backend Dockerfile - FastAPI + uvicorn
# Python 3.13 slim image
FROM python:3.13-slim AS base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create data directories (will be overridden by volume mount in compose)
RUN mkdir -p data/chroma_db data/raw data/parsed data/images

# Expose port
EXPOSE 8000

# Run uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


# ---------------------------------------------------------------------------
# Stage 2: test-runtime (仅用于测试，不影响生产镜像)
# 使用: docker build -f backend/Dockerfile --target test-runtime -t ragdemo-test .
# ---------------------------------------------------------------------------
FROM base AS test-runtime

# 安装 manim 系统依赖: cairo/pango (渲染), ffmpeg (视频编码), texlive (LaTeX 公式)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libcairo2-dev \
    libpango1.0-dev \
    ffmpeg \
    latexmk \
    texlive-latex-base \
    texlive-latex-extra \
    texlive-fonts-recommended \
    && rm -rf /var/lib/apt/lists/*

# 安装 manim
RUN pip install --no-cache-dir manim
