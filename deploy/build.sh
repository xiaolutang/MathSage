#!/bin/bash
# RAG Demo 单容器镜像构建脚本
# 使用方式: bash deploy/build.sh [--no-cache]
set -euo pipefail

CACHE_FLAG=""
if [[ "${1:-}" == "--no-cache" ]]; then
  CACHE_FLAG="--no-cache"
fi

cd "$(dirname "$0")/.."

echo "==> 构建 ragdemo:latest (runtime) ..."
docker buildx build \
  -f deploy/Dockerfile \
  --target runtime \
  -t ragdemo:latest \
  $CACHE_FLAG \
  --load \
  .
echo "==> ragdemo 构建完成"
