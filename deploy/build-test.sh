#!/bin/bash
# 构建 test-runtime 镜像（含 manim，用于真实渲染测试）
# 使用方式: bash deploy/build-test.sh [--no-cache]
set -euo pipefail

CACHE_FLAG=""
if [[ "${1:-}" == "--no-cache" ]]; then
  CACHE_FLAG="--no-cache"
fi

cd "$(dirname "$0")/.."

echo "==> 构建 ragdemo-test:test-runtime (含 manim) ..."
docker buildx build \
  -f backend/Dockerfile \
  --target test-runtime \
  -t ragdemo-test:test-runtime \
  $CACHE_FLAG \
  --load \
  .
echo "==> ragdemo-test:test-runtime 构建完成"
echo ""
echo "运行测试:"
echo "  docker run --rm ragdemo-test:test-runtime python -m pytest tests/test_renderer_real.py -v"
