#!/bin/bash
# 构建 test-runtime 镜像并启动测试环境
# 使用方式: bash deploy/build-test.sh [--no-cache]
set -euo pipefail

CACHE_FLAG=""
if [[ "${1:-}" == "--no-cache" ]]; then
  CACHE_FLAG="--no-cache"
fi

cd "$(dirname "$0")/.."

echo "==> 构建 ragdemo:test (runtime + pytest + httpx) ..."
docker buildx build \
  -f deploy/Dockerfile \
  --target test-runtime \
  -t ragdemo:test \
  $CACHE_FLAG \
  --load \
  .
echo "==> ragdemo:test 构建完成"

# 用 test 镜像替换 latest 启动 compose
echo "==> 启动测试服务..."
docker tag ragdemo:test ragdemo:latest
docker compose -f deploy/docker-compose.yml up -d

echo "==> 等待服务就绪..."
for i in $(seq 1 24); do
  if curl -sf http://localhost:8000/api/health 2>/dev/null | grep -q '"status"'; then
    echo "  服务已就绪"
    break
  fi
  sleep 5
done

echo ""
echo "==> 运行测试..."
docker exec ragdemo python -m pytest tests/test_renderer_real.py -v
docker exec ragdemo python -m pytest tests/test_video_e2e.py -v
