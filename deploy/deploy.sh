#!/bin/bash
# RAG Demo 部署脚本
# 使用方式: ./deploy/deploy.sh [--no-cache]
#
# 流程: 检查 .env → 构建镜像 → 启动 compose → 健康检查
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$PROJECT_ROOT/backend/.env"

BUILD_CACHE_FLAG=""

# ===== 解析参数 =====
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-cache) BUILD_CACHE_FLAG="--no-cache"; shift ;;
        -h|--help)
            echo "用法: $0 [--no-cache]"
            echo ""
            echo "选项:"
            echo "  --no-cache   无缓存构建 Docker 镜像"
            exit 0
            ;;
        *) echo "未知参数: $1"; echo "用法: $0 [--no-cache]"; exit 1 ;;
    esac
done

cd "$PROJECT_ROOT"

# ===== 检查 .env 文件 =====
if [[ ! -f "$ENV_FILE" ]]; then
    echo "错误: 未找到 $ENV_FILE"
    echo "请确保 backend/.env 已配置（至少 NEWAPI_API_KEY, DASHSCOPE_API_KEY）"
    exit 1
fi

# ===== 构建镜像 =====
echo "==> 构建镜像..."
bash "$SCRIPT_DIR/build.sh" $BUILD_CACHE_FLAG

# ===== 启动服务 =====
echo "==> 启动服务..."
docker compose -f "$SCRIPT_DIR/docker-compose.yml" up -d

# ===== 等待健康检查 =====
echo "==> 等待 backend 健康检查通过..."
max_wait=120
elapsed=0
API_PORT="${API_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

while [[ $elapsed -lt $max_wait ]]; do
    if curl -sf "http://localhost:${API_PORT}/api/health" 2>/dev/null | grep -q '"status"'; then
        echo "==> 服务已就绪!"
        echo ""
        echo "服务地址:"
        echo "  前端:     http://localhost:${FRONTEND_PORT}/"
        echo "  API:      http://localhost:${API_PORT}/api/health"
        echo "  对话:     http://localhost:${API_PORT}/api/conversations"
        echo ""
        exit 0
    fi
    sleep 5
    elapsed=$((elapsed + 5))
    echo "  ... 已等待 ${elapsed}s"
done

echo "警告: 服务未在 ${max_wait}s 内就绪，请检查日志:"
echo "  docker compose -f $SCRIPT_DIR/docker-compose.yml logs"
exit 1
