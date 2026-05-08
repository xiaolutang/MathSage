#!/bin/bash
# RAG Demo 构建脚本
# 使用方式: ./deploy/build.sh [backend|frontend|all] [--no-cache]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 解析参数
TARGET="all"
CACHE_FLAG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        backend|frontend|all) TARGET="$1"; shift ;;
        --no-cache) CACHE_FLAG="--no-cache"; shift ;;
        *) echo "未知参数: $1"; echo "用法: $0 [backend|frontend|all] [--no-cache]"; exit 1 ;;
    esac
done

build_component() {
    local name=$1
    echo "==> 构建 ragdemo-${name}:latest ..."
    docker buildx build \
        -f "$SCRIPT_DIR/${name}.Dockerfile" \
        -t "ragdemo-${name}:latest" \
        $CACHE_FLAG \
        --load \
        "$PROJECT_ROOT"
    echo "==> ragdemo-${name} 构建完成"
}

case "$TARGET" in
    backend) build_component backend ;;
    frontend) build_component frontend ;;
    all) build_component backend & PID_B=$!; build_component frontend & PID_F=$!; wait $PID_B $PID_F ;;
esac
