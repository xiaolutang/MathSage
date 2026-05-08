#!/usr/bin/env bash
#
# Docker Compose Smoke Test
#
# 验证 Docker 部署的完整链路：
#   1. docker compose up 启动前后端
#   2. Backend /api/health 健康检查
#   3. Frontend Nginx 服务 HTML
#   4. /api/chat SSE 端点可达
#   5. 清理
#
# 用法:
#   ./scripts/smoke_test.sh [--no-cleanup]
#
# 前提:
#   - Docker 和 docker compose 已安装
#   - backend/.env 已配置（至少 NEWAPI_API_KEY, DASHSCOPE_API_KEY）
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
NO_CLEANUP=false

if [[ "${1:-}" == "--no-cleanup" ]]; then
    NO_CLEANUP=true
fi

API_PORT="${API_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-8080}"
BACKEND_URL="http://localhost:${API_PORT}"
FRONTEND_URL="http://localhost:${FRONTEND_PORT}"

PASS=0
FAIL=0
RESULTS=()

log_pass() {
    PASS=$((PASS + 1))
    RESULTS+=("PASS: $1")
    echo "  ✓ $1"
}

log_fail() {
    FAIL=$((FAIL + 1))
    RESULTS+=("FAIL: $1 -- $2")
    echo "  ✗ $1: $2"
}

cleanup() {
    if [[ "$NO_CLEANUP" == "true" ]]; then
        echo ""
        echo "=== --no-cleanup 模式，跳过清理 ==="
        return 0
    fi
    echo ""
    echo "=== 清理 ==="
    cd "$PROJECT_DIR"
    docker compose down --remove-orphans --timeout 10 2>/dev/null || true
    echo "容器已停止"
}

trap cleanup EXIT

echo "=== Docker Compose Smoke Test ==="
echo "项目目录: $PROJECT_DIR"
echo ""

# -------------------------------------------------------------------
# Step 1: 环境检查
# -------------------------------------------------------------------
echo "--- Step 1: 环境检查 ---"

if ! command -v docker &>/dev/null; then
    log_fail "docker 命令可用" "docker 未安装"
    echo ""
    echo "=== 结果汇总 ==="
    for r in "${RESULTS[@]}"; do echo "  $r"; done
    echo ""
    echo "通过: $PASS  失败: $FAIL"
    exit 1
fi
log_pass "docker 命令可用"

if ! docker compose version &>/dev/null; then
    log_fail "docker compose 可用" "docker compose 未安装"
    exit 1
fi
log_pass "docker compose 可用"

if [[ ! -f "$PROJECT_DIR/backend/.env" ]]; then
    log_fail "backend/.env 存在" "缺少 backend/.env 配置文件"
    exit 1
fi
log_pass "backend/.env 存在"

# -------------------------------------------------------------------
# Step 2: 构建镜像
# -------------------------------------------------------------------
echo ""
echo "--- Step 2: 构建镜像 ---"

cd "$PROJECT_DIR"

# 修改 frontend 端口避免 80 端口冲突
export FRONTEND_PORT=8080

if docker compose build 2>&1; then
    log_pass "docker compose build 成功"
else
    log_fail "docker compose build" "构建失败"
    exit 1
fi

# -------------------------------------------------------------------
# Step 3: 启动容器
# -------------------------------------------------------------------
echo ""
echo "--- Step 3: 启动容器 ---"

docker compose up -d 2>&1
log_pass "docker compose up -d 执行成功"

# 等待后端健康检查通过（最多 120 秒）
echo "  等待 backend 健康检查通过..."
MAX_WAIT=120
WAITED=0
HEALTHY=false

while [[ $WAITED -lt $MAX_WAIT ]]; do
    if curl -sf "${BACKEND_URL}/api/health" 2>/dev/null | grep -q '"status"'; then
        HEALTHY=true
        break
    fi
    sleep 5
    WAITED=$((WAITED + 5))
    echo "  ... 已等待 ${WAITED}s"
done

if [[ "$HEALTHY" == "true" ]]; then
    log_pass "Backend 健康检查通过 (等待了 ${WAITED}s)"
else
    log_fail "Backend 健康检查" "超时 (${MAX_WAIT}s)"
    echo "  容器日志:"
    docker compose logs backend --tail=20 2>/dev/null || true
fi

# -------------------------------------------------------------------
# Step 4: 后端 API 验证
# -------------------------------------------------------------------
echo ""
echo "--- Step 4: 后端 API 验证 ---"

# Health endpoint
HEALTH_RESP=$(curl -sf "${BACKEND_URL}/api/health" 2>/dev/null || echo "")
if echo "$HEALTH_RESP" | python3 -c "import sys,json; d=json.load(sys.stdin); assert 'status' in d; assert 'chroma_connected' in d" 2>/dev/null; then
    log_pass "GET /api/health 返回正确格式"
    echo "    响应: $HEALTH_RESP"
else
    log_fail "GET /api/health" "响应格式不正确: ${HEALTH_RESP:0:100}"
fi

# Conversations endpoint
CONV_RESP=$(curl -sf "${BACKEND_URL}/api/conversations" 2>/dev/null || echo "")
if echo "$CONV_RESP" | python3 -c "import sys,json; d=json.load(sys.stdin); assert 'conversations' in d" 2>/dev/null; then
    log_pass "GET /api/conversations 返回正确格式"
else
    log_fail "GET /api/conversations" "响应格式不正确: ${CONV_RESP:0:100}"
fi

# -------------------------------------------------------------------
# Step 5: 前端验证
# -------------------------------------------------------------------
echo ""
echo "--- Step 5: 前端验证 ---"

FE_RESP=$(curl -sf "${FRONTEND_URL}/" 2>/dev/null || echo "")
if echo "$FE_RESP" | grep -q "<!DOCTYPE html>\|<html"; then
    log_pass "Frontend 返回 HTML 页面"
else
    log_fail "Frontend 返回 HTML" "响应不是 HTML: ${FE_RESP:0:100}"
fi

# 检查前端 API 代理是否正常（通过前端端口访问后端 health）
FE_PROXY=$(curl -sf "${FRONTEND_URL}/api/health" 2>/dev/null || echo "")
if echo "$FE_PROXY" | grep -q '"status"'; then
    log_pass "Frontend Nginx API 代理正常"
else
    log_fail "Frontend API 代理" "代理不工作: ${FE_PROXY:0:100}"
fi

# -------------------------------------------------------------------
# Step 6: SSE Chat 端点验证
# -------------------------------------------------------------------
echo ""
echo "--- Step 6: SSE Chat 端点验证 ---"

# 发送一个简单请求验证 SSE 端点可达
CHAT_RESP=$(curl -sf -X POST "${BACKEND_URL}/api/chat" \
    -H "Content-Type: application/json" \
    -d '{"message":"测试消息"}' \
    --max-time 30 2>/dev/null || echo "")

if echo "$CHAT_RESP" | grep -q "event:"; then
    log_pass "POST /api/chat SSE 端点可达"
elif echo "$CHAT_RESP" | grep -q "data:"; then
    log_pass "POST /api/chat SSE 端点可达（data 格式）"
else
    log_fail "POST /api/chat SSE" "端点不可达或格式不正确: ${CHAT_RESP:0:200}"
fi

# -------------------------------------------------------------------
# 结果汇总
# -------------------------------------------------------------------
echo ""
echo "========================================="
echo "=== 结果汇总 ==="
echo "========================================="
for r in "${RESULTS[@]}"; do
    echo "  $r"
done
echo ""
echo "通过: $PASS  失败: $FAIL"
echo ""

if [[ $FAIL -eq 0 ]]; then
    echo "所有 smoke test 通过!"
    exit 0
else
    echo "存在失败的 smoke test，请检查上方日志。"
    exit 1
fi
