#!/usr/bin/env bash
#
# RAG Demo Docker Smoke Test
#
# 验证单容器部署的完整链路：
#   1. 构建镜像
#   2. Backend /api/health 健康检查
#   3. Frontend SPA 返回 HTML
#   4. /api/chat SSE 端点可达
#   5. Traefik 网关路由验证
#   6. 清理
#
# 用法:
#   ./scripts/smoke_test.sh [--no-cleanup]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
NO_CLEANUP=false

if [[ "${1:-}" == "--no-cleanup" ]]; then
    NO_CLEANUP=true
fi

COMPOSE_FILE="$PROJECT_DIR/deploy/docker-compose.yml"
BACKEND_URL="http://localhost:8000"
TRAEFIK_URL="https://localhost/rag"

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
    docker compose -f "$COMPOSE_FILE" down --remove-orphans --timeout 10 2>/dev/null || true
    echo "容器已停止"
}

trap cleanup EXIT

echo "=== RAG Demo Docker Smoke Test ==="
echo "项目目录: $PROJECT_DIR"
echo ""

# -------------------------------------------------------------------
# Step 1: 环境检查
# -------------------------------------------------------------------
echo "--- Step 1: 环境检查 ---"

command -v docker &>/dev/null && log_pass "docker 命令可用" || { log_fail "docker 命令可用" "docker 未安装"; exit 1; }
docker compose version &>/dev/null && log_pass "docker compose 可用" || { log_fail "docker compose 可用" "未安装"; exit 1; }
[[ -f "$PROJECT_DIR/backend/.env" ]] && log_pass "backend/.env 存在" || { log_fail "backend/.env 存在" "缺少配置文件"; exit 1; }

# -------------------------------------------------------------------
# Step 2: 构建并启动
# -------------------------------------------------------------------
echo ""
echo "--- Step 2: 构建并启动 ---"

cd "$PROJECT_DIR"
bash deploy/build.sh 2>&1 | tail -3
log_pass "镜像构建成功"

docker compose -f "$COMPOSE_FILE" up -d 2>&1
log_pass "docker compose up 执行成功"

# 等待健康检查通过
echo "  等待服务就绪..."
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
    log_pass "健康检查通过 (等待了 ${WAITED}s)"
else
    log_fail "健康检查" "超时 (${MAX_WAIT}s)"
    docker logs ragdemo --tail=20 2>/dev/null || true
fi

# -------------------------------------------------------------------
# Step 3: 后端 API 验证
# -------------------------------------------------------------------
echo ""
echo "--- Step 3: 后端 API 验证 ---"

# Health
HEALTH_RESP=$(curl -sf "${BACKEND_URL}/api/health" 2>/dev/null || echo "")
if echo "$HEALTH_RESP" | python3 -c "import sys,json; d=json.load(sys.stdin); assert 'status' in d; assert 'chroma_connected' in d" 2>/dev/null; then
    log_pass "GET /api/health 返回正确格式"
    echo "    响应: $HEALTH_RESP"
else
    log_fail "GET /api/health" "响应格式不正确: ${HEALTH_RESP:0:100}"
fi

# Conversations
CONV_RESP=$(curl -sf "${BACKEND_URL}/api/conversations" 2>/dev/null || echo "")
if echo "$CONV_RESP" | python3 -c "import sys,json; d=json.load(sys.stdin); assert 'conversations' in d" 2>/dev/null; then
    log_pass "GET /api/conversations 返回正确格式"
else
    log_fail "GET /api/conversations" "响应格式不正确: ${CONV_RESP:0:100}"
fi

# -------------------------------------------------------------------
# Step 4: 前端 SPA 验证
# -------------------------------------------------------------------
echo ""
echo "--- Step 4: 前端 SPA 验证 ---"

FE_RESP=$(curl -sf "${BACKEND_URL}/" 2>/dev/null || echo "")
if echo "$FE_RESP" | grep -qi "<!doctype html>\|<html"; then
    log_pass "GET / 返回 HTML 页面"
else
    log_fail "GET / 返回 HTML" "响应不是 HTML: ${FE_RESP:0:100}"
fi

# Static assets
FAVICON_CODE=$(curl -sf "${BACKEND_URL}/favicon.svg" -o /dev/null -w "%{http_code}" 2>/dev/null || echo "000")
if [[ "$FAVICON_CODE" == "200" ]]; then
    log_pass "GET /favicon.svg 静态资源可达"
else
    log_fail "GET /favicon.svg" "HTTP $FAVICON_CODE"
fi

# -------------------------------------------------------------------
# Step 5: SSE Chat 端点验证
# -------------------------------------------------------------------
echo ""
echo "--- Step 5: SSE Chat 端点验证 ---"

CHAT_HEADER=$(curl -s -X POST "${BACKEND_URL}/api/chat" \
    -H "Content-Type: application/json" \
    -d '{"message":"测试消息"}' \
    --max-time 5 -D - -o /dev/null 2>/dev/null || true)

if echo "$CHAT_HEADER" | grep -q "200 OK"; then
    log_pass "POST /api/chat SSE 端点可达 (HTTP 200)"
else
    log_fail "POST /api/chat SSE" "响应头: ${CHAT_HEADER:0:200}"
fi

# -------------------------------------------------------------------
# Step 6: Traefik 网关验证
# -------------------------------------------------------------------
echo ""
echo "--- Step 6: Traefik 网关验证 ---"

# Traefik API
TRAEFIK_API=$(curl -sk "${TRAEFIK_URL}/api/health" 2>/dev/null || echo "")
if echo "$TRAEFIK_API" | grep -q '"status"'; then
    log_pass "Traefik → /rag/api/health 路由正常"
else
    log_fail "Traefik API 路由" "响应: ${TRAEFIK_API:0:100}"
fi

# Traefik Frontend
TRAEFIK_FE=$(curl -sk "${TRAEFIK_URL}/" 2>/dev/null || echo "")
if echo "$TRAEFIK_FE" | grep -qi "<!doctype html>\|<html"; then
    log_pass "Traefik → /rag/ 前端路由正常"
else
    log_fail "Traefik 前端路由" "响应: ${TRAEFIK_FE:0:100}"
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
