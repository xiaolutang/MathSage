"""
Health Check 路由。

提供 /api/health 端点，返回服务状态和版本信息，
包括 Chroma 向量库连接状态、LLM API 可达性检测和文档数量。

CONTRACT-003: GET /api/health
Response: {"status": "healthy"|"degraded", "chroma_connected": bool, "llm_available": bool, "chunk_count": int}

资源所有权：
  Chroma 和 Embedding 实例由 FastAPI lifespan 管理（app.state.vector_store）。
  Health 端点只读取 lifespan 管理的实例状态，不自行创建资源，
  确保健康检查反映的是应用运行时的真实状态。

设计决策：
  health_check 使用同步 handler（def 而非 async def），让 FastAPI 自动
  在线程池中执行，避免阻塞事件循环。
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Request

from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

# LLM 健康检查缓存：结果最多缓存 60 秒
_llm_cache: tuple[bool, float] = (False, 0.0)
_LLM_CACHE_TTL = 60.0


def check_chroma(request: Request) -> tuple[bool, int]:
    """
    检测 Chroma 向量库连接状态。

    直接使用 lifespan 管理的 vector_store 实例（app.state.vector_store），
    不创建新的资源实例。如果 lifespan 初始化失败（vector_store 为 None），
    则报告不可达，反映应用的真实运行时状态。

    Args:
        request: FastAPI Request 对象，用于访问 app.state。

    Returns:
        (connected, chunk_count) 元组。
        connected: True 表示 Chroma 可达。
        chunk_count: 向量库中的文档数量，不可达时为 0。
    """
    try:
        vector_store = getattr(request.app.state, "vector_store", None)

        if vector_store is None:
            logger.warning("Chroma health check: vector_store not initialized (lifespan failure)")
            return False, 0

        chunk_count = vector_store.count()
        return True, chunk_count
    except Exception as exc:
        logger.warning("Chroma health check failed: %s", exc)
        return False, 0


def check_llm() -> bool:
    """
    检测 LLM API 可达性（带缓存）。

    结果缓存 60 秒，避免高频健康检查放大为上游 token 消耗。
    缓存过期后才发送真实请求（max_tokens=1, 5s timeout）。

    Returns:
        True 表示 LLM API 可达，False 表示不可达。
    """
    global _llm_cache

    now = time.time()
    cached_result, cached_at = _llm_cache
    if now - cached_at < _LLM_CACHE_TTL:
        return cached_result

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=settings.NEWAPI_API_KEY,
            base_url=settings.NEWAPI_BASE_URL,
            timeout=5.0,
        )

        response = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )

        result = bool(response.choices)
    except Exception as exc:
        logger.warning("LLM health check failed: %s", exc)
        result = False

    _llm_cache = (result, now)
    return result


@router.get("/health")
def health_check(request: Request):
    """
    Health Check 端点（同步 handler，FastAPI 自动在线程池中执行）。

    返回系统状态信息，包括 Chroma 连接状态、LLM 可达性和文档数量。

    组件状态通过 liveness check 检测：
      - chroma_connected: Chroma 向量库连接是否正常（基于 lifespan 管理的实例）
      - llm_available: LLM API 是否可达（带 60s 缓存）
      - chunk_count: 向量库中的文档数量

    Returns:
        {"status": "healthy"|"degraded", "chroma_connected": bool,
         "llm_available": bool, "chunk_count": int}
    """
    chroma_connected, chunk_count = check_chroma(request)
    llm_available = check_llm()

    all_healthy = chroma_connected and llm_available
    status = "healthy" if all_healthy else "degraded"

    return {
        "status": status,
        "chroma_connected": chroma_connected,
        "llm_available": llm_available,
        "chunk_count": chunk_count,
    }
