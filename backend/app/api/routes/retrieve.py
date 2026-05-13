"""
检索专用 API 路由。

CONTRACT-006: 评估专用无状态检索接口。

职责边界：
  - 只做参数校验、组件复用、错误映射和响应序列化
  - 直接复用 app.state 中由 lifespan 初始化的唯一 RAG 组件实例
  - 不调用 rewrite、intent、LLM，也不读取对话历史
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.config import settings
from app.rag.registry import get_query_embedding
from app.rag.retrievers.parent_promoter import promote_children_to_parents
from app.rag.retrievers.reranker import RerankResult

logger = logging.getLogger(__name__)

router = APIRouter()

_FALLBACK_REASON = "reranker_timeout"


class RetrieveRequest(BaseModel):
    """检索请求体。"""

    query: str


def _error_response(status_code: int, error: str) -> JSONResponse:
    """返回契约要求的错误体。"""
    return JSONResponse(status_code=status_code, content={"error": error})


def _serialize_chunk(chunk: Any) -> dict[str, Any]:
    """序列化 rerank/promote 后的结果。"""
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "score": chunk.score,
        "metadata": dict(chunk.metadata),
    }


def _is_reranker_fallback(chunks: list[Any]) -> bool:
    """检测 reranker 是否触发了 fallback。"""
    return any(chunk.metadata.get("_fallback") is True for chunk in chunks)


def _build_reranker_fallback(chunks: list[Any]) -> list[Any]:
    """在 reranker 超时等显式降级场景下构造 fallback 结果。"""
    fallback_chunks: list[RerankResult] = []
    for chunk in chunks[: settings.RERANK_TOP_K]:
        fallback_chunks.append(
            RerankResult(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=chunk.score,
                metadata={
                    **dict(chunk.metadata),
                    "_fallback": True,
                    "_original_source": getattr(chunk, "source", "hybrid"),
                },
            )
        )
    return fallback_chunks


def _resolve_vector_store(retriever: Any, app_state: Any) -> Any | None:
    """优先复用 HybridRetriever 同源 dense store，避免走独立 health store。"""
    dense_store = getattr(retriever, "__dict__", {}).get("_dense_retriever")
    if dense_store is not None:
        has_count = callable(getattr(dense_store, "count", None))
        has_get_by_ids = callable(getattr(dense_store, "get_by_ids", None))
        if has_count and has_get_by_ids:
            return dense_store

    fallback_store = getattr(app_state, "chroma_store", None)
    if fallback_store is not None:
        has_count = callable(getattr(fallback_store, "count", None))
        has_get_by_ids = callable(getattr(fallback_store, "get_by_ids", None))
        if has_count and has_get_by_ids:
            return fallback_store

    return None


@router.post("/retrieve")
def retrieve_chunks(body: RetrieveRequest, request: Request):
    """执行评估专用的无状态检索。"""
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="query is required")

    app_state = request.app.state
    retriever = getattr(app_state, "rag_retriever", None)
    reranker = getattr(app_state, "rag_reranker", None)
    embedder = getattr(app_state, "rag_embedder", None)
    vector_store = _resolve_vector_store(retriever, app_state) if retriever is not None else None

    if retriever is None:
        return _error_response(500, "retriever_not_initialized")

    if reranker is None or embedder is None or vector_store is None:
        return _error_response(503, "retrieval_service_unavailable")

    try:
        vector_store.count()
        query_embedding = get_query_embedding(embedder, query)
        hybrid_results = retriever.retrieve(
            query=query,
            top_k=settings.RETRIEVAL_TOP_K,
            query_embedding=query_embedding,
        )
    except Exception as exc:
        logger.warning("Retrieve API dependency failure: %s: %s", type(exc).__name__, exc)
        return _error_response(503, "retrieval_service_unavailable")

    degraded = False
    try:
        reranked = reranker.rerank(
            query=query,
            documents=hybrid_results,
            top_n=settings.RERANK_TOP_K,
        )
    except (TimeoutError, ConnectionError, RuntimeError) as exc:
        logger.warning("Retrieve API reranker degraded: %s: %s", type(exc).__name__, exc)
        reranked = _build_reranker_fallback(hybrid_results)
        degraded = True
    except Exception as exc:
        logger.warning("Retrieve API dependency failure: %s: %s", type(exc).__name__, exc)
        return _error_response(503, "retrieval_service_unavailable")

    degraded = degraded or _is_reranker_fallback(reranked)
    promoted = promote_children_to_parents(
        nodes=reranked,
        vector_store=vector_store,
        top_n=settings.RERANK_TOP_K,
    )

    response: dict[str, Any] = {
        "chunks": [_serialize_chunk(chunk) for chunk in promoted],
    }
    if degraded:
        response["degraded"] = True
        response["fallback_reason"] = _FALLBACK_REASON

    return response
