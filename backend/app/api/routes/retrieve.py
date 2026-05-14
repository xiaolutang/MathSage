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

from app.rag.retrievers.pipeline import run_retrieval_pipeline

logger = logging.getLogger(__name__)

router = APIRouter()

_FALLBACK_REASON = "reranker_timeout"


class RetrieveRequest(BaseModel):
    """检索请求体。"""

    query: str
    debug: bool = False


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
    vector_store = getattr(app_state, "rag_vector_store", None)

    if retriever is None:
        return _error_response(500, "retriever_not_initialized")

    if reranker is None or embedder is None or vector_store is None:
        return _error_response(503, "retrieval_service_unavailable")

    try:
        pipeline_result = run_retrieval_pipeline(
            query=query,
            retriever=retriever,
            reranker=reranker,
            embedder=embedder,
            vector_store=vector_store,
            promote_fallback_results=False,
            debug=body.debug,
        )
    except Exception as exc:
        logger.warning("Retrieve API dependency failure: %s: %s", type(exc).__name__, exc)
        return _error_response(503, "retrieval_service_unavailable")

    response: dict[str, Any] = {
        "chunks": [_serialize_chunk(chunk) for chunk in pipeline_result.chunks],
    }
    if pipeline_result.reranker_degraded:
        response["degraded"] = True
        response["fallback_reason"] = _FALLBACK_REASON

    if body.debug:
        response["debug"] = {
            "pre_rerank": pipeline_result.pre_rerank_results or [],
            "post_rerank": pipeline_result.post_rerank_results or [],
            "post_promote": [_serialize_chunk(chunk) for chunk in pipeline_result.chunks],
        }

    return response
