"""
共享检索主链。

统一封装：
  - query embedding
  - HybridRetriever 检索
  - Reranker 重排
  - Child → Parent promote（可按场景跳过降级结果的 promote）
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Optional

from app.config import settings
from app.rag.registry import get_query_embedding
from app.rag.retrievers.parent_promoter import promote_children_to_parents
from app.rag.retrievers.reranker import has_fallback_results

logger = logging.getLogger(__name__)


@dataclass
class RetrievalPipelineResult:
    """共享检索主链输出。"""

    chunks: list[Any]
    reranker_degraded: bool
    pre_rerank_results: Optional[list[dict[str, Any]]] = field(default=None)
    post_rerank_results: Optional[list[dict[str, Any]]] = field(default=None)


def _serialize_intermediate(items: list[Any]) -> list[dict[str, Any]]:
    """将 HybridResult / RerankResult 统一序列化为 {chunk_id, text, score, metadata}。"""
    result: list[dict[str, Any]] = []
    for item in items:
        result.append({
            "chunk_id": item.chunk_id,
            "text": item.text,
            "score": item.score,
            "metadata": dict(item.metadata),
        })
    return result


def run_retrieval_pipeline(
    *,
    query: str,
    retriever: Any,
    reranker: Any,
    embedder: Any,
    vector_store: Any,
    promote_fallback_results: bool = True,
    fail_open_on_promotion_error: bool = True,
    debug: bool = False,
) -> RetrievalPipelineResult:
    """执行共享检索主链。

    Args:
        debug: 为 True 时在返回结构中携带 pre_rerank_results 和
            post_rerank_results 中间数据，供 L3 评估脚本使用。
    """
    query_embedding = get_query_embedding(embedder, query)
    hybrid_results = retriever.retrieve(
        query=query,
        top_k=settings.RETRIEVAL_TOP_K,
        query_embedding=query_embedding,
    )

    pre_rerank: Optional[list[dict[str, Any]]] = None
    if debug:
        pre_rerank = _serialize_intermediate(hybrid_results)

    reranked = reranker.rerank(
        query=query,
        documents=hybrid_results,
        top_n=settings.RERANK_TOP_K,
    )

    post_rerank: Optional[list[dict[str, Any]]] = None
    if debug:
        post_rerank = _serialize_intermediate(reranked)

    reranker_degraded = has_fallback_results(reranked)
    should_promote = not reranker_degraded or promote_fallback_results
    chunks = reranked
    if should_promote:
        try:
            chunks = promote_children_to_parents(
                nodes=reranked,
                vector_store=vector_store,
                top_n=settings.RERANK_TOP_K,
                promote_score_ratio=settings.PROMOTE_SCORE_RATIO,
            )
        except Exception as exc:
            if not fail_open_on_promotion_error:
                raise
            logger.warning(
                "Child→Parent 提升异常，使用原始 rerank 结果: %s: %s",
                type(exc).__name__,
                exc,
            )

    return RetrievalPipelineResult(
        chunks=chunks,
        reranker_degraded=reranker_degraded,
        pre_rerank_results=pre_rerank,
        post_rerank_results=post_rerank,
    )
