"""
Retrieve 节点模块。

调用 HybridRetriever（Dense + BM25 混合检索）获取 top-20 候选 chunks，
再通过 DashScopeReranker 重排为 top-5，计算 retrieval_score（top-3 reranker score 均值）。

核心逻辑：
  1. 从 state['rewritten_query'] 获取检索 query
  2. 调用 HybridRetriever.retrieve(query, top_k=20) 获取候选
  3. 调用 DashScopeReranker.rerank(query, candidates, top_n=5) 重排
  4. retrieval_score = top-3 reranker score 均值
  5. 检索异常时返回空 chunks 和 retrieval_score=0.0，不抛异常
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

# retrieval_score 计算使用的 top-N 均值
_SCORE_TOP_N = 3

# 模块级单例缓存，避免每次请求重建 retriever/reranker/embedder
_cached_retriever: Any | None = None
_cached_reranker: Any | None = None
_cached_embedder: Any | None = None


def _get_query_embedding(query: str) -> list[float]:
    """生成 query 的嵌入向量。缓存 embedder 实例。"""
    global _cached_embedder
    from app.rag.embeddings import DashScopeEmbeddingWrapper

    if _cached_embedder is None:
        _cached_embedder = DashScopeEmbeddingWrapper()
    return _cached_embedder.get_text_embedding(query)


def get_hybrid_retriever() -> Any:
    """获取 HybridRetriever 单例。

    首次调用时构建（含 BM25 索引），后续复用。
    延迟导入以避免循环依赖，同时方便测试 mock。

    Returns:
        HybridRetriever 实例。
    """
    global _cached_retriever
    if _cached_retriever is not None:
        return _cached_retriever

    from app.rag.retrievers.hybrid import HybridRetriever
    from app.rag.vector_store import ChromaVectorStore
    from app.rag.retrievers.bm25 import BM25Retriever

    dense = ChromaVectorStore(
        collection_name=settings.CHROMA_COLLECTION_NAME,
    )

    # BM25 需要文档列表构建索引，从 Chroma 加载全量文档
    all_docs = dense.get_all_documents()
    bm25_docs = [{"chunk_id": d["id"], "text": d["text"], "metadata": d["metadata"]} for d in all_docs]
    bm25 = BM25Retriever(documents=bm25_docs)

    _cached_retriever = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25)
    return _cached_retriever


def get_reranker() -> Any:
    """获取 DashScopeReranker 单例。缓存实例。"""
    global _cached_reranker
    if _cached_reranker is not None:
        return _cached_reranker

    from app.rag.retrievers.reranker import DashScopeReranker

    _cached_reranker = DashScopeReranker(api_key=settings.DASHSCOPE_API_KEY)
    return _cached_reranker


def retrieve_node(state: dict[str, Any]) -> dict[str, Any]:
    """Retrieve 节点：调用混合检索 + Reranker，返回 chunks 和 score。

    Args:
        state: AgentState 字典，包含 rewritten_query 等字段。

    Returns:
        包含 retrieved_chunks(list) 和 retrieval_score(float) 的字典。
        检索异常时返回 retrieved_chunks=[] 和 retrieval_score=0.0。
    """
    query: str = state.get("rewritten_query", "")

    try:
        # 1. 生成 query embedding（用于 Dense 检索）
        query_embedding = _get_query_embedding(query)

        # 2. 获取检索器和重排器
        retriever = get_hybrid_retriever()
        reranker = get_reranker()

        # 3. 混合检索
        hybrid_results = retriever.retrieve(
            query=query, top_k=settings.RETRIEVAL_TOP_K, query_embedding=query_embedding,
        )

        # 4. Reranker 重排
        reranked = reranker.rerank(
            query=query,
            documents=hybrid_results,
            top_n=settings.RERANK_TOP_K,
        )

        # 4. 计算 retrieval_score（top-3 reranker score 均值）
        if not reranked:
            logger.warning("Reranker 返回空结果，retrieval_score=0.0")
            return {
                "retrieved_chunks": [],
                "retrieval_score": 0.0,
            }

        top_n = min(_SCORE_TOP_N, len(reranked))
        top_scores = [r.score for r in reranked[:top_n]]
        retrieval_score = sum(top_scores) / len(top_scores)

        logger.info(
            "Retrieve 完成: query='%s', chunks=%d, score=%.4f",
            query,
            len(reranked),
            retrieval_score,
        )

        return {
            "retrieved_chunks": reranked,
            "retrieval_score": retrieval_score,
        }

    except Exception as e:
        logger.error(
            "Retrieve 节点异常: query='%s', error=%s: %s",
            query,
            type(e).__name__,
            e,
        )
        return {
            "retrieved_chunks": [],
            "retrieval_score": 0.0,
        }
