"""
Retrieve 节点模块。

调用 HybridRetriever（Dense + BM25 混合检索）获取 top-20 候选 chunks，
再通过 DashScopeReranker 重排为 top-N（默认由 RERANK_TOP_K 配置），计算 retrieval_score（top-3 reranker score 均值）。

核心逻辑：
  1. 从 state['rewritten_query'] 获取检索 query
  2. 调用 HybridRetriever.retrieve(query, top_k=20) 获取候选
  3. 调用 DashScopeReranker.rerank(query, candidates, top_n=RERANK_TOP_K) 重排
  4. retrieval_score = top-3 reranker score 均值
  5. 检索异常时返回空 chunks 和 retrieval_score=0.0，不抛异常

组件获取策略：
  - 优先使用注入的组件（通过 graph config 传入）
  - 无注入时通过 registry.py 工厂函数延迟创建
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import settings
from app.rag.registry import build_hybrid_retriever, build_reranker, build_embedder, build_chroma_store, get_query_embedding
from app.rag.retrievers.parent_promoter import promote_children_to_parents
from langfuse import observe

logger = logging.getLogger(__name__)

# retrieval_score 计算使用的 top-N 均值
_SCORE_TOP_N = 3

# 模块级单例缓存（fallback 场景：无注入时延迟创建）
_cached_retriever: Any | None = None
_cached_reranker: Any | None = None
_cached_embedder: Any | None = None
_cached_vector_store: Any | None = None


def _get_retriever(config: dict[str, Any] | None = None) -> Any:
    """获取 HybridRetriever 实例。

    优先使用 config 注入的组件，无注入时通过 registry 延迟创建。

    Args:
        config: LangGraph config 字典，可能包含注入的 retriever。

    Returns:
        HybridRetriever 实例。
    """
    global _cached_retriever
    if config and "rag_retriever" in config.get("configurable", {}):
        return config["configurable"]["rag_retriever"]
    if _cached_retriever is None:
        _cached_retriever = build_hybrid_retriever()
    return _cached_retriever


def _get_reranker(config: dict[str, Any] | None = None) -> Any:
    """获取 DashScopeReranker 实例。

    优先使用 config 注入的组件，无注入时通过 registry 延迟创建。

    Args:
        config: LangGraph config 字典，可能包含注入的 reranker。

    Returns:
        DashScopeReranker 实例。
    """
    global _cached_reranker
    if config and "rag_reranker" in config.get("configurable", {}):
        return config["configurable"]["rag_reranker"]
    if _cached_reranker is None:
        _cached_reranker = build_reranker()
    return _cached_reranker


def _get_embedder(config: dict[str, Any] | None = None) -> Any:
    """获取 embedder 实例。

    优先使用 config 注入的组件，无注入时通过 registry 延迟创建。

    Args:
        config: LangGraph config 字典，可能包含注入的 embedder。

    Returns:
        embedder 实例。
    """
    global _cached_embedder
    if config and "rag_embedder" in config.get("configurable", {}):
        return config["configurable"]["rag_embedder"]
    if _cached_embedder is None:
        _cached_embedder = build_embedder()
    return _cached_embedder


def _get_vector_store(config: dict[str, Any] | None = None) -> Any:
    """获取 ChromaVectorStore 实例。

    优先使用 config 注入的组件，无注入时通过 registry 延迟创建。

    Args:
        config: LangGraph config 字典，可能包含注入的 vector_store。

    Returns:
        ChromaVectorStore 实例。
    """
    global _cached_vector_store
    if config and "rag_vector_store" in config.get("configurable", {}):
        return config["configurable"]["rag_vector_store"]
    if _cached_vector_store is None:
        _cached_vector_store = build_chroma_store()
    return _cached_vector_store


@observe(name="retrieve-node")
def retrieve_node(state: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Retrieve 节点：调用混合检索 + Reranker，返回 chunks 和 score。

    Args:
        state: AgentState 字典，包含 rewritten_query 等字段。
        config: LangGraph config 字典（可选），可能包含注入的 RAG 组件。

    Returns:
        包含 retrieved_chunks(list) 和 retrieval_score(float) 的字典。
        检索异常时返回 retrieved_chunks=[] 和 retrieval_score=0.0。
    """
    query: str = state.get("rewritten_query", "")

    try:
        # 1. 获取组件（优先注入，fallback 延迟创建）
        retriever = _get_retriever(config)
        reranker = _get_reranker(config)
        embedder = _get_embedder(config)

        # 2. 生成 query embedding
        query_embedding = get_query_embedding(embedder, query)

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

        # 5. Child → Parent 回溯后处理
        # promote 是可选优化步骤，失败时 fallback 到 reranked 结果
        try:
            vector_store = _get_vector_store(config)
            reranked = promote_children_to_parents(
                nodes=reranked,
                vector_store=vector_store,
                top_n=settings.RERANK_TOP_K,
            )
        except BaseException as e:
            logger.warning(
                "Child→Parent 提升异常，使用原始 rerank 结果: %s: %s",
                type(e).__name__,
                e,
            )

        # 6. 计算 retrieval_score（top-3 reranker score 均值）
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
