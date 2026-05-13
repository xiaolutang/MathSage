"""
RAG 组件注册中心。

提供 build_hybrid_retriever / build_reranker / build_embedder 工厂函数，
供 lifespan 注入或 retrieve_node 延迟创建使用。

分离自 retrieve.py，实现单一职责：
  - registry.py：RAG 管线组装工厂
  - retrieve.py：LangGraph 节点，只做调用
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 工厂函数
# ---------------------------------------------------------------------------


def build_embedder() -> Any:
    """构建 DashScope 嵌入模型实例。

    Returns:
        DashScopeEmbeddingWrapper 实例。
    """
    from app.rag.embeddings import DashScopeEmbeddingWrapper

    return DashScopeEmbeddingWrapper()


def build_reranker() -> Any:
    """构建 DashScope Reranker 实例。

    Returns:
        DashScopeReranker 实例。
    """
    from app.rag.retrievers.reranker import DashScopeReranker

    return DashScopeReranker(
        api_key=settings.DASHSCOPE_API_KEY,
        timeout=settings.RERANKER_TIMEOUT,
    )


def build_hybrid_retriever() -> Any:
    """构建 HybridRetriever 实例（Dense + BM25 混合检索）。

    首次调用时构建 BM25 索引（从 Chroma 加载全量文档），
    调用方应缓存此实例避免重复构建。

    Returns:
        HybridRetriever 实例。
    """
    retriever, _ = build_hybrid_retriever_bundle()
    return retriever


def build_hybrid_retriever_bundle() -> tuple[Any, Any]:
    """构建 HybridRetriever 及其同源 dense store。

    供需要同时复用检索器和 parent-promote 向量存储的调用方使用，
    避免上层通过私有属性反射 retriever 内部结构。

    Returns:
        (HybridRetriever 实例, ChromaVectorStore 实例)。
    """
    from app.rag.retrievers.hybrid import HybridRetriever
    from app.rag.vector_store import ChromaVectorStore
    from app.rag.retrievers.bm25 import BM25Retriever

    dense = ChromaVectorStore(
        collection_name=settings.CHROMA_COLLECTION_NAME,
    )

    # BM25 需要文档列表构建索引，从 Chroma 加载全量文档
    all_docs = dense.get_all_documents()
    bm25_docs = [
        {"chunk_id": d["id"], "text": d["text"], "metadata": d["metadata"]}
        for d in all_docs
    ]
    bm25 = BM25Retriever(documents=bm25_docs)

    return HybridRetriever(dense_retriever=dense, bm25_retriever=bm25), dense


def build_chroma_store() -> Any:
    """构建独立的 ChromaVectorStore 实例。

    供 health check 使用，与 HybridRetriever 解耦。
    如果 retriever/BM25 构建失败，Chroma 健康状态仍可独立检查。

    Returns:
        ChromaVectorStore 实例。
    """
    from app.rag.vector_store import ChromaVectorStore

    return ChromaVectorStore(collection_name=settings.CHROMA_COLLECTION_NAME)


def get_query_embedding(embedder: Any, query: str) -> list[float]:
    """生成 query 的嵌入向量。

    Args:
        embedder: 嵌入模型实例（DashScopeEmbeddingWrapper）。
        query: 查询文本。

    Returns:
        嵌入向量列表。
    """
    return embedder.get_text_embedding(query)
