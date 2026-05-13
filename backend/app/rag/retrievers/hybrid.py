"""
混合检索 + RRF 融合模块。

实现 Dense（Chroma cosine）+ BM25 混合检索，通过 Reciprocal Rank Fusion (RRF)
融合排序。

核心功能：
  - HybridRetriever 组合 Dense 和 BM25 两个检索器
  - Dense 检索使用 ChromaVectorStore.query()
  - BM25 检索使用 BM25Retriever.retrieve()
  - RRF 融合公式：score = 1/(k + rank)，k 通过 Settings.RRF_K 配置（默认20）
  - 返回 top_k 结果（默认20）
  - 每个结果包含 chunk_id, text, score, metadata, source(dense/bm25/hybrid)

约束：
  - 不修改 ChromaVectorStore 和 BM25Retriever 的接口
  - 通过构造函数注入两个检索器
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.rag.retrievers.bm25 import RetrievalResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class HybridResult:
    """
    混合检索结果数据结构。

    Attributes:
        chunk_id: 文档块唯一标识符。
        text: 文档块文本内容。
        score: RRF 融合分数。
        metadata: 文档块元数据。
        source: 结果来源，取值为 "dense"、"bm25" 或 "hybrid"。
    """

    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: str = "hybrid"


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------


class HybridRetriever:
    """
    混合检索器：Dense + BM25 + RRF 融合。

    组合 Dense（ChromaVectorStore）和 BM25（BM25Retriever）两个检索器，
    通过 Reciprocal Rank Fusion (RRF) 融合排序。

    RRF 融合公式：
        score(chunk) = Σ 1/(k + rank_i)
        其中 rank_i 是 chunk 在第 i 个检索器中的排名（从 1 开始），
        k 默认从 Settings.RRF_K 读取（默认 20）。

    Args:
        dense_retriever: ChromaVectorStore 实例，提供 query() 方法。
        bm25_retriever: BM25Retriever 实例，提供 retrieve() 方法。
        rrf_k: RRF 参数 k，默认 None 时从 Settings.RRF_K 读取。
    """

    def __init__(
        self,
        dense_retriever: Any,
        bm25_retriever: Any,
        rrf_k: Optional[int] = None,
    ):
        from app.config import settings

        self._dense_retriever = dense_retriever
        self._bm25_retriever = bm25_retriever
        self._rrf_k = rrf_k if rrf_k is not None else settings.RRF_K

    @property
    def rrf_k(self) -> int:
        """返回 RRF 参数 k。"""
        return self._rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        query_embedding: Optional[List[float]] = None,
    ) -> List[HybridResult]:
        """
        执行混合检索并返回 RRF 融合后的结果。

        步骤：
          1. 并行执行 Dense 检索（top_k）和 BM25 检索（top_k）
          2. 对每个检索器的结果按排名计算 RRF 分数
          3. 对相同 chunk_id 的 RRF 分数求和
          4. 按 RRF 总分降序排序，返回 top_k 结果

        Args:
            query: 查询文本。
            top_k: 返回的最大结果数，默认 20。
            query_embedding: 查询嵌入向量，传递给 Dense 检索器。

        Returns:
            融合后的检索结果列表，按 RRF 分数降序排列。
        """
        # 边界处理
        if top_k <= 0 or not query or not query.strip():
            return []

        # 1. Dense 检索
        dense_results = self._dense_retrieve(query, top_k, query_embedding)

        # 2. BM25 检索
        bm25_results = self._bm25_retrieve(query, top_k)

        # 3. RRF 融合
        fused = self._rrf_fuse(dense_results, bm25_results)

        # 4. 截取 top_k
        fused_sorted = sorted(fused, key=lambda x: x.score, reverse=True)
        return fused_sorted[:top_k]

    def _dense_retrieve(
        self,
        query: str,
        top_k: int,
        query_embedding: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        执行 Dense 检索。

        当 query_embedding 为 None 时仍然尝试调用（用于 mock 测试场景），
        但在生产环境中 ChromaVectorStore.query() 需要 embedding 参数。

        Args:
            query: 查询文本。
            top_k: 返回的最大结果数。
            query_embedding: 查询嵌入向量。

        Returns:
            Dense 检索结果列表。
        """
        try:
            kwargs: Dict[str, Any] = {"top_k": top_k}
            if query_embedding is not None:
                kwargs["embedding"] = query_embedding
            return self._dense_retriever.query(**kwargs)
        except Exception as e:
            logger.error("Dense 检索异常: %s", e)
            return []

    def _bm25_retrieve(
        self,
        query: str,
        top_k: int,
    ) -> List[RetrievalResult]:
        """
        执行 BM25 检索。

        Args:
            query: 查询文本。
            top_k: 返回的最大结果数。

        Returns:
            BM25 检索结果列表。
        """
        try:
            return self._bm25_retriever.retrieve(query=query, top_k=top_k)
        except Exception as e:
            logger.error("BM25 检索异常: %s", e)
            return []

    def _rrf_fuse(
        self,
        dense_results: List[Dict[str, Any]],
        bm25_results: List[RetrievalResult],
    ) -> List[HybridResult]:
        """
        使用 RRF 公式融合 Dense 和 BM25 检索结果。

        RRF 融合公式：
            score(chunk) = Σ_{retrievers} 1/(k + rank)

        对于每个 chunk：
          - 如果同时出现在两个检索器中，source 为 "hybrid"
          - 如果仅出现在 Dense 中，source 为 "dense"
          - 如果仅出现在 BM25 中，source 为 "bm25"

        Args:
            dense_results: Dense 检索结果。
            bm25_results: BM25 检索结果。

        Returns:
            融合后的结果列表。
        """
        # chunk_id -> {score, text, metadata, sources}
        fused_map: Dict[str, Dict[str, Any]] = {}

        # 处理 Dense 结果（排名从 1 开始）
        for rank, result in enumerate(dense_results, start=1):
            chunk_id = result.get("id", "")
            if not chunk_id:
                continue

            rrf_score = 1.0 / (self._rrf_k + rank)

            if chunk_id in fused_map:
                fused_map[chunk_id]["score"] += rrf_score
                fused_map[chunk_id]["sources"].add("dense")
            else:
                fused_map[chunk_id] = {
                    "score": rrf_score,
                    "text": result.get("text", ""),
                    "metadata": result.get("metadata", {}),
                    "sources": {"dense"},
                }

        # 处理 BM25 结果（排名从 1 开始）
        for rank, result in enumerate(bm25_results, start=1):
            chunk_id = result.chunk_id
            if not chunk_id:
                continue

            rrf_score = 1.0 / (self._rrf_k + rank)

            if chunk_id in fused_map:
                fused_map[chunk_id]["score"] += rrf_score
                fused_map[chunk_id]["sources"].add("bm25")
            else:
                fused_map[chunk_id] = {
                    "score": rrf_score,
                    "text": result.text,
                    "metadata": result.metadata,
                    "sources": {"bm25"},
                }

        # 构建融合结果
        results: List[HybridResult] = []
        for chunk_id, data in fused_map.items():
            sources = data["sources"]
            if len(sources) > 1:
                source = "hybrid"
            elif "dense" in sources:
                source = "dense"
            else:
                source = "bm25"

            results.append(
                HybridResult(
                    chunk_id=chunk_id,
                    text=data["text"],
                    score=data["score"],
                    metadata=data["metadata"],
                    source=source,
                )
            )

        return results
