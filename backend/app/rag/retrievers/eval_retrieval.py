"""
检索质量评估模块。

用 10-20 条标注 query 验证完整检索管道（Dense+BM25+RRF+Reranker）
的召回率和排序质量。

核心功能：
  - RetrievalEvalResult 包含 hit_rate_at_5, hit_rate_at_10, mrr, stage_metrics
  - evaluate_pipeline() 函数运行完整管道并返回评估结果
  - 支持各阶段（Dense/BM25/RRF/Reranker）的检索质量对比
  - mock 所有外部依赖（ChromaVectorStore、DashScopeReranker）

约束：
  - 不修改 ChromaVectorStore、BM25Retriever、HybridRetriever、DashScopeReranker 的接口
  - 通过构造函数注入所有依赖
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class StageMetric:
    """
    单个检索阶段的评估指标。

    Attributes:
        hit_rate_at_5: top-5 命中率。
        hit_rate_at_10: top-10 命中率。
        mrr: Mean Reciprocal Rank。
        avg_relevant_in_top5: top-5 中平均相关文档数。
    """

    hit_rate_at_5: float = 0.0
    hit_rate_at_10: float = 0.0
    mrr: float = 0.0
    avg_relevant_in_top5: float = 0.0


@dataclass
class QueryEvalResult:
    """
    单条 query 的评估结果。

    Attributes:
        query: 查询文本。
        relevant_chunk_ids: 标注的相关 chunk_id 集合。
        dense_top_ids: Dense 检索 top-k chunk_id 列表。
        bm25_top_ids: BM25 检索 top-k chunk_id 列表。
        rrf_top_ids: RRF 融合 top-k chunk_id 列表。
        reranker_top_ids: Reranker top-k chunk_id 列表。
        dense_hit: Dense top-5 是否命中。
        bm25_hit: BM25 top-5 是否命中。
        rrf_hit: RRF top-5 是否命中。
        reranker_hit: Reranker top-5 是否命中。
    """

    query: str
    relevant_chunk_ids: Set[str]
    dense_top_ids: List[str] = field(default_factory=list)
    bm25_top_ids: List[str] = field(default_factory=list)
    rrf_top_ids: List[str] = field(default_factory=list)
    reranker_top_ids: List[str] = field(default_factory=list)
    dense_hit: bool = False
    bm25_hit: bool = False
    rrf_hit: bool = False
    reranker_hit: bool = False


@dataclass
class RetrievalEvalResult:
    """
    检索管道评估结果。

    Attributes:
        hit_rate_at_5: Reranker top-5 命中率。
        hit_rate_at_10: Reranker top-10 命中率。
        mrr: Mean Reciprocal Rank。
        stage_metrics: 各阶段指标字典，key 为阶段名称。
        query_results: 各 query 的详细评估结果。
        total_queries: 总查询数。
        relevant_in_top5_count: top-5 中相关文档总数。
    """

    hit_rate_at_5: float = 0.0
    hit_rate_at_10: float = 0.0
    mrr: float = 0.0
    stage_metrics: Dict[str, StageMetric] = field(default_factory=dict)
    query_results: List[QueryEvalResult] = field(default_factory=list)
    total_queries: int = 0
    relevant_in_top5_count: int = 0


# ---------------------------------------------------------------------------
# 评估函数
# ---------------------------------------------------------------------------


def _compute_hit_rate(
    query_results: List[QueryEvalResult],
    top_k: int,
    id_field: str,
) -> float:
    """
    计算 top-k 命中率。

    Args:
        query_results: 各 query 的评估结果。
        top_k: top-k 的 k 值。
        id_field: 使用的 id 列表字段名。

    Returns:
        命中率 (0~1)。
    """
    if not query_results:
        return 0.0

    hits = 0
    for qr in query_results:
        ids = getattr(qr, id_field, [])[:top_k]
        if qr.relevant_chunk_ids.intersection(ids):
            hits += 1

    return hits / len(query_results)


def _compute_mrr(
    query_results: List[QueryEvalResult],
    id_field: str,
) -> float:
    """
    计算 Mean Reciprocal Rank。

    Args:
        query_results: 各 query 的评估结果。
        id_field: 使用的 id 列表字段名。

    Returns:
        MRR 值 (0~1)。
    """
    if not query_results:
        return 0.0

    rr_sum = 0.0
    for qr in query_results:
        ids = getattr(qr, id_field, [])
        for rank, cid in enumerate(ids, start=1):
            if cid in qr.relevant_chunk_ids:
                rr_sum += 1.0 / rank
                break

    return rr_sum / len(query_results)


def _compute_avg_relevant_in_top5(
    query_results: List[QueryEvalResult],
    id_field: str,
) -> float:
    """
    计算 top-5 中平均相关文档数。

    Args:
        query_results: 各 query 的评估结果。
        id_field: 使用的 id 列表字段名。

    Returns:
        平均相关文档数。
    """
    if not query_results:
        return 0.0

    total = 0
    for qr in query_results:
        ids = getattr(qr, id_field, [])[:5]
        count = len(qr.relevant_chunk_ids.intersection(ids))
        total += count

    return total / len(query_results)


def _compute_stage_metric(
    query_results: List[QueryEvalResult],
    id_field: str,
) -> StageMetric:
    """
    计算单个阶段的评估指标。

    Args:
        query_results: 各 query 的评估结果。
        id_field: 使用的 id 列表字段名。

    Returns:
        阶段评估指标。
    """
    return StageMetric(
        hit_rate_at_5=_compute_hit_rate(query_results, 5, id_field),
        hit_rate_at_10=_compute_hit_rate(query_results, 10, id_field),
        mrr=_compute_mrr(query_results, id_field),
        avg_relevant_in_top5=_compute_avg_relevant_in_top5(query_results, id_field),
    )


def evaluate_pipeline(
    test_queries: List[Dict[str, Any]],
    dense_retriever: Any,
    bm25_retriever: Any,
    reranker: Any,
    top_k: int = 20,
    top_n: int = 5,
) -> RetrievalEvalResult:
    """
    运行完整检索管道并评估质量。

    流程：
      1. 对每条 query 分别执行 Dense、BM25 检索
      2. 通过 HybridRetriever 执行 RRF 融合
      3. 通过 Reranker 重排
      4. 计算各阶段和最终的评估指标

    Args:
        test_queries: 测试 query 列表，每项含 query(str) 和 relevant_chunk_ids(list[str])。
        dense_retriever: Dense 检索器（mock 的 ChromaVectorStore）。
        bm25_retriever: BM25 检索器。
        reranker: Reranker（mock 的 DashScopeReranker）。
        top_k: RRF 融合返回的文档数，默认 20。
        top_n: Reranker 返回的文档数，默认 5。

    Returns:
        RetrievalEvalResult 评估结果。
    """
    from app.rag.retrievers.hybrid import HybridRetriever

    if not test_queries:
        return RetrievalEvalResult()

    # 创建 HybridRetriever
    hybrid = HybridRetriever(
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
    )

    query_results: List[QueryEvalResult] = []
    relevant_in_top5_count = 0

    for tq in test_queries:
        query_text = tq["query"]
        relevant_ids = set(tq["relevant_chunk_ids"])

        qr = QueryEvalResult(
            query=query_text,
            relevant_chunk_ids=relevant_ids,
        )

        # 1. Dense 检索
        try:
            dense_results = dense_retriever.query(top_k=top_k)
            qr.dense_top_ids = [r.get("id", "") for r in dense_results[:top_k]]
        except Exception as e:
            logger.error("Dense 检索评估异常: %s", e)
            qr.dense_top_ids = []

        # 2. BM25 检索
        try:
            bm25_results = bm25_retriever.retrieve(query=query_text, top_k=top_k)
            qr.bm25_top_ids = [r.chunk_id for r in bm25_results[:top_k]]
        except Exception as e:
            logger.error("BM25 检索评估异常: %s", e)
            qr.bm25_top_ids = []

        # 3. RRF 融合
        try:
            rrf_results = hybrid.retrieve(query=query_text, top_k=top_k)
            qr.rrf_top_ids = [r.chunk_id for r in rrf_results[:top_k]]
        except Exception as e:
            logger.error("RRF 融合评估异常: %s", e)
            qr.rrf_top_ids = []

        # 4. Reranker 重排
        try:
            rerank_results = reranker.rerank(
                query=query_text,
                documents=rrf_results if rrf_results else [],
                top_n=top_n,
            )
            qr.reranker_top_ids = [r.chunk_id for r in rerank_results[:top_n]]
        except Exception as e:
            logger.error("Reranker 评估异常: %s", e)
            qr.reranker_top_ids = []

        # 命中判断
        qr.dense_hit = bool(relevant_ids.intersection(qr.dense_top_ids[:5]))
        qr.bm25_hit = bool(relevant_ids.intersection(qr.bm25_top_ids[:5]))
        qr.rrf_hit = bool(relevant_ids.intersection(qr.rrf_top_ids[:5]))
        qr.reranker_hit = bool(relevant_ids.intersection(qr.reranker_top_ids[:5]))

        # 统计 top-5 相关文档数
        top5_ids = set(qr.reranker_top_ids[:5])
        relevant_count = len(relevant_ids.intersection(top5_ids))
        relevant_in_top5_count += relevant_count

        query_results.append(qr)

    # 计算各阶段指标
    stage_metrics: Dict[str, StageMetric] = {
        "dense": _compute_stage_metric(query_results, "dense_top_ids"),
        "bm25": _compute_stage_metric(query_results, "bm25_top_ids"),
        "rrf": _compute_stage_metric(query_results, "rrf_top_ids"),
        "reranker": _compute_stage_metric(query_results, "reranker_top_ids"),
    }

    # 计算最终指标（以 Reranker 为准）
    final_hit_rate_at_5 = _compute_hit_rate(query_results, 5, "reranker_top_ids")
    final_hit_rate_at_10 = _compute_hit_rate(query_results, 10, "reranker_top_ids")
    final_mrr = _compute_mrr(query_results, "reranker_top_ids")

    return RetrievalEvalResult(
        hit_rate_at_5=final_hit_rate_at_5,
        hit_rate_at_10=final_hit_rate_at_10,
        mrr=final_mrr,
        stage_metrics=stage_metrics,
        query_results=query_results,
        total_queries=len(query_results),
        relevant_in_top5_count=relevant_in_top5_count,
    )
