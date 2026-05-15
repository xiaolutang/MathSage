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
from app.rag.retrievers.reranker import RerankResult, has_fallback_results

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


# ---------------------------------------------------------------------------
# Source Key Diversity 后处理
# ---------------------------------------------------------------------------


def _extract_source_key(result: RerankResult) -> str:
    """从 RerankResult 的 metadata 中提取 source_key。

    source_key 格式: book|chapter|section，缺失字段用空字符串。

    Args:
        result: 待提取的 RerankResult。

    Returns:
        拼接后的 source_key 字符串。
    """
    metadata = result.metadata or {}
    book = metadata.get("book", "")
    chapter = metadata.get("chapter", "")
    section = metadata.get("section", "")
    return f"{book}|{chapter}|{section}"


def ensure_source_diversity(
    results: list[RerankResult],
    *,
    max_per_source_key: int,
    min_results: int,
) -> list[RerankResult]:
    """对检索结果按 source_key 做多样性后处理。

    同一 source_key（book|chapter|section）最多保留 max_per_source_key 个结果，
    超出的结果降级到溢出池。最终结果不足 min_results 时从溢出池按 score 降序补充。

    Fallback 结果（metadata._fallback=True）不参与 diversity 限制，始终保留。

    Args:
        results: 已按 score 降序排列的 RerankResult 列表。
        max_per_source_key: 每个 source_key 最多保留的结果数，0 表示禁用。
        min_results: 最终结果的最小数量，不足时从溢出池补充。

    Returns:
        经过多样性处理后的 RerankResult 列表。
    """
    if max_per_source_key <= 0:
        return results

    if not results:
        return []

    # 分离 fallback 和 non-fallback 结果
    fallback_results = [r for r in results if (r.metadata or {}).get("_fallback")]
    non_fallback = [r for r in results if not (r.metadata or {}).get("_fallback")]

    if not non_fallback:
        return results

    # 遍历 non-fallback 结果，按 source_key 限制数量
    kept: list[RerankResult] = []
    overflow: list[RerankResult] = []
    source_key_counts: dict[str, int] = {}

    for result in non_fallback:
        key = _extract_source_key(result)
        count = source_key_counts.get(key, 0)
        if count < max_per_source_key:
            kept.append(result)
            source_key_counts[key] = count + 1
        else:
            overflow.append(result)

    # 如果所有 source_key 都未超限，直接返回原列表
    if not overflow:
        return results

    # 结果不足 min_results 时从溢出池按 score 降序补充
    # 总数 = kept + fallback，只有不足时才补充
    current_total = len(kept) + len(fallback_results)
    need = min_results - current_total
    if need > 0 and overflow:
        # 溢出池已经保持原始输入顺序（即 score 降序），直接截取
        supplement = overflow[:need]
        kept.extend(supplement)

    # 重新组装并按原始全局排序
    final_set = {r.chunk_id for r in kept}
    final_set.update(r.chunk_id for r in fallback_results)
    final = [r for r in results if r.chunk_id in final_set]

    logger.info(
        "Source key diversity: max_per=%d, min_results=%d, "
        "input=%d, kept=%d, overflow=%d, fallback=%d, final=%d",
        max_per_source_key, min_results,
        len(results), len(kept), len(overflow),
        len(fallback_results), len(final),
    )

    return final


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

    # Source Key Diversity 后处理（promote 之后、返回 agent 之前）
    # reranker 降级时跳过 diversity：promote 后 fallback 标记可能丢失，
    # diversity 会误伤这些本应保护的结果
    if settings.SOURCE_KEY_MAX_PER > 0 and not reranker_degraded:
        diversity_min_results = max(3, settings.RERANK_TOP_K // 3)
        chunks = ensure_source_diversity(
            chunks,
            max_per_source_key=settings.SOURCE_KEY_MAX_PER,
            min_results=diversity_min_results,
        )

    return RetrievalPipelineResult(
        chunks=chunks,
        reranker_degraded=reranker_degraded,
        pre_rerank_results=pre_rerank,
        post_rerank_results=post_rerank,
    )
