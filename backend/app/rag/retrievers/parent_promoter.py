"""
Child → Parent 回溯后处理模块。

Rerank 后遍历结果，对 child chunk 通过 Chroma 查找对应 parent，
用完整父级上下文替代碎片化子级片段。

核心功能：
  - promote_children_to_parents() 封装 parent 查找和去重逻辑
  - 命中 child 时，用 parent chunk 的完整内容替换 child 内容
  - 多个 child 命中同一 parent 时只保留一次（去重）
  - parent 查找失败时 fallback 保留原 child
  - 去重后若结果不足 top_n，从候选池补充

架构约束：
  - 检索职责封装在 rag/retrievers/ 层，Agent 不直接操作 Chroma
  - 回溯后 parent 必须保留完整 citation 元数据
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Protocol

from app.rag.retrievers.reranker import RerankResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol：向量存储按 ID 查找接口
# ---------------------------------------------------------------------------


class VectorStore(Protocol):
    """向量存储的按 ID 查找协议。

    只需要 get_by_ids() 方法，不暴露完整的 ChromaVectorStore 接口，
    使 parent_promoter 可以与任何实现该协议的存储后端协作。
    """

    def get_by_ids(self, ids: List[str]) -> List[Dict[str, Any]]:
        """按 ID 列表获取文档。

        Args:
            ids: 文档 ID 列表。

        Returns:
            文档列表，每个元素含 id, text, metadata。
            对于不存在的 ID，不包含在返回结果中。
        """
        ...


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _build_id_to_doc_map(docs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """将文档列表构建为 id → doc 的映射。

    Args:
        docs: 文档列表，每个元素含 "id" 字段。

    Returns:
        以 id 为键、文档为值的字典。
    """
    return {doc["id"]: doc for doc in docs if "id" in doc}


def _make_promoted_result(
    parent_doc: Dict[str, Any],
    original_child: RerankResult,
) -> RerankResult:
    """用 parent 文档内容替换 child 结果，保留 child_index 用于溯源。

    Args:
        parent_doc: 从 Chroma 查到的 parent 文档，含 id, text, metadata。
        original_child: 原始的 child RerankResult。

    Returns:
        替换后的 RerankResult，text/metadata 来自 parent，score 来自 child。
    """
    parent_metadata = dict(parent_doc.get("metadata", {}))

    # 保留 child_index 用于溯源
    child_index = original_child.metadata.get("child_index")
    if child_index is not None:
        parent_metadata["child_index"] = child_index

    # 标记该结果是由 child 提升而来
    parent_metadata["_promoted_from"] = original_child.chunk_id

    return RerankResult(
        chunk_id=parent_doc["id"],
        text=parent_doc.get("text", ""),
        score=original_child.score,
        metadata=parent_metadata,
    )


def _apply_score_filter(
    results: List[RerankResult],
    promote_score_ratio: float,
) -> List[RerankResult]:
    """对 non-fallback 结果应用 score 相对阈值过滤。

    仅过滤 metadata._fallback 不为 True 的结果。
    Fallback 结果始终保留。
    过滤后 non-fallback 为空时回退到不过滤（保护 Context Recall）。

    Args:
        results: 待过滤的结果列表。
        promote_score_ratio: score 相对阈值比例（>0 时生效）。

    Returns:
        过滤后的结果列表（保持原始顺序）。
    """
    non_fallback = [r for r in results if not r.metadata.get("_fallback")]
    fallback = [r for r in results if r.metadata.get("_fallback")]

    if not non_fallback:
        logger.debug("Score 过滤跳过: non-fallback 为空（全部 fallback），不过滤")
        return results

    top_score = max(r.score for r in non_fallback)
    threshold = top_score * promote_score_ratio
    before_count = len(non_fallback)
    filtered_non_fallback = [
        r for r in non_fallback if r.score >= threshold
    ]
    if filtered_non_fallback:
        non_fallback = filtered_non_fallback
        logger.info(
            "Score 过滤: ratio=%.2f, top_score=%.4f, threshold=%.4f, "
            "filtered %d → %d non-fallback results",
            promote_score_ratio, top_score, threshold,
            before_count, len(filtered_non_fallback),
        )
    else:
        logger.info(
            "Score 过滤后 non-fallback 为空，回退到不过滤: "
            "ratio=%.2f, top_score=%.4f, threshold=%.4f",
            promote_score_ratio, top_score, threshold,
        )
    # 重新组装，保持原始相对顺序（输入已排序，filter 只删除元素）
    merged = non_fallback + fallback
    return merged


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def promote_children_to_parents(
    nodes: List[RerankResult],
    vector_store: Any,
    top_n: int,
    promote_score_ratio: float = 0.0,
) -> List[RerankResult]:
    """对 Rerank 结果执行 Child → Parent 回溯后处理。

    遍历 rerank 后的结果，对 chunk_type=child 的结果通过 vector_store
    查找对应 parent，用完整父级上下文替代碎片化子级片段。

    处理规则：
      1. chunk_type=parent 的结果不做处理，直接保留
      2. chunk_type=child 的结果通过 parent_id 查找 parent
      3. 找到 parent 后用 parent 的完整内容替换 child
      4. 多个 child 命中同一 parent 时只保留一次（去重），取 score 最高的
      5. parent 查找失败时（parent_id 为空或 Chroma 查不到）fallback 保留原 child
      6. 去重后若结果不足 top_n，从候选池补充（按原始 rerank 顺序）

    Score 过滤（promote_score_ratio > 0 时生效）：
      - 对 non-fallback 结果（metadata._fallback 不为 True），
        过滤 score < top_score * promote_score_ratio 的结果
      - Fallback 结果（metadata._fallback=True）不参与 score 过滤，始终保留
      - 过滤后 non-fallback 结果为空时，回退到不过滤（保护 Context Recall）

    Args:
        nodes: Reranker 重排后的 RerankResult 列表。
        vector_store: 实现 get_by_ids() 协议的向量存储实例。
        top_n: 期望的最终结果数量。
        promote_score_ratio: score 相对阈值比例（0.0~1.0），
            默认 0.0 即关闭过滤。仅对 non-fallback 结果生效。

    Returns:
        经过 child→parent 提升和去重后的 RerankResult 列表，长度不超过 top_n。
    """
    if not nodes:
        return []

    # ------------------------------------------------------------------
    # 第一步：分类——分离 child 和 parent
    # ------------------------------------------------------------------
    child_nodes: List[RerankResult] = []
    parent_nodes: List[RerankResult] = []
    # 记录原始顺序，用于后续补充
    original_order: Dict[str, int] = {}
    for idx, node in enumerate(nodes):
        original_order[node.chunk_id] = idx
        chunk_type = node.metadata.get("chunk_type", "")
        if chunk_type == "child":
            child_nodes.append(node)
        else:
            parent_nodes.append(node)

    # 没有 child，直接截断返回（但仍需做 score 过滤）
    if not child_nodes:
        result = nodes
        if promote_score_ratio > 0:
            result = _apply_score_filter(result, promote_score_ratio)
        return result[:top_n]

    # ------------------------------------------------------------------
    # 第二步：批量查找 parent 文档
    # ------------------------------------------------------------------
    # 收集所有去重的 parent_id
    parent_ids = list({
        node.metadata.get("parent_id", "")
        for node in child_nodes
        if node.metadata.get("parent_id")
    })

    parent_doc_map: Dict[str, Dict[str, Any]] = {}
    if parent_ids:
        try:
            parent_docs = vector_store.get_by_ids(parent_ids)
            parent_doc_map = _build_id_to_doc_map(parent_docs)
        except Exception as e:
            logger.warning(
                "Parent 文档查找异常: %s: %s, 所有 child 将 fallback 保留",
                type(e).__name__,
                e,
            )
            # parent_doc_map 保持空，所有 child 将 fallback

    # ------------------------------------------------------------------
    # 第三步：处理每个 child — 提升或 fallback
    # ------------------------------------------------------------------
    # 用 parent_id 聚类 child，同 parent_id 保留 score 最高的
    promoted_map: Dict[str, RerankResult] = {}  # parent_chunk_id → promoted result
    fallback_children: List[RerankResult] = []  # 查不到 parent 的 child，保留原样
    promoted_child_ids: set = set()  # 已成功提升的 child chunk_id 集合

    for child in child_nodes:
        parent_id = child.metadata.get("parent_id", "")

        if not parent_id:
            # parent_id 为空，fallback 保留原 child
            fallback_children.append(child)
            continue

        parent_doc = parent_doc_map.get(parent_id)
        if parent_doc is None:
            # Chroma 中查不到 parent，fallback 保留原 child
            logger.debug(
                "Parent 查找失败: parent_id=%s, child=%s, fallback 保留",
                parent_id,
                child.chunk_id,
            )
            fallback_children.append(child)
            continue

        # 标记此 child 已被成功提升
        promoted_child_ids.add(child.chunk_id)

        # 构建提升结果
        promoted = _make_promoted_result(parent_doc, child)

        # 去重：同一 parent_id 只保留 score 最高的
        if parent_id in promoted_map:
            existing = promoted_map[parent_id]
            if promoted.score > existing.score:
                promoted_map[parent_id] = promoted
        else:
            promoted_map[parent_id] = promoted

    # ------------------------------------------------------------------
    # 第四步：组装最终结果
    # ------------------------------------------------------------------
    # 结果由三部分组成：原始 parent + promoted parent + fallback child
    # 按原始 rerank 顺序排序

    promoted_results = list(promoted_map.values())
    all_results = parent_nodes + promoted_results + fallback_children

    # 去重（promoted 的 chunk_id 可能在 parent_nodes 中已存在）
    seen_chunk_ids: set = set()
    deduped_results: List[RerankResult] = []
    for result in all_results:
        if result.chunk_id not in seen_chunk_ids:
            seen_chunk_ids.add(result.chunk_id)
            deduped_results.append(result)

    # 按原始 rerank 顺序重排
    def _original_sort_key(r: RerankResult) -> int:
        # promoted 结果使用原始 child 的顺序
        promoted_from = r.metadata.get("_promoted_from", "")
        lookup_id = promoted_from if promoted_from else r.chunk_id
        return original_order.get(lookup_id, len(nodes))

    deduped_results.sort(key=_original_sort_key)

    # ------------------------------------------------------------------
    # Score 相对阈值过滤（仅 non-fallback 结果）
    # ------------------------------------------------------------------
    if promote_score_ratio > 0:
        deduped_results = _apply_score_filter(
            deduped_results, promote_score_ratio,
        )

    # 截断到 top_n
    final_results = deduped_results[:top_n]

    # 如果去重后不足 top_n，从原候选池中补充未包含的结果
    # 补充时排除已被成功提升的 child（它们已被 parent 替代）
    if len(final_results) < top_n:
        final_chunk_ids = {r.chunk_id for r in final_results}
        for node in nodes:
            if len(final_results) >= top_n:
                break
            # 跳过已被提升的 child（它们的 chunk_id 不在最终列表中但已被 parent 替代）
            if node.chunk_id in promoted_child_ids:
                continue
            if node.chunk_id not in final_chunk_ids:
                final_results.append(node)
                final_chunk_ids.add(node.chunk_id)

    logger.info(
        "Child→Parent 提升完成: children=%d, promoted=%d, fallback=%d, "
        "parents_kept=%d, final=%d",
        len(child_nodes),
        len(promoted_results),
        len(fallback_children),
        len(parent_nodes),
        len(final_results),
    )

    return final_results
