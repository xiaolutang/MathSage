"""
promote_children_to_parents() 单元测试。

测试覆盖（对应 B07 + B18 acceptance criteria）：
1. 单 child → parent 替换，内容完整
2. 多 child 同 parent 去重（3 个 child 命中同一 parent，去重后返回 1 个）
3. parent_id 为空时 fallback 保留原 child
4. Chroma 中查不到 parent_id 时 fallback 保留原 child
5. 混合 child + parent 结果中只处理 child 部分
6. 去重后不足 top_n 时从候选池补充
7. 纯 parent 结果不做处理
8. 空输入返回空列表
9. ratio=0.0 时不过滤（向后兼容）
10. ratio>0 时过滤低分 non-fallback 结果
11. 全 fallback 结果跳过 score 过滤
12. 过滤后 non-fallback 为空时回退到不过滤
13. 混合 fallback + non-fallback 场景
14. ratio=1.0 极端值
"""

import sys
import os
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.rag.retrievers.reranker import RerankResult
from app.rag.retrievers.parent_promoter import promote_children_to_parents


# ---------------------------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------------------------


def _make_child(
    chunk_id: str,
    parent_id: str,
    child_index: int,
    score: float,
    text: str = "",
    book: str = "高中数学必修一",
    chapter: str = "第一章",
    section: str = "1.1 集合",
    page: int = 10,
) -> RerankResult:
    """构建 child 类型的 RerankResult。"""
    return RerankResult(
        chunk_id=chunk_id,
        text=text or f"child content for {chunk_id}",
        score=score,
        metadata={
            "book": book,
            "chapter": chapter,
            "section": section,
            "page": page,
            "chunk_type": "child",
            "parent_id": parent_id,
            "child_index": child_index,
        },
    )


def _make_parent(
    chunk_id: str,
    score: float,
    text: str = "",
    book: str = "高中数学必修一",
    chapter: str = "第一章",
    section: str = "1.1 集合",
    page: int = 10,
) -> RerankResult:
    """构建 parent 类型的 RerankResult。"""
    return RerankResult(
        chunk_id=chunk_id,
        text=text or f"parent content for {chunk_id}",
        score=score,
        metadata={
            "book": book,
            "chapter": chapter,
            "section": section,
            "page": page,
            "chunk_type": "parent",
            "parent_id": None,
            "child_index": -1,
        },
    )


def _make_vector_store(parent_docs: dict) -> MagicMock:
    """构建 mock vector_store，根据 parent_docs 字典返回结果。

    Args:
        parent_docs: {parent_id: {"id": ..., "text": ..., "metadata": ...}}
    """
    vs = MagicMock()

    def fake_get_by_ids(ids):
        results = []
        for pid in ids:
            if pid in parent_docs:
                results.append(parent_docs[pid])
        return results

    vs.get_by_ids.side_effect = fake_get_by_ids
    return vs


# ---------------------------------------------------------------------------
# 测试类
# ---------------------------------------------------------------------------


class TestSingleChildToParent:
    """单 child → parent 替换，内容完整。"""

    def test_single_child_replaced_by_parent(self):
        """命中 child 后应替换为 parent，内容完整。"""
        parent_id = "book::1.1::p10_s0::parent"
        parent_text = "这是完整的 parent 内容，包含集合的定义、表示方法和运算。"

        child = _make_child(
            chunk_id="book::1.1::p10_s0::child::0",
            parent_id=parent_id,
            child_index=0,
            score=0.9,
            text="这是 parent 的一部分内容...",
        )

        vs = _make_vector_store({
            parent_id: {
                "id": parent_id,
                "text": parent_text,
                "metadata": {
                    "book": "高中数学必修一",
                    "chapter": "第一章",
                    "section": "1.1 集合",
                    "page": 10,
                    "chunk_type": "parent",
                },
            },
        })

        result = promote_children_to_parents([child], vs, top_n=5)

        assert len(result) == 1
        assert result[0].chunk_id == parent_id
        assert result[0].text == parent_text
        assert result[0].score == 0.9  # 保留 child 的 score

    def test_promoted_parent_retains_citation_metadata(self):
        """提升后的 parent 必须保留完整 citation 元数据（book/chapter/section/page）。"""
        parent_id = "book::1.1::p10_s0::parent"

        child = _make_child(
            chunk_id="book::1.1::p10_s0::child::0",
            parent_id=parent_id,
            child_index=0,
            score=0.85,
        )

        vs = _make_vector_store({
            parent_id: {
                "id": parent_id,
                "text": "parent text",
                "metadata": {
                    "book": "高中数学必修一",
                    "chapter": "第一章 集合与函数",
                    "section": "1.1 集合",
                    "page": 10,
                    "chunk_type": "parent",
                },
            },
        })

        result = promote_children_to_parents([child], vs, top_n=5)

        assert len(result) == 1
        meta = result[0].metadata
        assert meta["book"] == "高中数学必修一"
        assert meta["chapter"] == "第一章 集合与函数"
        assert meta["section"] == "1.1 集合"
        assert meta["page"] == 10
        assert meta["chunk_type"] == "parent"
        # child_index 保留用于溯源
        assert meta["child_index"] == 0

    def test_promoted_from_field_for_tracing(self):
        """提升结果应包含 _promoted_from 字段标记来源 child。"""
        parent_id = "book::1.1::p10_s0::parent"
        child_chunk_id = "book::1.1::p10_s0::child::0"

        child = _make_child(
            chunk_id=child_chunk_id,
            parent_id=parent_id,
            child_index=0,
            score=0.9,
        )

        vs = _make_vector_store({
            parent_id: {
                "id": parent_id,
                "text": "parent text",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents([child], vs, top_n=5)

        assert result[0].metadata["_promoted_from"] == child_chunk_id


class TestMultipleChildrenSameParent:
    """多 child 同 parent 去重。"""

    def test_three_children_same_parent_deduped_to_one(self):
        """3 个 child 命中同一 parent，去重后只返回 1 个 parent。"""
        parent_id = "book::1.1::p10_s0::parent"

        children = [
            _make_child("child::0", parent_id, 0, 0.95),
            _make_child("child::1", parent_id, 1, 0.85),
            _make_child("child::2", parent_id, 2, 0.75),
        ]

        vs = _make_vector_store({
            parent_id: {
                "id": parent_id,
                "text": "完整的 parent 内容",
                "metadata": {"chunk_type": "parent", "book": "数学", "chapter": "第一章"},
            },
        })

        result = promote_children_to_parents(children, vs, top_n=5)

        assert len(result) == 1
        assert result[0].chunk_id == parent_id
        # 保留 score 最高的 child 的 score
        assert result[0].score == 0.95

    def test_keeps_highest_score_child_for_promoted_parent(self):
        """去重后保留 score 最高的 child 的 score 和 child_index。"""
        parent_id = "book::1.1::p10_s0::parent"

        children = [
            _make_child("child::0", parent_id, 0, 0.7),
            _make_child("child::1", parent_id, 1, 0.95),  # 最高 score
            _make_child("child::2", parent_id, 2, 0.8),
        ]

        vs = _make_vector_store({
            parent_id: {
                "id": parent_id,
                "text": "parent text",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents(children, vs, top_n=5)

        assert result[0].score == 0.95
        assert result[0].metadata["child_index"] == 1


class TestParentLookupFailure:
    """parent 查找失败时的 fallback 行为。"""

    def test_empty_parent_id_fallback(self):
        """parent_id 为空时 fallback 保留原 child。"""
        child = RerankResult(
            chunk_id="child_no_parent",
            text="child text",
            score=0.9,
            metadata={
                "chunk_type": "child",
                "parent_id": "",  # 空 parent_id
                "child_index": 0,
            },
        )

        vs = _make_vector_store({})

        result = promote_children_to_parents([child], vs, top_n=5)

        assert len(result) == 1
        assert result[0].chunk_id == "child_no_parent"
        assert result[0].text == "child text"

    def test_missing_parent_id_key_fallback(self):
        """metadata 中没有 parent_id 键时 fallback 保留原 child。"""
        child = RerankResult(
            chunk_id="child_no_pid_key",
            text="child text",
            score=0.8,
            metadata={
                "chunk_type": "child",
                # 没有 parent_id 键
                "child_index": 0,
            },
        )

        vs = _make_vector_store({})

        result = promote_children_to_parents([child], vs, top_n=5)

        assert len(result) == 1
        assert result[0].chunk_id == "child_no_pid_key"

    def test_parent_not_in_chroma_fallback(self):
        """Chroma 中查不到 parent_id 时 fallback 保留原 child。"""
        child = _make_child(
            chunk_id="child_orphan",
            parent_id="nonexistent_parent_id",
            child_index=0,
            score=0.85,
        )

        # vector_store 返回空（查不到 parent）
        vs = _make_vector_store({})

        result = promote_children_to_parents([child], vs, top_n=5)

        assert len(result) == 1
        assert result[0].chunk_id == "child_orphan"
        assert result[0].text == "child content for child_orphan"

    def test_vector_store_exception_fallback(self):
        """vector_store.get_by_ids 抛异常时所有 child fallback 保留。"""
        child = _make_child(
            chunk_id="child_exception",
            parent_id="some_parent",
            child_index=0,
            score=0.9,
        )

        vs = MagicMock()
        vs.get_by_ids.side_effect = Exception("Chroma connection error")

        result = promote_children_to_parents([child], vs, top_n=5)

        assert len(result) == 1
        assert result[0].chunk_id == "child_exception"


class TestMixedChildAndParent:
    """混合 child + parent 结果中只处理 child 部分。"""

    def test_parent_nodes_preserved_untouched(self):
        """chunk_type=parent 的结果不做处理，直接保留。"""
        parent_node = _make_parent("parent_A", score=0.92)
        child = _make_child("child_B", "parent_X", 0, 0.85)

        vs = _make_vector_store({
            "parent_X": {
                "id": "parent_X",
                "text": "parent X full content",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents([parent_node, child], vs, top_n=5)

        # 应有 2 条结果：原始 parent_A + promoted parent_X
        assert len(result) == 2
        # 原始 parent_A 保持不变
        ids = [r.chunk_id for r in result]
        assert "parent_A" in ids
        assert "parent_X" in ids

    def test_only_children_are_promoted(self):
        """只有 child 类型被提升，parent 类型原样保留。"""
        nodes = [
            _make_parent("parent_1", score=0.9),
            _make_child("child_1", "parent_2", 0, 0.85),
            _make_parent("parent_3", score=0.7),
        ]

        vs = _make_vector_store({
            "parent_2": {
                "id": "parent_2",
                "text": "parent 2 content",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents(nodes, vs, top_n=5)

        assert len(result) == 3
        ids = {r.chunk_id for r in result}
        assert ids == {"parent_1", "parent_2", "parent_3"}


class TestPureParentResults:
    """纯 parent 结果不做处理。"""

    def test_all_parents_no_modification(self):
        """全部为 parent 时直接截断返回，不调用 vector_store。"""
        parents = [
            _make_parent("parent_1", score=0.9),
            _make_parent("parent_2", score=0.8),
            _make_parent("parent_3", score=0.7),
        ]

        vs = MagicMock()

        result = promote_children_to_parents(parents, vs, top_n=5)

        assert len(result) == 3
        assert result[0].chunk_id == "parent_1"
        assert result[1].chunk_id == "parent_2"
        assert result[2].chunk_id == "parent_3"
        # 不应调用 vector_store
        vs.get_by_ids.assert_not_called()


class TestTopNSupplement:
    """去重后不足 top_n 时从候选池补充。"""

    def test_supplement_from_candidate_pool(self):
        """去重后不足 top_n 时从原列表补充未提升的节点。"""
        parent_id = "shared_parent"

        # 3 个 child 命中同一 parent + 2 个独立 parent
        # 去重后：1 promoted parent + 2 原始 parent = 3，需要 top_n=5
        # 补充：不补充已提升的 child（child::1, child::2），因为没有更多候选项
        nodes = [
            _make_child("child::0", parent_id, 0, 0.95),
            _make_child("child::1", parent_id, 1, 0.85),
            _make_child("child::2", parent_id, 2, 0.75),
            _make_parent("parent_Z", score=0.70),
            _make_parent("parent_W", score=0.60),
        ]

        vs = _make_vector_store({
            parent_id: {
                "id": parent_id,
                "text": "parent full content",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents(nodes, vs, top_n=5)

        # promoted 1 + 原始 parent 2 = 3，top_n=5
        # 已提升 child 不补充，所以最终 3 个
        assert len(result) == 3
        ids = [r.chunk_id for r in result]
        assert parent_id in ids
        assert "parent_Z" in ids
        assert "parent_W" in ids

    def test_supplement_with_fallback_children(self):
        """去重后不足 top_n 时补充 fallback child（查不到 parent 的 child）。"""
        nodes = [
            _make_child("child_promoted", "parent_X", 0, 0.95),
            _make_child("child_fallback", "missing_parent", 0, 0.80),  # parent 查不到
        ]

        vs = _make_vector_store({
            "parent_X": {
                "id": "parent_X",
                "text": "parent X content",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents(nodes, vs, top_n=5)

        # promoted 1 + fallback 1 = 2
        assert len(result) == 2
        ids = [r.chunk_id for r in result]
        assert "parent_X" in ids
        assert "child_fallback" in ids

    def test_no_supplement_beyond_top_n(self):
        """结果不超过 top_n。"""
        nodes = [
            _make_parent("parent_1", score=0.9),
            _make_parent("parent_2", score=0.8),
            _make_parent("parent_3", score=0.7),
            _make_parent("parent_4", score=0.6),
        ]

        vs = MagicMock()

        result = promote_children_to_parents(nodes, vs, top_n=2)

        assert len(result) == 2


class TestEmptyInput:
    """空输入返回空列表。"""

    def test_empty_list_returns_empty(self):
        """空输入返回空列表。"""
        vs = MagicMock()
        result = promote_children_to_parents([], vs, top_n=5)
        assert result == []


class TestOriginalOrderPreserved:
    """原始 rerank 顺序应尽量保持。"""

    def test_mixed_results_preserve_order(self):
        """混合 child + parent 结果应按原始 rerank 顺序排列。"""
        nodes = [
            _make_child("child_A", "parent_X", 0, 0.95),  # rank 0
            _make_parent("parent_B", score=0.90),          # rank 1
            _make_child("child_C", "parent_Y", 0, 0.85),   # rank 2
        ]

        vs = _make_vector_store({
            "parent_X": {
                "id": "parent_X",
                "text": "parent X content",
                "metadata": {"chunk_type": "parent"},
            },
            "parent_Y": {
                "id": "parent_Y",
                "text": "parent Y content",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents(nodes, vs, top_n=5)

        # promoted parent_X + parent_B + promoted parent_Y = 3
        assert len(result) == 3
        # 顺序：promoted parent_X (原 child_A) → parent_B → promoted parent_Y (原 child_C)
        assert result[0].chunk_id == "parent_X"
        assert result[1].chunk_id == "parent_B"
        assert result[2].chunk_id == "parent_Y"


class TestDeduplicationEdgeCases:
    """去重边界情况。"""

    def test_promoted_parent_dedup_with_existing_parent(self):
        """如果 child 提升后的 parent 与已存在的 parent 重复，去重。"""
        parent_id = "parent_A"

        nodes = [
            _make_parent(parent_id, score=0.9),
            _make_child("child_A", parent_id, 0, 0.85),
        ]

        vs = _make_vector_store({
            parent_id: {
                "id": parent_id,
                "text": "parent A content",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents(nodes, vs, top_n=5)

        # 去重后只有 1 个 parent_A
        assert len(result) == 1
        assert result[0].chunk_id == parent_id


# ---------------------------------------------------------------------------
# B18: Score 相对阈值过滤测试
# ---------------------------------------------------------------------------


def _make_fallback_parent(
    chunk_id: str,
    score: float,
    text: str = "",
) -> RerankResult:
    """构建带 _fallback=True 标记的 parent 类型 RerankResult。"""
    return RerankResult(
        chunk_id=chunk_id,
        text=text or f"fallback content for {chunk_id}",
        score=score,
        metadata={
            "chunk_type": "parent",
            "_fallback": True,
            "_original_source": "hybrid",
        },
    )


class TestScoreFilterDisabled:
    """ratio=0.0 时不过滤（向后兼容）。"""

    def test_ratio_zero_no_filtering(self):
        """promote_score_ratio=0.0 时所有结果保留，行为与修改前一致。"""
        nodes = [
            _make_parent("p1", score=0.9),
            _make_parent("p2", score=0.5),
            _make_parent("p3", score=0.1),
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=0.0,
        )

        assert len(result) == 3

    def test_ratio_zero_default_parameter(self):
        """不传 promote_score_ratio 参数时默认不过滤。"""
        nodes = [
            _make_parent("p1", score=0.9),
            _make_parent("p2", score=0.1),
        ]

        vs = MagicMock()
        result = promote_children_to_parents(nodes, vs, top_n=5)

        assert len(result) == 2


class TestScoreFilterActive:
    """ratio>0 时过滤低分 non-fallback 结果。"""

    def test_filter_low_score_results(self):
        """ratio=0.2 时 score < top_score*0.2 的 non-fallback 结果被过滤。"""
        # top_score = 0.9, threshold = 0.9 * 0.2 = 0.18
        # score=0.1 < 0.18 → 被过滤
        nodes = [
            _make_parent("p1", score=0.9),
            _make_parent("p2", score=0.5),
            _make_parent("p3", score=0.1),  # 应被过滤
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=0.2,
        )

        assert len(result) == 2
        ids = [r.chunk_id for r in result]
        assert "p1" in ids
        assert "p2" in ids
        assert "p3" not in ids

    def test_ratio_0_5_filters_half(self):
        """ratio=0.5 时 score < top_score*0.5 的结果被过滤。"""
        # top_score = 0.8, threshold = 0.4
        nodes = [
            _make_parent("p1", score=0.8),
            _make_parent("p2", score=0.5),
            _make_parent("p3", score=0.3),  # 被过滤
            _make_parent("p4", score=0.1),  # 被过滤
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=0.5,
        )

        assert len(result) == 2
        ids = [r.chunk_id for r in result]
        assert "p1" in ids
        assert "p2" in ids


class TestScoreFilterAllFallback:
    """全 fallback 结果时跳过 score 过滤。"""

    def test_all_fallback_preserved(self):
        """所有结果都是 fallback 时，不管 ratio 多大都不过滤。"""
        nodes = [
            _make_fallback_parent("fb1", score=0.9),
            _make_fallback_parent("fb2", score=0.1),
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=0.9,
        )

        assert len(result) == 2

    def test_all_fallback_with_children(self):
        """全 fallback child 结果不过滤。"""
        child = _make_child("child_fb", "parent_X", 0, 0.1)
        child.metadata["_fallback"] = True

        vs = _make_vector_store({})

        result = promote_children_to_parents(
            [child], vs, top_n=5, promote_score_ratio=0.9,
        )

        assert len(result) == 1
        assert result[0].chunk_id == "child_fb"


class TestScoreFilterNoNonFallback:
    """non-fallback 为空时（全部 fallback）跳过 score 过滤。"""

    def test_all_fallback_skip_filter(self):
        """所有结果都是 fallback 时跳过 score 过滤，全部保留。"""
        nodes = [
            _make_fallback_parent("fb1", score=0.9),
            _make_fallback_parent("fb2", score=0.1),
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=0.5,
        )

        # 全 fallback，不过滤
        assert len(result) == 2


class TestScoreFilterMixedFallbackNonFallback:
    """混合 fallback + non-fallback 场景。"""

    def test_only_non_fallback_filtered(self):
        """只过滤 non-fallback 部分，fallback 始终保留。"""
        # non-fallback: top_score=0.9, threshold=0.9*0.3=0.27
        # p2 score=0.5 >= 0.27 → 保留
        # p3 score=0.1 < 0.27 → 过滤
        # fallback fb1 fb2 始终保留
        nodes = [
            _make_parent("p1", score=0.9),
            _make_parent("p2", score=0.5),
            _make_parent("p3", score=0.1),
            _make_fallback_parent("fb1", score=0.3),
            _make_fallback_parent("fb2", score=0.05),
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=0.3,
        )

        assert len(result) == 4
        ids = [r.chunk_id for r in result]
        assert "p1" in ids
        assert "p2" in ids
        assert "p3" not in ids
        assert "fb1" in ids
        assert "fb2" in ids

    def test_mixed_with_child_promotion(self):
        """混合 fallback 和 child promotion 场景下 score 过滤正常工作。"""
        # child 被提升后为 non-fallback，score 来自 child
        nodes = [
            _make_child("child_A", "parent_X", 0, 0.9),
            _make_child("child_B", "parent_Y", 0, 0.1),  # 低分 child
            _make_fallback_parent("fb1", score=0.05),
        ]

        vs = _make_vector_store({
            "parent_X": {
                "id": "parent_X",
                "text": "parent X content",
                "metadata": {"chunk_type": "parent"},
            },
            "parent_Y": {
                "id": "parent_Y",
                "text": "parent Y content",
                "metadata": {"chunk_type": "parent"},
            },
        })

        # ratio=0.5, threshold=0.9*0.5=0.45
        # child_B promoted score=0.1 < 0.45 → 过滤
        # fb1 始终保留
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=0.5,
        )

        assert len(result) == 2
        ids = [r.chunk_id for r in result]
        assert "parent_X" in ids
        assert "fb1" in ids
        assert "parent_Y" not in ids


class TestScoreFilterExtremeRatio:
    """ratio=1.0 极端值。"""

    def test_ratio_one_keeps_only_top_score(self):
        """ratio=1.0 时只有 score >= top_score 的结果保留（即 top_score 本身和等分的）。"""
        nodes = [
            _make_parent("p1", score=0.9),  # top_score, threshold=0.9
            _make_parent("p2", score=0.9),  # 等于 threshold，保留
            _make_parent("p3", score=0.89), # < threshold，过滤
            _make_parent("p4", score=0.5),  # < threshold，过滤
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=1.0,
        )

        assert len(result) == 2
        ids = [r.chunk_id for r in result]
        assert "p1" in ids
        assert "p2" in ids

    def test_ratio_one_with_fallback(self):
        """ratio=1.0 时 fallback 结果不受影响。"""
        nodes = [
            _make_parent("p1", score=0.9),
            _make_parent("p2", score=0.5),
            _make_fallback_parent("fb1", score=0.1),
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=1.0,
        )

        assert len(result) == 2
        ids = [r.chunk_id for r in result]
        assert "p1" in ids
        assert "fb1" in ids


class TestScoreFilterBackwardCompatible:
    """回归测试：默认参数行为与修改前完全一致。"""

    def test_default_ratio_same_as_before(self):
        """默认 promote_score_ratio=0.0 时结果与修改前完全一致。"""
        nodes = [
            _make_parent("p1", score=0.9),
            _make_parent("p2", score=0.1),
            _make_fallback_parent("fb1", score=0.05),
        ]

        vs = MagicMock()
        result = promote_children_to_parents(
            nodes, vs, top_n=5,
        )

        assert len(result) == 3

    def test_with_child_promotion_no_ratio(self):
        """有 child promotion 但 ratio=0 时行为不变。"""
        nodes = [
            _make_child("child_A", "parent_X", 0, 0.95),
            _make_parent("p1", score=0.85),
            _make_child("child_B", "parent_Y", 0, 0.75),
        ]

        vs = _make_vector_store({
            "parent_X": {
                "id": "parent_X",
                "text": "parent X content",
                "metadata": {"chunk_type": "parent"},
            },
            "parent_Y": {
                "id": "parent_Y",
                "text": "parent Y content",
                "metadata": {"chunk_type": "parent"},
            },
        })

        result = promote_children_to_parents(
            nodes, vs, top_n=5, promote_score_ratio=0.0,
        )

        assert len(result) == 3
        ids = [r.chunk_id for r in result]
        assert "parent_X" in ids
        assert "p1" in ids
        assert "parent_Y" in ids
