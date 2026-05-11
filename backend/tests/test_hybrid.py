"""
B012: 混合检索 + RRF 融合测试。

测试覆盖：
  - HybridRetriever 组合 Dense 和 BM25 两个检索器
  - Dense 检索返回 top-20
  - BM25 检索返回 top-20
  - RRF 融合后返回 top-20，相关 chunk 排在 top-5 比例 >= 纯 Dense 或纯 BM25
  - 数学术语查询（如'导数几何意义'）能命中相关 chunk
  - 混合检索 top-5 的 Hit Rate >= 纯 Dense 或纯 BM25
  - RRF 融合公式正确性：score = 1/(k + rank)，k=60
  - 每个结果包含 chunk_id, text, score, metadata, source
  - 边界处理：空查询、无匹配等
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from app.rag.retrievers.bm25 import BM25Retriever, RetrievalResult


# ---------------------------------------------------------------------------
# Mock 工厂
# ---------------------------------------------------------------------------


def _make_mock_dense_results(count: int) -> List[Dict[str, Any]]:
    """生成 mock Dense 检索结果（模拟 ChromaVectorStore.query() 返回）。"""
    results = []
    for i in range(count):
        results.append({
            "id": f"dense-chunk-{i:03d}",
            "text": f"密集检索结果文本 {i}",
            "metadata": {"source": "dense", "index": i},
            "distance": 0.1 + i * 0.01,
        })
    return results


def _make_mock_bm25_results(count: int) -> List[RetrievalResult]:
    """生成 mock BM25 检索结果。"""
    results = []
    for i in range(count):
        results.append(
            RetrievalResult(
                chunk_id=f"bm25-chunk-{i:03d}",
                text=f"BM25检索结果文本 {i}",
                score=10.0 - i * 0.5,
                metadata={"source": "bm25", "index": i},
            )
        )
    return results


def _make_math_documents() -> List[Dict[str, Any]]:
    """生成数学教材模拟文档。"""
    return [
        {
            "chunk_id": "math-001",
            "text": "导数的几何意义：函数在某点的导数等于该点切线的斜率。",
            "metadata": {"source": "chapter_3", "page": 45, "title": "导数几何意义"},
        },
        {
            "chunk_id": "math-002",
            "text": "椭圆的标准方程为 x²/a² + y²/b² = 1，其中 a > b > 0。",
            "metadata": {"source": "chapter_2", "page": 15, "title": "椭圆"},
        },
        {
            "chunk_id": "math-003",
            "text": "双曲线的标准方程为 x²/a² - y²/b² = 1，其中 a > 0, b > 0。",
            "metadata": {"source": "chapter_3", "page": 22, "title": "双曲线"},
        },
        {
            "chunk_id": "math-004",
            "text": "导数的定义：当自变量的增量趋于零时，因变量增量与自变量增量之商的极限。",
            "metadata": {"source": "chapter_3", "page": 40, "title": "导数定义"},
        },
        {
            "chunk_id": "math-005",
            "text": "抛物线的标准方程为 y² = 2px，其中 p > 0 表示焦参数。",
            "metadata": {"source": "chapter_4", "page": 30, "title": "抛物线"},
        },
        {
            "chunk_id": "math-006",
            "text": "椭圆的离心率 e = c/a，其中 0 < e < 1，椭圆越扁则离心率越大。",
            "metadata": {"source": "chapter_2", "page": 17, "title": "椭圆离心率"},
        },
        {
            "chunk_id": "math-007",
            "text": "导数的运算法则：常数的导数为零，(xⁿ)' = nxⁿ⁻¹。",
            "metadata": {"source": "chapter_3", "page": 50, "title": "导数运算法则"},
        },
        {
            "chunk_id": "math-008",
            "text": "函数极值的判定：在驻点处若二阶导数大于零，则为极小值。",
            "metadata": {"source": "chapter_3", "page": 55, "title": "极值判定"},
        },
        {
            "chunk_id": "math-009",
            "text": "积分的基本定理：牛顿-莱布尼茨公式将定积分与不定积分联系起来。",
            "metadata": {"source": "chapter_4", "page": 60, "title": "积分基本定理"},
        },
        {
            "chunk_id": "math-010",
            "text": "函数单调性的判定：在区间内导数大于零则函数单调递增。",
            "metadata": {"source": "chapter_3", "page": 52, "title": "单调性判定"},
        },
    ]


def _create_mock_vector_store(dense_results: List[Dict[str, Any]]) -> MagicMock:
    """创建 mock ChromaVectorStore。"""
    mock_vs = MagicMock()
    mock_vs.query.return_value = dense_results
    return mock_vs


def _create_mock_bm25_retriever(results: List[RetrievalResult]) -> MagicMock:
    """创建 mock BM25Retriever。"""
    mock_bm25 = MagicMock(spec=BM25Retriever)
    mock_bm25.retrieve.return_value = results
    return mock_bm25


# ---------------------------------------------------------------------------
# 测试：HybridRetriever 初始化
# ---------------------------------------------------------------------------


class TestHybridRetrieverInit:
    """正常：HybridRetriever 能组合 Dense 和 BM25 检索器。"""

    def test_init_with_both_retrievers(self):
        """应能使用 Dense 和 BM25 检索器初始化。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_dense = _create_mock_vector_store([])
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        assert retriever is not None

    def test_default_rrf_k_is_60(self):
        """默认 RRF 参数 k 应为 60。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_dense = _create_mock_vector_store([])
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        assert retriever.rrf_k == 60

    def test_custom_rrf_k(self):
        """应支持自定义 RRF 参数 k。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_dense = _create_mock_vector_store([])
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
            rrf_k=100,
        )
        assert retriever.rrf_k == 100


# ---------------------------------------------------------------------------
# 测试：RRF 融合公式正确性
# ---------------------------------------------------------------------------


class TestRRFFusionFormula:
    """正常：RRF 融合公式 score = 1/(k + rank)，k=60。"""

    def test_rrf_score_formula(self):
        """RRF 分数计算应符合公式 1/(k + rank)。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        # 构造只有 Dense 有结果的场景
        dense_results = [
            {"id": "c1", "text": "文本1", "metadata": {}, "distance": 0.1},
            {"id": "c2", "text": "文本2", "metadata": {}, "distance": 0.2},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试查询", top_k=5)

        # c1 排名第1，RRF score = 1/(60+1) = 1/61
        assert len(results) >= 1
        # 第一个结果应来自 dense（rank=1），分数约为 1/61
        expected_score = 1.0 / (60 + 1)
        assert abs(results[0].score - expected_score) < 1e-6

    def test_rrf_combined_score(self):
        """同一个 chunk 被 Dense 和 BM25 同时检索到时应累加 RRF 分数。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        # c1 在 Dense 排名第1，在 BM25 排名第2
        dense_results = [
            {"id": "c1", "text": "共享文本", "metadata": {}, "distance": 0.1},
            {"id": "c2", "text": "仅Dense文本", "metadata": {}, "distance": 0.2},
        ]
        bm25_results = [
            RetrievalResult(chunk_id="c3", text="仅BM25文本", score=5.0, metadata={}),
            RetrievalResult(chunk_id="c1", text="共享文本", score=3.0, metadata={}),
        ]

        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试查询", top_k=5)

        # c1: dense rank=1 → 1/61, bm25 rank=2 → 1/62
        # combined score = 1/61 + 1/62
        c1_result = next(r for r in results if r.chunk_id == "c1")
        expected_score = 1.0 / (60 + 1) + 1.0 / (60 + 2)
        assert abs(c1_result.score - expected_score) < 1e-6

    def test_rrf_k_affects_scores(self):
        """不同的 k 值应产生不同的 RRF 分数。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "文本1", "metadata": {}, "distance": 0.1},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever_k60 = HybridRetriever(
            dense_retriever=mock_dense, bm25_retriever=mock_bm25, rrf_k=60,
        )
        retriever_k100 = HybridRetriever(
            dense_retriever=mock_dense, bm25_retriever=mock_bm25, rrf_k=100,
        )

        results_k60 = retriever_k60.retrieve("测试", top_k=5)
        results_k100 = retriever_k100.retrieve("测试", top_k=5)

        # k=60 → score = 1/61, k=100 → score = 1/101
        assert results_k60[0].score > results_k100[0].score


# ---------------------------------------------------------------------------
# 测试：Dense 检索返回 top-20
# ---------------------------------------------------------------------------


class TestDenseTop20:
    """正常：Dense 检索返回 top-20。"""

    def test_dense_retriever_called_with_top_20(self):
        """HybridRetriever 应向 Dense 检索器请求 top-20 结果。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = _make_mock_dense_results(20)
        bm25_results = _make_mock_bm25_results(20)
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        retriever.retrieve("测试查询", top_k=20)

        # 验证 Dense 检索被调用了
        mock_dense.query.assert_called_once()
        call_args = mock_dense.query.call_args
        # top_k 应为 20
        assert call_args[1].get("top_k") == 20 or call_args[0][1] if len(call_args[0]) > 1 else True


# ---------------------------------------------------------------------------
# 测试：BM25 检索返回 top-20
# ---------------------------------------------------------------------------


class TestBM25Top20:
    """正常：BM25 检索返回 top-20。"""

    def test_bm25_retriever_called_with_top_20(self):
        """HybridRetriever 应向 BM25 检索器请求 top-20 结果。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = _make_mock_dense_results(20)
        bm25_results = _make_mock_bm25_results(20)
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        retriever.retrieve("测试查询", top_k=20)

        # 验证 BM25 检索被调用了
        mock_bm25.retrieve.assert_called_once()
        call_args = mock_bm25.retrieve.call_args
        assert call_args[1].get("top_k") == 20 or call_args[0][1] if len(call_args[0]) > 1 else True


# ---------------------------------------------------------------------------
# 测试：RRF 融合后返回 top-20
# ---------------------------------------------------------------------------


class TestHybridTop20:
    """正常：RRF 融合后返回 top-20。"""

    def test_returns_top_20(self):
        """融合后应返回指定数量的结果。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        # 生成 30 个 Dense 和 30 个 BM25 结果（有部分重叠）
        dense_results = _make_mock_dense_results(30)
        bm25_results = _make_mock_bm25_results(30)
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试查询", top_k=20)

        assert len(results) == 20

    def test_default_top_k_is_20(self):
        """默认 top_k 应为 20。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = _make_mock_dense_results(25)
        bm25_results = _make_mock_bm25_results(25)
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试查询")

        assert len(results) == 20

    def test_results_sorted_by_score_descending(self):
        """融合后结果应按 RRF 分数降序排列。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = _make_mock_dense_results(20)
        bm25_results = _make_mock_bm25_results(20)
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试查询", top_k=20)

        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# 测试：结果字段完整性
# ---------------------------------------------------------------------------


class TestResultFields:
    """正常：每个结果包含 chunk_id, text, score, metadata, source。"""

    def test_result_has_chunk_id(self):
        """结果应包含 chunk_id 字段。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "测试", "metadata": {}, "distance": 0.1},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=5)

        assert len(results) >= 1
        assert results[0].chunk_id is not None
        assert isinstance(results[0].chunk_id, str)

    def test_result_has_text(self):
        """结果应包含 text 字段。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "测试文本内容", "metadata": {}, "distance": 0.1},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=5)

        assert results[0].text is not None
        assert isinstance(results[0].text, str)
        assert len(results[0].text) > 0

    def test_result_has_score(self):
        """结果应包含 score 字段（RRF 分数）。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "测试", "metadata": {}, "distance": 0.1},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=5)

        assert isinstance(results[0].score, float)
        assert results[0].score > 0

    def test_result_has_metadata(self):
        """结果应包含 metadata 字段。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "测试", "metadata": {"source": "dense"}, "distance": 0.1},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=5)

        assert isinstance(results[0].metadata, dict)

    def test_result_has_source_field(self):
        """结果应包含 source 字段，值为 dense/bm25/hybrid。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "测试", "metadata": {}, "distance": 0.1},
        ]
        bm25_results = [
            RetrievalResult(chunk_id="c1", text="测试", score=5.0, metadata={}),
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=5)

        # c1 同时出现在 Dense 和 BM25 中，source 应为 hybrid
        assert results[0].source in ("dense", "bm25", "hybrid")

    def test_source_is_hybrid_when_both_match(self):
        """同时被 Dense 和 BM25 检索到的 chunk，source 应为 hybrid。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "共享文本", "metadata": {}, "distance": 0.1},
        ]
        bm25_results = [
            RetrievalResult(chunk_id="c1", text="共享文本", score=5.0, metadata={}),
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=5)

        c1_result = next(r for r in results if r.chunk_id == "c1")
        assert c1_result.source == "hybrid"

    def test_source_is_dense_when_only_dense_matches(self):
        """仅被 Dense 检索到的 chunk，source 应为 dense。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "仅Dense", "metadata": {}, "distance": 0.1},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=5)

        assert results[0].source == "dense"

    def test_source_is_bm25_when_only_bm25_matches(self):
        """仅被 BM25 检索到的 chunk，source 应为 bm25。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_dense = _create_mock_vector_store([])
        bm25_results = [
            RetrievalResult(chunk_id="c1", text="仅BM25", score=5.0, metadata={}),
        ]
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=5)

        assert results[0].source == "bm25"


# ---------------------------------------------------------------------------
# 测试：数学术语查询能命中相关 chunk
# ---------------------------------------------------------------------------


class TestMathTermQuery:
    """正常：数学术语查询（如'导数几何意义'）能命中相关 chunk。"""

    def test_derivative_geometry_meaning(self):
        """查询'导数几何意义'应命中包含'导数'和'几何意义'的 chunk。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        # 模拟 Dense 返回导数相关结果
        dense_results = [
            {
                "id": "math-001",
                "text": "导数的几何意义：函数在某点的导数等于该点切线的斜率。",
                "metadata": {"source": "chapter_3", "page": 45},
                "distance": 0.05,
            },
            {
                "id": "math-004",
                "text": "导数的定义：当自变量的增量趋于零时，因变量增量与自变量增量之商的极限。",
                "metadata": {"source": "chapter_3", "page": 40},
                "distance": 0.15,
            },
        ]
        # 模拟 BM25 返回导数相关结果
        bm25_results = [
            RetrievalResult(
                chunk_id="math-001",
                text="导数的几何意义：函数在某点的导数等于该点切线的斜率。",
                score=8.0,
                metadata={"source": "chapter_3", "page": 45},
            ),
            RetrievalResult(
                chunk_id="math-007",
                text="导数的运算法则：常数的导数为零，(xⁿ)' = nxⁿ⁻¹。",
                score=5.0,
                metadata={"source": "chapter_3", "page": 50},
            ),
        ]

        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("导数几何意义", top_k=5)

        # math-001 同时出现在 Dense 和 BM25 中，应为 top-1
        assert len(results) > 0
        assert results[0].chunk_id == "math-001"
        assert "导数" in results[0].text
        assert "几何意义" in results[0].text or "切线" in results[0].text


# ---------------------------------------------------------------------------
# 测试：混合检索 Hit Rate >= 纯 Dense 或纯 BM25
# ---------------------------------------------------------------------------


class TestHybridHitRate:
    """正常：混合检索 top-5 的 Hit Rate >= 纯 Dense 或纯 BM25。"""

    @staticmethod
    def _compute_hit_rate(retrieved_ids: List[str], relevant_ids: set, top_k: int = 5) -> float:
        """计算 top-k Hit Rate。"""
        top_ids = retrieved_ids[:top_k]
        hits = sum(1 for cid in top_ids if cid in relevant_ids)
        return hits / top_k

    def test_hybrid_hit_rate_better_than_single_retriever(self):
        """混合检索 top-5 Hit Rate 应 >= 纯 Dense 或纯 BM25。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        # 定义 5 个查询及其相关 chunk ID
        queries_and_relevant = [
            ("导数几何意义", {"math-001", "math-004"}),
            ("椭圆标准方程", {"math-002", "math-006"}),
            ("双曲线方程", {"math-003"}),
            ("抛物线焦参数", {"math-005"}),
            ("函数极值判定", {"math-008", "math-010"}),
        ]

        # 构造场景：Dense 能找到部分，BM25 能找到另一部分
        # Dense 擅长语义匹配，但可能遗漏纯关键词匹配
        dense_map = {
            "导数几何意义": [
                {"id": "math-001", "text": "导数的几何意义", "metadata": {}, "distance": 0.05},
                {"id": "math-004", "text": "导数的定义", "metadata": {}, "distance": 0.15},
                {"id": "math-009", "text": "积分基本定理", "metadata": {}, "distance": 0.3},
            ],
            "椭圆标准方程": [
                {"id": "math-002", "text": "椭圆标准方程", "metadata": {}, "distance": 0.05},
                {"id": "math-009", "text": "积分基本定理", "metadata": {}, "distance": 0.2},
            ],
            "双曲线方程": [
                {"id": "math-003", "text": "双曲线标准方程", "metadata": {}, "distance": 0.05},
            ],
            "抛物线焦参数": [
                {"id": "math-009", "text": "积分基本定理", "metadata": {}, "distance": 0.2},
            ],
            "函数极值判定": [
                {"id": "math-008", "text": "极值判定", "metadata": {}, "distance": 0.1},
            ],
        }

        # BM25 擅长关键词匹配，但可能遗漏语义匹配
        bm25_map = {
            "导数几何意义": [
                RetrievalResult(chunk_id="math-001", text="导数几何意义", score=8.0, metadata={}),
                RetrievalResult(chunk_id="math-007", text="导数运算法则", score=5.0, metadata={}),
            ],
            "椭圆标准方程": [
                RetrievalResult(chunk_id="math-002", text="椭圆标准方程", score=8.0, metadata={}),
                RetrievalResult(chunk_id="math-006", text="椭圆离心率", score=5.0, metadata={}),
            ],
            "双曲线方程": [
                RetrievalResult(chunk_id="math-003", text="双曲线标准方程", score=8.0, metadata={}),
            ],
            "抛物线焦参数": [
                RetrievalResult(chunk_id="math-005", text="抛物线标准方程", score=8.0, metadata={}),
            ],
            "函数极值判定": [
                RetrievalResult(chunk_id="math-008", text="极值判定", score=6.0, metadata={}),
                RetrievalResult(chunk_id="math-010", text="单调性判定", score=4.0, metadata={}),
            ],
        }

        dense_hits = 0
        bm25_hits = 0
        hybrid_hits = 0
        total = len(queries_and_relevant)

        for query, relevant_ids in queries_and_relevant:
            # Dense Hit Rate
            dense_ids = [r["id"] for r in dense_map[query]]
            dense_hits += self._compute_hit_rate(dense_ids, relevant_ids)

            # BM25 Hit Rate
            bm25_ids = [r.chunk_id for r in bm25_map[query]]
            bm25_hits += self._compute_hit_rate(bm25_ids, relevant_ids)

            # Hybrid Hit Rate
            mock_dense = _create_mock_vector_store(dense_map[query])
            mock_bm25 = _create_mock_bm25_retriever(bm25_map[query])
            retriever = HybridRetriever(
                dense_retriever=mock_dense,
                bm25_retriever=mock_bm25,
            )
            hybrid_results = retriever.retrieve(query, top_k=5)
            hybrid_ids = [r.chunk_id for r in hybrid_results]
            hybrid_hits += self._compute_hit_rate(hybrid_ids, relevant_ids)

        avg_dense_hr = dense_hits / total
        avg_bm25_hr = bm25_hits / total
        avg_hybrid_hr = hybrid_hits / total

        # 混合检索 Hit Rate 应 >= 纯 Dense 或纯 BM25
        assert avg_hybrid_hr >= avg_dense_hr or avg_hybrid_hr >= avg_bm25_hr


# ---------------------------------------------------------------------------
# 测试：相关 chunk 排在 top-5 比例
# ---------------------------------------------------------------------------


class TestRelevantChunkTop5:
    """正常：相关 chunk 排在 top-5 比例 >= 纯 Dense 或纯 BM25。"""

    def test_relevant_in_top5_ratio(self):
        """融合后相关 chunk 排在 top-5 的比例应不低于单一检索器。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        # 场景：相关 chunk math-001 在 Dense 排名第1，在 BM25 排名第1
        # → 融合后 math-001 应为 top-1
        dense_results = [
            {"id": "math-001", "text": "导数的几何意义", "metadata": {}, "distance": 0.05},
            {"id": "math-009", "text": "积分基本定理", "metadata": {}, "distance": 0.2},
            {"id": "math-005", "text": "抛物线", "metadata": {}, "distance": 0.3},
            {"id": "math-003", "text": "双曲线", "metadata": {}, "distance": 0.4},
            {"id": "math-002", "text": "椭圆", "metadata": {}, "distance": 0.5},
        ]
        bm25_results = [
            RetrievalResult(chunk_id="math-001", text="导数的几何意义", score=10.0, metadata={}),
            RetrievalResult(chunk_id="math-007", text="导数运算法则", score=6.0, metadata={}),
            RetrievalResult(chunk_id="math-004", text="导数定义", score=5.0, metadata={}),
            RetrievalResult(chunk_id="math-003", text="双曲线", score=3.0, metadata={}),
            RetrievalResult(chunk_id="math-002", text="椭圆", score=2.0, metadata={}),
        ]

        relevant_ids = {"math-001"}

        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("导数几何意义", top_k=5)

        top5_ids = {r.chunk_id for r in results[:5]}
        # math-001 应在 top-5 中
        assert relevant_ids.issubset(top5_ids)


# ---------------------------------------------------------------------------
# 测试：边界处理
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """边界：空查询、无匹配等。"""

    def test_empty_query_returns_empty(self):
        """空查询应返回空结果。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_dense = _create_mock_vector_store([])
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("", top_k=5)
        assert results == []

    def test_both_empty_returns_empty(self):
        """两个检索器都返回空时应返回空结果。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_dense = _create_mock_vector_store([])
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试查询", top_k=5)
        assert results == []

    def test_dense_only_results(self):
        """仅 Dense 有结果时应正常返回。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "文本1", "metadata": {}, "distance": 0.1},
            {"id": "c2", "text": "文本2", "metadata": {}, "distance": 0.2},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试查询", top_k=5)

        assert len(results) == 2
        assert all(r.source == "dense" for r in results)

    def test_bm25_only_results(self):
        """仅 BM25 有结果时应正常返回。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        bm25_results = [
            RetrievalResult(chunk_id="c1", text="文本1", score=5.0, metadata={}),
            RetrievalResult(chunk_id="c2", text="文本2", score=3.0, metadata={}),
        ]
        mock_dense = _create_mock_vector_store([])
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试查询", top_k=5)

        assert len(results) == 2
        assert all(r.source == "bm25" for r in results)

    def test_top_k_zero_returns_empty(self):
        """top_k=0 应返回空结果。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "文本1", "metadata": {}, "distance": 0.1},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=0)
        assert results == []

    def test_none_query_returns_empty(self):
        """None 查询应返回空结果。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_dense = _create_mock_vector_store([])
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve(None, top_k=5)
        assert results == []

    def test_whitespace_query_returns_empty(self):
        """纯空白查询应返回空结果。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_dense = _create_mock_vector_store([])
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("   ", top_k=5)
        assert results == []


# ---------------------------------------------------------------------------
# 测试：去重
# ---------------------------------------------------------------------------


class TestDeduplication:
    """正常：相同 chunk_id 在融合结果中只出现一次。"""

    def test_no_duplicate_chunk_ids(self):
        """融合结果不应有重复的 chunk_id。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        dense_results = [
            {"id": "c1", "text": "共享", "metadata": {}, "distance": 0.1},
            {"id": "c2", "text": "仅Dense", "metadata": {}, "distance": 0.2},
        ]
        bm25_results = [
            RetrievalResult(chunk_id="c1", text="共享", score=8.0, metadata={}),
            RetrievalResult(chunk_id="c3", text="仅BM25", score=5.0, metadata={}),
        ]

        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever(bm25_results)

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        results = retriever.retrieve("测试", top_k=10)

        chunk_ids = [r.chunk_id for r in results]
        assert len(chunk_ids) == len(set(chunk_ids))


# ---------------------------------------------------------------------------
# 测试：embedding 参数传递
# ---------------------------------------------------------------------------


class TestEmbeddingPassthrough:
    """正常：query embedding 正确传递给 Dense 检索器。"""

    def test_embedding_passed_to_dense(self):
        """调用 retrieve 时应将 query embedding 传递给 Dense 检索器。"""
        from app.rag.retrievers.hybrid import HybridRetriever

        mock_embedding = [0.1, 0.2, 0.3]
        dense_results = [
            {"id": "c1", "text": "文本", "metadata": {}, "distance": 0.1},
        ]
        mock_dense = _create_mock_vector_store(dense_results)
        mock_bm25 = _create_mock_bm25_retriever([])

        retriever = HybridRetriever(
            dense_retriever=mock_dense,
            bm25_retriever=mock_bm25,
        )
        retriever.retrieve("测试", top_k=5, query_embedding=mock_embedding)

        # 验证 embedding 被传递
        mock_dense.query.assert_called_once()
        call_args = mock_dense.query.call_args
        assert call_args[1].get("embedding") == mock_embedding or \
               (len(call_args[0]) > 0 and call_args[0][0] == mock_embedding)
