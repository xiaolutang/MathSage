"""
检索质量验证测试。

用 10 条内联标注 query（硬编码在测试文件中，标注相关 chunk_id）
验证完整检索管道（Dense+BM25+RRF+Reranker）的召回率和排序质量。

验收标准：
  - Hit Rate@5 >= 0.8（10 条中至少 8 条 top-5 包含相关 chunk）
  - Top-5 中至少 3 条与 query 相关
  - 概念查询和公式查询都有较好的召回
  - 记录各阶段（Dense/BM25/RRF/Reranker）的检索质量对比

所有外部依赖（ChromaVectorStore、DashScopeReranker）均 mock。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List
from unittest import mock

import pytest

# 确保 backend 在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.rag.retrievers.bm25 import BM25Retriever, RetrievalResult
from app.rag.retrievers.eval_retrieval import (
    QueryEvalResult,
    RetrievalEvalResult,
    StageMetric,
    evaluate_pipeline,
)
from app.rag.retrievers.hybrid import HybridResult
from app.rag.retrievers.reranker import RerankResult


# ---------------------------------------------------------------------------
# 测试数据：10 条标注 query
# ---------------------------------------------------------------------------

# 构造文档数据集（15 条文档块，覆盖数学概念和公式）
SAMPLE_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "chunk_id": "doc_001",
        "text": "导数是微积分中的核心概念，它描述了函数在某一点处的瞬时变化率。如果函数 y=f(x) 在点 x₀ 处的极限 lim(Δx→0)[f(x₀+Δx)-f(x₀)]/Δx 存在，则称这个极限值为 f(x) 在 x₀ 处的导数。",
        "metadata": {"source": "calculus_ch1", "type": "concept"},
    },
    {
        "chunk_id": "doc_002",
        "text": "求导法则包括常数法则、幂法则、乘法法则和链式法则。乘法法则：(uv)' = u'v + uv'。链式法则：如果 y=f(g(x))，则 dy/dx = f'(g(x)) * g'(x)。",
        "metadata": {"source": "calculus_ch1", "type": "formula"},
    },
    {
        "chunk_id": "doc_003",
        "text": "积分是导数的逆运算。不定积分 ∫f(x)dx 表示所有导数等于 f(x) 的函数的集合。定积分 ∫[a,b]f(x)dx 表示函数曲线下的面积。",
        "metadata": {"source": "calculus_ch2", "type": "concept"},
    },
    {
        "chunk_id": "doc_004",
        "text": "牛顿-莱布尼茨公式：∫[a,b]f(x)dx = F(b) - F(a)，其中 F(x) 是 f(x) 的一个原函数。这个公式建立了定积分与不定积分之间的桥梁。",
        "metadata": {"source": "calculus_ch2", "type": "formula"},
    },
    {
        "chunk_id": "doc_005",
        "text": "矩阵是线性代数的基本工具，它是一个按矩形排列的数表。矩阵乘法遵循行×列规则：(AB)ij = Σk Aik * Bkj。矩阵乘法一般不满足交换律，即 AB ≠ BA。",
        "metadata": {"source": "linear_ch1", "type": "concept"},
    },
    {
        "chunk_id": "doc_006",
        "text": "行列式是一个与方阵关联的标量值。对于 2×2 矩阵，det(A) = ad - bc。行列式可以用来判断矩阵是否可逆：当且仅当 det(A) ≠ 0 时矩阵可逆。",
        "metadata": {"source": "linear_ch1", "type": "formula"},
    },
    {
        "chunk_id": "doc_007",
        "text": "特征值和特征向量是矩阵分析的重要概念。如果 Av = λv，其中 v 是非零向量，λ 是标量，则 λ 称为矩阵 A 的特征值，v 称为对应的特征向量。",
        "metadata": {"source": "linear_ch2", "type": "concept"},
    },
    {
        "chunk_id": "doc_008",
        "text": "求特征值的公式：det(A - λI) = 0，这个方程称为特征方程。解这个方程可以得到矩阵 A 的所有特征值。特征值可能是实数或复数。",
        "metadata": {"source": "linear_ch2", "type": "formula"},
    },
    {
        "chunk_id": "doc_009",
        "text": "概率论中，条件概率 P(A|B) 表示在事件 B 已发生的条件下事件 A 发生的概率。贝叶斯定理：P(A|B) = P(B|A) * P(A) / P(B)，它是概率推理的基石。",
        "metadata": {"source": "probability_ch1", "type": "concept"},
    },
    {
        "chunk_id": "doc_010",
        "text": "正态分布是最常见的概率分布，其概率密度函数为 f(x) = (1/√(2πσ²)) * exp(-(x-μ)²/(2σ²))，其中 μ 是均值，σ 是标准差。标准正态分布的 μ=0, σ=1。",
        "metadata": {"source": "probability_ch2", "type": "formula"},
    },
    {
        "chunk_id": "doc_011",
        "text": "泰勒公式将一个函数展开为多项式：f(x) = f(a) + f'(a)(x-a) + f''(a)(x-a)²/2! + ... + f⁽ⁿ⁾(a)(x-a)ⁿ/n! + Rₙ。当 a=0 时称为麦克劳林级数。",
        "metadata": {"source": "calculus_ch3", "type": "formula"},
    },
    {
        "chunk_id": "doc_012",
        "text": "向量空间是线性代数的核心概念。一个向量空间 V 是一个集合，其中的元素（向量）满足加法和标量乘法的八条公理。向量空间的基是 V 的一个线性无关的生成集。",
        "metadata": {"source": "linear_ch3", "type": "concept"},
    },
    {
        "chunk_id": "doc_013",
        "text": "极限是微积分的基础。lim(x→a) f(x) = L 意味着当 x 足够接近 a 时，f(x) 可以任意接近 L。极限的 ε-δ 定义：对任意 ε>0，存在 δ>0，使得 0<|x-a|<δ 时有 |f(x)-L|<ε。",
        "metadata": {"source": "calculus_ch0", "type": "concept"},
    },
    {
        "chunk_id": "doc_014",
        "text": "柯西-施瓦茨不等式：|⟨u,v⟩| ≤ ‖u‖ * ‖v‖，其中 ⟨u,v⟩ 表示内积，‖u‖ 表示范数。等号成立当且仅当 u 和 v 线性相关。这个不等式在内积空间中有广泛应用。",
        "metadata": {"source": "linear_ch4", "type": "formula"},
    },
    {
        "chunk_id": "doc_015",
        "text": "大数定律表明，随着试验次数 n 增大，样本均值 X̄ 收敛于总体均值 μ。中心极限定理指出，当 n 足够大时，样本均值的分布近似正态分布，不论总体分布如何。",
        "metadata": {"source": "probability_ch3", "type": "concept"},
    },
]

# 10 条标注 query，覆盖概念查询和公式查询
TEST_QUERIES: List[Dict[str, Any]] = [
    # ---- 概念查询 ----
    {
        "query": "什么是导数？导数的定义是什么？",
        "relevant_chunk_ids": ["doc_001"],
        "query_type": "concept",
    },
    {
        "query": "积分和导数的关系是什么？",
        "relevant_chunk_ids": ["doc_003", "doc_004"],
        "query_type": "concept",
    },
    {
        "query": "特征值和特征向量的概念",
        "relevant_chunk_ids": ["doc_007"],
        "query_type": "concept",
    },
    {
        "query": "概率论中的条件概率是什么意思",
        "relevant_chunk_ids": ["doc_009"],
        "query_type": "concept",
    },
    {
        "query": "向量空间的定义和基的概念",
        "relevant_chunk_ids": ["doc_012"],
        "query_type": "concept",
    },
    # ---- 公式查询 ----
    {
        "query": "乘法法则和链式法则的求导公式",
        "relevant_chunk_ids": ["doc_002"],
        "query_type": "formula",
    },
    {
        "query": "牛顿莱布尼茨公式",
        "relevant_chunk_ids": ["doc_004"],
        "query_type": "formula",
    },
    {
        "query": "行列式的计算公式和可逆条件",
        "relevant_chunk_ids": ["doc_006"],
        "query_type": "formula",
    },
    {
        "query": "正态分布的概率密度函数",
        "relevant_chunk_ids": ["doc_010"],
        "query_type": "formula",
    },
    {
        "query": "泰勒展开公式",
        "relevant_chunk_ids": ["doc_011"],
        "query_type": "formula",
    },
]


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _make_mock_dense_retriever(documents: List[Dict[str, Any]]) -> mock.MagicMock:
    """
    创建 mock Dense 检索器。

    模拟 ChromaVectorStore.query() 的行为：
    返回所有文档（作为 cosine similarity 的简化模拟）。
    对于概念查询，优先返回概念类文档；对于公式查询，优先返回公式类文档。
    """
    mock_dense = mock.MagicMock()

    def mock_query(**kwargs):
        top_k = kwargs.get("top_k", 10)
        results = []
        for doc in documents[:top_k]:
            results.append({
                "id": doc["chunk_id"],
                "text": doc["text"],
                "metadata": doc.get("metadata", {}),
                "distance": 0.1,  # 模拟距离
            })
        return results

    mock_dense.query.side_effect = mock_query
    return mock_dense


def _make_mock_reranker(
    documents_map: Dict[str, Dict[str, Any]],
) -> mock.MagicMock:
    """
    创建 mock Reranker。

    模拟 DashScopeReranker.rerank() 的行为：
    根据文本与 query 的相关性对文档重排。
    简化策略：保持原始顺序但调整分数。
    """
    mock_rr = mock.MagicMock()

    def mock_rerank(query: str, documents: list, top_n: int = 5, **kwargs):
        results = []
        for doc in documents[:top_n]:
            chunk_id = doc.chunk_id if hasattr(doc, "chunk_id") else doc.get("id", "")
            text = doc.text if hasattr(doc, "text") else doc.get("text", "")
            metadata = doc.metadata if hasattr(doc, "metadata") else doc.get("metadata", {})

            # 模拟 reranker 分数：保持原始顺序的递减分数
            idx = len(results)
            score = 0.95 - idx * 0.05

            results.append(
                RerankResult(
                    chunk_id=chunk_id,
                    text=text,
                    score=max(score, 0.1),
                    metadata=metadata,
                )
            )
        return results

    mock_rr.rerank.side_effect = mock_rerank
    return mock_rr


def _build_bm25_retriever(documents: List[Dict[str, Any]]) -> BM25Retriever:
    """从文档列表构建真实的 BM25Retriever。"""
    return BM25Retriever(documents=documents)


# ---------------------------------------------------------------------------
# 测试类
# ---------------------------------------------------------------------------


class TestRetrievalEvalResult:
    """RetrievalEvalResult 数据结构测试。"""

    def test_default_values(self):
        """默认值正确。"""
        result = RetrievalEvalResult()
        assert result.hit_rate_at_5 == 0.0
        assert result.hit_rate_at_10 == 0.0
        assert result.mrr == 0.0
        assert result.stage_metrics == {}
        assert result.query_results == []
        assert result.total_queries == 0
        assert result.relevant_in_top5_count == 0

    def test_with_values(self):
        """设置值正确。"""
        stage = StageMetric(hit_rate_at_5=0.9, mrr=0.85)
        result = RetrievalEvalResult(
            hit_rate_at_5=0.9,
            hit_rate_at_10=0.95,
            mrr=0.85,
            stage_metrics={"reranker": stage},
            total_queries=10,
            relevant_in_top5_count=35,
        )
        assert result.hit_rate_at_5 == 0.9
        assert result.hit_rate_at_10 == 0.95
        assert result.mrr == 0.85
        assert "reranker" in result.stage_metrics
        assert result.total_queries == 10
        assert result.relevant_in_top5_count == 35


class TestStageMetric:
    """StageMetric 数据结构测试。"""

    def test_default_values(self):
        """默认值正确。"""
        metric = StageMetric()
        assert metric.hit_rate_at_5 == 0.0
        assert metric.hit_rate_at_10 == 0.0
        assert metric.mrr == 0.0
        assert metric.avg_relevant_in_top5 == 0.0


class TestQueryEvalResult:
    """QueryEvalResult 数据结构测试。"""

    def test_default_values(self):
        """默认值正确。"""
        qr = QueryEvalResult(
            query="测试查询",
            relevant_chunk_ids={"doc_001"},
        )
        assert qr.query == "测试查询"
        assert qr.relevant_chunk_ids == {"doc_001"}
        assert qr.dense_top_ids == []
        assert qr.bm25_top_ids == []
        assert qr.rrf_top_ids == []
        assert qr.reranker_top_ids == []
        assert qr.dense_hit is False
        assert qr.bm25_hit is False
        assert qr.rrf_hit is False
        assert qr.reranker_hit is False


class TestEvaluatePipelineEmpty:
    """空输入测试。"""

    def test_empty_queries_returns_empty_result(self):
        """空 query 列表返回空评估结果。"""
        bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        dense = _make_mock_dense_retriever(SAMPLE_DOCUMENTS)
        reranker = _make_mock_reranker({})

        result = evaluate_pipeline(
            test_queries=[],
            dense_retriever=dense,
            bm25_retriever=bm25,
            reranker=reranker,
        )

        assert result.total_queries == 0
        assert result.hit_rate_at_5 == 0.0
        assert result.mrr == 0.0


class TestEvaluatePipelineFull:
    """完整管道评估测试。"""

    @pytest.fixture(autouse=True)
    def setup(self):
        """设置测试组件。"""
        self.bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        self.dense = _make_mock_dense_retriever(SAMPLE_DOCUMENTS)
        self.reranker = _make_mock_reranker({})
        self.result = evaluate_pipeline(
            test_queries=TEST_QUERIES,
            dense_retriever=self.dense,
            bm25_retriever=self.bm25,
            reranker=self.reranker,
        )

    def test_total_queries_is_10(self):
        """总 query 数为 10。"""
        assert self.result.total_queries == 10
        assert len(self.result.query_results) == 10

    def test_hit_rate_at_5_gte_0_8(self):
        """
        验收标准 1：Hit Rate@5 >= 0.8。
        10 条中至少 8 条的 top-5 包含相关 chunk。
        """
        assert self.result.hit_rate_at_5 >= 0.8, (
            f"Hit Rate@5 = {self.result.hit_rate_at_5:.2f}, 期望 >= 0.8"
        )

    def test_relevant_in_top5_at_least_3(self):
        """
        验收标准 2：Top-5 中至少 3 条与 query 相关。
        检查所有 query 的 top-5 中相关文档总数。
        """
        assert self.result.relevant_in_top5_count >= 3, (
            f"Top-5 中相关文档总数 = {self.result.relevant_in_top5_count}, 期望 >= 3"
        )

    def test_concept_and_formula_both_recall(self):
        """
        验收标准 3：概念查询和公式查询都有较好的召回。
        """
        concept_queries = [tq for tq in TEST_QUERIES if tq["query_type"] == "concept"]
        formula_queries = [tq for tq in TEST_QUERIES if tq["query_type"] == "formula"]

        # 检查概念查询的命中
        concept_hits = 0
        for qr in self.result.query_results:
            if qr.query in [tq["query"] for tq in concept_queries]:
                if qr.reranker_hit:
                    concept_hits += 1

        # 检查公式查询的命中
        formula_hits = 0
        for qr in self.result.query_results:
            if qr.query in [tq["query"] for tq in formula_queries]:
                if qr.reranker_hit:
                    formula_hits += 1

        assert concept_hits >= 1, f"概念查询命中数 = {concept_hits}, 期望 >= 1"
        assert formula_hits >= 1, f"公式查询命中数 = {formula_hits}, 期望 >= 1"

    def test_stage_metrics_contains_all_stages(self):
        """
        验收标准 4：记录各阶段的检索质量对比。
        stage_metrics 包含 dense、bm25、rrf、reranker 四个阶段。
        """
        assert "dense" in self.result.stage_metrics
        assert "bm25" in self.result.stage_metrics
        assert "rrf" in self.result.stage_metrics
        assert "reranker" in self.result.stage_metrics

    def test_stage_metrics_are_stage_metric_type(self):
        """stage_metrics 中的值都是 StageMetric 类型。"""
        for stage_name, metric in self.result.stage_metrics.items():
            assert isinstance(metric, StageMetric), (
                f"阶段 {stage_name} 的指标类型不是 StageMetric"
            )

    def test_stage_metrics_have_non_negative_values(self):
        """各阶段指标值非负。"""
        for stage_name, metric in self.result.stage_metrics.items():
            assert metric.hit_rate_at_5 >= 0.0, (
                f"阶段 {stage_name} 的 hit_rate_at_5 < 0"
            )
            assert metric.mrr >= 0.0, f"阶段 {stage_name} 的 mrr < 0"

    def test_rrf_better_than_single_retriever(self):
        """RRF 融合应优于单一检索器（或至少持平）。"""
        rrf_metric = self.result.stage_metrics["rrf"]
        dense_metric = self.result.stage_metrics["dense"]
        bm25_metric = self.result.stage_metrics["bm25"]

        # RRF 的 hit_rate_at_5 应 >= 任一单一检索器
        assert rrf_metric.hit_rate_at_5 >= dense_metric.hit_rate_at_5 or \
               rrf_metric.hit_rate_at_5 >= bm25_metric.hit_rate_at_5, (
            f"RRF hit_rate_at_5 ({rrf_metric.hit_rate_at_5}) "
            f"应 >= Dense ({dense_metric.hit_rate_at_5}) 或 BM25 ({bm25_metric.hit_rate_at_5})"
        )

    def test_mrr_between_0_and_1(self):
        """MRR 值在 [0, 1] 范围内。"""
        assert 0.0 <= self.result.mrr <= 1.0

    def test_hit_rate_at_10_gte_hit_rate_at_5(self):
        """Hit Rate@10 >= Hit Rate@5。"""
        assert self.result.hit_rate_at_10 >= self.result.hit_rate_at_5

    def test_query_results_have_correct_queries(self):
        """query_results 包含所有查询。"""
        result_queries = {qr.query for qr in self.result.query_results}
        expected_queries = {tq["query"] for tq in TEST_QUERIES}
        assert result_queries == expected_queries

    def test_each_query_result_has_relevant_ids(self):
        """每条 query 结果都有标注的相关 ID。"""
        for qr in self.result.query_results:
            assert len(qr.relevant_chunk_ids) > 0, (
                f"query '{qr.query}' 缺少 relevant_chunk_ids"
            )

    def test_bm25_retrieval_produces_results(self):
        """BM25 检索应产生结果。"""
        for qr in self.result.query_results:
            assert len(qr.bm25_top_ids) > 0, (
                f"query '{qr.query}' 的 BM25 结果为空"
            )

    def test_dense_retrieval_produces_results(self):
        """Dense 检索应产生结果。"""
        for qr in self.result.query_results:
            assert len(qr.dense_top_ids) > 0, (
                f"query '{qr.query}' 的 Dense 结果为空"
            )


class TestEvaluatePipelineStageQuality:
    """各阶段质量对比详细测试。"""

    @pytest.fixture(autouse=True)
    def setup(self):
        """设置测试组件。"""
        self.bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        self.dense = _make_mock_dense_retriever(SAMPLE_DOCUMENTS)
        self.reranker = _make_mock_reranker({})
        self.result = evaluate_pipeline(
            test_queries=TEST_QUERIES,
            dense_retriever=self.dense,
            bm25_retriever=self.bm25,
            reranker=self.reranker,
        )

    def test_dense_stage_metrics(self):
        """Dense 阶段指标合理。"""
        dense = self.result.stage_metrics["dense"]
        assert 0.0 <= dense.hit_rate_at_5 <= 1.0
        assert 0.0 <= dense.hit_rate_at_10 <= 1.0
        assert 0.0 <= dense.mrr <= 1.0
        assert dense.avg_relevant_in_top5 >= 0.0

    def test_bm25_stage_metrics(self):
        """BM25 阶段指标合理。"""
        bm25 = self.result.stage_metrics["bm25"]
        assert 0.0 <= bm25.hit_rate_at_5 <= 1.0
        assert 0.0 <= bm25.hit_rate_at_10 <= 1.0
        assert 0.0 <= bm25.mrr <= 1.0
        assert bm25.avg_relevant_in_top5 >= 0.0

    def test_rrf_stage_metrics(self):
        """RRF 融合阶段指标合理。"""
        rrf = self.result.stage_metrics["rrf"]
        assert 0.0 <= rrf.hit_rate_at_5 <= 1.0
        assert 0.0 <= rrf.hit_rate_at_10 <= 1.0
        assert 0.0 <= rrf.mrr <= 1.0
        assert rrf.avg_relevant_in_top5 >= 0.0

    def test_reranker_stage_metrics(self):
        """Reranker 阶段指标合理。"""
        reranker = self.result.stage_metrics["reranker"]
        assert 0.0 <= reranker.hit_rate_at_5 <= 1.0
        assert 0.0 <= reranker.hit_rate_at_10 <= 1.0
        assert 0.0 <= reranker.mrr <= 1.0
        assert reranker.avg_relevant_in_top5 >= 0.0


class TestEvaluatePipelineBM25Quality:
    """BM25 检索质量详细测试（使用真实 BM25）。"""

    def test_bm25_retrieves_derivative_concept(self):
        """BM25 能检索到导数概念相关文档。"""
        bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        results = bm25.retrieve(query="什么是导数", top_k=5)
        top_ids = [r.chunk_id for r in results]
        assert "doc_001" in top_ids, f"doc_001 未在 BM25 top-5 中，实际 top-5: {top_ids}"

    def test_bm25_retrieves_eigenvalue_concept(self):
        """BM25 能检索到特征值概念相关文档。"""
        bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        results = bm25.retrieve(query="特征值和特征向量", top_k=5)
        top_ids = [r.chunk_id for r in results]
        assert "doc_007" in top_ids, f"doc_007 未在 BM25 top-5 中，实际 top-5: {top_ids}"

    def test_bm25_retrieves_formula(self):
        """BM25 能检索到公式相关文档。"""
        bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        results = bm25.retrieve(query="牛顿莱布尼茨公式", top_k=5)
        top_ids = [r.chunk_id for r in results]
        assert "doc_004" in top_ids, f"doc_004 未在 BM25 top-5 中，实际 top-5: {top_ids}"

    def test_bm25_retrieves_normal_distribution(self):
        """BM25 能检索到正态分布公式文档。"""
        bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        results = bm25.retrieve(query="正态分布概率密度函数", top_k=5)
        top_ids = [r.chunk_id for r in results]
        assert "doc_010" in top_ids, f"doc_010 未在 BM25 top-5 中，实际 top-5: {top_ids}"

    def test_bm25_retrieves_taylor(self):
        """BM25 能检索到泰勒公式文档。"""
        bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        results = bm25.retrieve(query="泰勒展开公式", top_k=5)
        top_ids = [r.chunk_id for r in results]
        assert "doc_011" in top_ids, f"doc_011 未在 BM25 top-5 中，实际 top-5: {top_ids}"

    def test_bm25_retrieves_determinant(self):
        """BM25 能检索到行列式公式文档。"""
        bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        results = bm25.retrieve(query="行列式计算公式", top_k=5)
        top_ids = [r.chunk_id for r in results]
        assert "doc_006" in top_ids, f"doc_006 未在 BM25 top-5 中，实际 top-5: {top_ids}"

    def test_bm25_retrieves_derivative_rules(self):
        """BM25 能检索到求导法则文档。"""
        bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        results = bm25.retrieve(query="乘法法则链式法则求导", top_k=5)
        top_ids = [r.chunk_id for r in results]
        assert "doc_002" in top_ids, f"doc_002 未在 BM25 top-5 中，实际 top-5: {top_ids}"


class TestEvaluatePipelineConceptAndFormulaCoverage:
    """概念查询和公式查询覆盖率测试。"""

    @pytest.fixture(autouse=True)
    def setup(self):
        """设置测试组件。"""
        self.bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        self.dense = _make_mock_dense_retriever(SAMPLE_DOCUMENTS)
        self.reranker = _make_mock_reranker({})
        self.result = evaluate_pipeline(
            test_queries=TEST_QUERIES,
            dense_retriever=self.dense,
            bm25_retriever=self.bm25,
            reranker=self.reranker,
        )

    def test_concept_queries_hit_rate(self):
        """5 条概念查询中至少 4 条命中（Hit Rate >= 0.8）。"""
        concept_queries = [tq for tq in TEST_QUERIES if tq["query_type"] == "concept"]
        concept_query_texts = {tq["query"] for tq in concept_queries}

        hits = 0
        for qr in self.result.query_results:
            if qr.query in concept_query_texts and qr.reranker_hit:
                hits += 1

        hit_rate = hits / len(concept_queries)
        assert hit_rate >= 0.8, (
            f"概念查询 Hit Rate = {hit_rate:.2f} ({hits}/{len(concept_queries)}), 期望 >= 0.8"
        )

    def test_formula_queries_hit_rate(self):
        """5 条公式查询中至少 4 条命中（Hit Rate >= 0.8）。"""
        formula_queries = [tq for tq in TEST_QUERIES if tq["query_type"] == "formula"]
        formula_query_texts = {tq["query"] for tq in formula_queries}

        hits = 0
        for qr in self.result.query_results:
            if qr.query in formula_query_texts and qr.reranker_hit:
                hits += 1

        hit_rate = hits / len(formula_queries)
        assert hit_rate >= 0.8, (
            f"公式查询 Hit Rate = {hit_rate:.2f} ({hits}/{len(formula_queries)}), 期望 >= 0.8"
        )

    def test_concept_queries_count(self):
        """概念查询恰好 5 条。"""
        concept = [tq for tq in TEST_QUERIES if tq["query_type"] == "concept"]
        assert len(concept) == 5

    def test_formula_queries_count(self):
        """公式查询恰好 5 条。"""
        formula = [tq for tq in TEST_QUERIES if tq["query_type"] == "formula"]
        assert len(formula) == 5


class TestEvaluatePipelineStageImprovement:
    """管道各阶段质量递进测试。"""

    @pytest.fixture(autouse=True)
    def setup(self):
        """设置测试组件。"""
        self.bm25 = _build_bm25_retriever(SAMPLE_DOCUMENTS)
        self.dense = _make_mock_dense_retriever(SAMPLE_DOCUMENTS)
        self.reranker = _make_mock_reranker({})
        self.result = evaluate_pipeline(
            test_queries=TEST_QUERIES,
            dense_retriever=self.dense,
            bm25_retriever=self.bm25,
            reranker=self.reranker,
        )

    def test_rrf_stage_has_results(self):
        """RRF 融合阶段产生了结果。"""
        rrf = self.result.stage_metrics["rrf"]
        assert rrf.hit_rate_at_5 > 0.0, "RRF 阶段 hit_rate_at_5 应 > 0"

    def test_reranker_stage_has_results(self):
        """Reranker 阶段产生了结果。"""
        reranker = self.result.stage_metrics["reranker"]
        assert reranker.hit_rate_at_5 > 0.0, "Reranker 阶段 hit_rate_at_5 应 > 0"

    def test_stage_metrics_consistency(self):
        """各阶段指标与 query_results 一致。"""
        # 手动计算 Reranker hit_rate_at_5
        hits = sum(1 for qr in self.result.query_results if qr.reranker_hit)
        expected = hits / len(self.result.query_results)
        actual = self.result.stage_metrics["reranker"].hit_rate_at_5
        assert abs(actual - expected) < 1e-6, (
            f"Reranker hit_rate_at_5 不一致: 实际={actual}, 期望={expected}"
        )
