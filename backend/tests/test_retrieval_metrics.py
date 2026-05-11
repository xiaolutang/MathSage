"""
B03 - 检索质量指标补充 Precision@K / Recall@K / NDCG@K 测试。

测试覆盖：
1. 正常：golden_dataset 正常数据，三个指标在 0-1 范围内
2. 边界：某问题检索结果为空时，Precision@5=0, Recall@5=0, NDCG@5=0，无 NaN
3. 边界：relevant_chunk_ids 为空时跳过该问题或返回 0，不除零
4. 正常：--html 输出包含中文检索质量指标表格
5. 精确度验证：手动构造数据验证公式正确性
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evals.rag_evaluator import (
    _compute_ndcg_at_k,
    _compute_precision_at_k,
    _compute_recall_at_k,
    evaluate_retrieval,
)


# ---------------------------------------------------------------------------
# 辅助：手动计算验证
# ---------------------------------------------------------------------------


def _expected_precision(retrieved: list[str], relevant: set[str], k: int) -> float:
    """手动计算 Precision@K。"""
    if k <= 0:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / k


def _expected_recall(retrieved: list[str], relevant: set[str], k: int) -> float:
    """手动计算 Recall@K。"""
    if not relevant:
        return 0.0
    hits = sum(1 for cid in retrieved[:k] if cid in relevant)
    return hits / len(relevant)


def _expected_ndcg(retrieved: list[str], relevant: set[str], k: int) -> float:
    """手动计算 NDCG@K。"""
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, cid in enumerate(top_k) if cid in relevant)
    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_count))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# 测试数据
# ---------------------------------------------------------------------------

SAMPLE_GOLDEN = [
    {
        "id": "q001",
        "question": "什么是函数？",
        "relevant_chunk_ids": ["chunk_a", "chunk_b", "chunk_c"],
        "category": "概念",
    },
    {
        "id": "q002",
        "question": "什么是导数？",
        "relevant_chunk_ids": ["chunk_d"],
        "category": "概念",
    },
    {
        "id": "q003",
        "question": "你好",
        "relevant_chunk_ids": [],
        "category": "chitchat",
    },
    {
        "id": "q004",
        "question": "什么是积分？",
        "relevant_chunk_ids": ["chunk_e", "chunk_f"],
        "category": "概念",
    },
]


# ---------------------------------------------------------------------------
# 单函数计算测试
# ---------------------------------------------------------------------------


class TestPrecisionAtK:
    """Precision@K 计算函数测试。"""

    def test_perfect_precision(self):
        """所有检索结果都相关时，Precision@K = 1.0。"""
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert _compute_precision_at_k(retrieved, relevant, k=3) == 1.0

    def test_zero_precision(self):
        """没有相关结果时，Precision@K = 0.0。"""
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert _compute_precision_at_k(retrieved, relevant, k=3) == 0.0

    def test_partial_precision(self):
        """部分相关时，Precision@K = hits/K。"""
        retrieved = ["a", "x", "b", "y", "z"]
        relevant = {"a", "b", "c"}
        # top-5 中 2 个相关: 2/5 = 0.4
        assert _compute_precision_at_k(retrieved, relevant, k=5) == pytest.approx(0.4)

    def test_k_exceeds_retrieved(self):
        """K 超过检索结果数量时，只对实际结果计算。"""
        retrieved = ["a", "b"]
        relevant = {"a", "b"}
        # top-2 中 2 个相关: 2/3 ≈ 0.6667（因为 K=3，但只有 2 个结果）
        result = _compute_precision_at_k(retrieved, relevant, k=3)
        assert result == pytest.approx(2.0 / 3.0)

    def test_empty_retrieved(self):
        """空检索结果返回 0.0。"""
        assert _compute_precision_at_k([], {"a"}, k=5) == 0.0

    def test_empty_relevant(self):
        """空 relevant_ids 返回 0.0。"""
        assert _compute_precision_at_k(["a", "b"], set(), k=5) == 0.0

    def test_k_zero(self):
        """K=0 返回 0.0。"""
        assert _compute_precision_at_k(["a", "b"], {"a"}, k=0) == 0.0

    def test_range_0_to_1(self):
        """结果始终在 [0, 1] 范围内。"""
        for _ in range(100):
            import random
            retrieved = [f"r{i}" for i in range(random.randint(0, 10))]
            relevant = {f"r{i}" for i in range(random.randint(0, 10))}
            k = random.randint(1, 10)
            result = _compute_precision_at_k(retrieved, relevant, k)
            assert 0.0 <= result <= 1.0


class TestRecallAtK:
    """Recall@K 计算函数测试。"""

    def test_perfect_recall(self):
        """所有相关结果都被检索到时，Recall@K = 1.0。"""
        retrieved = ["a", "b", "c", "d", "e"]
        relevant = {"a", "b", "c"}
        assert _compute_recall_at_k(retrieved, relevant, k=5) == 1.0

    def test_zero_recall(self):
        """没有检索到相关结果时，Recall@K = 0.0。"""
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert _compute_recall_at_k(retrieved, relevant, k=5) == 0.0

    def test_partial_recall(self):
        """部分相关被检索到。"""
        retrieved = ["a", "x", "y", "z", "w"]
        relevant = {"a", "b", "c"}
        # 3 个相关中检索到 1 个: 1/3
        assert _compute_recall_at_k(retrieved, relevant, k=5) == pytest.approx(1.0 / 3.0)

    def test_empty_relevant_returns_zero(self):
        """relevant 为空时返回 0.0，不除零。"""
        assert _compute_recall_at_k(["a", "b"], set(), k=5) == 0.0

    def test_empty_retrieved(self):
        """空检索结果返回 0.0。"""
        assert _compute_recall_at_k([], {"a", "b"}, k=5) == 0.0

    def test_range_0_to_1(self):
        """结果始终在 [0, 1] 范围内。"""
        import random
        for _ in range(100):
            retrieved = [f"r{i}" for i in range(random.randint(0, 10))]
            relevant = {f"r{i}" for i in range(random.randint(0, 10))}
            k = random.randint(1, 10)
            result = _compute_recall_at_k(retrieved, relevant, k)
            assert 0.0 <= result <= 1.0


class TestNDCGAtK:
    """NDCG@K 计算函数测试。"""

    def test_perfect_ndcg(self):
        """所有相关结果排在最前面时，NDCG@K = 1.0。"""
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert _compute_ndcg_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)

    def test_zero_ndcg_no_relevant(self):
        """没有检索到相关结果时，NDCG@K = 0.0。"""
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert _compute_ndcg_at_k(retrieved, relevant, k=5) == 0.0

    def test_ndcg_ranking_matters(self):
        """排序靠前的结果应得到更高的 NDCG。"""
        relevant = {"a", "b"}
        # a 排第 1
        retrieved_good = ["a", "b", "x", "y", "z"]
        # a 排第 5
        retrieved_bad = ["x", "y", "z", "w", "a"]
        ndcg_good = _compute_ndcg_at_k(retrieved_good, relevant, k=5)
        ndcg_bad = _compute_ndcg_at_k(retrieved_bad, relevant, k=5)
        assert ndcg_good > ndcg_bad

    def test_empty_relevant_returns_zero(self):
        """relevant 为空时返回 0.0，不除零。"""
        assert _compute_ndcg_at_k(["a", "b"], set(), k=5) == 0.0

    def test_empty_retrieved_returns_zero(self):
        """空检索结果返回 0.0。"""
        assert _compute_ndcg_at_k([], {"a", "b"}, k=5) == 0.0

    def test_ndcg_manual_calculation(self):
        """手动验证 NDCG 计算正确性。"""
        retrieved = ["a", "x", "b", "y", "z"]
        relevant = {"a", "b", "c"}
        k = 5

        # DCG: rank1(a)=1/log2(2) + rank3(b)=1/log2(4)
        dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
        # IDCG: 3 个相关但 K=5，ideal 排序前 3 位
        idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
        expected = dcg / idcg

        result = _compute_ndcg_at_k(retrieved, relevant, k)
        assert result == pytest.approx(expected)

    def test_ndcg_no_nan(self):
        """不产生 NaN。"""
        # 各种边界组合
        cases = [
            ([], set(), 5),
            ([], {"a"}, 5),
            (["a"], set(), 5),
            (["a", "b"], {"c"}, 5),
            (["a"] * 100, {"a"}, 5),
        ]
        for retrieved, relevant, k in cases:
            result = _compute_ndcg_at_k(retrieved, relevant, k)
            assert result == result, f"产生 NaN: retrieved={retrieved}, relevant={relevant}, k={k}"  # NaN != NaN

    def test_range_0_to_1(self):
        """结果始终在 [0, 1] 范围内。"""
        import random
        for _ in range(100):
            retrieved = [f"r{i}" for i in range(random.randint(0, 10))]
            relevant = {f"r{i}" for i in range(random.randint(0, 10))}
            k = random.randint(1, 10)
            result = _compute_ndcg_at_k(retrieved, relevant, k)
            assert 0.0 <= result <= 1.0


class TestMetricManualVerification:
    """手动构造数据验证三个指标公式正确性。"""

    def test_all_metrics_match_manual(self):
        """三个指标与手动计算结果一致。"""
        retrieved = ["a", "b", "x", "c", "y"]
        relevant = {"a", "b", "c", "d"}
        k = 5

        p = _compute_precision_at_k(retrieved, relevant, k)
        r = _compute_recall_at_k(retrieved, relevant, k)
        ndcg = _compute_ndcg_at_k(retrieved, relevant, k)

        assert p == pytest.approx(_expected_precision(retrieved, relevant, k))
        assert r == pytest.approx(_expected_recall(retrieved, relevant, k))
        assert ndcg == pytest.approx(_expected_ndcg(retrieved, relevant, k))


# ---------------------------------------------------------------------------
# evaluate_retrieval() 集成测试
# ---------------------------------------------------------------------------


class TestEvaluateRetrievalNewMetrics:
    """evaluate_retrieval() 新增指标集成测试。"""

    def test_returns_new_metric_fields(self):
        """返回结果包含新增的三个指标字段。"""
        chunk_ids = [
            ["chunk_a", "chunk_x", "chunk_b", "chunk_y", "chunk_z"],  # q001: 2/5 hits
            ["chunk_d", "chunk_x", "chunk_y", "chunk_z", "chunk_w"],  # q002: 1/5 hits
            ["chunk_e", "chunk_f", "chunk_x", "chunk_y", "chunk_z"],  # q004: 2/5 hits
        ]
        contexts = [[c] for c in chunk_ids]

        result = evaluate_retrieval(SAMPLE_GOLDEN, contexts, chunk_ids)

        assert "precision_at_5" in result
        assert "recall_at_5" in result
        assert "ndcg_at_5" in result

    def test_metrics_in_valid_range(self):
        """正常数据：三个指标在 0-1 范围内，无 NaN。"""
        chunk_ids = [
            ["chunk_a", "chunk_b", "chunk_c", "chunk_x", "chunk_y"],
            ["chunk_d", "chunk_x", "chunk_y", "chunk_z", "chunk_w"],
            ["chunk_e", "chunk_f", "chunk_x", "chunk_y", "chunk_z"],
        ]
        contexts = [[c] for c in chunk_ids]

        result = evaluate_retrieval(SAMPLE_GOLDEN, contexts, chunk_ids)

        for metric_name in ["precision_at_5", "recall_at_5", "ndcg_at_5"]:
            value = result[metric_name]
            assert isinstance(value, float), f"{metric_name} 不是 float"
            assert value == value, f"{metric_name} 是 NaN"
            assert 0.0 <= value <= 1.0, f"{metric_name} = {value} 不在 [0,1]"

    def test_skips_chitchat(self):
        """跳过 chitchat 样本（category == 'chitchat'）。"""
        chunk_ids = [
            ["chunk_a", "chunk_b", "chunk_c", "chunk_x", "chunk_y"],
            ["chunk_d", "chunk_x", "chunk_y", "chunk_z", "chunk_w"],
            ["some_chunk"],  # chitchat 会被跳过
            ["chunk_e", "chunk_f", "chunk_x", "chunk_y", "chunk_z"],
        ]
        contexts = [[c] for c in chunk_ids]

        result = evaluate_retrieval(SAMPLE_GOLDEN, contexts, chunk_ids)

        assert result["evaluated_samples"] == 3  # 4 条中跳过 1 条 chitchat
        assert result["skipped_chitchat_or_empty"] == 1

    def test_empty_retrieved_results(self):
        """边界：某问题检索结果为空时，Precision@5=0, Recall@5=0, NDCG@5=0。"""
        golden = [
            {
                "id": "q001",
                "question": "测试问题",
                "relevant_chunk_ids": ["chunk_a"],
                "category": "概念",
            },
        ]
        contexts = [[]]
        chunk_ids = [[]]

        result = evaluate_retrieval(golden, contexts, chunk_ids)

        assert result["precision_at_5"] == 0.0
        assert result["recall_at_5"] == 0.0
        assert result["ndcg_at_5"] == 0.0
        # 无 NaN
        for key in ["precision_at_5", "recall_at_5", "ndcg_at_5"]:
            assert result[key] == result[key], f"{key} 是 NaN"

    def test_empty_relevant_chunk_ids_skipped(self):
        """边界：relevant_chunk_ids 为空时跳过该问题，不除零。"""
        golden = [
            {
                "id": "q001",
                "question": "无标注",
                "relevant_chunk_ids": [],
                "category": "概念",
            },
        ]
        contexts = [["chunk_a"]]
        chunk_ids = [["chunk_a"]]

        result = evaluate_retrieval(golden, contexts, chunk_ids)

        # 0 个评估样本，所有指标为 0.0
        assert result["evaluated_samples"] == 0
        assert result["precision_at_5"] == 0.0
        assert result["recall_at_5"] == 0.0
        assert result["ndcg_at_5"] == 0.0

    def test_per_query_contains_new_metrics(self):
        """per_query 中每条记录包含新增指标。"""
        chunk_ids = [
            ["chunk_a", "chunk_b", "chunk_c", "chunk_x", "chunk_y"],
            ["chunk_d", "chunk_x", "chunk_y", "chunk_z", "chunk_w"],
            ["chunk_e", "chunk_f", "chunk_x", "chunk_y", "chunk_z"],
        ]
        contexts = [[c] for c in chunk_ids]

        result = evaluate_retrieval(SAMPLE_GOLDEN, contexts, chunk_ids)

        for pq in result["per_query"]:
            assert "precision_at_k" in pq
            assert "recall_at_k" in pq
            assert "ndcg_at_k" in pq
            assert 0.0 <= pq["precision_at_k"] <= 1.0
            assert 0.0 <= pq["recall_at_k"] <= 1.0
            assert 0.0 <= pq["ndcg_at_k"] <= 1.0

    def test_perfect_retrieval_scores(self):
        """完美检索：所有相关 chunk 排在最前。"""
        golden = [
            {
                "id": "q001",
                "question": "测试",
                "relevant_chunk_ids": ["a", "b"],
                "category": "概念",
            },
        ]
        chunk_ids = [["a", "b", "x", "y", "z"]]
        contexts = [["ctx"]]

        result = evaluate_retrieval(golden, contexts, chunk_ids)

        assert result["precision_at_5"] == pytest.approx(2.0 / 5.0)
        assert result["recall_at_5"] == 1.0
        assert result["ndcg_at_5"] == 1.0


# ---------------------------------------------------------------------------
# HTML 报告测试
# ---------------------------------------------------------------------------


class TestHTMLReport:
    """--html 中文 HTML 报告测试。"""

    def test_generate_html_report(self):
        """--html 输出包含中文检索质量指标表格。"""
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir))
        import evaluate as eval_module

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "report.html"

            results = {
                "metadata": {
                    "evaluated_at": "2026-05-12T10:00:00",
                    "dataset": "golden_dataset.json",
                    "rag_endpoint": "http://localhost:8000",
                },
                "level_1_retrieval": {
                    "hit_rate_at_5": 0.85,
                    "mrr": 0.78,
                    "precision_at_5": 0.72,
                    "recall_at_5": 0.88,
                    "ndcg_at_5": 0.80,
                    "evaluated_samples": 100,
                    "skipped_chitchat_or_empty": 8,
                },
                "level_1_intent": {
                    "accuracy": 0.92,
                    "per_class": {
                        "math_concept": {"precision": 0.90, "recall": 0.88, "f1": 0.89, "support": 50},
                        "math_reasoning": {"precision": 0.85, "recall": 0.82, "f1": 0.83, "support": 30},
                    },
                    "macro_avg": {"precision": 0.87, "recall": 0.85, "f1": 0.86},
                },
                "level_3_decisions": {
                    "reject_accuracy": 0.95,
                    "normal_handling_accuracy": 0.90,
                    "formula_detection_rate": 0.80,
                },
                "avg_scores": {
                    "faithfulness": 0.82,
                    "context_recall": 0.78,
                },
            }

            eval_module._generate_html_report(results, html_path)

            assert html_path.exists()

            with open(html_path, "r", encoding="utf-8") as f:
                html_content = f.read()

            # 验证包含中文标题
            assert "RAG 系统评估报告" in html_content
            # 验证包含检索质量指标表格
            assert "检索质量指标" in html_content
            # 验证包含新增指标
            assert "Precision@5" in html_content
            assert "Recall@5" in html_content
            assert "NDCG@5" in html_content
            # 验证包含指标值
            assert "0.7200" in html_content  # precision_at_5
            assert "0.8800" in html_content  # recall_at_5
            assert "0.8000" in html_content  # ndcg_at_5
            # 验证 HTML 结构完整
            assert "<html" in html_content
            assert "</html>" in html_content
            assert "lang=\"zh-CN\"" in html_content

    def test_html_report_with_none_values(self):
        """HTML 报告处理 None 值（如 decision metrics）不报错。"""
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir))
        import evaluate as eval_module

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "report.html"

            results = {
                "metadata": {},
                "level_1_retrieval": {
                    "hit_rate_at_5": 0.0,
                    "mrr": 0.0,
                    "precision_at_5": 0.0,
                    "recall_at_5": 0.0,
                    "ndcg_at_5": 0.0,
                    "evaluated_samples": 0,
                    "skipped_chitchat_or_empty": 0,
                },
                "level_1_intent": {
                    "accuracy": 0.0,
                    "per_class": {},
                    "macro_avg": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
                },
                "level_3_decisions": {
                    "reject_accuracy": None,
                    "normal_handling_accuracy": None,
                    "formula_detection_rate": None,
                },
                "avg_scores": {},
            }

            eval_module._generate_html_report(results, html_path)

            assert html_path.exists()
            with open(html_path, "r", encoding="utf-8") as f:
                html_content = f.read()
            # None 值应显示为 N/A
            assert "N/A" in html_content
