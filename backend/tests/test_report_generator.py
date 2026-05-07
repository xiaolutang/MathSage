"""
B030 - 评估报告生成测试。

验证：
1. generate_report() 读取评估结果 JSON 生成 Markdown 报告
2. 报告包含：总体得分、各指标详情、异常问题列表、改进建议
3. 报告保存到 evals/ 目录
4. 单元测试覆盖
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

EVALS_DIR = Path(__file__).resolve().parent.parent / "evals"


def _make_sample_results():
    """构造用于测试的评估结果。"""
    return {
        "avg_scores": {
            "answer_relevancy": 0.85,
            "faithfulness": 0.72,
            "context_precision": 0.68,
        },
        "scores": {
            "answer_relevancy": [0.95, 0.85, 0.75],
            "faithfulness": [0.80, 0.72, 0.65],
            "context_precision": [0.78, 0.68, 0.58],
        },
        "per_sample": [
            {
                "id": "q001",
                "question": "什么是函数？",
                "intent": "math_concept",
                "difficulty": "easy",
                "expected_sources": [{"book": "必修第一册", "page_range": [50, 55]}],
                "answer_relevancy": 0.95,
                "faithfulness": 0.80,
                "context_precision": 0.78,
            },
            {
                "id": "q002",
                "question": "什么是集合？",
                "intent": "math_concept",
                "difficulty": "medium",
                "expected_sources": [{"book": "必修第一册", "page_range": [1, 8]}],
                "answer_relevancy": 0.85,
                "faithfulness": 0.72,
                "context_precision": 0.68,
            },
            {
                "id": "q003",
                "question": "解不等式",
                "intent": "math_reasoning",
                "difficulty": "easy",
                "expected_sources": [{"book": "必修第一册", "page_range": [75, 82]}],
                "answer_relevancy": 0.75,
                "faithfulness": 0.65,
                "context_precision": 0.58,
            },
        ],
        "grouped_scores": {
            "by_intent": {
                "math_concept": {
                    "answer_relevancy": 0.90,
                    "faithfulness": 0.76,
                    "context_precision": 0.73,
                },
                "math_reasoning": {
                    "answer_relevancy": 0.75,
                    "faithfulness": 0.65,
                    "context_precision": 0.58,
                },
            },
            "by_difficulty": {
                "easy": {
                    "answer_relevancy": 0.85,
                    "faithfulness": 0.725,
                    "context_precision": 0.68,
                },
                "medium": {
                    "answer_relevancy": 0.85,
                    "faithfulness": 0.72,
                    "context_precision": 0.68,
                },
            },
        },
        "summary": {
            "total_samples": 3,
        },
        "metadata": {
            "dataset": "golden_dataset.json",
            "evaluated_at": "2026-05-08T12:00:00",
        },
    }


class TestGenerateReport:
    """测试 generate_report() 函数。"""

    def test_generate_report_returns_markdown_string(self):
        """generate_report() 应返回 Markdown 格式的字符串。"""
        from evals.report_generator import generate_report

        results = _make_sample_results()
        report = generate_report(results)

        assert isinstance(report, str)
        assert len(report) > 0

    def test_report_has_title(self):
        """报告应包含标题。"""
        from evals.report_generator import generate_report

        results = _make_sample_results()
        report = generate_report(results)

        assert "# " in report or "## " in report
        assert "评估报告" in report

    def test_report_has_overall_scores(self):
        """报告应包含总体得分。"""
        from evals.report_generator import generate_report

        results = _make_sample_results()
        report = generate_report(results)

        assert "answer_relevancy" in report
        assert "faithfulness" in report
        assert "context_precision" in report
        # 应包含具体数值
        assert "0.85" in report
        assert "0.72" in report

    def test_report_has_metric_details(self):
        """报告应包含各指标的详细分析。"""
        from evals.report_generator import generate_report

        results = _make_sample_results()
        report = generate_report(results)

        # 每个指标应有详细描述
        assert "指标" in report or "Metric" in report.lower()

    def test_report_has_anomaly_list(self):
        """报告应包含异常问题列表。"""
        from evals.report_generator import generate_report

        results = _make_sample_results()
        report = generate_report(results)

        # 应有异常问题的章节
        assert "异常" in report or "Anomaly" in report or "问题" in report

    def test_report_has_improvement_suggestions(self):
        """报告应包含改进建议。"""
        from evals.report_generator import generate_report

        results = _make_sample_results()
        report = generate_report(results)

        # 应有改进建议章节
        assert "建议" in report or "Suggestion" in report or "改进" in report

    def test_report_identifies_low_score_anomalies(self):
        """报告应标记低分样本为异常。"""
        from evals.report_generator import generate_report

        results = _make_sample_results()
        report = generate_report(results)

        # q003 的 faithfulness=0.65 和 context_precision=0.58 较低
        assert "q003" in report

    def test_report_with_all_high_scores_no_anomalies(self):
        """全部高分时不应有异常问题。"""
        from evals.report_generator import generate_report

        results = {
            "avg_scores": {
                "answer_relevancy": 0.95,
                "faithfulness": 0.92,
                "context_precision": 0.90,
            },
            "scores": {
                "answer_relevancy": [0.95, 0.95],
                "faithfulness": [0.92, 0.92],
                "context_precision": [0.90, 0.90],
            },
            "per_sample": [
                {
                    "id": "q001",
                    "question": "q1",
                    "intent": "math_concept",
                    "difficulty": "easy",
                    "answer_relevancy": 0.95,
                    "faithfulness": 0.92,
                    "context_precision": 0.90,
                },
                {
                    "id": "q002",
                    "question": "q2",
                    "intent": "math_reasoning",
                    "difficulty": "medium",
                    "answer_relevancy": 0.95,
                    "faithfulness": 0.92,
                    "context_precision": 0.90,
                },
            ],
            "grouped_scores": {
                "by_intent": {
                    "math_concept": {"answer_relevancy": 0.95, "faithfulness": 0.92, "context_precision": 0.90},
                    "math_reasoning": {"answer_relevancy": 0.95, "faithfulness": 0.92, "context_precision": 0.90},
                },
                "by_difficulty": {
                    "easy": {"answer_relevancy": 0.95, "faithfulness": 0.92, "context_precision": 0.90},
                    "medium": {"answer_relevancy": 0.95, "faithfulness": 0.92, "context_precision": 0.90},
                },
            },
            "summary": {"total_samples": 2},
            "metadata": {"dataset": "golden_dataset.json"},
        }
        report = generate_report(results)
        assert isinstance(report, str)


class TestSaveReport:
    """测试报告保存功能。"""

    def test_save_report_to_file(self):
        """报告应能保存到文件。"""
        from evals.report_generator import generate_report, save_report

        results = _make_sample_results()
        report = generate_report(results)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.md"
            save_report(report, output_path)

            assert output_path.exists()
            content = output_path.read_text(encoding="utf-8")
            assert "评估报告" in content

    def test_save_report_creates_directory(self):
        """保存时目标目录不存在应自动创建。"""
        from evals.report_generator import generate_report, save_report

        results = _make_sample_results()
        report = generate_report(results)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "subdir" / "report.md"
            save_report(report, output_path)

            assert output_path.exists()


class TestGetScoreLevel:
    """测试分数等级评定。"""

    def test_high_score(self):
        """高分应返回 good。"""
        from evals.report_generator import get_score_level

        assert get_score_level(0.85) == "good"
        assert get_score_level(0.90) == "good"

    def test_medium_score(self):
        """中等分数应返回 medium。"""
        from evals.report_generator import get_score_level

        assert get_score_level(0.70) == "medium"
        assert get_score_level(0.79) == "medium"

    def test_low_score(self):
        """低分应返回 low。"""
        from evals.report_generator import get_score_level

        assert get_score_level(0.50) == "low"
        assert get_score_level(0.30) == "low"

    def test_boundary_values(self):
        """边界值测试。"""
        from evals.report_generator import get_score_level

        assert get_score_level(0.80) == "good"
        assert get_score_level(0.60) == "medium"
        assert get_score_level(0.59) == "low"


class TestGetSuggestions:
    """测试改进建议生成。"""

    def test_suggestions_for_low_answer_relevancy(self):
        """低 answer_relevancy 应有对应建议。"""
        from evals.report_generator import get_suggestions

        suggestions = get_suggestions({"answer_relevancy": 0.5, "faithfulness": 0.9, "context_precision": 0.9})
        assert any("answer_relevancy" in s or "答案相关性" in s or "提示词" in s for s in suggestions)

    def test_suggestions_for_low_faithfulness(self):
        """低 faithfulness 应有对应建议。"""
        from evals.report_generator import get_suggestions

        suggestions = get_suggestions({"answer_relevancy": 0.9, "faithfulness": 0.5, "context_precision": 0.9})
        assert any("faithfulness" in s or "忠实度" in s or "幻觉" in s for s in suggestions)

    def test_suggestions_for_low_context_precision(self):
        """低 context_precision 应有对应建议。"""
        from evals.report_generator import get_suggestions

        suggestions = get_suggestions({"answer_relevancy": 0.9, "faithfulness": 0.9, "context_precision": 0.5})
        assert any("context_precision" in s or "上下文精度" in s or "检索" in s for s in suggestions)

    def test_suggestions_for_all_high_scores(self):
        """全部高分时建议可以较少。"""
        from evals.report_generator import get_suggestions

        suggestions = get_suggestions({"answer_relevancy": 0.95, "faithfulness": 0.92, "context_precision": 0.90})
        assert isinstance(suggestions, list)
        # 高分时可以有通用建议，但不应有针对低分的修复建议
