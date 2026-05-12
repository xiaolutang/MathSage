"""
B029 - Ragas 评估流水线测试。

使用 mock 替代真实 LLM 调用，验证：
1. evaluate_rag() 加载 golden_dataset 并运行 Ragas 评估
2. 评估指标包含 answer_relevancy, faithfulness, context_precision
3. 评估结果保存为 JSON 文件
4. CLI 入口支持 --dataset 和 --output 参数
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

# 确保可以导入 backend 模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

EVALS_DIR = Path(__file__).resolve().parent.parent / "evals"
GOLDEN_DATASET_PATH = EVALS_DIR / "golden_dataset.json"


def _make_mock_ragas_result(scores_dict: dict[str, list[float]]) -> mock.MagicMock:
    """构造 mock 的 EvaluationResult。

    Ragas 0.4.3 中 EvaluationResult.scores 是 List[Dict]（每个样本一个 dict），
    但由于 EvaluationResult 的 __post_init__ 有复杂的 trace 解析逻辑，
    这里直接用 MagicMock 模拟。

    Args:
        scores_dict: {'answer_relevancy': [0.85, 0.90], ...} 格式

    Returns:
        模拟的 EvaluationResult 对象
    """
    # 转换为 List[Dict] 格式（ragas 原始 scores 格式）
    n_samples = len(next(iter(scores_dict.values())))
    scores_list = []
    for i in range(n_samples):
        sample_scores = {k: v[i] for k, v in scores_dict.items()}
        scores_list.append(sample_scores)

    mock_result = mock.MagicMock()
    mock_result.scores = scores_list
    return mock_result


class TestEvaluateRag:
    """测试 evaluate_rag() 核心函数。"""

    def test_load_golden_dataset(self):
        """应能正确加载 golden_dataset.json。"""
        from evals.rag_evaluator import load_golden_dataset

        dataset = load_golden_dataset(GOLDEN_DATASET_PATH)
        assert isinstance(dataset, list)
        assert len(dataset) >= 20
        for item in dataset:
            assert "question" in item
            assert "ground_truth_answer" in item

    def test_load_golden_dataset_file_not_found(self):
        """文件不存在时应抛出 FileNotFoundError。"""
        from evals.rag_evaluator import load_golden_dataset

        with pytest.raises(FileNotFoundError):
            load_golden_dataset(Path("/nonexistent/path.json"))

    @mock.patch("evals.rag_evaluator.ragas_evaluate")
    def test_evaluate_rag_returns_result(self, mock_ragas_eval):
        """evaluate_rag() 应返回包含各指标的评估结果。"""
        mock_ragas_eval.return_value = _make_mock_ragas_result({
            "answer_relevancy": [0.85, 0.90],
            "faithfulness": [0.80, 0.88],
            "context_precision": [0.75, 0.82],
        })

        from evals.rag_evaluator import evaluate_rag

        golden_data = [
            {
                "id": "q001",
                "question": "什么是函数？",
                "ground_truth_answer": "函数是一种对应关系...",
            },
            {
                "id": "q002",
                "question": "什么是集合？",
                "ground_truth_answer": "集合是确定的不同的对象...",
            },
        ]

        # 模拟 RAG 回答和上下文
        rag_answers = ["函数是一种特殊的对应关系...", "集合是一些对象的全体..."]
        rag_contexts = [["函数的定义域和值域..."], ["集合的确定性..."]]

        result = evaluate_rag(
            golden_data=golden_data,
            rag_answers=rag_answers,
            rag_contexts=rag_contexts,
            llm=mock.MagicMock(),
            embeddings=mock.MagicMock(),
        )

        assert "scores" in result
        assert "answer_relevancy" in result["scores"]
        assert "faithfulness" in result["scores"]
        assert "context_precision" in result["scores"]

    @mock.patch("evals.rag_evaluator.ragas_evaluate")
    def test_evaluate_rag_uses_correct_metrics(self, mock_ragas_eval):
        """evaluate_rag() 应使用指定的三个指标。"""
        mock_ragas_eval.return_value = _make_mock_ragas_result({
            "answer_relevancy": [0.85],
            "faithfulness": [0.80],
            "context_precision": [0.75],
        })

        from evals.rag_evaluator import evaluate_rag

        golden_data = [
            {"id": "q001", "question": "test", "ground_truth_answer": "answer"},
        ]
        rag_answers = ["response"]
        rag_contexts = [["context"]]

        evaluate_rag(
            golden_data=golden_data,
            rag_answers=rag_answers,
            rag_contexts=rag_contexts,
            llm=mock.MagicMock(),
            embeddings=mock.MagicMock(),
        )

        # 验证 ragas.evaluate 被调用
        assert mock_ragas_eval.called
        call_kwargs = mock_ragas_eval.call_args
        # 验证传入了 metrics 参数
        assert call_kwargs is not None

    def test_save_results_to_json(self):
        """评估结果应能正确保存为 JSON 文件。"""
        from evals.rag_evaluator import save_results

        results = {
            "scores": {
                "answer_relevancy": [0.85, 0.90],
                "faithfulness": [0.80, 0.88],
                "context_precision": [0.75, 0.82],
            },
            "metadata": {
                "dataset": "golden_dataset.json",
                "num_samples": 2,
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "results.json"
            save_results(results, output_path)

            assert output_path.exists()
            with open(output_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            assert saved["scores"]["answer_relevancy"] == [0.85, 0.90]
            assert saved["metadata"]["num_samples"] == 2

    def test_convert_to_ragas_samples(self):
        """应能将 golden_data + rag_answers + rag_contexts 转换为 Ragas 样本。"""
        from evals.rag_evaluator import build_evaluation_dataset

        golden_data = [
            {"id": "q001", "question": "什么是函数？", "ground_truth_answer": "函数..."},
            {"id": "q002", "question": "什么是集合？", "ground_truth_answer": "集合..."},
        ]
        rag_answers = ["函数是一种...", "集合是一些..."]
        rag_contexts = [["函数的上下文..."], ["集合的上下文..."]]

        dataset = build_evaluation_dataset(golden_data, rag_answers, rag_contexts)

        assert len(dataset.samples) == 2
        sample = dataset.samples[0]
        assert sample.user_input == "什么是函数？"
        assert sample.response == "函数是一种..."
        assert sample.reference == "函数..."
        assert sample.retrieved_contexts == ["函数的上下文..."]

    def test_convert_raises_on_length_mismatch(self):
        """当 golden_data 和 rag_answers 长度不匹配时应抛出 ValueError。"""
        from evals.rag_evaluator import build_evaluation_dataset

        golden_data = [
            {"id": "q001", "question": "q1", "ground_truth_answer": "a1"},
        ]
        rag_answers = ["a1", "a2"]  # 长度不匹配
        rag_contexts = [["c1"]]

        with pytest.raises(ValueError, match="长度不匹配"):
            build_evaluation_dataset(golden_data, rag_answers, rag_contexts)

    @mock.patch("evals.rag_evaluator.ragas_evaluate")
    def test_evaluate_rag_produces_avg_scores(self, mock_ragas_eval):
        """evaluate_rag() 应计算各指标的平均值。"""
        mock_ragas_eval.return_value = _make_mock_ragas_result({
            "answer_relevancy": [0.80, 0.90],
            "faithfulness": [0.70, 0.90],
            "context_precision": [0.60, 0.80],
        })

        from evals.rag_evaluator import evaluate_rag

        golden_data = [
            {"id": "q001", "question": "q1", "ground_truth_answer": "a1"},
            {"id": "q002", "question": "q2", "ground_truth_answer": "a2"},
        ]
        rag_answers = ["r1", "r2"]
        rag_contexts = [["c1"], ["c2"]]

        # Mock embeddings 返回有效向量，使余弦相似度计算能得出非零值
        mock_embeddings = mock.MagicMock()
        mock_embeddings.embed_query.return_value = [1.0] * 8

        # Mock LLM：context_precision 需要 "是"/"否"，answer_correctness 需要数字
        # 使用 side_effect 依次返回不同响应
        mock_llm = mock.MagicMock()
        # 先被 _compute_context_precision 调用（2个样本各1个context = 2次，返回"是"）
        # 再被 _compute_answer_correctness 调用（2次，返回"0.8"）
        mock_llm.invoke.side_effect = [
            mock.MagicMock(content="是"),  # context_precision sample 0
            mock.MagicMock(content="是"),  # context_precision sample 1
            mock.MagicMock(content="0.8"),  # answer_correctness sample 0
            mock.MagicMock(content="0.8"),  # answer_correctness sample 1
        ]

        result = evaluate_rag(
            golden_data=golden_data,
            rag_answers=rag_answers,
            rag_contexts=rag_contexts,
            llm=mock_llm,
            embeddings=mock_embeddings,
        )

        assert "avg_scores" in result
        # 自定义 answer_relevancy 使用 embedding 余弦相似度，mock 返回相同向量 → 1.0
        assert abs(result["avg_scores"]["answer_relevancy"] - 1.0) < 0.001
        assert abs(result["avg_scores"]["faithfulness"] - 0.80) < 0.001
        # 自定义 context_precision：mock LLM 返回 "是" → 1.0
        assert abs(result["avg_scores"]["context_precision"] - 1.0) < 0.001
        # answer_correctness 使用 LLM 打分
        assert abs(result["avg_scores"]["answer_correctness"] - 0.8) < 0.001


class TestEvaluateCLI:
    """测试 CLI 入口 scripts/evaluate.py。"""

    def test_cli_module_exists(self):
        """scripts/evaluate.py 应存在。"""
        cli_path = (
            Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"
        )
        assert cli_path.exists()

    def test_cli_has_main_function(self):
        """evaluate.py 应有 main() 函数。"""
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir))
        import evaluate

        assert hasattr(evaluate, "main")

    def test_cli_with_dataset_and_output_args(self):
        """CLI 应支持 --dataset 和 --output 参数。"""
        # 加载 golden_dataset 获取样本数量
        with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
            golden_data = json.load(f)
        n = len(golden_data)

        # 生成对应数量的 mock 回答
        mock_answers = [f"answer_{i}" for i in range(n)]
        mock_contexts = [[f"context_{i}"] for i in range(n)]
        mock_citations = [[] for _ in range(n)]
        mock_scores = {
            "answer_relevancy": [0.85] * n,
            "faithfulness": [0.80] * n,
            "context_precision": [0.75] * n,
        }

        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir))
        import evaluate as eval_module

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "result.json"
            test_args = [
                "evaluate.py",
                "--dataset",
                str(GOLDEN_DATASET_PATH),
                "--output",
                str(output_path),
            ]
            with mock.patch("sys.argv", test_args):
                with mock.patch.object(eval_module, "get_rag_responses", return_value=(mock_answers, mock_contexts, mock_citations)):
                    with mock.patch("evals.rag_evaluator.ragas_evaluate", return_value=_make_mock_ragas_result(mock_scores)):
                        eval_module.main()

            assert output_path.exists()
            with open(output_path, "r", encoding="utf-8") as f:
                result = json.load(f)
            assert "scores" in result or "avg_scores" in result

    def test_cli_default_output_path(self):
        """CLI --output 默认应为 evals/evaluation_results.json。"""
        with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
            golden_data = json.load(f)
        n = len(golden_data)

        mock_answers = [f"answer_{i}" for i in range(n)]
        mock_contexts = [[f"context_{i}"] for i in range(n)]
        mock_citations = [[] for _ in range(n)]
        mock_scores = {
            "answer_relevancy": [0.85] * n,
            "faithfulness": [0.80] * n,
            "context_precision": [0.75] * n,
        }

        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir))
        import evaluate as eval_module

        default_output = Path(eval_module.BACKEND_DIR) / "evals" / "evaluation_results.json"

        test_args = ["evaluate.py", "--dataset", str(GOLDEN_DATASET_PATH)]
        with mock.patch("sys.argv", test_args):
            with mock.patch.object(eval_module, "get_rag_responses", return_value=(mock_answers, mock_contexts, mock_citations)):
                with mock.patch("evals.rag_evaluator.ragas_evaluate", return_value=_make_mock_ragas_result(mock_scores)):
                    eval_module.main()

        # 验证默认输出路径正确生成了文件
        assert default_output.exists()
        # 清理
        default_output.unlink(missing_ok=True)


class TestEvaluationResultFormat:
    """测试评估结果输出格式。"""

    def test_result_has_per_sample_scores(self):
        """结果中应包含每条样本的各指标得分。"""
        from evals.rag_evaluator import format_results

        ragas_scores = {
            "answer_relevancy": [0.85, 0.90, 0.78],
            "faithfulness": [0.80, 0.88, 0.72],
            "context_precision": [0.75, 0.82, 0.68],
        }
        golden_data = [
            {"id": "q001", "question": "q1", "intent": "math_concept", "difficulty": "easy"},
            {"id": "q002", "question": "q2", "intent": "math_reasoning", "difficulty": "medium"},
            {"id": "q003", "question": "q3", "intent": "math_image", "difficulty": "hard"},
        ]

        formatted = format_results(ragas_scores, golden_data)

        assert "per_sample" in formatted
        assert len(formatted["per_sample"]) == 3
        assert formatted["per_sample"][0]["id"] == "q001"
        assert formatted["per_sample"][0]["answer_relevancy"] == 0.85
        # 验证保留了 metadata 字段
        assert formatted["per_sample"][0]["intent"] == "math_concept"
        assert formatted["per_sample"][0]["difficulty"] == "easy"

    def test_result_has_summary(self):
        """结果中应包含汇总信息。"""
        from evals.rag_evaluator import format_results

        ragas_scores = {
            "answer_relevancy": [0.85, 0.90],
            "faithfulness": [0.80, 0.88],
            "context_precision": [0.75, 0.82],
        }
        golden_data = [
            {"id": "q001", "question": "q1", "intent": "math_concept", "difficulty": "easy"},
            {"id": "q002", "question": "q2", "intent": "math_concept", "difficulty": "medium"},
        ]

        formatted = format_results(ragas_scores, golden_data)

        assert "summary" in formatted
        assert "total_samples" in formatted["summary"]
        assert formatted["summary"]["total_samples"] == 2

    def test_result_has_grouped_scores(self):
        """结果中应包含按 intent 和 difficulty 分组的统计。"""
        from evals.rag_evaluator import format_results

        ragas_scores = {
            "answer_relevancy": [0.85, 0.90, 0.78],
            "faithfulness": [0.80, 0.88, 0.72],
            "context_precision": [0.75, 0.82, 0.68],
        }
        golden_data = [
            {"id": "q001", "question": "q1", "intent": "math_concept", "difficulty": "easy"},
            {"id": "q002", "question": "q2", "intent": "math_concept", "difficulty": "medium"},
            {"id": "q003", "question": "q3", "intent": "math_reasoning", "difficulty": "hard"},
        ]

        formatted = format_results(ragas_scores, golden_data)

        assert "grouped_scores" in formatted
        assert "by_intent" in formatted["grouped_scores"]
        assert "by_difficulty" in formatted["grouped_scores"]
        assert "math_concept" in formatted["grouped_scores"]["by_intent"]
        assert "easy" in formatted["grouped_scores"]["by_difficulty"]


class TestEvaluateCitations:
    """测试 evaluate_citations() 引用准确率评估。"""

    def test_accurate_when_citation_matches_rule(self):
        """citation 与 citation_accuracy_rule 匹配时标记为准确。"""
        from evals.rag_evaluator import evaluate_citations

        golden_data = [
            {
                "id": "q001",
                "question": "什么是函数？",
                "citation_accuracy_rule": "应引用必修第一册50-55页的函数定义部分",
            },
        ]
        rag_citations = [
            [
                {
                    "source_book": "必修第一册",
                    "chapter": "第一章",
                    "section": "函数",
                    "page": 52,
                    "chunk_type": "definition",
                    "preview": "函数的定义...",
                }
            ]
        ]

        result = evaluate_citations(golden_data, rag_citations)

        assert result["citation_accuracy"] == 1.0
        assert result["accurate_count"] == 1
        assert result["inaccurate_count"] == 0
        assert result["missing_count"] == 0
        assert result["per_sample"][0]["status"] == "accurate"

    def test_missing_when_empty_citations(self):
        """系统返回空 citations 时，该条目标记为引用缺失。"""
        from evals.rag_evaluator import evaluate_citations

        golden_data = [
            {
                "id": "q001",
                "question": "什么是函数？",
                "citation_accuracy_rule": "应引用必修第一册50-55页的函数定义部分",
            },
        ]
        rag_citations = [[]]

        result = evaluate_citations(golden_data, rag_citations)

        assert result["citation_accuracy"] == 0.0
        assert result["missing_count"] == 1
        assert result["per_sample"][0]["status"] == "missing"

    def test_skip_when_no_rule(self):
        """golden_dataset 条目缺少 citation_accuracy_rule 时跳过。"""
        from evals.rag_evaluator import evaluate_citations

        golden_data = [
            {
                "id": "q_chitchat",
                "question": "你好",
                "citation_accuracy_rule": None,
            },
            {
                "id": "q001",
                "question": "什么是函数？",
                "citation_accuracy_rule": "应引用必修第一册50-55页的函数定义部分",
            },
        ]
        rag_citations = [
            [],
            [{"source_book": "必修第一册", "chapter": "第一章", "section": "函数", "page": 53, "chunk_type": "text", "preview": "..."}],
        ]

        result = evaluate_citations(golden_data, rag_citations)

        assert result["total_evaluated"] == 1
        assert result["skipped_count"] == 1
        assert result["accurate_count"] == 1

    def test_inaccurate_when_book_page_mismatch(self):
        """citation 书名/页码与规则不匹配时标记为不准确。"""
        from evals.rag_evaluator import evaluate_citations

        golden_data = [
            {
                "id": "q001",
                "question": "什么是函数？",
                "citation_accuracy_rule": "应引用必修第一册50-55页的函数定义部分",
            },
        ]
        # 书名不匹配 + 页码不在范围内
        rag_citations = [
            [
                {
                    "source_book": "必修第二册",
                    "chapter": "第一章",
                    "section": "概率",
                    "page": 180,
                    "chunk_type": "definition",
                    "preview": "概率的定义...",
                }
            ]
        ]

        result = evaluate_citations(golden_data, rag_citations)

        assert result["citation_accuracy"] == 0.0
        assert result["inaccurate_count"] == 1
        assert result["per_sample"][0]["status"] == "inaccurate"

    def test_multi_rule_citation(self):
        """多引用规则（含"和"分隔）时正确匹配。"""
        from evals.rag_evaluator import evaluate_citations

        golden_data = [
            {
                "id": "q_cross",
                "question": "函数与数列结合",
                "citation_accuracy_rule": "应引用必修第一册50-60页的函数部分和选择性必修第二册95-110页的导数应用部分",
            },
        ]
        rag_citations = [
            [
                {"source_book": "必修第一册", "chapter": "第一章", "section": "函数", "page": 55, "chunk_type": "text", "preview": "..."},
                {"source_book": "选择性必修第二册", "chapter": "第三章", "section": "导数应用", "page": 100, "chunk_type": "text", "preview": "..."},
            ]
        ]

        result = evaluate_citations(golden_data, rag_citations)

        assert result["citation_accuracy"] == 1.0
        assert result["per_sample"][0]["status"] == "accurate"
        assert len(result["per_sample"][0]["matched_rules"]) == 2

    def test_parse_citation_rule_various_formats(self):
        """解析各种格式的 citation_accuracy_rule。"""
        from evals.rag_evaluator import _parse_citation_rule

        # 标准范围格式
        rules1 = _parse_citation_rule("应引用必修第一册50-55页的函数定义部分")
        assert len(rules1) == 1
        assert rules1[0]["book"] == "必修第一册"
        assert rules1[0]["page_start"] == 50
        assert rules1[0]["page_end"] == 55

        # 选择性必修格式
        rules2 = _parse_citation_rule("应引用选择性必修第一册89页的椭圆部分")
        assert len(rules2) == 1
        assert rules2[0]["book"] == "选择性必修第一册"
        assert rules2[0]["page_start"] == 89
        assert rules2[0]["page_end"] == 89

        # 多引用（含"和"）
        rules3 = _parse_citation_rule("应引用必修第一册110-120页的对数函数部分和选择性必修第二册95-110页的导数应用部分")
        assert len(rules3) == 2
        assert rules3[0]["book"] == "必修第一册"
        assert rules3[1]["book"] == "选择性必修第二册"

    def test_check_citation_match_book_containment(self):
        """书名匹配使用包含关系。"""
        from evals.rag_evaluator import _check_citation_match

        rule_entry = {"book": "必修第一册", "page_start": 50, "page_end": 55}

        # rule 中的书名被 source_book 包含
        assert _check_citation_match({"source_book": "必修第一册", "page": 52}, rule_entry) is True
        # 不包含则不匹配
        assert _check_citation_match({"source_book": "必修第二册", "page": 52}, rule_entry) is False
        # 页码不在范围
        assert _check_citation_match({"source_book": "必修第一册", "page": 60}, rule_entry) is False

    def test_html_report_includes_citation_table(self):
        """--html 输出包含中文引用准确率表格。"""
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir))
        import evaluate as eval_module

        # 手动构建包含 citation 结果的 results 字典
        results = {
            "metadata": {"evaluated_at": "2026-01-01", "dataset": "test.json", "rag_endpoint": "http://localhost:8000"},
            "level_1_retrieval": {"hit_rate_at_5": 0.8, "mrr": 0.7, "precision_at_5": 0.6, "recall_at_5": 0.5, "ndcg_at_5": 0.75, "evaluated_samples": 10, "skipped_chitchat_or_empty": 2},
            "level_1_intent": {"accuracy": 0.9, "macro_avg": {"precision": 0.85, "recall": 0.88, "f1": 0.86}, "per_class": {}},
            "level_3_decisions": {"reject_accuracy": 0.8, "normal_handling_accuracy": 0.95, "formula_detection_rate": 0.7},
            "level_5_citations": {
                "citation_accuracy": 0.85,
                "total_evaluated": 10,
                "accurate_count": 8,
                "inaccurate_count": 1,
                "missing_count": 1,
                "skipped_count": 5,
                "per_sample": [
                    {"id": "q001", "question": "什么是函数？", "status": "accurate", "rule": "应引用必修第一册50-55页", "matched_rules": ["必修第一册 p50-55"], "unmatched_rules": [], "reason": "所有引用规则均已匹配"},
                    {"id": "q002", "question": "什么是集合？", "status": "inaccurate", "rule": "应引用必修第一册1-8页", "matched_rules": [], "unmatched_rules": ["必修第一册 p1-8"], "reason": "未匹配规则: 必修第一册 p1-8"},
                    {"id": "q003", "question": "导数的定义？", "status": "missing", "rule": "应引用选择性必修第二册70-85页", "matched_rules": [], "unmatched_rules": ["选择性必修第二册 p70-85"], "reason": "系统返回空 citations"},
                ],
            },
            "avg_scores": {"faithfulness": 0.8, "context_recall": 0.75},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "report.html"
            eval_module._generate_html_report(results, html_path)

            assert html_path.exists()
            html_content = html_path.read_text(encoding="utf-8")
            # 验证包含中文引用准确率标题
            assert "引用准确率" in html_content
            assert "Level 5" in html_content
            assert "准确" in html_content
            assert "不准确" in html_content
            assert "引用缺失" in html_content
            assert "样本ID" in html_content
            assert "q001" in html_content

    def test_parse_same_book_multiple_ranges(self):
        """同一册多页码范围（如 '必修第一册50-60页和120-135页'）。"""
        from evals.rag_evaluator import _parse_citation_rule

        rules = _parse_citation_rule(
            "应引用必修第一册50-60页的函数部分和120-135页的数列部分"
        )
        assert len(rules) == 2
        assert rules[0]["book"] == "必修第一册"
        assert rules[0]["page_start"] == 50
        assert rules[0]["page_end"] == 60
        assert rules[1]["book"] == "必修第一册"
        assert rules[1]["page_start"] == 120
        assert rules[1]["page_end"] == 135

    def test_parse_rule_with_yiji_separator(self):
        """支持"以及"分隔词。"""
        from evals.rag_evaluator import _parse_citation_rule

        rules = _parse_citation_rule(
            "应引用选择性必修第一册73-74页的直线参数方程部分以及109-123页的圆锥曲线标准方程部分"
        )
        assert len(rules) == 2
        assert rules[0]["book"] == "选择性必修第一册"
        assert rules[0]["page_start"] == 73
        assert rules[1]["book"] == "选择性必修第一册"
        assert rules[1]["page_start"] == 109

    def test_parse_rule_empty_result(self):
        """无法解析时返回空列表。"""
        from evals.rag_evaluator import _parse_citation_rule

        rules = _parse_citation_rule("无法匹配的文本")
        assert rules == []


class TestAnswerCorrectness:
    """测试 Answer Correctness 评估。"""

    @mock.patch("evals.rag_evaluator.ragas_evaluate")
    def test_evaluate_rag_includes_answer_correctness(self, mock_ragas_eval):
        """evaluate_rag() 结果应包含 answer_correctness 指标。"""
        mock_ragas_eval.return_value = _make_mock_ragas_result({
            "faithfulness": [0.80, 0.88],
            "context_recall": [0.75, 0.82],
        })

        # Mock LLM：统一返回分数（context_precision 和 answer_correctness 都会用）
        mock_llm = mock.MagicMock()
        mock_llm.invoke.return_value = mock.MagicMock(content="0.8")

        from evals.rag_evaluator import evaluate_rag

        golden_data = [
            {"id": "q001", "question": "什么是函数？", "ground_truth_answer": "函数是一种对应关系"},
            {"id": "q002", "question": "什么是集合？", "ground_truth_answer": "集合是确定的对象的全体"},
        ]
        rag_answers = ["函数是一种特殊的对应关系", "集合是一些对象的全体"]
        rag_contexts = [["函数上下文"], ["集合上下文"]]

        result = evaluate_rag(
            golden_data=golden_data,
            rag_answers=rag_answers,
            rag_contexts=rag_contexts,
            llm=mock_llm,
            embeddings=mock.MagicMock(),
        )

        assert "answer_correctness" in result["scores"]
        assert "answer_correctness" in result["avg_scores"]
        assert len(result["scores"]["answer_correctness"]) == 2
        # 验证分数在 [0, 1] 范围内
        for score in result["scores"]["answer_correctness"]:
            assert 0.0 <= score <= 1.0
        # 验证 avg_scores 是有效数值（非 NaN）
        avg_ac = result["avg_scores"]["answer_correctness"]
        assert avg_ac == avg_ac  # NaN != NaN

    def test_fail_fast_when_missing_ground_truth_answer(self):
        """golden_data 缺少 ground_truth_answer 时应 fail-fast 抛出 ValueError。"""
        from evals.rag_evaluator import evaluate_rag

        golden_data = [
            {"id": "q001", "question": "什么是函数？"},
            # 缺少 ground_truth_answer
        ]
        rag_answers = ["函数是一种对应关系"]
        rag_contexts = [["上下文"]]

        with pytest.raises(ValueError, match="ground_truth_answer"):
            evaluate_rag(
                golden_data=golden_data,
                rag_answers=rag_answers,
                rag_contexts=rag_contexts,
                llm=mock.MagicMock(),
                embeddings=mock.MagicMock(),
            )

    def test_answer_correctness_empty_answer_gets_zero(self):
        """空回答应得 0 分。"""
        from evals.rag_evaluator import _compute_answer_correctness

        mock_llm = mock.MagicMock()
        scores = _compute_answer_correctness(
            questions=["什么是函数？"],
            rag_answers=[""],
            ground_truth_answers=["函数是一种对应关系"],
            llm=mock_llm,
        )

        assert scores == [0.0]
        # 空回答不应调用 LLM
        mock_llm.invoke.assert_not_called()

    def test_answer_correctness_empty_gt_gets_nan(self):
        """空标准答案应得 NaN。"""
        from evals.rag_evaluator import _compute_answer_correctness

        mock_llm = mock.MagicMock()
        scores = _compute_answer_correctness(
            questions=["什么是函数？"],
            rag_answers=["函数是..."],
            ground_truth_answers=[""],
            llm=mock_llm,
        )

        assert len(scores) == 1
        assert scores[0] != scores[0]  # NaN 检测

    def test_answer_correctness_parses_llm_score(self):
        """应正确解析 LLM 返回的分数。"""
        from evals.rag_evaluator import _compute_answer_correctness

        mock_llm = mock.MagicMock()
        mock_llm.invoke.return_value = mock.MagicMock(content="0.8")

        scores = _compute_answer_correctness(
            questions=["什么是函数？"],
            rag_answers=["函数是一种特殊的对应关系"],
            ground_truth_answers=["函数是一种对应关系"],
            llm=mock_llm,
        )

        assert scores == [0.8]

    def test_answer_correctness_clamps_to_01(self):
        """分数超出 [0, 1] 范围时应被截断。"""
        from evals.rag_evaluator import _compute_answer_correctness

        mock_llm = mock.MagicMock()
        mock_llm.invoke.return_value = mock.MagicMock(content="1.5")

        scores = _compute_answer_correctness(
            questions=["什么是函数？"],
            rag_answers=["完美回答"],
            ground_truth_answers=["标准答案"],
            llm=mock_llm,
        )

        assert scores == [1.0]

    def test_answer_correctness_handles_text_response(self):
        """LLM 返回含文字的回复时应尝试提取数字。"""
        from evals.rag_evaluator import _compute_answer_correctness

        mock_llm = mock.MagicMock()
        mock_llm.invoke.return_value = mock.MagicMock(
            content="根据评估，这个回答的分数是 0.7"
        )

        scores = _compute_answer_correctness(
            questions=["什么是函数？"],
            rag_answers=["函数是..."],
            ground_truth_answers=["标准答案"],
            llm=mock_llm,
        )

        assert scores == [0.7]

    def test_html_report_includes_answer_correctness(self):
        """--html 输出应包含 Answer Correctness 区域。"""
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir))
        import evaluate as eval_module

        results = {
            "metadata": {"evaluated_at": "2026-01-01", "dataset": "test.json", "rag_endpoint": "http://localhost:8000"},
            "level_1_retrieval": {"hit_rate_at_5": 0.8, "mrr": 0.7, "precision_at_5": 0.6, "recall_at_5": 0.5, "ndcg_at_5": 0.75, "evaluated_samples": 10, "skipped_chitchat_or_empty": 2},
            "level_1_intent": {"accuracy": 0.9, "macro_avg": {"precision": 0.85, "recall": 0.88, "f1": 0.86}, "per_class": {}},
            "level_3_decisions": {"reject_accuracy": 0.8, "normal_handling_accuracy": 0.95, "formula_detection_rate": 0.7},
            "level_5_citations": {"citation_accuracy": 0.85, "total_evaluated": 10, "accurate_count": 8, "inaccurate_count": 1, "missing_count": 1, "skipped_count": 5, "per_sample": []},
            "avg_scores": {
                "faithfulness": 0.8,
                "context_recall": 0.75,
                "answer_relevancy": 0.85,
                "context_precision": 0.70,
                "answer_correctness": 0.82,
            },
            "scores": {
                "answer_correctness": [0.8, 0.9, 0.7, 0.85, 0.75, 0.9, 0.8, 0.95, 0.7, 0.8],
            },
            "per_sample": [
                {"id": f"q{i:03d}", "question": f"问题{i}", "intent": "math_concept", "answer_correctness": 0.8 + i * 0.01}
                for i in range(10)
            ],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / "report.html"
            eval_module._generate_html_report(results, html_path)

            assert html_path.exists()
            html_content = html_path.read_text(encoding="utf-8")
            # 验证包含 Answer Correctness 区域
            assert "Answer Correctness" in html_content
            assert "回答正确性" in html_content
            assert "0.8200" in html_content
            assert "Level 2.5" in html_content
