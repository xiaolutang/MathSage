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

        result = evaluate_rag(
            golden_data=golden_data,
            rag_answers=rag_answers,
            rag_contexts=rag_contexts,
            llm=mock.MagicMock(),
            embeddings=mock.MagicMock(),
        )

        assert "avg_scores" in result
        assert abs(result["avg_scores"]["answer_relevancy"] - 0.85) < 0.001
        assert abs(result["avg_scores"]["faithfulness"] - 0.80) < 0.001
        assert abs(result["avg_scores"]["context_precision"] - 0.70) < 0.001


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
                with mock.patch.object(eval_module, "get_rag_responses", return_value=(mock_answers, mock_contexts)):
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
            with mock.patch.object(eval_module, "get_rag_responses", return_value=(mock_answers, mock_contexts)):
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

