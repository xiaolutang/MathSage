"""
B029 - Ragas 评估流水线。

基于 Ragas 的 RAG 评估，使用 Golden Dataset 评估
answer_relevancy、faithfulness、context_precision 等指标。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ragas import evaluate as ragas_evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.metrics import AnswerRelevancy, ContextPrecision, Faithfulness

logger = logging.getLogger(__name__)

# 评估指标定义
METRICS = [AnswerRelevancy(), Faithfulness(), ContextPrecision()]
METRIC_NAMES = ["answer_relevancy", "faithfulness", "context_precision"]

# 异常阈值：低于此值视为低分
LOW_SCORE_THRESHOLD = 0.60


def load_golden_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    """加载 golden_dataset.json。

    Args:
        dataset_path: golden_dataset.json 文件路径

    Returns:
        标注数据列表

    Raises:
        FileNotFoundError: 文件不存在时
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    logger.info("加载数据集 %s，共 %d 条", dataset_path, len(data))
    return data


def build_evaluation_dataset(
    golden_data: list[dict[str, Any]],
    rag_answers: list[str],
    rag_contexts: list[list[str]],
) -> EvaluationDataset:
    """将 golden_data + RAG 回答 + 检索上下文转换为 Ragas EvaluationDataset。

    Args:
        golden_data: golden_dataset 数据列表
        rag_answers: RAG 系统生成的回答
        rag_contexts: RAG 系统检索到的上下文

    Returns:
        Ragas EvaluationDataset 实例

    Raises:
        ValueError: 长度不匹配时
    """
    if len(golden_data) != len(rag_answers):
        raise ValueError(
            f"golden_data ({len(golden_data)}) 与 rag_answers ({len(rag_answers)}) 长度不匹配"
        )
    if len(golden_data) != len(rag_contexts):
        raise ValueError(
            f"golden_data ({len(golden_data)}) 与 rag_contexts ({len(rag_contexts)}) 长度不匹配"
        )

    samples = []
    for item, answer, contexts in zip(golden_data, rag_answers, rag_contexts):
        sample = SingleTurnSample(
            user_input=item["question"],
            response=answer,
            reference=item["ground_truth_answer"],
            retrieved_contexts=contexts,
        )
        samples.append(sample)

    return EvaluationDataset(samples=samples)


def evaluate_rag(
    golden_data: list[dict[str, Any]],
    rag_answers: list[str],
    rag_contexts: list[list[str]],
    llm: Any = None,
    embeddings: Any = None,
) -> dict[str, Any]:
    """运行 Ragas 评估。

    加载 golden_dataset 并运行 Ragas 评估，返回各指标的详细得分和平均分。

    Args:
        golden_data: golden_dataset 数据列表
        rag_answers: RAG 系统生成的回答列表
        rag_contexts: RAG 系统检索到的上下文列表
        llm: 用于评估的 LLM 实例（可选）
        embeddings: 用于评估的 Embeddings 实例（可选）

    Returns:
        包含 scores、avg_scores、per_sample、summary 的字典
    """
    # 构建评估数据集
    dataset = build_evaluation_dataset(golden_data, rag_answers, rag_contexts)

    # 运行 Ragas 评估
    eval_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "metrics": METRICS,
    }
    if llm is not None:
        eval_kwargs["llm"] = llm
    if embeddings is not None:
        eval_kwargs["embeddings"] = embeddings

    ragas_result = ragas_evaluate(**eval_kwargs)

    # 提取原始分数
    # ragas result.scores 是 List[Dict] 格式（每个样本一个 dict 包含所有指标）
    # 转换为 Dict[str, List] 格式（每个指标一个 list）
    raw_scores = _convert_scores(ragas_result.scores)

    # 格式化结果
    formatted = format_results(raw_scores, golden_data)

    return formatted


def _convert_scores(scores_list: list[dict[str, Any]]) -> dict[str, list[float]]:
    """将 ragas 的 List[Dict] 格式 scores 转换为 Dict[str, List] 格式。

    ragas evaluate() 返回的 EvaluationResult.scores 格式为：
        [{"answer_relevancy": 0.85, "faithfulness": 0.80, ...}, ...]
    转换为：
        {"answer_relevancy": [0.85, ...], "faithfulness": [0.80, ...], ...}

    Args:
        scores_list: ragas 原始 scores（List[Dict] 格式）

    Returns:
        Dict[str, List] 格式的 scores
    """
    if not scores_list:
        return {}

    # 从第一个样本获取所有指标名
    metric_names = list(scores_list[0].keys())

    result: dict[str, list[float]] = {}
    for metric_name in metric_names:
        result[metric_name] = [
            sample_scores.get(metric_name, 0.0) for sample_scores in scores_list
        ]

    return result


def format_results(
    ragas_scores: dict[str, list[float]],
    golden_data: list[dict[str, Any]],
) -> dict[str, Any]:
    """格式化评估结果。

    Args:
        ragas_scores: 各指标的原始分数列表
        golden_data: golden_dataset 数据列表

    Returns:
        包含 scores、avg_scores、per_sample、summary 的格式化结果
    """
    # 计算各指标平均分
    avg_scores = {}
    for metric_name, scores in ragas_scores.items():
        if scores:
            avg_scores[metric_name] = round(sum(scores) / len(scores), 4)

    # 每条样本的详细得分（保留 golden_data 中的 metadata 字段）
    per_sample = []
    for i, item in enumerate(golden_data):
        sample_result = {
            "id": item.get("id", f"sample_{i}"),
            "question": item.get("question", ""),
            "intent": item.get("intent", ""),
            "difficulty": item.get("difficulty", ""),
            "expected_sources": item.get("expected_sources", []),
        }
        for metric_name, scores in ragas_scores.items():
            if i < len(scores):
                sample_result[metric_name] = round(scores[i], 4)
        per_sample.append(sample_result)

    # 按 intent 和 difficulty 分组统计
    intent_groups: dict[str, list[int]] = {}
    difficulty_groups: dict[str, list[int]] = {}
    for i, item in enumerate(golden_data):
        intent = item.get("intent", "unknown")
        difficulty = item.get("difficulty", "unknown")
        intent_groups.setdefault(intent, []).append(i)
        difficulty_groups.setdefault(difficulty, []).append(i)

    intent_scores = {}
    for intent_name, indices in intent_groups.items():
        intent_scores[intent_name] = {}
        for metric_name, scores in ragas_scores.items():
            vals = [scores[idx] for idx in indices if idx < len(scores)]
            if vals:
                intent_scores[intent_name][metric_name] = round(sum(vals) / len(vals), 4)

    difficulty_scores = {}
    for diff_name, indices in difficulty_groups.items():
        difficulty_scores[diff_name] = {}
        for metric_name, scores in ragas_scores.items():
            vals = [scores[idx] for idx in indices if idx < len(scores)]
            if vals:
                difficulty_scores[diff_name][metric_name] = round(sum(vals) / len(vals), 4)

    return {
        "scores": ragas_scores,
        "avg_scores": avg_scores,
        "per_sample": per_sample,
        "grouped_scores": {
            "by_intent": intent_scores,
            "by_difficulty": difficulty_scores,
        },
        "summary": {
            "total_samples": len(golden_data),
        },
    }


def save_results(results: dict[str, Any], output_path: Path) -> None:
    """将评估结果保存为 JSON 文件。

    Args:
        results: 评估结果字典
        output_path: 输出文件路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info("评估结果已保存到 %s", output_path)
