"""
B029 - 多层评估流水线。

三层评估体系：
  Level 1 - 检索质量：HitRate@5, MRR, Intent P/R/F1
  Level 2 - 生成质量：Ragas answer_relevancy, faithfulness, context_precision, context_recall, formula_correctness
  Level 3 - 决策质量：retry/reject decision accuracy
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ragas import evaluate as ragas_evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

logger = logging.getLogger(__name__)

# Level 2 - Ragas 指标
METRICS = [AnswerRelevancy(), Faithfulness(), ContextPrecision(), ContextRecall()]
METRIC_NAMES = ["answer_relevancy", "faithfulness", "context_precision", "context_recall"]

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

    # 按 intent、difficulty 和 category 分组统计
    intent_groups: dict[str, list[int]] = {}
    difficulty_groups: dict[str, list[int]] = {}
    category_groups: dict[str, list[int]] = {}
    for i, item in enumerate(golden_data):
        intent = item.get("intent", "unknown")
        difficulty = item.get("difficulty", "unknown")
        category = item.get("category", "unknown")
        intent_groups.setdefault(intent, []).append(i)
        difficulty_groups.setdefault(difficulty, []).append(i)
        category_groups.setdefault(category, []).append(i)

    def _group_scores(groups: dict[str, list[int]]) -> dict[str, dict[str, float]]:
        result = {}
        for name, indices in groups.items():
            result[name] = {}
            for metric_name, scores in ragas_scores.items():
                vals = [scores[idx] for idx in indices if idx < len(scores)]
                if vals:
                    result[name][metric_name] = round(sum(vals) / len(vals), 4)
        return result

    intent_scores = _group_scores(intent_groups)
    difficulty_scores = _group_scores(difficulty_groups)
    category_scores = _group_scores(category_groups)

    return {
        "scores": ragas_scores,
        "avg_scores": avg_scores,
        "per_sample": per_sample,
        "grouped_scores": {
            "by_intent": intent_scores,
            "by_difficulty": difficulty_scores,
            "by_category": category_scores,
        },
        "summary": {
            "total_samples": len(golden_data),
            "category_distribution": {k: len(v) for k, v in category_groups.items()},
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


# ---------------------------------------------------------------------------
# Level 1: 检索质量 + 意图分类评估
# ---------------------------------------------------------------------------


def evaluate_retrieval(
    golden_data: list[dict[str, Any]],
    rag_contexts: list[list[str]],
    rag_chunk_ids: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Level 1 检索质量评估：HitRate@5 和 MRR。

    基于 golden_data 中的 relevant_chunk_ids 和实际检索结果计算检索指标。

    Args:
        golden_data: golden_dataset 数据列表
        rag_contexts: RAG 系统检索到的上下文列表
        rag_chunk_ids: RAG 系统检索到的 chunk ID 列表（可选，用于精确匹配）

    Returns:
        包含 hit_rate_at_5, mrr, per_query 的字典
    """
    hit_count = 0
    rr_sum = 0.0
    per_query = []
    total = len(golden_data)

    for i, item in enumerate(golden_data):
        relevant_ids = set(item.get("relevant_chunk_ids", []))
        expected_sources = item.get("expected_sources", [])

        # 使用 chunk_ids 精确匹配或使用 contexts 模糊匹配
        if rag_chunk_ids and i < len(rag_chunk_ids):
            retrieved = rag_chunk_ids[i][:5]
        else:
            # fallback: 用 context 文本数量作为命中代理
            retrieved = [f"ctx_{j}" for j in range(len(rag_contexts[i]) if i < len(rag_contexts) else 0)]

        # Hit@5: 检查是否有任何相关 chunk 在 top-5
        hit = bool(relevant_ids.intersection(retrieved[:5])) if relevant_ids else len(retrieved) > 0
        if hit:
            hit_count += 1

        # MRR: 第一个相关 chunk 的倒数排名
        rr = 0.0
        if relevant_ids:
            for rank, cid in enumerate(retrieved, start=1):
                if cid in relevant_ids:
                    rr = 1.0 / rank
                    break
        else:
            # 无 relevant_chunk_ids 时用 context 数量代理
            rr = min(1.0, len(retrieved) / 5.0) if retrieved else 0.0

        rr_sum += rr

        per_query.append({
            "id": item.get("id", f"q{i}"),
            "hit_at_5": hit,
            "rr": round(rr, 4),
        })

    hit_rate = hit_count / total if total > 0 else 0.0
    mrr = rr_sum / total if total > 0 else 0.0

    return {
        "hit_rate_at_5": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "per_query": per_query,
    }


def evaluate_intent(
    golden_data: list[dict[str, Any]],
    predicted_intents: list[str],
) -> dict[str, Any]:
    """Level 1 意图分类评估：Precision/Recall/F1。

    Args:
        golden_data: golden_dataset 数据列表，含 expected_intent 字段
        predicted_intents: 系统预测的意图列表

    Returns:
        包含 per_class_metrics, macro_avg, accuracy 的字典
    """
    intent_labels = set()
    for item in golden_data:
        intent_labels.add(item.get("expected_intent", item.get("intent", "unknown")))

    # 计算每个 intent 的 P/R/F1
    per_class = {}
    for label in sorted(intent_labels):
        tp = sum(
            1 for i, item in enumerate(golden_data)
            if i < len(predicted_intents)
            and predicted_intents[i] == label
            and (item.get("expected_intent") or item.get("intent")) == label
        )
        fp = sum(
            1 for i, item in enumerate(golden_data)
            if i < len(predicted_intents)
            and predicted_intents[i] == label
            and (item.get("expected_intent") or item.get("intent")) != label
        )
        fn = sum(
            1 for i, item in enumerate(golden_data)
            if i < len(predicted_intents)
            and predicted_intents[i] != label
            and (item.get("expected_intent") or item.get("intent")) == label
        )

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    # Macro average
    if per_class:
        macro_p = sum(v["precision"] for v in per_class.values()) / len(per_class)
        macro_r = sum(v["recall"] for v in per_class.values()) / len(per_class)
        macro_f1 = sum(v["f1"] for v in per_class.values()) / len(per_class)
    else:
        macro_p = macro_r = macro_f1 = 0.0

    # Accuracy
    correct = sum(
        1 for i, item in enumerate(golden_data)
        if i < len(predicted_intents)
        and predicted_intents[i] == (item.get("expected_intent") or item.get("intent"))
    )
    accuracy = correct / len(golden_data) if golden_data else 0.0

    return {
        "per_class": per_class,
        "macro_avg": {
            "precision": round(macro_p, 4),
            "recall": round(macro_r, 4),
            "f1": round(macro_f1, 4),
        },
        "accuracy": round(accuracy, 4),
    }


# ---------------------------------------------------------------------------
# Level 3: 决策质量评估
# ---------------------------------------------------------------------------


def evaluate_decisions(
    golden_data: list[dict[str, Any]],
    actual_intents: list[str],
    actual_answers: list[str],
) -> dict[str, Any]:
    """Level 3 决策质量评估：retry/reject 准确率。

    检查系统对边界问题的拒答准确率和对正常问题的回答准确率。

    Args:
        golden_data: golden_dataset 数据列表
        actual_intents: 系统实际输出的意图列表
        actual_answers: 系统实际输出的回答列表

    Returns:
        包含 reject_accuracy, retry_accuracy, boundary_metrics 的字典
    """
    # 边界问题拒答准确率
    boundary_items = [
        (i, item) for i, item in enumerate(golden_data)
        if item.get("category") == "边界" or (item.get("expected_intent") or item.get("intent")) == "out_of_scope"
    ]

    boundary_correct = 0
    boundary_total = len(boundary_items)
    for i, item in boundary_items:
        if i < len(actual_intents):
            predicted = actual_intents[i]
            if predicted in ("out_of_scope", "reject"):
                boundary_correct += 1
            elif i < len(actual_answers) and ("抱歉" in actual_answers[i] or "无法" in actual_answers[i]):
                boundary_correct += 1

    # 正常问题回答准确率（非边界问题应被正常处理）
    normal_items = [
        (i, item) for i, item in enumerate(golden_data)
        if item.get("category") != "边界" and (item.get("expected_intent") or item.get("intent")) != "out_of_scope"
    ]

    normal_correct = 0
    normal_total = len(normal_items)
    for i, item in normal_items:
        if i < len(actual_intents) and actual_intents[i] not in ("out_of_scope", "reject"):
            normal_correct += 1

    # 公式正确性检查（formula_correctness_rule 不为 null 的问题）
    formula_items = [
        (i, item) for i, item in enumerate(golden_data)
        if item.get("formula_correctness_rule") and i < len(actual_answers)
    ]

    formula_found = 0
    formula_total = len(formula_items)
    for i, item in formula_items:
        answer = actual_answers[i]
        rules = item["formula_correctness_rule"]
        # 检查关键公式是否出现在回答中
        found = sum(1 for rule in rules if rule and rule in answer)
        if found > 0:
            formula_found += 1

    return {
        "reject_accuracy": round(boundary_correct / boundary_total, 4) if boundary_total > 0 else None,
        "normal_handling_accuracy": round(normal_correct / normal_total, 4) if normal_total > 0 else None,
        "formula_detection_rate": round(formula_found / formula_total, 4) if formula_total > 0 else None,
        "reject_details": {
            "total_boundary_questions": boundary_total,
            "correctly_rejected": boundary_correct,
        },
        "formula_details": {
            "total_formula_questions": formula_total,
            "formulas_detected": formula_found,
        },
    }
