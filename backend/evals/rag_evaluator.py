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
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from ragas import evaluate as ragas_evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.metrics import ContextRecall, Faithfulness

logger = logging.getLogger(__name__)

# Level 2 - Ragas 指标（仅保留兼容的）
RAGAS_METRICS = [Faithfulness(), ContextRecall()]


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


def _compute_answer_relevancy(
    questions: list[str],
    answers: list[str],
    embeddings: Any,
) -> list[float]:
    """自定义 answer_relevancy：用 embedding 余弦相似度计算问题-回答相关性。

    不依赖 instructor 结构化输出，直接用 embeddings 计算。

    Args:
        questions: 问题列表
        answers: 回答列表
        embeddings: LangChain Embeddings 实例

    Returns:
        每个样本的 answer_relevancy 分数列表 [0, 1]
    """
    scores = []
    # 批量 embed 所有问题和回答
    for i, (q, a) in enumerate(zip(questions, answers)):
        if not a or not a.strip():
            scores.append(0.0)
            continue
        try:
            q_vec = np.array(embeddings.embed_query(q)).reshape(1, -1)
            a_vec = np.array(embeddings.embed_query(a)).reshape(1, -1)
            norm = np.linalg.norm(q_vec) * np.linalg.norm(a_vec)
            if norm == 0:
                scores.append(0.0)
            else:
                sim = float(np.dot(q_vec, a_vec.T)[0][0] / norm)
                scores.append(max(0.0, min(1.0, (sim + 1) / 2)))  # cosine [-1,1] → [0,1]
        except Exception as e:
            logger.warning("answer_relevancy 计算失败 (sample %d): %s", i, e)
            scores.append(float("nan"))
    return scores


def _compute_answer_correctness(
    questions: list[str],
    rag_answers: list[str],
    ground_truth_answers: list[str],
    llm: Any,
) -> list[float]:
    """自定义 Answer Correctness：用 LLM 评估模型回答与标准答案的语义+事实接近程度。

    对每个样本，让 LLM 基于事实覆盖度打分（0-1）：
    - 1.0：所有关键事实都被准确覆盖
    - 0.5：部分关键事实被覆盖
    - 0.0：完全无关或严重错误

    Args:
        questions: 问题列表
        rag_answers: RAG 系统生成的回答列表
        ground_truth_answers: 标准答案列表
        llm: LangChain ChatLLM 实例

    Returns:
        每个样本的 answer_correctness 分数列表 [0, 1]
    """
    scores = []
    for i, (question, rag_answer, gt_answer) in enumerate(
        zip(questions, rag_answers, ground_truth_answers)
    ):
        # 空回答直接给 0 分
        if not rag_answer or not rag_answer.strip():
            scores.append(0.0)
            continue

        # 空标准答案跳过（给 NaN）
        if not gt_answer or not gt_answer.strip():
            scores.append(float("nan"))
            continue

        # 截断过长文本以避免超出 token 限制
        rag_short = rag_answer[:1000] if len(rag_answer) > 1000 else rag_answer
        gt_short = gt_answer[:1000] if len(gt_answer) > 1000 else gt_answer

        prompt = (
            "你是一个评估专家。请评估以下模型回答与标准答案的语义和事实接近程度。\n\n"
            "评估标准：\n"
            "- 1.0：模型回答完整且准确地覆盖了标准答案中的所有关键事实\n"
            "- 0.8：模型回答覆盖了大部分关键事实，仅有少量遗漏或不精确\n"
            "- 0.6：模型回答覆盖了约一半的关键事实\n"
            "- 0.4：模型回答仅覆盖了少部分关键事实，或存在明显错误\n"
            "- 0.2：模型回答仅有极少事实与标准答案相关\n"
            "- 0.0：模型回答完全无关或严重错误\n\n"
            f"问题：{question}\n\n"
            f"标准答案：{gt_short}\n\n"
            f"模型回答：{rag_short}\n\n"
            "请只输出一个 0 到 1 之间的数字（保留一位小数），不要输出任何其他内容。"
        )

        try:
            response = llm.invoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
            # 从 LLM 回复中提取数字
            text = text.strip()
            # 尝试直接解析为浮点数
            score = float(text)
            # 限制在 [0, 1] 范围内
            score = max(0.0, min(1.0, score))
            scores.append(round(score, 1))
        except (ValueError, TypeError):
            # 尝试从文本中提取第一个数字
            import re as _re
            match = _re.search(r"([0-9]*\.?[0-9]+)", text)
            if match:
                try:
                    score = float(match.group(1))
                    score = max(0.0, min(1.0, score))
                    scores.append(round(score, 1))
                except ValueError:
                    logger.warning(
                        "answer_correctness 解析失败 (sample %d): '%s'", i, text
                    )
                    scores.append(float("nan"))
            else:
                logger.warning(
                    "answer_correctness 解析失败 (sample %d): '%s'", i, text
                )
                scores.append(float("nan"))
        except Exception as e:
            logger.warning("answer_correctness 计算失败 (sample %d): %s", i, e)
            scores.append(float("nan"))

    return scores


def evaluate_rag(
    golden_data: list[dict[str, Any]],
    rag_answers: list[str],
    rag_contexts: list[list[str]],
    llm: Any = None,
    embeddings: Any = None,
) -> dict[str, Any]:
    """运行混合评估：Ragas（faithfulness/context_recall）+ 自定义（answer_relevancy/context_precision/answer_correctness）。

    Ragas 内置的 AnswerRelevancy 和 ContextPrecision 依赖 instructor 结构化输出，
    glm-5.1 不兼容导致 NaN，因此用自定义实现替换。

    Answer Correctness 使用自定义 LLM 打分实现，对比模型回答与标准答案的语义+事实接近程度。

    Args:
        golden_data: golden_dataset 数据列表
        rag_answers: RAG 系统生成的回答列表
        rag_contexts: RAG 系统检索到的上下文列表
        llm: 用于评估的 LLM 实例（可选）
        embeddings: 用于评估的 Embeddings 实例（可选）

    Returns:
        包含 scores、avg_scores、per_sample、summary 的字典

    Raises:
        ValueError: golden_data 缺少 ground_truth_answer 字段时
    """
    questions = [item["question"] for item in golden_data]

    # --- 0. Fail-fast 检查：ground_truth_answer 字段完整性 ---
    missing_gt = [
        item.get("id", f"sample_{i}")
        for i, item in enumerate(golden_data)
        if "ground_truth_answer" not in item
    ]
    if missing_gt:
        raise ValueError(
            f"golden_dataset 中以下样本缺少 ground_truth_answer 字段，"
            f"无法计算 Answer Correctness: {missing_gt[:5]}"
            f"{'...' if len(missing_gt) > 5 else ''} "
            f"(共 {len(missing_gt)} 条)。请补全标准答案后重试。"
        )

    # --- 1. Ragas 评估（faithfulness + context_recall）---
    dataset = build_evaluation_dataset(golden_data, rag_answers, rag_contexts)

    eval_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "metrics": RAGAS_METRICS,
    }
    if llm is not None:
        eval_kwargs["llm"] = llm
    if embeddings is not None:
        eval_kwargs["embeddings"] = embeddings

    ragas_result = ragas_evaluate(**eval_kwargs)
    raw_scores = _convert_scores(ragas_result.scores)

    # --- 2. 自定义 answer_relevancy（embedding 余弦相似度）---
    if embeddings is not None:
        logger.info("计算自定义 answer_relevancy...")
        ar_scores = _compute_answer_relevancy(questions, rag_answers, embeddings)
        raw_scores["answer_relevancy"] = ar_scores
    else:
        logger.warning("未提供 embeddings，跳过 answer_relevancy")

    # --- 3. 自定义 context_precision（已跳过：与 L1 HitRate 度量重叠，且每条需 ~8 次 LLM 调用）---

    # --- 4. 自定义 answer_correctness（LLM 事实覆盖度打分）---
    if llm is not None:
        logger.info("计算自定义 answer_correctness...")
        gt_answers = [item["ground_truth_answer"] for item in golden_data]
        ac_scores = _compute_answer_correctness(questions, rag_answers, gt_answers, llm)
        raw_scores["answer_correctness"] = ac_scores
    else:
        logger.warning("未提供 llm，跳过 answer_correctness")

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
    # 计算各指标平均分（排除 NaN）
    avg_scores = {}
    for metric_name, scores in ragas_scores.items():
        valid = [s for s in scores if isinstance(s, (int, float)) and not (isinstance(s, float) and s != s)]
        if valid:
            avg_scores[metric_name] = round(sum(valid) / len(valid), 4)
        elif scores:
            avg_scores[metric_name] = float("nan")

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


def _normalize_chunk_id(cid: str) -> tuple[str, int] | None:
    """将各种 chunk ID 格式标准化为 (book, page) 元组。

    支持格式:
      - {book}_p{page}_c{idx}           → (book, page)
      - {book}::_root::p{page}::parent  → (book, page)
      - {book}::chapter::p{page}_s{N}::parent → (book, page)
    """
    # 格式1: {book}_p{page}_c{idx}
    m = re.match(r"^(.+?)_p(\d+)_c\d+$", cid)
    if m:
        return (m.group(1), int(m.group(2)))
    # 格式2: {book}::...p{page}...
    m = re.match(r"^(.+?)::.*p(\d+)", cid)
    if m:
        return (m.group(1), int(m.group(2)))
    return None


def _build_expected_page_ranges(item: dict) -> list[tuple[str, int, int]]:
    """从 citation_accuracy_rule 提取期望页码范围。

    复用 _parse_citation_rule() 的解析逻辑，确保多引用规则（"和"/"以及"连接）
    被完整处理，不会截断第二个及后续引用。

    OR 组内（同一 group_id）取范围最宽的条目（最小 page_start，最大 page_end），
    以反映"任一来源均可"的语义。不同组之间保留全部。

    Returns:
        [(book, start_page, end_page), ...]
    """
    rule = item.get("citation_accuracy_rule", "")
    if not rule or "无法引用" in rule or "不在" in rule:
        return []

    entries = _parse_citation_rule(rule)

    # 按 group_id 聚合，OR 组内合并为最宽范围
    groups: dict[int, list[dict]] = {}
    for entry in entries:
        gid = entry.get("group_id", 0)
        groups.setdefault(gid, []).append(entry)

    ranges = []
    for gid, group_entries in groups.items():
        if len(group_entries) == 1:
            e = group_entries[0]
            ranges.append((e["book"], e["page_start"], e["page_end"]))
        else:
            # OR 组内可能有不同 book，按 book 分别合并
            by_book: dict[str, list[dict]] = {}
            for e in group_entries:
                by_book.setdefault(e["book"], []).append(e)
            for book, book_entries in by_book.items():
                min_start = min(e["page_start"] for e in book_entries)
                max_end = max(e["page_end"] for e in book_entries)
                ranges.append((book, min_start, max_end))

    return ranges


def _is_page_in_ranges(book: str, page: int, ranges: list[tuple[str, int, int]]) -> bool:
    """检查 (book, page) 是否落在任意页码范围内。"""
    for r_book, start, end in ranges:
        if book == r_book and start <= page <= end:
            return True
    return False


def evaluate_retrieval(
    golden_data: list[dict[str, Any]],
    rag_contexts: list[list[str]],
    rag_chunk_ids: list[list[str]] | None = None,
    k: int = 5,
) -> dict[str, Any]:
    """Level 1 检索质量评估：HitRate@K、MRR、Precision@K、Recall@K、NDCG@K。

    基于 golden_data 中的 expected_sources 页码范围与实际检索结果计算检索指标。
    使用页码范围匹配（而非精确页码），因为 chunk 的 page 字段为章节起始页，
    精确页码匹配会导致命中率虚低。排除 chitchat 和无 expected_sources 的样本。

    Args:
        golden_data: golden_dataset 数据列表
        rag_contexts: RAG 系统检索到的上下文列表
        rag_chunk_ids: RAG 系统检索到的 chunk ID 列表（可选，用于精确匹配）
        k: 截断位置（默认 5）

    Returns:
        包含 hit_rate_at_k, mrr, precision_at_k, recall_at_k, ndcg_at_k, per_query 的字典
    """
    hit_count = 0
    rr_sum = 0.0
    precision_sum = 0.0
    recall_sum = 0.0
    ndcg_sum = 0.0
    per_query = []

    # 过滤掉 chitchat 和无 expected 页码范围的样本，同时缓存 ranges 避免重复解析
    eval_items: list[tuple[int, dict, list[tuple[str, int, int]]]] = []
    for i, item in enumerate(golden_data):
        category = item.get("category", "")
        if category == "chitchat":
            continue
        ranges = _build_expected_page_ranges(item)
        if not ranges:
            continue
        eval_items.append((i, item, ranges))

    total = len(eval_items)

    for i, item, expected_ranges in eval_items:

        # 使用 chunk_ids 匹配
        if rag_chunk_ids and i < len(rag_chunk_ids):
            retrieved_raw = rag_chunk_ids[i][:k]
            retrieved = [_normalize_chunk_id(cid) for cid in retrieved_raw]
        else:
            retrieved = []

        # 辅助函数：判断检索结果是否命中期望页码范围
        def _is_relevant(r: tuple[str, int] | None) -> bool:
            return r is not None and _is_page_in_ranges(r[0], r[1], expected_ranges)

        # Hit@K: 检查是否有任何检索结果落在期望页码范围内
        hit = any(_is_relevant(r) for r in retrieved[:k])
        if hit:
            hit_count += 1

        # MRR: 第一个落在期望范围内的检索结果的倒数排名
        rr = 0.0
        for rank, r in enumerate(retrieved, start=1):
            if _is_relevant(r):
                rr = 1.0 / rank
                break
        rr_sum += rr

        # Precision@K: top-K 中有多少落在期望范围内
        relevant_in_k = sum(1 for r in retrieved[:k] if _is_relevant(r))
        p_at_k = relevant_in_k / k if k > 0 else 0.0

        # Recall@K: 用期望来源数量作为分母
        num_expected = len(expected_ranges)
        r_at_k = min(1.0, relevant_in_k / num_expected) if num_expected > 0 else 0.0

        # NDCG@K: 二值相关性
        dcg = 0.0
        for rank_idx, r in enumerate(retrieved[:k]):
            if _is_relevant(r):
                dcg += 1.0 / math.log2(rank_idx + 2)
        idcg = 0.0
        ideal_count = min(num_expected, k)
        for j in range(ideal_count):
            idcg += 1.0 / math.log2(j + 2)
        ndcg_at_k = dcg / idcg if idcg > 0 else 0.0

        precision_sum += p_at_k
        recall_sum += r_at_k
        ndcg_sum += ndcg_at_k

        per_query.append({
            "id": item.get("id", f"q{i}"),
            "hit_at_k": hit,
            "rr": round(rr, 4),
            "precision_at_k": round(p_at_k, 4),
            "recall_at_k": round(r_at_k, 4),
            "ndcg_at_k": round(ndcg_at_k, 4),
        })

    hit_rate = hit_count / total if total > 0 else 0.0
    mrr = rr_sum / total if total > 0 else 0.0
    avg_precision = precision_sum / total if total > 0 else 0.0
    avg_recall = recall_sum / total if total > 0 else 0.0
    avg_ndcg = ndcg_sum / total if total > 0 else 0.0

    return {
        "hit_rate_at_5": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "precision_at_5": round(avg_precision, 4),
        "recall_at_5": round(avg_recall, 4),
        "ndcg_at_5": round(avg_ndcg, 4),
        "evaluated_samples": total,
        "skipped_chitchat_or_empty": len(golden_data) - total,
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


# ---------------------------------------------------------------------------
# Level 4: 多轮对话 / 追问检测评估
# ---------------------------------------------------------------------------


def load_followup_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    """加载 followup_dataset.json 多轮对话评估数据集。

    Args:
        dataset_path: followup_dataset.json 文件路径

    Returns:
        多轮对话测试用例列表
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"追问数据集文件不存在: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    logger.info("加载追问数据集 %s，共 %d 条", dataset_path, len(data))
    return data


def evaluate_followup(
    followup_data: list[dict[str, Any]],
    graph: Any,
) -> dict[str, Any]:
    """Level 4 多轮对话 / 追问检测评估。

    对每个测试用例：
    1. 先将 conversation 中的历史消息依次输入图，建立对话上下文
    2. 再输入 follow_up_query，检查意图分类和路由是否正确

    评估指标：
    - follow_up_detection_accuracy: 追问被正确识别为数学意图的比例
    - routing_accuracy: 追问被正确路由到 generate 的比例
    - layer1_hit_rate: Layer1 规则检测命中的比例（仅 should_bypass_llm=true 的用例）

    Args:
        followup_data: followup_dataset 数据列表
        graph: 编译后的 LangGraph 图实例

    Returns:
        包含 accuracy、per_case 详情的字典
    """
    from langchain_core.messages import AIMessage, HumanMessage

    total = len(followup_data)
    intent_correct = 0
    routing_correct = 0
    layer1_hit = 0
    layer1_eligible = 0
    per_case = []

    for case in followup_data:
        case_id = case["id"]
        conversation = case["conversation"]
        follow_up = case["follow_up_query"]
        expected_intent = case["expected_intent"]
        expected_routing = case["expected_routing"]
        should_bypass = case.get("should_bypass_llm", False)

        # 为每个用例生成唯一 thread_id
        thread_id = f"eval_followup_{case_id}"
        config = {"configurable": {"thread_id": thread_id}}

        # Step 1: 回放历史对话，建立上下文
        for i in range(0, len(conversation), 2):
            if i + 1 < len(conversation):
                user_msg = conversation[i]["content"]
                ai_msg = conversation[i + 1]["content"]

                # 输入用户消息
                state_input = {"messages": [HumanMessage(content=user_msg)]}
                try:
                    graph.invoke(state_input, config)
                except Exception as e:
                    logger.warning("回放历史失败 %s turn %d: %s", case_id, i // 2, e)

        # Step 2: 输入追问，检查结果
        follow_up_state = {"messages": [HumanMessage(content=follow_up)]}
        try:
            result = graph.invoke(follow_up_state, config)
            predicted_intent = result.get("intent")
            predicted_intent_value = predicted_intent.value if hasattr(predicted_intent, "value") else str(predicted_intent)
            answer = result.get("answer", "")

            # 判断实际路由
            if predicted_intent_value in ("math_concept", "math_reasoning", "math_image"):
                actual_routing = "generate"
            elif predicted_intent_value == "chitchat":
                actual_routing = "chitchat"
            elif predicted_intent_value in ("out_of_scope", "retrieve_failed"):
                actual_routing = "reject"
            else:
                actual_routing = "unknown"

        except Exception as e:
            logger.error("追问评估失败 %s: %s", case_id, e)
            predicted_intent_value = "error"
            actual_routing = "error"
            answer = ""

        intent_ok = predicted_intent_value == expected_intent
        routing_ok = actual_routing == expected_routing

        if intent_ok:
            intent_correct += 1
        if routing_ok:
            routing_correct += 1
        if should_bypass:
            layer1_eligible += 1

        per_case.append({
            "id": case_id,
            "category": case["category"],
            "follow_up_query": follow_up,
            "expected_intent": expected_intent,
            "predicted_intent": predicted_intent_value,
            "intent_correct": intent_ok,
            "expected_routing": expected_routing,
            "actual_routing": actual_routing,
            "routing_correct": routing_ok,
            "should_bypass_llm": should_bypass,
            "answer_preview": answer[:100] if answer else "",
        })

    return {
        "total_cases": total,
        "intent_accuracy": round(intent_correct / total, 4) if total > 0 else 0.0,
        "routing_accuracy": round(routing_correct / total, 4) if total > 0 else 0.0,
        "layer1_eligible_count": layer1_eligible,
        "per_case": per_case,
        "summary": {
            "follow_up_positive_cases": sum(1 for c in followup_data if not c["category"].startswith("negative")),
            "negative_cases": sum(1 for c in followup_data if c["category"].startswith("negative")),
        },
    }


# ---------------------------------------------------------------------------
# Level 5: 引用准确率评估
# ---------------------------------------------------------------------------


def _parse_citation_rule(rule: str) -> list[dict[str, Any]]:
    """解析 citation_accuracy_rule 字符串，提取书名和页码范围。

    支持格式：
      - "应引用必修第一册50-55页的函数定义部分"
      - "应引用必修第一册110-120页的对数函数部分和选择性必修第二册95-110页的导数应用部分"
      - "应引用必修第一册50-60页的函数部分和120-135页的数列部分"（同一册多页码范围）
      - "应引用选择性必修第三册68页的期望定义..."
      - "应引用必修第二册20-32页的距离公式部分，或选择性必修第一册14-30页的空间距离公式部分"

    "和"/"以及" 表示并列（全部要匹配），"或" 表示备选（匹配其一即可）。
    返回结果通过 _group 字段标记：同 group 内为"或"关系，不同 group 间为"和"关系。

    Returns:
        列表，每项含 book (str), page_start (int), page_end (int), _group (int)
    """
    results = []
    last_book = None
    group_id = 0

    # 先按 "或" 分割为组，每组内再按 "和"/"以及" 分割
    or_groups = re.split(r"，?或者?|，?或者说", rule)

    for group_str in or_groups:
        # 按 "和" 或 "以及" 分割多引用规则
        segments = re.split(r"和|以及", group_str)

        for seg in segments:
            # 匹配：书名 + 可选空格 + 起始页码 + "-"结束页码 + "页"
            pattern = r"(选择性必修|必修)(第[一二三四五六七八九十]+册)\s*(\d+)\s*[-–—]\s*(\d+)\s*页"
            m = re.search(pattern, seg)
            if m:
                book_prefix = m.group(1)
                book_vol = m.group(2)
                last_book = f"{book_prefix}{book_vol}"
                results.append({
                    "book": last_book,
                    "page_start": int(m.group(3)),
                    "page_end": int(m.group(4)),
                    "group_id": group_id,
                })
                continue

            # 单页码模式：书名 + 页码 + "页"
            pattern_single = r"(选择性必修|必修)(第[一二三四五六七八九十]+册)\s*(\d+)\s*页"
            m = re.search(pattern_single, seg)
            if m:
                book_prefix = m.group(1)
                book_vol = m.group(2)
                last_book = f"{book_prefix}{book_vol}"
                results.append({
                    "book": last_book,
                    "page_start": int(m.group(3)),
                    "page_end": int(m.group(3)),
                    "group_id": group_id,
                })
                continue

            # 无书名片段：继承前一个书名（如 "120-135页的数列部分"）
            if last_book:
                pattern_bare = r"(\d+)\s*[-–—]\s*(\d+)\s*页"
                m = re.search(pattern_bare, seg)
                if m:
                    results.append({
                        "book": last_book,
                        "page_start": int(m.group(1)),
                        "page_end": int(m.group(2)),
                        "group_id": group_id,
                    })
                    continue

                pattern_bare_single = r"(\d+)\s*页"
                m = re.search(pattern_bare_single, seg)
                if m:
                    results.append({
                        "book": last_book,
                        "page_start": int(m.group(1)),
                        "page_end": int(m.group(1)),
                        "group_id": group_id,
                    })
                    continue

        group_id += 1

    return results


def _check_citation_match(
    citation: dict[str, Any],
    rule_entry: dict[str, Any],
    page_tolerance: int = 10,
) -> bool:
    """检查单个 citation 是否匹配单条规则。

    比对逻辑：
      - 书名包含关系（rule 中的书名是简称，需被 citation.source_book 包含）
      - 页码是否在规则范围内（含 page_tolerance 容差）

    Args:
        citation: 系统返回的引用 {"source_book": ..., "page": ...}
        rule_entry: 解析后的规则 {"book": ..., "page_start": ..., "page_end": ...}
        page_tolerance: 页码容差（前后各放宽多少页），默认 10

    Returns:
        是否匹配
    """
    source_book = citation.get("source_book", "")
    page = citation.get("page")

    # 页码缺失则不匹配
    if page is None:
        return False

    # 书名包含关系检查
    rule_book = rule_entry["book"]
    if rule_book not in source_book:
        return False

    # 页码范围检查（含容差）
    page_start = rule_entry["page_start"] - page_tolerance
    page_end = rule_entry["page_end"] + page_tolerance
    if page_start <= page <= page_end:
        return True

    return False


def evaluate_citations(
    golden_data: list[dict[str, Any]],
    rag_citations: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """引用准确率评估：检查系统返回的 citations 是否匹配预期。

    对 golden_dataset 中有 citation_accuracy_rule 的条目逐条验证。
    缺少 citation_accuracy_rule 的条目自动跳过。

    Args:
        golden_data: golden_dataset 数据列表
        rag_citations: RAG 系统返回的 citations 列表（每条样本一个 list）

    Returns:
        包含 citation_accuracy, per_sample, summary 的字典
    """
    per_sample = []
    total_evaluated = 0
    accurate_count = 0
    missing_count = 0
    inaccurate_count = 0
    partial_match_count = 0

    for i, item in enumerate(golden_data):
        rule_str = item.get("citation_accuracy_rule")

        # 跳过无规则的条目
        if not rule_str:
            continue

        total_evaluated += 1

        # 解析规则
        rule_entries = _parse_citation_rule(rule_str)
        if not rule_entries:
            # 规则无法解析，跳过
            logger.warning("无法解析 citation_accuracy_rule: %s", rule_str)
            continue

        # 获取系统返回的 citations
        citations = rag_citations[i] if i < len(rag_citations) else []

        if not citations:
            # 系统返回空 citations → 引用缺失
            per_sample.append({
                "id": item.get("id", f"sample_{i}"),
                "question": item.get("question", ""),
                "rule": rule_str,
                "status": "missing",
                "reason": "系统返回空 citations",
                "matched_rules": [],
                "unmatched_rules": [r["book"] + f" p{r['page_start']}-{r['page_end']}" for r in rule_entries],
            })
            missing_count += 1
            continue

        # 逐条规则检查：每条规则至少需要有一个 citation 匹配
        matched_rules = []
        unmatched_rules = []

        # 提取实际引用的摘要信息用于诊断
        actual_citations_summary = [
            {"source_book": c.get("source_book", ""), "page": c.get("page")}
            for c in citations
        ]

        for rule_entry in rule_entries:
            found = False
            for cit in citations:
                if _check_citation_match(cit, rule_entry):
                    found = True
                    break

            rule_label = rule_entry["book"] + f" p{rule_entry['page_start']}-{rule_entry['page_end']}"
            if found:
                matched_rules.append(rule_label)
            else:
                unmatched_rules.append(rule_label)

        # 按 group 判定：同 group 内为"或"关系（任一命中即可），不同 group 间为"和"关系
        group_ids = sorted(set(r.get("group_id", 0) for r in rule_entries))
        group_passed = {}
        for gid in group_ids:
            group_rules = [r for r in rule_entries if r.get("group_id", 0) == gid]
            group_hit = any(
                r["book"] + f" p{r['page_start']}-{r['page_end']}" in matched_rules
                for r in group_rules
            )
            group_passed[gid] = group_hit

        all_groups_passed = all(group_passed.values())

        if all_groups_passed:
            status, reason = "accurate", "所有引用规则均已匹配"
            accurate_count += 1
        elif matched_rules:
            status = "partial_match"
            reason = f"部分匹配: 命中 {', '.join(matched_rules)}, 未命中 {', '.join(unmatched_rules)}"
            partial_match_count += 1
        else:
            status = "inaccurate"
            reason = f"未匹配规则: {', '.join(unmatched_rules)}"
            inaccurate_count += 1

        per_sample.append({
            "id": item.get("id", f"sample_{i}"),
            "question": item.get("question", ""),
            "rule": rule_str,
            "status": status,
            "reason": reason,
            "matched_rules": matched_rules,
            "unmatched_rules": unmatched_rules if status != "accurate" else [],
            "actual_citations": actual_citations_summary,
        })

    accuracy = accurate_count / total_evaluated if total_evaluated > 0 else 0.0

    return {
        "citation_accuracy": round(accuracy, 4),
        "total_evaluated": total_evaluated,
        "accurate_count": accurate_count,
        "partial_match_count": partial_match_count,
        "inaccurate_count": inaccurate_count,
        "missing_count": missing_count,
        "skipped_count": len(golden_data) - total_evaluated,
        "per_sample": per_sample,
    }
