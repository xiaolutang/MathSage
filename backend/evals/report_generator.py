"""
B030 - 评估报告生成器。

基于 Ragas 评估结果生成可读的 Markdown 评估报告，
包含各指标得分、分组统计、异常分析和改进建议。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 分数等级阈值
GOOD_THRESHOLD = 0.80
MEDIUM_THRESHOLD = 0.60

# 指标中文名称映射
METRIC_NAMES_ZH = {
    "answer_relevancy": "答案相关性",
    "faithfulness": "忠实度",
    "context_precision": "上下文精度",
}

# 指标描述
METRIC_DESCRIPTIONS = {
    "answer_relevancy": "衡量生成的答案与用户问题的相关程度",
    "faithfulness": "衡量生成的答案是否忠实于检索到的上下文（幻觉检测）",
    "context_precision": "衡量检索到的上下文的精确度和相关性",
}

# 意图中文名称
INTENT_NAMES_ZH = {
    "math_concept": "数学概念",
    "math_reasoning": "数学推理",
    "math_image": "数学图像",
}

# 难度中文名称
DIFFICULTY_NAMES_ZH = {
    "easy": "简单",
    "medium": "中等",
    "hard": "困难",
}

METRIC_KEYS = ["answer_relevancy", "faithfulness", "context_precision"]


def get_score_level(score: float) -> str:
    """根据分数返回等级。

    Args:
        score: 0~1 之间的分数

    Returns:
        "good" / "medium" / "low"
    """
    if score >= GOOD_THRESHOLD:
        return "good"
    elif score >= MEDIUM_THRESHOLD:
        return "medium"
    else:
        return "low"


def get_suggestions(avg_scores: dict[str, float]) -> list[str]:
    """根据平均分生成改进建议。

    Args:
        avg_scores: 各指标的平均分数

    Returns:
        改进建议列表
    """
    suggestions = []

    ar = avg_scores.get("answer_relevancy", 1.0)
    fa = avg_scores.get("faithfulness", 1.0)
    cp = avg_scores.get("context_precision", 1.0)

    if ar < GOOD_THRESHOLD:
        suggestions.append(
            f"[答案相关性] 得分 {ar:.2f} 偏低。建议优化生成提示词（prompt），"
            "确保回答紧扣问题核心，避免无关内容。"
        )

    if fa < GOOD_THRESHOLD:
        suggestions.append(
            f"[忠实度] 得分 {fa:.2f} 偏低。系统可能存在幻觉问题，"
            "建议加强答案对检索上下文的引用，减少无依据的推断。"
        )

    if cp < GOOD_THRESHOLD:
        suggestions.append(
            f"[上下文精度] 得分 {cp:.2f} 偏低。建议优化检索策略，"
            "包括改进 Embedding 模型、调整 chunk 大小或引入重排序（reranker）。"
        )

    if ar >= GOOD_THRESHOLD and fa >= GOOD_THRESHOLD and cp >= GOOD_THRESHOLD:
        suggestions.append(
            "各指标均表现良好。建议持续监控，定期使用更新后的 golden dataset 进行回归评估。"
        )

    return suggestions


def _find_anomalies(per_sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """找出存在低分指标的样本。

    Args:
        per_sample: 每条样本的得分列表

    Returns:
        异常样本列表
    """
    anomalies = []

    for sample in per_sample:
        low_metrics = []
        for metric in METRIC_KEYS:
            score = sample.get(metric, 1.0)
            if score < MEDIUM_THRESHOLD:
                low_metrics.append((metric, score))

        if low_metrics:
            anomalies.append({
                "id": sample.get("id", "unknown"),
                "question": sample.get("question", ""),
                "intent": sample.get("intent", ""),
                "difficulty": sample.get("difficulty", ""),
                "low_metrics": low_metrics,
            })

    return anomalies


def _find_top_failures(per_sample: list[dict[str, Any]], top_n: int = 10) -> list[dict[str, Any]]:
    """找出综合得分最低的 Top N 样本。

    Args:
        per_sample: 每条样本的得分列表
        top_n: 返回的样本数量

    Returns:
        得分最低的样本列表
    """
    scored_samples = []
    for sample in per_sample:
        scores = [sample.get(m, 0.0) for m in METRIC_KEYS]
        avg = sum(scores) / len(scores) if scores else 0.0
        scored_samples.append((avg, sample))

    scored_samples.sort(key=lambda x: x[0])
    return [
        {
            "rank": i + 1,
            "id": s.get("id", "unknown"),
            "question": s.get("question", ""),
            "intent": s.get("intent", ""),
            "difficulty": s.get("difficulty", ""),
            "avg_score": round(avg, 4),
            "scores": {m: s.get(m, 0.0) for m in METRIC_KEYS},
        }
        for i, (avg, s) in enumerate(scored_samples[:top_n])
    ]


def generate_report(results: dict[str, Any]) -> str:
    """生成 Markdown 格式的评估报告。

    Args:
        results: evaluate_rag() 返回的评估结果

    Returns:
        Markdown 格式的报告字符串
    """
    avg_scores = results.get("avg_scores", {})
    per_sample = results.get("per_sample", [])
    metadata = results.get("metadata", {})
    summary = results.get("summary", {})
    grouped_scores = results.get("grouped_scores", {})

    lines: list[str] = []

    # 标题
    lines.append("# RAG 评估报告")
    lines.append("")

    # 元信息
    evaluated_at = metadata.get("evaluated_at", "N/A")
    dataset_name = metadata.get("dataset", "N/A")
    total_samples = summary.get("total_samples", len(per_sample))

    lines.append(f"- **评估时间**: {evaluated_at}")
    lines.append(f"- **数据集**: {dataset_name}")
    lines.append(f"- **样本数量**: {total_samples}")
    lines.append("")

    # 总体得分
    lines.append("## 总体得分")
    lines.append("")
    lines.append("| 指标 | 平均分 | 等级 |")
    lines.append("|------|--------|------|")
    for metric_name in METRIC_KEYS:
        score = avg_scores.get(metric_name, 0.0)
        level = get_score_level(score)
        level_display = {"good": "优良", "medium": "中等", "low": "较差"}[level]
        zh_name = METRIC_NAMES_ZH.get(metric_name, metric_name)
        lines.append(f"| {zh_name} ({metric_name}) | {score:.4f} | {level_display} |")
    lines.append("")

    # 各指标详情
    lines.append("## 各指标详情")
    lines.append("")
    for metric_name in METRIC_KEYS:
        zh_name = METRIC_NAMES_ZH.get(metric_name, metric_name)
        desc = METRIC_DESCRIPTIONS.get(metric_name, "")
        avg = avg_scores.get(metric_name, 0.0)

        lines.append(f"### {zh_name} ({metric_name})")
        lines.append("")
        lines.append(f"- **说明**: {desc}")
        lines.append(f"- **平均分**: {avg:.4f}")
        lines.append("")

        # 每条样本的得分
        scores = results.get("scores", {}).get(metric_name, [])
        if scores:
            min_score = min(scores) if scores else 0.0
            max_score = max(scores) if scores else 0.0
            lines.append(f"- **最低分**: {min_score:.4f}")
            lines.append(f"- **最高分**: {max_score:.4f}")
            lines.append("")

    # 按 intent 分组统计
    by_intent = grouped_scores.get("by_intent", {})
    if by_intent:
        lines.append("## 按意图分组统计")
        lines.append("")
        lines.append("| 意图 | 样本数 | 答案相关性 | 忠实度 | 上下文精度 |")
        lines.append("|------|--------|------------|--------|------------|")
        for intent_name, metrics in by_intent.items():
            zh_intent = INTENT_NAMES_ZH.get(intent_name, intent_name)
            count = sum(1 for s in per_sample if s.get("intent") == intent_name)
            ar = metrics.get("answer_relevancy", 0.0)
            fa = metrics.get("faithfulness", 0.0)
            cp = metrics.get("context_precision", 0.0)
            lines.append(f"| {zh_intent} | {count} | {ar:.4f} | {fa:.4f} | {cp:.4f} |")
        lines.append("")

    # 按 difficulty 分组统计
    by_difficulty = grouped_scores.get("by_difficulty", {})
    if by_difficulty:
        lines.append("## 按难度分组统计")
        lines.append("")
        lines.append("| 难度 | 样本数 | 答案相关性 | 忠实度 | 上下文精度 |")
        lines.append("|------|--------|------------|--------|------------|")
        for diff_name, metrics in by_difficulty.items():
            zh_diff = DIFFICULTY_NAMES_ZH.get(diff_name, diff_name)
            count = sum(1 for s in per_sample if s.get("difficulty") == diff_name)
            ar = metrics.get("answer_relevancy", 0.0)
            fa = metrics.get("faithfulness", 0.0)
            cp = metrics.get("context_precision", 0.0)
            lines.append(f"| {zh_diff} | {count} | {ar:.4f} | {fa:.4f} | {cp:.4f} |")
        lines.append("")

    # Top 10 失败样本
    lines.append("## Top 10 失败样本")
    lines.append("")
    top_failures = _find_top_failures(per_sample, top_n=10)
    if top_failures:
        lines.append("| 排名 | ID | 问题 | 意图 | 难度 | 平均分 | AR | FA | CP |")
        lines.append("|------|-----|------|------|------|--------|-----|-----|-----|")
        for f in top_failures:
            zh_intent = INTENT_NAMES_ZH.get(f["intent"], f["intent"])
            zh_diff = DIFFICULTY_NAMES_ZH.get(f["difficulty"], f["difficulty"])
            q = f["question"][:20] + "..." if len(f["question"]) > 20 else f["question"]
            lines.append(
                f"| {f['rank']} | {f['id']} | {q} | {zh_intent} | {zh_diff} | "
                f"{f['avg_score']:.4f} | {f['scores'].get('answer_relevancy', 0):.2f} | "
                f"{f['scores'].get('faithfulness', 0):.2f} | {f['scores'].get('context_precision', 0):.2f} |"
            )
        lines.append("")

    # 异常问题列表
    lines.append("## 异常问题列表")
    lines.append("")

    anomalies = _find_anomalies(per_sample)
    if anomalies:
        lines.append(f"共发现 {len(anomalies)} 个异常样本（指标得分低于 {MEDIUM_THRESHOLD}）：")
        lines.append("")
        for i, anomaly in enumerate(anomalies, 1):
            intent_zh = INTENT_NAMES_ZH.get(anomaly.get("intent", ""), anomaly.get("intent", ""))
            diff_zh = DIFFICULTY_NAMES_ZH.get(anomaly.get("difficulty", ""), anomaly.get("difficulty", ""))
            lines.append(f"### {i}. [{anomaly['id']}] {anomaly['question']}")
            lines.append("")
            lines.append(f"- 意图: {intent_zh}")
            lines.append(f"- 难度: {diff_zh}")
            for metric, score in anomaly["low_metrics"]:
                zh_name = METRIC_NAMES_ZH.get(metric, metric)
                lines.append(f"- {zh_name}: {score:.4f} (异常)")
            lines.append("")
    else:
        lines.append(f"未发现异常样本（所有指标得分均高于 {MEDIUM_THRESHOLD}）。")
        lines.append("")

    # 改进建议
    lines.append("## 改进建议")
    lines.append("")
    suggestions = get_suggestions(avg_scores)
    for i, suggestion in enumerate(suggestions, 1):
        lines.append(f"{i}. {suggestion}")
    lines.append("")

    return "\n".join(lines)


def save_report(report: str, output_path: Path) -> None:
    """将报告保存到文件。

    Args:
        report: Markdown 报告内容
        output_path: 输出文件路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info("评估报告已保存到 %s", output_path)
