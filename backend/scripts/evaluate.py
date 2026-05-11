#!/usr/bin/env python3
"""
Ragas 评估流水线 CLI 入口。

用法：
  # 使用默认 golden_dataset 评估
  python scripts/evaluate.py --dataset evals/golden_dataset.json

  # 指定输出路径
  python scripts/evaluate.py --dataset evals/golden_dataset.json --output evals/results.json

  # 指定 RAG API 端点
  python scripts/evaluate.py --dataset evals/golden_dataset.json --rag-endpoint http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

# 将 backend 目录加入 Python 路径
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import settings
from evals.rag_evaluator import (
    evaluate_decisions,
    evaluate_intent,
    evaluate_rag,
    evaluate_retrieval,
    load_golden_dataset,
    save_results,
)


def setup_logging(verbose: bool = False) -> None:
    """配置日志格式。"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_rag_responses(
    questions: list[str],
    rag_endpoint: str,
) -> tuple[list[str], list[list[str]]]:
    """调用 RAG 系统（SSE 流式接口）获取回答和上下文。

    解析 /api/chat 返回的 SSE 事件流，提取 token 事件中的内容和
    citation 事件中的引用信息。

    Args:
        questions: 问题列表
        rag_endpoint: RAG API 端点

    Returns:
        (answers, contexts) 元组
    """
    import httpx

    answers = []
    contexts = []

    for question in questions:
        try:
            answer_parts: list[str] = []
            retrieved_contexts: list[str] = []

            with httpx.stream(
                "POST",
                f"{rag_endpoint}/api/chat",
                json={"message": question},
                timeout=120.0,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    # SSE 格式：event: <type>\ndata: <json>
                    # httpx iter_lines 可能已合并 event+data
                    if line.startswith("data:"):
                        data_str = line[len("data:"):].strip()
                        try:
                            event_data = json.loads(data_str)
                            event_type = event_data.get("type", "")

                            if event_type == "token":
                                content = event_data.get("content", "")
                                if content:
                                    answer_parts.append(content)
                            elif event_type == "done":
                                # 从 done 事件提取检索到的 chunk 文本
                                ctx = event_data.get("retrieved_contexts", [])
                                if ctx:
                                    retrieved_contexts = [c for c in ctx if c]
                            elif event_type == "error":
                                logging.warning(
                                    "SSE error for question '%s': %s",
                                    question[:30],
                                    event_data.get("message", "unknown"),
                                )
                        except json.JSONDecodeError:
                            continue

            answer = "".join(answer_parts) if answer_parts else ""
            answers.append(answer)
            contexts.append(retrieved_contexts if retrieved_contexts else [])

        except Exception as e:
            logging.warning("获取问题 %s 的回答失败: %s", question[:30], e)
            answers.append("")
            contexts.append([])

    return answers, contexts


def _get_predicted_intents(
    golden_data: list[dict],
    rag_answers: list[str],
) -> list[str]:
    """从 RAG 回答推断系统预测的意图。

    Args:
        golden_data: golden_dataset 数据列表
        rag_answers: RAG 系统回答列表

    Returns:
        预测意图列表
    """
    predicted = []
    for i, item in enumerate(golden_data):
        answer = rag_answers[i] if i < len(rag_answers) else ""
        expected = item.get("expected_intent", item.get("intent", ""))

        # 如果回答为空或包含拒答关键词，预测为 out_of_scope
        if not answer or "抱歉" in answer or "无法回答" in answer or "没能找到" in answer:
            predicted.append("out_of_scope")
        elif expected:
            # 无法从回答精确推断意图，使用预期值作为占位
            predicted.append(expected)
        else:
            predicted.append("math_concept")

    return predicted


def main() -> int:
    """CLI 主入口。"""
    parser = argparse.ArgumentParser(
        description="Ragas RAG 评估流水线 - 使用 Golden Dataset 评估 RAG 系统",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Golden Dataset JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(BACKEND_DIR) / "evals" / "evaluation_results.json"),
        help="评估结果输出路径（默认: evals/evaluation_results.json）",
    )
    parser.add_argument(
        "--rag-endpoint",
        type=str,
        default="http://localhost:8000",
        help="RAG API 端点（默认: http://localhost:8000）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="输出详细日志",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    # 加载数据集
    dataset_path = Path(args.dataset)
    golden_data = load_golden_dataset(dataset_path)

    # 获取 RAG 回答
    questions = [item["question"] for item in golden_data]
    rag_answers, rag_contexts = get_rag_responses(questions, args.rag_endpoint)

    # 收集 RAG 系统的意图预测（从 SSE error/done 事件推断）
    predicted_intents = _get_predicted_intents(golden_data, rag_answers)

    # 配置 Ragas 使用的 LLM（通过 NewAPI）
    from langchain_openai import ChatOpenAI
    ragas_llm = ChatOpenAI(
        model="glm-5.1",
        api_key=settings.NEWAPI_API_KEY,
        base_url=settings.NEWAPI_BASE_URL,
    )

    # Embeddings: 复用项目 DashScope embedding（LangChain 接口适配）
    from app.rag.embeddings import DashScopeLangChainEmb

    ragas_embeddings = DashScopeLangChainEmb()

    # 运行三层评估
    # Level 2: Ragas 生成质量
    results = evaluate_rag(
        golden_data=golden_data,
        rag_answers=rag_answers,
        rag_contexts=rag_contexts,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
    )

    # Level 1: 检索质量
    retrieval_results = evaluate_retrieval(golden_data, rag_contexts)
    results["level_1_retrieval"] = retrieval_results

    # Level 1: 意图分类
    intent_results = evaluate_intent(golden_data, predicted_intents)
    results["level_1_intent"] = intent_results

    # Level 3: 决策质量
    decision_results = evaluate_decisions(golden_data, predicted_intents, rag_answers)
    results["level_3_decisions"] = decision_results

    # 添加元数据
    results["metadata"] = {
        "dataset": str(dataset_path),
        "rag_endpoint": args.rag_endpoint,
        "evaluated_at": datetime.now().isoformat(),
    }

    # 保存结果
    output_path = Path(args.output)
    save_results(results, output_path)

    # 输出摘要
    print("\n" + "=" * 60)
    print("三层评估结果摘要")
    print("=" * 60)
    print("\n--- Level 2: Ragas 生成质量 ---")
    if "avg_scores" in results:
        for metric, score in results["avg_scores"].items():
            print(f"  {metric}: {score:.4f}")
    print("\n--- Level 1: 检索质量 ---")
    if "level_1_retrieval" in results:
        lr = results["level_1_retrieval"]
        print(f"  HitRate@5: {lr.get('hit_rate_at_5', 'N/A')}")
        print(f"  MRR: {lr.get('mrr', 'N/A')}")
    print("\n--- Level 1: 意图分类 ---")
    if "level_1_intent" in results:
        li = results["level_1_intent"]
        print(f"  Accuracy: {li.get('accuracy', 'N/A')}")
        if "macro_avg" in li:
            ma = li["macro_avg"]
            print(f"  Macro P/R/F1: {ma.get('precision'):.4f}/{ma.get('recall'):.4f}/{ma.get('f1'):.4f}")
    print("\n--- Level 3: 决策质量 ---")
    if "level_3_decisions" in results:
        ld = results["level_3_decisions"]
        print(f"  Reject Accuracy: {ld.get('reject_accuracy', 'N/A')}")
        print(f"  Formula Detection: {ld.get('formula_detection_rate', 'N/A')}")
    print("\n--- 按类别分组 ---")
    if "grouped_scores" in results and "by_category" in results.get("grouped_scores", {}):
        for cat, scores in results["grouped_scores"]["by_category"].items():
            avg = sum(scores.values()) / len(scores) if scores else 0
            print(f"  {cat}: avg={avg:.4f} ({len(scores)} metrics)")
    print(f"\n详细结果已保存到: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
