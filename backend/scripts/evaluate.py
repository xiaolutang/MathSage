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
            citations: list[str] = []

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
                            elif event_type == "citation":
                                event_citations = event_data.get("citations", [])
                                for cit in event_citations:
                                    if isinstance(cit, dict):
                                        source = cit.get("source", cit.get("book", ""))
                                        page = cit.get("page", "")
                                        citations.append(f"{source} p.{page}" if page else str(source))
                                    else:
                                        citations.append(str(cit))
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
            contexts.append(citations)

        except Exception as e:
            logging.warning("获取问题 %s 的回答失败: %s", question[:30], e)
            answers.append("")
            contexts.append([])

    return answers, contexts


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

    # 延迟导入避免循环依赖
    from evals.rag_evaluator import evaluate_rag

    # 运行评估
    results = evaluate_rag(
        golden_data=golden_data,
        rag_answers=rag_answers,
        rag_contexts=rag_contexts,
    )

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
    print("评估结果摘要")
    print("=" * 60)
    if "avg_scores" in results:
        for metric, score in results["avg_scores"].items():
            print(f"  {metric}: {score:.4f}")
    print(f"\n详细结果已保存到: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
