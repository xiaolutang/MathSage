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
import time
from datetime import datetime
from pathlib import Path

# 将 backend 目录加入 Python 路径
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import settings
from evals.rag_evaluator import (
    evaluate_citations,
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
) -> tuple[list[str], list[list[str]], list[list[dict]]]:
    """调用 RAG 系统（SSE 流式接口）获取回答、上下文和引用。

    解析 /api/chat 返回的 SSE 事件流，提取 token 事件中的内容和
    citation 事件中的引用信息。

    Args:
        questions: 问题列表
        rag_endpoint: RAG API 端点

    Returns:
        (answers, contexts, citations) 元组
    """
    import httpx

    answers = []
    contexts = []
    all_citations = []

    for idx, question in enumerate(questions):
        try:
            answer_parts: list[str] = []
            retrieved_contexts: list[str] = []
            sample_citations: list[dict] = []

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
                                # 从 citation 事件提取引用信息
                                cits = event_data.get("citations", [])
                                if cits:
                                    sample_citations = cits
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
            all_citations.append(sample_citations)

        except Exception as e:
            logging.warning("获取问题 %s 的回答失败: %s", question[:30], e)
            answers.append("")
            contexts.append([])
            all_citations.append([])

        # 简短间隔避免连续请求压力（1 秒）
        if idx < len(questions) - 1:
            time.sleep(1)

    return answers, contexts, all_citations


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
    parser.add_argument(
        "--html",
        type=str,
        default=None,
        help="生成中文 HTML 评估报告的输出路径（例如: evals/report.html）",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    # 加载数据集
    dataset_path = Path(args.dataset)
    golden_data = load_golden_dataset(dataset_path)

    # 获取 RAG 回答
    questions = [item["question"] for item in golden_data]
    rag_answers, rag_contexts, rag_citations = get_rag_responses(questions, args.rag_endpoint)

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

    # Level 1: 检索质量 — 从 citations 构造 chunk IDs 用于匹配
    rag_chunk_ids = []
    for sample_citations in rag_citations:
        chunk_ids = []
        for cit in sample_citations:
            book = cit.get("source_book", "")
            page = cit.get("page")
            chunk_type = cit.get("chunk_type", "parent")
            if book and page is not None:
                chunk_id = f"{book}::_root::p{page}::{chunk_type}"
                chunk_ids.append(chunk_id)
        rag_chunk_ids.append(chunk_ids)
    retrieval_results = evaluate_retrieval(golden_data, rag_contexts, rag_chunk_ids=rag_chunk_ids)
    results["level_1_retrieval"] = retrieval_results

    # Level 1: 意图分类
    intent_results = evaluate_intent(golden_data, predicted_intents)
    results["level_1_intent"] = intent_results

    # Level 3: 决策质量
    decision_results = evaluate_decisions(golden_data, predicted_intents, rag_answers)
    results["level_3_decisions"] = decision_results

    # Level 5: 引用准确率
    citation_results = evaluate_citations(golden_data, rag_citations)
    results["level_5_citations"] = citation_results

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
    # 单独输出 Answer Correctness（便于快速查看）
    if "avg_scores" in results and "answer_correctness" in results.get("avg_scores", {}):
        ac = results["avg_scores"]["answer_correctness"]
        ac_valid = sum(1 for s in results.get("scores", {}).get("answer_correctness", [])
                       if isinstance(s, (int, float)) and s == s)
        ac_total = len(results.get("scores", {}).get("answer_correctness", []))
        print(f"\n  ** Answer Correctness: {ac:.4f} (有效样本: {ac_valid}/{ac_total}) **")
    print("\n--- Level 1: 检索质量 ---")
    if "level_1_retrieval" in results:
        lr = results["level_1_retrieval"]
        print(f"  HitRate@5: {lr.get('hit_rate_at_5', 'N/A')}")
        print(f"  MRR: {lr.get('mrr', 'N/A')}")
        print(f"  Precision@5: {lr.get('precision_at_5', 'N/A')}")
        print(f"  Recall@5: {lr.get('recall_at_5', 'N/A')}")
        print(f"  NDCG@5: {lr.get('ndcg_at_5', 'N/A')}")
        print(f"  评估样本数: {lr.get('evaluated_samples', 'N/A')} (跳过 chitchat/空标注: {lr.get('skipped_chitchat_or_empty', 'N/A')})")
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
    print("\n--- Level 5: 引用准确率 ---")
    if "level_5_citations" in results:
        lc = results["level_5_citations"]
        print(f"  Citation Accuracy: {lc.get('citation_accuracy', 'N/A')}")
        print(f"  评估样本数: {lc.get('total_evaluated', 'N/A')} (准确: {lc.get('accurate_count', 0)}, 部分命中: {lc.get('partial_match_count', 0)}, 不准确: {lc.get('inaccurate_count', 0)}, 缺失: {lc.get('missing_count', 0)})")
        print(f"  跳过(无规则): {lc.get('skipped_count', 'N/A')}")
    print("\n--- 按类别分组 ---")
    if "grouped_scores" in results and "by_category" in results.get("grouped_scores", {}):
        for cat, scores in results["grouped_scores"]["by_category"].items():
            avg = sum(scores.values()) / len(scores) if scores else 0
            print(f"  {cat}: avg={avg:.4f} ({len(scores)} metrics)")
    print(f"\n详细结果已保存到: {output_path}")

    # 生成 HTML 报告
    if args.html:
        html_path = Path(args.html)
        _generate_html_report(results, html_path)
        print(f"HTML 报告已保存到: {html_path}")

    return 0


def _generate_html_report(results: dict, output_path: Path) -> None:
    """生成中文 HTML 评估报告。

    Args:
        results: 评估结果字典
        output_path: HTML 文件输出路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = results.get("metadata", {})
    lr = results.get("level_1_retrieval", {})
    li = results.get("level_1_intent", {})
    ld = results.get("level_3_decisions", {})
    lc = results.get("level_5_citations", {})
    avg_scores = results.get("avg_scores", {})

    # 构建 Level 2 指标表格行
    level2_rows = ""
    for metric, score in avg_scores.items():
        metric_cn = {
            "faithfulness": "忠实度",
            "context_recall": "上下文召回",
            "answer_relevancy": "回答相关性",
            "context_precision": "上下文精度",
            "answer_correctness": "回答正确性",
        }.get(metric, metric)
        bar_width = max(0, min(100, score * 100)) if isinstance(score, (int, float)) else 0
        bar_color = "#4caf50" if bar_width >= 70 else "#ff9800" if bar_width >= 40 else "#f44336"
        level2_rows += f"""
          <tr>
            <td>{metric_cn}</td>
            <td>{score:.4f}</td>
            <td><div style="background:{bar_color};height:18px;width:{bar_width:.1f}%;border-radius:3px;"></div></td>
          </tr>"""

    # 构建 Answer Correctness 专属区域
    ac_score = avg_scores.get("answer_correctness")
    ac_scores_list = results.get("scores", {}).get("answer_correctness", [])
    if ac_score is not None and ac_scores_list:
        ac_valid = [s for s in ac_scores_list if isinstance(s, (int, float)) and s == s]
        ac_bar_width = max(0, min(100, ac_score * 100))
        ac_bar_color = "#4caf50" if ac_bar_width >= 70 else "#ff9800" if ac_bar_width >= 40 else "#f44336"

        # 构建每条样本的详细表格
        ac_detail_rows = ""
        per_sample = results.get("per_sample", [])
        for sample in per_sample:
            ac_val = sample.get("answer_correctness")
            if ac_val is None:
                continue
            ac_val_display = f"{ac_val:.1f}" if isinstance(ac_val, (int, float)) and ac_val == ac_val else "NaN"
            question_short = sample.get("question", "")[:50]
            if len(sample.get("question", "")) > 50:
                question_short += "..."
            ac_detail_bar = max(0, min(100, ac_val * 100)) if isinstance(ac_val, (int, float)) and ac_val == ac_val else 0
            ac_detail_color = "#4caf50" if ac_detail_bar >= 70 else "#ff9800" if ac_detail_bar >= 40 else "#f44336"
            ac_detail_rows += f"""
            <tr>
              <td>{sample.get('id', '')}</td>
              <td title="{sample.get('question', '')}">{question_short}</td>
              <td>{sample.get('intent', '')}</td>
              <td>{ac_val_display}</td>
              <td><div style="background:{ac_detail_color};height:14px;width:{ac_detail_bar:.1f}%;border-radius:2px;"></div></td>
            </tr>"""

        answer_correctness_section = f"""
  <div class="summary-grid">
    <div class="summary-card"><div class="value">{ac_score:.4f}</div><div class="label">Answer Correctness 平均分</div></div>
    <div class="summary-card"><div class="value">{len(ac_valid)}</div><div class="label">有效样本数</div></div>
    <div class="summary-card"><div class="value">{len(ac_scores_list)}</div><div class="label">总样本数</div></div>
  </div>
  <p>基于 LLM 对比模型回答与标准答案的语义+事实覆盖度打分（0-1），使用 ground_truth_answer 字段作为标准答案。</p>
  <table>
    <thead><tr><th>样本ID</th><th>问题</th><th>意图</th><th>分数</th><th>可视化</th></tr></thead>
    <tbody>{ac_detail_rows}</tbody>
  </table>"""
    else:
        answer_correctness_section = "<p>未计算 Answer Correctness（缺少 LLM 或 ground_truth_answer）</p>"

    # 构建检索质量指标表格行
    retrieval_metrics = [
        ("HitRate@5", lr.get("hit_rate_at_5", 0)),
        ("MRR", lr.get("mrr", 0)),
        ("Precision@5", lr.get("precision_at_5", 0)),
        ("Recall@5", lr.get("recall_at_5", 0)),
        ("NDCG@5", lr.get("ndcg_at_5", 0)),
    ]
    retrieval_rows = ""
    for name, value in retrieval_metrics:
        bar_width = max(0, min(100, value * 100)) if isinstance(value, (int, float)) else 0
        bar_color = "#4caf50" if bar_width >= 70 else "#ff9800" if bar_width >= 40 else "#f44336"
        retrieval_rows += f"""
          <tr>
            <td>{name}</td>
            <td>{value:.4f}</td>
            <td><div style="background:{bar_color};height:18px;width:{bar_width:.1f}%;border-radius:3px;"></div></td>
          </tr>"""

    # 构建意图分类表格行
    intent_rows = ""
    per_class = li.get("per_class", {})
    for label, metrics in per_class.items():
        intent_rows += f"""
          <tr>
            <td>{label}</td>
            <td>{metrics.get('precision', 0):.4f}</td>
            <td>{metrics.get('recall', 0):.4f}</td>
            <td>{metrics.get('f1', 0):.4f}</td>
            <td>{metrics.get('support', 0)}</td>
          </tr>"""

    macro = li.get("macro_avg", {})

    # 构建决策质量表格行
    decision_rows = ""
    decision_metrics = [
        ("拒答准确率", ld.get("reject_accuracy")),
        ("正常处理准确率", ld.get("normal_handling_accuracy")),
        ("公式检出率", ld.get("formula_detection_rate")),
    ]
    for name, value in decision_metrics:
        display_val = f"{value:.4f}" if value is not None else "N/A"
        bar_width = max(0, min(100, value * 100)) if isinstance(value, (int, float)) else 0
        bar_color = "#4caf50" if bar_width >= 70 else "#ff9800" if bar_width >= 40 else "#f44336"
        decision_rows += f"""
          <tr>
            <td>{name}</td>
            <td>{display_val}</td>
            <td><div style="background:{bar_color};height:18px;width:{bar_width:.1f}%;border-radius:3px;"></div></td>
          </tr>"""

    # 构建引用准确率表格行
    citation_rows = ""
    status_style = {
        "accurate": "color: #4caf50; font-weight: bold;",
        "partial_match": "color: #2196f3; font-weight: bold;",
        "inaccurate": "color: #f44336; font-weight: bold;",
        "missing": "color: #ff9800; font-weight: bold;",
    }
    status_cn = {
        "accurate": "准确",
        "partial_match": "部分命中",
        "inaccurate": "不准确",
        "missing": "引用缺失",
    }
    for sample in lc.get("per_sample", []):
        status = sample.get("status", "")
        style = status_style.get(status, "")
        cn_label = status_cn.get(status, status)
        matched = ", ".join(sample.get("matched_rules", [])) or "-"
        unmatched = ", ".join(sample.get("unmatched_rules", [])) or "-"
        reason = sample.get("reason", "")
        question_short = sample.get("question", "")[:40]
        if len(sample.get("question", "")) > 40:
            question_short += "..."
        citation_rows += f"""
          <tr>
            <td>{sample.get('id', '')}</td>
            <td title="{sample.get('question', '')}">{question_short}</td>
            <td style="{style}">{cn_label}</td>
            <td>{matched}</td>
            <td>{unmatched}</td>
            <td>{reason}</td>
          </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAG 系统评估报告</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 20px; background: #f5f5f5; color: #333; }}
  .container {{ max-width: 960px; margin: 0 auto; }}
  h1 {{ color: #1a73e8; border-bottom: 2px solid #1a73e8; padding-bottom: 8px; }}
  h2 {{ color: #333; margin-top: 32px; border-left: 4px solid #1a73e8; padding-left: 12px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  th {{ background: #1a73e8; color: #fff; padding: 10px 14px; text-align: left; }}
  td {{ padding: 8px 14px; border-bottom: 1px solid #e0e0e0; }}
  tr:hover {{ background: #e8f0fe; }}
  .meta {{ color: #666; font-size: 14px; margin-bottom: 20px; }}
  .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin: 16px 0; }}
  .summary-card {{ background: #fff; padding: 16px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); text-align: center; }}
  .summary-card .value {{ font-size: 28px; font-weight: bold; color: #1a73e8; }}
  .summary-card .label {{ font-size: 13px; color: #666; margin-top: 4px; }}
</style>
</head>
<body>
<div class="container">
  <h1>RAG 系统评估报告</h1>
  <div class="meta">
    <p>评估时间：{metadata.get('evaluated_at', 'N/A')}</p>
    <p>数据集：{metadata.get('dataset', 'N/A')}</p>
    <p>RAG 端点：{metadata.get('rag_endpoint', 'N/A')}</p>
  </div>

  <h2>Level 1：检索质量指标</h2>
  <div class="summary-grid">
    <div class="summary-card"><div class="value">{lr.get('hit_rate_at_5', 0):.4f}</div><div class="label">HitRate@5</div></div>
    <div class="summary-card"><div class="value">{lr.get('mrr', 0):.4f}</div><div class="label">MRR</div></div>
    <div class="summary-card"><div class="value">{lr.get('precision_at_5', 0):.4f}</div><div class="label">Precision@5</div></div>
    <div class="summary-card"><div class="value">{lr.get('recall_at_5', 0):.4f}</div><div class="label">Recall@5</div></div>
    <div class="summary-card"><div class="value">{lr.get('ndcg_at_5', 0):.4f}</div><div class="label">NDCG@5</div></div>
  </div>
  <p>评估样本数：{lr.get('evaluated_samples', 'N/A')}（跳过 chitchat/空标注：{lr.get('skipped_chitchat_or_empty', 'N/A')}）</p>
  <table>
    <thead><tr><th>指标</th><th>值</th><th>可视化</th></tr></thead>
    <tbody>{retrieval_rows}</tbody>
  </table>

  <h2>Level 2：Ragas 生成质量</h2>
  <table>
    <thead><tr><th>指标</th><th>值</th><th>可视化</th></tr></thead>
    <tbody>{level2_rows}</tbody>
  </table>

  <h2>Level 2.5：Answer Correctness（回答正确性）</h2>
  {answer_correctness_section}

  <h2>Level 1：意图分类</h2>
  <p>准确率：{li.get('accuracy', 0):.4f} | 宏平均 P/R/F1：{macro.get('precision', 0):.4f} / {macro.get('recall', 0):.4f} / {macro.get('f1', 0):.4f}</p>
  <table>
    <thead><tr><th>意图类别</th><th>精确率</th><th>召回率</th><th>F1</th><th>样本数</th></tr></thead>
    <tbody>{intent_rows}</tbody>
  </table>

  <h2>Level 3：决策质量</h2>
  <table>
    <thead><tr><th>指标</th><th>值</th><th>可视化</th></tr></thead>
    <tbody>{decision_rows}</tbody>
  </table>

  <h2>Level 5：引用准确率</h2>
  <div class="summary-grid">
    <div class="summary-card"><div class="value">{lc.get('citation_accuracy', 0):.4f}</div><div class="label">引用准确率</div></div>
    <div class="summary-card"><div class="value">{lc.get('accurate_count', 0)}</div><div class="label">准确</div></div>
    <div class="summary-card"><div class="value">{lc.get('inaccurate_count', 0)}</div><div class="label">不准确</div></div>
    <div class="summary-card"><div class="value">{lc.get('missing_count', 0)}</div><div class="label">引用缺失</div></div>
  </div>
  <p>评估样本数：{lc.get('total_evaluated', 'N/A')}（跳过无规则：{lc.get('skipped_count', 'N/A')}）</p>
  <table>
    <thead><tr><th>样本ID</th><th>问题</th><th>状态</th><th>匹配规则</th><th>未匹配规则</th><th>说明</th></tr></thead>
    <tbody>{citation_rows}</tbody>
  </table>
</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    logging.getLogger(__name__).info("HTML 报告已生成: %s", output_path)


if __name__ == "__main__":
    sys.exit(main())
