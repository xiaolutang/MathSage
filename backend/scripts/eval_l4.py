#!/usr/bin/env python3
"""
L4 生成答案质量评估脚本（Faithfulness / Context Recall / Answer Relevancy / Answer Correctness）。

评模型基于上下文生成的答案是否正确、完整、相关。
依赖：/api/chat（获取完整回答）、LLM（Ragas + AC 打分）、DashScope embedding（AR）。
不涉及检索质量评估（那是 eval_l2.py 的职责）。

用法：
  python scripts/eval_l4.py --dataset evals/golden_dataset_retrieval_v1.json
  python scripts/eval_l4.py --dataset evals/golden_dataset_retrieval_v1.json --verbose
  python scripts/eval_l4.py --dataset evals/golden_dataset_retrieval_v1.json --html evals/l4_report.html
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# 将 backend 目录加入 Python 路径
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import httpx
import numpy as np

# 禁用 Ragas 遥测（避免 t.explodinggradients.com 超时拖慢评估）
import os
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from ragas import evaluate as ragas_evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.metrics import ContextRecall, Faithfulness
from ragas.run_config import RunConfig

from app.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class SampleResult:
    """单条样本的 L2 评估结果。"""
    sample_id: str
    question: str
    category: str
    rag_answer: str = ""
    faithfulness: float | None = None
    context_recall: float | None = None
    answer_relevancy: float | None = None
    answer_correctness: float | None = None
    facts_reference: str = ""
    skip_reason: str | None = None


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        print(f"错误: 数据集文件不存在: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info("加载数据集 %s, 共 %d 条", path, len(data))
    return data


def _get_reference(item: dict) -> str:
    """提取参考答案（must_include_facts 拼接）。"""
    gt = item.get("ground_truth_answer")
    if gt and isinstance(gt, str) and gt.strip():
        return gt
    facts = item.get("must_include_facts")
    if facts and isinstance(facts, list):
        return "，".join(str(f) for f in facts)
    return ""


# ---------------------------------------------------------------------------
# Phase 1: 获取 RAG 回答（SSE 流式）
# ---------------------------------------------------------------------------

async def call_rag_chat(
    client: httpx.AsyncClient,
    question: str,
    endpoint: str,
) -> tuple[str, list[str]]:
    """调用 /api/chat SSE 端点，返回 (answer, contexts)。"""
    answer_parts: list[str] = []
    contexts: list[str] = []

    try:
        async with client.stream(
            "POST",
            f"{endpoint}/api/chat",
            json={"message": question},
            timeout=120.0,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                try:
                    event_data = json.loads(data_str)
                    event_type = event_data.get("type", "")
                    if event_type == "token":
                        content = event_data.get("content", "")
                        if content:
                            answer_parts.append(content)
                    elif event_type == "done":
                        ctx = event_data.get("retrieved_contexts", [])
                        if ctx:
                            contexts = [c for c in ctx if c]
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        logger.warning("请求失败 '%s': %s", question[:30], e)
        return "", []

    return "".join(answer_parts), contexts


async def fetch_rag_responses(
    dataset: list[dict],
    endpoint: str,
    concurrency: int = 5,
) -> tuple[list[str], list[list[str]]]:
    """并发获取所有样本的 RAG 回答和上下文。"""
    semaphore = asyncio.Semaphore(concurrency)

    async def fetch_one(client: httpx.AsyncClient, question: str) -> tuple[str, list[str]]:
        async with semaphore:
            return await call_rag_chat(client, question, endpoint)

    async with httpx.AsyncClient(timeout=120.0) as client:
        coros = [fetch_one(client, item["question"]) for item in dataset]
        results = await asyncio.gather(*coros)

    answers = [r[0] for r in results]
    contexts = [r[1] for r in results]
    return answers, contexts


# ---------------------------------------------------------------------------
# Phase 2: Ragas 评估 (faithfulness + context_recall)
# ---------------------------------------------------------------------------

def run_ragas_eval(
    dataset: list[dict],
    rag_answers: list[str],
    rag_contexts: list[list[str]],
) -> tuple[list[float], list[float]]:
    """运行 Ragas faithfulness + context_recall。"""
    from langchain_openai import ChatOpenAI

    ragas_llm = ChatOpenAI(
        model="glm-5.1",
        api_key=settings.NEWAPI_API_KEY,
        base_url=settings.NEWAPI_BASE_URL,
    )

    samples = []
    for item, answer, contexts in zip(dataset, rag_answers, rag_contexts):
        reference = _get_reference(item)
        samples.append(SingleTurnSample(
            user_input=item["question"],
            response=answer,
            reference=reference,
            retrieved_contexts=contexts,
        ))

    eval_dataset = EvaluationDataset(samples=samples)
    ragas_result = ragas_evaluate(
        dataset=eval_dataset,
        metrics=[Faithfulness(), ContextRecall()],
        llm=ragas_llm,
        run_config=RunConfig(max_workers=5),
        batch_size=10,
    )

    # 提取分数
    faith_scores = []
    recall_scores = []
    for sample_scores in ragas_result.scores:
        faith_scores.append(sample_scores.get("faithfulness", float("nan")))
        recall_scores.append(sample_scores.get("context_recall", float("nan")))

    return faith_scores, recall_scores


# ---------------------------------------------------------------------------
# Phase 3: Answer Relevancy (embedding 余弦相似度)
# ---------------------------------------------------------------------------

def compute_answer_relevancy(
    questions: list[str],
    answers: list[str],
) -> list[float]:
    """用 DashScope embedding 计算问题-回答余弦相似度（批量）。"""
    from app.rag.embeddings import DashScopeLangChainEmb

    embeddings = DashScopeLangChainEmb()

    # 构建需要 embed 的文本列表（跳过空回答）
    texts_to_embed: list[str] = []
    index_map: list[int | None] = []  # 每个 score 位置对应的 embed 索引
    embed_indices: list[int] = []

    for i, (q, a) in enumerate(zip(questions, answers)):
        if not a or not a.strip():
            index_map.append(None)
        else:
            index_map.append(len(texts_to_embed))
            texts_to_embed.append(q)
            embed_indices.append(len(texts_to_embed))
            texts_to_embed.append(a)

    # 批量 embed
    embedded: list[list[float]] = []
    if texts_to_embed:
        embedded = embeddings.embed_documents(texts_to_embed)

    # 计算余弦相似度
    scores: list[float] = []
    for i, (q, a) in enumerate(zip(questions, answers)):
        if not a or not a.strip():
            scores.append(0.0)
            continue
        idx = index_map[i]
        if idx is None:
            scores.append(0.0)
            continue
        try:
            q_vec = np.array(embedded[idx]).reshape(1, -1)
            a_vec = np.array(embedded[idx + 1]).reshape(1, -1)
            norm = np.linalg.norm(q_vec) * np.linalg.norm(a_vec)
            if norm == 0:
                scores.append(0.0)
            else:
                sim = float(np.dot(q_vec, a_vec.T)[0][0] / norm)
                scores.append(max(0.0, min(1.0, (sim + 1) / 2)))
        except Exception as e:
            logger.warning("answer_relevancy 计算失败: %s", e)
            scores.append(float("nan"))
    return scores


# ---------------------------------------------------------------------------
# Phase 4: Answer Correctness (LLM 打分，异步并发)
# ---------------------------------------------------------------------------

async def _score_one_ac(
    semaphore: asyncio.Semaphore,
    llm: Any,
    i: int,
    question: str,
    reference: str,
    rag_answer: str,
) -> float:
    """单条 AC 打分（带并发控制）。"""
    async with semaphore:
        rag_short = rag_answer[:1000]
        ref_short = reference[:1000]

        prompt = (
            "你是一个评估专家。请评估以下模型回答对关键事实的覆盖程度。\n\n"
            "评估标准：\n"
            "- 1.0：模型回答完整且准确地覆盖了所有关键事实\n"
            "- 0.8：模型回答覆盖了大部分关键事实，仅有少量遗漏或不精确\n"
            "- 0.6：模型回答覆盖了约一半的关键事实\n"
            "- 0.4：模型回答仅覆盖了少部分关键事实，或存在明显错误\n"
            "- 0.2：模型回答仅有极少事实与关键事实相关\n"
            "- 0.0：模型回答完全无关或严重错误\n\n"
            f"问题：{question}\n\n"
            f"关键事实：{ref_short}\n\n"
            f"模型回答：{rag_short}\n\n"
            "请只输出一个 0 到 1 之间的数字（保留一位小数），不要输出任何其他内容。"
        )

        loop = asyncio.get_event_loop()
        try:
            response = await loop.run_in_executor(None, llm.invoke, prompt)
            text = response.content if hasattr(response, "content") else str(response)
            text = text.strip()
            try:
                score = float(text)
                return max(0.0, min(1.0, round(score, 1)))
            except (ValueError, TypeError):
                import re as _re
                match = _re.search(r"([0-9]*\.?[0-9]+)", text)
                if match:
                    return max(0.0, min(1.0, round(float(match.group(1)), 1)))
                else:
                    logger.warning("answer_correctness 解析失败 (sample %d): '%s'", i, text)
                    return float("nan")
        except Exception as e:
            logger.warning("answer_correctness 计算失败 (sample %d): %s", i, e)
            return float("nan")


def compute_answer_correctness(
    dataset: list[dict],
    rag_answers: list[str],
    concurrency: int = 5,
) -> list[float]:
    """用 LLM 对比 must_include_facts 逐条打分（并发版）。"""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="glm-5.1",
        api_key=settings.NEWAPI_API_KEY,
        base_url=settings.NEWAPI_BASE_URL,
    )

    async def _run_all() -> list[float]:
        semaphore = asyncio.Semaphore(concurrency)
        coros = []
        for i, (item, rag_answer) in enumerate(zip(dataset, rag_answers)):
            if not rag_answer or not rag_answer.strip():
                coros.append(asyncio.coroutine(lambda: 0.0)())
                continue
            reference = _get_reference(item)
            if not reference:
                coros.append(asyncio.coroutine(lambda: float("nan"))())
                continue
            coros.append(_score_one_ac(
                semaphore, llm, i,
                item["question"], reference, rag_answer,
            ))
        return await asyncio.gather(*coros)

    # 简化：直接构建任务列表
    async def _run() -> list[float]:
        semaphore = asyncio.Semaphore(concurrency)
        tasks = []
        for i, (item, rag_answer) in enumerate(zip(dataset, rag_answers)):
            if not rag_answer or not rag_answer.strip():
                tasks.append(0.0)
                continue
            reference = _get_reference(item)
            if not reference:
                tasks.append(float("nan"))
                continue
            tasks.append(await _score_one_ac(
                semaphore, llm, i,
                item["question"], reference, rag_answer,
            ))
        return tasks

    # 使用 gather 批量并发
    async def _run_parallel() -> list[float]:
        semaphore = asyncio.Semaphore(concurrency)
        coros = []
        placeholder_indices = {}  # index -> fixed value
        for i, (item, rag_answer) in enumerate(zip(dataset, rag_answers)):
            if not rag_answer or not rag_answer.strip():
                placeholder_indices[i] = 0.0
                coros.append(None)
                continue
            reference = _get_reference(item)
            if not reference:
                placeholder_indices[i] = float("nan")
                coros.append(None)
                continue
            coros.append(_score_one_ac(
                semaphore, llm, i,
                item["question"], reference, rag_answer,
            ))

        # 执行所有非 None 的协程
        active_coros = [c for c in coros if c is not None]
        active_results = await asyncio.gather(*active_coros)

        # 合并结果
        results: list[float] = []
        active_idx = 0
        for i in range(len(dataset)):
            if i in placeholder_indices:
                results.append(placeholder_indices[i])
            else:
                results.append(active_results[active_idx])
                active_idx += 1
        return results

    return asyncio.run(_run_parallel())


async def _run_p3_p4_parallel(
    dataset: list[dict],
    questions: list[str],
    rag_answers: list[str],
) -> tuple[list[float], list[float]]:
    """Phase 3 (AR) + Phase 4 (AC) 并行执行。"""
    loop = asyncio.get_event_loop()
    ar_coro = loop.run_in_executor(None, compute_answer_relevancy, questions, rag_answers)
    ac_coro = loop.run_in_executor(None, compute_answer_correctness, dataset, rag_answers)
    ar_scores, ac_scores = await asyncio.gather(ar_coro, ac_coro)
    return ar_scores, ac_scores


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def _safe_avg(scores: list[float]) -> float:
    valid = [s for s in scores if isinstance(s, (int, float)) and s == s]
    return sum(valid) / len(valid) if valid else float("nan")


def print_report(results: list[SampleResult], verbose: bool = False) -> None:
    print("\n" + "=" * 60)
    print("生成质量评估结果 (must_include_facts)")
    print("=" * 60)

    valid = [r for r in results if r.skip_reason is None]
    print(f"有效样本: {len(valid)} / {len(results)}")

    faith_scores = [r.faithfulness for r in valid if r.faithfulness is not None and r.faithfulness == r.faithfulness]
    recall_scores = [r.context_recall for r in valid if r.context_recall is not None and r.context_recall == r.context_recall]
    ar_scores = [r.answer_relevancy for r in valid if r.answer_relevancy is not None and r.answer_relevancy == r.answer_relevancy]
    ac_scores = [r.answer_correctness for r in valid if r.answer_correctness is not None and r.answer_correctness == r.answer_correctness]

    print(f"\n--- 总体指标 ---")
    if faith_scores:
        print(f"  Faithfulness:       {_safe_avg(faith_scores):.4f} ({len(faith_scores)} valid)")
    if recall_scores:
        print(f"  Context Recall:     {_safe_avg(recall_scores):.4f} ({len(recall_scores)} valid)")
    if ar_scores:
        print(f"  Answer Relevancy:   {_safe_avg(ar_scores):.4f} ({len(ar_scores)} valid)")
    if ac_scores:
        print(f"  Answer Correctness: {_safe_avg(ac_scores):.4f} ({len(ac_scores)} valid)")

    # 按类别分组
    by_category: dict[str, list[SampleResult]] = {}
    for r in valid:
        cat = r.category or "unknown"
        by_category.setdefault(cat, []).append(r)

    if by_category:
        print(f"\n--- 按类别分组 ---")
        for cat in sorted(by_category.keys()):
            items = by_category[cat]
            ac_vals = [r.answer_correctness for r in items
                       if r.answer_correctness is not None and r.answer_correctness == r.answer_correctness]
            ar_vals = [r.answer_relevancy for r in items
                       if r.answer_relevancy is not None and r.answer_relevancy == r.answer_relevancy]
            faith_vals = [r.faithfulness for r in items
                          if r.faithfulness is not None and r.faithfulness == r.faithfulness]
            parts = [f"n={len(items)}"]
            if faith_vals:
                parts.append(f"Faith={_safe_avg(faith_vals):.3f}")
            if ar_vals:
                parts.append(f"AR={_safe_avg(ar_vals):.3f}")
            if ac_vals:
                parts.append(f"AC={_safe_avg(ac_vals):.3f}")
            print(f"  {cat}: {', '.join(parts)}")

    if verbose:
        print(f"\n--- 逐条详情 ---")
        for r in results:
            if r.skip_reason:
                print(f"  {r.sample_id} [{r.category}] SKIP ({r.skip_reason})")
            else:
                ac_str = f"{r.answer_correctness:.1f}" if r.answer_correctness is not None and r.answer_correctness == r.answer_correctness else "NaN"
                ar_str = f"{r.answer_relevancy:.3f}" if r.answer_relevancy is not None and r.answer_relevancy == r.answer_relevancy else "NaN"
                faith_str = f"{r.faithfulness:.3f}" if r.faithfulness is not None and r.faithfulness == r.faithfulness else "NaN"
                recall_str = f"{r.context_recall:.3f}" if r.context_recall is not None and r.context_recall == r.context_recall else "NaN"
                print(f"  {r.sample_id} [{r.category}] Faith={faith_str} CR={recall_str} AR={ar_str} AC={ac_str}")


def save_results(results: list[SampleResult], output_path: Path, dataset_path: str, endpoint: str, elapsed: float) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid = [r for r in results if r.skip_reason is None]
    faith_scores = [r.faithfulness for r in valid if r.faithfulness is not None and r.faithfulness == r.faithfulness]
    recall_scores = [r.context_recall for r in valid if r.context_recall is not None and r.context_recall == r.context_recall]
    ar_scores = [r.answer_relevancy for r in valid if r.answer_relevancy is not None and r.answer_relevancy == r.answer_relevancy]
    ac_scores = [r.answer_correctness for r in valid if r.answer_correctness is not None and r.answer_correctness == r.answer_correctness]

    out = {
        "metadata": {
            "dataset": dataset_path,
            "endpoint": endpoint,
            "evaluated_at": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "total_samples": len(results),
            "valid_samples": len(valid),
        },
        "avg_scores": {
            "faithfulness": round(_safe_avg(faith_scores), 4) if faith_scores else None,
            "context_recall": round(_safe_avg(recall_scores), 4) if recall_scores else None,
            "answer_relevancy": round(_safe_avg(ar_scores), 4) if ar_scores else None,
            "answer_correctness": round(_safe_avg(ac_scores), 4) if ac_scores else None,
        },
        "samples": [
            {
                "id": r.sample_id,
                "question": r.question,
                "category": r.category,
                "faithfulness": r.faithfulness,
                "context_recall": r.context_recall,
                "answer_relevancy": r.answer_relevancy,
                "answer_correctness": r.answer_correctness,
                "facts_reference": r.facts_reference,
                "answer_preview": r.rag_answer[:200] if r.rag_answer else "",
                "skip_reason": r.skip_reason,
            }
            for r in results
        ],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info("JSON 结果已保存到 %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="生成质量评估: Faithfulness / Context Recall / Answer Relevancy / Answer Correctness",
    )
    parser.add_argument("--dataset", type=str, required=True,
                        help="golden_dataset JSON 路径")
    parser.add_argument("--endpoint", type=str, default="http://localhost:8000",
                        help="RAG API 端点 (默认: http://localhost:8000)")
    parser.add_argument("--concurrency", type=int, default=5,
                        help="SSE 请求并发数 (默认: 5)")
    parser.add_argument("--output", type=str, default=None,
                        help="JSON 结果输出路径")
    parser.add_argument("--html", type=str, default=None,
                        help="HTML 报告输出路径")
    parser.add_argument("--verbose", action="store_true",
                        help="输出逐条详情")
    parser.add_argument("--skip-ragas", action="store_true",
                        help="跳过 Ragas 评估（只跑 AR + AC）")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    dataset = load_dataset(Path(args.dataset))
    total = len(dataset)

    print(f"开始 L2 评估: {total} 条, 端点: {args.endpoint}")
    start_time = time.time()

    # Phase 1: 获取 RAG 回答
    print(f"\n[Phase 1/4] 获取 RAG 回答 (并发={args.concurrency})...")
    rag_answers, rag_contexts = asyncio.run(
        fetch_rag_responses(dataset, args.endpoint, args.concurrency)
    )
    phase1_time = time.time() - start_time
    answered = sum(1 for a in rag_answers if a.strip())
    print(f"  完成: {answered}/{total} 条有回答, 耗时 {phase1_time:.1f}s")

    # Phase 2: Ragas (faithfulness + context_recall)
    faith_scores: list[float] = [float("nan")] * total
    recall_scores: list[float] = [float("nan")] * total

    if not args.skip_ragas:
        print(f"\n[Phase 2/4] Ragas 评估 (faithfulness + context_recall)...")
        p2_start = time.time()
        try:
            faith_scores, recall_scores = run_ragas_eval(dataset, rag_answers, rag_contexts)
            p2_time = time.time() - p2_start
            print(f"  完成: 耗时 {p2_time:.1f}s")
        except Exception as e:
            print(f"  Ragas 评估失败: {e}")
    else:
        print(f"\n[Phase 2/4] Ragas 评估 — 跳过")

    # Phase 3+4: AR + AC 并行执行
    print(f"\n[Phase 3+4] Answer Relevancy + Answer Correctness (并行)...")
    p34_start = time.time()
    questions = [item["question"] for item in dataset]

    ar_scores, ac_scores = asyncio.run(_run_p3_p4_parallel(dataset, questions, rag_answers))
    p34_time = time.time() - p34_start
    print(f"  完成: AR + AC 并行耗时 {p34_time:.1f}s")

    elapsed = time.time() - start_time

    # 组装结果
    results = []
    for i, item in enumerate(dataset):
        r = SampleResult(
            sample_id=item.get("id", f"sample_{i}"),
            question=item["question"],
            category=item.get("category", ""),
            rag_answer=rag_answers[i],
            faithfulness=faith_scores[i],
            context_recall=recall_scores[i],
            answer_relevancy=ar_scores[i] if i < len(ar_scores) else None,
            answer_correctness=ac_scores[i] if i < len(ac_scores) else None,
            facts_reference=_get_reference(item),
        )
        results.append(r)

    print_report(results, verbose=args.verbose)
    print(f"\n总耗时: {elapsed:.1f}s (Phase1={phase1_time:.0f}s)")

    if args.output:
        save_results(results, Path(args.output), args.dataset, args.endpoint, elapsed)
        print(f"JSON 结果已保存到: {args.output}")

    if args.html:
        _generate_html(results, Path(args.html), args.dataset, args.endpoint, elapsed)
        print(f"HTML 报告已保存到: {args.html}")

    return 0


def _generate_html(
    results: list[SampleResult],
    output_path: Path,
    dataset_path: str,
    endpoint: str,
    elapsed: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid = [r for r in results if r.skip_reason is None]

    def _avg(key: str) -> float:
        vals = [getattr(r, key) for r in valid
                if getattr(r, key) is not None and getattr(r, key) == getattr(r, key)]
        return sum(vals) / len(vals) if vals else 0.0

    def bar(v: float) -> str:
        pct = max(0, min(100, v * 100))
        color = "#4caf50" if pct >= 70 else "#ff9800" if pct >= 40 else "#f44336"
        return f'<div style="background:{color};height:18px;width:{pct:.1f}%;border-radius:3px;"></div>'

    metric_rows = ""
    for label, key in [("Faithfulness", "faithfulness"), ("Context Recall", "context_recall"),
                       ("Answer Relevancy", "answer_relevancy"), ("Answer Correctness", "answer_correctness")]:
        v = _avg(key)
        metric_rows += f'<tr><td>{label}</td><td>{v:.4f}</td><td>{bar(v)}</td></tr>'

    sample_rows = ""
    for r in valid:
        ac = f"{r.answer_correctness:.1f}" if r.answer_correctness is not None and r.answer_correctness == r.answer_correctness else "NaN"
        ar = f"{r.answer_relevancy:.3f}" if r.answer_relevancy is not None and r.answer_relevancy == r.answer_relevancy else "NaN"
        faith = f"{r.faithfulness:.3f}" if r.faithfulness is not None and r.faithfulness == r.faithfulness else "NaN"
        cr = f"{r.context_recall:.3f}" if r.context_recall is not None and r.context_recall == r.context_recall else "NaN"
        q_short = r.question[:50] + ("..." if len(r.question) > 50 else "")
        sample_rows += f'<tr><td>{r.sample_id}</td><td title="{r.question}">{q_short}</td><td>{r.category}</td><td>{faith}</td><td>{cr}</td><td>{ar}</td><td>{ac}</td></tr>'

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>生成质量评估报告</title>
<style>
body {{ font-family: -apple-system, "PingFang SC", sans-serif; margin: 20px; background: #fafafa; }}
h1 {{ color: #333; }} h2 {{ color: #555; margin-top: 30px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
th {{ background: #f0f0f0; }}
.summary {{ display: flex; gap: 30px; margin: 15px 0; }}
.card {{ background: white; padding: 15px 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.card .value {{ font-size: 24px; font-weight: bold; color: #333; }}
.card .label {{ color: #888; font-size: 14px; }}
</style></head>
<body>
<h1>生成质量评估报告</h1>
<p>评估时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | 数据集: {dataset_path} | 耗时: {elapsed:.1f}s</p>

<div class="summary">
  <div class="card"><div class="value">{len(valid)}</div><div class="label">有效样本</div></div>
  <div class="card"><div class="value">{_avg("faithfulness"):.4f}</div><div class="label">Faithfulness</div></div>
  <div class="card"><div class="value">{_avg("context_recall"):.4f}</div><div class="label">Context Recall</div></div>
  <div class="card"><div class="value">{_avg("answer_relevancy"):.4f}</div><div class="label">Answer Relevancy</div></div>
  <div class="card"><div class="value">{_avg("answer_correctness"):.4f}</div><div class="label">Answer Correctness</div></div>
</div>

<h2>总体指标</h2>
<table><tr><th>指标</th><th>值</th><th>可视化</th></tr>{metric_rows}</table>

<h2>逐条详情 ({len(valid)} 条)</h2>
<table><tr><th>ID</th><th>问题</th><th>类别</th><th>Faith</th><th>CR</th><th>AR</th><th>AC</th></tr>{sample_rows}</table>
</body></html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    sys.exit(main())
