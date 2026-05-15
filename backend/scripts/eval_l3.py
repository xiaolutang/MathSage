#!/usr/bin/env python3
"""
L3 重排与上下文组装评估脚本。

对 golden_dataset 每条有效题目调用 POST /api/retrieve（body 含 debug=true），
计算 6 个 L3 指标：
  - Rerank HitRate@K:   rerank 后正确 source 是否保留在 top_n
  - Rerank Precision:   rerank top_n 中正确 source 占比
  - Context Recall:     最终 context（post_promote）包含任一 required source 的比例
  - Evidence Coverage:  (ALL 模式) 所有 required source 进入 context 的比例
  - Context Noise Ratio: context 中非正确 source 占比
  - Promote Effect:     promote 前后正确 source 数量变化

用法：
  python scripts/eval_l3.py --dataset evals/golden_dataset_retrieval_v1.json
  python scripts/eval_l3.py --dataset evals/golden_dataset_retrieval_v1.json --endpoint http://localhost:8000
  python scripts/eval_l3.py --dataset evals/golden_dataset_retrieval_v1.json --output evals/l3_report.json --verbose
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# 将 backend 目录加入 Python 路径
BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import httpx

from scripts.eval_shared import (
    Source,
    RetrievalTruth,
    ChunkResult,
    chunk_hits_source,
    load_dataset,
    parse_truth,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class SourceDetail:
    """单个 required source 在三阶段的命中情况。"""
    book: str
    page_start: int
    page_end: int
    in_pre_rerank: bool
    in_post_rerank: bool
    in_post_promote: bool


@dataclass
class L3SampleResult:
    """单条样本的 L3 评估结果。"""
    sample_id: str
    question: str
    mode: str

    # 6 个 L3 指标
    rerank_hit_rate: float  # Rerank HitRate@K
    rerank_precision: float  # Rerank Precision
    context_recall: float  # Context Recall
    evidence_coverage: float  # Evidence Coverage (ALL 模式专用, ANY 模式为 -1)
    context_noise_ratio: float  # Context Noise Ratio
    promote_effect: float  # Promote Effect

    # source 粒度诊断数据（供 S12 根因分析使用）
    source_details: list[SourceDetail] = field(default_factory=list)

    # 最终 context chunk 数量（post_promote）
    num_chunks: int = 0

    # 辅助信息
    skip_reason: str | None = None
    degraded: bool = False


# ---------------------------------------------------------------------------
# source 匹配逻辑（复用 eval_l1.py 的 book+page 范围匹配）
# ---------------------------------------------------------------------------

def _chunk_hits_source(chunk: ChunkResult, source: Source) -> bool:
    """判断一个 chunk 是否命中某个 source（委托给共享函数）。"""
    return chunk_hits_source(chunk, source)


def _count_correct_chunks(chunks: list[ChunkResult], sources: list[Source]) -> int:
    """统计 chunks 中命中任一 required source 的数量。"""
    required = [s for s in sources if s.required]
    if not required:
        return 0
    count = 0
    for chunk in chunks:
        if any(_chunk_hits_source(chunk, s) for s in required):
            count += 1
    return count


def _any_source_hit(chunks: list[ChunkResult], sources: list[Source]) -> bool:
    """判断 chunks 中是否包含任一 required source 的内容。"""
    required = [s for s in sources if s.required]
    if not required:
        return False
    for chunk in chunks:
        if any(_chunk_hits_source(chunk, s) for s in required):
            return True
    return False


def _all_sources_hit(chunks: list[ChunkResult], sources: list[Source]) -> bool:
    """判断 chunks 是否包含所有 required source 的内容。"""
    required = [s for s in sources if s.required]
    if not required:
        return True  # 没有 required source 视为全部命中
    for source in required:
        hit = any(_chunk_hits_source(chunk, source) for chunk in chunks)
        if not hit:
            return False
    return True


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------

def compute_l3_metrics(
    truth: RetrievalTruth,
    pre_rerank: list[ChunkResult],
    post_rerank: list[ChunkResult],
    post_promote: list[ChunkResult],
) -> dict[str, Any]:
    """对单条样本计算 6 个 L3 指标 + source_details。

    Args:
        truth: 检索真值
        pre_rerank: hybrid 原始结果
        post_rerank: rerank 后的 chunks
        post_promote: promote 后的 chunks（最终 context）

    Returns:
        包含 6 个指标和 source_details 的字典
    """
    required_sources = [s for s in truth.sources if s.required]
    total_required = len(required_sources)
    mode = truth.mode

    # 计算 source_details：每个 required source 在三阶段的命中情况
    source_details: list[SourceDetail] = []
    for source in required_sources:
        source_details.append(SourceDetail(
            book=source.book,
            page_start=source.page_start,
            page_end=source.page_end,
            in_pre_rerank=any(_chunk_hits_source(c, source) for c in pre_rerank),
            in_post_rerank=any(_chunk_hits_source(c, source) for c in post_rerank),
            in_post_promote=any(_chunk_hits_source(c, source) for c in post_promote),
        ))

    # 空真值 → 全部为 0
    if total_required == 0:
        return {
            "rerank_hit_rate": 0.0,
            "rerank_precision": 0.0,
            "context_recall": 0.0,
            "evidence_coverage": -1.0 if mode == "ANY" else 0.0,
            "context_noise_ratio": 0.0,
            "promote_effect": 0.0,
            "source_details": [],
            "num_chunks": len(post_promote),
        }

    # 空结果 → 全部为 0，不除零
    rerank_empty = len(post_rerank) == 0
    promote_empty = len(post_promote) == 0

    if rerank_empty and promote_empty:
        return {
            "rerank_hit_rate": 0.0,
            "rerank_precision": 0.0,
            "context_recall": 0.0,
            "evidence_coverage": -1.0 if mode == "ANY" else 0.0,
            "context_noise_ratio": 0.0,
            "promote_effect": 0.0,
            "source_details": source_details,
            "num_chunks": 0,
        }

    # --- Rerank HitRate@K: post_rerank 中是否包含任一 required source ---
    if rerank_empty:
        rerank_hit_rate = 0.0
    else:
        rerank_hit_rate = 1.0 if _any_source_hit(post_rerank, truth.sources) else 0.0

    # --- Rerank Precision: post_rerank 中命中 required source 的 chunk 数 / 总数 ---
    if rerank_empty:
        rerank_precision = 0.0
    else:
        rerank_correct = _count_correct_chunks(post_rerank, truth.sources)
        rerank_precision = rerank_correct / len(post_rerank)

    # --- Context Recall: post_promote 中包含任一 required source 的比例 ---
    if promote_empty:
        context_recall = 0.0
    else:
        hit_sources = 0
        for source in required_sources:
            if any(_chunk_hits_source(chunk, source) for chunk in post_promote):
                hit_sources += 1
        context_recall = hit_sources / total_required

    # --- Evidence Coverage (ALL 模式): 所有 required source 都出现在 post_promote 中 ---
    if mode == "ALL":
        if promote_empty:
            evidence_coverage = 0.0
        else:
            evidence_coverage = 1.0 if _all_sources_hit(post_promote, truth.sources) else 0.0
    else:
        evidence_coverage = -1.0  # ANY 模式不计算

    # --- Context Noise Ratio: post_promote 中非正确 source 占比 ---
    if promote_empty:
        context_noise_ratio = 0.0
    else:
        correct_count = _count_correct_chunks(post_promote, truth.sources)
        noise_count = len(post_promote) - correct_count
        context_noise_ratio = noise_count / len(post_promote)

    # --- Promote Effect: promote 前后正确 source 数量变化 ---
    rerank_correct_count = _count_correct_chunks(post_rerank, truth.sources)
    promote_correct_count = _count_correct_chunks(post_promote, truth.sources)
    promote_effect = float(promote_correct_count - rerank_correct_count)

    return {
        "rerank_hit_rate": rerank_hit_rate,
        "rerank_precision": rerank_precision,
        "context_recall": context_recall,
        "evidence_coverage": evidence_coverage,
        "context_noise_ratio": context_noise_ratio,
        "promote_effect": promote_effect,
        "source_details": source_details,
        "num_chunks": len(post_promote),
    }


# ---------------------------------------------------------------------------
# API 调用
# ---------------------------------------------------------------------------

def _parse_chunks_from_stage(stage_data: list[dict]) -> list[ChunkResult]:
    """解析 debug 响应中某一阶段的 chunks。"""
    chunks = []
    for c in stage_data:
        meta = c.get("metadata", {})
        chunks.append(ChunkResult(
            chunk_id=c.get("chunk_id", ""),
            text=c.get("text", ""),
            score=c.get("score", 0.0),
            book=meta.get("book", ""),
            page=int(meta.get("page", 0)),
        ))
    return chunks


def _parse_debug_response(data: dict) -> tuple[
    list[ChunkResult], list[ChunkResult], list[ChunkResult]
]:
    """解析 API debug 响应，返回 (pre_rerank, post_rerank, post_promote)。"""
    debug_info = data.get("debug", {})
    pre_rerank = _parse_chunks_from_stage(debug_info.get("pre_rerank", []))
    post_rerank = _parse_chunks_from_stage(debug_info.get("post_rerank", []))
    post_promote = _parse_chunks_from_stage(debug_info.get("post_promote", []))
    return pre_rerank, post_rerank, post_promote


async def call_retrieve_api_debug(
    client: httpx.AsyncClient,
    query: str,
    endpoint: str,
) -> tuple[
    list[ChunkResult], list[ChunkResult], list[ChunkResult],
    bool, str | None,
]:
    """调用 /api/retrieve 端点（debug=true）。

    Returns:
        (pre_rerank, post_rerank, post_promote, degraded, error)
    """
    url = f"{endpoint.rstrip('/')}/api/retrieve"
    try:
        resp = await client.post(url, json={"query": query, "debug": True})
    except httpx.ConnectError as e:
        return [], [], [], False, "unreachable"
    except httpx.TimeoutException as e:
        return [], [], [], False, "timeout"
    except Exception as e:
        return [], [], [], False, type(e).__name__

    if resp.status_code != 200:
        body = {}
        try:
            body = resp.json()
        except Exception:
            pass
        error_msg = body.get("error", "")
        if resp.status_code == 500 and "retriever_not_initialized" in error_msg:
            return [], [], [], False, "retriever_not_initialized"
        if resp.status_code in (500, 503):
            return [], [], [], False, "service_unavailable"
        return [], [], [], False, f"http_{resp.status_code}"

    data = resp.json()
    degraded = data.get("degraded", False)
    pre_rerank, post_rerank, post_promote = _parse_debug_response(data)
    return pre_rerank, post_rerank, post_promote, degraded, None


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _preprocess_dataset(dataset: list[dict]) -> list[tuple[str, str, RetrievalTruth]]:
    """过滤数据集，返回待评估条目列表 (sample_id, question, truth)。"""
    tasks = []
    for idx, item in enumerate(dataset):
        sid = item.get("id", f"unknown_{idx}")
        question = item.get("question", "")

        if item.get("not_in_textbook", False):
            logger.debug("跳过 %s: not_in_textbook", sid)
            continue
        if item.get("category") == "chitchat":
            logger.debug("跳过 %s: chitchat", sid)
            continue

        truth = parse_truth(item)
        if truth is None or len(truth.sources) == 0:
            logger.debug("跳过 %s: 无 retrieval_truth 或 sources 为空", sid)
            continue

        tasks.append((sid, question, truth))
    return tasks


def _make_l3_sample_result(
    sid: str,
    question: str,
    truth: RetrievalTruth,
    pre_rerank: list[ChunkResult],
    post_rerank: list[ChunkResult],
    post_promote: list[ChunkResult],
    degraded: bool,
    error: str | None,
) -> L3SampleResult:
    """根据 API 返回结果构造 L3SampleResult。"""
    if error in ("timeout", "service_unavailable"):
        return L3SampleResult(
            sample_id=sid, question=question, mode=truth.mode,
            rerank_hit_rate=0, rerank_precision=0, context_recall=0,
            evidence_coverage=-1, context_noise_ratio=0, promote_effect=0,
            skip_reason=error, degraded=degraded,
        )
    if error is not None:
        # 致命错误
        return L3SampleResult(
            sample_id=sid, question=question, mode=truth.mode,
            rerank_hit_rate=0, rerank_precision=0, context_recall=0,
            evidence_coverage=-1, context_noise_ratio=0, promote_effect=0,
        )
    # 成功 → 计算指标
    metrics = compute_l3_metrics(truth, pre_rerank, post_rerank, post_promote)
    return L3SampleResult(
        sample_id=sid, question=question, mode=truth.mode,
        rerank_hit_rate=metrics["rerank_hit_rate"],
        rerank_precision=metrics["rerank_precision"],
        context_recall=metrics["context_recall"],
        evidence_coverage=metrics["evidence_coverage"],
        context_noise_ratio=metrics["context_noise_ratio"],
        promote_effect=metrics["promote_effect"],
        source_details=metrics["source_details"],
        num_chunks=metrics.get("num_chunks", 0),
        degraded=degraded,
    )


async def run_evaluation(
    dataset: list[dict],
    endpoint: str,
    timeout: float = 30.0,
    concurrency: int = 2,
) -> tuple[list[L3SampleResult], dict[str, Any]]:
    """运行 L3 评估（并发）。"""
    tasks = _preprocess_dataset(dataset)
    if not tasks:
        return [], _build_stats([])

    semaphore = asyncio.Semaphore(concurrency)
    fail_fast_event = asyncio.Event()

    async def evaluate_one(
        client: httpx.AsyncClient,
        order: int,
        sid: str,
        question: str,
        truth: RetrievalTruth,
    ) -> tuple[int, L3SampleResult] | None:
        if fail_fast_event.is_set():
            return None
        async with semaphore:
            if fail_fast_event.is_set():
                return None

            pre_rerank, post_rerank, post_promote, degraded, error = \
                await call_retrieve_api_debug(client, question, endpoint)

            if error in ("unreachable", "retriever_not_initialized"):
                fail_fast_event.set()

            if error in ("timeout", "service_unavailable"):
                logger.warning("跳过 %s: %s", sid, error)

            result = _make_l3_sample_result(
                sid, question, truth, pre_rerank, post_rerank, post_promote, degraded, error,
            )
            return (order, result)

    async with httpx.AsyncClient(timeout=timeout) as client:
        coros = [
            evaluate_one(client, i, sid, question, truth)
            for i, (sid, question, truth) in enumerate(tasks)
        ]
        raw_results = await asyncio.gather(*coros)

    results = [item for item in raw_results if item is not None]
    results.sort(key=lambda x: x[0])
    ordered = [r for _, r in results]

    if fail_fast_event.is_set():
        print("\n致命错误: API 不可达或 retriever 未初始化，部分请求被取消。", file=sys.stderr)

    return ordered, _build_stats(ordered, fail_fast_event.is_set())


# ---------------------------------------------------------------------------
# 汇总统计
# ---------------------------------------------------------------------------

def _build_stats(results: list[L3SampleResult], fail_fast: bool = False) -> dict[str, Any]:
    """从结果列表构建汇总统计。"""
    skip_count = sum(1 for r in results if r.skip_reason is not None)
    degraded_count = sum(1 for r in results if r.degraded)
    valid = [r for r in results if r.skip_reason is None]

    stats: dict[str, Any] = {
        "total_samples": len(results),
        "valid_samples": len(valid),
        "skip_count": skip_count,
        "degraded_count": degraded_count,
        "fail_fast": fail_fast,
    }

    if valid:
        stats["rerank_hit_rate"] = sum(r.rerank_hit_rate for r in valid) / len(valid)
        stats["rerank_precision"] = sum(r.rerank_precision for r in valid) / len(valid)
        stats["context_recall"] = sum(r.context_recall for r in valid) / len(valid)
        stats["context_noise_ratio"] = sum(r.context_noise_ratio for r in valid) / len(valid)
        stats["promote_effect"] = sum(r.promote_effect for r in valid) / len(valid)
        stats["avg_chunks"] = round(sum(r.num_chunks for r in valid) / len(valid), 1)

        # ANY 模式分组
        any_results = [r for r in valid if r.mode == "ANY"]
        if any_results:
            stats["any_mode"] = {
                "count": len(any_results),
                "rerank_hit_rate": sum(r.rerank_hit_rate for r in any_results) / len(any_results),
                "rerank_precision": sum(r.rerank_precision for r in any_results) / len(any_results),
                "context_recall": sum(r.context_recall for r in any_results) / len(any_results),
                "context_noise_ratio": sum(r.context_noise_ratio for r in any_results) / len(any_results),
                "promote_effect": sum(r.promote_effect for r in any_results) / len(any_results),
            }

        # ALL 模式分组
        all_results = [r for r in valid if r.mode == "ALL"]
        if all_results:
            all_evidence = [r.evidence_coverage for r in all_results if r.evidence_coverage >= 0]
            stats["all_mode"] = {
                "count": len(all_results),
                "rerank_hit_rate": sum(r.rerank_hit_rate for r in all_results) / len(all_results),
                "rerank_precision": sum(r.rerank_precision for r in all_results) / len(all_results),
                "context_recall": sum(r.context_recall for r in all_results) / len(all_results),
                "evidence_coverage": sum(all_evidence) / len(all_evidence) if all_evidence else 0.0,
                "context_noise_ratio": sum(r.context_noise_ratio for r in all_results) / len(all_results),
                "promote_effect": sum(r.promote_effect for r in all_results) / len(all_results),
            }

    return stats


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def print_report(results: list[L3SampleResult], stats: dict, verbose: bool = False) -> None:
    print("\n" + "=" * 60)
    print("L3 重排与上下文组装评估结果")
    print("=" * 60)
    print(f"有效样本: {stats.get('valid_samples', 0)}")
    print(f"跳过样本: {stats.get('skip_count', 0)}")
    print(f"降级样本: {stats.get('degraded_count', 0)}")

    if stats.get("fail_fast"):
        print("\n!!! 评估因致命错误提前终止 !!!")

    if "rerank_hit_rate" in stats:
        print(f"\n--- 总体指标 ---")
        print(f"  Rerank HitRate@K:  {stats['rerank_hit_rate']:.4f}")
        print(f"  Rerank Precision:  {stats['rerank_precision']:.4f}")
        print(f"  Context Recall:    {stats['context_recall']:.4f}")
        print(f"  Context Noise:     {stats['context_noise_ratio']:.4f}")
        print(f"  Promote Effect:    {stats['promote_effect']:.4f}")

    if "any_mode" in stats:
        m = stats["any_mode"]
        print(f"\n--- ANY 模式 ({m['count']} 题) ---")
        print(f"  Rerank HitRate@K:  {m['rerank_hit_rate']:.4f}")
        print(f"  Rerank Precision:  {m['rerank_precision']:.4f}")
        print(f"  Context Recall:    {m['context_recall']:.4f}")
        print(f"  Context Noise:     {m['context_noise_ratio']:.4f}")
        print(f"  Promote Effect:    {m['promote_effect']:.4f}")

    if "all_mode" in stats:
        m = stats["all_mode"]
        print(f"\n--- ALL 模式 ({m['count']} 题) ---")
        print(f"  Rerank HitRate@K:   {m['rerank_hit_rate']:.4f}")
        print(f"  Rerank Precision:   {m['rerank_precision']:.4f}")
        print(f"  Context Recall:     {m['context_recall']:.4f}")
        print(f"  Evidence Coverage:  {m['evidence_coverage']:.4f}")
        print(f"  Context Noise:      {m['context_noise_ratio']:.4f}")
        print(f"  Promote Effect:     {m['promote_effect']:.4f}")

    # 跳过/降级样本
    skips = [r for r in results if r.skip_reason]
    if skips:
        print(f"\n--- 跳过样本 ({len(skips)} 条) ---")
        for r in skips:
            print(f"  {r.sample_id}: skip_reason={r.skip_reason}")
    degraded = [r for r in results if r.degraded]
    if degraded:
        print(f"\n--- 降级样本 ({len(degraded)} 条) ---")
        for r in degraded:
            print(f"  {r.sample_id}: {r.question[:50]}...")

    if verbose:
        print(f"\n--- 逐条详情 ---")
        for r in results:
            if r.skip_reason:
                print(f"  {r.sample_id} [{r.mode}] SKIP ({r.skip_reason})")
            else:
                deg = " [degraded]" if r.degraded else ""
                cov = f" EVC={r.evidence_coverage:.2f}" if r.evidence_coverage >= 0 else ""
                print(f"  {r.sample_id} [{r.mode}]{deg}"
                      f" RHR={r.rerank_hit_rate:.2f} RP={r.rerank_precision:.2f}"
                      f" CR={r.context_recall:.2f}{cov}"
                      f" NR={r.context_noise_ratio:.2f} PE={r.promote_effect:.1f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="L3 重排与上下文组装评估",
    )
    parser.add_argument("--dataset", type=str, required=True,
                        help="golden_dataset_retrieval_v1.json 路径")
    parser.add_argument("--endpoint", type=str, default="http://localhost:8000",
                        help="检索 API 端点 (默认: http://localhost:8000)")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="单次请求超时秒数 (默认: 30)")
    parser.add_argument("--concurrency", type=int, default=2,
                        help="并发请求数 (默认: 2)")
    parser.add_argument("--output", type=str, default=None,
                        help="JSON 结果输出路径")
    parser.add_argument("--verbose", action="store_true",
                        help="输出逐条详情")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    dataset_path = Path(args.dataset)
    dataset = load_dataset(dataset_path)

    print(f"开始 L3 评估: {len(dataset)} 条数据集, 端点: {args.endpoint}, 并发: {args.concurrency}")
    start_time = time.time()

    results, stats = asyncio.run(
        run_evaluation(dataset, args.endpoint, args.timeout, args.concurrency)
    )

    elapsed = time.time() - start_time
    stats["elapsed_seconds"] = round(elapsed, 1)
    stats["evaluated_at"] = datetime.now().isoformat()
    stats["dataset"] = str(dataset_path)
    stats["endpoint"] = args.endpoint

    print_report(results, stats, verbose=args.verbose)
    print(f"\n耗时: {elapsed:.1f}s")

    if stats.get("fail_fast"):
        return 1

    # 保存 JSON
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_data = {
            "stats": stats,
            "samples": [
                {
                    "id": r.sample_id,
                    "question": r.question,
                    "mode": r.mode,
                    "rerank_hit_rate": r.rerank_hit_rate,
                    "rerank_precision": r.rerank_precision,
                    "context_recall": r.context_recall,
                    "evidence_coverage": r.evidence_coverage,
                    "context_noise_ratio": r.context_noise_ratio,
                    "promote_effect": r.promote_effect,
                    "num_chunks": r.num_chunks,
                    "source_details": [
                        {
                            "book": sd.book,
                            "page_start": sd.page_start,
                            "page_end": sd.page_end,
                            "in_pre_rerank": sd.in_pre_rerank,
                            "in_post_rerank": sd.in_post_rerank,
                            "in_post_promote": sd.in_post_promote,
                        }
                        for sd in r.source_details
                    ],
                    "skip_reason": r.skip_reason,
                    "degraded": r.degraded,
                }
                for r in results
            ],
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)
        print(f"JSON 结果已保存到: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
