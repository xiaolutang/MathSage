#!/usr/bin/env python3
"""
L2 检索质量评估脚本（基于 retrieval_truth）。

只评估检索链路是否把正确 source 找出来。
指标：HitRate@K、MRR、NDCG@K、miss case 明细。
不调用 /api/chat，不跑 LLM。

用法：
  python scripts/eval_l2.py --dataset evals/golden_dataset_retrieval_v1.json
  python scripts/eval_l2.py --dataset evals/golden_dataset_retrieval_v1.json --verbose
  python scripts/eval_l2.py --dataset evals/golden_dataset_retrieval_v1.json --html evals/l2_report.html
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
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

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Source:
    book: str
    page_start: int
    page_end: int
    required: bool


@dataclass
class RetrievalTruth:
    mode: str  # ANY | ALL
    sources: list[Source]


@dataclass
class ChunkResult:
    chunk_id: str
    text: str
    score: float
    book: str
    page: int


@dataclass
class SampleResult:
    """单条样本的评估结果。"""
    sample_id: str
    question: str
    mode: str
    hit: bool  # HitRate@5 二值
    p5: float  # P@5
    r5: float  # R@5
    mrr: float  # MRR (0 if no hit)
    ndcg5: float  # NDCG@5
    hit_sources: list[int] = field(default_factory=list)  # 被命中的 source 下标
    miss_sources: list[int] = field(default_factory=list)  # 未命中的 source 下标
    skip_reason: str | None = None  # timeout / service_unavailable / None
    degraded: bool = False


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


def parse_truth(item: dict) -> RetrievalTruth | None:
    rt = item.get("retrieval_truth")
    if rt is None:
        return None
    sources = []
    for s in rt.get("sources", []):
        sources.append(Source(
            book=s["book"],
            page_start=s["page_start"],
            page_end=s["page_end"],
            required=s.get("required", True),
        ))
    return RetrievalTruth(mode=rt.get("mode", "ANY"), sources=sources)


# ---------------------------------------------------------------------------
# API 调用
# ---------------------------------------------------------------------------

def _parse_chunks(data: dict) -> tuple[list[ChunkResult], bool]:
    """解析 API 返回的 chunks。"""
    degraded = data.get("degraded", False)
    chunks = []
    for c in data.get("chunks", []):
        meta = c.get("metadata", {})
        chunks.append(ChunkResult(
            chunk_id=c.get("chunk_id", ""),
            text=c.get("text", ""),
            score=c.get("score", 0.0),
            book=meta.get("book", ""),
            page=int(meta.get("page", 0)),
        ))
    return chunks, degraded


def _classify_error(resp: httpx.Response | None, exc: Exception | None) -> str:
    """根据响应或异常分类错误类型。"""
    if exc is not None:
        if isinstance(exc, httpx.ConnectError):
            return "unreachable"
        if isinstance(exc, httpx.TimeoutException):
            return "timeout"
        return type(exc).__name__
    assert resp is not None
    if resp.status_code == 500:
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        error = body.get("error", "")
        if "retriever_not_initialized" in error:
            return "retriever_not_initialized"
        return "service_unavailable"
    if resp.status_code == 503:
        return "service_unavailable"
    return f"http_{resp.status_code}"


async def call_retrieve_api(
    client: httpx.AsyncClient,
    query: str,
    endpoint: str,
) -> tuple[list[ChunkResult], bool, str | None]:
    """调用 /api/retrieve 端点。"""
    url = f"{endpoint.rstrip('/')}/api/retrieve"
    try:
        resp = await client.post(url, json={"query": query})
    except (httpx.ConnectError, httpx.TimeoutException) as e:
        return [], False, _classify_error(None, e)

    if resp.status_code != 200:
        return [], False, _classify_error(resp, None)

    chunks, degraded = _parse_chunks(resp.json())
    return chunks, degraded, None


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------

def _chunk_hits_source(chunk: ChunkResult, source: Source) -> bool:
    return chunk.book == source.book and source.page_start <= chunk.page <= source.page_end


def compute_metrics(truth: RetrievalTruth, chunks: list[ChunkResult]) -> dict[str, Any]:
    top5 = chunks[:5]
    mode = truth.mode

    if mode == "ALL":
        return _compute_all_metrics(truth, top5)
    else:  # ANY
        return _compute_any_metrics(truth, top5)


def _compute_any_metrics(truth: RetrievalTruth, top5: list[ChunkResult]) -> dict[str, Any]:
    sources = truth.sources  # ANY mode: all sources count
    total_sources = len(sources)
    if total_sources == 0:
        return {"hit": False, "p5": 0.0, "r5": 0.0, "mrr": 0.0, "ndcg5": 0.0,
                "hit_sources": [], "miss_sources": []}

    # 每个 chunk 命中了哪些 source
    hit_source_set: set[int] = set()
    hit_chunk_count = 0
    first_hit_rank = 0

    for i, chunk in enumerate(top5):
        rank = i + 1
        chunk_hit = False
        for si, source in enumerate(sources):
            if _chunk_hits_source(chunk, source):
                chunk_hit = True
                hit_source_set.add(si)
        if chunk_hit:
            hit_chunk_count += 1
            if first_hit_rank == 0:
                first_hit_rank = rank

    hit = len(hit_source_set) > 0
    p5 = hit_chunk_count / 5
    r5 = len(hit_source_set) / total_sources
    mrr = 1.0 / first_hit_rank if first_hit_rank > 0 else 0.0

    # NDCG@5 (ANY: all sources are required)
    ndcg5 = _compute_ndcg(sources, top5)

    miss = [i for i in range(total_sources) if i not in hit_source_set]
    return {"hit": hit, "p5": p5, "r5": r5, "mrr": mrr, "ndcg5": ndcg5,
            "hit_sources": sorted(hit_source_set), "miss_sources": miss}


def _compute_all_metrics(truth: RetrievalTruth, top5: list[ChunkResult]) -> dict[str, Any]:
    required_sources = [s for s in truth.sources if s.required]
    total_required = len(required_sources)
    if total_required == 0:
        # 没有 required source → 完美
        return {"hit": True, "p5": 0.0, "r5": 1.0, "mrr": 0.0, "ndcg5": 1.0,
                "hit_sources": [], "miss_sources": []}

    hit_source_set: set[int] = set()  # index within required_sources
    hit_chunk_count = 0
    first_hit_rank = 0

    for i, chunk in enumerate(top5):
        rank = i + 1
        chunk_hit = False
        for si, source in enumerate(required_sources):
            if _chunk_hits_source(chunk, source):
                chunk_hit = True
                hit_source_set.add(si)
        if chunk_hit:
            hit_chunk_count += 1
            if first_hit_rank == 0:
                first_hit_rank = rank

    hit = len(hit_source_set) == total_required
    p5 = hit_chunk_count / 5
    r5 = len(hit_source_set) / total_required
    mrr = 1.0 / first_hit_rank if first_hit_rank > 0 else 0.0
    ndcg5 = _compute_ndcg(required_sources, top5)

    miss = [i for i in range(total_required) if i not in hit_source_set]
    return {"hit": hit, "p5": p5, "r5": r5, "mrr": mrr, "ndcg5": ndcg5,
            "hit_sources": sorted(hit_source_set), "miss_sources": miss}


def _compute_ndcg(sources: list[Source], top5: list[ChunkResult]) -> float:
    """NDCG@5 计算。

    rel_i = 1 if chunk_i hits a source not yet hit by earlier chunks.
    IDCG = sum(1/log2(i+1)) for i=1..min(len(sources), 5).
    """
    n_required = len(sources)
    if n_required == 0:
        return 1.0

    # DCG
    hit_set: set[int] = set()
    dcg = 0.0
    for i, chunk in enumerate(top5):
        rank = i + 1
        found_new = False
        for si, source in enumerate(sources):
            if si not in hit_set and _chunk_hits_source(chunk, source):
                found_new = True
                hit_set.add(si)
        if found_new:
            dcg += 1.0 / math.log2(rank + 1)

    # IDCG
    ideal_count = min(n_required, 5)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_count))

    if idcg == 0:
        return 0.0
    return dcg / idcg


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _build_stats(results: list[SampleResult], fail_fast: bool = False) -> dict[str, Any]:
    """从结果列表构建汇总统计。"""
    skip_count = sum(1 for r in results if r.skip_reason is not None)
    degraded_count = sum(1 for r in results if r.degraded)
    valid = [r for r in results if r.skip_reason is None and not r.degraded]

    stats: dict[str, Any] = {
        "total_samples": len(results),
        "valid_samples": len(valid),
        "skip_count": skip_count,
        "degraded_count": degraded_count,
        "fail_fast": fail_fast,
    }

    if valid:
        stats["hit_rate_at_5"] = sum(1 for r in valid if r.hit) / len(valid)
        stats["p5"] = sum(r.p5 for r in valid) / len(valid)
        stats["r5"] = sum(r.r5 for r in valid) / len(valid)
        stats["mrr"] = sum(r.mrr for r in valid) / len(valid)
        stats["ndcg5"] = sum(r.ndcg5 for r in valid) / len(valid)

        any_results = [r for r in valid if r.mode == "ANY"]
        all_results = [r for r in valid if r.mode == "ALL"]
        if any_results:
            stats["any_mode"] = {
                "count": len(any_results),
                "hit_rate_at_5": sum(1 for r in any_results if r.hit) / len(any_results),
                "p5": sum(r.p5 for r in any_results) / len(any_results),
                "r5": sum(r.r5 for r in any_results) / len(any_results),
                "mrr": sum(r.mrr for r in any_results) / len(any_results),
                "ndcg5": sum(r.ndcg5 for r in any_results) / len(any_results),
            }
        if all_results:
            stats["all_mode"] = {
                "count": len(all_results),
                "hit_rate_at_5": sum(1 for r in all_results if r.hit) / len(all_results),
                "p5": sum(r.p5 for r in all_results) / len(all_results),
                "r5": sum(r.r5 for r in all_results) / len(all_results),
                "mrr": sum(r.mrr for r in all_results) / len(all_results),
                "ndcg5": sum(r.ndcg5 for r in all_results) / len(all_results),
            }

    return stats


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


def _make_sample_result(
    sid: str,
    question: str,
    truth: RetrievalTruth,
    chunks: list[ChunkResult],
    degraded: bool,
    error: str | None,
) -> SampleResult:
    """根据 API 返回结果构造 SampleResult。"""
    if error in ("timeout", "service_unavailable"):
        return SampleResult(
            sample_id=sid, question=question, mode=truth.mode,
            hit=False, p5=0, r5=0, mrr=0, ndcg5=0,
            skip_reason=error,
        )
    # 致命错误（unreachable / retriever_not_initialized）
    if error is not None:
        return SampleResult(
            sample_id=sid, question=question, mode=truth.mode,
            hit=False, p5=0, r5=0, mrr=0, ndcg5=0,
        )
    # 成功
    metrics = compute_metrics(truth, chunks)
    return SampleResult(
        sample_id=sid, question=question, mode=truth.mode,
        hit=metrics["hit"], p5=metrics["p5"], r5=metrics["r5"],
        mrr=metrics["mrr"], ndcg5=metrics["ndcg5"],
        hit_sources=metrics["hit_sources"],
        miss_sources=metrics["miss_sources"],
        degraded=degraded,
    )


async def run_evaluation(
    dataset: list[dict],
    endpoint: str,
    timeout: float = 5.0,
    concurrency: int = 2,
) -> tuple[list[SampleResult], dict[str, Any]]:
    """运行 L2 评估（并发）。"""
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
    ) -> tuple[int, SampleResult] | None:
        """评估单条样本。返回 (原始顺序, 结果) 或 None（被取消）。"""
        if fail_fast_event.is_set():
            return None
        async with semaphore:
            if fail_fast_event.is_set():
                return None

            chunks, degraded, error = await call_retrieve_api(client, question, endpoint)

            if error in ("unreachable", "retriever_not_initialized"):
                fail_fast_event.set()

            if error in ("timeout", "service_unavailable"):
                logger.warning("跳过 %s: %s", sid, error)

            result = _make_sample_result(sid, question, truth, chunks, degraded, error)
            return (order, result)

    async with httpx.AsyncClient(timeout=timeout) as client:
        coros = [
            evaluate_one(client, i, sid, question, truth)
            for i, (sid, question, truth) in enumerate(tasks)
        ]
        raw_results = await asyncio.gather(*coros)

    # 过滤被取消的，按原始顺序排列
    results = [item for item in raw_results if item is not None]
    results.sort(key=lambda x: x[0])
    ordered = [r for _, r in results]

    if fail_fast_event.is_set():
        print("\n致命错误: API 不可达或 retriever 未初始化，部分请求被取消。", file=sys.stderr)

    return ordered, _build_stats(ordered, fail_fast_event.is_set())


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def print_report(results: list[SampleResult], stats: dict, verbose: bool = False) -> None:
    print("\n" + "=" * 60)
    print("L2 检索质量评估结果 (retrieval_truth)")
    print("=" * 60)
    print(f"有效样本: {stats.get('valid_samples', 0)}")
    print(f"跳过样本: {stats.get('skip_count', 0)}")
    print(f"降级样本: {stats.get('degraded_count', 0)}")

    if stats.get("fail_fast"):
        print("\n!!! 评估因致命错误提前终止 !!!")

    if "hit_rate_at_5" in stats:
        print(f"\n--- 总体指标 ---")
        print(f"  HitRate@5: {stats['hit_rate_at_5']:.4f}")
        print(f"  P@5:       {stats['p5']:.4f}")
        print(f"  R@5:       {stats['r5']:.4f}")
        print(f"  MRR:       {stats['mrr']:.4f}")
        print(f"  NDCG@5:    {stats['ndcg5']:.4f}")

    if "any_mode" in stats:
        m = stats["any_mode"]
        print(f"\n--- ANY 模式 ({m['count']} 题) ---")
        print(f"  HitRate@5: {m['hit_rate_at_5']:.4f}")
        print(f"  P@5:       {m['p5']:.4f}")
        print(f"  R@5:       {m['r5']:.4f}")
        print(f"  MRR:       {m['mrr']:.4f}")
        print(f"  NDCG@5:    {m['ndcg5']:.4f}")

    if "all_mode" in stats:
        m = stats["all_mode"]
        print(f"\n--- ALL 模式 ({m['count']} 题) ---")
        print(f"  HitRate@5: {m['hit_rate_at_5']:.4f}")
        print(f"  P@5:       {m['p5']:.4f}")
        print(f"  R@5:       {m['r5']:.4f}")
        print(f"  MRR:       {m['mrr']:.4f}")
        print(f"  NDCG@5:    {m['ndcg5']:.4f}")

    # 未命中样本
    misses = [r for r in results if r.skip_reason is None and not r.degraded and not r.hit]
    if misses:
        print(f"\n--- 未命中样本 ({len(misses)} 条) ---")
        for r in misses:
            print(f"  {r.sample_id}: {r.question[:50]}... [mode={r.mode}, miss_sources={r.miss_sources}]")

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

    # verbose: 每条样本详情
    if verbose:
        print(f"\n--- 逐条详情 ---")
        for r in results:
            if r.skip_reason:
                print(f"  {r.sample_id} [{r.mode}] SKIP ({r.skip_reason})")
            else:
                status = "HIT" if r.hit else "MISS"
                deg = " [degraded]" if r.degraded else ""
                print(f"  {r.sample_id} [{r.mode}] {status}{deg} "
                      f"HR={int(r.hit)} P={r.p5:.2f} R={r.r5:.2f} "
                      f"MRR={r.mrr:.3f} NDCG={r.ndcg5:.3f} "
                      f"hit_src={r.hit_sources} miss_src={r.miss_sources}")


def generate_html_report(results: list[SampleResult], stats: dict, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid = [r for r in results if r.skip_reason is None and not r.degraded]
    misses = [r for r in valid if not r.hit]
    skips = [r for r in results if r.skip_reason]
    degraded = [r for r in results if r.degraded]

    def bar(value: float, total: float = 1.0) -> str:
        pct = max(0, min(100, value / total * 100))
        color = "#4caf50" if pct >= 70 else "#ff9800" if pct >= 40 else "#f44336"
        return f'<div style="background:{color};height:18px;width:{pct:.1f}%;border-radius:3px;"></div>'

    # 指标行
    metric_rows = ""
    if "hit_rate_at_5" in stats:
        for label, key in [("HitRate@5", "hit_rate_at_5"), ("P@5", "p5"),
                           ("R@5", "r5"), ("MRR", "mrr"), ("NDCG@5", "ndcg5")]:
            v = stats.get(key, 0)
            metric_rows += f"""<tr><td>{label}</td><td>{v:.4f}</td><td>{bar(v)}</td></tr>"""

    # 模式分组
    mode_rows = ""
    for mode_name, mode_key in [("ANY", "any_mode"), ("ALL", "all_mode")]:
        m = stats.get(mode_key)
        if m:
            mode_rows += f"""<tr><td colspan="3" style="font-weight:bold;background:#f5f5f5;">
                {mode_name} 模式 ({m['count']} 题)</td></tr>"""
            for label, key in [("HitRate@5", "hit_rate_at_5"), ("P@5", "p5"),
                               ("R@5", "r5"), ("MRR", "mrr"), ("NDCG@5", "ndcg5")]:
                v = m.get(key, 0)
                mode_rows += f"""<tr><td>&nbsp;&nbsp;{label}</td><td>{v:.4f}</td><td>{bar(v)}</td></tr>"""

    # 未命中列表
    miss_rows = ""
    for r in misses[:50]:
        miss_rows += f"""<tr><td>{r.sample_id}</td><td>{r.question[:60]}</td>
            <td>{r.mode}</td><td>{r.miss_sources}</td></tr>"""

    # 跳过/降级列表
    skip_rows = ""
    for r in skips:
        skip_rows += f"""<tr><td>{r.sample_id}</td><td>{r.skip_reason}</td></tr>"""
    for r in degraded:
        skip_rows += f"""<tr><td>{r.sample_id}</td><td>degraded</td></tr>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"><title>L2 检索质量评估报告</title>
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
<h1>L2 检索质量评估报告</h1>
<p>评估时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
<div class="summary">
  <div class="card"><div class="value">{stats.get('valid_samples', 0)}</div><div class="label">有效样本</div></div>
  <div class="card"><div class="value">{stats.get('skip_count', 0)}</div><div class="label">跳过</div></div>
  <div class="card"><div class="value">{stats.get('degraded_count', 0)}</div><div class="label">降级</div></div>
</div>

<h2>总体指标</h2>
<table><tr><th>指标</th><th>值</th><th>进度</th></tr>{metric_rows}</table>

<h2>按模式分组</h2>
<table><tr><th>模式</th><th>值</th><th>进度</th></tr>{mode_rows}</table>

<h2>未命中样本 ({len(misses)} 条)</h2>
<table><tr><th>ID</th><th>问题</th><th>模式</th><th>缺失 source 下标</th></tr>{miss_rows}</table>

{"<h2>跳过/降级样本</h2><table><tr><th>ID</th><th>原因</th></tr>" + skip_rows + "</table>" if skip_rows else ""}

</body></html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info("HTML 报告已保存到 %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="L2 检索质量评估 (基于 retrieval_truth)",
    )
    parser.add_argument("--dataset", type=str, required=True,
                        help="golden_dataset_retrieval_v1.json 路径")
    parser.add_argument("--endpoint", type=str, default="http://localhost:8000",
                        help="检索 API 端点 (默认: http://localhost:8000)")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="单次请求超时秒数 (默认: 30)")
    parser.add_argument("--concurrency", type=int, default=2,
                        help="并发请求数 (默认: 2, 设为 1 则串行)")
    parser.add_argument("--html", type=str, default=None,
                        help="HTML 报告输出路径")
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

    print(f"开始 L2 评估: {len(dataset)} 条数据集, 端点: {args.endpoint}, 并发: {args.concurrency}")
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
                    "hit": r.hit,
                    "p5": r.p5,
                    "r5": r.r5,
                    "mrr": r.mrr,
                    "ndcg5": r.ndcg5,
                    "hit_sources": r.hit_sources,
                    "miss_sources": r.miss_sources,
                    "skip_reason": r.skip_reason,
                    "degraded": r.degraded,
                }
                for r in results
            ],
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)
        print(f"JSON 结果已保存到: {output_path}")

    # 保存 HTML
    if args.html:
        generate_html_report(results, stats, Path(args.html))
        print(f"HTML 报告已保存到: {args.html}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
