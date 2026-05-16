#!/usr/bin/env python3
"""
L5 引用与可追溯评估脚本。

两层评估：
  Layer 1（规则计算，零 LLM 成本）:
    - Citation Coverage: 有引用标记的样本比例
    - Source Utilization: 被引用的 chunk 数 / 总 chunk 数
    - Citation-Truth Alignment: 引用页码与 golden sources 匹配比例

  Layer 2（LLM 全量审计）:
    - Citation Accuracy: LLM 判定 claim 被引用内容支撑的比例
    - Unsupported Claim Rate: 无引用支撑的 claim 比例

数据获取：调用 /api/chat SSE，同时解析 token/citation/done 三种事件。

用法：
  python scripts/eval_l5.py --dataset evals/golden_dataset_retrieval_v1.json
  python scripts/eval_l5.py --dataset evals/golden_dataset_retrieval_v1.json --verbose
  python scripts/eval_l5.py --dataset evals/golden_dataset_retrieval_v1.json --html evals/l5_report.html
  python scripts/eval_l5.py --dataset evals/golden_dataset_retrieval_v1.json --skip-layer2
"""

from __future__ import annotations

import argparse
import asyncio
import html as html_module
import json
import logging
import re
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

from scripts.eval_shared import load_dataset

logger = logging.getLogger(__name__)

# 模块级正则：问候语过滤（extract_claims / extract_claims_with_citations 共用）
_GREETING_RE = re.compile(
    r"^[\s]*(你好|您好|谢谢|感谢|欢迎|嗨|哈喽|请问|当然|是的|好的|没问题|很乐意|希望)[\s]*$"
)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class CitationMeta:
    """从 SSE citation 事件解析出的结构化引用元数据。"""
    source_book: str
    chapter: str
    section: str
    page: int
    chunk_type: str
    preview: str


@dataclass
class GoldenSource:
    """golden_dataset 中的 retrieval_truth source。"""
    book: str
    page_start: int
    page_end: int
    required: bool = True


@dataclass
class SampleResult:
    """单条样本的 L5 评估结果。"""
    sample_id: str
    question: str
    category: str
    rag_answer: str = ""
    # 原始数据
    citation_markers: list[int] = field(default_factory=list)
    citations: list[CitationMeta] = field(default_factory=list)
    total_chunks: int = 0
    # Layer 1 指标
    citation_coverage: float | None = None
    source_utilization: float | None = None
    citation_truth_alignment: float | None = None
    # Layer 2 指标
    citation_accuracy: float | None = None
    unsupported_claim_rate: float | None = None
    claims_total: int = 0
    claims_supported: int = 0
    claims_unsupported: int = 0
    # 其他
    skip_reason: str | None = None
    sse_errors: list[str] = field(default_factory=list)  # SSE 解析错误记录


# ---------------------------------------------------------------------------
# 数据加载 — load_dataset 复用 eval_shared
# ---------------------------------------------------------------------------


def parse_golden_sources(item: dict) -> list[GoldenSource]:
    """从 golden dataset 条目中解析 retrieval_truth.sources。"""
    truth = item.get("retrieval_truth")
    if not truth or not isinstance(truth, dict):
        return []
    sources_raw = truth.get("sources", [])
    result = []
    for s in sources_raw:
        result.append(GoldenSource(
            book=s.get("book", ""),
            page_start=s.get("page_start", 0),
            page_end=s.get("page_end", 0),
            required=s.get("required", True),
        ))
    return [s for s in result if s.required]


# ---------------------------------------------------------------------------
# Phase 1: 获取 RAG 回答（SSE 流式，含 citation 事件解析）
# ---------------------------------------------------------------------------

async def call_rag_chat_with_citations(
    client: httpx.AsyncClient,
    question: str,
    endpoint: str,
) -> tuple[str, list[str], list[CitationMeta], list[str]]:
    """调用 /api/chat SSE，返回 (answer, contexts, citations, sse_errors)。

    解析三种 SSE 事件：
    - token: 流式回答片段
    - citation: 结构化引用元数据
    - done: 完成，含 retrieved_contexts

    如果有 done 事件但没有 citation 事件，为每个 context 生成 unknown 元数据的 CitationMeta。
    """
    answer_parts: list[str] = []
    contexts: list[str] = []
    citations: list[CitationMeta] = []
    sse_errors: list[str] = []
    has_citation_event = False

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
                    elif event_type == "citation":
                        has_citation_event = True
                        raw_citations = event_data.get("citations", [])
                        for c in raw_citations:
                            citations.append(CitationMeta(
                                source_book=c.get("source_book", ""),
                                chapter=c.get("chapter", ""),
                                section=c.get("section", ""),
                                page=c.get("page", 0),
                                chunk_type=c.get("chunk_type", "text"),
                                preview=c.get("preview", ""),
                            ))
                    elif event_type == "done":
                        ctx = event_data.get("retrieved_contexts", [])
                        if ctx:
                            contexts = [c for c in ctx if c]
                except json.JSONDecodeError:
                    sse_errors.append(f"malformed_sse: {data_str[:80]}")
                    continue
    except Exception as e:
        logger.warning("请求失败 '%s': %s", question[:30], e)
        return "", [], [], [str(e)]

    # Fallback: 如果有 contexts 但没有 citation 事件，生成 unknown 元数据
    if contexts and not has_citation_event:
        for _ in contexts:
            citations.append(CitationMeta(
                source_book="unknown",
                chapter="unknown",
                section="unknown",
                page=0,
                chunk_type="unknown",
                preview="",
            ))

    return "".join(answer_parts), contexts, citations, sse_errors


async def fetch_rag_responses(
    dataset: list[dict],
    endpoint: str,
    concurrency: int = 5,
) -> tuple[list[str], list[list[str]], list[list[CitationMeta]], list[list[str]]]:
    """并发获取所有样本的 RAG 回答、上下文、引用信息和 SSE 错误。"""
    semaphore = asyncio.Semaphore(concurrency)

    async def fetch_one(client: httpx.AsyncClient, question: str) -> tuple[str, list[str], list[CitationMeta], list[str]]:
        async with semaphore:
            return await call_rag_chat_with_citations(client, question, endpoint)

    async with httpx.AsyncClient(timeout=120.0) as client:
        coros = [fetch_one(client, item["question"]) for item in dataset]
        results = await asyncio.gather(*coros)

    answers = [r[0] for r in results]
    contexts = [r[1] for r in results]
    citations = [r[2] for r in results]
    sse_errors_list = [r[3] for r in results]
    return answers, contexts, citations, sse_errors_list


# ---------------------------------------------------------------------------
# Phase 2: Layer 1 — 规则指标（零 LLM 成本）
# ---------------------------------------------------------------------------

def parse_citation_markers(answer: str) -> list[int]:
    """从回答文本中解析 [N] 格式的引用标记。

    支持格式：[1] [2] [10] 等。
    不匹配：[1a] [abc] 等非纯数字格式。

    Returns:
        去重并排序的引用编号列表（1-indexed）。
    """
    if not answer:
        return []
    # 匹配 [数字] 格式，要求方括号内只有数字
    matches = re.findall(r"\[(\d+)\]", answer)
    nums = []
    seen = set()
    for m in matches:
        n = int(m)
        if n not in seen:
            seen.add(n)
            nums.append(n)
    return sorted(nums)


def compute_citation_coverage(results: list[SampleResult]) -> float:
    """Citation Coverage: 有引用标记的样本比例。"""
    if not results:
        return 0.0
    with_citation = sum(1 for r in results if r.citation_markers)
    return with_citation / len(results)


def compute_source_utilization(results: list[SampleResult]) -> float:
    """Source Utilization: 所有样本中，被引用的 chunk 占总 chunk 的比例。

    对每个样本：被引用的 distinct marker 数 / total_chunks。
    然后取所有样本的平均值。
    """
    valid = [r for r in results if r.total_chunks > 0]
    if not valid:
        return 0.0
    ratios = []
    for r in valid:
        # 引用标记中有效的（不超过 total_chunks）
        valid_markers = [m for m in r.citation_markers if 1 <= m <= r.total_chunks]
        ratios.append(len(set(valid_markers)) / r.total_chunks)
    return sum(ratios) / len(ratios)


def _citation_matches_source(citation: CitationMeta, sources: list[GoldenSource]) -> bool:
    """判断单个 citation 是否匹配 golden sources 中的任一个。"""
    for s in sources:
        if (citation.source_book == s.book
                and s.page_start <= citation.page <= s.page_end):
            return True
    return False


def compute_citation_truth_alignment(
    results: list[SampleResult],
    golden_sources_list: list[list[GoldenSource]],
) -> float:
    """Citation-Truth Alignment: 被回答 [N] 标记引用的 citation 与 golden sources 的匹配比例。

    只计算被 [N] 标记引用的 citations（N-1 映射到 citations 列表）。
    未被标记引用的 SSE citation 不计入统计。
    无引用标记时返回 0.0。

    Args:
        results: 样本结果列表
        golden_sources_list: 每个样本对应的 golden sources 列表

    Returns:
        对齐比例，无引用标记时返回 0.0。
    """
    total_citations = 0
    aligned_citations = 0

    for r, sources in zip(results, golden_sources_list):
        if not r.citation_markers or not r.citations:
            continue
        # 只统计被 [N] 引用的 citation
        referenced_indices = set()
        for m in r.citation_markers:
            idx = m - 1
            if 0 <= idx < len(r.citations):
                referenced_indices.add(idx)
        if not referenced_indices:
            continue
        total_citations += len(referenced_indices)
        for idx in referenced_indices:
            if _citation_matches_source(r.citations[idx], sources):
                aligned_citations += 1

    return aligned_citations / total_citations if total_citations > 0 else 0.0


# ---------------------------------------------------------------------------
# Phase 3: Layer 2 — LLM 全量审计
# ---------------------------------------------------------------------------

@dataclass
class Claim:
    """一个 claim 及其引用的 chunk 索引。"""
    text: str
    cited_indices: list[int] = field(default_factory=list)  # 0-indexed chunk indices


def extract_claims(answer: str) -> list[str]:
    """从回答中提取句子级 claim。

    规则：
    1. 按中文句号、英文句号、问号、感叹号分割
    2. 过滤问候语（你好、谢谢等）
    3. 过滤纯引用列表行（以 [1] 开头的列表）
    4. 过滤过短片段（<=4 字符）
    """
    if not answer:
        return []

    # 按标点分句
    parts = re.split(r"[。.？！\n]", answer)

    claims = []
    for part in parts:
        text = part.strip()
        # 过滤短文本
        if len(text) <= 4:
            continue
        # 过滤问候语
        if _GREETING_RE.match(text):
            continue
        # 过滤纯引用列表行（如 "[1] 某某教材第X页"）
        if re.match(r"^[\s]*\[[\d]+\]", text) and len(text) < 30:
            continue
        claims.append(text)

    return claims


def extract_claims_with_citations(answer: str) -> list[Claim]:
    """从回答中提取句子级 claim，并记录每个 claim 引用的 [N] 标记。

    每个 claim 的 cited_indices 为 0-indexed 的 chunk 列表。
    """
    if not answer:
        return []

    # 按标点分句
    parts = re.split(r"([。.？！\n])", answer)

    # 问候语过滤（使用模块级正则）
    greeting_patterns = _GREETING_RE

    claims = []
    # parts 交替为 [文本, 标点, 文本, 标点, ...]
    text_parts = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            text_parts.append(part)
        else:
            # 将标点附加到前一个文本
            if text_parts:
                text_parts[-1] += part

    for text in text_parts:
        text = text.strip()
        if len(text) <= 4:
            continue
        if greeting_patterns.match(text):
            continue
        if re.match(r"^[\s]*\[[\d]+\]", text) and len(text) < 30:
            continue
        # 提取这个 claim 中的引用标记
        markers = re.findall(r"\[(\d+)\]", text)
        cited = sorted(set(int(m) - 1 for m in markers))  # 转 0-indexed
        claims.append(Claim(text=text, cited_indices=cited))

    return claims


async def _judge_claim(
    semaphore: asyncio.Semaphore,
    llm: Any,
    claim: str,
    cited_chunks: list[str],
    claim_index: int,
) -> bool | None:
    """用 LLM 判断单个 claim 是否被引用内容支撑。

    Args:
        semaphore: 并发控制信号量
        llm: LangChain ChatOpenAI 实例
        claim: 待判断的 claim 文本
        cited_chunks: 该 claim 引用的 chunk 文本列表
        claim_index: claim 编号（用于日志）

    Returns:
        True = 支撑, False = 不支撑, None = 判断失败（异常/超时/malformed）
    """
    async with semaphore:
        chunks_text = "\n---\n".join(cited_chunks[:3])  # 最多 3 个 chunk
        prompt = (
            "你是一个评估专家。请判断以下 claim 是否被引用内容所支撑。\n\n"
            f"Claim：{claim}\n\n"
            f"引用内容：\n{chunks_text}\n\n"
            "判断标准：\n"
            "- 如果 claim 中的关键信息可以从引用内容中推导出来，则判定为支撑\n"
            "- 如果 claim 包含引用内容中没有的信息，则判定为不支撑\n"
            "- 数学公式、定理、定义的准确性也需在引用内容中找到依据\n\n"
            "请只输出 '支撑' 或 '不支撑'，不要输出任何其他内容。"
        )

        loop = asyncio.get_event_loop()
        try:
            response = await loop.run_in_executor(None, llm.invoke, prompt)
            text = response.content if hasattr(response, "content") else str(response)
            text = text.strip()
            if "支撑" in text and "不支撑" not in text:
                return True
            elif "不支撑" in text:
                return False
            else:
                # malformed response
                logger.warning("LLM 返回格式异常 (claim %d): %s", claim_index, text[:100])
                return None
        except Exception as e:
            logger.warning("LLM claim 判断失败 (claim %d): %s", claim_index, e)
            return None


async def run_layer2_audit(
    results: list[SampleResult],
    contexts_list: list[list[str]],
    concurrency: int = 5,
) -> None:
    """执行 Layer 2 LLM 全量审计，更新 results 中的 L2 指标。

    使用 per-claim 归因：每个 claim 只用其 [N] 标记对应的 chunks。
    无 [N] 标记的 claim 直接标记为 unsupported，不发给 LLM。
    LLM 异常/超时/malformed 返回 None，从 Citation Accuracy 和 Unsupported Claim Rate 分母中排除。
    """
    from langchain_openai import ChatOpenAI
    from app.config import settings

    llm = ChatOpenAI(
        model="glm-5.1",
        api_key=settings.NEWAPI_API_KEY,
        base_url=settings.NEWAPI_BASE_URL,
    )

    semaphore = asyncio.Semaphore(concurrency)

    async def audit_one_sample(r: SampleResult, contexts: list[str]) -> None:
        claims = extract_claims_with_citations(r.rag_answer)
        if not claims:
            r.citation_accuracy = 1.0
            r.unsupported_claim_rate = 0.0
            r.claims_total = 0
            r.claims_supported = 0
            r.claims_unsupported = 0
            return

        # 分类：有引用标记的 claim 发给 LLM，无标记的标记为 unsupported
        claims_to_judge: list[tuple[int, Claim, list[str]]] = []
        auto_unsupported = 0

        for claim in claims:
            if not claim.cited_indices:
                # 无引用标记的 claim → 直接 unsupported
                auto_unsupported += 1
                continue
            # 过滤越界索引，只保留有效 chunk
            valid_indices = [idx for idx in claim.cited_indices if 0 <= idx < len(contexts)]
            if not valid_indices:
                # 所有引用都越界 → unsupported
                auto_unsupported += 1
                continue
            chunks_for_claim = [contexts[i] for i in valid_indices]
            claims_to_judge.append((len(claims_to_judge), claim, chunks_for_claim))

        # 逐 claim 调 LLM 判断
        tasks = [
            _judge_claim(semaphore, llm, claim.text, chunks, idx)
            for idx, claim, chunks in claims_to_judge
        ]
        judgments = await asyncio.gather(*tasks)

        # 统计结果：None 从分母中排除
        supported = sum(1 for j in judgments if j is True)
        unsupported_from_llm = sum(1 for j in judgments if j is False)
        failed = sum(1 for j in judgments if j is None)  # 异常/超时

        # 总计：auto_unsupported + LLM 判断的（排除 failed）
        total_judged = supported + unsupported_from_llm
        total_unsupported = unsupported_from_llm + auto_unsupported

        r.claims_total = total_judged + auto_unsupported
        r.claims_supported = supported
        r.claims_unsupported = total_unsupported

        if total_judged == 0 and auto_unsupported == 0:
            # 所有 claim 全部 LLM 失败 → 标记为 NaN
            r.citation_accuracy = float("nan")
            r.unsupported_claim_rate = float("nan")
        else:
            r.citation_accuracy = supported / r.claims_total if r.claims_total > 0 else 1.0
            r.unsupported_claim_rate = total_unsupported / r.claims_total if r.claims_total > 0 else 0.0

    coros = [
        audit_one_sample(r, ctx)
        for r, ctx in zip(results, contexts_list)
        if r.skip_reason is None
    ]
    await asyncio.gather(*coros)


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

def _safe_avg(scores: list[float]) -> float:
    valid = [s for s in scores if isinstance(s, (int, float)) and s == s]
    return sum(valid) / len(valid) if valid else float("nan")


def _nan_to_none(value: Any) -> Any:
    """将 float NaN 转换为 None，确保 JSON 序列化为 null。"""
    if isinstance(value, float) and value != value:  # NaN check
        return None
    return value


def print_report(results: list[SampleResult], verbose: bool = False) -> None:
    """输出 console 报告。"""
    print("\n" + "=" * 60)
    print("L5 引用与可追溯评估结果")
    print("=" * 60)

    valid = [r for r in results if r.skip_reason is None]
    print(f"有效样本: {len(valid)} / {len(results)}")

    # Layer 1 指标
    cc_scores = [r.citation_coverage for r in valid if r.citation_coverage is not None]
    su_scores = [r.source_utilization for r in valid if r.source_utilization is not None]
    cta_scores = [r.citation_truth_alignment for r in valid if r.citation_truth_alignment is not None]

    print(f"\n--- Layer 1: 规则指标 ---")
    if cc_scores:
        print(f"  Citation Coverage:         {_safe_avg(cc_scores):.4f} ({len(cc_scores)} valid)")
    if su_scores:
        print(f"  Source Utilization:         {_safe_avg(su_scores):.4f} ({len(su_scores)} valid)")
    if cta_scores:
        print(f"  Citation-Truth Alignment:   {_safe_avg(cta_scores):.4f} ({len(cta_scores)} valid)")

    # Layer 2 指标
    ca_scores = [r.citation_accuracy for r in valid if r.citation_accuracy is not None]
    ucr_scores = [r.unsupported_claim_rate for r in valid if r.unsupported_claim_rate is not None]

    if ca_scores:
        print(f"\n--- Layer 2: LLM 审计 ---")
        print(f"  Citation Accuracy:          {_safe_avg(ca_scores):.4f} ({len(ca_scores)} valid)")
    if ucr_scores:
        print(f"  Unsupported Claim Rate:     {_safe_avg(ucr_scores):.4f} ({len(ucr_scores)} valid)")

    # 按类别分组
    by_category: dict[str, list[SampleResult]] = {}
    for r in valid:
        cat = r.category or "unknown"
        by_category.setdefault(cat, []).append(r)

    if by_category:
        print(f"\n--- 按类别分组 ---")
        for cat in sorted(by_category.keys()):
            items = by_category[cat]
            cc_vals = [r.citation_coverage for r in items if r.citation_coverage is not None and r.citation_coverage == r.citation_coverage]
            parts = [f"n={len(items)}"]
            if cc_vals:
                parts.append(f"CC={_safe_avg(cc_vals):.3f}")
            ca_vals = [r.citation_accuracy for r in items if r.citation_accuracy is not None and r.citation_accuracy == r.citation_accuracy]
            if ca_vals:
                parts.append(f"CA={_safe_avg(ca_vals):.3f}")
            print(f"  {cat}: {', '.join(parts)}")

    if verbose:
        print(f"\n--- 逐条详情 ---")
        for r in results:
            if r.skip_reason:
                print(f"  {r.sample_id} [{r.category}] SKIP ({r.skip_reason})")
            else:
                cc_str = f"{r.citation_coverage:.3f}" if r.citation_coverage is not None and r.citation_coverage == r.citation_coverage else "NaN"
                su_str = f"{r.source_utilization:.3f}" if r.source_utilization is not None and r.source_utilization == r.source_utilization else "NaN"
                cta_str = f"{r.citation_truth_alignment:.3f}" if r.citation_truth_alignment is not None and r.citation_truth_alignment == r.citation_truth_alignment else "NaN"
                ca_str = f"{r.citation_accuracy:.3f}" if r.citation_accuracy is not None and r.citation_accuracy == r.citation_accuracy else "NaN"
                ucr_str = f"{r.unsupported_claim_rate:.3f}" if r.unsupported_claim_rate is not None and r.unsupported_claim_rate == r.unsupported_claim_rate else "NaN"
                print(f"  {r.sample_id} [{r.category}] CC={cc_str} SU={su_str} CTA={cta_str} CA={ca_str} UCR={ucr_str}")


def save_results(
    results: list[SampleResult],
    output_path: Path,
    dataset_path: str,
    endpoint: str,
    elapsed: float,
    layer2_done: bool = False,
) -> None:
    """保存 JSON 结果文件。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    valid = [r for r in results if r.skip_reason is None]

    cc_scores = [r.citation_coverage for r in valid if r.citation_coverage is not None and r.citation_coverage == r.citation_coverage]
    su_scores = [r.source_utilization for r in valid if r.source_utilization is not None and r.source_utilization == r.source_utilization]
    cta_scores = [r.citation_truth_alignment for r in valid if r.citation_truth_alignment is not None and r.citation_truth_alignment == r.citation_truth_alignment]
    ca_scores = [r.citation_accuracy for r in valid if r.citation_accuracy is not None and r.citation_accuracy == r.citation_accuracy]
    ucr_scores = [r.unsupported_claim_rate for r in valid if r.unsupported_claim_rate is not None and r.unsupported_claim_rate == r.unsupported_claim_rate]

    avg_scores: dict[str, Any] = {
        "citation_coverage": _nan_to_none(round(_safe_avg(cc_scores), 4)) if cc_scores else None,
        "source_utilization": _nan_to_none(round(_safe_avg(su_scores), 4)) if su_scores else None,
        "citation_truth_alignment": _nan_to_none(round(_safe_avg(cta_scores), 4)) if cta_scores else None,
        "citation_accuracy": _nan_to_none(round(_safe_avg(ca_scores), 4)) if ca_scores else None,
        "unsupported_claim_rate": _nan_to_none(round(_safe_avg(ucr_scores), 4)) if ucr_scores else None,
    }

    out = {
        "metadata": {
            "dataset": dataset_path,
            "endpoint": endpoint,
            "evaluated_at": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "total_samples": len(results),
            "valid_samples": len(valid),
            "layer2_done": layer2_done,
        },
        "avg_scores": avg_scores,
        "samples": [
            {
                "id": r.sample_id,
                "question": r.question,
                "category": r.category,
                "citation_markers": r.citation_markers,
                "total_chunks": r.total_chunks,
                "num_citations": len(r.citations),
                "citation_coverage": _nan_to_none(r.citation_coverage),
                "source_utilization": _nan_to_none(r.source_utilization),
                "citation_truth_alignment": _nan_to_none(r.citation_truth_alignment),
                "citation_accuracy": _nan_to_none(r.citation_accuracy),
                "unsupported_claim_rate": _nan_to_none(r.unsupported_claim_rate),
                "claims_total": r.claims_total,
                "claims_supported": r.claims_supported,
                "claims_unsupported": r.claims_unsupported,
                "answer_preview": r.rag_answer[:200] if r.rag_answer else "",
                "skip_reason": r.skip_reason,
                "sse_errors": r.sse_errors,
            }
            for r in results
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info("JSON 结果已保存到 %s", output_path)


def generate_html(
    results: list[SampleResult],
    output_path: Path,
    dataset_path: str,
    endpoint: str,
    elapsed: float,
    layer2_done: bool = False,
) -> None:
    """生成 HTML 报告。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid = [r for r in results if r.skip_reason is None]

    def _avg(key: str) -> float | None:
        vals = [getattr(r, key) for r in valid
                if getattr(r, key) is not None and getattr(r, key) == getattr(r, key)]
        return sum(vals) / len(vals) if vals else None

    def _fmt_avg(key: str) -> str:
        v = _avg(key)
        return f"{v:.4f}" if v is not None else "N/A"

    def bar(v: float | None) -> str:
        if v is None:
            return '<div style="color:#999;font-size:12px;">N/A</div>'
        pct = max(0, min(100, v * 100))
        color = "#4caf50" if pct >= 70 else "#ff9800" if pct >= 40 else "#f44336"
        return f'<div style="background:{color};height:18px;width:{pct:.1f}%;border-radius:3px;"></div>'

    # Layer 1 指标行
    l1_rows = ""
    for label, key in [
        ("Citation Coverage", "citation_coverage"),
        ("Source Utilization", "source_utilization"),
        ("Citation-Truth Alignment", "citation_truth_alignment"),
    ]:
        v = _avg(key)
        l1_rows += f'<tr><td>{label}</td><td>{_fmt_avg(key)}</td><td>{bar(v)}</td></tr>'

    # Layer 2 指标行
    l2_rows = ""
    if layer2_done:
        for label, key in [
            ("Citation Accuracy", "citation_accuracy"),
            ("Unsupported Claim Rate", "unsupported_claim_rate"),
        ]:
            v = _avg(key)
            l2_rows += f'<tr><td>{label}</td><td>{_fmt_avg(key)}</td><td>{bar(v)}</td></tr>'

    # 逐条详情
    sample_rows = ""
    for r in valid:
        def _fmt_val(v: float | None) -> str:
            if v is None:
                return "N/A"
            if isinstance(v, float) and v != v:
                return "N/A"
            return f"{v:.3f}"

        cc = _fmt_val(r.citation_coverage)
        su = _fmt_val(r.source_utilization)
        cta = _fmt_val(r.citation_truth_alignment)
        ca = _fmt_val(r.citation_accuracy)
        ucr = _fmt_val(r.unsupported_claim_rate)
        q_short = html_module.escape(r.question[:50] + ("..." if len(r.question) > 50 else ""))
        q_title = html_module.escape(r.question, quote=True)
        sample_rows += (
            f'<tr><td>{html_module.escape(r.sample_id)}</td>'
            f'<td title="{q_title}">{q_short}</td>'
            f'<td>{html_module.escape(r.category)}</td>'
            f'<td>{r.total_chunks}</td>'
            f'<td>{len(r.citation_markers)}</td>'
            f'<td>{cc}</td><td>{su}</td><td>{cta}</td>'
            f'<td>{ca}</td><td>{ucr}</td></tr>'
        )

    l2_section = ""
    if layer2_done:
        l2_section = f"""
        <div class="card"><div class="value">{_fmt_avg("citation_accuracy")}</div><div class="label">Citation Accuracy</div></div>
        <div class="card"><div class="value">{_fmt_avg("unsupported_claim_rate")}</div><div class="label">Unsupported Claim Rate</div></div>
        """

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>L5 引用与可追溯评估报告</title>
<style>
body {{ font-family: -apple-system, "PingFang SC", sans-serif; margin: 20px; background: #fafafa; }}
h1 {{ color: #333; }} h2 {{ color: #555; margin-top: 30px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
th {{ background: #f0f0f0; }}
.summary {{ display: flex; gap: 30px; margin: 15px 0; flex-wrap: wrap; }}
.card {{ background: white; padding: 15px 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.card .value {{ font-size: 24px; font-weight: bold; color: #333; }}
.card .label {{ color: #888; font-size: 14px; }}
</style></head>
<body>
<h1>L5 引用与可追溯评估报告</h1>
<p>评估时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | 数据集: {html_module.escape(dataset_path)} | 耗时: {elapsed:.1f}s</p>

<div class="summary">
  <div class="card"><div class="value">{len(valid)}</div><div class="label">有效样本</div></div>
  <div class="card"><div class="value">{_fmt_avg("citation_coverage")}</div><div class="label">Citation Coverage</div></div>
  <div class="card"><div class="value">{_fmt_avg("source_utilization")}</div><div class="label">Source Utilization</div></div>
  <div class="card"><div class="value">{_fmt_avg("citation_truth_alignment")}</div><div class="label">Citation-Truth Alignment</div></div>
  {l2_section}
</div>

<h2>Layer 1: 规则指标</h2>
<table><tr><th>指标</th><th>值</th><th>可视化</th></tr>{l1_rows}</table>

{"<h2>Layer 2: LLM 审计</h2><table><tr><th>指标</th><th>值</th><th>可视化</th></tr>" + l2_rows + "</table>" if layer2_done else ""}

<h2>逐条详情 ({len(valid)} 条)</h2>
<table><tr>
  <th>ID</th><th>问题</th><th>类别</th><th>Chunks</th><th>引用数</th>
  <th>CC</th><th>SU</th><th>CTA</th><th>CA</th><th>UCR</th>
</tr>{sample_rows}</table>
</body></html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="L5 引用与可追溯评估: Citation Coverage / Source Utilization / Citation-Truth Alignment / Citation Accuracy / Unsupported Claim Rate",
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
    parser.add_argument("--skip-layer2", action="store_true",
                        help="跳过 Layer 2 LLM 审计（只计算规则指标）")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    dataset = load_dataset(Path(args.dataset))
    total = len(dataset)

    print(f"开始 L5 评估: {total} 条, 端点: {args.endpoint}")
    start_time = time.time()

    # Phase 1: 获取 RAG 回答
    print(f"\n[Phase 1/3] 获取 RAG 回答 + citation 事件 (并发={args.concurrency})...")
    rag_answers, rag_contexts, rag_citations, rag_sse_errors = asyncio.run(
        fetch_rag_responses(dataset, args.endpoint, args.concurrency)
    )
    phase1_time = time.time() - start_time
    answered = sum(1 for a in rag_answers if a.strip())
    print(f"  完成: {answered}/{total} 条有回答, 耗时 {phase1_time:.1f}s")

    # Phase 2: Layer 1 规则指标
    print(f"\n[Phase 2/3] Layer 1 规则指标计算...")
    p2_start = time.time()

    results: list[SampleResult] = []
    golden_sources_list: list[list[GoldenSource]] = []

    for i, item in enumerate(dataset):
        r = SampleResult(
            sample_id=item.get("id", f"sample_{i}"),
            question=item["question"],
            category=item.get("category", ""),
            rag_answer=rag_answers[i],
            citations=rag_citations[i],
            total_chunks=len(rag_contexts[i]) if rag_contexts[i] else 0,
            sse_errors=rag_sse_errors[i],
        )

        # 跳过 not_in_textbook 或已有 skip_reason 的条目
        if item.get("not_in_textbook") or item.get("skip_reason"):
            r.skip_reason = item.get("skip_reason", "not_in_textbook")
            results.append(r)
            golden_sources_list.append([])
            continue

        if not rag_answers[i] or not rag_answers[i].strip():
            r.skip_reason = "empty_answer"
        else:
            # 解析引用标记
            r.citation_markers = parse_citation_markers(rag_answers[i])

            # 计算 Layer 1 指标
            r.citation_coverage = 1.0 if r.citation_markers else 0.0

            # Source Utilization
            if r.total_chunks > 0:
                valid_markers = [m for m in r.citation_markers if 1 <= m <= r.total_chunks]
                r.source_utilization = len(set(valid_markers)) / r.total_chunks
            else:
                r.source_utilization = 0.0

        results.append(r)
        golden_sources_list.append(parse_golden_sources(item))

    # 计算 Citation-Truth Alignment（逐样本 + 总体）
    # 只计算被回答中 [N] 标记引用的 citations，而非所有 SSE citation
    for i, r in enumerate(results):
        if r.skip_reason is not None:
            r.citation_truth_alignment = 0.0
            continue
        sources = golden_sources_list[i]
        if not r.citations or not sources:
            r.citation_truth_alignment = 0.0
            continue
        # 只统计被 [N] 引用的 citation（N-1 映射到 citations 列表）
        referenced_citation_indices = set()
        for m in r.citation_markers:
            idx = m - 1  # 1-indexed → 0-indexed
            if 0 <= idx < len(r.citations):
                referenced_citation_indices.add(idx)
        if not referenced_citation_indices:
            r.citation_truth_alignment = 0.0
            continue
        aligned = sum(
            1 for idx in referenced_citation_indices
            if _citation_matches_source(r.citations[idx], sources)
        )
        r.citation_truth_alignment = aligned / len(referenced_citation_indices)

    p2_time = time.time() - p2_start
    print(f"  完成: 耗时 {p2_time:.1f}s")

    # Phase 3: Layer 2 LLM 审计
    layer2_done = False
    if not args.skip_layer2:
        print(f"\n[Phase 3/3] Layer 2 LLM 全量审计 (并发={args.concurrency})...")
        p3_start = time.time()
        try:
            asyncio.run(run_layer2_audit(results, rag_contexts, args.concurrency))
            layer2_done = True
            p3_time = time.time() - p3_start
            print(f"  完成: 耗时 {p3_time:.1f}s")
        except Exception as e:
            print(f"  Layer 2 审计失败: {e}")
    else:
        print(f"\n[Phase 3/3] Layer 2 LLM 审计 — 跳过")

    elapsed = time.time() - start_time

    # 输出报告
    print_report(results, verbose=args.verbose)
    print(f"\n总耗时: {elapsed:.1f}s (Phase1={phase1_time:.0f}s)")

    if args.output:
        save_results(results, Path(args.output), args.dataset, args.endpoint, elapsed, layer2_done)
        print(f"JSON 结果已保存到: {args.output}")

    if args.html:
        generate_html(results, Path(args.html), args.dataset, args.endpoint, elapsed, layer2_done)
        print(f"HTML 报告已保存到: {args.html}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
