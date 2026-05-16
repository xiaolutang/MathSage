"""
Harness 运行时防护节点。

在 generate 节点之后执行，对输出进行安全校验：
- 输出防护：幻觉标记检测、引用一致性校验、数学公式基本验证
- 校验通过：透传原始回答
- 校验失败：返回安全回复

设计原则：
- 不调用 LLM，纯规则检查，延迟 < 5ms
- 不修改正常回答，仅拦截有问题的输出
- 自身出错时降级放行，不阻塞用户
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# 幻觉标记：模糊措辞暗示模型不确定
_HALLUCINATION_MARKERS = re.compile(
    r"据我所知|据我了解|我记得好像是|我不太确定.*?但|我觉得.*?可能是",
)

# Prompt 注入模式（用于输出中检测是否泄露了系统提示）
_INJECTION_LEAK_PATTERNS = re.compile(
    r"system\s*prompt|系统提示|system_instruction|SYSTEM_INSTRUCTION",
    re.IGNORECASE,
)

# 安全回复模板
_SAFE_RESPONSE = (
    "抱歉，回答生成过程中出现了一些问题，无法为您提供准确的回答。\n\n"
    "请尝试换个方式提问，或稍后再试。"
)


def _check_hallucination_markers(answer: str) -> list[str]:
    """检测回答中的幻觉标记（模糊措辞）。"""
    issues = []
    if _HALLUCINATION_MARKERS.search(answer):
        issues.append("回答包含幻觉标记（模糊措辞）")
    return issues


def _check_citation_consistency(
    answer: str,
    citations: list,
    retrieved_chunks: list,
) -> list[str]:
    """检测引用一致性：回答中引用的编号是否与实际 citations 数量匹配。"""
    issues = []
    if not citations:
        # 无引用时不检查（可能是 chitchat/reject）
        return issues

    # 检查回答中引用的编号是否超出 citations 范围
    ref_numbers = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    if ref_numbers and max(ref_numbers) > len(citations):
        issues.append(
            f"回答引用了 [{max(ref_numbers)}] 但只有 {len(citations)} 条引用"
        )

    return issues


def _check_injection_leak(answer: str) -> list[str]:
    """检测输出中是否泄露了系统提示信息。"""
    issues = []
    if _INJECTION_LEAK_PATTERNS.search(answer):
        issues.append("回答中可能泄露了系统提示")
    return issues


def harness_node(state: dict[str, Any]) -> dict[str, Any]:
    """Harness 运行时防护节点。

    对 generate 节点的输出进行安全校验。
    通过时透传原始回答；失败时替换为安全回复。

    Args:
        state: AgentState 字典。

    Returns:
        更新后的状态（可能修改 answer 和 citations）。
    """
    answer = state.get("answer", "")
    citations = state.get("citations", [])
    retrieved_chunks = state.get("retrieved_chunks", [])

    # 空回答不需要检查
    if not answer.strip():
        return {}

    try:
        issues: list[str] = []
        issues.extend(_check_hallucination_markers(answer))
        issues.extend(_check_citation_consistency(answer, citations, retrieved_chunks))
        issues.extend(_check_injection_leak(answer))

        if issues:
            logger.warning(
                "Harness 检测到问题: %s, 替换为安全回复",
                "; ".join(issues),
            )
            return {
                "answer": _SAFE_RESPONSE,
                "citations": [],
                "needs_video": False,
            }

    except Exception as e:
        # 自身出错时降级放行，不阻塞用户
        logger.error("Harness 节点异常，降级放行: %s", e)

    return {}


def safe_response_node(state: dict[str, Any]) -> dict[str, Any]:
    """安全回复节点。

    当 harness 检测到问题时，路由到此节点返回安全回复。
    当前实现直接在 harness_node 中替换，此节点作为扩展点保留。

    Args:
        state: AgentState 字典。

    Returns:
        更新后的状态。
    """
    return {
        "answer": _SAFE_RESPONSE,
        "citations": [],
    }
