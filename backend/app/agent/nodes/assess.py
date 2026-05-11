"""
检索质量评估（Assess）节点模块。

评估检索质量（retrieval_score），决定下一步路由：
- score >= threshold → proceed（继续生成答案）
- score < threshold 且 retry_count < MAX_RETRY_COUNT → retry（重试检索，换策略）
- retry_count >= MAX_RETRY_COUNT → fail（放弃检索，返回固定提示）

重试策略：
- 第 1 次重试：在 rewritten_query 后追加同义词扩展提示
- 第 2 次重试：在 rewritten_query 后追加放宽范围提示
"""

from __future__ import annotations

import logging
from typing import Any

from app.agent.state import AgentState, IntentEnum
from app.config import settings
from langfuse import observe

logger = logging.getLogger(__name__)

# fail 时返回给用户的固定提示语
_FAIL_ANSWER = "抱歉，我没能找到相关的教材内容，请尝试换个方式提问。"

# 重试策略提示模板
_SYNONYM_HINT = "（请尝试使用同义词或相关术语扩展搜索）"
_BROADEN_HINT = "（请尝试放宽搜索范围，涵盖更广泛的相关主题）"


@observe(name="assess-node")
def assess_node(state: dict[str, Any]) -> dict[str, Any]:
    """评估检索质量，决定是继续、重试还是放弃。

    根据 retrieval_score 与阈值（RETRIEVAL_SCORE_THRESHOLD）的比较，
    以及 retry_count 是否达到上限（MAX_RETRY_COUNT），做出决策：
    - score >= threshold → proceed（should_retry=False）
    - score < threshold 且 retry_count < MAX_RETRY_COUNT → retry
    - retry_count >= MAX_RETRY_COUNT → fail

    Args:
        state: AgentState 字典，必须包含 retrieval_score、retry_count、
               rewritten_query 等字段。

    Returns:
        更新后的状态字典，包含 should_retry、retry_count 等字段。
        retry 时额外包含 rewritten_query（追加重试策略提示）。
        fail 时额外包含 answer 和 intent。
    """
    score: float = state.get("retrieval_score", 0.0)
    retry_count: int = state.get("retry_count", 0)
    threshold: float = settings.RETRIEVAL_SCORE_THRESHOLD
    max_retry: int = settings.MAX_RETRY_COUNT

    # score 达标 → proceed
    if score >= threshold:
        logger.info(
            "检索质量达标: score=%.4f >= threshold=%.4f，proceed",
            score,
            threshold,
        )
        return {
            "should_retry": False,
            "retry_count": retry_count,
            "is_retrieve_failed": False,
        }

    # score 未达标，检查是否还能重试
    if retry_count < max_retry:
        new_retry_count = retry_count + 1
        rewritten_query: str = state.get("rewritten_query", "") or state.get("original_query", "")

        # 根据重试次数选择策略
        if retry_count == 0:
            # 第 1 次重试：追加同义词扩展提示
            new_query = f"{rewritten_query} {_SYNONYM_HINT}"
            logger.info(
                "检索质量不足: score=%.4f < threshold=%.4f，第 %d 次重试（同义词策略）",
                score,
                threshold,
                new_retry_count,
            )
        else:
            # 第 2 次重试：追加放宽范围提示
            new_query = f"{rewritten_query} {_BROADEN_HINT}"
            logger.info(
                "检索质量不足: score=%.4f < threshold=%.4f，第 %d 次重试（放宽范围策略）",
                score,
                threshold,
                new_retry_count,
            )

        return {
            "should_retry": True,
            "retry_count": new_retry_count,
            "rewritten_query": new_query,
        }

    # 重试次数已用完 → fail
    logger.warning(
        "检索质量不足且重试次数已用尽: score=%.4f, retry_count=%d，放弃检索",
        score,
        retry_count,
    )
    return {
        "should_retry": False,
        "retry_count": retry_count,
        "answer": _FAIL_ANSWER,
        "intent": IntentEnum.RETRIEVE_FAILED,
        "is_retrieve_failed": True,
    }


def route_after_assess(state: dict[str, Any]) -> str:
    """assess 节点后的路由函数。

    根据状态中的 should_retry 和 intent 字段决定下一步路由。

    Args:
        state: AgentState 字典。

    Returns:
        路由字符串：'proceed' | 'retry' | 'fail'
    """
    should_retry: bool = state.get("should_retry", False)

    if should_retry:
        return "retry"

    # 检查是否是失败状态
    intent = state.get("intent")
    if intent == IntentEnum.RETRIEVE_FAILED:
        return "fail"

    return "proceed"
