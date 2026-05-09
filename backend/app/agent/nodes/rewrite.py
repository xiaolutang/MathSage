"""
Query Rewrite 节点模块。

基于最近 10 轮对话历史 + 当前问题，调用 LLM 重写为独立检索 query。
当无历史对话时直接返回原始 query，无需调用 LLM。
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import BaseMessage

from app.agent.llm import call_llm
from app.agent.prompts.rewrite import rewrite_prompt
from app.agent.state import extract_history, format_history

logger = logging.getLogger(__name__)


def rewrite_node(state: dict[str, Any]) -> dict[str, str]:
    """Query Rewrite 节点。

    基于最近 10 轮对话历史 + 当前问题，调用 LLM 重写为独立检索 query。

    Args:
        state: AgentState 字典，包含 messages、original_query 等字段。

    Returns:
        包含 rewritten_query 字段的字典。
    """
    original_query: str = state.get("original_query", "")
    messages: list[BaseMessage] = state.get("messages", [])
    existing_rewritten: str = state.get("rewritten_query", "")

    # 如果已有 rewritten_query 包含重试策略提示（来自 assess 节点），直接保留
    if existing_rewritten and existing_rewritten != original_query:
        retry_count = state.get("retry_count", 0)
        if retry_count > 0:
            logger.info(
                "保留 assess 重试策略: rewritten_query='%s'", existing_rewritten,
            )
            return {"rewritten_query": existing_rewritten}

    # 提取历史消息（排除最后一条当前 query）
    history_messages = extract_history(messages)

    # 无历史时直接返回原始 query
    if not history_messages:
        logger.debug("无对话历史，直接返回原始 query: %s", original_query)
        return {"rewritten_query": original_query}

    # 格式化历史文本
    history_text = format_history(history_messages, human_label="用户", ai_label="助手")

    # 使用 rewrite_prompt 生成 prompt
    prompt = rewrite_prompt(history=history_text, query=original_query)

    # 调用 LLM 获取重写结果
    try:
        rewritten = call_llm(prompt, temperature=0.3, max_tokens=256)
        if not rewritten:
            logger.warning("LLM 返回空结果，fallback 到原始 query")
            return {"rewritten_query": original_query}
        logger.info("Query 重写: '%s' → '%s'", original_query, rewritten)
        return {"rewritten_query": rewritten}
    except Exception as e:
        logger.error("LLM 调用失败: %s，fallback 到原始 query", e)
        return {"rewritten_query": original_query}
