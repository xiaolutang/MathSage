"""
Query Rewrite 节点模块。

基于最近 10 轮对话历史 + 当前问题，调用 LLM 重写为独立检索 query。
当无历史对话时直接返回原始 query，无需调用 LLM。
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.agent.prompts.rewrite import rewrite_prompt
from app.config import settings

logger = logging.getLogger(__name__)

# 每轮对话包含一条 Human + 一条 AI 消息
_MESSAGES_PER_TURN = 2

# 最大保留的对话轮数
_MAX_HISTORY_TURNS = 10


def _format_history(history_messages: list[BaseMessage]) -> str:
    """将消息列表格式化为文本历史。

    Args:
        history_messages: 对话历史消息列表（BaseMessage 实例）。

    Returns:
        格式化后的对话历史文本。
    """
    lines = []
    for msg in history_messages:
        if isinstance(msg, HumanMessage):
            lines.append(f"用户：{msg.content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"助手：{msg.content}")
        else:
            lines.append(f"{msg.type}：{msg.content}")
    return "\n".join(lines)


def _extract_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """从消息列表中提取最近 N 轮对话历史（排除最后一条当前 query）。

    取 messages[:-1] 中最近的 _MAX_HISTORY_TURNS 轮（每轮 2 条消息）。

    Args:
        messages: 完整消息列表，最后一条为当前用户查询。

    Returns:
        最近 N 轮的对话历史消息列表。
    """
    if len(messages) <= 1:
        return []

    # 排除最后一条（当前 query），保留之前的历史
    history_all = messages[:-1]

    # 只保留最近 _MAX_HISTORY_TURNS 轮（每轮 _MESSAGES_PER_TURN 条消息）
    max_messages = _MAX_HISTORY_TURNS * _MESSAGES_PER_TURN
    if len(history_all) > max_messages:
        history_all = history_all[-max_messages:]

    return history_all


def _call_llm(prompt: str) -> str:
    """通过 OpenAI 兼容协议调用 LLM。

    使用 config 中的 NEWAPI_BASE_URL 和 LLM_MODEL。

    Args:
        prompt: 完整的 prompt 文本。

    Returns:
        LLM 返回的文本内容。
    """
    from openai import OpenAI

    client = OpenAI(
        api_key=settings.NEWAPI_API_KEY,
        base_url=settings.NEWAPI_BASE_URL,
    )

    response = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=256,
    )

    content = response.choices[0].message.content
    return content.strip() if content else ""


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
    history_messages = _extract_history(messages)

    # 无历史时直接返回原始 query
    if not history_messages:
        logger.debug("无对话历史，直接返回原始 query: %s", original_query)
        return {"rewritten_query": original_query}

    # 格式化历史文本
    history_text = _format_history(history_messages)

    # 使用 rewrite_prompt 生成 prompt
    prompt = rewrite_prompt(history=history_text, query=original_query)

    # 调用 LLM 获取重写结果
    try:
        rewritten = _call_llm(prompt)
        if not rewritten:
            logger.warning("LLM 返回空结果，fallback 到原始 query")
            return {"rewritten_query": original_query}
        logger.info("Query 重写: '%s' → '%s'", original_query, rewritten)
        return {"rewritten_query": rewritten}
    except Exception as e:
        logger.error("LLM 调用失败: %s，fallback 到原始 query", e)
        return {"rewritten_query": original_query}
