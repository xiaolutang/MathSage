"""
Intent 分类节点模块。

使用 LLM 对用户查询进行意图分类，支持 4 种意图：
- math_concept: 数学概念查询（定义、定理、公式说明）
- math_reasoning: 数学推理/证明（解题步骤、推导）
- math_image: 数学图像/图形（函数图像、几何图形）
- out_of_scope: 超出范围（非数学相关问题）

降级策略：
- 空 query → 直接返回 MATH_REASONING，不调用 LLM
- LLM 调用异常 → 降级返回 MATH_REASONING
- JSON 解析失败 → 正则回退提取意图
- 正则也无法提取 → 降级返回 MATH_REASONING
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

from langchain_core.messages import BaseMessage

from app.agent.prompts.intent import intent_prompt
from app.agent.state import IntentEnum
from app.config import settings

logger = logging.getLogger(__name__)

# 默认降级意图
_FALLBACK_INTENT = IntentEnum.MATH_REASONING

# 正则模式：从 LLM 响应中提取 intent 值（JSON 格式）
_INTENT_JSON_PATTERN = re.compile(
    r'"intent"\s*:\s*"(math_concept|math_reasoning|math_image|out_of_scope)"'
)

# 正则模式：从 LLM 响应中提取 intent 值（非 JSON 纯文本格式）
# 宽松匹配：允许意图关键词紧邻中文/标点（如 "是math_concept，" 或 "意图math_reasoning"）
_INTENT_TEXT_PATTERN = re.compile(
    r"(?:^|[\s，。、：:\"'\u4e00-\u9fff]|is\s*)(math_concept|math_reasoning|math_image|out_of_scope)(?:$|[\s，。、：:\"'\u4e00-\u9fff]|\.|\,)"
)

# 正则模式：从 LLM 响应中提取 confidence 值
_CONFIDENCE_PATTERN = re.compile(r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)')

# 纯文本中提取 confidence（如 "置信度0.9" 或 "confidence: 0.9"）
_CONFIDENCE_TEXT_PATTERN = re.compile(r"(?:置信度|confidence)[:\s]*([0-9]*\.?[0-9]+)", re.IGNORECASE)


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
        temperature=0.1,
        max_tokens=256,
    )

    content = response.choices[0].message.content
    return content.strip() if content else ""


def _extract_query(state: dict[str, Any]) -> str:
    """从状态中提取用户查询文本。

    优先使用 original_query，回退到 messages 中最后一条 HumanMessage。

    Args:
        state: AgentState 字典。

    Returns:
        用户查询文本。
    """
    query: str = state.get("original_query", "")
    if query and query.strip():
        return query.strip()

    # 回退：从 messages 中提取最后一条 HumanMessage
    messages: list[BaseMessage] = state.get("messages", [])
    for msg in reversed(messages):
        if msg.type == "human" and msg.content and msg.content.strip():
            return msg.content.strip()

    return ""


def _parse_llm_response(text: str) -> tuple[IntentEnum, float]:
    """解析 LLM 返回的意图分类结果。

    优先尝试 JSON 解析，失败后回退到正则提取。

    Args:
        text: LLM 返回的文本。

    Returns:
        (intent, confidence) 元组。
    """
    # 尝试 JSON 解析
    try:
        # 去除可能的 markdown 代码块包裹
        cleaned = text.strip()
        if cleaned.startswith("```"):
            # 提取 ```json ... ``` 中的内容
            code_block_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, re.DOTALL)
            if code_block_match:
                cleaned = code_block_match.group(1).strip()

        data = json.loads(cleaned)
        intent_str = data.get("intent", "")
        confidence = float(data.get("confidence", 0.0))

        # 验证 intent 是否为合法枚举值
        intent = _resolve_intent(intent_str)
        if intent is not None:
            return intent, _sanitize_confidence(confidence)

        logger.warning("LLM 返回未知意图: %s，回退到正则提取", intent_str)
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        logger.warning("JSON 解析失败: %s，回退到正则提取", e)

    # 正则回退
    return _regex_fallback(text)


def _resolve_intent(intent_str: str) -> IntentEnum | None:
    """将字符串解析为 IntentEnum 成员。

    Args:
        intent_str: 意图字符串。

    Returns:
        IntentEnum 成员或 None。
    """
    intent_str = intent_str.strip().lower()
    for member in IntentEnum:
        if member.value == intent_str:
            return member
    return None


def _sanitize_confidence(value: float) -> float:
    """校验和裁剪 confidence 值。

    确保值在 [0.0, 1.0] 范围内且为有限数。
    异常值回退到 0.0。

    Args:
        value: 原始 confidence 值。

    Returns:
        裁剪后的 confidence 值。
    """
    try:
        if not math.isfinite(value):
            return 0.0
        return max(0.0, min(1.0, value))
    except (TypeError, ValueError):
        return 0.0


def _regex_fallback(text: str) -> tuple[IntentEnum, float]:
    """使用正则从 LLM 响应中提取意图和置信度。

    Args:
        text: LLM 返回的文本。

    Returns:
        (intent, confidence) 元组。正则提取失败时降级为 MATH_REASONING。
    """
    # 优先使用 JSON 格式正则提取
    intent_match = _INTENT_JSON_PATTERN.search(text)
    if not intent_match:
        # 回退到纯文本关键词匹配
        intent_match = _INTENT_TEXT_PATTERN.search(text)

    if intent_match:
        intent_str = intent_match.group(1)
        intent = _resolve_intent(intent_str)
        if intent is not None:
            # 提取 confidence（可选）
            confidence = 0.5  # 正则回退时默认置信度
            # 优先匹配 JSON 格式 confidence
            conf_match = _CONFIDENCE_PATTERN.search(text)
            if conf_match:
                try:
                    confidence = float(conf_match.group(1))
                except ValueError:
                    pass
            else:
                # 回退匹配纯文本 confidence
                conf_match = _CONFIDENCE_TEXT_PATTERN.search(text)
                if conf_match:
                    try:
                        confidence = float(conf_match.group(1))
                    except ValueError:
                        pass
            return intent, _sanitize_confidence(confidence)

    # 完全无法解析，降级
    logger.warning("正则也无法提取意图，降级为 MATH_REASONING")
    return _FALLBACK_INTENT, 0.0


def _format_chunks(chunks: list) -> str:
    """将检索到的文档片段格式化为文本。

    支持 dict、RerankResult 对象等多种格式。

    Args:
        chunks: 检索到的文档片段列表（dict 或 RerankResult）。

    Returns:
        格式化后的文本，每个片段一行。
    """
    if not chunks:
        return ""

    lines = []
    for i, chunk in enumerate(chunks, 1):
        if isinstance(chunk, dict):
            text = chunk.get("text", chunk.get("content", str(chunk)))
        elif hasattr(chunk, "text"):
            # 支持 RerankResult 等带 text 属性的对象
            text = getattr(chunk, "text", str(chunk))
        else:
            text = str(chunk)
        lines.append(f"[{i}] {text}")
    return "\n".join(lines)


def intent_node(state: dict[str, Any]) -> dict[str, Any]:
    """意图分类节点。

    接收 AgentState，结合 query 和检索结果，调用 LLM 进行意图分类。
    在图中的位置：rewrite -> retrieve -> assess -> intent -> generate/reject。
    因此 intent_node 可以利用 retrieved_chunks 辅助判断意图。

    支持降级策略：空消息不调用 LLM，LLM 失败时默认 MATH_REASONING。

    Args:
        state: AgentState 字典，包含 original_query / messages / retrieved_chunks 字段。

    Returns:
        包含 intent 和 intent_confidence 字段的字典。
    """
    query = _extract_query(state)

    # 空消息降级
    if not query:
        logger.debug("空查询，降级为 MATH_REASONING")
        return {
            "intent": _FALLBACK_INTENT,
            "intent_confidence": 0.0,
        }

    # 从 state 中提取检索结果作为辅助信息
    chunks: list = state.get("retrieved_chunks", [])
    chunks_text = _format_chunks(chunks)

    # 构建 prompt
    prompt = intent_prompt(query=query, chunks=chunks_text)

    # 调用 LLM
    try:
        raw_response = _call_llm(prompt)
        if not raw_response:
            logger.warning("LLM 返回空响应，降级为 MATH_REASONING")
            return {
                "intent": _FALLBACK_INTENT,
                "intent_confidence": 0.0,
            }

        intent, confidence = _parse_llm_response(raw_response)
        logger.info(
            "意图分类: query='%s' → intent=%s, confidence=%.2f",
            query[:50],
            intent.value,
            confidence,
        )
        return {
            "intent": intent,
            "intent_confidence": confidence,
        }
    except Exception as e:
        logger.error("LLM 调用失败: %s，降级为 MATH_REASONING", e)
        return {
            "intent": _FALLBACK_INTENT,
            "intent_confidence": 0.0,
        }


def route_after_intent(state: dict[str, Any]) -> str:
    """intent 节点后的路由函数。

    图的流程为 rewrite -> retrieve -> assess -> intent -> generate/reject。
    检索在 intent 之前已完成，因此：
    - math_concept / math_reasoning / math_image → 'generate'（使用检索结果生成回答）
    - out_of_scope → 'reject'（拒绝回答）

    Args:
        state: AgentState 字典，包含 intent 字段。

    Returns:
        路由字符串：'generate' | 'reject'
    """
    intent = state.get("intent")

    if intent == IntentEnum.OUT_OF_SCOPE:
        return "reject"

    # math_concept, math_reasoning, math_image, 以及降级情况都走 generate
    return "generate"
