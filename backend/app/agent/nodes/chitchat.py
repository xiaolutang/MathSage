"""
Chitchat 节点模块。

处理问候语、能力询问、身份询问等非知识性交互。
返回预设回复，不调用 LLM，不依赖检索结果。

职责：
- 集中管理问候/能力询问的正则模式和预设回复（单一来源）
- 提供 is_chitchat() 供 intent_node 预检调用
- 提供 chitchat_node() 作为图的独立节点
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langfuse import observe

from langchain_core.messages import AIMessage

from app.agent.state import IntentEnum, extract_query

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 正则模式：问候语和能力询问（单一来源，其他模块从这里引用）
# ---------------------------------------------------------------------------

# 问候语：允许后面跟其他内容（如"你好你是谁？"）
_GREETING_RE = re.compile(
    r"^[\s]*(你好呀|你好|嗨|hi|hello|hey|您好呀|您好|早上好|下午好|晚上好|早安|晚安"
    r"|在吗|在不在|在呢|哈喽|哈罗|咯喽)"
    r"([\s,，、.!！？?。]|你好呀|你好|您好)*$",
    re.IGNORECASE,
)

# 能力询问：允许前面有问候语（如"你好你是谁？"）
_CAPABILITY_RE = re.compile(
    r"^[\s]*"
    r"(?:你好呀|你好|嗨|hi|hello|hey|您好呀|您好|哈喽|哈罗)?[\s，,、]*"  # 可选问候前缀
    r"(你(能|会|可以|擅长|是).{0,6}(什么|哪些|嘛|吗|呢|呀|谁)"
    r"|你(是|叫)(什么|谁)"
    r"|介绍(一下|下)?(自己|你自己|你)"
    r"|你能帮我(做|干|解决)什么"
    r"|你有什么(功能|能力|本事)"
    r"|帮我一下"
    r"|你能做什么)"
    r"[\s.?？。！!]*$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 预设回复
# ---------------------------------------------------------------------------

_GREETING_RESPONSE = (
    "你好！我是你的高中数学教材 AI 助教\n\n"
    "我可以帮你解答以下类型的问题：\n"
    "- **数学概念**：定义、定理、公式的解释\n"
    "- **解题推理**：解题步骤、证明过程、公式推导\n"
    "- **图像理解**：函数图像、几何图形相关的问题\n\n"
    "有什么数学问题想问我吗？"
)

_CAPABILITY_RESPONSE = (
    "我是一个**高中数学教材 AI 助教**，专门基于人教版 A 版高中数学教材回答问题。"
    "我能帮你：\n\n"
    "1. **解释概念**：如函数的定义、三角函数的诱导公式等\n"
    "2. **解题步骤**：展示详细的解题或推导过程\n"
    "3. **知识关联**：把不同章节的相关知识点串联起来\n"
    "4. **查证教材**：所有回答都标注引用来源（书名、章节、页码）\n\n"
    "试试问我一个数学问题吧！例如：\n"
    "- 「什么是函数的单调性？」\n"
    "- 「两角和的余弦公式是什么？」\n"
    "- 「如何求等差数列的前 n 项和？」"
)

_DEFAULT_CHITCHAT_RESPONSE = (
    "你好！我是高中数学教材 AI 助教，专门回答高中数学相关问题。\n\n"
    "有什么数学问题想问我吗？"
)


# ---------------------------------------------------------------------------
# 检测函数（供 intent_node 调用）
# ---------------------------------------------------------------------------


def is_chitchat(query: str) -> bool:
    """判断 query 是否为问候/能力询问等非知识性交互。"""
    return bool(_GREETING_RE.match(query) or _CAPABILITY_RE.match(query))


def get_preset_responses() -> list[str]:
    """返回所有预设回复文本列表（供 intent_node 追问检测使用）。"""
    return [_GREETING_RESPONSE, _CAPABILITY_RESPONSE, _DEFAULT_CHITCHAT_RESPONSE]


def _get_preset_response(query: str) -> str | None:
    """返回对应的预设回复，非 chitchat 返回 None。"""
    if _GREETING_RE.match(query):
        return _GREETING_RESPONSE
    if _CAPABILITY_RE.match(query):
        return _CAPABILITY_RESPONSE
    return None


# ---------------------------------------------------------------------------
# 图节点
# ---------------------------------------------------------------------------


@observe(name="chitchat-node")
def chitchat_node(state: dict[str, Any]) -> dict[str, Any]:
    """Chitchat 处理节点。

    对问候/能力询问返回预设回复，不调用 LLM。

    Args:
        state: AgentState 字典。

    Returns:
        更新后的状态字典，包含 messages、answer、citations 字段。
    """
    query = extract_query(state)
    answer = _get_preset_response(query) or _DEFAULT_CHITCHAT_RESPONSE

    logger.info("chitchat 响应: query='%s'", query[:50])

    ai_message = AIMessage(content=answer)

    return {
        "messages": [ai_message],
        "answer": answer,
        "citations": [],
    }
