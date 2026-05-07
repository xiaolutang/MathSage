"""
AgentState 类型定义模块。

定义 LangGraph Agent 所需的状态 TypedDict，包括对话历史、
检索结果、意图识别、答案生成等字段。

设计要点：
- messages 字段使用 Annotated[list, add_messages] reducer，自动合并消息历史
- retrieved_chunks 标记为 transient，不写入 Checkpointer 持久化存储
- retry_count 限制最大检索重试次数为 2
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, List, Optional, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel


class IntentEnum(str, Enum):
    """用户意图枚举。

    用于分类用户查询的意图类型，指导后续处理流程。
    """

    MATH_CONCEPT = "math_concept"  # 数学概念查询（定义、定理、公式）
    MATH_REASONING = "math_reasoning"  # 数学推理/证明（解题步骤、推导）
    MATH_IMAGE = "math_image"  # 数学图像/图形（函数图像、几何图形）
    OUT_OF_SCOPE = "out_of_scope"  # 超出范围（非数学相关问题）


class Citation(BaseModel):
    """引用信息数据模型。

    记录答案中引用的原始文档位置，用于溯源和验证。
    """

    source_book: str  # 来源教材/书籍
    chapter: str  # 章节
    section: str  # 小节
    page: int  # 页码
    chunk_type: str  # 块类型（text, formula, table, image）
    preview: str  # 内容预览文本


class AgentState(TypedDict):
    """LangGraph Agent 状态定义。

    使用 TypedDict + Annotated 模式，与 LangGraph StateGraph 兼容。
    所有字段均有默认值，通过 default_agent_state() 工厂函数创建。

    字段说明：
        messages: 对话消息历史，使用 add_messages reducer 自动合并
        original_query: 用户原始查询文本
        rewritten_query: 经改写优化后的查询
        retrieved_chunks: 检索到的文档片段（瞬态，不持久化）
        retrieval_score: 检索相关度得分
        intent: 意图分类结果
        intent_confidence: 意图识别置信度
        should_retry: 是否需要重试检索
        retry_count: 已重试次数（最大 2）
        answer: 生成的回答文本
        citations: 回答中引用的来源列表
    """

    messages: Annotated[list, add_messages]
    original_query: str
    rewritten_query: str
    retrieved_chunks: Annotated[list, "transient"]
    retrieval_score: float
    intent: Optional[IntentEnum]
    intent_confidence: float
    should_retry: bool
    retry_count: int
    answer: str
    citations: List[Citation]


def default_agent_state(query: str = "") -> dict[str, Any]:
    """创建默认 Agent 状态。

    Args:
        query: 用户初始查询文本，为空时创建空白状态。

    Returns:
        包含所有字段的初始状态字典。
    """
    messages = []
    if query:
        messages.append(HumanMessage(content=query))

    return {
        "messages": messages,
        "original_query": query,
        "rewritten_query": "",
        "retrieved_chunks": [],
        "retrieval_score": 0.0,
        "intent": None,
        "intent_confidence": 0.0,
        "should_retry": False,
        "retry_count": 0,
        "answer": "",
        "citations": [],
    }
