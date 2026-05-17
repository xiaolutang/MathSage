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
    CHITCHAT = "chitchat"  # 问候/能力询问/闲聊（非知识性交互）
    OUT_OF_SCOPE = "out_of_scope"  # 超出范围（非数学相关问题）
    RETRIEVE_FAILED = "retrieve_failed"  # 检索失败（重试耗尽）


# 拒绝回答消息（供 reject_node 和 intent_node 追问检测共享）
REJECT_MESSAGE = (
    "抱歉，我是一个高中数学教材 AI 助教，只能回答高中数学相关的问题，"
    "包括代数、几何、三角函数、概率统计、微积分基础等。\n\n"
    "如果您有数学方面的问题，欢迎随时提问！"
)

# 检索失败提示（assess-fail 路径，供 reject_node 使用）
RETRIEVE_FAILED_MESSAGE = (
    "抱歉，我没能找到相关的教材内容，请尝试换个方式提问。\n\n"
    "您可以：\n"
    "1. 换一种说法描述问题\n"
    "2. 将问题拆分为更小的部分\n"
    "3. 指定具体的章节或知识点"
)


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
        is_follow_up: 追问检测结果缓存（瞬态，不持久化，首次计算后复用）
        is_retrieve_failed: 检索失败标志（瞬态，不持久化，assess_node 写入）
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
    is_follow_up: Annotated[Optional[bool], "transient"]
    is_retrieve_failed: Annotated[bool, "transient"]
    intent: Optional[IntentEnum]
    intent_confidence: float
    should_retry: bool
    retry_count: int
    answer: str
    citations: List[Citation]
    force_video: Annotated[bool, "transient"]
    needs_video: Annotated[bool, "transient"]
    video_description: Annotated[str, "transient"]


class AgentOutput(TypedDict):
    """API 层输出 DTO，封装 chat.py 需要的字段。

    通过 extract_agent_output() 从 AgentState 中提取，
    chat.py 只读此 DTO，不直接读取 AgentState 内部字段。
    """

    answer: str
    citations: List[Citation]
    rewritten_query: str
    is_retrieve_failed: bool
    retrieved_contexts: List[str]
    intent: Optional[str]
    needs_video: bool
    video_description: str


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
        "is_follow_up": None,
        "is_retrieve_failed": False,
        "intent": None,
        "intent_confidence": 0.0,
        "should_retry": False,
        "retry_count": 0,
        "answer": "",
        "citations": [],
        "force_video": False,
        "needs_video": False,
        "video_description": "",
    }


# ---------------------------------------------------------------------------
# 共享工具函数（从 AgentState 中提取常用信息的权威来源）
# ---------------------------------------------------------------------------


def extract_agent_output(state: dict[str, Any]) -> AgentOutput:
    """从 AgentState 中提取 API 层需要的输出 DTO。

    将 AgentState 内部字段映射为 AgentOutput TypedDict，
    使 chat.py 不直接读取 AgentState 内部字段做业务判断。

    Args:
        state: AgentState 字典。

    Returns:
        AgentOutput 字典，包含 answer, citations, rewritten_query,
        is_retrieve_failed, retrieved_contexts, intent 字段。
    """
    intent_value = state.get("intent")
    intent_str = intent_value.value if isinstance(intent_value, IntentEnum) else intent_value

    # 从 retrieved_chunks 提取纯文本列表作为 retrieved_contexts
    chunks = state.get("retrieved_chunks", [])
    retrieved_contexts = [extract_chunk_text(chunk) for chunk in chunks]

    return {
        "answer": state.get("answer", ""),
        "citations": state.get("citations", []),
        "rewritten_query": state.get("rewritten_query", ""),
        "is_retrieve_failed": state.get("is_retrieve_failed", False),
        "retrieved_contexts": retrieved_contexts,
        "intent": intent_str,
        "needs_video": state.get("needs_video", False),
        "video_description": state.get("video_description", ""),
    }


def extract_query(state: dict[str, Any]) -> str:
    """从 AgentState 中提取用户当前查询文本。

    优先使用 original_query，回退到 messages 中最后一条 HumanMessage。

    Args:
        state: AgentState 字典。

    Returns:
        用户查询文本。
    """
    query: str = state.get("original_query", "")
    if query and query.strip():
        return query.strip()

    messages: list[BaseMessage] = state.get("messages", [])
    for msg in reversed(messages):
        if msg.type == "human" and msg.content and msg.content.strip():
            return msg.content.strip()

    return ""


def format_chunks(chunks: list, empty_fallback: str = "") -> str:
    """将检索到的文档片段格式化为编号文本。

    支持 dict、RerankResult 对象等多种格式。

    Args:
        chunks: 检索到的文档片段列表。
        empty_fallback: 空列表时的返回文本。

    Returns:
        格式化后的文本，每个片段带编号。
    """
    if not chunks:
        return empty_fallback

    lines = []
    for i, chunk in enumerate(chunks, 1):
        text = extract_chunk_text(chunk)
        lines.append(f"[{i}] {text}")

    return "\n".join(lines)


def extract_chunk_text(chunk: Any) -> str:
    """从单个 chunk 中提取文本内容。

    支持 dict、有 text 属性的对象等多种格式。

    Args:
        chunk: 单个文档片段。

    Returns:
        提取到的文本内容。
    """
    if isinstance(chunk, dict):
        return chunk.get("text", chunk.get("content", str(chunk)))
    if hasattr(chunk, "text"):
        return getattr(chunk, "text", str(chunk))
    return str(chunk)


def extract_chunk_texts(chunks: list) -> list[str]:
    """从文档片段列表中提取纯文本列表。

    用于 SSE 推送 retrieved_contexts，不附加编号格式。

    Args:
        chunks: 检索到的文档片段列表。

    Returns:
        文本内容列表。
    """
    return [extract_chunk_text(chunk) for chunk in chunks]


# ---------------------------------------------------------------------------
# 对话历史工具函数
# ---------------------------------------------------------------------------


def extract_history(
    messages: list[BaseMessage],
    max_turns: int = 10,
) -> list[BaseMessage]:
    """从消息列表中提取对话历史（排除最后一条当前 query）。

    取 messages[:-1] 中最近的 max_turns 轮（每轮 2 条消息）。

    Args:
        messages: 完整消息列表，最后一条为当前用户查询。
        max_turns: 最大保留对话轮数。

    Returns:
        对话历史消息列表，按时间顺序排列。
    """
    if len(messages) <= 1:
        return []

    history = messages[:-1]

    max_messages = max_turns * 2
    if len(history) > max_messages:
        history = history[-max_messages:]

    return history


def extract_and_format_history(
    messages: list[BaseMessage],
    max_turns: int = 10,
    human_label: str = "用户",
    ai_label: str = "助手",
) -> str:
    """提取对话历史并格式化为带标签的文本（组合 extract_history + format_history）。

    Args:
        messages: 完整消息列表，最后一条为当前用户查询。
        max_turns: 最大保留对话轮数。
        human_label: 人类消息的标签。
        ai_label: AI 消息的标签。

    Returns:
        格式化后的对话文本。
    """
    history = extract_history(messages, max_turns=max_turns)
    return format_history(history, human_label=human_label, ai_label=ai_label)


def format_history(
    messages: list[BaseMessage],
    human_label: str = "用户",
    ai_label: str = "助手",
) -> str:
    """将消息列表格式化为带标签的对话文本。

    Args:
        messages: 消息列表。
        human_label: 人类消息的标签。
        ai_label: AI 消息的标签。

    Returns:
        格式化后的对话文本。
    """
    if not messages:
        return ""

    lines = []
    for msg in messages:
        if msg.type == "human":
            lines.append(f"{human_label}：{msg.content}")
        elif msg.type == "ai":
            lines.append(f"{ai_label}：{msg.content}")

    return "\n".join(lines)
