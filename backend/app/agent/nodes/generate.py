"""
Generate 节点和 Reject 节点模块。

generate_node（同步，非流式 fallback）:
  使用 LLM 基于检索到的上下文和对话历史生成回答。
  4 通道 prompt: System Prompt / Retrieved Context / Conversation History / Current Query
  输出更新 AgentState 的 messages（追加 AI 回复）、answer、citations 字段。

generate_node_stream（异步，流式，B040 新增）:
  异步版本 generate 节点，使用 async_call_llm_stream 流式调用 LLM。
  LangGraph 的 astream_events 会捕获内部的 LLM 流式调用，
  以 on_chat_model_stream 事件形式暴露给 API 层的 SSE 生成器。
  节点函数本身收集完整 answer 后构建返回状态。

reject_node:
  处理 out_of_scope 意图，返回固定的拒绝消息，不调用 LLM。

数据链路：
  Chroma dense → BM25 → HybridResult → RerankResult
  RerankResult.metadata 包含 chunk 元数据（book/chapter/section/page/chunk_type）。

降级策略:
  - LLM 调用异常 → 返回友好错误消息
  - LLM 返回空字符串 → 返回提示消息
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import AIMessage

from app.agent.llm import call_llm_messages
from app.agent.prompts.system import SYSTEM_INSTRUCTION
from app.agent.state import Citation, extract_chunk_text, extract_query, format_chunks, REJECT_MESSAGE, RETRIEVE_FAILED_MESSAGE, extract_history, IntentEnum
from app.config import settings
from langfuse import observe

logger = logging.getLogger(__name__)

# LLM 调用失败时的友好错误消息
_ERROR_FALLBACK_ANSWER = "抱歉，生成回答时遇到了问题，请稍后再试。"

# LLM 返回空内容时的提示
_EMPTY_RESPONSE_ANSWER = "抱歉，未能生成有效回答，请尝试换个方式提问。"


# ---------------------------------------------------------------------------
# 视频需求评估
# ---------------------------------------------------------------------------

# 复杂度标记：出现这些关键词说明内容较复杂
_COMPLEXITY_KEYWORDS = re.compile(
    r"证明|推导|步骤|因此|综上|由此可得|我们可以|分步|首先.*?然后|"
    r"单调性|极值|最值|不等式|恒成立|"
    r"sin|cos|tan|log|ln|lim|∫|∑|∏|"
    r"\$.*?\$",
)

# 公式密度阈值：回答中 LaTeX 公式数量
_FORMULA_DENSITY_THRESHOLD = 3

_LATEX_FORMULA = re.compile(r"\$[^$]+\$")


def _evaluate_video_need(
    answer: str,
    query: str,
    force_video: bool,
) -> tuple[bool, str]:
    """评估是否需要生成视频。

    Args:
        answer: AI 生成的回答。
        query: 用户原始问题。
        force_video: 是否由用户主动要求。

    Returns:
        (needs_video, video_description) 元组。
    """
    if force_video:
        return True, query

    # 基于规则的复杂度评估
    formula_count = len(_LATEX_FORMULA.findall(answer))
    has_complex_keywords = bool(_COMPLEXITY_KEYWORDS.search(answer))

    if formula_count >= _FORMULA_DENSITY_THRESHOLD and has_complex_keywords:
        # 从问题中提取视频描述
        return True, query

    return False, ""



def _get_chunk_metadata(chunk: Any) -> dict[str, Any] | None:
    """从 chunk 对象中提取元数据字典。

    统一解析 dict / RerankResult / HybridResult 等格式，
    输出标准化的 source_book/chapter/section/page/chunk_type/text 字典。
    文本提取复用 state.extract_chunk_text。

    Args:
        chunk: 文档片段对象。

    Returns:
        标准化元数据字典，或 None（无法提取时）。
    """
    # 统一解析为 meta_dict
    meta: dict[str, Any]

    if isinstance(chunk, dict):
        meta = chunk
    elif hasattr(chunk, "metadata") and isinstance(chunk.metadata, dict):
        meta = chunk.metadata
    elif hasattr(chunk, "source_book") or hasattr(chunk, "book"):
        meta = {
            "book": getattr(chunk, "source_book", getattr(chunk, "book", "未知来源")),
            "chapter": getattr(chunk, "chapter", "未知章节"),
            "section": getattr(chunk, "section", "未知小节"),
            "page": getattr(chunk, "page", 0),
            "chunk_type": getattr(chunk, "chunk_type", "text"),
        }
    elif hasattr(chunk, "text"):
        meta = {}
    else:
        return None

    return {
        "source_book": meta.get("source_book", meta.get("book", "未知来源")),
        "chapter": meta.get("chapter", "未知章节"),
        "section": meta.get("section", "未知小节"),
        "page": meta.get("page", 0),
        "chunk_type": meta.get("chunk_type", "text"),
        "text": extract_chunk_text(chunk),
    }


def _extract_citations(chunks: list) -> list[Citation]:
    """从检索到的文档片段中提取引用信息。

    支持 dict、RerankResult、HybridResult 等多种格式。
    真实数据链路中字段名映射：book → source_book。

    Args:
        chunks: 检索到的文档片段列表。

    Returns:
        Citation 对象列表。
    """
    citations = []

    for chunk in chunks:
        meta = _get_chunk_metadata(chunk)
        if meta is None:
            continue

        preview = meta.get("text", "")
        if len(preview) > 200:
            preview = preview[:200] + "..."

        citations.append(
            Citation(
                source_book=str(meta.get("source_book", "未知来源")),
                chapter=str(meta.get("chapter", "未知章节")),
                section=str(meta.get("section", "未知小节")),
                page=int(meta.get("page", 0)),
                chunk_type=str(meta.get("chunk_type", "text")),
                preview=str(preview),
            )
        )

    return citations


def _build_messages(state: dict[str, Any]) -> tuple[list[dict], list]:
    """从 AgentState 组装标准多轮 messages 列表。

    输出 OpenAI chat.completions 原生格式（list[dict]），包含：
    - system message: 角色指令、核心约束、输出格式、引用规范
    - 历史消息: user/assistant 交替注入
    - 当前 user message: content array 分离参考资料和用户问题

    Args:
        state: AgentState 字典。

    Returns:
        (messages 列表, retrieved_chunks 列表) 元组。
    """
    query = extract_query(state)
    chunks: list = state.get("retrieved_chunks", [])
    state_messages: list = state.get("messages", [])

    # 1. system message: 角色指令 + 核心约束 + 输出格式 + 引用规范 + 场景边界约束
    # 根据是否有检索结果决定使用追问模式约束还是标准约束
    has_context = bool(chunks)
    has_history = bool(state_messages and len(state_messages) > 1)
    system_text = SYSTEM_INSTRUCTION + "\n\n" + _build_constraint_section(has_context, has_history)

    messages: list[dict] = [
        {"role": "system", "content": system_text},
    ]

    # 2. 历史消息注入（排除最后一条当前 query，取最近 max_turns 轮）
    history = extract_history(state_messages, max_turns=settings.MAX_HISTORY_TURNS)
    for msg in history:
        if msg.type == "human":
            messages.append({"role": "user", "content": msg.content})
        elif msg.type == "ai":
            messages.append({"role": "assistant", "content": msg.content})

    # 3. 当前 user message: content array 分离参考资料和问题
    chunks_text = format_chunks(chunks, "（未检索到相关教材内容。）")
    user_content: list[dict] = [
        {"type": "text", "text": f"参考资料：\n{chunks_text}"},
        {"type": "text", "text": f"问题：{query}"},
    ]
    messages.append({"role": "user", "content": user_content})

    return messages, chunks


def _build_constraint_section(has_retrieved_context: bool, has_history: bool) -> str:
    """构建核心约束文本。

    Args:
        has_retrieved_context: 是否有检索到的上下文。
        has_history: 是否有对话历史。

    Returns:
        约束部分文本。
    """
    is_followup_mode = has_history and not has_retrieved_context

    if is_followup_mode:
        return """## 核心约束（追问模式）

用户正在基于之前的对话进行追问。虽然本次检索未返回新的教材内容，但对话历史中已包含充分的讨论上下文。

1. **基于对话历史回答**：根据之前的对话内容，直接回答用户的追问。你之前已经给出了基于教材的回答，现在需要针对追问做补充或解释。
2. **保持上下文连贯**：你的回答必须体现对之前讨论的理解，不能当作独立新问题处理。
3. **引用之前的来源**：如果之前提到了引用编号，继续使用相同的编号。
4. **常见追问类型处理**：
   - "举个例子" → 基于之前讨论的概念给出具体例子
   - "详细说说/再解释" → 对之前的回答做更详细的展开
   - "确认/对吗" → 确认或纠正之前给出的内容
   - "补充" → 在之前回答基础上补充相关信息
   - 代词追问（"它"、"这个"）→ 根据上下文消解代词后回答"""
    else:
        return """## 核心约束（必须遵守）

1. **仅使用检索到的教材内容**：你的回答中每一个事实、定义、定理、公式、解题步骤都必须能在「参考资料」中找到依据。
2. **禁止引入外部知识**：不要使用参考资料中未提及的概念、定理或公式，即使你认为自己知道。
3. **逐条对应**：每个重要论断后紧跟引用编号 [1]、[2] 等，指向提供该信息的教材片段。
4. **不足时明确说明**：如果检索到的内容不足以完整回答问题，只回答有依据的部分，并明确告知"以上内容基于检索到的教材片段，可能不够完整"。"""


@observe(name="generate-node")
def generate_node(state: dict[str, Any]) -> dict[str, Any]:
    """答案生成节点。

    接收 AgentState，使用 4 通道 prompt（system / context / history / query）
    调用 LLM 生成回答，并从 retrieved_chunks 提取 citation 信息。

    Args:
        state: AgentState 字典，包含 messages、retrieved_chunks、original_query 等字段。

    Returns:
        更新后的状态字典，包含 messages（追加 AI 回复）、answer、citations 字段。
    """
    messages, chunks = _build_messages(state)

    # 调用 LLM（标准多轮 messages 格式）
    try:
        llm_response = call_llm_messages(messages)

        if not llm_response:
            logger.warning("LLM 返回空响应")
            answer = _EMPTY_RESPONSE_ANSWER
        else:
            answer = llm_response

    except Exception as e:
        logger.error("LLM 调用失败: %s", e)
        answer = _ERROR_FALLBACK_ANSWER

    # 提取引用信息
    citations = _extract_citations(chunks)

    # 构建输出
    ai_message = AIMessage(content=answer)

    # 视频需求评估
    needs_video, video_description = _evaluate_video_need(
        answer, extract_query(state), state.get("force_video", False),
    )

    return {
        "messages": [ai_message],
        "answer": answer,
        "citations": citations,
        "needs_video": needs_video,
        "video_description": video_description,
    }


@observe(name="generate-node-stream")
async def generate_node_stream(state: dict[str, Any]) -> dict[str, Any]:
    """异步流式答案生成节点（B040）。

    使用共享的 async_call_llm_stream 流式调用 LLM。
    async_call_llm_stream 基于 ChatOpenAI.astream()，
    LangGraph 的 astream_events 会自动捕获其流式调用，
    以 on_chat_model_stream 事件暴露给 SSE 层。

    Args:
        state: AgentState 字典，包含 messages、retrieved_chunks、original_query 等字段。

    Returns:
        更新后的状态字典，包含 messages（追加 AI 回复）、answer、citations 字段。
    """
    from app.agent.llm import async_call_llm_stream
    from langchain_core.messages import HumanMessage, SystemMessage

    messages_dict, chunks = _build_messages(state)

    # 将 list[dict] 转换为 LangChain messages（async_call_llm_stream 需要）
    lc_messages = []
    for msg in messages_dict:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            lc_messages.append(SystemMessage(content=content))
        elif role == "assistant":
            lc_messages.append(AIMessage(content=content))
        else:
            # user message: content 可能是 str 或 content array
            lc_messages.append(HumanMessage(content=content))

    try:
        answer_parts: list[str] = []
        async for token in async_call_llm_stream(lc_messages):
            answer_parts.append(token)

        answer = "".join(answer_parts)
        if not answer:
            answer = _EMPTY_RESPONSE_ANSWER

    except Exception as e:
        logger.error("LLM 流式调用失败: %s", e)
        raise

    # 提取引用信息
    citations = _extract_citations(chunks)

    # 构建输出
    ai_message = AIMessage(content=answer)

    # 视频需求评估
    needs_video, video_description = _evaluate_video_need(
        answer, extract_query(state), state.get("force_video", False),
    )

    return {
        "messages": [ai_message],
        "answer": answer,
        "citations": citations,
        "needs_video": needs_video,
        "video_description": video_description,
    }


@observe(name="reject-node")
def reject_node(state: dict[str, Any]) -> dict[str, Any]:
    """拒绝回答节点。

    根据 intent 区分两种拒绝场景：
    - RETRIEVE_FAILED: 检索失败（score 不足、重试耗尽），返回检索失败提示
    - OUT_OF_SCOPE 或其他: 超纲/非数学问题，返回超纲拒答提示

    Args:
        state: AgentState 字典，包含 intent 字段。

    Returns:
        更新后的状态字典，包含 messages（追加拒绝消息）、answer、citations 字段。
    """
    intent = state.get("intent")
    logger.info("拒绝回答: intent=%s", intent)

    if intent == IntentEnum.RETRIEVE_FAILED:
        message = RETRIEVE_FAILED_MESSAGE
    else:
        message = REJECT_MESSAGE

    ai_message = AIMessage(content=message)

    return {
        "messages": [ai_message],
        "answer": message,
        "citations": [],
    }
