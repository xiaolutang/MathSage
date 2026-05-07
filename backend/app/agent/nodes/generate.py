"""
Generate 节点和 Reject 节点模块。

generate_node:
  使用 LLM 基于检索到的上下文和对话历史生成回答。
  4 通道 prompt: System Prompt / Retrieved Context / Conversation History / Current Query
  输出更新 AgentState 的 messages（追加 AI 回复）、answer、citations 字段。
  支持流式输出：generate_stream() 返回生成器，逐步 yield token。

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
from collections.abc import Generator
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from app.agent.prompts.system import system_prompt
from app.agent.state import Citation, IntentEnum
from app.config import settings

logger = logging.getLogger(__name__)

# LLM 调用失败时的友好错误消息
_ERROR_FALLBACK_ANSWER = "抱歉，生成回答时遇到了问题，请稍后再试。"

# LLM 返回空内容时的提示
_EMPTY_RESPONSE_ANSWER = "抱歉，未能生成有效回答，请尝试换个方式提问。"

# reject_node 的固定拒绝消息
_REJECT_MESSAGE = (
    "抱歉，我是一个高中数学教材 AI 助教，只能回答高中数学相关的问题，"
    "包括代数、几何、三角函数、概率统计、微积分基础等。\n\n"
    "如果您有数学方面的问题，欢迎随时提问！"
)


def _call_llm(prompt: str) -> str:
    """通过 OpenAI 兼容协议调用 LLM（阻塞式）。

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
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
    )

    content = response.choices[0].message.content
    return content.strip() if content else ""


def _call_llm_stream(prompt: str) -> Generator[str, None, None]:
    """通过 OpenAI 兼容协议调用 LLM（流式），逐步 yield token。

    Agent 层以生成器方式输出增量 token，SSE 协议封装由 API 层负责。

    Args:
        prompt: 完整的 prompt 文本。

    Yields:
        每次返回一个 token 片段。
    """
    from openai import OpenAI

    client = OpenAI(
        api_key=settings.NEWAPI_API_KEY,
        base_url=settings.NEWAPI_BASE_URL,
    )

    stream = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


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


def _format_history(state: dict[str, Any], max_turns: int = 10) -> str:
    """从状态中提取对话历史并格式化为文本。

    取最近 max_turns 轮对话（每轮 = HumanMessage + AIMessage），
    不包含当前用户查询（当前查询单独传递）。

    Args:
        state: AgentState 字典。
        max_turns: 最大保留对话轮数。

    Returns:
        格式化后的对话历史文本。
    """
    messages: list[BaseMessage] = state.get("messages", [])

    if not messages:
        return ""

    # 分离历史消息：取最后 max_turns 轮
    # 每轮包含 HumanMessage 和 AIMessage，因此 1 轮 = 2 条消息
    # 当前查询也在 messages 中，需要排除
    history_pairs = []
    human_msgs = []
    ai_msgs = []

    for msg in messages:
        if msg.type == "human":
            human_msgs.append(msg.content)
        elif msg.type == "ai":
            ai_msgs.append(msg.content)

    # 配对 Human-AI 轮次，取最近 max_turns 轮
    # human_msgs 最后一条是当前查询，不纳入历史
    history_human = human_msgs[:-1] if human_msgs else []
    history_ai = ai_msgs

    # 配对
    pairs = list(zip(history_human, history_ai))

    # 取最近 max_turns 轮
    if len(pairs) > max_turns:
        pairs = pairs[-max_turns:]

    if not pairs:
        return ""

    lines = []
    for h, a in pairs:
        lines.append(f"学生: {h}")
        lines.append(f"助教: {a}")

    return "\n".join(lines)


def _format_chunks(chunks: list) -> str:
    """将检索到的文档片段格式化为文本。

    支持 dict、RerankResult 对象等多种格式。

    Args:
        chunks: 检索到的文档片段列表。

    Returns:
        格式化后的文本，每个片段带编号。
    """
    if not chunks:
        return "（未检索到相关教材内容。）"

    lines = []
    for i, chunk in enumerate(chunks, 1):
        if isinstance(chunk, dict):
            text = chunk.get("text", chunk.get("content", str(chunk)))
        elif hasattr(chunk, "text"):
            text = getattr(chunk, "text", str(chunk))
        else:
            text = str(chunk)
        lines.append(f"[{i}] {text}")

    return "\n".join(lines)


def _get_chunk_metadata(chunk: Any) -> dict[str, Any] | None:
    """从 chunk 对象中提取元数据字典。

    支持多种 chunk 格式：
    1. dict 格式（测试用）：直接从 dict 顶层读取字段
    2. RerankResult / HybridResult 对象：从 metadata 属性读取

    真实数据链路中，chunk 为 RerankResult，元数据存储在 chunk.metadata 中，
    字段名为 book（非 source_book）、chapter、section、page、chunk_type。

    Args:
        chunk: 文档片段对象。

    Returns:
        包含 source_book/chapter/section/page/chunk_type/text 的元数据字典，
        或 None（无法提取时）。
    """
    if isinstance(chunk, dict):
        # 测试用的 dict 格式：字段可能直接在顶层
        return {
            "source_book": chunk.get("source_book", chunk.get("book", "未知来源")),
            "chapter": chunk.get("chapter", "未知章节"),
            "section": chunk.get("section", "未知小节"),
            "page": chunk.get("page", 0),
            "chunk_type": chunk.get("chunk_type", "text"),
            "text": chunk.get("text", chunk.get("content", "")),
        }

    # RerankResult / HybridResult 对象：metadata 属性中存储元数据
    metadata = {}
    if hasattr(chunk, "metadata") and isinstance(chunk.metadata, dict):
        metadata = chunk.metadata

    if metadata:
        # 真实数据链路：metadata 中的字段名是 book
        return {
            "source_book": metadata.get("book", metadata.get("source_book", "未知来源")),
            "chapter": metadata.get("chapter", "未知章节"),
            "section": metadata.get("section", "未知小节"),
            "page": metadata.get("page", 0),
            "chunk_type": metadata.get("chunk_type", "text"),
            "text": getattr(chunk, "text", ""),
        }

    # 回退：尝试直接从对象属性读取（测试用 FakeRerankResult）
    if hasattr(chunk, "source_book") or hasattr(chunk, "book"):
        return {
            "source_book": getattr(chunk, "source_book", getattr(chunk, "book", "未知来源")),
            "chapter": getattr(chunk, "chapter", "未知章节"),
            "section": getattr(chunk, "section", "未知小节"),
            "page": getattr(chunk, "page", 0),
            "chunk_type": getattr(chunk, "chunk_type", "text"),
            "text": getattr(chunk, "text", ""),
        }

    # 最后回退：有 text 属性的对象（如 RerankResult metadata 为空），使用默认值
    if hasattr(chunk, "text"):
        return {
            "source_book": metadata.get("book", "未知来源") if metadata else "未知来源",
            "chapter": metadata.get("chapter", "未知章节") if metadata else "未知章节",
            "section": metadata.get("section", "未知小节") if metadata else "未知小节",
            "page": metadata.get("page", 0) if metadata else 0,
            "chunk_type": metadata.get("chunk_type", "text") if metadata else "text",
            "text": getattr(chunk, "text", ""),
        }

    return None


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


def generate_node(state: dict[str, Any]) -> dict[str, Any]:
    """答案生成节点。

    接收 AgentState，使用 4 通道 prompt（system / context / history / query）
    调用 LLM 生成回答，并从 retrieved_chunks 提取 citation 信息。

    Args:
        state: AgentState 字典，包含 messages、retrieved_chunks、original_query 等字段。

    Returns:
        更新后的状态字典，包含 messages（追加 AI 回复）、answer、citations 字段。
    """
    query = _extract_query(state)
    chunks: list = state.get("retrieved_chunks", [])
    max_turns = settings.MAX_HISTORY_TURNS

    # 组装 4 通道 prompt
    history_text = _format_history(state, max_turns=max_turns)
    chunks_text = _format_chunks(chunks)

    prompt = system_prompt(
        history=history_text,
        query=query,
        chunks=chunks_text,
    )

    # 调用 LLM
    try:
        llm_response = _call_llm(prompt)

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

    return {
        "messages": [ai_message],
        "answer": answer,
        "citations": citations,
    }


def reject_node(state: dict[str, Any]) -> dict[str, Any]:
    """拒绝回答节点。

    处理 out_of_scope 意图，返回固定的拒绝消息，不调用 LLM。

    Args:
        state: AgentState 字典，包含 intent 字段。

    Returns:
        更新后的状态字典，包含 messages（追加拒绝消息）、answer、citations 字段。
    """
    logger.info("拒绝回答: intent=%s", state.get("intent"))

    ai_message = AIMessage(content=_REJECT_MESSAGE)

    return {
        "messages": [ai_message],
        "answer": _REJECT_MESSAGE,
        "citations": [],
    }


def generate_stream(state: dict[str, Any]) -> Generator[str, None, None]:
    """流式答案生成函数。

    接收 AgentState，使用 4 通道 prompt 调用 LLM 流式生成回答。
    逐步 yield token，供 API 层 SSE 封装。
    流结束后将完整回答写入 AgentState。

    Agent 层以生成器方式输出增量 token，SSE 协议封装由 API 层负责。

    Args:
        state: AgentState 字典。

    Yields:
        每次返回一个 token 片段。
    """
    query = _extract_query(state)
    chunks: list = state.get("retrieved_chunks", [])
    max_turns = settings.MAX_HISTORY_TURNS

    # 组装 4 通道 prompt
    history_text = _format_history(state, max_turns=max_turns)
    chunks_text = _format_chunks(chunks)

    prompt = system_prompt(
        history=history_text,
        query=query,
        chunks=chunks_text,
    )

    try:
        full_answer = ""
        for token in _call_llm_stream(prompt):
            full_answer += token
            yield token

        if not full_answer:
            full_answer = _EMPTY_RESPONSE_ANSWER
            yield full_answer

        # 更新状态
        state["answer"] = full_answer
        state["messages"] = state.get("messages", []) + [AIMessage(content=full_answer)]
        state["citations"] = _extract_citations(chunks)

    except Exception as e:
        logger.error("流式 LLM 调用失败: %s", e)
        error_msg = _ERROR_FALLBACK_ANSWER
        state["answer"] = error_msg
        state["messages"] = state.get("messages", []) + [AIMessage(content=error_msg)]
        state["citations"] = []
        yield error_msg
