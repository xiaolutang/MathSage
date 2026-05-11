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
from typing import Any

from langchain_core.messages import AIMessage

from app.agent.llm import call_llm
from app.agent.prompts.system import system_prompt
from app.agent.state import Citation, extract_and_format_history, extract_chunk_text, extract_query, format_chunks, REJECT_MESSAGE
from app.config import settings

logger = logging.getLogger(__name__)

# LLM 调用失败时的友好错误消息
_ERROR_FALLBACK_ANSWER = "抱歉，生成回答时遇到了问题，请稍后再试。"

# LLM 返回空内容时的提示
_EMPTY_RESPONSE_ANSWER = "抱歉，未能生成有效回答，请尝试换个方式提问。"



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


def _build_prompt(state: dict[str, Any]) -> tuple[str, list]:
    """从 AgentState 组装 4 通道 prompt。

    Args:
        state: AgentState 字典。

    Returns:
        (prompt 文本, retrieved_chunks 列表) 元组。
    """
    query = extract_query(state)
    chunks: list = state.get("retrieved_chunks", [])
    messages: list = state.get("messages", [])
    history_text = extract_and_format_history(
        messages, max_turns=settings.MAX_HISTORY_TURNS, human_label="学生", ai_label="助教",
    )
    chunks_text = format_chunks(chunks, "（未检索到相关教材内容。）")
    prompt = system_prompt(
        history=history_text,
        query=query,
        chunks=chunks_text,
        has_retrieved_context=bool(chunks),
    )
    return prompt, chunks


def _build_messages(state: dict[str, Any]) -> tuple[list, list]:
    """从 AgentState 组装 LangChain messages 列表（供流式调用使用）。

    与 _build_prompt 逻辑相同，但输出格式为 LangChain BaseMessage 列表，
    以支持 async_call_llm_stream（基于 ChatOpenAI）的输入格式。

    Args:
        state: AgentState 字典。

    Returns:
        (messages 列表, retrieved_chunks 列表) 元组。
    """
    from langchain_core.messages import HumanMessage

    prompt_text, chunks = _build_prompt(state)
    messages = [HumanMessage(content=prompt_text)]
    return messages, chunks


def generate_node(state: dict[str, Any]) -> dict[str, Any]:
    """答案生成节点。

    接收 AgentState，使用 4 通道 prompt（system / context / history / query）
    调用 LLM 生成回答，并从 retrieved_chunks 提取 citation 信息。

    Args:
        state: AgentState 字典，包含 messages、retrieved_chunks、original_query 等字段。

    Returns:
        更新后的状态字典，包含 messages（追加 AI 回复）、answer、citations 字段。
    """
    prompt, chunks = _build_prompt(state)

    # 调用 LLM
    try:
        llm_response = call_llm(prompt)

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

    messages, chunks = _build_messages(state)

    try:
        answer_parts: list[str] = []
        async for token in async_call_llm_stream(messages):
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

    ai_message = AIMessage(content=REJECT_MESSAGE)

    return {
        "messages": [ai_message],
        "answer": REJECT_MESSAGE,
        "citations": [],
    }
