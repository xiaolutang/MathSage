"""
Chat SSE 路由。

提供 POST /api/chat 端点，处理用户对话请求。
支持 SSE 流式返回。

CONTRACT-001: Chat SSE 流式接口

请求格式：
    POST /api/chat
    Content-Type: application/json
    {"message": "什么是函数？", "conversation_id": "uuid-string | null"}

流式响应（SSE）：
    Content-Type: text/event-stream
    event: token
    data: {"type": "token", "content": "根据"}

    event: token
    data: {"type": "token", "content": "高中数学..."}

    event: citation
    data: {"type": "citation", "citations": [...]}

    event: done
    data: {"type": "done", "rewritten_query": "..."}

    event: error
    data: {"type": "error", "message": "...", "code": "AGENT_ERROR"}
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import threading
import uuid
from typing import Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import build_graph
from app.agent.state import default_agent_state, extract_agent_output
from app.api.db import (
    create_pending_assistant_message,
    finalize_assistant_message,
    init_conversation,
    save_message,
)
from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

# 共用的错误消息常量
_AGENT_ERROR_MSG = "Agent 处理失败，请重试"


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """Chat 请求体模型。

    Attributes:
        message: 用户消息文本，不能为空。
        conversation_id: 会话 ID。为空时服务端自动生成 UUID。
    """

    message: str = Field(..., min_length=1, description="用户消息文本")
    conversation_id: Optional[str] = Field(default=None, description="会话 ID，为空时自动生成")


# ---------------------------------------------------------------------------
# Citation 序列化 helper
# ---------------------------------------------------------------------------


def _serialize_citations(citations_raw: list) -> list[dict]:
    """将 citations 列表序列化为 dict 列表。

    支持 Citation Pydantic 对象、dict、及其他类型。

    Args:
        citations_raw: 原始 citations 列表。

    Returns:
        序列化后的 dict 列表。
    """
    citations = []
    for cit in citations_raw:
        if hasattr(cit, "model_dump"):
            citations.append(cit.model_dump())
        elif isinstance(cit, dict):
            citations.append(cit)
        else:
            citations.append(str(cit))
    return citations


# ---------------------------------------------------------------------------
# Graph 实例管理
# ---------------------------------------------------------------------------

# 模块级缓存：编译后的 graph 实例
_compiled_graph = None


def _get_graph():
    """获取或创建编译后的 LangGraph 实例。

    使用模块级缓存避免重复编译。
    启用 checkpointer 以支持 conversation_id 持久化。

    Returns:
        编译后的 CompiledStateGraph 实例。
    """
    global _compiled_graph
    if _compiled_graph is None:
        checkpoint_path = settings.CHECKPOINT_DB
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        _compiled_graph = build_graph(checkpoint_path=checkpoint_path)
        logger.info("Compiled graph initialized with checkpoint at %s", checkpoint_path)
    return _compiled_graph


# ---------------------------------------------------------------------------
# SSE 事件生成器
# ---------------------------------------------------------------------------


def _build_sse_event(event_type: str, data: dict) -> dict:
    """构建 SSE 事件字典。

    Args:
        event_type: 事件类型（token, citation, done, error）。
        data: 事件数据字典。

    Returns:
        SSE 事件字典，包含 event 和 data 字段。
    """
    return {
        "event": event_type,
        "data": json.dumps(data, ensure_ascii=False),
    }


def _get_final_answer(output: dict) -> str:
    """从 AgentOutput DTO 中提取最终回复文本，处理检索失败降级。"""
    answer = output.get("answer", "")
    if not answer or output.get("is_retrieve_failed", False):
        answer = answer or "抱歉，我没能找到相关的教材内容。"
    return answer


def _run_graph_and_persist(
    graph, state: dict, config: dict, conversation_id: str,
    assistant_message_id: Optional[int],
    result_queue: queue.Queue,
    done_event: threading.Event,
    loop: Optional[asyncio.AbstractEventLoop] = None,
    async_event: Optional[asyncio.Event] = None,
) -> None:
    """在普通线程中执行 graph 并持久化 assistant 消息。

    关键设计：使用 threading.Thread 而非 asyncio task。
    sse-starlette 的 anyio task group 会连带取消所有 asyncio task，
    但无法取消普通 Python 线程。客户端刷新断开 SSE 后，
    此线程继续运行完成 graph 执行并保存消息。
    """
    try:
        result = graph.invoke(state, config)

        # 提取 DTO
        output = extract_agent_output(result)

        # 保存 assistant 消息
        serialized_citations: list[dict] = []
        try:
            answer = _get_final_answer(output)
            # 预序列化 citations，SSE 层直接使用，避免双重遍历
            serialized_citations = _serialize_citations(output.get("citations", []))
            if assistant_message_id is not None:
                finalize_assistant_message(
                    conversation_id,
                    assistant_message_id,
                    answer,
                    citations=serialized_citations,
                )
            else:
                save_message(conversation_id, "assistant", answer, citations=serialized_citations)
        except Exception as e:
            logger.error("Failed to save assistant message: %s", e)

        result_queue.put((output, serialized_citations, answer))
    except Exception as e:
        if assistant_message_id is not None:
            try:
                finalize_assistant_message(
                    conversation_id,
                    assistant_message_id,
                    _AGENT_ERROR_MSG,
                    citations=[],
                )
            except Exception:
                logger.exception("Failed to persist assistant error message")
        result_queue.put((e, [], _AGENT_ERROR_MSG))
    finally:
        done_event.set()
        # 通过 asyncio.Event 通知异步侧，零开销
        if loop is not None and async_event is not None:
            loop.call_soon_threadsafe(async_event.set)


async def _sse_event_generator(message: str, conversation_id: str, app_state: object):
    """生成 SSE 事件的异步生成器。

    graph 执行在 threading.Thread 中运行，与 SSE 连接完全解耦。
    客户端刷新断开 SSE 后，线程继续执行并保存消息。
    生成器通过 queue.Queue + asyncio.sleep 轮询获取结果。
    """
    graph = _get_graph()
    config: dict = {"configurable": {"thread_id": conversation_id}}

    # 注入 lifespan 创建的 RAG 组件到 graph config
    if app_state is not None:
        for key in ("rag_retriever", "rag_reranker", "rag_embedder"):
            component = getattr(app_state, key, None)
            if component is not None:
                config["configurable"][key] = component

    try:
        state = default_agent_state(query=message)

        # 保存用户消息
        await asyncio.to_thread(save_message, conversation_id, "user", message)
        assistant_message_id = await asyncio.to_thread(
            create_pending_assistant_message,
            conversation_id,
        )

        # 在普通线程中执行 graph + 持久化（不受 anyio task group 取消影响）
        result_queue: queue.Queue = queue.Queue()
        done_event = threading.Event()
        async_done = asyncio.Event()
        loop = asyncio.get_running_loop()
        thread = threading.Thread(
            target=_run_graph_and_persist,
            args=(
                graph,
                state,
                config,
                conversation_id,
                assistant_message_id,
                result_queue,
                done_event,
                loop,
                async_done,
            ),
            daemon=True,
        )
        thread.start()

        # 零开销等待：asyncio.Event 被 worker 线程通过 call_soon_threadsafe 唤醒
        await async_done.wait()

        result_payload = result_queue.get()
        output, citations, answer = result_payload
        if isinstance(output, Exception):
            logger.error("Graph execution failed: %s", output, exc_info=output)
            yield _build_sse_event("error", {
                "type": "error",
                "message": _AGENT_ERROR_MSG,
                "code": "AGENT_ERROR",
                "conversation_id": conversation_id,
            })
            return
        rewritten_query = output.get("rewritten_query", "")

        chunk_texts = output.get("retrieved_contexts", [])

        is_retrieve_failed = output.get("is_retrieve_failed", False)

        if is_retrieve_failed:
            yield _build_sse_event("token", {
                "type": "token",
                "content": answer,
            })
            yield _build_sse_event("citation", {
                "type": "citation",
                "citations": [],
            })
        else:
            chunk_size = 20
            for i in range(0, len(answer), chunk_size):
                yield _build_sse_event("token", {
                    "type": "token",
                    "content": answer[i:i + chunk_size],
                })

            yield _build_sse_event("citation", {
                "type": "citation",
                "citations": citations,
            })

        # 统一 done 事件（retrieve_failed 和正常路径共用）
        yield _build_sse_event("done", {
            "type": "done",
            "conversation_id": conversation_id,
            "rewritten_query": rewritten_query,
            "retrieved_contexts": chunk_texts,
        })

    except Exception as e:
        logger.error("Unexpected error in SSE generator: %s", e, exc_info=True)
        yield _build_sse_event("error", {
            "type": "error",
            "message": "服务器内部错误",
            "code": "INTERNAL_ERROR",
            "conversation_id": conversation_id,
        })


# ---------------------------------------------------------------------------
# 路由端点
# ---------------------------------------------------------------------------


@router.post("/chat")
async def chat(chat_request: ChatRequest, request: Request):
    """Chat 端点。

    接收用户消息，通过 LangGraph Agent 处理。
    conversation_id 为空时自动生成 UUID，首条消息自动生成会话标题。

    SSE 事件流包含 token / citation / done / error 四种事件类型。

    Args:
        chat_request: Chat 请求体，包含 message 和可选的 conversation_id。
        request: FastAPI Request 对象，用于获取 app.state 中的 RAG 组件。

    Returns:
        EventSourceResponse (SSE 流式响应)。

    Raises:
        HTTPException 422: message 为空（Pydantic 验证）。
    """
    # 解析或生成 conversation_id
    conversation_id = chat_request.conversation_id
    if not conversation_id:
        conversation_id = str(uuid.uuid4())

    # 初始化会话元数据（新会话自动生成标题）
    await asyncio.to_thread(init_conversation, conversation_id, chat_request.message)

    # SSE 流式响应
    return EventSourceResponse(
        _sse_event_generator(chat_request.message, conversation_id, request.app.state)
    )
