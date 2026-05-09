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

import json
import logging
import os
import uuid
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import build_graph
from app.agent.nodes.generate import generate_stream
from app.agent.state import IntentEnum, default_agent_state
from app.api.db import ensure_conversations_db, init_conversation, save_message
from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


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
        checkpoint_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
            "data"
        )
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, "checkpoints.db")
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


async def _sse_event_generator(message: str, conversation_id: str):
    """生成 SSE 事件的异步生成器。

    执行 LangGraph Agent 完整流程，将结果通过 SSE 事件逐步推送。

    事件序列：
        1. token 事件（逐个推送 LLM 生成的 token）
        2. citation 事件（批量推送引用信息）
        3. done 事件（包含 rewritten_query，标识完成）
        异常时：
        4. error 事件（包含错误消息和错误码）

    Args:
        message: 用户消息。
        conversation_id: 会话 ID。

    Yields:
        SSE 格式的事件字典。
    """
    graph = _get_graph()
    config = {"configurable": {"thread_id": conversation_id}}

    try:
        # 构建 AgentState
        state = default_agent_state(query=message)

        # 保存用户消息到 messages 表
        save_message(conversation_id, "user", message)

        # 执行完整 Agent 流程
        try:
            result = graph.invoke(state, config)
        except Exception as e:
            logger.error("Graph execution failed: %s", e, exc_info=True)
            yield _build_sse_event("error", {
                "type": "error",
                "message": "Agent 处理失败，请重试",
                "code": "AGENT_ERROR",
            })
            return

        # 从结果中提取信息
        citations = _serialize_citations(result.get("citations", []))
        rewritten_query = result.get("rewritten_query", "")
        answer = result.get("answer", "")

        # 提取检索到的 chunk 文本（用于评估）
        retrieved_chunks = result.get("retrieved_chunks", [])
        chunk_texts = []
        for chunk in retrieved_chunks:
            if hasattr(chunk, "text"):
                chunk_texts.append(chunk.text)
            elif isinstance(chunk, dict):
                chunk_texts.append(chunk.get("text", ""))

        # 检查是否为 reject / retrieve_failed 路径
        if not answer or result.get("intent") == IntentEnum.RETRIEVE_FAILED:
            final_answer = answer or "抱歉，我没能找到相关的教材内容。"
            yield _build_sse_event("token", {
                "type": "token",
                "content": final_answer,
            })
            yield _build_sse_event("citation", {
                "type": "citation",
                "citations": [],
            })
            yield _build_sse_event("done", {
                "type": "done",
                "rewritten_query": rewritten_query,
                "retrieved_contexts": chunk_texts,
            })
            # 保存 assistant 回答到 messages 表
            save_message(conversation_id, "assistant", final_answer)
            return

        # 正常 generate 路径：使用 graph 结果直接输出
        # graph.invoke 已执行完整流程（含 generate），直接使用 answer
        # 模拟流式输出：逐段发送 answer 内容
        chunk_size = 4  # 每次发送的字符数
        for i in range(0, len(answer), chunk_size):
            yield _build_sse_event("token", {
                "type": "token",
                "content": answer[i:i + chunk_size],
            })

        # 发送 citation 事件
        yield _build_sse_event("citation", {
            "type": "citation",
            "citations": citations,
        })

        # 发送 done 事件
        yield _build_sse_event("done", {
            "type": "done",
            "rewritten_query": rewritten_query,
            "retrieved_contexts": chunk_texts,
        })

        # 保存 assistant 回答到 messages 表（含 citations）
        save_message(conversation_id, "assistant", answer, citations=citations)

    except Exception as e:
        logger.error("Unexpected error in SSE generator: %s", e, exc_info=True)
        yield _build_sse_event("error", {
            "type": "error",
            "message": "服务器内部错误",
            "code": "INTERNAL_ERROR",
        })


# ---------------------------------------------------------------------------
# 路由端点
# ---------------------------------------------------------------------------


@router.post("/chat")
async def chat(request: ChatRequest):
    """Chat 端点。

    接收用户消息，通过 LangGraph Agent 处理。
    conversation_id 为空时自动生成 UUID，首条消息自动生成会话标题。

    SSE 事件流包含 token / citation / done / error 四种事件类型。

    Args:
        request: Chat 请求体，包含 message 和可选的 conversation_id。

    Returns:
        EventSourceResponse (SSE 流式响应)。

    Raises:
        HTTPException 422: message 为空（Pydantic 验证）。
    """
    # 解析或生成 conversation_id
    conversation_id = request.conversation_id
    if not conversation_id:
        conversation_id = str(uuid.uuid4())

    # 初始化会话元数据（新会话自动生成标题）
    init_conversation(conversation_id, request.message)

    # SSE 流式响应
    return EventSourceResponse(
        _sse_event_generator(request.message, conversation_id)
    )
