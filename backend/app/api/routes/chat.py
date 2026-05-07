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
import sqlite3
import uuid
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import build_graph
from app.agent.nodes.generate import generate_stream
from app.agent.state import default_agent_state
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
# 会话元数据管理
# ---------------------------------------------------------------------------


def _ensure_conversations_db():
    """确保 conversations 数据库及 conversations 和 messages 表存在。"""
    db_path = settings.CONVERSATIONS_DB
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                message_count INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                citations TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
        """)
        conn.commit()
    finally:
        conn.close()


def _init_conversation(conversation_id: str, first_message: str) -> None:
    """初始化会话元数据。

    如果会话不存在，创建新记录，标题取消息前 20 字符。

    Args:
        conversation_id: 会话 ID。
        first_message: 首条消息文本。
    """
    try:
        _ensure_conversations_db()
        db_path = settings.CONVERSATIONS_DB
        conn = sqlite3.connect(db_path)

        try:
            # 检查会话是否已存在
            cursor = conn.execute(
                "SELECT id FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            if cursor.fetchone() is None:
                # 新会话：创建记录，标题取前 20 字符
                title = first_message[:20].strip()
                if not title:
                    title = "新对话"
                conn.execute(
                    "INSERT INTO conversations (id, title) VALUES (?, ?)",
                    (conversation_id, title),
                )
                conn.commit()
                logger.info("Created conversation %s with title: %s", conversation_id, title)
        finally:
            conn.close()
    except Exception as e:
        logger.warning("Failed to init conversation metadata: %s", e)


def _save_message(
    conversation_id: str,
    role: str,
    content: str,
    citations: Optional[list] = None,
) -> None:
    """将一条消息写入 messages 表，并更新会话的 updated_at 和 message_count。

    Args:
        conversation_id: 会话 ID。
        role: 消息角色（user / assistant）。
        content: 消息内容。
        citations: assistant 消息的引用列表（可选）。
    """
    try:
        _ensure_conversations_db()
        db_path = settings.CONVERSATIONS_DB
        conn = sqlite3.connect(db_path)

        try:
            citations_json = json.dumps(citations, ensure_ascii=False) if citations else None
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, citations) VALUES (?, ?, ?, ?)",
                (conversation_id, role, content, citations_json),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = datetime('now'), message_count = message_count + 1 WHERE id = ?",
                (conversation_id,),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        logger.warning("Failed to save message: %s", e)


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
        _save_message(conversation_id, "user", message)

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

        # 检查是否为 reject / retrieve_failed 路径
        if not answer or result.get("intent") == "retrieve_failed":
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
            })
            # 保存 assistant 回答到 messages 表
            _save_message(conversation_id, "assistant", final_answer)
            return

        # 正常 generate 路径：流式输出 token
        stream_state = default_agent_state(query=message)
        stream_state["retrieved_chunks"] = result.get("retrieved_chunks", [])

        try:
            for token in generate_stream(stream_state):
                yield _build_sse_event("token", {
                    "type": "token",
                    "content": token,
                })
        except Exception as e:
            logger.error("Stream generation failed: %s", e, exc_info=True)
            yield _build_sse_event("error", {
                "type": "error",
                "message": "生成回答时出现错误，请重试",
                "code": "GENERATE_ERROR",
            })
            return

        # 发送 citation 事件
        yield _build_sse_event("citation", {
            "type": "citation",
            "citations": citations,
        })

        # 发送 done 事件
        yield _build_sse_event("done", {
            "type": "done",
            "rewritten_query": rewritten_query,
        })

        # 保存 assistant 回答到 messages 表（含 citations）
        _save_message(conversation_id, "assistant", answer, citations=citations)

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
    _init_conversation(conversation_id, request.message)

    # SSE 流式响应
    return EventSourceResponse(
        _sse_event_generator(request.message, conversation_id)
    )
