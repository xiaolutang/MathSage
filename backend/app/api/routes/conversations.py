"""
Conversations 路由。

CONTRACT-002: 会话管理接口

提供会话列表查询、会话消息历史查询和会话删除接口。
采用双模型持久化设计：
  - conversations 表存储会话元数据（id/title/created_at/updated_at/message_count）
  - messages 表存储消息记录（含 assistant 的 citations）
  - LangGraph SqliteSaver 的 checkpoint 存储原始 Agent 状态（互补）

端点：
  GET    /api/conversations                → 会话列表（按 updated_at 降序）
  GET    /api/conversations/{id}/messages  → 会话消息历史
  DELETE /api/conversations/{id}           → 删除会话
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from app.agent.graph import cleanup_checkpoints
from app.api.db import (
    list_conversations,
    get_conversation_messages,
    delete_conversation_data,
)
from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# 路由端点
# ---------------------------------------------------------------------------


@router.get("/conversations")
async def list_conversations_endpoint():
    """获取会话列表。

    CONTRACT-002: GET /api/conversations

    Returns:
        {"conversations": [{"id", "title", "created_at", "updated_at", "message_count"}, ...]}
    """
    conversations = await asyncio.to_thread(list_conversations)
    return {"conversations": conversations}


@router.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages_endpoint(conversation_id: str):
    """获取会话消息历史。

    CONTRACT-002: GET /api/conversations/{id}/messages

    Args:
        conversation_id: 会话 ID。

    Returns:
        {"messages": [{"role", "content", "created_at", "citations?"}, ...]}

    Raises:
        HTTPException 404: 会话不存在。
    """
    messages = await asyncio.to_thread(get_conversation_messages, conversation_id)
    if messages is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"messages": messages}


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """删除会话。

    同时删除 conversations 表中的元数据、messages 表中的消息记录，
    以及 LangGraph checkpoint 中的状态数据。

    Args:
        conversation_id: 会话 ID。

    Returns:
        {"status": "deleted"}

    Raises:
        HTTPException 404: 会话不存在。
    """
    if not await asyncio.to_thread(delete_conversation_data, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")

    # 同步清理 LangGraph checkpoint（委托给 graph 模块）
    await asyncio.to_thread(cleanup_checkpoints, conversation_id, settings.CHECKPOINT_DB)

    logger.info("Deleted conversation %s and associated messages", conversation_id)

    return {"status": "deleted"}
