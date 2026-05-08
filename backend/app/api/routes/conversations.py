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

import json
import logging
import os
import sqlite3
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# 数据库路径管理
# ---------------------------------------------------------------------------


def _get_conversations_db_path() -> str:
    """获取 conversations.db 路径。

    Returns:
        conversations 数据库文件路径。
    """
    return settings.CONVERSATIONS_DB


def _ensure_conversations_db(db_path: str) -> None:
    """确保 conversations 数据库及 conversations 和 messages 表存在。

    Args:
        db_path: 数据库文件路径。
    """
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


# ---------------------------------------------------------------------------
# 路由端点
# ---------------------------------------------------------------------------


@router.get("/conversations")
async def list_conversations():
    """获取会话列表。

    CONTRACT-002: GET /api/conversations

    从 conversations 表读取所有会话元数据，
    按 updated_at 降序排列返回。

    Returns:
        {"conversations": [{"id", "title", "created_at", "updated_at", "message_count"}, ...]}
    """
    db_path = _get_conversations_db_path()
    _ensure_conversations_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.execute(
            "SELECT id, title, created_at, updated_at, message_count "
            "FROM conversations "
            "ORDER BY updated_at DESC"
        )
        rows = cursor.fetchall()
    finally:
        conn.close()

    conversations = [
        {
            "id": row[0],
            "title": row[1],
            "created_at": row[2],
            "updated_at": row[3],
            "message_count": row[4],
        }
        for row in rows
    ]

    return {"conversations": conversations}


@router.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages(conversation_id: str):
    """获取会话消息历史。

    CONTRACT-002: GET /api/conversations/{id}/messages

    从独立的 messages 表读取消息历史，包含 assistant 的 citations。

    Args:
        conversation_id: 会话 ID。

    Returns:
        {"messages": [{"role", "content", "created_at", "citations?"}, ...]}

    Raises:
        HTTPException 404: 会话不存在。
    """
    db_path = _get_conversations_db_path()
    _ensure_conversations_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        # 检查会话是否存在
        cursor = conn.execute(
            "SELECT id FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        if cursor.fetchone() is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

        # 从 messages 表读取消息历史
        cursor = conn.execute(
            "SELECT role, content, citations, created_at "
            "FROM messages "
            "WHERE conversation_id = ? "
            "ORDER BY id ASC",
            (conversation_id,),
        )
        rows = cursor.fetchall()
    finally:
        conn.close()

    messages = []
    for row in rows:
        msg = {
            "role": row[0],
            "content": row[1],
            "created_at": row[3],
        }
        # assistant 消息的 citations 以 JSON 解析
        if row[2] is not None:
            try:
                msg["citations"] = json.loads(row[2])
            except json.JSONDecodeError:
                msg["citations"] = []
        messages.append(msg)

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
    db_path = _get_conversations_db_path()
    _ensure_conversations_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        # 检查会话是否存在
        cursor = conn.execute(
            "SELECT id FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        if cursor.fetchone() is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

        # 删除消息记录
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )
        # 删除会话元数据
        conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        conn.commit()
    finally:
        conn.close()

    # 同步清理 LangGraph checkpoint
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        from app.config import settings

        checkpoint_db = settings.CONVERSATIONS_DB.replace(".db", "_checkpoints.db")
        if os.path.exists(checkpoint_db):
            saver = SqliteSaver.from_conn_string(checkpoint_db)
            config = {"configurable": {"thread_id": conversation_id}}
            # 获取并删除该 thread 的所有 checkpoint
            checkpoints = list(saver.list(config))
            for cp in checkpoints:
                try:
                    config_with_version = {
                        "configurable": {
                            "thread_id": conversation_id,
                            "checkpoint_id": cp.config["configurable"].get("checkpoint_id", ""),
                        }
                    }
                    saver.delete(config_with_version)
                except Exception:
                    pass
            logger.info("Cleaned up checkpoints for conversation %s", conversation_id)
    except Exception as e:
        logger.warning("Failed to clean up checkpoints for %s: %s", conversation_id, e)

    logger.info("Deleted conversation %s and associated messages", conversation_id)

    return {"status": "deleted"}
