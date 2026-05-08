"""
会话数据库公共模块。

提供 conversations/messages 表的 DDL 和基础操作，
消除 chat.py 与 conversations.py 之间的 schema 重复。
"""

import json
import logging
import os
import sqlite3
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


def get_db_path() -> str:
    """返回 conversations 数据库路径。"""
    return settings.CONVERSATIONS_DB


def ensure_conversations_db() -> None:
    """确保 conversations 数据库及 conversations 和 messages 表存在。"""
    db_path = get_db_path()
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


def init_conversation(conversation_id: str, first_message: str) -> None:
    """初始化会话元数据。

    如果会话不存在，创建新记录，标题取消息前 20 字符。
    """
    try:
        ensure_conversations_db()
        db_path = get_db_path()
        conn = sqlite3.connect(db_path)

        try:
            cursor = conn.execute(
                "SELECT id FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            if cursor.fetchone() is None:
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


def save_message(
    conversation_id: str,
    role: str,
    content: str,
    citations: Optional[list] = None,
) -> None:
    """将一条消息写入 messages 表，并更新会话的 updated_at 和 message_count。"""
    try:
        ensure_conversations_db()
        db_path = get_db_path()
        conn = sqlite3.connect(db_path)

        try:
            citations_json = json.dumps(citations) if citations else None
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
