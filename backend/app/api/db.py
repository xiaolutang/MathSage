"""
会话数据库公共模块。

提供 conversations/messages 表的 DDL 和基础操作，
消除 chat.py 与 conversations.py 之间的 schema 重复。
"""

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)

# 模块级标记：数据库是否已初始化（DDL 已执行）
_db_initialized = False
_db_init_lock = threading.Lock()


def get_db_path() -> str:
    """返回 conversations 数据库路径。"""
    return settings.CONVERSATIONS_DB


@contextmanager
def get_connection():
    """获取数据库连接的上下文管理器。

    首次调用时执行 DDL 初始化，后续调用跳过以避免额外的连接开销。
    """
    global _db_initialized
    if not _db_initialized:
        with _db_init_lock:
            if not _db_initialized:
                ensure_conversations_db()
                _db_initialized = True
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def ensure_conversations_db() -> None:
    """确保 conversations 数据库及 conversations 和 messages 表存在。"""
    db_path = get_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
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

    使用 INSERT OR IGNORE 避免对已存在会话的无效 SELECT 查询。
    新会话标题取消息前 20 字符。
    """
    try:
        title = first_message[:20].strip() or "新对话"
        with get_connection() as conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO conversations (id, title) VALUES (?, ?)",
                (conversation_id, title),
            )
            if cursor.rowcount > 0:
                conn.commit()
                logger.info("Created conversation %s with title: %s", conversation_id, title)
    except Exception as e:
        logger.warning("Failed to init conversation metadata: %s", e)


def _insert_message_and_touch_conversation(
    conn,
    conversation_id: str,
    role: str,
    content: str,
    citations_json: Optional[str] = None,
    bump_count: bool = True,
) -> Optional[int]:
    """插入一条消息并更新会话时间戳。

    共享 helper，消除 save_message 和 create_pending_assistant_message 的 SQL 重复。

    Args:
        bump_count: True 时递增 message_count（首次插入消息），False 时不递增（回填场景）。
    """
    cursor = conn.execute(
        "INSERT INTO messages (conversation_id, role, content, citations) VALUES (?, ?, ?, ?)",
        (conversation_id, role, content, citations_json),
    )
    if bump_count:
        conn.execute(
            "UPDATE conversations SET updated_at = datetime('now'), message_count = message_count + 1 WHERE id = ?",
            (conversation_id,),
        )
    else:
        conn.execute(
            "UPDATE conversations SET updated_at = datetime('now') WHERE id = ?",
            (conversation_id,),
        )
    conn.commit()
    return cursor.lastrowid


def save_message(
    conversation_id: str,
    role: str,
    content: str,
    citations: Optional[list] = None,
) -> None:
    """将一条消息写入 messages 表，并更新会话的 updated_at 和 message_count。"""
    try:
        with get_connection() as conn:
            citations_json = json.dumps(citations) if citations else None
            _insert_message_and_touch_conversation(
                conn, conversation_id, role, content, citations_json, bump_count=True,
            )
    except Exception as e:
        logger.warning("Failed to save message: %s", e)


def create_pending_assistant_message(conversation_id: str) -> Optional[int]:
    """创建一条空内容的 assistant 占位消息。

    刷新页面时，前端可基于这条占位消息识别"上一轮回复仍在生成中"，
    并继续轮询历史消息直至占位消息被回填。
    """
    try:
        with get_connection() as conn:
            return _insert_message_and_touch_conversation(
                conn, conversation_id, "assistant", "", None, bump_count=True,
            )
    except Exception as e:
        logger.warning("Failed to create pending assistant message: %s", e)
        return None


def finalize_assistant_message(
    conversation_id: str,
    message_id: int,
    content: str,
    citations: Optional[list] = None,
) -> None:
    """回填 assistant 占位消息内容。

    注意：不递增 message_count（已在创建占位消息时递增过），
    也不重复更新 updated_at（占位消息创建时已更新）。
    """
    try:
        with get_connection() as conn:
            citations_json = json.dumps(citations) if citations else None
            conn.execute(
                "UPDATE messages SET content = ?, citations = ? WHERE id = ? AND conversation_id = ?",
                (content, citations_json, message_id, conversation_id),
            )
            conn.commit()
    except Exception as e:
        logger.warning("Failed to finalize assistant message: %s", e)


# ---------------------------------------------------------------------------
# 会话查询操作（供 conversations.py 路由使用）
# ---------------------------------------------------------------------------


def list_conversations() -> list[dict]:
    """获取所有会话，按 updated_at 降序排列。"""
    with get_connection() as conn:
        cursor = conn.execute(
            "SELECT id, title, created_at, updated_at, message_count "
            "FROM conversations ORDER BY updated_at DESC"
        )
        rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "title": row[1],
            "created_at": row[2],
            "updated_at": row[3],
            "message_count": row[4],
        }
        for row in rows
    ]


def get_conversation_messages(conversation_id: str) -> list[dict] | None:
    """获取指定会话的消息历史。

    Returns None if conversation doesn't exist, empty list if no messages.
    """
    with get_connection() as conn:
        # 单次查询：LEFT JOIN 检查会话存在性并获取消息
        cursor = conn.execute(
            "SELECT c.id, m.role, m.content, m.citations, m.created_at "
            "FROM conversations c "
            "LEFT JOIN messages m ON m.conversation_id = c.id "
            "WHERE c.id = ? "
            "ORDER BY m.id ASC",
            (conversation_id,),
        )
        rows = cursor.fetchall()

    if not rows:
        # 会话不存在
        return None

    messages = []
    for row in rows:
        # row: (conversation_id, role, content, citations, created_at)
        # LEFT JOIN: 无消息时 role 为 NULL
        if row[1] is None:
            continue
        msg = {"role": row[1], "content": row[2], "created_at": row[4]}
        if row[3] is not None:
            try:
                msg["citations"] = json.loads(row[3])
            except json.JSONDecodeError:
                msg["citations"] = []
        messages.append(msg)
    return messages


def delete_conversation_data(conversation_id: str) -> bool:
    """删除会话的所有消息和元数据。返回 False 表示会话不存在。"""
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )
        cursor = conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        conn.commit()
        return cursor.rowcount > 0
