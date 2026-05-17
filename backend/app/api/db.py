"""
会话数据库公共模块。

提供 conversations/messages 表的 DDL 和基础操作，
消除 chat.py 与 conversations.py 之间的 schema 重复。

连接管理策略：
  - threading.local() 实现每线程一个持久连接
  - WAL 模式支持并发读
  - 写操作通过全局 threading.Lock 串行化
  - check_same_thread=False 允许跨线程安全关闭连接
"""

import atexit
import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)

# 模块级标记：数据库是否已初始化（DDL 已执行），记录已初始化的 db_path
_db_initialized_path: Optional[str] = None
_db_init_lock = threading.Lock()

# 线程本地存储：每个线程持有自己的持久连接
_local = threading.local()

# 全局写锁：串行化所有写操作，避免并发写冲突
_write_lock = threading.Lock()

# 已注册的连接追踪（用于 atexit 清理）
_all_conns_lock = threading.Lock()
_all_conns: list[sqlite3.Connection] = []


def _close_all_conns() -> None:
    """atexit 清理函数：关闭所有已注册的线程本地连接。

    使用 check_same_thread=False 创建连接，因此可以在 atexit
    线程中安全关闭所有连接（包括 worker 线程持有的连接）。
    """
    with _all_conns_lock:
        for conn in _all_conns:
            try:
                conn.close()
            except Exception:
                pass
        _all_conns.clear()


atexit.register(_close_all_conns)


def get_db_path() -> str:
    """返回 conversations 数据库路径。"""
    return settings.CONVERSATIONS_DB


def _get_or_create_conn() -> sqlite3.Connection:
    """获取或创建当前线程的持久连接。

    如果线程本地连接不存在或已损坏，创建新连接并注册到清理列表。
    当 db_path 发生变化时（如测试环境切换），自动关闭旧连接并创建新的。
    """
    conn = getattr(_local, "conn", None)
    cached_path = getattr(_local, "conn_db_path", None)
    db_path = get_db_path()

    if conn is not None and cached_path == db_path:
        return conn

    if conn is not None:
        # db_path 变化，关闭旧连接
        try:
            conn.close()
        except Exception:
            pass

    # timeout: 使用配置的超时时间以应对并发写竞争
    conn = sqlite3.connect(
        db_path,
        check_same_thread=False,
        timeout=settings.SQLITE_TIMEOUT
    )
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    _local.conn = conn
    _local.conn_db_path = db_path
    with _all_conns_lock:
        _all_conns.append(conn)
    return conn


@contextmanager
def get_connection():
    """获取数据库连接的上下文管理器。

    使用 threading.local() 实现线程级持久连接复用。
    首次调用时执行 DDL 初始化，后续调用跳过以避免额外的连接开销。
    当 db_path 变化时重新执行 DDL 初始化。
    连接不会被 close，在线程生命周期内持续复用。
    """
    global _db_initialized_path
    db_path = get_db_path()
    if _db_initialized_path != db_path:
        with _db_init_lock:
            if _db_initialized_path != db_path:
                ensure_conversations_db()
                _db_initialized_path = db_path
    conn = _get_or_create_conn()
    yield conn


def ensure_conversations_db() -> None:
    """确保 conversations 数据库及 conversations 和 messages 表存在。

    设置 WAL 模式以支持并发读。幂等操作：多次调用不报错。
    """
    db_path = get_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path, timeout=settings.SQLITE_TIMEOUT)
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
                video TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                message_id INTEGER NOT NULL,
                rating TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (conversation_id) REFERENCES conversations(id),
                FOREIGN KEY (message_id) REFERENCES messages(id),
                UNIQUE(conversation_id, message_id)
            )
        """)
        # 兼容迁移：为已有数据库添加 video 列
        try:
            conn.execute("ALTER TABLE messages ADD COLUMN video TEXT")
        except Exception:
            pass  # 列已存在，忽略
        conn.commit()
    finally:
        conn.close()


def init_conversation(conversation_id: str, first_message: str) -> None:
    """初始化会话元数据（宽松模式，失败仅日志警告）。

    使用 INSERT OR IGNORE 避免对已存在会话的无效 SELECT 查询。
    新会话标题取消息前 20 字符。
    """
    conn = None
    try:
        title = first_message[:20].strip() or "新对话"
        with get_connection() as conn:
            with _write_lock:
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO conversations (id, title) VALUES (?, ?)",
                    (conversation_id, title),
                )
                if cursor.rowcount > 0:
                    conn.commit()
                    logger.info("Created conversation %s with title: %s", conversation_id, title)
    except Exception as e:
        logger.warning("Failed to init conversation metadata: %s", e)
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass


def init_conversation_strict(conversation_id: str, first_message: str) -> None:
    """初始化会话元数据（严格模式，失败时抛出异常）。

    供 SSE 路径使用，确保会话创建失败可被调用方感知。
    其他场景应使用 init_conversation（宽松模式）。
    """
    conn = None
    try:
        title = first_message[:20].strip() or "新对话"
        with get_connection() as conn:
            with _write_lock:
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO conversations (id, title) VALUES (?, ?)",
                    (conversation_id, title),
                )
                if cursor.rowcount > 0:
                    conn.commit()
                    logger.info("Created conversation %s with title: %s", conversation_id, title)
    except Exception:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        raise


def _insert_message_and_touch_conversation(
    conn,
    conversation_id: str,
    role: str,
    content: str,
    citations_json: Optional[str] = None,
    video_json: Optional[str] = None,
    bump_count: bool = True,
) -> Optional[int]:
    """插入一条消息并更新会话时间戳。

    共享 helper，消除 save_message 和 create_pending_assistant_message 的 SQL 重复。

    Args:
        bump_count: True 时递增 message_count（首次插入消息），False 时不递增（回填场景）。
    """
    cursor = conn.execute(
        "INSERT INTO messages (conversation_id, role, content, citations, video) VALUES (?, ?, ?, ?, ?)",
        (conversation_id, role, content, citations_json, video_json),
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
    video: Optional[dict] = None,
) -> None:
    """将一条消息写入 messages 表，并更新会话的 updated_at 和 message_count。"""
    conn = None
    try:
        with get_connection() as conn:
            citations_json = json.dumps(citations) if citations else None
            video_json = json.dumps(video) if video else None
            with _write_lock:
                _insert_message_and_touch_conversation(
                    conn, conversation_id, role, content, citations_json, video_json, bump_count=True,
                )
    except Exception as e:
        logger.warning("Failed to save message: %s", e)
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass


def create_pending_assistant_message(conversation_id: str) -> Optional[int]:
    """创建一条空内容的 assistant 占位消息。

    刷新页面时，前端可基于这条占位消息识别"上一轮回复仍在生成中"，
    并继续轮询历史消息直至占位消息被回填。
    """
    conn = None
    try:
        with get_connection() as conn:
            with _write_lock:
                return _insert_message_and_touch_conversation(
                    conn, conversation_id, "assistant", "", None, bump_count=True,
                )
    except Exception as e:
        logger.warning("Failed to create pending assistant message: %s", e)
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        return None


def finalize_assistant_message(
    conversation_id: str,
    message_id: int,
    content: str,
    citations: Optional[list] = None,
    video: Optional[dict] = None,
) -> None:
    """回填 assistant 占位消息内容（宽松模式，失败时仅日志警告）。

    注意：不递增 message_count（已在创建占位消息时递增过），
    也不重复更新 updated_at（占位消息创建时已更新）。
    """
    conn = None
    try:
        with get_connection() as conn:
            citations_json = json.dumps(citations) if citations else None
            video_json = json.dumps(video) if video else None
            with _write_lock:
                conn.execute(
                    "UPDATE messages SET content = ?, citations = ?, video = ? WHERE id = ? AND conversation_id = ?",
                    (content, citations_json, video_json, message_id, conversation_id),
                )
                conn.commit()
    except Exception as e:
        logger.warning("Failed to finalize assistant message: %s", e)
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 严格模式 DB 操作（供 SSE 持久化路径使用，失败时抛出异常）
# ---------------------------------------------------------------------------


def save_message_strict(
    conversation_id: str,
    role: str,
    content: str,
    citations: Optional[list] = None,
    video: Optional[dict] = None,
) -> None:
    """写入消息（严格模式，失败时抛出异常）。

    供 SSE 持久化路径使用，确保写入失败可被调用方感知。
    其他场景应使用 save_message（宽松模式，失败仅日志）。
    """
    conn = None
    try:
        with get_connection() as conn:
            citations_json = json.dumps(citations) if citations else None
            video_json = json.dumps(video) if video else None
            with _write_lock:
                _insert_message_and_touch_conversation(
                    conn, conversation_id, role, content, citations_json, video_json, bump_count=True,
                )
    except Exception:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        raise


def finalize_assistant_message_strict(
    conversation_id: str,
    message_id: int,
    content: str,
    citations: Optional[list] = None,
    video: Optional[dict] = None,
) -> None:
    """回填 assistant 占位消息（严格模式，失败时抛出异常）。

    供 SSE 持久化路径使用，确保写入失败可被调用方感知。
    清理路径应使用 finalize_assistant_message（宽松模式，失败仅日志）。
    """
    conn = None
    try:
        with get_connection() as conn:
            citations_json = json.dumps(citations) if citations else None
            video_json = json.dumps(video) if video else None
            with _write_lock:
                cursor = conn.execute(
                    "UPDATE messages SET content = ?, citations = ?, video = ? WHERE id = ? AND conversation_id = ?",
                    (content, citations_json, video_json, message_id, conversation_id),
                )
                if cursor.rowcount == 0:
                    raise RuntimeError(
                        f"No message found with id={message_id} "
                        f"for conversation {conversation_id}"
                    )
                conn.commit()
    except Exception:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        raise


# ---------------------------------------------------------------------------
# 会话查询操作（供 conversations.py 路由使用）
# ---------------------------------------------------------------------------


def list_conversations(limit: int = 50) -> list[dict]:
    """获取最近会话，按 updated_at 降序排列。"""
    with get_connection() as conn:
        cursor = conn.execute(
            "SELECT id, title, created_at, updated_at, message_count "
            "FROM conversations ORDER BY updated_at DESC LIMIT ?",
            (limit,),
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
            "SELECT c.id, m.id, m.role, m.content, m.citations, m.video, m.created_at "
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
        # row: (conversation_id, msg_id, role, content, citations, video, created_at)
        # LEFT JOIN: 无消息时 msg_id 为 NULL
        if row[1] is None:
            continue
        msg = {"id": row[1], "role": row[2], "content": row[3], "created_at": row[6]}
        if row[4] is not None:
            try:
                msg["citations"] = json.loads(row[4])
            except json.JSONDecodeError:
                msg["citations"] = []
        if row[5] is not None:
            try:
                msg["video"] = json.loads(row[5])
            except json.JSONDecodeError:
                pass
        messages.append(msg)
    return messages


def delete_conversation_data(conversation_id: str) -> bool:
    """删除会话的所有消息、反馈和元数据。返回 False 表示会话不存在。"""
    with get_connection() as conn:
        with _write_lock:
            conn.execute(
                "DELETE FROM feedback WHERE conversation_id = ?",
                (conversation_id,),
            )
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
