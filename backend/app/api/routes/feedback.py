"""
Feedback 路由。

CONTRACT-005: 用户反馈接口

提供消息级别的点赞/踩反馈功能，支持 upsert。

端点：
  POST /api/conversations/{conversation_id}/messages/{message_id}/feedback
  GET  /api/conversations/{conversation_id}/messages/{message_id}/feedback
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.api.db import get_connection, _write_lock

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# 请求 / 响应模型
# ---------------------------------------------------------------------------


class FeedbackRequest(BaseModel):
    """反馈请求体。"""

    rating: Literal["positive", "negative"]


class FeedbackResponse(BaseModel):
    """反馈响应体。"""

    id: Optional[int] = None
    conversation_id: str
    message_id: int
    rating: Optional[str] = None
    created_at: Optional[str] = None


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _check_conversation_exists(conversation_id: str) -> bool:
    """检查会话是否存在。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
    return row is not None


def _check_message_exists(conversation_id: str, message_id: int) -> bool:
    """检查消息是否存在且属于该会话。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM messages WHERE id = ? AND conversation_id = ?",
            (message_id, conversation_id),
        ).fetchone()
    return row is not None


def _upsert_feedback(conversation_id: str, message_id: int, rating: str) -> dict:
    """插入或更新反馈，返回完整记录。"""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        with _write_lock:
            conn.execute(
                """
                INSERT INTO feedback (conversation_id, message_id, rating, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(conversation_id, message_id) DO UPDATE SET
                    rating = excluded.rating,
                    created_at = excluded.created_at
                """,
                (conversation_id, message_id, rating, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, conversation_id, message_id, rating, created_at "
                "FROM feedback WHERE conversation_id = ? AND message_id = ?",
                (conversation_id, message_id),
            ).fetchone()
    return {
        "id": row[0],
        "conversation_id": row[1],
        "message_id": row[2],
        "rating": row[3],
        "created_at": row[4],
    }


def _get_feedback(conversation_id: str, message_id: int) -> dict | None:
    """查询反馈记录，返回 dict 或 None。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, conversation_id, message_id, rating, created_at "
            "FROM feedback WHERE conversation_id = ? AND message_id = ?",
            (conversation_id, message_id),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": row[0],
        "conversation_id": row[1],
        "message_id": row[2],
        "rating": row[3],
        "created_at": row[4],
    }


# ---------------------------------------------------------------------------
# 路由端点
# ---------------------------------------------------------------------------


@router.post(
    "/conversations/{conversation_id}/messages/{message_id}/feedback",
    response_model=FeedbackResponse,
)
async def submit_feedback(
    conversation_id: str,
    message_id: int,
    body: FeedbackRequest,
):
    """提交消息反馈（upsert）。

    CONTRACT-005: POST /api/conversations/{conversation_id}/messages/{message_id}/feedback
    """
    # 验证会话存在性
    if not await asyncio.to_thread(_check_conversation_exists, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")

    # 验证消息存在性
    if not await asyncio.to_thread(_check_message_exists, conversation_id, message_id):
        raise HTTPException(status_code=404, detail="Message not found")

    # Upsert 反馈
    result = await asyncio.to_thread(
        _upsert_feedback, conversation_id, message_id, body.rating
    )
    return result


@router.get(
    "/conversations/{conversation_id}/messages/{message_id}/feedback",
    response_model=FeedbackResponse,
)
async def get_feedback(conversation_id: str, message_id: int):
    """获取消息反馈。

    CONTRACT-005: GET /api/conversations/{conversation_id}/messages/{message_id}/feedback

    无反馈时返回 200 + 完整 null payload。
    """
    # 验证会话存在性
    if not await asyncio.to_thread(_check_conversation_exists, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")

    # 验证消息存在性
    if not await asyncio.to_thread(_check_message_exists, conversation_id, message_id):
        raise HTTPException(status_code=404, detail="Message not found")

    # 查询反馈
    result = await asyncio.to_thread(_get_feedback, conversation_id, message_id)
    if result is None:
        return {
            "id": None,
            "conversation_id": conversation_id,
            "message_id": message_id,
            "rating": None,
            "created_at": None,
        }
    return result
