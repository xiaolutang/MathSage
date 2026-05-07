"""
Conversations 路由。

提供 /api/conversations 端点，管理对话历史。
当前为骨架实现，后续任务将补充完整逻辑。
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()


@router.get("/conversations")
async def list_conversations():
    """
    Conversations 端点骨架。

    后续任务将实现完整的对话历史管理逻辑。
    """
    return {"conversations": []}
