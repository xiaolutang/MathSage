"""
Chat 路由。

提供 /api/chat 端点，处理用户对话请求。
当前为骨架实现，后续任务将补充完整逻辑。
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()


@router.post("/chat")
async def chat():
    """
    Chat 端点骨架。

    后续任务将实现完整的对话逻辑。
    """
    return {"message": "chat endpoint placeholder"}
