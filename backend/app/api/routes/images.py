"""
Images 路由。

提供 /api/images 端点，处理图片相关请求。
当前为骨架实现，后续任务将补充完整逻辑。
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()


@router.post("/images")
async def upload_image():
    """
    Images 端点骨架。

    后续任务将实现完整的图片处理逻辑。
    """
    return {"message": "images endpoint placeholder"}
