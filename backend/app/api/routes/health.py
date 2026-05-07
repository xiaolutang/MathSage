"""
Health Check 路由。

提供 /api/health 端点，返回服务状态和版本信息。
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()

_API_VERSION = "1.0.0"


@router.get("/health")
async def health_check():
    """
    Health Check 端点。

    Returns:
        {"status": "ok", "version": "1.0.0"}
    """
    return {"status": "ok", "version": _API_VERSION}
