"""
Langfuse 可观测性集成模块。

提供 Langfuse SDK 的初始化和生命周期管理。
支持 graceful 降级：缺少配置或服务不可达时不影响正常业务。

使用方式：
  - 在 main.py lifespan startup 中调用 init_langfuse()
  - 在 shutdown 中调用 shutdown_langfuse()
  - 各节点通过 from langfuse.decorators import observe 添加装饰器
"""

from __future__ import annotations

import logging

from app.config import settings

logger = logging.getLogger(__name__)

# 模块级标志：Langfuse 是否已成功初始化
_langfuse_initialized: bool = False


def is_langfuse_initialized() -> bool:
    """返回 Langfuse SDK 是否已成功初始化。"""
    return _langfuse_initialized


def init_langfuse() -> bool:
    """初始化 Langfuse SDK。

    根据 settings 中的 LANGFUSE_PUBLIC_KEY / SECRET_KEY / HOST 配置初始化。
    缺少配置时 graceful 降级：不初始化，日志 warning，返回 False。

    Returns:
        True 表示初始化成功，False 表示未初始化（降级模式）。
    """
    global _langfuse_initialized

    if not settings.langfuse_enabled:
        logger.info(
            "Langfuse 未配置（LANGFUSE_PUBLIC_KEY 或 LANGFUSE_SECRET_KEY 为空），"
            "跳过初始化，可观测性功能不可用"
        )
        return False

    try:
        from langfuse import Langfuse

        langfuse_client = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
        )

        # 验证连接：尝试获取 auth 检查（不抛异常则为成功）
        # 注意：这里不做严格连接检查，因为启动时 Langfuse 可能暂不可达
        # SDK 内部会在后续调用时自动重试
        langfuse_client.auth_check()

        _langfuse_initialized = True
        logger.info(
            "Langfuse SDK 初始化成功: host=%s",
            settings.LANGFUSE_HOST,
        )
        return True

    except Exception as exc:
        logger.warning(
            "Langfuse SDK 初始化失败（降级模式，不影响正常业务）: %s: %s",
            type(exc).__name__,
            exc,
        )
        _langfuse_initialized = False
        return False


def shutdown_langfuse() -> None:
    """关闭 Langfuse SDK，刷新待发送的 trace 数据。"""
    global _langfuse_initialized

    if not _langfuse_initialized:
        return

    try:
        from langfuse import Langfuse

        # 获取单例实例并 flush
        client = Langfuse()
        client.flush()
        logger.info("Langfuse SDK 已关闭，trace 数据已刷新")
    except Exception as exc:
        logger.warning(
            "Langfuse SDK 关闭时出错（不影响正常业务）: %s: %s",
            type(exc).__name__,
            exc,
        )
    finally:
        _langfuse_initialized = False
