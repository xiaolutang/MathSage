"""
Agent LLM 调用工具模块。

提供带重试 + 指数退避的 LLM 调用封装，供所有 Agent 节点复用。
统一处理 429 限流、网络超时等瞬时错误。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from typing import Any

from openai import APIConnectionError, APIError, APIStatusError, OpenAI

from app.config import settings

logger = logging.getLogger(__name__)

# 重试配置
_MAX_RETRIES = 3
_BASE_BACKOFF = 1.0

# 模块级缓存的 OpenAI 客户端
_cached_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """获取 OpenAI 兼容客户端（模块级缓存）。"""
    global _cached_client
    if _cached_client is None:
        _cached_client = OpenAI(
            api_key=settings.NEWAPI_API_KEY,
            base_url=settings.NEWAPI_BASE_URL,
        )
    return _cached_client


def _is_retryable(exc: Exception) -> bool:
    """判断异常是否可重试（429、网络错误等）。"""
    if isinstance(exc, APIStatusError):
        return exc.status_code in (429, 502, 503, 504)
    if isinstance(exc, (APIConnectionError, ConnectionError, TimeoutError, OSError)):
        return True
    # openai SDK 的其他错误（如 APIError）
    if isinstance(exc, APIError):
        return True
    return False


def call_llm(
    prompt: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """带重试的阻塞式 LLM 调用。

    对 429/5xx/网络错误自动重试（指数退避），最多 3 次。
    非重试类错误（如 400 参数错误）直接抛出。

    Args:
        prompt: 完整 prompt 文本。
        temperature: 采样温度。
        max_tokens: 最大输出 token 数。

    Returns:
        LLM 返回的文本。

    Raises:
        最后一次重试的异常（重试耗尽时）。
    """
    client = _get_client()
    last_exc: Exception | None = None

    for attempt in range(_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            return content.strip() if content else ""

        except Exception as exc:
            last_exc = exc
            if _is_retryable(exc) and attempt < _MAX_RETRIES - 1:
                backoff = _BASE_BACKOFF * (2 ** attempt)
                logger.warning(
                    "LLM 调用失败 (attempt %d/%d): %s, %.1fs 后重试",
                    attempt + 1, _MAX_RETRIES, exc, backoff,
                )
                time.sleep(backoff)
            else:
                raise

    raise last_exc  # type: ignore[misc]


def call_llm_stream(
    prompt: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> Generator[str, None, None]:
    """带重试的流式 LLM 调用。

    对连接阶段的错误自动重试。流开始后的中断不重试（部分 token 已发送）。

    Args:
        prompt: 完整 prompt 文本。
        temperature: 采样温度。
        max_tokens: 最大输出 token 数。

    Yields:
        逐步返回的 token 片段。
    """
    client = _get_client()

    for attempt in range(_MAX_RETRIES):
        try:
            stream = client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
            return

        except Exception as exc:
            if _is_retryable(exc) and attempt < _MAX_RETRIES - 1:
                backoff = _BASE_BACKOFF * (2 ** attempt)
                logger.warning(
                    "LLM 流式调用失败 (attempt %d/%d): %s, %.1fs 后重试",
                    attempt + 1, _MAX_RETRIES, exc, backoff,
                )
                time.sleep(backoff)
            else:
                raise
