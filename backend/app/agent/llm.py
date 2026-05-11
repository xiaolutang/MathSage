"""
Agent LLM 调用工具模块。

提供带重试 + 指数退避的 LLM 调用封装，供所有 Agent 节点复用。
统一处理 429 限流、网络超时等瞬时错误。

同步接口：call_llm(prompt) — 被所有非流式节点（rewrite/intent/assess）使用。
异步流式接口：async_call_llm_stream(messages) — 被 generate_node_stream 使用，
  通过 graph.astream_events() 向 SSE 层推送 token 事件。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator

from openai import APIConnectionError, APIError, APIStatusError, OpenAI

from app.config import settings
from langfuse import observe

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


@observe(name="llm-call", as_type="generation")
def _call_llm_with_retry(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """带重试的阻塞式 LLM 调用（内部实现）。

    对 429/5xx/网络错误自动重试（指数退避），最多 3 次。
    非重试类错误（如 400 参数错误）直接抛出。
    """
    client = _get_client()
    last_exc: Exception | None = None

    for attempt in range(_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=messages,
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


def call_llm(
    prompt: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """带重试的阻塞式 LLM 调用（单 prompt 字符串）。

    将 prompt 包装为单条 user message 后调用 _call_llm_with_retry。
    供 rewrite/intent/assess 等非多轮场景使用。

    Args:
        prompt: 完整 prompt 文本。
        temperature: 采样温度。
        max_tokens: 最大输出 token 数。

    Returns:
        LLM 返回的文本。
    """
    return _call_llm_with_retry(
        [{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )


def call_llm_messages(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """带重试的阻塞式 LLM 调用（标准多轮 messages 格式）。

    接受 list[dict] 格式的 messages（OpenAI chat.completions 原生格式），
    直接传给 chat.completions.create()。用于 generate 节点的多轮对话场景。

    Args:
        messages: OpenAI 格式消息列表，每项为 {"role": ..., "content": ...}。
        temperature: 采样温度。
        max_tokens: 最大输出 token 数。

    Returns:
        LLM 返回的文本。
    """
    return _call_llm_with_retry(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def check_llm_reachable(*, timeout: float = 5.0) -> bool:
    """检测 LLM API 可达性（公共接口，供 health check 调用）。

    发送一个最小请求（max_tokens=1）验证 API 连通性。

    Args:
        timeout: 请求超时秒数。

    Returns:
        True 表示可达，False 表示不可达。
    """
    try:
        client = _get_client()
        client_with_timeout = client.with_options(timeout=timeout)
        response = client_with_timeout.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )
        return bool(response.choices)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 异步流式调用（基于 langchain_openai.ChatOpenAI）
#
# 注意：与同步路径（直接使用 OpenAI SDK）不同，流式路径必须使用 ChatOpenAI，
# 因为 LangGraph 的 astream_events 只能捕获 LangChain runnable 的调用，
# 原始 AsyncOpenAI.astream() 不会产生 on_chat_model_stream 事件。
# 两条路径共享相同的 newapi base_url/api_key/model 配置。
# ---------------------------------------------------------------------------


async def async_call_llm_stream(
    messages: list,
    *,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> AsyncGenerator[str, None]:
    """异步流式 LLM 调用，yield 每个 token 文本。

    使用 langchain_openai.ChatOpenAI.astream() 流式调用 LLM。
    ChatOpenAI 是 LangChain runnable，LangGraph 的 astream_events 会自动
    捕获其流式调用，以 on_chat_model_stream 事件形式暴露给 API 层。
    内置 max_retries 处理 429/5xx/网络错误。

    Args:
        messages: LangChain 消息列表，如 [HumanMessage(content="...")]。
        temperature: 采样温度。
        max_tokens: 最大输出 token 数。

    Yields:
        LLM 输出的每个 token 文本片段。
    """
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        api_key=settings.NEWAPI_API_KEY,
        base_url=settings.NEWAPI_BASE_URL,
        streaming=True,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=_MAX_RETRIES,
    )

    async for chunk in llm.astream(messages):
        if chunk.content:
            yield chunk.content
