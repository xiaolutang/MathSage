"""
E2E 测试公共工具模块。

提供 SSE 流式 API 调用、事件收集、服务健康检查等共享工具。
供 test_agent_e2e.py 和 test_video_e2e.py 共同使用。
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# 配置常量
# ---------------------------------------------------------------------------

BASE_URL = "http://localhost:8000"
CHAT_URL = f"{BASE_URL}/api/chat"
HEALTH_URL = f"{BASE_URL}/api/health"
REQUEST_TIMEOUT = 120.0  # LLM 调用可能较慢


# ---------------------------------------------------------------------------
# 服务可用性检查
# ---------------------------------------------------------------------------


def service_available() -> bool:
    """检查后端服务是否可用。

    Returns:
        True 如果健康检查返回 200，否则 False。
    """
    try:
        resp = httpx.get(HEALTH_URL, timeout=5.0)
        return resp.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException):
        return False


# ---------------------------------------------------------------------------
# SSE Chat API 调用
# ---------------------------------------------------------------------------


def call_chat_api(
    message: str,
    conversation_id: str | None = None,
    force_video: bool = False,
    timeout: float = REQUEST_TIMEOUT,
) -> dict[str, Any]:
    """调用 Chat SSE API，收集所有事件并返回结构化结果。

    Args:
        message: 用户消息文本。
        conversation_id: 会话 ID，为空时自动生成。
        force_video: 是否强制触发视频渲染（测试注入参数）。
        timeout: HTTP 请求超时时间（秒）。

    Returns:
        {
            "events": [(event_type, data_dict), ...],
            "answer": str,
            "citations": list,
            "steps": list[str],
            "video_events": list[dict],
            "done_data": dict | None,
            "error_data": dict | None,
            "conversation_id": str,
        }
    """
    if conversation_id is None:
        conversation_id = f"e2e-test-{int(time.time() * 1000)}"

    events = []
    token_parts = []
    citations = []
    steps = []
    video_events = []
    done_data = None
    error_data = None

    payload = {"message": message, "conversation_id": conversation_id}
    if force_video:
        payload["force_video"] = True

    with httpx.stream(
        "POST",
        CHAT_URL,
        json=payload,
        timeout=timeout,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            try:
                data = json.loads(line[6:])
            except json.JSONDecodeError:
                continue

            event_type = data.get("type", "unknown")
            events.append((event_type, data))

            if event_type == "token":
                token_parts.append(data.get("content", ""))
            elif event_type == "citation":
                citations = data.get("citations", [])
            elif event_type == "step":
                steps.append(data.get("step_name", ""))
            elif event_type == "video":
                video_events.append(data)
            elif event_type == "done":
                done_data = data
            elif event_type == "error":
                error_data = data

    # 完整回答：优先用 done 事件中的 answer，否则拼接 tokens
    answer = ""
    if done_data and done_data.get("answer"):
        answer = done_data["answer"]
    elif token_parts:
        answer = "".join(token_parts)

    return {
        "events": events,
        "answer": answer,
        "citations": citations,
        "steps": steps,
        "video_events": video_events,
        "done_data": done_data,
        "error_data": error_data,
        "conversation_id": conversation_id,
    }
