"""
Chat SSE 路由。

提供 POST /api/chat 端点，处理用户对话请求。
支持 SSE 真流式返回（B040: graph.astream_events）。

CONTRACT-001: Chat SSE 流式接口

请求格式：
    POST /api/chat
    Content-Type: application/json
    {"message": "什么是函数？", "conversation_id": "uuid-string | null"}

流式响应（SSE）：
    Content-Type: text/event-stream

    event: step
    data: {"type": "step", "step_name": "retrieve", "step_label": "正在检索教材..."}

    event: token
    data: {"type": "token", "content": "根据"}

    event: token
    data: {"type": "token", "content": "高中数学..."}

    event: citation
    data: {"type": "citation", "citations": [...]}

    event: video  (可选，仅匹配到预制视频时)
    data: {"type": "video", "video_url": "/api/videos/limit.mp4", "title": "函数的极限", "duration": 90}

    event: done
    data: {"type": "done", "rewritten_query": "..."}

    event: error
    data: {"type": "error", "message": "...", "code": "AGENT_ERROR"}
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import build_graph
from app.agent.state import default_agent_state, extract_agent_output
from app.api.db import (
    _write_lock,
    create_pending_assistant_message,
    finalize_assistant_message,
    finalize_assistant_message_strict,
    get_connection,
    get_conversation_messages,
    init_conversation_strict,
    save_message,
    save_message_strict,
)
from app.config import settings
from app.video import build_video_event
from app.video.renderer import render_video_cached

logger = logging.getLogger(__name__)

router = APIRouter()

# 共用的错误消息常量
_AGENT_ERROR_MSG = "Agent 处理失败，请重试"

# 队列容量上限，防止慢消费者导致内存膨胀
_QUEUE_MAX_SIZE = 10000

# 终态事件投递超时（秒），超时后 drain + put_nowait 防止断连死锁
_PUT_TIMEOUT_SECONDS = 5.0


def _is_droppable_event(item) -> bool:
    """判断事件是否可安全丢弃（仅 token 类事件）。"""
    return item is not None and isinstance(item, tuple) and item[0] == "token"


async def _drain_tokens_only(event_queue: asyncio.Queue) -> None:
    """从队列中移除所有 token 类事件，保留终态事件。"""
    temp = []
    # 取出所有事件
    while not event_queue.empty():
        try:
            temp.append(event_queue.get_nowait())
        except Exception:
            break
    # 只放回非 token 事件
    for item in temp:
        if not _is_droppable_event(item):
            try:
                event_queue.put_nowait(item)
            except asyncio.QueueFull:
                break


async def _safe_put_event(event_queue: asyncio.Queue, item, consumer_alive: bool) -> None:
    """安全投递事件到队列（断连安全，不会死锁）。

    策略：
    - consumer_alive 时使用超时阻塞 put（消费者正常 drain）
    - 超时或 consumer 断连后：
      - token 事件：drain tokens + put_nowait，QueueFull 时静默丢弃
      - 终态事件（citation/done/error/sentinel）：阻塞等待直到投递成功
        （用超时保护，每次循环先 drain tokens 腾空间）
    持久化已在此函数调用前完成，事件丢弃不影响数据安全。
    """
    if consumer_alive:
        try:
            await asyncio.wait_for(event_queue.put(item), timeout=_PUT_TIMEOUT_SECONDS)
            return
        except asyncio.TimeoutError:
            pass

    # 断连/超时路径：drain token 腾出空间
    await _drain_tokens_only(event_queue)

    if _is_droppable_event(item):
        # token 事件：可丢弃
        try:
            event_queue.put_nowait(item)
        except asyncio.QueueFull:
            pass
    else:
        # 终态事件：反复 drain tokens + 阻塞等待直到投递成功
        # 后台 task 中运行，不应无限阻塞，但需要最终保证投递
        for _ in range(20):  # 安全上界，防止极端情况无限循环
            try:
                event_queue.put_nowait(item)
                return
            except asyncio.QueueFull:
                await _drain_tokens_only(event_queue)
                # 等待消费者消费一些事件（超时保护）
                await asyncio.sleep(0.1)
        # 最终兜底：强制 drain 全部 token 后再次尝试
        # （如果队列只有终态事件，不会 drain 任何内容，此时
        # maxsize 已不足以容纳所有终态事件，记录错误）
        await _drain_tokens_only(event_queue)
        try:
            event_queue.put_nowait(item)
        except asyncio.QueueFull:
            logger.error("Failed to enqueue terminal event after exhaustive retry")

# 后台 graph 任务集合，防止 SSE 断连后任务被 GC
_background_tasks: set[asyncio.Task] = set()


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """Chat 请求体模型。

    Attributes:
        message: 用户消息文本，不能为空。
        conversation_id: 会话 ID。为空时服务端自动生成 UUID。
        force_video: 测试注入参数，强制触发按需视频渲染。
    """

    message: str = Field(..., min_length=1, description="用户消息文本")
    conversation_id: Optional[str] = Field(default=None, description="会话 ID，为空时自动生成")
    force_video: bool = Field(default=False, description="测试注入：强制触发按需视频渲染")


# ---------------------------------------------------------------------------
# Citation 序列化 helper
# ---------------------------------------------------------------------------


def _serialize_citations(citations_raw: list) -> list[dict]:
    """将 citations 列表序列化为 dict 列表。

    支持 Citation Pydantic 对象、dict、及其他类型。

    Args:
        citations_raw: 原始 citations 列表。

    Returns:
        序列化后的 dict 列表。
    """
    citations = []
    for cit in citations_raw:
        if hasattr(cit, "model_dump"):
            citations.append(cit.model_dump())
        elif isinstance(cit, dict):
            citations.append(cit)
        else:
            citations.append(str(cit))
    return citations


# ---------------------------------------------------------------------------
# Graph 实例管理
# ---------------------------------------------------------------------------

# 模块级缓存：编译后的 graph 实例
_compiled_graph = None


def _get_graph():
    """获取或创建编译后的 LangGraph 实例。

    使用模块级缓存避免重复编译。
    流式路径使用 build_graph(streaming=True)，不启用 checkpointer。

    Returns:
        编译后的 CompiledStateGraph 实例。
    """
    global _compiled_graph
    if _compiled_graph is None:
        checkpoint_path = settings.CHECKPOINT_DB
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        _compiled_graph = build_graph(checkpoint_path=checkpoint_path, streaming=True)
        logger.info("Compiled streaming graph initialized (no checkpoint for streaming path)")
    return _compiled_graph


# ---------------------------------------------------------------------------
# SSE 事件生成器
# ---------------------------------------------------------------------------


def _build_sse_event(event_type: str, data: dict) -> dict:
    """构建 SSE 事件字典。

    Args:
        event_type: 事件类型（token, citation, done, error）。
        data: 事件数据字典。

    Returns:
        SSE 事件字典，包含 event 和 data 字段。
    """
    return {
        "event": event_type,
        "data": json.dumps(data, ensure_ascii=False),
    }


# 步骤名称 → 用户可见文案
_STEP_LABELS: dict[str, str] = {
    "rewrite": "正在理解你的问题...",
    "retrieve": "正在检索教材...",
    "assess": "检索完成，正在评估质量...",
    "intent": "正在分析问题类型...",
    "generate": "正在组织回答...",
    "chitchat": "正在思考...",
    "reject": "未找到相关内容",
    "video_render": "正在制作教学视频...",
}

# 终端节点名称集合（这些节点执行后图到达 END）
# generate 不再是终端节点（generate → harness → END）
_TERMINAL_NODES = {"harness", "chitchat", "reject"}


def _cleanup_pending_placeholder(
    conversation_id: str,
    assistant_message_id: Optional[int],
) -> None:
    """清理 pending assistant 消息占位行。

    在 graph 执行异常、持久化失败或无终态节点时调用。
    优先 finalize 占位行；若占位行已不存在（rowcount==0），
    回退到 save_message 插入新的错误消息行。
    """
    if assistant_message_id is not None:
        try:
            finalize_assistant_message_strict(
                conversation_id, assistant_message_id,
                _AGENT_ERROR_MSG, citations=[],
            )
            return
        except Exception:
            logger.exception(
                "Failed to finalize pending placeholder for conv=%s, falling back to save_message",
                conversation_id,
            )
    # 占位行不存在或 finalize 失败：插入新的错误消息行
    try:
        save_message(
            conversation_id, "assistant",
            _AGENT_ERROR_MSG, citations=[],
        )
    except Exception:
        logger.exception(
            "Failed to save error message for conv=%s",
            conversation_id,
            )


def _rollback_empty_conversation(conversation_id: str) -> None:
    """回滚无消息的空 conversation 行。

    在 SSE 早期取消或异常时，如果用户消息未成功保存，
    conversation 行已由 init_conversation_strict 创建但无任何 message，
    需要清理以避免留下孤立会话。
    """
    try:
        with get_connection() as conn:
            with _write_lock:
                # 仅删除无消息的空 conversation
                conn.execute(
                    """DELETE FROM conversations WHERE id = ?
                    AND NOT EXISTS (SELECT 1 FROM messages WHERE conversation_id = ? LIMIT 1)""",
                    (conversation_id, conversation_id),
                )
                conn.commit()
    except Exception:
        logger.exception("Failed to rollback empty conversation %s", conversation_id)


async def _persist_assistant_message(
    conversation_id: str,
    assistant_message_id: Optional[int],
    answer: str,
    serialized_citations: list[dict],
    video_event: Optional[dict] = None,
) -> None:
    """异步持久化 assistant 消息（严格模式）。

    使用严格模式 DB 操作，确保写入失败时抛出异常，
    使调用方（_run_graph_to_completion）可感知并阻止 done 事件。
    """
    if assistant_message_id is not None:
        await asyncio.to_thread(
            finalize_assistant_message_strict,
            conversation_id,
            assistant_message_id,
            answer,
            citations=serialized_citations,
            video=video_event,
        )
    else:
        await asyncio.to_thread(
            save_message_strict,
            conversation_id,
            "assistant",
            answer,
            citations=serialized_citations,
            video=video_event,
        )


async def _sse_event_generator(message: str, conversation_id: str, app_state: object, force_video: bool = False):
    """生成 SSE 事件的异步生成器（B040: 真流式 + 断连安全）。

    架构：asyncio.create_task + asyncio.Queue

    graph.astream_events() 在后台 asyncio.Task 中运行（_run_graph_to_completion），
    通过 asyncio.Queue 将事件传递给 SSE 消费者。

    断连安全：
    - SSE 消费者被取消（客户端断连）时，后台 graph 任务继续执行
    - graph 任务负责所有副作用（持久化），SSE 消费者是纯读者
    - 即使客户端断连，已生成的回答仍会被持久化

    事件处理：
    - on_chat_model_stream → SSE token 事件（实时推送）
    - on_chain_end 终端节点 → 持久化 → citation + done 事件

    持久化在 done 事件放入队列之前完成，保证 done = 已持久化。
    """
    graph = _get_graph()
    config: dict = {"configurable": {"thread_id": conversation_id}}

    # 注入 lifespan 创建的 RAG 组件到 graph config
    if app_state is not None:
        for key in ("rag_retriever", "rag_reranker", "rag_embedder", "rag_vector_store"):
            component = getattr(app_state, key, None)
            if component is not None:
                config["configurable"][key] = component

    assistant_message_id: Optional[int] = None
    graph_task_started = False
    user_message_saved = False

    try:
        state = default_agent_state(query=message)
        if force_video:
            state["force_video"] = True

        # 加载对话历史（流式图无 checkpointer，需手动注入历史消息）
        # 必须在 save_message 之前加载，避免历史包含当前消息导致重复
        history = await asyncio.to_thread(get_conversation_messages, conversation_id)
        if history:
            from langchain_core.messages import AIMessage as _AIMsg, HumanMessage as _HMsg
            prev_msgs = []
            for msg in history:
                if msg["role"] == "user":
                    prev_msgs.append(_HMsg(content=msg["content"]))
                elif msg["role"] == "assistant" and msg.get("content"):
                    # 过滤空/pending assistant 消息，避免污染上下文
                    prev_msgs.append(_AIMsg(content=msg["content"]))
            # default_agent_state 已包含当前消息，历史插入前面
            state["messages"] = prev_msgs + state["messages"]

        # 保存用户消息（严格模式：失败时中断流程，避免 user 消息丢失后 graph 继续执行）
        await asyncio.to_thread(save_message_strict, conversation_id, "user", message)
        user_message_saved = True

        # 创建 pending assistant 占位行
        # 使用 holder 捕获线程返回值，防止 CancelledError 期间丢失 message_id
        _pending_id_holder: list = [None]

        def _create_and_capture(conv_id: str):
            _pending_id_holder[0] = create_pending_assistant_message(conv_id)
            return _pending_id_holder[0]

        try:
            assistant_message_id = await asyncio.to_thread(
                _create_and_capture, conversation_id,
            )
        except asyncio.CancelledError:
            # 线程可能已完成但 ID 未赋值到 assistant_message_id
            if _pending_id_holder[0] is not None:
                _cleanup_pending_placeholder(conversation_id, _pending_id_holder[0])
            raise

        # 内部队列：graph 任务 → SSE 消费者（有界，防止慢消费者内存膨胀）
        event_queue: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_MAX_SIZE)
        # 断连标志：SSE 消费者取消后置 False，graph 任务停止 enqueuing token
        consumer_alive = True

        async def _run_graph_to_completion():
            """后台运行 graph，消费 astream_events，处理持久化。

            所有副作用（DB 写入）在此函数内完成。
            SSE 消费者是纯读者，不产生副作用。
            客户端断连后此任务继续运行，确保回答被持久化。
            断连后不再 enqueuing token 事件，仅保留持久化所需的终态事件，
            避免无界队列导致内存压力。
            """
            final_output: dict = {}
            has_sent_tokens = False
            persisted = False
            sent_steps: set[str] = set()

            try:
                async for event in graph.astream_events(state, config, version="v2"):
                    event_name = event.get("event", "")

                    # ---- on_chain_start: 步骤进度事件 ----
                    if event_name == "on_chain_start":
                        node_name = event.get("name", "")
                        if node_name in _STEP_LABELS and node_name not in sent_steps:
                            sent_steps.add(node_name)
                            if consumer_alive:
                                try:
                                    event_queue.put_nowait(("step", {
                                        "type": "step",
                                        "step_name": node_name,
                                        "step_label": _STEP_LABELS[node_name],
                                    }))
                                except asyncio.QueueFull:
                                    pass

                    # ---- on_chat_model_stream: LLM token 事件 ----
                    if event_name == "on_chat_model_stream":
                        chunk_data = event.get("data", {}).get("chunk")
                        if chunk_data is not None:
                            content = ""
                            if hasattr(chunk_data, "content"):
                                content = chunk_data.content
                            elif isinstance(chunk_data, str):
                                content = chunk_data
                            if content:
                                has_sent_tokens = True
                                # 断连后停止 enqueuing token，避免无界增长
                                if consumer_alive:
                                    try:
                                        event_queue.put_nowait(("token", {
                                            "type": "token",
                                            "content": content,
                                        }))
                                    except asyncio.QueueFull:
                                        # 慢消费者：丢弃 token（仅影响实时显示，不影响最终回答）
                                        pass

                    # ---- on_chain_end: 累积所有节点 output ----
                    elif event_name == "on_chain_end":
                        node_name = event.get("name", "")
                        node_output = event.get("data", {}).get("output", {})

                        # 累积所有节点的 output（包括中间节点 rewrite/retrieve）
                        if isinstance(node_output, dict):
                            for k, v in node_output.items():
                                final_output[k] = v

                        if node_name not in _TERMINAL_NODES:
                            continue

                        # 通过 DTO 边界提取输出（B037 契约）
                        output = extract_agent_output(final_output)

                        # 持久化 assistant 消息（在 done 之前，确保 done = 已持久化）
                        serialized_citations = _serialize_citations(output["citations"])
                        # 视频匹配提前：持久化需要 video_event
                        video_event = build_video_event(
                            output["rewritten_query"] or message,
                            serialized_citations,
                        )
                        try:
                            await _persist_assistant_message(
                                conversation_id, assistant_message_id,
                                output["answer"], serialized_citations,
                                video_event=video_event,
                            )
                            persisted = True
                        except Exception as persist_err:
                            logger.error("Persistence failed: %s", persist_err)
                            await asyncio.to_thread(
                                _cleanup_pending_placeholder,
                                conversation_id, assistant_message_id,
                            )
                            await _safe_put_event(event_queue, ("error", {
                                "type": "error",
                                "message": _AGENT_ERROR_MSG,
                                "code": "AGENT_ERROR",
                                "conversation_id": conversation_id,
                            }), consumer_alive)
                            return

                        if node_name == "harness":
                            # harness 终端节点 (generate → harness → END)
                            # token 可能已通过 on_chat_model_stream 发送
                            if not has_sent_tokens and output["answer"]:
                                await _safe_put_event(event_queue, ("token", {
                                    "type": "token",
                                    "content": output["answer"],
                                }), consumer_alive)

                            # 发送 citation 事件
                            await _safe_put_event(event_queue, ("citation", {
                                "type": "citation",
                                "citations": serialized_citations,
                            }), consumer_alive)

                            # 视频事件：优先使用预制视频，无匹配时按需渲染
                            on_demand_video = None
                            if video_event is None and output.get("needs_video"):
                                video_description = output.get("video_description", "")
                                if video_description:
                                    await _safe_put_event(event_queue, ("step", {
                                        "type": "step",
                                        "step_name": "video_render",
                                        "step_label": _STEP_LABELS["video_render"],
                                    }), consumer_alive)
                                    video_url = await asyncio.to_thread(
                                        render_video_cached, video_description,
                                    )
                                    if video_url:
                                        on_demand_video = {
                                            "type": "video",
                                            "video_url": video_url,
                                            "title": video_description[:30],
                                            "duration": 0,
                                        }

                            final_video = video_event or on_demand_video
                            if final_video is not None:
                                await _safe_put_event(event_queue, ("video", final_video), consumer_alive)

                            # done 事件（持久化已完成，携带完整 answer 防止 token 丢失时前端显示不完整）
                            await _safe_put_event(event_queue, ("done", {
                                "type": "done",
                                "conversation_id": conversation_id,
                                "rewritten_query": output["rewritten_query"],
                                "retrieved_contexts": output["retrieved_contexts"],
                                "answer": output["answer"],
                            }), consumer_alive)

                        elif node_name in ("chitchat", "reject"):
                            if output["answer"]:
                                await _safe_put_event(event_queue, ("token", {
                                    "type": "token",
                                    "content": output["answer"],
                                }), consumer_alive)

                            # done 事件（持久化已完成，携带完整 answer）
                            await _safe_put_event(event_queue, ("done", {
                                "type": "done",
                                "conversation_id": conversation_id,
                                "rewritten_query": output["rewritten_query"],
                                "retrieved_contexts": output["retrieved_contexts"],
                                "answer": output["answer"],
                            }), consumer_alive)

                # 安全兜底：流结束但未持久化（不应发生）
                if not persisted:
                    logger.warning("astream_events completed without persisting")
                    await asyncio.to_thread(
                        _cleanup_pending_placeholder,
                        conversation_id, assistant_message_id,
                    )
                    await _safe_put_event(event_queue, ("error", {
                        "type": "error",
                        "message": _AGENT_ERROR_MSG,
                        "code": "AGENT_ERROR",
                        "conversation_id": conversation_id,
                    }), consumer_alive)

            except Exception as e:
                logger.error("Graph execution failed: %s", e, exc_info=True)
                await asyncio.to_thread(
                    _cleanup_pending_placeholder,
                    conversation_id, assistant_message_id,
                )
                await _safe_put_event(event_queue, ("error", {
                    "type": "error",
                    "message": _AGENT_ERROR_MSG,
                    "code": "AGENT_ERROR",
                    "conversation_id": conversation_id,
                }), consumer_alive)

            finally:
                # Sentinel：通知 SSE 消费者 graph 任务已完成
                await _safe_put_event(event_queue, None, consumer_alive)

        # 启动后台 graph 任务（SSE 断连后继续运行，确保持久化）
        graph_task = asyncio.create_task(_run_graph_to_completion())
        _background_tasks.add(graph_task)
        graph_task.add_done_callback(_background_tasks.discard)
        graph_task_started = True

        # SSE 消费者：从队列读取事件并 yield（纯读者，无副作用）
        try:
            while True:
                try:
                    item = await asyncio.wait_for(event_queue.get(), timeout=30.0)
                except asyncio.TimeoutError:
                    if graph_task.done():
                        break
                    continue

                if item is None:
                    break

                event_type, data = item
                yield _build_sse_event(event_type, data)

                if event_type in ("done", "error"):
                    break

        except asyncio.CancelledError:
            # SSE 消费者被取消（客户端断连）
            # 通知 graph 任务停止 enqueuing token，避免无界队列
            consumer_alive = False
            # graph_task 继续运行，确保持久化完成
            logger.info("SSE consumer cancelled, graph task continues for persistence")
            raise

    except asyncio.CancelledError:
        # Setup 阶段的取消：清理已创建的占位行
        # 注：graph_task_started 在 create_task() 之后立即设为 True，
        # 中间无 await，因此正常情况下此分支仅在 setup await 被取消时触发
        # 使用同步调用避免 await 在已取消的 task 中被 re-cancel
        if not graph_task_started:
            if assistant_message_id is not None:
                _cleanup_pending_placeholder(conversation_id, assistant_message_id)
            # 用户消息未保存 → 回滚空 conversation 行
            if not user_message_saved:
                _rollback_empty_conversation(conversation_id)
        raise

    except Exception as e:
        logger.error("Unexpected error in SSE generator: %s", e, exc_info=True)
        # 仅在用户消息已保存后才清理/创建 assistant 错误行，
        # 避免用户消息保存失败时创建孤立的 assistant 错误消息
        if user_message_saved:
            _cleanup_pending_placeholder(conversation_id, assistant_message_id)
        else:
            _rollback_empty_conversation(conversation_id)
        yield _build_sse_event("error", {
            "type": "error",
            "message": _AGENT_ERROR_MSG,
            "code": "AGENT_ERROR",
            "conversation_id": conversation_id,
        })


# ---------------------------------------------------------------------------
# 路由端点
# ---------------------------------------------------------------------------


@router.post("/chat")
async def chat(chat_request: ChatRequest, request: Request):
    """Chat 端点。

    接收用户消息，通过 LangGraph Agent 处理。
    conversation_id 为空时自动生成 UUID，首条消息自动生成会话标题。

    SSE 事件流包含 token / citation / done / error 四种事件类型。

    Args:
        chat_request: Chat 请求体，包含 message 和可选的 conversation_id。
        request: FastAPI Request 对象，用于获取 app.state 中的 RAG 组件。

    Returns:
        EventSourceResponse (SSE 流式响应)。

    Raises:
        HTTPException 422: message 为空（Pydantic 验证）。
    """
    # 解析或生成 conversation_id
    conversation_id = chat_request.conversation_id
    if not conversation_id:
        conversation_id = str(uuid.uuid4())

    # 初始化会话元数据（严格模式：失败时返回 HTTP 500，不进入 SSE）
    try:
        await asyncio.to_thread(init_conversation_strict, conversation_id, chat_request.message)
    except Exception as e:
        logger.error("Failed to init conversation %s: %s", conversation_id, e)
        raise HTTPException(status_code=500, detail="会话初始化失败，请重试") from e

    # SSE 流式响应
    return EventSourceResponse(
        _sse_event_generator(
            chat_request.message,
            conversation_id,
            request.app.state,
            force_video=chat_request.force_video,
        )
    )
