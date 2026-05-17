"""
LangGraph StateGraph 组装模块。

将所有 Agent 节点组装为 LangGraph StateGraph，配置条件路由和重试机制。

图结构：
  START → (条件路由) → rewrite → retrieve → assess → (条件路由) → intent → (条件路由) → generate/chitchat/reject → END
                 ↘ chitchat → END
                 ↘ rewrite → retrieve → intent (追问路径，跳过 assess)

条件路由：
  - route_after_start:
    - chitchat → chitchat（问候/能力询问）
    - follow-up → rewrite（追问走跳过 assess 的路径）
    - 其他 → rewrite（正常路径）
  - assess 后：
    - proceed → intent（检索质量达标）
    - retry → rewrite（检索质量不足，重试）
    - fail → reject（重试次数耗尽）
  - intent 后：
    - generate（math_concept / math_reasoning / math_image）
    - chitchat（chitchat — 问候/能力询问）
    - reject（out_of_scope）

使用 SqliteSaver 作为 checkpointer 实现对话持久化。
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import atexit
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes.assess import assess_node, route_after_assess
from app.agent.nodes.chitchat import chitchat_node, is_chitchat
from app.agent.nodes.generate import generate_node, generate_node_stream, reject_node
from app.agent.nodes.harness import harness_node
from app.agent.nodes.intent import intent_node, is_follow_up, route_after_intent
from app.agent.nodes.retrieve import retrieve_node
from app.agent.nodes.rewrite import rewrite_node
from app.agent.state import AgentState, extract_query

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 视频请求检测
# ---------------------------------------------------------------------------

_VIDEO_REQUEST_RE = re.compile(
    r"做.*?视频|生成.*?视频|视频.*?讲解|视频.*?演示|动画.*?演示|"
    r"动画.*?解释|用.*?视频|视频.*?说明|来个.*?视频|给我.*?视频|"
    r"看.*?视频|能.*?视频|可以.*?视频",
    re.IGNORECASE,
)


def is_video_request(query: str) -> bool:
    """判断 query 是否为视频生成请求。"""
    return bool(_VIDEO_REQUEST_RE.search(query))


def cleanup_checkpoints(conversation_id: str, checkpoint_db: str) -> None:
    """清理指定会话的 LangGraph checkpoint 数据。

    使用批量 SQL 删除替代逐条 saver.delete()，将 N 次事务合并为 1 次。

    Args:
        conversation_id: 要清理的会话 ID。
        checkpoint_db: checkpoint 数据库文件路径。
    """
    try:
        if not os.path.exists(checkpoint_db):
            return

        conn = sqlite3.connect(checkpoint_db, check_same_thread=False)
        try:
            # 批量删除：清理该 thread_id 的所有 checkpoint 相关数据
            cursor = conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?",
                (conversation_id,),
            )
            # SqliteSaver 还会写入 writes 和 checkpoint_blobs 表
            for table in ("writes", "checkpoint_blobs"):
                try:
                    conn.execute(
                        f"DELETE FROM {table} WHERE thread_id = ?",
                        (conversation_id,),
                    )
                except Exception:
                    pass  # 表可能不存在（旧版本 SqliteSaver）
            conn.commit()
            deleted = cursor.rowcount
            if deleted > 0:
                logger.info(
                    "Cleaned up %d checkpoints for conversation %s",
                    deleted, conversation_id,
                )
        finally:
            conn.close()
    except Exception as e:
        logger.warning("Failed to clean up checkpoints for %s: %s", conversation_id, e)


def route_after_start(state: dict) -> str:
    """START 节点后的路由函数。

    四路分流：
    1. chitchat 查询 → chitchat 节点（跳过检索管道）
    2. 视频请求 → rewrite 节点（标记 force_video，走正常检索管道）
    3. 追问查询 → rewrite 节点（走跳过 assess 的路径）
    4. 其他查询 → rewrite 节点（走正常 assess 路径）

    Args:
        state: AgentState 字典。

    Returns:
        路由字符串：'chitchat' | 'video_request' | 'rewrite_followup' | 'rewrite'
    """
    query = extract_query(state)
    if is_chitchat(query):
        logger.info("入口预检命中 chitchat，跳过检索管道: query='%s'", query[:50])
        return "chitchat"

    if is_video_request(query):
        logger.info("入口预检命中视频请求，标记 force_video: query='%s'", query[:50])
        # 直接修改 state（路由函数在图执行线程内，修改安全）
        state["force_video"] = True
        return "video_request"

    messages = state.get("messages", [])
    if is_follow_up(query, messages):
        logger.info("追问检测命中，走跳过 assess 路径: query='%s'", query[:50])
        return "rewrite_followup"

    return "rewrite"


def route_after_retrieve(state: dict) -> str:
    """retrieve 后路由：追问直接到 intent，其他走 assess。

    优先读取 state['is_follow_up'] 缓存，避免重复计算。
    """
    follow_up = state.get("is_follow_up")
    if follow_up is None:
        # 缓存未命中（理论上不应发生），兜底计算
        query = extract_query(state)
        messages = state.get("messages", [])
        follow_up = is_follow_up(query, messages)
    if follow_up:
        return "intent"
    return "assess"


def build_graph(
    checkpoint_path: Optional[str] = None,
    *,
    streaming: bool = False,
) -> "CompiledStateGraph":
    """组装 LangGraph StateGraph 并返回编译后的图。

    Args:
        checkpoint_path: SQLite 数据库文件路径。
            - 提供路径时启用 SqliteSaver checkpointer，支持对话持久化。
            - 为 None 时不启用 checkpointer。
        streaming: 是否启用流式 generate 节点。
            - False（默认）: 使用同步 generate_node，兼容 invoke() 调用。
            - True: 使用异步 generate_node_stream，配合 astream_events() 真流式。

    Returns:
        编译后的 CompiledStateGraph 实例，可直接调用 invoke() / stream() / astream_events()。
    """
    # 创建 StateGraph
    graph = StateGraph(AgentState)

    # 添加节点（streaming 参数控制 generate 节点的同步/异步版本）
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("assess", assess_node)
    graph.add_node("intent", intent_node)
    graph.add_node("generate", generate_node_stream if streaming else generate_node)
    graph.add_node("harness", harness_node)
    graph.add_node("chitchat", chitchat_node)
    graph.add_node("reject", reject_node)

    # START 后四路分流
    graph.add_conditional_edges(
        START,
        route_after_start,
        {
            "chitchat": "chitchat",
            "video_request": "rewrite",
            "rewrite_followup": "rewrite",
            "rewrite": "rewrite",
        },
    )

    # 正常路径：rewrite → retrieve → assess → (条件路由)
    graph.add_edge("rewrite", "retrieve")

    # assess 后条件路由
    graph.add_conditional_edges(
        "assess",
        route_after_assess,
        {
            "proceed": "intent",
            "retry": "rewrite",
            "fail": "reject",
        },
    )

    # retrieve 后条件路由：追问路径直接到 intent（跳过 assess），正常路径走 assess
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "intent": "intent",
            "assess": "assess",
        },
    )

    # intent 后条件路由
    graph.add_conditional_edges(
        "intent",
        route_after_intent,
        {
            "generate": "generate",
            "chitchat": "chitchat",
            "reject": "reject",
        },
    )

    # generate → harness → END（harness 校验通过后直接结束）
    graph.add_edge("generate", "harness")
    graph.add_edge("harness", END)
    graph.add_edge("chitchat", END)
    graph.add_edge("reject", END)

    # 配置 checkpointer
    checkpointer = None
    if not streaming and checkpoint_path is not None:
        # 仅同步路径使用 SqliteSaver（其 async 方法未实现，不兼容 streaming 节点）
        conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
        checkpointer = SqliteSaver(conn)
        atexit.register(conn.close)
        logger.info("SqliteSaver checkpointer 已启用: %s", checkpoint_path)

    # 编译图
    compiled = graph.compile(checkpointer=checkpointer)
    logger.info("StateGraph 编译完成，节点: START→(precheck)→rewrite→retrieve→(followup?intent:assess)→intent→generate/chitchat/reject")

    return compiled
