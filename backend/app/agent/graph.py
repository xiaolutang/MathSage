"""
LangGraph StateGraph 组装模块。

将所有 Agent 节点组装为 LangGraph StateGraph，配置条件路由和重试机制。

图结构：
  START → rewrite → retrieve → assess → (条件路由) → intent → (条件路由) → generate/chitchat/reject → END

条件路由：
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
import sqlite3
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes.assess import assess_node, route_after_assess
from app.agent.nodes.chitchat import chitchat_node
from app.agent.nodes.generate import generate_node, reject_node
from app.agent.nodes.intent import intent_node, route_after_intent
from app.agent.nodes.retrieve import retrieve_node
from app.agent.nodes.rewrite import rewrite_node
from app.agent.state import AgentState

logger = logging.getLogger(__name__)


def build_graph(
    checkpoint_path: Optional[str] = None,
) -> "CompiledStateGraph":
    """组装 LangGraph StateGraph 并返回编译后的图。

    Args:
        checkpoint_path: SQLite 数据库文件路径。
            - 提供路径时启用 SqliteSaver checkpointer，支持对话持久化。
            - 为 None 时不启用 checkpointer。

    Returns:
        编译后的 CompiledStateGraph 实例，可直接调用 invoke() / stream()。
    """
    # 创建 StateGraph
    graph = StateGraph(AgentState)

    # 添加节点
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("assess", assess_node)
    graph.add_node("intent", intent_node)
    graph.add_node("generate", generate_node)
    graph.add_node("chitchat", chitchat_node)
    graph.add_node("reject", reject_node)

    # 添加固定边
    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "assess")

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

    # generate、chitchat 和 reject 指向 END
    graph.add_edge("generate", END)
    graph.add_edge("chitchat", END)
    graph.add_edge("reject", END)

    # 配置 checkpointer
    checkpointer = None
    if checkpoint_path is not None:
        conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
        checkpointer = SqliteSaver(conn)
        logger.info("SqliteSaver checkpointer 已启用: %s", checkpoint_path)

    # 编译图
    compiled = graph.compile(checkpointer=checkpointer)
    logger.info("StateGraph 编译完成，节点: rewrite→retrieve→assess→intent→generate/chitchat/reject")

    return compiled
