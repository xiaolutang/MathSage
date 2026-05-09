"""
LangGraph StateGraph 组装测试模块。

测试覆盖：
  1. 图节点正确连接（结构验证）
  2. assess 后 3 种路由路径（proceed/retry/fail）
  3. 重试计数不超过 MAX_RETRY_COUNT
  4. checkpoint 持久化和恢复
  5. 完整流程端到端执行
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from unittest import mock

import pytest

from app.agent.graph import build_graph
from app.agent.state import AgentState, IntentEnum, default_agent_state


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_all_nodes():
    """Mock 所有节点函数，避免真实 LLM / 检索调用。

    返回一个 dict，包含各节点的 MagicMock 对象，
    供测试中自定义行为。
    """
    with (
        mock.patch("app.agent.graph.rewrite_node") as rewrite,
        mock.patch("app.agent.graph.retrieve_node") as retrieve,
        mock.patch("app.agent.graph.assess_node") as assess,
        mock.patch("app.agent.graph.intent_node") as intent,
        mock.patch("app.agent.graph.generate_node") as generate,
        mock.patch("app.agent.graph.chitchat_node") as chitchat,
        mock.patch("app.agent.graph.reject_node") as reject,
    ):
        # 默认行为：各节点返回合理的状态更新
        rewrite.return_value = {"rewritten_query": "mock rewritten query"}
        retrieve.return_value = {
            "retrieved_chunks": [],
            "retrieval_score": 0.8,
        }
        assess.return_value = {"should_retry": False, "retry_count": 0}
        intent.return_value = {
            "intent": IntentEnum.MATH_CONCEPT,
            "intent_confidence": 0.9,
        }
        generate.return_value = {
            "messages": [],
            "answer": "mock answer",
            "citations": [],
        }
        chitchat.return_value = {
            "messages": [],
            "answer": "mock chitchat",
            "citations": [],
        }
        reject.return_value = {
            "messages": [],
            "answer": "mock reject",
            "citations": [],
        }

        yield {
            "rewrite": rewrite,
            "retrieve": retrieve,
            "assess": assess,
            "intent": intent,
            "generate": generate,
            "chitchat": chitchat,
            "reject": reject,
        }


@pytest.fixture
def tmp_sqlite_path():
    """创建临时 SQLite 数据库文件路径，测试后清理。"""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


# ---------------------------------------------------------------------------
# 1. 图结构验证
# ---------------------------------------------------------------------------


class TestGraphStructure:
    """测试 StateGraph 的节点和边是否正确组装。"""

    def test_build_graph_returns_compiled_graph(self):
        """build_graph() 应返回 CompiledStateGraph 实例。"""
        graph = build_graph()
        assert graph is not None
        # 验证返回类型
        type_name = type(graph).__name__
        assert "CompiledStateGraph" in type_name, f"Expected CompiledStateGraph, got {type_name}"

    def test_graph_has_all_required_nodes(self):
        """图应包含所有 6 个业务节点。"""
        graph = build_graph()
        # 获取图的节点名称
        node_names = set(graph.get_graph().nodes.keys())
        # __start__ 和 __end__ 是 LangGraph 自动添加的
        expected_nodes = {
            "__start__",
            "__end__",
            "rewrite",
            "retrieve",
            "assess",
            "intent",
            "generate",
            "chitchat",
            "reject",
        }
        assert expected_nodes.issubset(node_names), (
            f"Missing nodes: {expected_nodes - node_names}"
        )

    def test_graph_start_to_rewrite(self):
        """START 边应连接到 rewrite 节点。"""
        graph = build_graph()
        g = graph.get_graph()
        # 检查从 __start__ 出发的第一条边
        start_edges = [
            e for e in g.edges if e[0] == "__start__"
        ]
        targets = {e[1] for e in start_edges}
        assert "rewrite" in targets, f"START should connect to rewrite, got targets: {targets}"

    def test_graph_rewrite_to_retrieve(self):
        """rewrite 应连接到 retrieve。"""
        graph = build_graph()
        g = graph.get_graph()
        edges = [(e[0], e[1]) for e in g.edges]
        assert ("rewrite", "retrieve") in edges, "rewrite should connect to retrieve"

    def test_graph_retrieve_to_assess(self):
        """retrieve 应连接到 assess。"""
        graph = build_graph()
        g = graph.get_graph()
        edges = [(e[0], e[1]) for e in g.edges]
        assert ("retrieve", "assess") in edges, "retrieve should connect to assess"


# ---------------------------------------------------------------------------
# 2. 条件路由测试
# ---------------------------------------------------------------------------


class TestAssessRouting:
    """测试 assess 节点后的条件路由（proceed/retry/fail）。"""

    def test_proceed_route(self, mock_all_nodes):
        """assess 评分达标时，应走 proceed → intent 路径。"""
        mock_all_nodes["assess"].return_value = {
            "should_retry": False,
            "retry_count": 0,
        }

        graph = build_graph()
        state = default_agent_state("什么是函数？")
        result = graph.invoke(state)

        # intent 应被调用（走 proceed → intent 路径）
        mock_all_nodes["intent"].assert_called_once()
        # generate 应被调用（intent 后走 generate）
        mock_all_nodes["generate"].assert_called_once()
        # reject 不应被调用
        mock_all_nodes["reject"].assert_not_called()

    def test_retry_route(self, mock_all_nodes):
        """assess 评分不达标时，应走 retry → rewrite 路径。"""
        call_count = {"assess": 0}

        def assess_side_effect(state):
            call_count["assess"] += 1
            if call_count["assess"] <= 1:
                # 第一次 assess：需要重试
                return {
                    "should_retry": True,
                    "retry_count": 1,
                    "rewritten_query": state.get("rewritten_query", "") + " 扩展",
                }
            else:
                # 第二次 assess：评分达标
                return {
                    "should_retry": False,
                    "retry_count": 1,
                }

        mock_all_nodes["assess"].side_effect = assess_side_effect

        graph = build_graph()
        state = default_agent_state("什么是函数？")
        result = graph.invoke(state)

        # rewrite 应被调用至少 2 次（初始 + 1 次重试）
        assert mock_all_nodes["rewrite"].call_count >= 2
        # 最终应走到 generate
        mock_all_nodes["generate"].assert_called_once()

    def test_fail_route(self, mock_all_nodes):
        """assess 重试耗尽时，应走 fail → reject 路径。"""
        mock_all_nodes["assess"].return_value = {
            "should_retry": False,
            "retry_count": 2,
            "answer": "抱歉，我没能找到相关的教材内容，请尝试换个方式提问。",
            "intent": "retrieve_failed",
        }

        graph = build_graph()
        state = default_agent_state("什么是函数？")
        result = graph.invoke(state)

        # 不应走到 intent 或 generate
        mock_all_nodes["intent"].assert_not_called()
        mock_all_nodes["generate"].assert_not_called()


class TestIntentRouting:
    """测试 intent 节点后的条件路由（generate/reject）。"""

    def test_generate_route_for_math_concept(self, mock_all_nodes):
        """math_concept 意图应走 generate 路径。"""
        mock_all_nodes["intent"].return_value = {
            "intent": IntentEnum.MATH_CONCEPT,
            "intent_confidence": 0.9,
        }

        graph = build_graph()
        state = default_agent_state("什么是函数？")
        result = graph.invoke(state)

        mock_all_nodes["generate"].assert_called_once()
        mock_all_nodes["reject"].assert_not_called()

    def test_generate_route_for_math_reasoning(self, mock_all_nodes):
        """math_reasoning 意图应走 generate 路径。"""
        mock_all_nodes["intent"].return_value = {
            "intent": IntentEnum.MATH_REASONING,
            "intent_confidence": 0.8,
        }

        graph = build_graph()
        state = default_agent_state("请证明勾股定理")
        result = graph.invoke(state)

        mock_all_nodes["generate"].assert_called_once()
        mock_all_nodes["reject"].assert_not_called()

    def test_generate_route_for_math_image(self, mock_all_nodes):
        """math_image 意图应走 generate 路径。"""
        mock_all_nodes["intent"].return_value = {
            "intent": IntentEnum.MATH_IMAGE,
            "intent_confidence": 0.7,
        }

        graph = build_graph()
        state = default_agent_state("画一个二次函数图像")
        result = graph.invoke(state)

        mock_all_nodes["generate"].assert_called_once()
        mock_all_nodes["reject"].assert_not_called()

    def test_reject_route_for_out_of_scope(self, mock_all_nodes):
        """out_of_scope 意图应走 reject 路径。"""
        mock_all_nodes["intent"].return_value = {
            "intent": IntentEnum.OUT_OF_SCOPE,
            "intent_confidence": 0.95,
        }

        graph = build_graph()
        state = default_agent_state("今天天气怎么样？")
        result = graph.invoke(state)

        mock_all_nodes["reject"].assert_called_once()
        mock_all_nodes["generate"].assert_not_called()


# ---------------------------------------------------------------------------
# 3. 重试机制测试
# ---------------------------------------------------------------------------


class TestRetryMechanism:
    """测试检索重试不超过 MAX_RETRY_COUNT 次。"""

    def test_retry_count_limited(self, mock_all_nodes):
        """重试次数不应超过 MAX_RETRY_COUNT=2。"""
        assess_calls = {"count": 0}

        def assess_side_effect(state):
            assess_calls["count"] += 1
            retry_count = state.get("retry_count", 0)

            if retry_count < 2:
                # 继续重试
                return {
                    "should_retry": True,
                    "retry_count": retry_count + 1,
                    "rewritten_query": state.get("rewritten_query", "") + " 扩展",
                }
            else:
                # 第 3 次仍然低分，但已达到 MAX_RETRY_COUNT，走 fail
                return {
                    "should_retry": False,
                    "retry_count": retry_count,
                    "answer": "抱歉，我没能找到相关的教材内容。",
                    "intent": "retrieve_failed",
                }

        mock_all_nodes["assess"].side_effect = assess_side_effect

        graph = build_graph()
        state = default_agent_state("测试重试限制")
        result = graph.invoke(state)

        # assess 被调用 3 次（初始 1 次 + 2 次重试后 assess）
        assert assess_calls["count"] == 3
        # rewrite 被调用 3 次（初始 1 次 + 2 次重试）
        assert mock_all_nodes["rewrite"].call_count == 3
        # 最终不应走到 generate（因为最终 assess 返回 fail）
        mock_all_nodes["generate"].assert_not_called()

    def test_retry_stops_on_success(self, mock_all_nodes):
        """重试成功后应停止重试，继续走 generate。"""
        assess_calls = {"count": 0}

        def assess_side_effect(state):
            assess_calls["count"] += 1
            retry_count = state.get("retry_count", 0)

            if assess_calls["count"] <= 1:
                # 第一次低分，需要重试
                return {
                    "should_retry": True,
                    "retry_count": retry_count + 1,
                    "rewritten_query": state.get("rewritten_query", "") + " 扩展",
                }
            else:
                # 第二次高分，通过
                return {
                    "should_retry": False,
                    "retry_count": retry_count,
                }

        mock_all_nodes["assess"].side_effect = assess_side_effect

        graph = build_graph()
        state = default_agent_state("测试重试成功")
        result = graph.invoke(state)

        # assess 被调用 2 次
        assert assess_calls["count"] == 2
        # 最终走到 generate
        mock_all_nodes["generate"].assert_called_once()


# ---------------------------------------------------------------------------
# 4. Checkpoint 持久化测试
# ---------------------------------------------------------------------------


class TestCheckpointPersistence:
    """测试 SqliteSaver checkpoint 持久化和恢复。"""

    def test_checkpoint_saves_state(self, mock_all_nodes, tmp_sqlite_path):
        """图执行完成后应能从 checkpoint 恢复状态。"""
        from langgraph.checkpoint.sqlite import SqliteSaver

        graph = build_graph(checkpoint_path=tmp_sqlite_path)

        # 使用固定 thread_id 以便后续恢复
        config = {"configurable": {"thread_id": "test-thread-1"}}
        state = default_agent_state("checkpoint test")

        result = graph.invoke(state, config)

        # 验证结果
        assert result is not None

        # 从同一个 checkpoint 恢复状态
        saved_state = graph.get_state(config)
        assert saved_state is not None
        assert saved_state.values is not None

    def test_different_threads_isolated(self, mock_all_nodes, tmp_sqlite_path):
        """不同 thread_id 的 checkpoint 应互相隔离。"""
        from langgraph.checkpoint.sqlite import SqliteSaver

        graph = build_graph(checkpoint_path=tmp_sqlite_path)

        config1 = {"configurable": {"thread_id": "thread-1"}}
        config2 = {"configurable": {"thread_id": "thread-2"}}

        state1 = default_agent_state("thread 1 query")
        state2 = default_agent_state("thread 2 query")

        result1 = graph.invoke(state1, config1)
        result2 = graph.invoke(state2, config2)

        # 两个线程的状态应独立
        saved1 = graph.get_state(config1)
        saved2 = graph.get_state(config2)

        assert saved1.values["original_query"] == "thread 1 query"
        assert saved2.values["original_query"] == "thread 2 query"

    def test_no_checkpoint_when_path_is_none(self, mock_all_nodes):
        """不提供 checkpoint_path 时，图应正常执行（无持久化）。"""
        graph = build_graph(checkpoint_path=None)

        state = default_agent_state("no checkpoint test")
        result = graph.invoke(state)

        assert result is not None
        # 不应支持 get_state
        with pytest.raises(Exception):
            graph.get_state({"configurable": {"thread_id": "test"}})


# ---------------------------------------------------------------------------
# 5. 端到端流程测试
# ---------------------------------------------------------------------------


class TestEndToEnd:
    """测试完整流程端到端执行。"""

    def test_full_flow_with_mock(self, mock_all_nodes):
        """Mock 所有节点，验证完整流程 execute。"""
        graph = build_graph()
        state = default_agent_query("什么是二次函数？")
        result = graph.invoke(state)

        assert result is not None
        # 验证各节点按顺序被调用
        mock_all_nodes["rewrite"].assert_called()
        mock_all_nodes["retrieve"].assert_called()
        mock_all_nodes["assess"].assert_called()
        mock_all_nodes["intent"].assert_called()
        mock_all_nodes["generate"].assert_called()

    def test_full_flow_out_of_scope(self, mock_all_nodes):
        """out_of_scope 完整流程测试。"""
        mock_all_nodes["intent"].return_value = {
            "intent": IntentEnum.OUT_OF_SCOPE,
            "intent_confidence": 0.95,
        }

        graph = build_graph()
        state = default_agent_query("今天吃什么")
        result = graph.invoke(state)

        assert result is not None
        mock_all_nodes["reject"].assert_called_once()
        mock_all_nodes["generate"].assert_not_called()

    def test_full_flow_with_retry_and_success(self, mock_all_nodes):
        """带重试但最终成功的完整流程。"""
        assess_calls = {"count": 0}

        def assess_side_effect(state):
            assess_calls["count"] += 1
            retry_count = state.get("retry_count", 0)

            if assess_calls["count"] == 1:
                return {
                    "should_retry": True,
                    "retry_count": retry_count + 1,
                    "rewritten_query": state.get("rewritten_query", "") + " 扩展",
                }
            return {
                "should_retry": False,
                "retry_count": retry_count,
            }

        mock_all_nodes["assess"].side_effect = assess_side_effect

        graph = build_graph()
        state = default_agent_query("函数的定义")
        result = graph.invoke(state)

        assert result is not None
        assert assess_calls["count"] == 2
        mock_all_nodes["generate"].assert_called_once()


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def default_agent_query(query: str) -> dict:
    """创建包含 query 的默认 AgentState。

    与 default_agent_state 相同，但显式用于端到端测试。
    """
    return default_agent_state(query)
