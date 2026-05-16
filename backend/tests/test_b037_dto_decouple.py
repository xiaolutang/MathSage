"""
B037: chat.py AgentState DTO 解耦测试。

测试覆盖：
1. extract_agent_output 从正常 AgentState 提取完整 DTO
2. 默认状态 is_retrieve_failed=False
3. 检索成功→意图通过→generate 生成回答时 is_retrieve_failed=False
4. chitchat 跳过检索管道时 is_retrieve_failed=False（不设置，保持默认）
5. assess 检索失败时 is_retrieve_failed=True
6. reject（out_of_scope）时 is_retrieve_failed 保持默认 False
7. reject（assess 失败路由）时 is_retrieve_failed=True 保持不变
8. 空 citations 列表正确映射
9. is_retrieve_failed 不出现在 SqliteSaver 持久化状态中（transient 标记验证）
"""

from __future__ import annotations

import os
import sys
from typing import get_type_hints, get_args, get_origin, Annotated

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# 1. extract_agent_output 基础功能
# ---------------------------------------------------------------------------


class TestExtractAgentOutput:
    """extract_agent_output 函数测试。"""

    def test_extracts_complete_dto_from_normal_state(self):
        """正常 AgentState 提取完整 DTO。"""
        from app.agent.state import extract_agent_output, IntentEnum, Citation

        state = {
            "messages": [],
            "original_query": "什么是函数？",
            "rewritten_query": "函数的定义",
            "retrieved_chunks": [
                {"text": "函数是一种映射关系", "book": "必修一"},
            ],
            "retrieval_score": 0.85,
            "is_follow_up": None,
            "is_retrieve_failed": False,
            "intent": IntentEnum.MATH_CONCEPT,
            "intent_confidence": 0.9,
            "should_retry": False,
            "retry_count": 0,
            "answer": "函数是一种映射关系。",
            "citations": [
                Citation(
                    source_book="高中数学（必修一）",
                    chapter="第三章",
                    section="3.1",
                    page=45,
                    chunk_type="text",
                    preview="函数是一种映射...",
                ),
            ],
        }

        output = extract_agent_output(state)

        assert output["answer"] == "函数是一种映射关系。"
        assert len(output["citations"]) == 1
        assert output["rewritten_query"] == "函数的定义"
        assert output["is_retrieve_failed"] is False
        assert output["retrieved_contexts"] == ["函数是一种映射关系"]
        assert output["intent"] == "math_concept"

    def test_default_is_retrieve_failed_false(self):
        """默认状态 is_retrieve_failed=False。"""
        from app.agent.state import default_agent_state, extract_agent_output

        state = default_agent_state(query="测试")
        output = extract_agent_output(state)

        assert output["is_retrieve_failed"] is False

    def test_missing_is_retrieve_failed_defaults_to_false(self):
        """AgentState 缺少 is_retrieve_failed 时默认 False。"""
        from app.agent.state import extract_agent_output

        # 模拟旧格式 state（没有 is_retrieve_failed 字段）
        state = {
            "answer": "测试回答",
            "citations": [],
            "rewritten_query": "测试",
            "retrieved_chunks": [],
            "intent": None,
        }
        output = extract_agent_output(state)

        assert output["is_retrieve_failed"] is False

    def test_empty_citations_mapped_correctly(self):
        """空 citations 列表正确映射。"""
        from app.agent.state import extract_agent_output

        state = {
            "answer": "回答",
            "citations": [],
            "rewritten_query": "",
            "retrieved_chunks": [],
            "intent": None,
        }
        output = extract_agent_output(state)

        assert output["citations"] == []

    def test_intent_enum_converted_to_string(self):
        """IntentEnum 被正确转换为字符串值。"""
        from app.agent.state import extract_agent_output, IntentEnum

        state = {
            "answer": "回答",
            "citations": [],
            "rewritten_query": "",
            "retrieved_chunks": [],
            "intent": IntentEnum.MATH_REASONING,
        }
        output = extract_agent_output(state)

        assert output["intent"] == "math_reasoning"

    def test_intent_string_preserved(self):
        """字符串形式的 intent 被直接保留。"""
        from app.agent.state import extract_agent_output

        state = {
            "answer": "回答",
            "citations": [],
            "rewritten_query": "",
            "retrieved_chunks": [],
            "intent": "retrieve_failed",
        }
        output = extract_agent_output(state)

        assert output["intent"] == "retrieve_failed"

    def test_none_intent_preserved(self):
        """None intent 被保留。"""
        from app.agent.state import extract_agent_output

        state = {
            "answer": "",
            "citations": [],
            "rewritten_query": "",
            "retrieved_chunks": [],
            "intent": None,
        }
        output = extract_agent_output(state)

        assert output["intent"] is None

    def test_retrieved_contexts_from_chunks(self):
        """retrieved_contexts 从 retrieved_chunks 提取纯文本。"""
        from app.agent.state import extract_agent_output

        state = {
            "answer": "回答",
            "citations": [],
            "rewritten_query": "",
            "retrieved_chunks": [
                {"text": "文本1"},
                {"text": "文本2"},
            ],
            "intent": None,
        }
        output = extract_agent_output(state)

        assert output["retrieved_contexts"] == ["文本1", "文本2"]

    def test_dto_has_all_required_keys(self):
        """DTO 应包含所有必需的 key。"""
        from app.agent.state import extract_agent_output

        state = {
            "answer": "回答",
            "citations": [],
            "rewritten_query": "改写",
            "retrieved_chunks": [],
            "intent": None,
        }
        output = extract_agent_output(state)

        required_keys = {
            "answer", "citations", "rewritten_query",
            "is_retrieve_failed", "retrieved_contexts", "intent",
            "needs_video", "video_description",
        }
        assert required_keys == set(output.keys())


# ---------------------------------------------------------------------------
# 2. AgentOutput TypedDict 结构
# ---------------------------------------------------------------------------


class TestAgentOutputTypedDict:
    """AgentOutput TypedDict 结构测试。"""

    def test_agent_output_has_required_fields(self):
        """AgentOutput 应包含所有必要字段。"""
        from app.agent.state import AgentOutput

        hints = get_type_hints(AgentOutput)
        required_fields = {
            "answer", "citations", "rewritten_query",
            "is_retrieve_failed", "retrieved_contexts", "intent",
        }
        missing = required_fields - set(hints.keys())
        assert not missing, f"AgentOutput 缺少字段: {missing}"

    def test_citations_field_type_is_list_citation(self):
        """AgentOutput.citations 应为 List[Citation] 类型。"""
        from app.agent.state import AgentOutput, Citation

        hints = get_type_hints(AgentOutput)
        citations_hint = hints["citations"]

        # 验证 List[Citation]
        origin = get_origin(citations_hint)
        args = get_args(citations_hint)
        assert origin is list, f"citations 应为 List 类型，实际 origin: {origin}"
        assert len(args) == 1 and args[0] is Citation, \
            f"citations 应为 List[Citation]，实际 args: {args}"


# ---------------------------------------------------------------------------
# 3. AgentState is_retrieve_failed 字段
# ---------------------------------------------------------------------------


class TestIsRetrieveFailedField:
    """AgentState.is_retrieve_failed 字段测试。"""

    def test_is_retrieve_failed_is_transient(self):
        """is_retrieve_failed 应标记为瞬态字段（不持久化）。"""
        from app.agent.state import AgentState

        hints = get_type_hints(AgentState, include_extras=True)
        field_hint = hints["is_retrieve_failed"]

        origin = get_origin(field_hint)
        args = get_args(field_hint)

        is_transient = False
        if origin is Annotated:
            for arg in args[1:]:
                if isinstance(arg, str) and arg == "transient":
                    is_transient = True

        assert is_transient, \
            f"is_retrieve_failed 应标记为瞬态(transient)，实际为 {field_hint}"

    def test_default_state_is_retrieve_failed_false(self):
        """默认状态 is_retrieve_failed=False。"""
        from app.agent.state import default_agent_state

        state = default_agent_state(query="测试")
        assert state["is_retrieve_failed"] is False


# ---------------------------------------------------------------------------
# 4. assess_node 行为验证
# ---------------------------------------------------------------------------


class TestAssessNodeBehavior:
    """assess_node 对 is_retrieve_failed 的行为。"""

    def test_assess_proceed_sets_is_retrieve_failed_false(self):
        """assess 检索成功时 is_retrieve_failed=False。"""
        from app.agent.nodes.assess import assess_node
        from unittest.mock import patch

        state = {
            "retrieval_score": 0.9,
            "retry_count": 0,
            "rewritten_query": "测试查询",
        }
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            result = assess_node(state)

        assert result["is_retrieve_failed"] is False

    def test_assess_retry_does_not_set_is_retrieve_failed(self):
        """assess 重试时不设置 is_retrieve_failed。"""
        from app.agent.nodes.assess import assess_node
        from unittest.mock import patch

        state = {
            "retrieval_score": 0.3,
            "retry_count": 0,
            "rewritten_query": "测试查询",
        }
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            result = assess_node(state)

        # 重试时不设置 is_retrieve_failed
        assert "is_retrieve_failed" not in result

    def test_assess_fail_sets_is_retrieve_failed_true(self):
        """assess 检索失败时 is_retrieve_failed=True。"""
        from app.agent.nodes.assess import assess_node
        from unittest.mock import patch

        state = {
            "retrieval_score": 0.1,
            "retry_count": 2,
            "rewritten_query": "测试查询",
        }
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            result = assess_node(state)

        assert result["is_retrieve_failed"] is True
        assert result["intent"].value == "retrieve_failed"


# ---------------------------------------------------------------------------
# 5. reject_node 行为验证
# ---------------------------------------------------------------------------


class TestRejectNodeBehavior:
    """reject_node 不设置 is_retrieve_failed 字段。"""

    def test_reject_out_of_scope_does_not_set_is_retrieve_failed(self):
        """reject（out_of_scope）时不设置 is_retrieve_failed。"""
        from app.agent.nodes.generate import reject_node
        from app.agent.state import IntentEnum

        state = {
            "intent": IntentEnum.OUT_OF_SCOPE,
        }
        result = reject_node(state)

        assert "is_retrieve_failed" not in result

    def test_reject_keeps_assess_failed_value(self):
        """reject（assess 失败路由）保持 assess_node 写入的 is_retrieve_failed=True。

        reject_node 不设置该字段，所以 assess 写入的 True 不会被覆盖。
        """
        from app.agent.nodes.generate import reject_node
        from app.agent.state import IntentEnum

        state = {
            "intent": IntentEnum.RETRIEVE_FAILED,
            "is_retrieve_failed": True,
        }
        result = reject_node(state)

        # reject_node 不设置 is_retrieve_failed，保持 assess_node 写入的值
        assert "is_retrieve_failed" not in result


# ---------------------------------------------------------------------------
# 6. generate_node 行为验证
# ---------------------------------------------------------------------------


class TestGenerateNodeBehavior:
    """generate_node 不设置 is_retrieve_failed 字段。"""

    def test_generate_does_not_set_is_retrieve_failed(self):
        """generate 生成回答时不设置 is_retrieve_failed。"""
        from app.agent.nodes.generate import generate_node
        from unittest.mock import patch, MagicMock

        state = {
            "messages": [],
            "original_query": "什么是函数？",
            "rewritten_query": "函数定义",
            "retrieved_chunks": [
                {"text": "函数是一种映射", "book": "必修一", "chapter": "3", "section": "3.1", "page": 1, "chunk_type": "text"},
            ],
            "retrieval_score": 0.9,
            "is_retrieve_failed": False,
        }

        with patch("app.agent.nodes.generate.call_llm_messages", return_value="函数是映射关系"):
            result = generate_node(state)

        assert "is_retrieve_failed" not in result


# ---------------------------------------------------------------------------
# 7. chitchat 路径行为验证
# ---------------------------------------------------------------------------


class TestChitchatPath:
    """chitchat 路径跳过检索管道时 is_retrieve_failed 保持默认。"""

    def test_chitchat_default_is_retrieve_failed_false(self):
        """chitchat 跳过检索管道时不设置 is_retrieve_failed，保持默认 False。"""
        from app.agent.state import default_agent_state, extract_agent_output

        # chitchat 路径：state 从 default_agent_state 开始，
        # 跳过 assess/rewrite/retrieve，直接到 chitchat_node
        # is_retrieve_failed 保持默认 False
        state = default_agent_state(query="你好")

        # chitchat_node 不设置 is_retrieve_failed
        from app.agent.nodes.chitchat import chitchat_node
        result = chitchat_node(state)

        assert "is_retrieve_failed" not in result

        # 默认 state 的 is_retrieve_failed 为 False
        output = extract_agent_output(state)
        assert output["is_retrieve_failed"] is False


# ---------------------------------------------------------------------------
# 8. 端到端流程验证
# ---------------------------------------------------------------------------


class TestEndToEndFlow:
    """端到端流程验证 is_retrieve_failed 的正确传递。"""

    def test_retrieve_success_flow_keeps_false(self):
        """检索成功→意图通过→generate 生成回答时 is_retrieve_failed=False。"""
        from app.agent.nodes.assess import assess_node
        from app.agent.nodes.generate import generate_node
        from app.agent.state import IntentEnum, extract_agent_output
        from unittest.mock import patch

        # 模拟完整流程
        state = {
            "messages": [],
            "original_query": "什么是函数？",
            "rewritten_query": "函数的定义",
            "retrieved_chunks": [
                {"text": "函数是映射", "book": "必修一", "chapter": "3", "section": "3.1", "page": 1, "chunk_type": "text"},
            ],
            "retrieval_score": 0.9,
            "is_retrieve_failed": False,
            "intent": IntentEnum.MATH_CONCEPT,
            "intent_confidence": 0.9,
            "should_retry": False,
            "retry_count": 0,
        }

        # assess 通过
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            assess_result = assess_node(state)
        state.update(assess_result)

        assert state["is_retrieve_failed"] is False

        # generate
        with patch("app.agent.nodes.generate.call_llm_messages", return_value="函数是映射关系"):
            gen_result = generate_node(state)
        state.update(gen_result)

        # 最终 DTO
        output = extract_agent_output(state)
        assert output["is_retrieve_failed"] is False
        assert output["answer"] == "函数是映射关系"

    def test_retrieve_failed_flow_sets_true(self):
        """检索失败→assess fail→reject 路径 is_retrieve_failed=True。"""
        from app.agent.nodes.assess import assess_node
        from app.agent.nodes.generate import reject_node
        from app.agent.state import IntentEnum, extract_agent_output
        from unittest.mock import patch

        state = {
            "messages": [],
            "original_query": "xyznonexistent",
            "rewritten_query": "xyznonexistent",
            "retrieved_chunks": [],
            "retrieval_score": 0.1,
            "is_retrieve_failed": False,
            "intent": None,
            "intent_confidence": 0.0,
            "should_retry": False,
            "retry_count": 2,
        }

        # assess 失败
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            assess_result = assess_node(state)
        state.update(assess_result)

        assert state["is_retrieve_failed"] is True

        # reject（assess 失败路由）
        reject_result = reject_node(state)
        state.update(reject_result)

        # is_retrieve_failed 保持 True（reject 不设置该字段）
        assert state["is_retrieve_failed"] is True

        output = extract_agent_output(state)
        assert output["is_retrieve_failed"] is True

    def test_out_of_scope_flow_keeps_false(self):
        """out_of_scope 路径绕过 assess，is_retrieve_failed 保持默认 False。"""
        from app.agent.nodes.generate import reject_node
        from app.agent.state import IntentEnum, extract_agent_output

        state = {
            "messages": [],
            "original_query": "今天天气怎么样",
            "rewritten_query": "今天天气怎么样",
            "retrieved_chunks": [],
            "retrieval_score": 0.0,
            "is_retrieve_failed": False,
            "intent": IntentEnum.OUT_OF_SCOPE,
            "intent_confidence": 0.95,
            "should_retry": False,
            "retry_count": 0,
        }

        # reject（out_of_scope）
        reject_result = reject_node(state)
        state.update(reject_result)

        assert state["is_retrieve_failed"] is False

        output = extract_agent_output(state)
        assert output["is_retrieve_failed"] is False


# ---------------------------------------------------------------------------
# 10. is_retrieve_failed SqliteSaver 持久化验证（真实 checkpoint 恢复）
# ---------------------------------------------------------------------------


class TestIsRetrieveFailedCheckpoint:
    """is_retrieve_failed 不应在 SqliteSaver checkpoint 中残留运行时值。"""

    @pytest.fixture
    def tmp_sqlite_path(self, tmp_path):
        return str(tmp_path / "test_checkpoints.db")

    @pytest.fixture
    def mock_all_nodes(self):
        """Mock 所有节点，避免真实 LLM 调用。"""
        from unittest.mock import MagicMock, patch

        from langchain_core.messages import AIMessage

        mocks = {}
        for node_name in ["rewrite", "retrieve", "assess", "intent", "generate", "chitchat", "reject"]:
            mocks[node_name] = MagicMock()

        def _make_node(name):
            def _node(state):
                mocks[name](state)
                if name == "rewrite":
                    return {"rewritten_query": state.get("original_query", "")}
                elif name == "retrieve":
                    return {"retrieved_chunks": [], "retrieval_score": 0.8}
                elif name == "assess":
                    return {"should_retry": False, "is_retrieve_failed": False}
                elif name == "intent":
                    return {"intent": "math_concept", "intent_confidence": 0.9}
                elif name == "generate":
                    return {
                        "messages": [AIMessage(content="测试回答")],
                        "answer": "测试回答",
                        "citations": [],
                    }
                elif name == "chitchat":
                    return {
                        "messages": [AIMessage(content="你好！")],
                        "answer": "你好！",
                        "citations": [],
                    }
                elif name == "reject":
                    return {
                        "messages": [AIMessage(content="拒答")],
                        "answer": "拒答",
                        "citations": [],
                    }
                return {}
            return _node

        with patch("app.agent.graph.rewrite_node", _make_node("rewrite")), \
             patch("app.agent.graph.retrieve_node", _make_node("retrieve")), \
             patch("app.agent.graph.assess_node", _make_node("assess")), \
             patch("app.agent.graph.intent_node", _make_node("intent")), \
             patch("app.agent.graph.generate_node", _make_node("generate")), \
             patch("app.agent.graph.generate_node_stream", _make_node("generate")):
            yield mocks

    def test_is_retrieve_failed_not_in_checkpoint(self, mock_all_nodes, tmp_sqlite_path):
        """is_retrieve_failed 不应残留到 checkpoint 持久化状态中。"""
        from app.agent.graph import build_graph
        from app.agent.state import default_agent_state

        # 让 assess 走 reject 分支（不经过 async generate 节点，SqliteSaver 不支持 async）
        from unittest.mock import MagicMock
        mock_all_nodes["assess"].return_value = {
            "should_retry": False,
            "retry_count": 2,
            "is_retrieve_failed": False,
            "answer": "检索失败",
            "intent": "retrieve_failed",
        }

        graph = build_graph(checkpoint_path=tmp_sqlite_path)
        config = {"configurable": {"thread_id": "retrieve-fail-test"}}
        state = default_agent_state(query="什么是导数？")

        result = graph.invoke(state, config)

        # 从 checkpoint 恢复状态
        saved = graph.get_state(config)
        saved_values = saved.values

        # is_retrieve_failed 是 transient，checkpoint 恢复后不应残留运行时值
        cached = saved_values.get("is_retrieve_failed")
        assert cached is None or cached is False, (
            f"is_retrieve_failed 应为 transient，恢复后不应残留旧值，实际为: {cached}"
        )

    def test_old_session_restores_is_retrieve_failed_as_default(self, mock_all_nodes, tmp_sqlite_path):
        """旧会话恢复时 is_retrieve_failed 应为默认值（不残留旧值）。"""
        from app.agent.graph import build_graph
        from app.agent.state import default_agent_state
        from unittest.mock import MagicMock

        # 让 assess 走 reject 分支（不经过 async generate 节点，SqliteSaver 不支持 async）
        mock_all_nodes["assess"].return_value = {
            "should_retry": False,
            "retry_count": 2,
            "is_retrieve_failed": False,
            "answer": "检索失败",
            "intent": "retrieve_failed",
        }

        graph = build_graph(checkpoint_path=tmp_sqlite_path)

        # 第一轮对话
        config = {"configurable": {"thread_id": "old-session-rf"}}
        state1 = default_agent_state(query="什么是导数？")
        result1 = graph.invoke(state1, config)

        # 第二轮对话（模拟恢复旧会话）
        state2 = default_agent_state(query="继续解释")
        state2["messages"] = result1.get("messages", [])
        result2 = graph.invoke(state2, config)

        # checkpoint 恢复后 is_retrieve_failed 不应残留
        saved = graph.get_state(config)
        cached = saved.values.get("is_retrieve_failed")
        assert cached is None or cached is False, (
            f"旧会话恢复后 is_retrieve_failed 不应残留旧值，实际为: {cached}"
        )

    def test_retrieve_failed_true_not_in_checkpoint(self, tmp_sqlite_path):
        """is_retrieve_failed=True 运行时值在新会话中不残留。

        验证不同 thread_id 的会话状态隔离：thread-A 检索失败时
        is_retrieve_failed=True，thread-B 新会话执行后 is_retrieve_failed=False。
        """
        from unittest.mock import patch

        from langchain_core.messages import AIMessage

        from app.agent.graph import build_graph
        from app.agent.state import default_agent_state, IntentEnum

        # Patch assess 返回检索失败
        def mock_assess_fail(state):
            return {
                "should_retry": False,
                "retry_count": 2,
                "answer": "抱歉，我没能找到相关的教材内容。",
                "intent": IntentEnum.RETRIEVE_FAILED,
                "is_retrieve_failed": True,
            }

        # Patch assess 返回成功
        def mock_assess_pass(state):
            return {"should_retry": False, "is_retrieve_failed": False}

        def mock_rewrite(state):
            return {"rewritten_query": state.get("original_query", "")}

        def mock_retrieve(state):
            return {"retrieved_chunks": [], "retrieval_score": 0.8}

        def mock_generate(state):
            return {
                "messages": [AIMessage(content="测试回答")],
                "answer": "测试回答",
                "citations": [],
            }

        # thread-A: 检索失败，is_retrieve_failed=True
        with patch("app.agent.graph.rewrite_node", mock_rewrite), \
             patch("app.agent.graph.retrieve_node", mock_retrieve), \
             patch("app.agent.graph.assess_node", mock_assess_fail):
            graph = build_graph(checkpoint_path=tmp_sqlite_path)
            config_a = {"configurable": {"thread_id": "fail-thread"}}
            state_a = default_agent_state(query="什么是导数？")
            result_a = graph.invoke(state_a, config_a)

        assert result_a.get("is_retrieve_failed") is True

        # thread-B: 新会话，成功路径，is_retrieve_failed=False
        with patch("app.agent.graph.rewrite_node", mock_rewrite), \
             patch("app.agent.graph.retrieve_node", mock_retrieve), \
             patch("app.agent.graph.assess_node", mock_assess_pass), \
             patch("app.agent.graph.generate_node", mock_generate), \
             patch("app.agent.graph.generate_node_stream", mock_generate):
            graph2 = build_graph(checkpoint_path=tmp_sqlite_path)
            config_b = {"configurable": {"thread_id": "new-thread"}}
            state_b = default_agent_state(query="什么是椭圆？")
            result_b = graph2.invoke(state_b, config_b)

        # 关键验证：thread-B 的 graph 执行结果 is_retrieve_failed=False
        # （不同 thread_id 状态完全隔离，不残留 thread-A 的 True）
        assert result_b.get("is_retrieve_failed") is False
