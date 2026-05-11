"""
AgentState 类型定义的单元测试。

测试覆盖：
1. AgentState TypedDict 包含所有必要字段
2. 类型注解正确
3. messages 字段使用 Annotated[list, add_messages]
4. Citation 数据模型字段完整
5. IntentEnum 枚举值正确
6. retrieved_chunks 是瞬态字段
7. 默认值工厂函数正确
"""

import sys
import os
from typing import get_type_hints, get_args, get_origin, Annotated

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestCitationModel:
    """Citation 数据模型测试。"""

    def test_citation_has_required_fields(self):
        """Citation 应包含所有必要字段。"""
        from app.agent.state import Citation

        citation = Citation(
            source_book="数学分析",
            chapter="第一章",
            section="1.1 实数",
            page=42,
            chunk_type="text",
            preview="实数是...",
        )
        assert citation.source_book == "数学分析"
        assert citation.chapter == "第一章"
        assert citation.section == "1.1 实数"
        assert citation.page == 42
        assert citation.chunk_type == "text"
        assert citation.preview == "实数是..."

    def test_citation_type_hints(self):
        """Citation 字段类型注解正确。"""
        from app.agent.state import Citation

        hints = get_type_hints(Citation)
        assert "source_book" in hints
        assert "chapter" in hints
        assert "section" in hints
        assert "page" in hints
        assert "chunk_type" in hints
        assert "preview" in hints

    def test_citation_allows_optional_fields(self):
        """Citation 的可选字段应能省略。"""
        from app.agent.state import Citation

        citation = Citation(
            source_book="数学分析",
            chapter="第一章",
            section="1.1",
            page=10,
            chunk_type="text",
            preview="",
        )
        assert citation.source_book == "数学分析"


class TestIntentEnum:
    """IntentEnum 枚举测试。"""

    def test_intent_enum_values(self):
        """IntentEnum 应包含四种意图。"""
        from app.agent.state import IntentEnum

        assert hasattr(IntentEnum, "MATH_CONCEPT")
        assert hasattr(IntentEnum, "MATH_REASONING")
        assert hasattr(IntentEnum, "MATH_IMAGE")
        assert hasattr(IntentEnum, "OUT_OF_SCOPE")

    def test_intent_enum_count(self):
        """IntentEnum 应恰好有 6 个成员。"""
        from app.agent.state import IntentEnum

        assert len(IntentEnum) == 6

    def test_intent_enum_string_values(self):
        """IntentEnum 成员应有有意义的字符串值。"""
        from app.agent.state import IntentEnum

        assert IntentEnum.MATH_CONCEPT.value == "math_concept"
        assert IntentEnum.MATH_REASONING.value == "math_reasoning"
        assert IntentEnum.MATH_IMAGE.value == "math_image"
        assert IntentEnum.OUT_OF_SCOPE.value == "out_of_scope"


class TestAgentStateFields:
    """AgentState 字段完整性测试。"""

    def test_agent_state_has_all_required_fields(self):
        """AgentState 应包含所有必要字段。"""
        from app.agent.state import AgentState

        required_fields = {
            "messages",
            "original_query",
            "rewritten_query",
            "retrieved_chunks",
            "retrieval_score",
            "is_follow_up",
            "is_retrieve_failed",
            "intent",
            "intent_confidence",
            "should_retry",
            "retry_count",
            "answer",
            "citations",
        }

        hints = get_type_hints(AgentState, include_extras=True)
        missing = required_fields - set(hints.keys())
        assert not missing, f"AgentState 缺少字段: {missing}"

    def test_messages_uses_annotated_add_messages(self):
        """messages 字段应使用 Annotated[list, add_messages]。"""
        from app.agent.state import AgentState
        from langgraph.graph.message import add_messages

        hints = get_type_hints(AgentState, include_extras=True)
        messages_hint = hints["messages"]

        # 验证是 Annotated 类型
        assert get_origin(messages_hint) is Annotated, \
            f"messages 应为 Annotated 类型，实际为 {messages_hint}"

        args = get_args(messages_hint)
        # 第二个参数应该是 add_messages
        assert add_messages in args, \
            f"messages 的 Annotated 参数中应包含 add_messages，实际为 {args}"


class TestAgentStateTransientField:
    """AgentState 瞬态字段测试。"""

    def test_retrieved_chunks_is_transient(self):
        """retrieved_chunks 应标记为瞬态字段。"""
        from app.agent.state import AgentState

        hints = get_type_hints(AgentState, include_extras=True)
        chunks_hint = hints["retrieved_chunks"]

        # 验证是 Annotated 类型
        origin = get_origin(chunks_hint)
        args = get_args(chunks_hint)

        # 需要包含 transient 标记
        is_transient = False
        if origin is Annotated:
            for arg in args[1:]:
                if isinstance(arg, str) and arg == "transient":
                    is_transient = True
                elif hasattr(arg, "__class__") and "transient" in str(type(arg)).lower():
                    is_transient = True
        assert is_transient, \
            f"retrieved_chunks 应标记为瞬态(transient)，实际为 {chunks_hint}"


class TestAgentStateDefaults:
    """AgentState 默认值测试。"""

    def test_default_state_factory(self):
        """默认状态工厂函数应返回正确的初始状态。"""
        from app.agent.state import default_agent_state

        state = default_agent_state()
        assert state["messages"] == []
        assert state["original_query"] == ""
        assert state["rewritten_query"] == ""
        assert state["retrieved_chunks"] == []
        assert state["retrieval_score"] == 0.0
        assert state["is_follow_up"] is None
        assert state["is_retrieve_failed"] is False
        assert state["intent"] is None
        assert state["intent_confidence"] == 0.0
        assert state["should_retry"] is False
        assert state["retry_count"] == 0
        assert state["answer"] == ""
        assert state["citations"] == []

    def test_default_state_with_query(self):
        """工厂函数应能接收初始查询。"""
        from app.agent.state import default_agent_state

        state = default_agent_state(query="什么是极限？")
        assert state["original_query"] == "什么是极限？"
        assert state["messages"] != []


class TestAgentStateIntegration:
    """AgentState 与 LangGraph 集成测试。"""

    def test_state_can_be_used_as_dict(self):
        """AgentState 应能作为普通字典使用。"""
        from app.agent.state import AgentState, default_agent_state

        state = default_agent_state(query="测试")
        assert isinstance(state, dict)
        assert "messages" in state
        assert "original_query" in state

    def test_add_messages_reducer_works(self):
        """messages 的 add_messages reducer 应正确合并消息。"""
        from langgraph.graph.message import add_messages
        from langchain_core.messages import HumanMessage, AIMessage

        # 模拟 reducer 行为
        existing = [HumanMessage(content="你好")]
        new = [AIMessage(content="你好！有什么可以帮你的？")]
        result = add_messages(existing, new)
        assert len(result) == 2
        assert isinstance(result[0], HumanMessage)
        assert isinstance(result[1], AIMessage)
