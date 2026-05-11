"""
_build_messages() 标准多轮 messages 格式测试。

测试覆盖：
1. 基本格式：system message + user content array
2. 边界：retrieved_chunks 为空时 user message 仍为合法 content array
3. 边界：无历史对话时 messages 仅包含 system + user 两条
4. 正常：多轮对话（3 轮历史）历史消息正确注入
5. 正常：content array 正确传递参考资料和问题
6. 回归：system message 包含角色定义和引用规范
7. 追问模式：有历史无检索结果时使用追问模式约束
"""

import sys
import os
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.messages import HumanMessage, AIMessage

from app.agent.state import default_agent_state


def _make_state(
    query: str = "什么是导数？",
    chunks: list | None = None,
    history_messages: list | None = None,
) -> dict:
    """构造测试状态。"""
    state = default_agent_state(query=query)

    if chunks is None:
        chunks = [
            {
                "source_book": "高中数学（必修一）",
                "chapter": "第三章 函数",
                "section": "3.1 导数的概念",
                "page": 45,
                "chunk_type": "text",
                "text": "导数是函数在某一点处的瞬时变化率。",
            },
        ]
    state["retrieved_chunks"] = chunks

    if history_messages:
        state["messages"] = history_messages + state["messages"]

    return state


# ---------------------------------------------------------------------------
# _build_messages 格式测试
# ---------------------------------------------------------------------------


class TestBuildMessagesBasicFormat:
    """基本格式验证：system + user 两条消息。"""

    def test_returns_list_of_dict(self):
        """返回值应为 list[dict] 格式。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, chunks = _build_messages(state)

        assert isinstance(messages, list)
        for msg in messages:
            assert isinstance(msg, dict)
            assert "role" in msg
            assert "content" in msg

    def test_first_message_is_system(self):
        """第一条消息应为 system role。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        assert messages[0]["role"] == "system"
        assert isinstance(messages[0]["content"], str)

    def test_last_message_is_user_with_content_array(self):
        """最后一条消息应为 user role，content 为 content array。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        last_msg = messages[-1]
        assert last_msg["role"] == "user"
        assert isinstance(last_msg["content"], list)

    def test_user_content_array_has_two_text_parts(self):
        """user message 的 content array 应包含两个 text part。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        content = messages[-1]["content"]
        assert len(content) == 2
        assert all(part["type"] == "text" for part in content)

    def test_first_text_part_is_reference_material(self):
        """content array 的第一个 text part 应包含参考资料。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        ref_part = messages[-1]["content"][0]
        assert "参考资料" in ref_part["text"]
        assert "导数是函数在某一点处的瞬时变化率" in ref_part["text"]

    def test_second_text_part_is_question(self):
        """content array 的第二个 text part 应包含用户问题。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state(query="什么是导数？")
        messages, _ = _build_messages(state)

        question_part = messages[-1]["content"][1]
        assert "问题" in question_part["text"]
        assert "什么是导数？" in question_part["text"]


class TestBuildMessagesNoHistory:
    """无历史对话时 messages 仅包含 system + user 两条。"""

    def test_only_two_messages_without_history(self):
        """无历史对话时，messages 应仅包含 system + user 两条。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"


class TestBuildMessagesEmptyChunks:
    """retrieved_chunks 为空时的边界测试。"""

    def test_empty_chunks_still_has_content_array(self):
        """空 chunks 时 user message 仍为合法 content array。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state(chunks=[])
        messages, chunks = _build_messages(state)

        assert chunks == []
        last_msg = messages[-1]
        assert last_msg["role"] == "user"
        assert isinstance(last_msg["content"], list)
        assert len(last_msg["content"]) == 2

    def test_empty_chunks_reference_part_has_fallback_text(self):
        """空 chunks 时参考资料 text part 应包含降级提示。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state(chunks=[])
        messages, _ = _build_messages(state)

        ref_part = messages[-1]["content"][0]
        assert "未检索到相关教材内容" in ref_part["text"]


class TestBuildMessagesMultiTurnHistory:
    """多轮对话历史注入测试。"""

    def test_three_turns_history_injected(self):
        """3 轮历史应正确注入为 user/assistant 交替。"""
        from app.agent.nodes.generate import _build_messages

        history = [
            HumanMessage(content="什么是函数？"),
            AIMessage(content="函数是一种映射关系。"),
            HumanMessage(content="函数有什么性质？"),
            AIMessage(content="函数有单调性、奇偶性等性质。"),
            HumanMessage(content="举一个例子？"),
            AIMessage(content="例如 f(x) = x^2 是偶函数。"),
        ]
        state = _make_state(query="那导数呢？", history_messages=history)
        messages, _ = _build_messages(state)

        # system + 6 条历史 + 1 条当前 user = 8
        assert len(messages) == 8
        assert messages[0]["role"] == "system"

        # 验证历史消息交替
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "什么是函数？"
        assert messages[2]["role"] == "assistant"
        assert messages[2]["content"] == "函数是一种映射关系。"
        assert messages[3]["role"] == "user"
        assert messages[3]["content"] == "函数有什么性质？"
        assert messages[4]["role"] == "assistant"
        assert messages[4]["content"] == "函数有单调性、奇偶性等性质。"
        assert messages[5]["role"] == "user"
        assert messages[5]["content"] == "举一个例子？"
        assert messages[6]["role"] == "assistant"
        assert messages[6]["content"] == "例如 f(x) = x^2 是偶函数。"

        # 最后一条是当前 user message（content array）
        assert messages[7]["role"] == "user"
        assert isinstance(messages[7]["content"], list)

    def test_history_excludes_current_query(self):
        """历史消息不应包含当前查询（最后一条 HumanMessage）。"""
        from app.agent.nodes.generate import _build_messages

        # 1 轮历史 + 当前 query
        history = [
            HumanMessage(content="之前的问题"),
            AIMessage(content="之前的回答"),
        ]
        state = _make_state(query="当前问题", history_messages=history)
        messages, _ = _build_messages(state)

        # system + 2 条历史 + 1 条当前 user = 4
        assert len(messages) == 4

        # 历史中只有之前的消息
        assert messages[1]["content"] == "之前的问题"
        assert messages[2]["content"] == "之前的回答"

        # 当前消息包含新问题
        current_content = messages[3]["content"]
        assert isinstance(current_content, list)
        question_part = current_content[1]
        assert "当前问题" in question_part["text"]


class TestBuildMessagesSystemContent:
    """system message 内容验证。"""

    def test_system_message_contains_role_definition(self):
        """system message 应包含角色定义。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        system_text = messages[0]["content"]
        assert "高中数学教材 AI 助教" in system_text

    def test_system_message_contains_citation_rules(self):
        """system message 应包含引用规范。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        system_text = messages[0]["content"]
        assert "引用来源" in system_text
        assert "书名" in system_text

    def test_system_message_contains_output_format(self):
        """system message 应包含输出格式。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        system_text = messages[0]["content"]
        assert "Markdown" in system_text
        assert "LaTeX" in system_text

    def test_system_message_has_constraint_section(self):
        """system message 应包含核心约束。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        system_text = messages[0]["content"]
        assert "核心约束" in system_text


class TestBuildMessagesFollowupMode:
    """追问模式测试。"""

    def test_followup_mode_with_history_no_chunks(self):
        """有历史但无检索结果时应使用追问模式约束。"""
        from app.agent.nodes.generate import _build_messages

        history = [
            HumanMessage(content="什么是函数？"),
            AIMessage(content="函数是一种映射关系。"),
        ]
        state = _make_state(chunks=[], history_messages=history)
        messages, _ = _build_messages(state)

        system_text = messages[0]["content"]
        assert "追问模式" in system_text

    def test_normal_mode_with_chunks(self):
        """有检索结果时应使用标准约束（非追问模式）。"""
        from app.agent.nodes.generate import _build_messages

        state = _make_state()
        messages, _ = _build_messages(state)

        system_text = messages[0]["content"]
        assert "必须遵守" in system_text
        assert "仅使用检索到的教材内容" in system_text


# ---------------------------------------------------------------------------
# generate_node 集成测试（使用 call_llm_messages）
# ---------------------------------------------------------------------------


class TestGenerateNodeWithMessages:
    """generate_node 使用新的 call_llm_messages 接口。"""

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_generate_node_calls_call_llm_messages(self, mock_llm_messages):
        """generate_node 应调用 call_llm_messages 而非 call_llm。"""
        from app.agent.nodes.generate import generate_node

        mock_llm_messages.return_value = "导数是瞬时变化率。"

        state = _make_state()
        result = generate_node(state)

        mock_llm_messages.assert_called_once()
        assert result["answer"] == "导数是瞬时变化率。"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_generate_node_passes_messages_list(self, mock_llm_messages):
        """generate_node 应传递 list[dict] 格式的 messages。"""
        from app.agent.nodes.generate import generate_node

        mock_llm_messages.return_value = "回答。"

        state = _make_state()
        generate_node(state)

        call_args = mock_llm_messages.call_args
        messages = call_args[0][0]
        assert isinstance(messages, list)
        assert isinstance(messages[0], dict)
        assert messages[0]["role"] == "system"

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_generate_node_empty_response_fallback(self, mock_llm_messages):
        """LLM 返回空字符串时应返回提示消息。"""
        from app.agent.nodes.generate import generate_node

        mock_llm_messages.return_value = ""

        state = _make_state()
        result = generate_node(state)

        assert "抱歉" in result["answer"]

    @patch("app.agent.nodes.generate.call_llm_messages")
    def test_generate_node_exception_fallback(self, mock_llm_messages):
        """LLM 调用异常时应返回友好错误消息。"""
        from app.agent.nodes.generate import generate_node

        mock_llm_messages.side_effect = Exception("Service unavailable")

        state = _make_state()
        result = generate_node(state)

        assert "抱歉" in result["answer"]


# ---------------------------------------------------------------------------
# 回归测试：reject_node 和 chitchat 不受影响
# ---------------------------------------------------------------------------


class TestRejectNodeUnchanged:
    """reject_node 不使用 call_llm_messages，行为不变。"""

    def test_reject_still_works(self):
        """reject_node 仍正常工作。"""
        from app.agent.nodes.generate import reject_node
        from app.agent.state import IntentEnum

        state = default_agent_state(query="天气怎么样？")
        state["intent"] = IntentEnum.OUT_OF_SCOPE

        result = reject_node(state)

        assert "抱歉" in result["answer"]
        assert result["citations"] == []
