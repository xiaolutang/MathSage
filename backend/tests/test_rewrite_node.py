"""
rewrite_node 单元测试。

测试覆盖：
1. 多轮对话代词消解（'它的几何意义' → '导数的几何意义'）
2. 无历史时直接返回原始 query
3. 保留数学术语精确性
4. 输出 rewritten_query 字符串
5. LLM 调用失败时 fallback 返回原始 query
6. 从 messages 提取最近 10 轮对话历史
7. 所有 LLM 调用通过 mock
"""

import sys
import os
from unittest import mock
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.messages import HumanMessage, AIMessage

from app.agent.state import AgentState, default_agent_state


class TestRewriteNodeNoHistory:
    """无对话历史时的 rewrite_node 行为。"""

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_no_history_returns_original_query(self, mock_llm):
        """无历史消息时，应直接返回原始 query，不调用 LLM。"""
        from app.agent.nodes.rewrite import rewrite_node

        state = default_agent_state(query="什么是导数？")
        result = rewrite_node(state)

        assert result["rewritten_query"] == "什么是导数？"
        # 无历史时不调用 LLM
        mock_llm.assert_not_called()

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_only_current_message_returns_original_query(self, mock_llm):
        """messages 中仅有一条当前用户消息时，视为无历史，直接返回原始 query。"""
        from app.agent.nodes.rewrite import rewrite_node

        state = default_agent_state(query="什么是极限？")
        # default_agent_state 已包含一条 HumanMessage
        result = rewrite_node(state)

        assert result["rewritten_query"] == "什么是极限？"
        mock_llm.assert_not_called()

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_empty_query_returns_empty(self, mock_llm):
        """原始 query 为空时，返回空字符串。"""
        from app.agent.nodes.rewrite import rewrite_node

        state = default_agent_state(query="")
        result = rewrite_node(state)

        assert result["rewritten_query"] == ""
        mock_llm.assert_not_called()


class TestRewriteNodeWithHistory:
    """有对话历史时的 rewrite_node 行为。"""

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_pronoun_resolution(self, mock_llm):
        """多轮对话中应消解代词（'它的几何意义' → '导数的几何意义'）。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = "导数的几何意义"

        state = default_agent_state(query="它的几何意义")
        # 构建多轮对话历史：已有 1 轮问答
        state["messages"] = [
            HumanMessage(content="什么是导数？"),
            AIMessage(content="导数是函数在某一点处的瞬时变化率。"),
            HumanMessage(content="它的几何意义"),
        ]

        result = rewrite_node(state)
        assert result["rewritten_query"] == "导数的几何意义"
        mock_llm.assert_called_once()

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_preserves_math_terms(self, mock_llm):
        """重写时应保留数学术语的精确性。"""
        from app.agent.nodes.rewrite import rewrite_node

        # LLM 被期望返回保留数学术语的结果
        mock_llm.return_value = "二次函数 $f(x) = ax^2 + bx + c$ 的顶点坐标公式"

        state = default_agent_state(query="顶点坐标公式是什么")
        state["messages"] = [
            HumanMessage(content="请介绍二次函数"),
            AIMessage(content="二次函数 $f(x) = ax^2 + bx + c$ 是最基本的初等函数之一。"),
            HumanMessage(content="顶点坐标公式是什么"),
        ]

        result = rewrite_node(state)
        assert "二次函数" in result["rewritten_query"]
        assert "$f(x) = ax^2 + bx + c$" in result["rewritten_query"]

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_ellipsis_resolution(self, mock_llm):
        """应补充省略信息（'怎么画' → '二次函数的图像怎么画'）。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = "二次函数的图像怎么画"

        state = default_agent_state(query="怎么画")
        state["messages"] = [
            HumanMessage(content="什么是二次函数？"),
            AIMessage(content="二次函数是形如 y=ax²+bx+c 的函数。"),
            HumanMessage(content="怎么画"),
        ]

        result = rewrite_node(state)
        assert "二次函数" in result["rewritten_query"]
        mock_llm.assert_called_once()

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_output_is_string(self, mock_llm):
        """输出 rewritten_query 应为字符串类型。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = "椭圆的标准方程是什么"

        state = default_agent_state(query="它的标准方程")
        state["messages"] = [
            HumanMessage(content="什么是椭圆？"),
            AIMessage(content="椭圆是圆锥曲线的一种。"),
            HumanMessage(content="它的标准方程"),
        ]

        result = rewrite_node(state)
        assert isinstance(result["rewritten_query"], str)

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_returns_dict_with_rewritten_query_key(self, mock_llm):
        """返回值应是包含 rewritten_query 键的 dict。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = "椭圆的离心率"

        state = default_agent_state(query="它的离心率")
        state["messages"] = [
            HumanMessage(content="什么是椭圆？"),
            AIMessage(content="椭圆是到两定点距离之和为常数的点的轨迹。"),
            HumanMessage(content="它的离心率"),
        ]

        result = rewrite_node(state)
        assert isinstance(result, dict)
        assert "rewritten_query" in result

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_multi_turn_complex_history(self, mock_llm):
        """复杂多轮对话历史中的代词消解。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = "函数极限的四则运算法则"

        state = default_agent_state(query="它有哪些运算法则")
        state["messages"] = [
            HumanMessage(content="什么是函数极限？"),
            AIMessage(content="函数极限描述的是当自变量趋近某值时函数值的趋势。"),
            HumanMessage(content="它有哪些运算法则"),
        ]

        result = rewrite_node(state)
        assert "函数极限" in result["rewritten_query"]
        assert "运算法则" in result["rewritten_query"]


class TestRewriteNodeHistoryLimit:
    """对话历史提取限制测试。"""

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_extracts_last_10_turns(self, mock_llm):
        """应只提取最近 10 轮对话历史（不含当前 query）。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = "三角函数的诱导公式"

        # 构建 15 轮历史 + 当前 query（共 31 条消息）
        # 使用 [Q:i] 格式避免子串冲突
        messages = []
        for i in range(15):
            messages.append(HumanMessage(content=f"[Q:{i}]"))
            messages.append(AIMessage(content=f"[A:{i}]"))
        # 当前 query
        messages.append(HumanMessage(content="三角函数的诱导公式是什么"))

        state = default_agent_state(query="三角函数的诱导公式是什么")
        state["messages"] = messages

        result = rewrite_node(state)

        # 验证 LLM 被调用
        mock_llm.assert_called_once()
        # 验证传给 rewrite_prompt 的 history 只包含最近 10 轮（20条消息）
        call_args = mock_llm.call_args
        prompt_text = call_args[0][0]  # 第一个位置参数是 prompt
        # 最早的问题（轮次 0-4）不应出现在 history 中
        assert "[Q:0]" not in prompt_text
        assert "[Q:1]" not in prompt_text
        assert "[Q:2]" not in prompt_text
        assert "[Q:3]" not in prompt_text
        assert "[Q:4]" not in prompt_text
        assert "[A:0]" not in prompt_text
        assert "[A:1]" not in prompt_text
        assert "[A:2]" not in prompt_text
        assert "[A:3]" not in prompt_text
        assert "[A:4]" not in prompt_text
        # 最新的轮次（5-14）应出现在 history 中
        assert "[Q:5]" in prompt_text
        assert "[Q:14]" in prompt_text
        assert "[A:5]" in prompt_text
        assert "[A:14]" in prompt_text


class TestRewriteNodeLLMFailure:
    """LLM 调用失败时的 fallback 行为。"""

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_llm_exception_fallback_to_original_query(self, mock_llm):
        """LLM 调用抛出异常时，应 fallback 返回原始 query。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.side_effect = Exception("LLM service unavailable")

        state = default_agent_state(query="它的几何意义")
        state["messages"] = [
            HumanMessage(content="什么是导数？"),
            AIMessage(content="导数是函数的瞬时变化率。"),
            HumanMessage(content="它的几何意义"),
        ]

        result = rewrite_node(state)
        assert result["rewritten_query"] == "它的几何意义"

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_llm_timeout_fallback_to_original_query(self, mock_llm):
        """LLM 调用超时时，应 fallback 返回原始 query。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.side_effect = TimeoutError("Request timed out")

        state = default_agent_state(query="怎么画图像")
        state["messages"] = [
            HumanMessage(content="什么是二次函数？"),
            AIMessage(content="二次函数的一般形式为..."),
            HumanMessage(content="怎么画图像"),
        ]

        result = rewrite_node(state)
        assert result["rewritten_query"] == "怎么画图像"

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_llm_returns_empty_fallback_to_original_query(self, mock_llm):
        """LLM 返回空字符串时，应 fallback 返回原始 query。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = ""

        state = default_agent_state(query="它的标准方程")
        state["messages"] = [
            HumanMessage(content="什么是椭圆？"),
            AIMessage(content="椭圆是到两定点距离之和为常数的点的轨迹。"),
            HumanMessage(content="它的标准方程"),
        ]

        result = rewrite_node(state)
        assert result["rewritten_query"] == "它的标准方程"


class TestRewriteNodePromptConstruction:
    """验证 prompt 构建逻辑。"""

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_prompt_contains_history_and_query(self, mock_llm):
        """生成的 prompt 应包含对话历史和当前查询。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = "导数的几何意义"

        state = default_agent_state(query="它的几何意义")
        state["messages"] = [
            HumanMessage(content="什么是导数？"),
            AIMessage(content="导数是函数的瞬时变化率。"),
            HumanMessage(content="它的几何意义"),
        ]

        rewrite_node(state)

        # 验证 LLM 收到的 prompt 包含历史和查询
        call_args = mock_llm.call_args
        prompt_text = call_args[0][0]
        assert "导数" in prompt_text
        assert "它的几何意义" in prompt_text

    @patch("app.agent.nodes.rewrite._call_llm")
    def test_history_format_includes_role_labels(self, mock_llm):
        """对话历史格式应包含角色标签（用户/助手）。"""
        from app.agent.nodes.rewrite import rewrite_node

        mock_llm.return_value = "导数的定义域"

        state = default_agent_state(query="它的定义域")
        state["messages"] = [
            HumanMessage(content="什么是导数？"),
            AIMessage(content="导数是函数的瞬时变化率。"),
            HumanMessage(content="它的定义域"),
        ]

        rewrite_node(state)

        call_args = mock_llm.call_args
        prompt_text = call_args[0][0]
        # 历史中应有角色标记
        assert "用户" in prompt_text or "Human" in prompt_text
        assert "助手" in prompt_text or "AI" in prompt_text or "Assistant" in prompt_text
