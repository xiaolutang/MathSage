"""
chitchat 节点单元测试。

测试覆盖：
1. is_chitchat() 正则匹配各种问候语
2. is_chitchat() 正则匹配各种能力/身份询问
3. 组合查询（问候+能力）的匹配
4. 数学问题不被误判为 chitchat
5. _get_preset_response() 返回正确预设回复
6. chitchat_node() 返回正确状态
"""

import sys
import os
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.agent.state import IntentEnum, default_agent_state


# ---------------------------------------------------------------------------
# is_chitchat() 正则匹配测试
# ---------------------------------------------------------------------------


class TestIsChitchatGreetings:
    """问候语匹配测试。"""

    @pytest.mark.parametrize("query", [
        "你好",
        "你好！",
        "你好。",
        "嗨",
        "hi",
        "hello",
        "Hello",
        "hey",
        "您好",
        "你好呀",
        "早上好",
        "下午好",
        "晚上好",
        "早安",
        "晚安",
        "在吗",
        "在不在",
        "哈喽",
    ])
    def test_greeting_matched(self, query):
        """常见问候语应匹配为 chitchat。"""
        from app.agent.nodes.chitchat import is_chitchat
        assert is_chitchat(query), f"'{query}' 应被识别为问候"

    @pytest.mark.parametrize("query", [
        "你好 ",
        " 你好",
        "  你好！  ",
    ])
    def test_greeting_with_whitespace(self, query):
        """带空格的问候语应匹配。"""
        from app.agent.nodes.chitchat import is_chitchat
        assert is_chitchat(query)


class TestIsChitchatCapability:
    """能力/身份询问匹配测试。"""

    @pytest.mark.parametrize("query", [
        "你是谁",
        "你是谁？",
        "你叫什么",
        "你叫什么？",
        "你能做什么",
        "你能做什么？",
        "你会什么",
        "你会什么呀",
        "你可以做什么",
        "你擅长什么",
        "你是什么",
        "介绍你自己",
        "介绍一下你",
        "介绍一下你自己",
        "介绍自己",
        "你有什么功能",
        "你有什么能力",
        "你有什么本事",
        "帮我一下",
        "你能帮我做什么",
    ])
    def test_capability_matched(self, query):
        """能力/身份询问应匹配为 chitchat。"""
        from app.agent.nodes.chitchat import is_chitchat
        assert is_chitchat(query), f"'{query}' 应被识别为能力询问"


class TestIsChitchatCombined:
    """组合查询（问候+能力）匹配测试。"""

    @pytest.mark.parametrize("query", [
        "你好你是谁？",
        "你好，你是谁",
        "你好你是谁",
        "你好你有什么功能",
        "hi 你能做什么",
        "hello你能做什么",
        "嗨你叫什么",
        "你好介绍你自己",
    ])
    def test_combined_greeting_capability(self, query):
        """问候+能力的组合查询应匹配为 chitchat。"""
        from app.agent.nodes.chitchat import is_chitchat
        assert is_chitchat(query), f"'{query}' 应被识别为组合 chitchat"


class TestIsChitchatNotMath:
    """数学问题不应被误判为 chitchat。"""

    @pytest.mark.parametrize("query", [
        "什么是函数",
        "什么是函数？",
        "两角和的余弦公式是什么",
        "请证明三角形内角和为180度",
        "画出函数 y=x^2 的图像",
        "解方程 x^2 - 5x + 6 = 0",
        "函数的单调性怎么判断",
        "什么是导数",
        "求极限 lim(x->0) sin(x)/x",
        "等差数列的前n项和公式",
    ])
    def test_math_not_chitchat(self, query):
        """数学问题不应匹配 chitchat。"""
        from app.agent.nodes.chitchat import is_chitchat
        assert not is_chitchat(query), f"'{query}' 不应被误判为 chitchat"


# ---------------------------------------------------------------------------
# intent_node 的 chitchat 预检路径测试
# ---------------------------------------------------------------------------


class TestIntentNodeChitchatPrecheck:
    """intent_node 不再做 chitchat 预检（已移至 route_after_start），
    chitchat 查询也会走 LLM 分类。"""

    @pytest.mark.parametrize("query", [
        "你好",
        "你是谁",
        "你好你是谁？",
        "你能做什么",
        "你好你有什么功能",
    ])
    @patch("app.agent.nodes.intent.call_llm")
    def test_chitchat_goes_to_llm(self, mock_llm, query):
        """chitchat 查询现在也通过 LLM 分类。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "chitchat", "confidence": 0.95, "reasoning": "问候"}'

        state = default_agent_state(query=query)
        result = intent_node(state)

        mock_llm.assert_called_once()
        assert result["intent"] == IntentEnum.CHITCHAT

    @patch("app.agent.nodes.intent.call_llm")
    def test_math_query_still_calls_llm(self, mock_llm):
        """数学问题应正常调用 LLM。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.95, "reasoning": "数学概念"}'

        state = default_agent_state(query="什么是函数？")
        result = intent_node(state)

        mock_llm.assert_called_once()
        assert result["intent"] == IntentEnum.MATH_CONCEPT


# ---------------------------------------------------------------------------
# route_after_intent 的 chitchat 路由测试
# ---------------------------------------------------------------------------


class TestRouteChitchat:
    """chitchat 意图的路由测试。"""

    def test_chitchat_routes_to_chitchat_node(self):
        """chitchat 意图应路由到 chitchat 节点。"""
        from app.agent.nodes.intent import route_after_intent

        state = {"intent": IntentEnum.CHITCHAT}
        assert route_after_intent(state) == "chitchat"


# ---------------------------------------------------------------------------
# chitchat_node 返回值测试
# ---------------------------------------------------------------------------


class TestChitchatNode:
    """chitchat_node 返回值测试。"""

    def test_greeting_returns_greeting_response(self):
        """问候语应返回问候预设回复。"""
        from app.agent.nodes.chitchat import chitchat_node

        state = default_agent_state(query="你好")
        result = chitchat_node(state)

        assert result["answer"]
        assert "数学" in result["answer"] and ("小数" in result["answer"] or "学习伙伴" in result["answer"])
        assert result["citations"] == []
        assert len(result["messages"]) == 1

    def test_capability_returns_capability_response(self):
        """能力询问应返回能力预设回复。"""
        from app.agent.nodes.chitchat import chitchat_node

        state = default_agent_state(query="你能做什么")
        result = chitchat_node(state)

        assert result["answer"]
        assert "小数" in result["answer"] or "学习伙伴" in result["answer"]
        assert result["citations"] == []

    def test_combined_returns_capability_response(self):
        """组合查询（你好你是谁）应返回能力类回复。"""
        from app.agent.nodes.chitchat import chitchat_node

        state = default_agent_state(query="你好你是谁？")
        result = chitchat_node(state)

        assert result["answer"]
        assert "小数" in result["answer"] or "学习伙伴" in result["answer"]
        assert result["citations"] == []
