"""
assess_node 单元测试。

测试覆盖：
1. 正常：score >= 0.6 路由到 proceed
2. 正常：score < 0.6 且 retry_count < 2 路由到 retry
3. 正常：retry_count >= 2 路由到 fail
4. 边界：score = 0.6 恰好在阈值上
5. 重试策略：第 1 次扩同义词，第 2 次放宽范围
6. fail 时 answer 和 intent 设置正确
"""

import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.agent.state import default_agent_state


# ---------------------------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------------------------


def _make_state(**overrides) -> dict:
    """创建测试用 state，支持关键字参数覆盖。"""
    state = default_agent_state(query="什么是导数？")
    state.update(overrides)
    return state


# ---------------------------------------------------------------------------
# assess_node 测试
# ---------------------------------------------------------------------------


class TestAssessNodeProceed:
    """score >= 0.6 时应 proceed（无需重试）。"""

    def test_score_above_threshold(self):
        """score > 0.6 时 should_retry=False。"""
        from app.agent.nodes.assess import assess_node

        state = _make_state(retrieval_score=0.8, retry_count=0)
        result = assess_node(state)

        assert result["should_retry"] is False
        assert result["retry_count"] == 0

    def test_score_high_no_answer_override(self):
        """score >= 0.6 时不应修改 answer 和 intent。"""
        from app.agent.nodes.assess import assess_node

        state = _make_state(retrieval_score=0.9, retry_count=0, answer="原有回答")
        result = assess_node(state)

        # answer 不应被覆盖为失败提示
        assert result.get("answer", "原有回答") == "原有回答"


class TestAssessNodeRetry:
    """score < threshold 且 retry_count < max 时应 retry。"""

    def test_score_below_threshold_retry_count_0(self):
        """score < threshold, retry_count=0 → should_retry=True, retry_count=1。"""
        from unittest.mock import patch
        from app.agent.nodes.assess import assess_node

        state = _make_state(
            retrieval_score=0.3,
            retry_count=0,
            rewritten_query="导数的定义",
        )
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            result = assess_node(state)

        assert result["should_retry"] is True
        assert result["retry_count"] == 1

    def test_score_below_threshold_retry_count_1(self):
        """score < threshold, retry_count=1 → should_retry=True, retry_count=2。"""
        from unittest.mock import patch
        from app.agent.nodes.assess import assess_node

        state = _make_state(
            retrieval_score=0.3,
            retry_count=1,
            rewritten_query="导数的定义",
        )
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            result = assess_node(state)

        assert result["should_retry"] is True
        assert result["retry_count"] == 2

    def test_retry_strategy_synonym_on_first_retry(self):
        """第 1 次重试时，rewritten_query 应追加同义词提示。"""
        from unittest.mock import patch
        from app.agent.nodes.assess import assess_node

        state = _make_state(
            retrieval_score=0.3,
            retry_count=0,
            rewritten_query="导数的定义",
            original_query="导数的定义",
        )
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            result = assess_node(state)

        # rewritten_query 应包含同义词扩展提示
        assert "同义" in result["rewritten_query"] or "synonym" in result["rewritten_query"].lower()
        assert result["retry_count"] == 1

    def test_retry_strategy_broaden_on_second_retry(self):
        """第 2 次重试时，rewritten_query 应追加放宽范围提示。"""
        from unittest.mock import patch
        from app.agent.nodes.assess import assess_node

        state = _make_state(
            retrieval_score=0.3,
            retry_count=1,
            rewritten_query="导数的定义",
            original_query="导数的定义",
        )
        with patch("app.agent.nodes.assess.settings") as mock_settings:
            mock_settings.RETRIEVAL_SCORE_THRESHOLD = 0.6
            mock_settings.MAX_RETRY_COUNT = 2
            result = assess_node(state)

        # rewritten_query 应包含放宽范围提示
        assert "范围" in result["rewritten_query"] or "broaden" in result["rewritten_query"].lower() or "放宽" in result["rewritten_query"]
        assert result["retry_count"] == 2


class TestAssessNodeFail:
    """retry_count >= 2（且 score 仍不达标）时应 fail。"""

    def test_retry_count_2_score_below_threshold(self):
        """retry_count=2, score < 0.6 → 放弃检索，设置固定提示。"""
        from app.agent.nodes.assess import assess_node

        state = _make_state(
            retrieval_score=0.3,
            retry_count=2,
            rewritten_query="导数的定义",
        )
        result = assess_node(state)

        assert result["should_retry"] is False
        assert "抱歉" in result["answer"]
        assert result["intent"] == "retrieve_failed"

    def test_fail_answer_is_fixed_message(self):
        """fail 时 answer 应为固定提示语。"""
        from app.agent.nodes.assess import assess_node

        state = _make_state(
            retrieval_score=0.1,
            retry_count=2,
            rewritten_query="冷门话题",
        )
        result = assess_node(state)

        expected_answer = "抱歉，我没能找到相关的教材内容，请尝试换个方式提问。"
        assert result["answer"] == expected_answer
        assert result["intent"] == "retrieve_failed"


class TestAssessNodeBoundary:
    """score = 0.6 恰好在阈值上的处理。"""

    def test_score_exactly_at_threshold(self):
        """score = 0.6 恰好在阈值上 → 应 proceed（>= 0.6）。"""
        from app.agent.nodes.assess import assess_node

        state = _make_state(retrieval_score=0.6, retry_count=0)
        result = assess_node(state)

        assert result["should_retry"] is False

    def test_score_exactly_at_threshold_with_retries(self):
        """score = 0.6, retry_count=1 → 应 proceed，不继续重试。"""
        from app.agent.nodes.assess import assess_node

        state = _make_state(retrieval_score=0.6, retry_count=1)
        result = assess_node(state)

        assert result["should_retry"] is False
        assert result["retry_count"] == 1


# ---------------------------------------------------------------------------
# route_after_assess 测试
# ---------------------------------------------------------------------------


class TestRouteAfterAssess:
    """route_after_assess 路由函数测试。"""

    def test_route_proceed_when_score_above_threshold(self):
        """score >= 0.6 → 路由到 'proceed'。"""
        from app.agent.nodes.assess import route_after_assess

        state = _make_state(retrieval_score=0.8, should_retry=False)
        assert route_after_assess(state) == "proceed"

    def test_route_retry_when_should_retry_true(self):
        """should_retry=True → 路由到 'retry'。"""
        from app.agent.nodes.assess import route_after_assess

        state = _make_state(retrieval_score=0.3, should_retry=True, retry_count=1)
        assert route_after_assess(state) == "retry"

    def test_route_fail_when_retry_exhausted(self):
        """retry_count >= 2 且 score < 0.6 → 路由到 'fail'。"""
        from app.agent.nodes.assess import route_after_assess

        state = _make_state(
            retrieval_score=0.3,
            should_retry=False,
            retry_count=2,
            answer="抱歉，我没能找到相关的教材内容，请尝试换个方式提问。",
            intent="retrieve_failed",
        )
        assert route_after_assess(state) == "fail"

    def test_route_proceed_at_threshold(self):
        """score = 0.6, should_retry=False → 路由到 'proceed'。"""
        from app.agent.nodes.assess import route_after_assess

        state = _make_state(retrieval_score=0.6, should_retry=False)
        assert route_after_assess(state) == "proceed"

    def test_route_fail_when_score_zero_and_max_retries(self):
        """score=0, retry_count=2 → 路由到 'fail'。"""
        from app.agent.nodes.assess import route_after_assess

        state = _make_state(
            retrieval_score=0.0,
            should_retry=False,
            retry_count=2,
            answer="抱歉，我没能找到相关的教材内容，请尝试换个方式提问。",
            intent="retrieve_failed",
        )
        assert route_after_assess(state) == "fail"
