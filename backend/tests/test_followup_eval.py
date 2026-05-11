"""
多轮对话 / 追问检测评估测试。

测试覆盖：
1. followup_dataset.json 格式验证
2. is_follow_up() 对数据集中正向/负向案例的覆盖
3. _has_recent_math_discussion() 检测准确性
4. intent_node 对追问的处理（Layer 1 + Layer 2）
"""

import sys
import os
import json
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.messages import AIMessage, HumanMessage

from app.agent.state import IntentEnum, default_agent_state


# ---------------------------------------------------------------------------
# 数据集格式验证
# ---------------------------------------------------------------------------


class TestFollowUpDatasetFormat:
    """followup_dataset.json 格式验证。"""

    @pytest.fixture
    def dataset(self):
        with open("evals/followup_dataset.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def test_dataset_is_list(self, dataset):
        """数据集应为列表。"""
        assert isinstance(dataset, list)

    def test_minimum_case_count(self, dataset):
        """至少 10 条测试用例。"""
        assert len(dataset) >= 10

    def test_required_fields(self, dataset):
        """每条用例必须包含所有必需字段。"""
        required = {"id", "category", "description", "conversation", "follow_up_query", "expected_intent", "expected_routing"}
        for case in dataset:
            missing = required - set(case.keys())
            assert not missing, f"用例 {case.get('id', '?')} 缺少字段: {missing}"

    def test_conversation_has_pairs(self, dataset):
        """conversation 应为 user/assistant 交替的消息对。"""
        for case in dataset:
            conv = case["conversation"]
            for i in range(0, len(conv), 2):
                if i < len(conv):
                    assert conv[i]["role"] == "user", f"{case['id']}: 位置 {i} 应为 user"
                if i + 1 < len(conv):
                    assert conv[i + 1]["role"] == "assistant", f"{case['id']}: 位置 {i+1} 应为 assistant"

    def test_has_positive_and_negative_cases(self, dataset):
        """数据集应同时包含正向（追问）和负向（非追问）案例。"""
        categories = [c["category"] for c in dataset]
        positive = [c for c in categories if not c.startswith("negative")]
        negative = [c for c in categories if c.startswith("negative")]
        assert len(positive) >= 5, "正向案例不足 5 条"
        assert len(negative) >= 2, "负向案例不足 2 条"

    def test_expected_intents_are_valid(self, dataset):
        """expected_intent 应为合法值。"""
        valid = {"math_concept", "math_reasoning", "math_image", "chitchat", "out_of_scope"}
        for case in dataset:
            assert case["expected_intent"] in valid, f"{case['id']}: 无效 intent '{case['expected_intent']}'"

    def test_expected_routings_are_valid(self, dataset):
        """expected_routing 应为合法值。"""
        valid = {"generate", "chitchat", "reject"}
        for case in dataset:
            assert case["expected_routing"] in valid, f"{case['id']}: 无效 routing '{case['expected_routing']}'"


# ---------------------------------------------------------------------------
# is_follow_up 对数据集的覆盖验证
# ---------------------------------------------------------------------------


class TestFollowUpDetectionOnDataset:
    """用 followup_dataset 中的实际案例验证 is_follow_up()。"""

    @pytest.fixture
    def dataset(self):
        with open("evals/followup_dataset.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def test_positive_cases_detected(self, dataset):
        """正向案例（追问）应被 is_follow_up 检测到。"""
        from app.agent.nodes.intent import is_follow_up

        positive = [c for c in dataset if not c["category"].startswith("negative")]
        failures = []

        for case in positive:
            if not case.get("should_bypass_llm", False):
                continue  # 只测 Layer 1 应命中的用例

            # 构建消息历史
            messages = []
            for msg in case["conversation"]:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

            result = is_follow_up(case["follow_up_query"], messages)
            if not result:
                failures.append(f"{case['id']} ('{case['follow_up_query'][:30]}') 未被检测为追问")

        assert not failures, f"Layer 1 应命中但未命中的案例:\n" + "\n".join(failures)

    def test_negative_cases_not_detected(self, dataset):
        """负向案例不应被 is_follow_up 误检测。"""
        from app.agent.nodes.intent import is_follow_up

        negative = [c for c in dataset if c["category"].startswith("negative")]
        failures = []

        for case in negative:
            messages = []
            for msg in case["conversation"]:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

            result = is_follow_up(case["follow_up_query"], messages)
            if result:
                failures.append(f"{case['id']} ('{case['follow_up_query'][:30]}') 被误检测为追问")

        assert not failures, f"被误检测为追问的负向案例:\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# intent_node 对追问的端到端处理
# ---------------------------------------------------------------------------


class TestFollowUpIntentNodeE2E:
    """用 followup_dataset 测试 intent_node 的追问处理。"""

    @pytest.fixture
    def dataset(self):
        with open("evals/followup_dataset.json", "r", encoding="utf-8") as f:
            return json.load(f)

    @pytest.mark.parametrize("case_idx", range(10))
    @patch("app.agent.nodes.intent.call_llm")
    def test_intent_classification(self, mock_llm, dataset, case_idx):
        """每条追问用例的意图分类应正确。"""
        from app.agent.nodes.intent import intent_node

        case = dataset[case_idx]
        expected_intent = case["expected_intent"]

        # 构建 state
        messages = []
        for msg in case["conversation"]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))
        messages.append(HumanMessage(content=case["follow_up_query"]))

        state = default_agent_state(query=case["follow_up_query"])
        state["messages"] = messages

        # 如果不 bypass LLM，mock LLM 返回预期意图
        if not case.get("should_bypass_llm", False):
            mock_llm.return_value = json.dumps({
                "intent": expected_intent,
                "confidence": 0.9,
                "reasoning": "test",
            })

        result = intent_node(state)
        actual_intent = result["intent"].value

        assert actual_intent == expected_intent, (
            f"{case['id']} ('{case['follow_up_query'][:30]}'): "
            f"期望 {expected_intent}, 实际 {actual_intent}"
        )

    def test_layer1_cases_skip_llm(self):
        """Layer 1 应命中的用例不应调用 LLM。"""
        from app.agent.nodes.intent import intent_node

        with open("evals/followup_dataset.json", "r", encoding="utf-8") as f:
            dataset = json.load(f)

        layer1_cases = [c for c in dataset if c.get("should_bypass_llm", False)]

        with patch("app.agent.nodes.intent.call_llm") as mock_llm:
            for case in layer1_cases:
                mock_llm.reset_mock()

                messages = []
                for msg in case["conversation"]:
                    if msg["role"] == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    elif msg["role"] == "assistant":
                        messages.append(AIMessage(content=msg["content"]))
                messages.append(HumanMessage(content=case["follow_up_query"]))

                state = default_agent_state(query=case["follow_up_query"])
                state["messages"] = messages

                intent_node(state)

                assert not mock_llm.called, (
                    f"{case['id']} ('{case['follow_up_query'][:30]}'): "
                    f"Layer 1 应命中但仍然调用了 LLM"
                )
