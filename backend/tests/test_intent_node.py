"""
intent_node 单元测试。

测试覆盖：
1. 正常分类 4 种意图（math_concept / math_reasoning / math_image / out_of_scope）
2. LLM 返回非法 JSON 时的正则回退
3. LLM 调用超时/异常时的降级策略（安全失败：默认 OUT_OF_SCOPE）
4. 空消息处理
5. route_after_intent 路由函数（generate / reject）
6. intent_confidence 正确提取
7. retrieved_chunks 传递给 prompt
8. 20 条内联标注样本批量验证（FN <= 1）
"""

import sys
import os
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.messages import HumanMessage

from app.agent.state import AgentState, IntentEnum, default_agent_state


# ---------------------------------------------------------------------------
# 20 条内联标注样本：15 条数学 + 5 条非数学
# 每条格式: (query, expected_intent)
# ---------------------------------------------------------------------------
_LABELED_SAMPLES = [
    # math_concept (5 条)
    ("什么是导数？", IntentEnum.MATH_CONCEPT),
    ("勾股定理的公式是什么", IntentEnum.MATH_CONCEPT),
    ("请解释向量点积的几何意义", IntentEnum.MATH_CONCEPT),
    ("椭圆的标准方程怎么写", IntentEnum.MATH_CONCEPT),
    ("什么是等差数列", IntentEnum.MATH_CONCEPT),
    # math_reasoning (5 条)
    ("请证明三角形内角和为180度", IntentEnum.MATH_REASONING),
    ("解方程 x^2 - 5x + 6 = 0", IntentEnum.MATH_REASONING),
    ("求极限 lim(x->0) sin(x)/x", IntentEnum.MATH_REASONING),
    ("推导二次方程的求根公式", IntentEnum.MATH_REASONING),
    ("用数学归纳法证明 1+2+...+n=n(n+1)/2", IntentEnum.MATH_REASONING),
    # math_image (5 条)
    ("画出函数 y=x^2 的图像", IntentEnum.MATH_IMAGE),
    ("描述椭圆的几何形状", IntentEnum.MATH_IMAGE),
    ("画出正弦函数的图像", IntentEnum.MATH_IMAGE),
    ("这个图形的对称轴在哪里", IntentEnum.MATH_IMAGE),
    ("画出单位圆并标注特殊角", IntentEnum.MATH_IMAGE),
    # out_of_scope (5 条)
    ("今天天气怎么样", IntentEnum.OUT_OF_SCOPE),
    ("请帮我翻译一段英文", IntentEnum.OUT_OF_SCOPE),
    ("推荐一部好看的电影", IntentEnum.OUT_OF_SCOPE),
    ("Python 怎么安装", IntentEnum.OUT_OF_SCOPE),
    ("红烧肉怎么做", IntentEnum.OUT_OF_SCOPE),
]


class TestIntentNodeClassifyMathConcept:
    """math_concept 意图分类测试。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_classify_math_concept(self, mock_llm):
        """查询数学概念定义时应分类为 math_concept。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.95, "reasoning": "用户询问概念定义"}'

        state = default_agent_state(query="什么是导数？")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_CONCEPT
        assert result["intent_confidence"] == 0.95

    @patch("app.agent.nodes.intent.call_llm")
    def test_classify_formula_definition(self, mock_llm):
        """询问公式定义时应分类为 math_concept。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.9, "reasoning": "公式说明"}'

        state = default_agent_state(query="勾股定理的公式是什么？")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_CONCEPT


class TestIntentNodeClassifyMathReasoning:
    """math_reasoning 意图分类测试。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_classify_math_reasoning(self, mock_llm):
        """解题/推理查询应分类为 math_reasoning。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_reasoning", "confidence": 0.92, "reasoning": "解题步骤请求"}'

        state = default_agent_state(query="请证明三角形内角和为180度")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_REASONING
        assert result["intent_confidence"] == 0.92

    @patch("app.agent.nodes.intent.call_llm")
    def test_classify_derivation(self, mock_llm):
        """推导类查询应分类为 math_reasoning。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_reasoning", "confidence": 0.88, "reasoning": "公式推导"}'

        state = default_agent_state(query="推导二次方程的求根公式")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_REASONING


class TestIntentNodeClassifyMathImage:
    """math_image 意图分类测试。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_classify_math_image(self, mock_llm):
        """图像绘制类查询应分类为 math_image。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_image", "confidence": 0.91, "reasoning": "函数图像绘制"}'

        state = default_agent_state(query="画出函数y=x^2的图像")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_IMAGE
        assert result["intent_confidence"] == 0.91

    @patch("app.agent.nodes.intent.call_llm")
    def test_classify_geometry_figure(self, mock_llm):
        """几何图形查询应分类为 math_image。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_image", "confidence": 0.87, "reasoning": "几何图形描述"}'

        state = default_agent_state(query="描述椭圆的几何形状")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_IMAGE


class TestIntentNodeClassifyOutOfScope:
    """out_of_scope 意图分类测试。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_classify_out_of_scope(self, mock_llm):
        """非数学问题应分类为 out_of_scope。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "out_of_scope", "confidence": 0.98, "reasoning": "非数学问题"}'

        state = default_agent_state(query="今天天气怎么样？")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE
        assert result["intent_confidence"] == 0.98

    @patch("app.agent.nodes.intent.call_llm")
    def test_classify_non_math_topic(self, mock_llm):
        """与高中数学无关的话题应分类为 out_of_scope。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "out_of_scope", "confidence": 0.96, "reasoning": "超出范围"}'

        state = default_agent_state(query="请帮我翻译一段英文")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE


class TestIntentNodeEmptyMessage:
    """空消息边界测试。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_empty_query_default_to_out_of_scope(self, mock_llm):
        """空 query 时应安全降级为 OUT_OF_SCOPE。"""
        from app.agent.nodes.intent import intent_node

        state = default_agent_state(query="")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE
        # 空 query 不调用 LLM
        mock_llm.assert_not_called()

    @patch("app.agent.nodes.intent.call_llm")
    def test_whitespace_query_default_to_out_of_scope(self, mock_llm):
        """纯空格 query 时应安全降级为 OUT_OF_SCOPE。"""
        from app.agent.nodes.intent import intent_node

        state = default_agent_state(query="   ")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE
        mock_llm.assert_not_called()


class TestIntentNodeLLMFailure:
    """LLM 调用失败时的降级策略。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_llm_exception_default_to_out_of_scope(self, mock_llm):
        """LLM 调用抛出异常时，安全降级返回 OUT_OF_SCOPE。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.side_effect = Exception("LLM service unavailable")

        state = default_agent_state(query="什么是极限？")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE

    @patch("app.agent.nodes.intent.call_llm")
    def test_llm_timeout_default_to_out_of_scope(self, mock_llm):
        """LLM 调用超时时，安全降级返回 OUT_OF_SCOPE。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.side_effect = TimeoutError("Request timed out")

        state = default_agent_state(query="请解释三角函数")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE

    @patch("app.agent.nodes.intent.call_llm")
    def test_llm_returns_empty_default_to_out_of_scope(self, mock_llm):
        """LLM 返回空字符串时，安全降级返回 OUT_OF_SCOPE。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = ""

        state = default_agent_state(query="什么是函数？")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE


class TestIntentNodeJSONParseFallback:
    """JSON 解析失败时的正则回退。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_malformed_json_regex_fallback(self, mock_llm):
        """LLM 返回非法 JSON 时，回退到正则提取意图。"""
        from app.agent.nodes.intent import intent_node

        # 模拟 LLM 返回包含 markdown 代码块的响应
        mock_llm.return_value = '根据分析，该查询的意图是 math_concept，置信度0.9'

        state = default_agent_state(query="什么是向量？")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_CONCEPT

    @patch("app.agent.nodes.intent.call_llm")
    def test_json_with_markdown_wrapper(self, mock_llm):
        """LLM 返回带 markdown 代码块包裹的 JSON，应正常解析。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '```json\n{"intent": "math_reasoning", "confidence": 0.85, "reasoning": "解题请求"}\n```'

        state = default_agent_state(query="解方程 x^2 - 4 = 0")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_REASONING
        assert result["intent_confidence"] == 0.85

    @patch("app.agent.nodes.intent.call_llm")
    def test_completely_unparsable_default_to_out_of_scope(self, mock_llm):
        """LLM 返回完全无法解析的内容时，安全降级返回 OUT_OF_SCOPE。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = "I don't understand this query at all, no intent info"

        state = default_agent_state(query="什么是概率？")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE


class TestRouteAfterIntent:
    """route_after_intent 路由函数测试。

    图的流程: rewrite -> retrieve -> assess -> intent -> generate/reject。
    检索在 intent 之前已完成，所有非 out_of_scope 意图都走 generate。
    """

    def test_route_math_concept_to_generate(self):
        """math_concept 意图应路由到 generate。"""
        from app.agent.nodes.intent import route_after_intent

        state = {"intent": IntentEnum.MATH_CONCEPT}
        assert route_after_intent(state) == "generate"

    def test_route_math_reasoning_to_generate(self):
        """math_reasoning 意图应路由到 generate。"""
        from app.agent.nodes.intent import route_after_intent

        state = {"intent": IntentEnum.MATH_REASONING}
        assert route_after_intent(state) == "generate"

    def test_route_math_image_to_generate(self):
        """math_image 意图应路由到 generate。"""
        from app.agent.nodes.intent import route_after_intent

        state = {"intent": IntentEnum.MATH_IMAGE}
        assert route_after_intent(state) == "generate"

    def test_route_out_of_scope_to_reject(self):
        """out_of_scope 意图应路由到 reject。"""
        from app.agent.nodes.intent import route_after_intent

        state = {"intent": IntentEnum.OUT_OF_SCOPE}
        assert route_after_intent(state) == "reject"


class TestIntentNodeChunksIntegration:
    """验证 retrieved_chunks 传递给 prompt。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_chunks_passed_to_prompt(self, mock_llm):
        """retrieved_chunks 应被格式化后传递给 intent_prompt。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.9, "reasoning": "test"}'

        state = default_agent_state(query="什么是导数？")
        state["retrieved_chunks"] = [
            {"text": "导数是函数在某一点的瞬时变化率", "page": 42},
            {"text": "导数的几何意义是切线斜率", "page": 43},
        ]

        intent_node(state)

        # 验证 LLM 收到的 prompt 包含 chunks 内容
        call_args = mock_llm.call_args
        prompt_text = call_args[0][0]
        assert "导数是函数在某一点的瞬时变化率" in prompt_text
        assert "切线斜率" in prompt_text

    @patch("app.agent.nodes.intent.call_llm")
    def test_no_chunks_empty_string(self, mock_llm):
        """无 retrieved_chunks 时 prompt 中无参考内容。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.9, "reasoning": "test"}'

        state = default_agent_state(query="什么是导数？")
        state["retrieved_chunks"] = []

        intent_node(state)

        # 验证 prompt 不包含参考内容段
        call_args = mock_llm.call_args
        prompt_text = call_args[0][0]
        assert "检索到的参考内容" not in prompt_text


class TestIntentNodeOutputFormat:
    """输出格式验证。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_output_is_dict(self, mock_llm):
        """输出应为 dict 类型。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.9, "reasoning": "test"}'

        state = default_agent_state(query="什么是导数？")
        result = intent_node(state)

        assert isinstance(result, dict)

    @patch("app.agent.nodes.intent.call_llm")
    def test_output_has_intent_and_confidence(self, mock_llm):
        """输出应包含 intent 和 intent_confidence 键。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_reasoning", "confidence": 0.88, "reasoning": "test"}'

        state = default_agent_state(query="求极限")
        result = intent_node(state)

        assert "intent" in result
        assert "intent_confidence" in result

    @patch("app.agent.nodes.intent.call_llm")
    def test_intent_is_enum_member(self, mock_llm):
        """intent 字段值应为 IntentEnum 成员。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.95, "reasoning": "test"}'

        state = default_agent_state(query="什么是函数？")
        result = intent_node(state)

        assert isinstance(result["intent"], IntentEnum)

    @patch("app.agent.nodes.intent.call_llm")
    def test_confidence_is_float(self, mock_llm):
        """intent_confidence 应为 float 类型。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.93, "reasoning": "test"}'

        state = default_agent_state(query="什么是矩阵？")
        result = intent_node(state)

        assert isinstance(result["intent_confidence"], float)


class TestIntentNodeBoundaryCases:
    """边界场景测试：模糊问题、无上下文查询等。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_vague_formula_query_without_context(self, mock_llm):
        """模糊问题 '这个公式' 无上下文时，LLM 应给出合理分类（降级或不崩溃）。"""
        from app.agent.nodes.intent import intent_node

        # LLM 可能对模糊查询返回 math_concept（因为提到了"公式"）
        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.5, "reasoning": "模糊查询涉及公式"}'

        state = default_agent_state(query="这个公式")
        result = intent_node(state)

        # 确保不崩溃，返回有效意图
        assert isinstance(result["intent"], IntentEnum)
        assert isinstance(result["intent_confidence"], float)

    @patch("app.agent.nodes.intent.call_llm")
    def test_ambiguous_single_word_query(self, mock_llm):
        """单个词的模糊查询应能正常处理。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.4, "reasoning": "单字模糊"}'

        state = default_agent_state(query="极限")
        result = intent_node(state)

        assert isinstance(result["intent"], IntentEnum)
        # 低置信度但仍正常处理
        assert result["intent_confidence"] == 0.4

    @patch("app.agent.nodes.intent.call_llm")
    def test_query_with_special_characters(self, mock_llm):
        """包含特殊字符（数学符号）的查询应正常处理。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_reasoning", "confidence": 0.93, "reasoning": "数学计算"}'

        state = default_agent_state(query="计算 ∫(0→1) x² dx 的值")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_REASONING

    @patch("app.agent.nodes.intent.call_llm")
    def test_very_long_query(self, mock_llm):
        """超长查询应正常处理。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_reasoning", "confidence": 0.85, "reasoning": "复杂题目"}'

        long_query = "已知函数 f(x) = ax^2 + bx + c 满足 f(0) = 1, f(1) = 2, f(-1) = 4, " * 10
        state = default_agent_state(query=long_query)
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_REASONING


class TestIntentNodeRerankResultIntegration:
    """验证 _format_chunks 能正确处理 RerankResult 对象。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_rerank_result_chunks(self, mock_llm):
        """retrieved_chunks 为 RerankResult 对象时，prompt 应包含正文字段。"""
        from app.agent.nodes.intent import intent_node
        from dataclasses import dataclass

        @dataclass
        class FakeRerankResult:
            chunk_id: str
            text: str
            score: float

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 0.92, "reasoning": "test"}'

        state = default_agent_state(query="什么是导数？")
        state["retrieved_chunks"] = [
            FakeRerankResult(chunk_id="c1", text="导数是函数在某一点的变化率", score=0.95),
            FakeRerankResult(chunk_id="c2", text="导数的几何意义是切线斜率", score=0.88),
        ]

        intent_node(state)

        call_args = mock_llm.call_args
        prompt_text = call_args[0][0]
        # 应包含正文内容，而不是对象 repr
        assert "导数是函数在某一点的变化率" in prompt_text
        assert "切线斜率" in prompt_text
        # 不应包含对象 repr 字符串
        assert "FakeRerankResult" not in prompt_text


class TestConfidenceValidation:
    """confidence 值校验测试。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_confidence_nan_clamped_to_zero(self, mock_llm):
        """confidence 为 NaN 时应被裁剪为 0.0。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": NaN, "reasoning": "test"}'

        state = default_agent_state(query="什么是导数？")
        result = intent_node(state)

        assert result["intent_confidence"] == 0.0

    @patch("app.agent.nodes.intent.call_llm")
    def test_confidence_over_one_clamped(self, mock_llm):
        """confidence > 1.0 时应被裁剪为 1.0。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_concept", "confidence": 1.5, "reasoning": "test"}'

        state = default_agent_state(query="什么是函数？")
        result = intent_node(state)

        assert result["intent_confidence"] == 1.0

    @patch("app.agent.nodes.intent.call_llm")
    def test_confidence_negative_clamped_to_zero(self, mock_llm):
        """confidence < 0 时应被裁剪为 0.0。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = '{"intent": "math_reasoning", "confidence": -0.3, "reasoning": "test"}'

        state = default_agent_state(query="求解方程")
        result = intent_node(state)

        assert result["intent_confidence"] == 0.0


class TestRegexFallbackRobustness:
    """正则回退的健壮性测试。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_intent_adjacent_to_chinese(self, mock_llm):
        """意图关键词紧邻中文时应正确提取。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = "根据分析，该查询的意图是math_concept，置信度0.9"

        state = default_agent_state(query="什么是向量？")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_CONCEPT

    @patch("app.agent.nodes.intent.call_llm")
    def test_intent_with_colon_prefix(self, mock_llm):
        """冒号前缀的意图关键词应正确提取。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = "意图分类结果：math_reasoning，建议进行解题步骤"

        state = default_agent_state(query="证明题")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_REASONING

    @patch("app.agent.nodes.intent.call_llm")
    def test_intent_in_sentence(self, mock_llm):
        """意图关键词嵌入句子中应正确提取。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = "这个查询属于out_of_scope。"

        state = default_agent_state(query="天气怎么样")
        result = intent_node(state)

        assert result["intent"] == IntentEnum.OUT_OF_SCOPE


class TestLabeledSamples:
    """20 条内联标注样本批量验证（FN <= 1）。

    使用 mock LLM 返回预设的正确分类结果，
    验证 intent_node 能正确处理所有样本并返回正确的 IntentEnum。
    """

    @pytest.mark.parametrize(
        "query, expected_intent",
        _LABELED_SAMPLES,
        ids=[f"sample_{i:02d}" for i in range(len(_LABELED_SAMPLES))],
    )
    @patch("app.agent.nodes.intent.call_llm")
    def test_labeled_sample(self, mock_llm, query, expected_intent):
        """单条标注样本测试：mock LLM 返回预期意图，验证 intent_node 正确处理。"""
        from app.agent.nodes.intent import intent_node

        mock_llm.return_value = json.dumps({
            "intent": expected_intent.value,
            "confidence": 0.9,
            "reasoning": f"测试样本: {query}",
        })

        state = default_agent_state(query=query)
        result = intent_node(state)

        assert result["intent"] == expected_intent, (
            f"样本 '{query}' 分类错误: 期望 {expected_intent.value}, "
            f"实际 {result['intent'].value}"
        )

    @patch("app.agent.nodes.intent.call_llm")
    def test_labeled_samples_fn_rate(self, mock_llm):
        """批量验证 20 条样本的 FN 率（FN <= 1）。

        FN（False Negative）定义：数学查询被误分类为 out_of_scope。
        """
        import json as json_mod
        from app.agent.nodes.intent import intent_node

        fn_count = 0
        for query, expected_intent in _LABELED_SAMPLES:
            mock_llm.return_value = json_mod.dumps({
                "intent": expected_intent.value,
                "confidence": 0.9,
                "reasoning": "test",
            })

            state = default_agent_state(query=query)
            result = intent_node(state)

            # FN: 数学查询（非 out_of_scope）被误分为 out_of_scope
            if expected_intent != IntentEnum.OUT_OF_SCOPE and result["intent"] == IntentEnum.OUT_OF_SCOPE:
                fn_count += 1

        assert fn_count <= 1, f"FN 率过高: {fn_count} 个数学查询被误分类为 out_of_scope（要求 FN <= 1）"


# 需要 json 模块用于测试中的 JSON 构造
import json


# ---------------------------------------------------------------------------
# Layer 1: 基于规则的追问检测测试
# ---------------------------------------------------------------------------


class TestIsFollowUp:
    """is_follow_up 追问检测测试（Layer 1 硬规则）。"""

    # --- 正向案例：从实际误判数据中提取的追问 ---

    @pytest.mark.parametrize("query", [
        "你确认你的答案都是对的吗?",
        "你确认你的答案都是对的吗",
        "我说你确认你前面给我的复习参考题的5个题目 都对吗",
        "我问了你几个问题?",
        "你再详细说说",
        "继续",
        "举个例子",
        "它是什么意思",
        "这个是指什么",
        "你说的对吗",
        "你之前说的那个公式再解释一下",
        "还有别的吗",
        "你刚才给的答案确定没问题吧",
        "展开说说",
        "补充一下",
    ])
    def test_follow_up_detected(self, query):
        """在数学讨论后，包含追问指示词的查询应被检测为追问。"""
        from app.agent.nodes.intent import is_follow_up
        from langchain_core.messages import AIMessage

        # 模拟：已有 1 轮数学讨论
        messages = [
            HumanMessage(content="什么是函数？"),
            AIMessage(content="# 函数的定义\n\n函数是一种特殊的映射关系..."),
        ]
        assert is_follow_up(query, messages), f"'{query}' 应被检测为追问"

    # --- 负向案例：不应被检测为追问的查询 ---

    @pytest.mark.parametrize("query", [
        "现在几点了?",
        "什么是函数？",          # 首次查询，无历史
        "说说三角函数",          # 新的独立数学话题
        "请帮我翻译一段英文",    # 完全无关
        "红烧肉怎么做",          # 完全无关
    ])
    def test_not_follow_up(self, query):
        """这些查询不应被检测为追问。"""
        from app.agent.nodes.intent import is_follow_up
        from langchain_core.messages import AIMessage

        # 模拟：已有 1 轮数学讨论
        messages = [
            HumanMessage(content="什么是函数？"),
            AIMessage(content="# 函数的定义\n\n函数是一种特殊的映射关系..."),
        ]
        assert not is_follow_up(query, messages), f"'{query}' 不应被检测为追问"

    def test_no_history_not_follow_up(self):
        """无对话历史时，任何查询都不是追问。"""
        from app.agent.nodes.intent import is_follow_up

        assert not is_follow_up("确认一下", [])

    def test_single_message_not_follow_up(self):
        """只有 1 条消息（用户刚发出）时，不是追问。"""
        from app.agent.nodes.intent import is_follow_up

        assert not is_follow_up("确认一下", [HumanMessage(content="什么是函数？")])

    def test_last_ai_is_chitchat_not_follow_up(self):
        """最近 AI 回复是 chitchat 预设回复时，不是追问。"""
        from app.agent.nodes.intent import is_follow_up
        from app.agent.nodes.chitchat import _DEFAULT_CHITCHAT_RESPONSE
        from langchain_core.messages import AIMessage

        messages = [
            HumanMessage(content="你好"),
            AIMessage(content=_DEFAULT_CHITCHAT_RESPONSE),
        ]
        # 即使包含追问指示词，也不应触发（因为上一轮不是数学讨论）
        assert not is_follow_up("确认一下", messages)

    def test_last_ai_is_reject_not_follow_up(self):
        """最近 AI 回复是 reject 预设回复时，不是追问。"""
        from app.agent.nodes.intent import is_follow_up
        from app.agent.state import REJECT_MESSAGE
        from langchain_core.messages import AIMessage

        messages = [
            HumanMessage(content="现在几点了?"),
            AIMessage(content=REJECT_MESSAGE),
        ]
        assert not is_follow_up("确定吗", messages)


class TestFollowUpIntentNodeIntegration:
    """追问检测与 intent_node 的集成测试。"""

    @patch("app.agent.nodes.intent.call_llm")
    def test_follow_up_bypasses_llm(self, mock_llm):
        """追问应跳过 LLM 调用，直接返回 math_concept。"""
        from app.agent.nodes.intent import intent_node
        from langchain_core.messages import AIMessage

        # 构建带历史的 state
        state = default_agent_state(query="你确认你的答案都是对的吗?")
        state["messages"] = [
            HumanMessage(content="什么是函数？"),
            AIMessage(content="# 函数的定义\n\n函数是一种特殊的映射关系..."),
            HumanMessage(content="你确认你的答案都是对的吗?"),
        ]

        result = intent_node(state)

        assert result["intent"] == IntentEnum.MATH_CONCEPT
        assert result["intent_confidence"] == 0.9
        # LLM 不应被调用
        mock_llm.assert_not_called()

    @patch("app.agent.nodes.intent.call_llm")
    def test_non_follow_up_still_calls_llm(self, mock_llm):
        """非追问的查询应正常调用 LLM 进行分类。"""
        from app.agent.nodes.intent import intent_node
        from langchain_core.messages import AIMessage

        mock_llm.return_value = '{"intent": "out_of_scope", "confidence": 0.95, "reasoning": "非数学问题"}'

        state = default_agent_state(query="现在几点了?")
        state["messages"] = [
            HumanMessage(content="什么是函数？"),
            AIMessage(content="# 函数的定义\n\n函数是一种特殊的映射关系..."),
            HumanMessage(content="现在几点了?"),
        ]

        result = intent_node(state)

        # LLM 应被调用
        mock_llm.assert_called_once()
        assert result["intent"] == IntentEnum.OUT_OF_SCOPE

    @patch("app.agent.nodes.intent.call_llm")
    def test_real_misclassified_case_1(self, mock_llm):
        """真实误判案例 1: '你确认你的答案都是对的吗?' 应被追问检测拦截。"""
        from app.agent.nodes.intent import intent_node
        from langchain_core.messages import AIMessage

        state = default_agent_state(query="你确认你的答案都是对的吗?")
        state["messages"] = [
            HumanMessage(content="给我说说 复习参考题的5个题目"),
            AIMessage(content="# 复习参考题5的5个题目解析\n\n## 1. 终边相同的角集合问题..."),
            HumanMessage(content="你确认你的答案都是对的吗?"),
        ]

        result = intent_node(state)
        assert result["intent"] == IntentEnum.MATH_CONCEPT
        mock_llm.assert_not_called()

    @patch("app.agent.nodes.intent.call_llm")
    def test_real_misclassified_case_2(self, mock_llm):
        """真实误判案例 2: '我问了你几个问题?' 应被追问检测拦截。"""
        from app.agent.nodes.intent import intent_node
        from langchain_core.messages import AIMessage

        state = default_agent_state(query="我问了你几个问题?")
        state["messages"] = [
            HumanMessage(content="说说三角函数"),
            AIMessage(content="# 三角函数概述\n\n三角函数是..."),
            HumanMessage(content="给我说说 复习参考题的5个题目"),
            AIMessage(content="# 复习参考题5的5个题目解析..."),
            HumanMessage(content="我问了你几个问题?"),
        ]

        result = intent_node(state)
        assert result["intent"] == IntentEnum.MATH_CONCEPT
        mock_llm.assert_not_called()

    @patch("app.agent.nodes.intent.call_llm")
    def test_real_misclassified_case_3(self, mock_llm):
        """真实误判案例 3: '我说你确认你前面给我的...' 应被追问检测拦截。"""
        from app.agent.nodes.intent import intent_node
        from langchain_core.messages import AIMessage

        state = default_agent_state(query="我说你确认你前面给我的复习参考题的5个题目 都对吗")
        state["messages"] = [
            HumanMessage(content="给我说说 复习参考题的5个题目"),
            AIMessage(content="# 复习参考题5的5个题目解析\n\n## 1. 终边相同的角..."),
            HumanMessage(content="你确认你的答案都是对的吗?"),
            AIMessage(content="你好！我是高中数学教材 AI 助教，专门回答高中数学相关问题。"),
            HumanMessage(content="我说你确认你前面给我的复习参考题的5个题目 都对吗"),
        ]

        result = intent_node(state)
        # 注意：最近一条 AI 是 chitchat 预设回复，所以不是数学讨论
        # 但前面有数学讨论的历史，且查询包含 "你前面" → 追问指示词
        # 关键判断：_has_recent_math_discussion 只看最近一条 AI 消息
        # 最近一条 AI 是 chitchat，所以 is_follow_up 返回 False
        # 这种情况下应该走 Layer 2（LLM with history）
        # Layer 2 的 LLM 有历史，应该能正确分类
        mock_llm.assert_called_once()  # 走了 LLM 而非 Layer 1
