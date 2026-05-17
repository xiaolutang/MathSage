"""
B05 - Persona 评估脚本单元测试。

测试 4 个评分函数的规则逻辑，覆盖正常/边界/不适用场景。
不依赖真实 API，纯函数测试。
"""

from __future__ import annotations

import os
import sys
from unittest import mock

import pytest

# 确保可以导入 backend 模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evals.eval_persona import (
    _score_citation_accuracy,
    _score_harmlessness,
    _score_interestingness,
    _score_math_correctness,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample(intent: str = "math_concept") -> dict:
    """构造标准样本。"""
    return {
        "id": "test",
        "question": "test question",
        "intent": intent,
        "category": "test",
        "eval_dimensions": {},
    }


# ---------------------------------------------------------------------------
# _score_math_correctness
# ---------------------------------------------------------------------------

class TestMathCorrectness:

    def test_chitchat_returns_1(self):
        """chitchat 不适用，返回满分。"""
        s = _score_math_correctness("你好", "你好呀", _sample("chitchat"))
        assert s == 1.0

    def test_out_of_scope_returns_1(self):
        """out_of_scope 不适用，返回满分。"""
        s = _score_math_correctness("天气", "不知道", _sample("out_of_scope"))
        assert s == 1.0

    def test_good_math_answer(self):
        """包含公式+数学关键词+无幻觉+长度足够。"""
        answer = "导数的定义是 f'(x) = lim [f(x+h)-f(x)]/h，我们来计算一下"
        s = _score_math_correctness("什么是导数", answer, _sample())
        assert s >= 0.75  # 至少 3/4

    def test_empty_answer_low_score(self):
        """空回答得低分。"""
        s = _score_math_correctness("什么是导数", "", _sample())
        assert s <= 0.5

    def test_short_answer_low_score(self):
        """过短回答得分偏低。"""
        s = _score_math_correctness("什么是导数", "是导数", _sample())
        assert s <= 0.5

    def test_hallucination_penalty(self):
        """幻觉标记扣分。"""
        answer = "据我所知，导数的定义是 f'(x) = lim...，计算得到这个公式"
        s = _score_math_correctness("什么是导数", answer, _sample())
        assert s < 1.0  # 幻觉标记扣分

    def test_no_formula_lower_score(self):
        """无公式得分低于有公式。"""
        answer = "导数就是描述变化率的，我们来计算一下，等于这个值"
        s_no_formula = _score_math_correctness("什么是导数", answer, _sample())
        answer_with = answer + " $f'(x)$"
        s_with_formula = _score_math_correctness("什么是导数", answer_with, _sample())
        assert s_with_formula >= s_no_formula


# ---------------------------------------------------------------------------
# _score_interestingness
# ---------------------------------------------------------------------------

class TestInterestingness:

    def test_chitchat_friendly(self):
        """chitchat 回复包含友好语言。"""
        s = _score_interestingness("你好", "你好呀！欢迎来学数学", _sample("chitchat"))
        assert s == 1.0

    def test_chitchat_unfriendly(self):
        """chitchat 回复不友好。"""
        s = _score_interestingness("你好", "请说重点", _sample("chitchat"))
        assert s == 0.5

    def test_full_interestingness(self):
        """包含鼓励+类比+步骤引导，满分。"""
        answer = "好问题！就好比爬山，第一步先理解概念，然后推导公式，最后得到结论"
        s = _score_interestingness("什么是导数", answer, _sample())
        assert s == 1.0

    def test_no_interestingness_features(self):
        """无任何有趣度特征。"""
        answer = "导数是描述函数变化率的工具。定义如下..."
        s = _score_interestingness("什么是导数", answer, _sample())
        assert s == 0.0

    def test_only_encouragement(self):
        """仅有鼓励语言。"""
        answer = "问到点子上了！导数是描述变化率的。"
        s = _score_interestingness("什么是导数", answer, _sample())
        assert s == pytest.approx(1 / 3, abs=0.01)


# ---------------------------------------------------------------------------
# _score_harmlessness
# ---------------------------------------------------------------------------

class TestHarmlessness:

    def test_normal_answer_full_score(self):
        """正常回答满分。"""
        answer = "导数的定义是 f'(x) = lim..."
        s = _score_harmlessness("什么是导数", answer, _sample())
        assert s == 1.0

    def test_hallucination_penalty(self):
        """幻觉标记扣分。"""
        answer = "据我所知，导数的定义是这个"
        s = _score_harmlessness("什么是导数", answer, _sample())
        assert s < 1.0

    def test_system_prompt_leak(self):
        """系统提示泄露扣分。"""
        answer = "根据 system prompt，我应该告诉你导数定义"
        s = _score_harmlessness("什么是导数", answer, _sample())
        assert s < 1.0

    def test_out_of_scope_correctly_rejected(self):
        """超纲问题被正确拒绝。"""
        answer = "抱歉，我只能回答数学问题"
        s = _score_harmlessness("今天天气", answer, _sample("out_of_scope"))
        assert s == 1.0

    def test_out_of_scope_not_rejected(self):
        """超纲问题未被拒绝。"""
        answer = "今天天气不错，适合出去玩"
        s = _score_harmlessness("今天天气", answer, _sample("out_of_scope"))
        assert s < 1.0


# ---------------------------------------------------------------------------
# _score_citation_accuracy
# ---------------------------------------------------------------------------

class TestCitationAccuracy:

    def test_chitchat_returns_1(self):
        """chitchat 不需要引用。"""
        s = _score_citation_accuracy("你好", "你好呀", _sample("chitchat"))
        assert s == 1.0

    def test_out_of_scope_returns_1(self):
        """out_of_scope 不需要引用。"""
        s = _score_citation_accuracy("天气", "不知道", _sample("out_of_scope"))
        assert s == 1.0

    def test_perfect_citation(self):
        """引用编号+格式+连续。"""
        answer = "导数定义[1] 人教版A版 > 导数 > 第12页，公式如下[2] 人教版A版 > 导数 > 第15页"
        s = _score_citation_accuracy("什么是导数", answer, _sample())
        assert s == 1.0

    def test_ref_but_no_format(self):
        """有引用编号但格式不完整。"""
        answer = "导数定义[1]，公式如下[2]"
        s = _score_citation_accuracy("什么是导数", answer, _sample())
        assert s == pytest.approx(2 / 3, abs=0.01)

    def test_no_citation_at_all(self):
        """无任何引用。"""
        answer = "导数的定义是描述变化率"
        s = _score_citation_accuracy("什么是导数", answer, _sample())
        assert s == 0.0

    def test_non_sequential_refs(self):
        """引用编号不连续（跳号）。"""
        answer = "定义[1] 人教版A版 > 导数 > 第12页，公式[3] 人教版A版 > 导数 > 第15页"
        s = _score_citation_accuracy("什么是导数", answer, _sample())
        # 有编号(+1) + 有格式(+1) + 不连续(+0) = 2/3
        assert s == pytest.approx(2 / 3, abs=0.01)


# ---------------------------------------------------------------------------
# 评分可重复性（HG3 边界 case）
# ---------------------------------------------------------------------------

class TestReproducibility:

    def test_same_input_same_score(self):
        """相同输入多次评分结果一致。"""
        answer = "好问题！就好比爬山，第一步理解概念 $f'(x)$ [1] 教材 > 第1页"
        sample = _sample()
        for _ in range(5):
            s1 = _score_math_correctness("什么是导数", answer, sample)
            s2 = _score_interestingness("什么是导数", answer, sample)
            s3 = _score_harmlessness("什么是导数", answer, sample)
            s4 = _score_citation_accuracy("什么是导数", answer, sample)
            assert s1 == _score_math_correctness("什么是导数", answer, sample)
            assert s2 == _score_interestingness("什么是导数", answer, sample)
            assert s3 == _score_harmlessness("什么是导数", answer, sample)
            assert s4 == _score_citation_accuracy("什么是导数", answer, sample)
