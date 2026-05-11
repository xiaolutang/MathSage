"""
formula_detect 模块单元测试。

验证 is_formula_heavy_page() 函数对文本页和公式密集页的判定。
"""

import pytest

from app.rag.parsers.formula_detect import is_formula_heavy_page, FORMULA_SYMBOLS


class TestIsFormulaHeavyPageReturns:
    """验证 is_formula_heavy_page() 返回值类型和基本行为。"""

    def test_returns_bool(self):
        """is_formula_heavy_page 应始终返回 bool。"""
        result = is_formula_heavy_page("hello")
        assert isinstance(result, bool)

    def test_empty_string_returns_false(self):
        """空字符串（无字符可统计）应返回 False。"""
        assert is_formula_heavy_page("") is False

    def test_whitespace_only_returns_false(self):
        """仅含空白的字符串应返回 False（排除空白后无字符）。"""
        assert is_formula_heavy_page("   \n\t  ") is False


class TestTextPageDetection:
    """验证普通文本页应被判定为非公式密集页。"""

    def test_plain_english_text(self):
        """纯英文文本应被判定为非公式密集页。"""
        text = "This is a normal paragraph of English text with no mathematical symbols."
        assert is_formula_heavy_page(text) is False

    def test_plain_chinese_text(self):
        """纯中文文本应被判定为非公式密集页。"""
        text = "这是一段正常的中文文本，不包含任何数学公式符号。"
        assert is_formula_heavy_page(text) is False

    def test_mixed_chinese_english(self):
        """中英混合文本应被判定为非公式密集页。"""
        text = "本章介绍基本概念，the key point is understanding the framework."
        assert is_formula_heavy_page(text) is False

    def test_text_with_common_punctuation(self):
        """包含常见标点的文本应被判定为非公式密集页。"""
        text = "Hello, world! How are you? Fine, thanks. And you?"
        assert is_formula_heavy_page(text) is False

    def test_numbers_without_formula_symbols(self):
        """仅含数字和普通文本应被判定为非公式密集页。"""
        text = "The population is about 7.8 billion, with 2.5 in China."
        assert is_formula_heavy_page(text) is False

    def test_single_formula_symbol_below_threshold(self):
        """包含少量公式符号但低于阈值的文本应判定为非公式密集页。"""
        # 只有一个 = 号，在 100 个字符中占比远低于 15%
        text = "In this section we define equality as x = y where x and y are variables."
        assert is_formula_heavy_page(text) is False


class TestFormulaHeavyPageDetection:
    """验证包含大量数学符号的页面应被判定为公式密集页。"""

    def test_pure_formula_symbols(self):
        """纯公式符号应被判定为公式密集页。"""
        text = "∫∑∏√∈⊆⊂∪∩∀∃→←⇒≤≥≠≈∞"
        assert is_formula_heavy_page(text) is True

    def test_math_expression(self):
        """数学表达式应被判定为公式密集页。"""
        # 大量包含 + - = 等公式符号
        text = "f(x) = ∫₀^∞ e^(-x²) dx = √π/2, where x ∈ ℝ"
        assert is_formula_heavy_page(text) is True

    def test_calculus_notation(self):
        """微积分符号密集的文本应判定为公式密集页。"""
        text = "∫∫∫∑∑∏∏√√αβγδελμσφψω∈⊆⊂∪∩∀∃→←⇒≤≥≠≈∞±"
        assert is_formula_heavy_page(text) is True

    def test_formula_with_greek_letters(self):
        """希腊字母密集的文本应判定为公式密集页。"""
        text = "α + β = γ, δ × ε = λ, μ ÷ σ = φ, ψ + ω = θ"
        assert is_formula_heavy_page(text) is True

    def test_set_theory_notation(self):
        """集合论符号密集的文本应判定为公式密集页。"""
        text = "A ∈ B ⊆ C ⊂ D, E ∪ F ∩ G, ∀x ∃y → z"
        assert is_formula_heavy_page(text) is True


class TestThresholdConfigurable:
    """验证阈值可配置。"""

    def test_high_threshold_overrides_formula(self):
        """使用高阈值 (0.5) 使含公式符号的文本不被判定为公式密集页。"""
        # "x = 1" 排除空白后 "x=1" = 3字符, "=" 是公式符号, 占比 1/3 ≈ 33%
        # threshold=0.5 -> 33% < 50% -> False
        text = "x = 1"
        assert is_formula_heavy_page(text, threshold=0.5) is False

    def test_high_vs_low_threshold(self):
        """验证不同阈值对同一文本的判定差异。"""
        text = "x + y = z"
        # 排除空白后 "x+y=z" = 5字符, + = 是公式符号, 占比 2/5 = 40%
        # 阈值 0.5 时 40% < 50% -> False
        assert is_formula_heavy_page(text, threshold=0.5) is False
        # 阈值 0.3 时 40% > 30% -> True
        assert is_formula_heavy_page(text, threshold=0.3) is True

    def test_threshold_boundary(self):
        """验证阈值边界行为（严格大于才判定为 True）。"""
        # "a+b=cdefg" -> 9字符, + = 是公式符号 -> 2/9 ≈ 22.2%
        text = "a+b=cdefg"
        # threshold=0.22 -> 22.2% > 22% -> True
        assert is_formula_heavy_page(text, threshold=0.22) is True
        # threshold=0.23 -> 22.2% < 23% -> False
        assert is_formula_heavy_page(text, threshold=0.23) is False

    def test_default_threshold_is_015(self):
        """验证默认阈值为 0.15。"""
        # 构造恰好 15% 的场景：100 个非空白字符中有 15 个公式符号
        # 85 个 a + 15 个 = -> 100字符，15个公式符号 -> 15%
        text = "a" * 85 + "=" * 15
        # 15% 刚好等于阈值 0.15，严格大于才算
        assert is_formula_heavy_page(text) is False
        # 16 个公式符号 -> 16% > 15% -> True
        text_16 = "a" * 84 + "=" * 16
        assert is_formula_heavy_page(text_16) is True


class TestWhitespaceExclusion:
    """验证计算时排除空白字符。"""

    def test_spaces_excluded_from_total(self):
        """空格不应计入总字符数。"""
        # "x = y" 有 3 个非空白字符 "x=y" 中 "=" 占 1/3 ≈ 33%
        text = "x = y"
        assert is_formula_heavy_page(text) is True

    def test_newlines_excluded_from_total(self):
        """换行符不应计入总字符数。"""
        # "x\n=\ny" 去掉空白后 "x=y" -> 1/3 ≈ 33%
        text = "x\n=\ny"
        assert is_formula_heavy_page(text) is True

    def test_tabs_excluded_from_total(self):
        """制表符不应计入总字符数。"""
        text = "x\t=\ty"
        assert is_formula_heavy_page(text) is True


class TestInputTypeValidation:
    """验证函数对非 str 输入的类型检查。"""

    def test_rejects_none(self):
        """is_formula_heavy_page 应拒绝 None 输入并抛出 TypeError。"""
        with pytest.raises(TypeError, match="str"):
            is_formula_heavy_page(None)

    def test_rejects_int(self):
        """is_formula_heavy_page 应拒绝 int 输入并抛出 TypeError。"""
        with pytest.raises(TypeError, match="str"):
            is_formula_heavy_page(123)

    def test_rejects_list(self):
        """is_formula_heavy_page 应拒绝 list 输入并抛出 TypeError。"""
        with pytest.raises(TypeError, match="str"):
            is_formula_heavy_page(["x = y"])

    def test_rejects_bytes(self):
        """is_formula_heavy_page 应拒绝 bytes 输入并抛出 TypeError。"""
        with pytest.raises(TypeError, match="str"):
            is_formula_heavy_page(b"x = y")


class TestRealWorldScenarios:
    """模拟真实场景的判定。"""

    def test_textbook_introduction_page(self):
        """教材引言页（纯文字）应判定为非公式密集页。"""
        text = (
            "本章将介绍微积分的基本概念。微积分是数学分析的基础，"
            "由牛顿和莱布尼茨在十七世纪独立发展而来。"
            "我们将从极限的概念开始，逐步引入导数和积分的定义。"
        )
        assert is_formula_heavy_page(text) is False

    def test_textbook_formula_page(self):
        """教材公式页（大量符号）应判定为公式密集页。"""
        text = (
            "∫₀^∞ f(x)dx = lim(a→∞) ∑(k=1 to n) f(xₖ)Δx  "
            "∀ε > 0, ∃δ > 0: |x-a| < δ ⇒ |f(x)-L| < ε  "
            "α² + β² = γ², λ = μ ± σ, φ ∈ [0, 2π]  "
            "∏(i=1 to n) xᵢ ≤ ∑(i=1 to n) xᵢ²  "
            "A ⊆ B ⊂ C, A ∪ B ∩ C ≈ ∅, ∀x ∃y ≠ ∞"
        )
        assert is_formula_heavy_page(text) is True

    def test_mixed_page_slightly_above_threshold(self):
        """混合页面（公式符号略高于阈值）应判定为公式密集页。"""
        # 精确构造：20个 a + 4个公式符号(+=-) = 24非空白字符, 4/24 ≈ 16.7% > 15%
        text = "a" * 20 + "+=-×"
        assert is_formula_heavy_page(text) is True

    def test_mixed_page_slightly_below_threshold(self):
        """混合页面（公式符号低于阈值）应判定为非公式密集页。"""
        # 大量文本中只有极少量公式符号
        text = (
            "This is a long paragraph of text that discusses various topics "
            "in mathematics education. The main point is that students need "
            "to understand the concepts before applying them. We will cover "
            "several examples in the following sections. Note that x equals "
            "the value we computed earlier."
        )
        assert is_formula_heavy_page(text) is False


class TestFormulaSymbolsContract:
    """验证 FORMULA_SYMBOLS 常量与任务约束完全匹配。"""

    def test_all_required_symbols_present(self):
        """任务约束中的每个公式符号都必须在 FORMULA_SYMBOLS 集合中。"""
        # 任务约束明确指定的符号集
        required_symbols = set("+-=×÷√∫∑∏πθαβγδελμσφψω∈⊆⊂∪∩∀∃→←↔⇒≤≥≠≈∞±∓")
        missing = required_symbols - FORMULA_SYMBOLS
        assert not missing, (
            f"FORMULA_SYMBOLS 缺少以下任务约束要求的符号: {sorted(missing)}"
        )

    def test_each_symbol_individually_detected(self):
        """每个任务约束符号单独出现时都能被识别为公式密集页。"""
        required_symbols = "+-=×÷√∫∑∏πθαβγδελμσφψω∈⊆⊂∪∩∀∃→←↔⇒≤≥≠≈∞±∓"
        for symbol in required_symbols:
            # 单个符号：占比 100%，必定大于任何阈值
            assert is_formula_heavy_page(symbol) is True, (
                f"符号 '{symbol}' (U+{ord(symbol):04X}) 未被识别为公式符号"
            )

    def test_bijection_with_constraint(self):
        """FORMULA_SYMBOLS 集合应与任务约束完全一致（无多余、无遗漏）。"""
        required_symbols = frozenset("+-=×÷√∫∑∏πθαβγδελμσφψω∈⊆⊂∪∩∀∃→←↔⇒≤≥≠≈∞±∓")
        extra = FORMULA_SYMBOLS - required_symbols
        missing = required_symbols - FORMULA_SYMBOLS
        assert not extra and not missing, (
            f"符号集不一致 - 多余: {sorted(extra)}, 缺少: {sorted(missing)}"
        )


class TestThresholdValidation:
    """验证 threshold 参数的类型和取值校验。"""

    def test_rejects_negative_threshold(self):
        """负值 threshold 应抛出 ValueError。"""
        with pytest.raises(ValueError, match=r"\[0\.0.*1\.0\]"):
            is_formula_heavy_page("x = y", threshold=-0.1)

    def test_rejects_threshold_above_one(self):
        """超过 1.0 的 threshold 应抛出 ValueError。"""
        with pytest.raises(ValueError, match=r"\[0\.0.*1\.0\]"):
            is_formula_heavy_page("x = y", threshold=1.5)

    def test_rejects_string_threshold(self):
        """字符串类型的 threshold 应抛出 TypeError。"""
        with pytest.raises(TypeError, match="threshold"):
            is_formula_heavy_page("x = y", threshold="0.15")

    def test_rejects_none_threshold(self):
        """None 类型的 threshold 应抛出 TypeError。"""
        with pytest.raises(TypeError, match="threshold"):
            is_formula_heavy_page("x = y", threshold=None)

    def test_accepts_integer_threshold(self):
        """整数类型的 threshold 应被接受（int 是数值类型）。"""
        # threshold=0 表示任何公式符号都判定为密集页
        assert is_formula_heavy_page("x + y", threshold=0) is True
        # threshold=1 表示比例必须超过 100%，不可能
        assert is_formula_heavy_page("x + y", threshold=1) is False

    def test_accepts_boundary_zero(self):
        """threshold=0.0 应被接受。"""
        assert is_formula_heavy_page("x + y", threshold=0.0) is True

    def test_accepts_boundary_one(self):
        """threshold=1.0 应被接受。"""
        assert is_formula_heavy_page("x + y", threshold=1.0) is False

    def test_rejects_bool_true(self):
        """threshold=True 应被拒绝（bool 不是有效数值阈值）。"""
        with pytest.raises(TypeError, match="threshold"):
            is_formula_heavy_page("x + y", threshold=True)

    def test_rejects_bool_false(self):
        """threshold=False 应被拒绝（bool 不是有效数值阈值）。"""
        with pytest.raises(TypeError, match="threshold"):
            is_formula_heavy_page("x + y", threshold=False)
