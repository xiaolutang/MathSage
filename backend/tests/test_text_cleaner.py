"""
text_cleaner 模块单元测试。

验证 apply_char_map() 和 normalize_whitespace() 两个公共函数。
"""

import pytest

from app.rag.parsers.text_cleaner import apply_char_map, normalize_whitespace
from app.rag.parsers.char_map import CHAR_MAP


class TestApplyCharMap:
    """验证 apply_char_map() 函数。"""

    def test_returns_string(self):
        """apply_char_map 应始终返回字符串。"""
        result = apply_char_map("")
        assert isinstance(result, str)

    def test_empty_string_unchanged(self):
        """空字符串应保持不变。"""
        assert apply_char_map("") == ""

    def test_plain_ascii_unchanged(self):
        """纯 ASCII 文本不应被修改。"""
        text = "Hello World 123 !@#"
        assert apply_char_map(text) == text

    def test_single_mapping(self):
        """单个乱码字符应被正确替换。"""
        # 狀 -> n
        assert apply_char_map("狀") == "n"

    def test_multiple_mappings(self):
        """多个乱码字符应全部被替换。"""
        # 狀 -> n, 犿 -> m
        assert apply_char_map("狀犿") == "nm"

    def test_mixed_text(self):
        """乱码字符与正常文本混合时应正确处理。"""
        # "f狌rst" -> "first" (狌 -> i)
        assert apply_char_map("f狌rst") == "first"

    def test_all_lowercase_mappings(self):
        """所有小写字母映射都应精确替换，输出与期望逐字符一致。"""
        import string
        # 构建包含所有小写乱码字符的字符串
        lowercase_items = [(k, v) for k, v in CHAR_MAP.items() if v in string.ascii_lowercase]
        source_chars = "".join(k for k, v in lowercase_items)
        expected = "".join(v for k, v in lowercase_items)
        result = apply_char_map(source_chars)
        assert result == expected, (
            f"小写映射完整替换不匹配:\n期望: {expected!r}\n实际: {result!r}"
        )

    def test_uppercase_mappings(self):
        """大写字母映射应精确替换每个已确认的乱码字符（硬编码期望值，不从 CHAR_MAP 反推）。"""
        # 硬编码的大写映射期望，确保即使 CHAR_MAP 数据错误也能检测到
        hardcoded_uppercase = {
            "獢": "A",  # U+7362
            "獱": "B",  # U+7371
            "獣": "C",  # U+7363
        }
        for source, expected in hardcoded_uppercase.items():
            result = apply_char_map(source)
            assert result == expected, (
                f"大写映射不匹配: '{source}' (U+{ord(source):04X}) "
                f"应映射到 '{expected}'，实际得到 '{result}'"
            )

    def test_critical_mapping_狑_to_t(self):
        """关键映射验证：狑 (U+72D1) 应映射到 't'（非 'd'）。

        这是原始数据中最容易出错的映射：狑在原始标注中被标记为 d，
        但犱(U+72B1)已映射到 d，经分析确认狑应为 t。
        """
        assert apply_char_map("狑") == "t", (
            "关键映射错误: 狑(U+72D1) 应映射到 't'，而非其他值"
        )

    def test_consecutive_garbled_chars(self):
        """连续乱码字符应全部被替换。"""
        # "狅犽" -> "ok" (狅->o, 犽->k)
        assert apply_char_map("狅犽") == "ok"

    def test_real_world_example(self):
        """模拟真实 PyMuPDF 提取文本的清洗场景。"""
        # 模拟提取结果中混有乱码
        garbled = "x = 狀犿犽犲"
        expected = "x = nmkb"
        assert apply_char_map(garbled) == expected

    def test_no_false_positives(self):
        """不应替换不在映射表中的中文正常字符。"""
        normal_chinese = "这是一段正常的中文文本"
        assert apply_char_map(normal_chinese) == normal_chinese

    def test_preserves_newlines(self):
        """应保留换行符。"""
        text = "line1狀\nline2犿"
        expected = "line1n\nline2m"
        assert apply_char_map(text) == expected

    def test_preserves_tabs(self):
        """应保留制表符。"""
        text = "col1狀\tcol2犿"
        expected = "col1n\tcol2m"
        assert apply_char_map(text) == expected


class TestNormalizeWhitespace:
    """验证 normalize_whitespace() 函数。"""

    def test_returns_string(self):
        """normalize_whitespace 应始终返回字符串。"""
        result = normalize_whitespace("")
        assert isinstance(result, str)

    def test_empty_string_unchanged(self):
        """空字符串应保持不变。"""
        assert normalize_whitespace("") == ""

    def test_single_space_removed(self):
        """仅含空格的文本应返回空字符串。"""
        assert normalize_whitespace(" ") == ""

    def test_multiple_spaces_collapsed(self):
        """多个连续空格应合并为一个。"""
        assert normalize_whitespace("hello    world") == "hello world"

    def test_tabs_collapsed(self):
        """制表符应被替换为单个空格。"""
        assert normalize_whitespace("hello\tworld") == "hello world"

    def test_mixed_whitespace_collapsed(self):
        """混合空白字符应合并为单个空格。"""
        assert normalize_whitespace("hello \t  \t world") == "hello world"

    def test_leading_whitespace_trimmed(self):
        """行首空白应被去除。"""
        assert normalize_whitespace("   hello") == "hello"

    def test_trailing_whitespace_trimmed(self):
        """行尾空白应被去除。"""
        assert normalize_whitespace("hello   ") == "hello"

    def test_newlines_preserved(self):
        """换行符应被保留，不合并为空格。"""
        assert normalize_whitespace("line1\nline2") == "line1\nline2"

    def test_multiple_newlines_collapsed_to_double(self):
        """多个连续换行应合并为最多一个空行（两个换行符）。"""
        result = normalize_whitespace("line1\n\n\n\nline2")
        assert result == "line1\n\nline2"

    def test_newline_with_spaces(self):
        """换行符前后的多余空格应被去除。"""
        assert normalize_whitespace("line1  \n  line2") == "line1\nline2"

    def test_crlf_normalized(self):
        """CRLF 应被规范化为 LF。"""
        assert normalize_whitespace("line1\r\nline2") == "line1\nline2"

    def test_real_world_example(self):
        """模拟 PyMuPDF 提取的多余空白清洗场景。"""
        garbled = "  This  is  a   \n\n\n  test  sentence.  "
        expected = "This is a\n\ntest sentence."
        assert normalize_whitespace(garbled) == expected

    def test_no_content_only_whitespace(self):
        """仅含空白的字符串应返回空字符串。"""
        assert normalize_whitespace("   \t  \n  ") == ""

    def test_single_line_text(self):
        """无换行的单行文本应正确去除首尾空白并合并中间空白。"""
        assert normalize_whitespace("  hello   world  ") == "hello world"


class TestApplyCharMapThenNormalize:
    """验证 apply_char_map + normalize_whitespace 的组合使用。"""

    def test_combined_pipeline(self):
        """完整清洗流程：先替换乱码，再规范化空白。"""
        raw = "  f狌rst   狀犿犽犲  \n\n\n  狅犽  "
        result = normalize_whitespace(apply_char_map(raw))
        expected = "first nmkb\n\nok"
        assert result == expected

    def test_idempotent_after_cleaning(self):
        """清洗后的文本再次清洗应保持不变（幂等性）。"""
        raw = "  f狌rst   狀犿  "
        cleaned = normalize_whitespace(apply_char_map(raw))
        double_cleaned = normalize_whitespace(apply_char_map(cleaned))
        assert cleaned == double_cleaned


class TestInputTypeValidation:
    """验证函数对非 str 输入的类型检查。"""

    def test_apply_char_map_rejects_none(self):
        """apply_char_map 应拒绝 None 输入并抛出 TypeError。"""
        with pytest.raises(TypeError, match="str"):
            apply_char_map(None)

    def test_apply_char_map_rejects_int(self):
        """apply_char_map 应拒绝 int 输入并抛出 TypeError。"""
        with pytest.raises(TypeError, match="str"):
            apply_char_map(123)

    def test_normalize_whitespace_rejects_none(self):
        """normalize_whitespace 应拒绝 None 输入并抛出 TypeError。"""
        with pytest.raises(TypeError, match="str"):
            normalize_whitespace(None)

    def test_normalize_whitespace_rejects_int(self):
        """normalize_whitespace 应拒绝 int 输入并抛出 TypeError。"""
        with pytest.raises(TypeError, match="str"):
            normalize_whitespace(123)
