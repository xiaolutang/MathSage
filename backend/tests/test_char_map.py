"""
char_map 模块单元测试。

验证 CHAR_MAP 字典覆盖 26 个小写字母 + 3 个大写字母映射，
键为 PyMuPDF 提取中文 PDF 时产生的乱码字符（犭字旁汉字）。
"""

import string
from collections.abc import Mapping

import pytest

from app.rag.parsers.char_map import CHAR_MAP


class TestCharMapStructure:
    """验证 CHAR_MAP 字典的数据结构完整性。"""

    def test_char_map_is_mapping(self):
        """CHAR_MAP 应为 Mapping 类型（支持字典接口）。"""
        assert isinstance(CHAR_MAP, Mapping)

    def test_char_map_is_readonly(self):
        """CHAR_MAP 应为只读映射（MappingProxyType），不允许直接修改。"""
        from types import MappingProxyType
        assert isinstance(CHAR_MAP, MappingProxyType), (
            "CHAR_MAP 应为 MappingProxyType 以确保只读契约"
        )

    def test_char_map_raises_on_write(self):
        """尝试修改 CHAR_MAP 应抛出 TypeError。"""
        with pytest.raises(TypeError):
            CHAR_MAP["test_key"] = "test_value"

    def test_char_map_raises_on_delete(self):
        """尝试删除 CHAR_MAP 条目应抛出 TypeError。"""
        first_key = next(iter(CHAR_MAP))
        with pytest.raises(TypeError):
            del CHAR_MAP[first_key]

    def test_char_map_covers_all_lowercase(self):
        """CHAR_MAP 的值应覆盖全部 26 个小写字母。"""
        values = set(CHAR_MAP.values())
        # 提取所有小写字母值
        lowercase_values = {v for v in values if v in string.ascii_lowercase}
        assert lowercase_values == set(string.ascii_lowercase), (
            f"缺失小写字母: {set(string.ascii_lowercase) - lowercase_values}"
        )

    def test_char_map_has_at_least_29_entries(self):
        """CHAR_MAP 应包含至少 29 个条目（26 小写 + 3 大写）。"""
        assert len(CHAR_MAP) >= 29

    def test_char_map_keys_are_single_chars(self):
        """CHAR_MAP 的每个键应为单个 Unicode 字符。"""
        for key in CHAR_MAP:
            assert isinstance(key, str), f"键 {key!r} 不是字符串"
            assert len(key) == 1, f"键 {key!r} 长度不为 1"

    def test_char_map_values_are_single_ascii_chars(self):
        """CHAR_MAP 的每个值应为单个 ASCII 字母。"""
        for key, val in CHAR_MAP.items():
            assert isinstance(val, str), f"键 {key!r} 的值 {val!r} 不是字符串"
            assert len(val) == 1, f"键 {key!r} 的值 {val!r} 长度不为 1"
            assert val in string.ascii_letters, (
                f"键 {key!r} 的值 {val!r} 不是 ASCII 字母"
            )

    def test_char_map_no_duplicate_values_for_lowercase(self):
        """
        小写映射部分不应有重复值（每个目标字母恰好出现一次）。
        注意：大写字母可能与小写字母有相同的字母但不同大小写，这不视为重复。
        """
        lowercase_entries = {k: v for k, v in CHAR_MAP.items() if v in string.ascii_lowercase}
        values = list(lowercase_entries.values())
        assert len(values) == len(set(values)), (
            f"小写映射存在重复值: {[v for v in values if values.count(v) > 1]}"
        )


class TestCharMapLowercaseEntries:
    """逐一验证每个小写字母的映射条目。"""

    @pytest.fixture
    def reverse_map(self):
        """创建 反向映射：目标字母 -> 源字符。"""
        return {v: k for k, v in CHAR_MAP.items() if v in string.ascii_lowercase}

    @pytest.mark.parametrize("letter", list(string.ascii_lowercase))
    def test_lowercase_letter_has_mapping(self, reverse_map, letter):
        """每个小写字母都应有至少一个乱码字符映射到它。"""
        assert letter in reverse_map, f"字母 '{letter}' 没有对应的乱码字符映射"

    @pytest.mark.parametrize("letter", list(string.ascii_lowercase))
    def test_mapped_char_is_cjk_radical(self, reverse_map, letter):
        """每个映射键应为 CJK 字符（犭字旁范围内的汉字）。"""
        source_char = reverse_map[letter]
        code_point = ord(source_char)
        # 犭字旁汉字通常在 U+72B0-U+72FF 范围内
        assert 0x72B0 <= code_point <= 0x72FF, (
            f"字母 '{letter}' 的映射字符 U+{code_point:04X} ({source_char}) "
            f"不在犭字旁范围 U+72B0-U+72FF 内"
        )


class TestCharMapUppercaseEntries:
    """验证大写字母映射。"""

    def test_has_at_least_3_uppercase(self):
        """CHAR_MAP 应包含至少 3 个大写字母映射。"""
        uppercase_entries = {k: v for k, v in CHAR_MAP.items() if v in string.ascii_uppercase}
        assert len(uppercase_entries) >= 3, (
            f"大写字母映射不足 3 个，当前只有 {len(uppercase_entries)} 个"
        )

    def test_uppercase_values_are_valid(self):
        """大写映射的值应为 A-Z 范围内的字符。"""
        uppercase_values = {v for v in CHAR_MAP.values() if v in string.ascii_uppercase}
        for val in uppercase_values:
            assert val in string.ascii_uppercase


class TestCharMapSpecificMappings:
    """验证任务描述中提及的具体映射条目。"""

    SPECIFIC_MAPPINGS = {
        '狀': 'n',
        '犿': 'm',
        '犽': 'k',
        '犲': 'b',
        '狅': 'o',
        '狇': 'g',
        '狆': 'f',
        '狋': 'e',
        '狌': 'i',
        '犱': 'd',
        '犳': 'c',
        '狖': 'y',
        '犵': 'h',
        '狔': 'j',
        '狘': 'x',
        '犾': 'l',
        '狏': 'v',
        '狈': 'r',
        '狉': 'p',
        '狒': 'q',
        '狓': 's',
        '狕': 'z',
        '狐': 'a',
        '狚': 'u',
        '狛': 'w',
        # 关键映射：狑 -> t（原始数据中标注为 d，经分析修正为 t）
        '狑': 't',
        # 大写映射（3 个）
        '獢': 'A',
        '獱': 'B',
        '獣': 'C',
    }

    @pytest.mark.parametrize("source,target", list(SPECIFIC_MAPPINGS.items()))
    def test_specific_mapping(self, source, target):
        """验证任务描述中每个已知映射。"""
        assert source in CHAR_MAP, f"缺少映射字符 '{source}' (U+{ord(source):04X})"
        assert CHAR_MAP[source] == target, (
            f"字符 '{source}' (U+{ord(source):04X}) 应映射到 '{target}'，"
            f"实际映射到 '{CHAR_MAP[source]}'"
        )
