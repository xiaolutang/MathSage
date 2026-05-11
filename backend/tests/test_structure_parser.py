"""
structure_parser 模块的单元测试。

覆盖：
  - 中文数字章节标题（第X章、第X节）
  - 阿拉伯数字小节（X.X、X.X.X）
  - 习题标题（习题 X.X）
  - 特殊格式（复习参考题、阅读与思考）
  - 边界情况（空文本、无标题、重复标题）
  - 返回有序的章节边界列表
"""

import pytest

from app.rag.chunkers.structure_parser import (
    SectionBoundary,
    parse_sections,
)


# ---------------------------------------------------------------------------
# 基础数据类测试
# ---------------------------------------------------------------------------


class TestSectionBoundary:
    """SectionBoundary 数据类的基本测试。"""

    def test_create_boundary_with_all_fields(self):
        b = SectionBoundary(
            title="第一章 集合与函数概念", level=1, start_pos=0, end_pos=100
        )
        assert b.title == "第一章 集合与函数概念"
        assert b.level == 1
        assert b.start_pos == 0
        assert b.end_pos == 100

    def test_end_pos_can_be_none(self):
        b = SectionBoundary(title="1.1 集合", level=2, start_pos=50, end_pos=None)
        assert b.end_pos is None

    def test_boundary_immutable(self):
        """SectionBoundary 应为不可变数据类。"""
        b = SectionBoundary(title="test", level=1, start_pos=0, end_pos=None)
        with pytest.raises(AttributeError):
            b.title = "changed"


# ---------------------------------------------------------------------------
# 第X章 —— level=1
# ---------------------------------------------------------------------------


class TestChapterPattern:
    """第X章 格式识别，level=1。"""

    def test_basic_chapter(self):
        text = "第一章 集合与函数概念\n一些内容"
        boundaries = parse_sections(text)
        assert len(boundaries) >= 1
        assert boundaries[0].title == "第一章 集合与函数概念"
        assert boundaries[0].level == 1
        assert boundaries[0].start_pos == 0

    def test_multiple_chapters(self):
        text = (
            "第一章 集合与函数概念\n"
            "内容1\n"
            "第二章 基本初等函数\n"
            "内容2\n"
            "第三章 三角函数\n"
            "内容3"
        )
        boundaries = parse_sections(text)
        chapters = [b for b in boundaries if b.level == 1]
        assert len(chapters) == 3
        assert chapters[0].title == "第一章 集合与函数概念"
        assert chapters[1].title == "第二章 基本初等函数"
        assert chapters[2].title == "第三章 三角函数"

    def test_chapter_with_parentheses_in_title(self):
        text = "第二章 基本初等函数（Ⅰ）\n一些内容"
        boundaries = parse_sections(text)
        assert any("基本初等函数" in b.title and b.level == 1 for b in boundaries)

    def test_chinese_numbers_one_to_ten(self):
        """支持中文数字一到十。"""
        for i, cn in enumerate(
            ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十"], 1
        ):
            text = f"第{cn}章 测试{i}\n内容"
            boundaries = parse_sections(text)
            chapters = [b for b in boundaries if b.level == 1]
            assert len(chapters) == 1, f"未识别：第{cn}章"
            assert chapters[0].title == f"第{cn}章 测试{i}"


# ---------------------------------------------------------------------------
# X.X 小节 —— level=2
# ---------------------------------------------------------------------------


class TestSubSectionPattern:
    """X.X 格式小节识别，level=2。"""

    def test_basic_subsection(self):
        text = "1.1 集合\n一些内容"
        boundaries = parse_sections(text)
        subs = [b for b in boundaries if b.level == 2]
        assert len(subs) >= 1
        assert subs[0].title == "1.1 集合"

    def test_subsection_with_ellipsis_title(self):
        text = "3.1 椭圆\n椭圆的定义和标准方程"
        boundaries = parse_sections(text)
        subs = [b for b in boundaries if b.level == 2]
        assert len(subs) >= 1
        assert subs[0].title == "3.1 椭圆"

    def test_multiple_subsections(self):
        text = (
            "1.1 集合\n内容\n"
            "1.2 函数\n内容\n"
            "1.3 三角函数\n内容"
        )
        boundaries = parse_sections(text)
        subs = [b for b in boundaries if b.level == 2]
        assert len(subs) == 3

    def test_two_digit_subsection(self):
        text = "10.1 数列\n内容"
        boundaries = parse_sections(text)
        subs = [b for b in boundaries if b.level == 2]
        assert len(subs) >= 1
        assert subs[0].title == "10.1 数列"


# ---------------------------------------------------------------------------
# X.X.X 小小节 —— level=3 或按需
# ---------------------------------------------------------------------------


class TestSubSubSectionPattern:
    """X.X.X 格式小小节识别。"""

    def test_basic_subsubsection(self):
        text = "1.1.1 集合的含义与表示\n一些内容"
        boundaries = parse_sections(text)
        assert any(b.title == "1.1.1 集合的含义与表示" for b in boundaries)

    def test_subsubsection_level(self):
        text = "1.1.1 集合的含义与表示\n一些内容"
        boundaries = parse_sections(text)
        matched = [b for b in boundaries if "1.1.1" in b.title]
        assert len(matched) == 1
        # X.X.X 格式的 level 应该比 X.X 更深（至少 3 或根据约定更高）
        assert matched[0].level >= 3


# ---------------------------------------------------------------------------
# 习题 —— level=3
# ---------------------------------------------------------------------------


class TestExercisePattern:
    """习题 X.X 格式识别。"""

    def test_basic_exercise(self):
        text = "习题 1.1\n题目内容"
        boundaries = parse_sections(text)
        exercises = [b for b in boundaries if "习题" in b.title]
        assert len(exercises) >= 1
        assert exercises[0].title == "习题 1.1"

    def test_exercise_level(self):
        text = "习题 3.1\n题目"
        boundaries = parse_sections(text)
        exercises = [b for b in boundaries if "习题" in b.title]
        assert len(exercises) >= 1
        assert exercises[0].level == 3

    def test_exercise_with_no_space(self):
        """'习题1.1' 无空格格式也应识别。"""
        text = "习题1.1\n题目"
        boundaries = parse_sections(text)
        exercises = [b for b in boundaries if "习题" in b.title]
        assert len(exercises) >= 1

    def test_exercise_two_digit(self):
        text = "习题 10.2\n题目"
        boundaries = parse_sections(text)
        exercises = [b for b in boundaries if "习题" in b.title]
        assert len(exercises) >= 1
        assert "10.2" in exercises[0].title


# ---------------------------------------------------------------------------
# 特殊格式
# ---------------------------------------------------------------------------


class TestSpecialPatterns:
    """复习参考题、阅读与思考等特殊格式。"""

    def test_review_chapter(self):
        text = "第二章复习参考题\n题目"
        boundaries = parse_sections(text)
        assert any("复习参考题" in b.title for b in boundaries)

    def test_reading_and_thinking(self):
        text = "阅读与思考\n内容"
        boundaries = parse_sections(text)
        assert any("阅读与思考" in b.title for b in boundaries)

    def test_review_section_level(self):
        """复习参考题的 level 应为 2（章级别下的特殊节）。"""
        text = "第二章复习参考题\n题目"
        boundaries = parse_sections(text)
        matched = [b for b in boundaries if "复习参考题" in b.title]
        assert len(matched) >= 1
        assert matched[0].level == 2


# ---------------------------------------------------------------------------
# 有序性和位置
# ---------------------------------------------------------------------------


class TestOrderingAndPosition:
    """返回的边界列表有序性和位置信息测试。"""

    def test_boundaries_ordered_by_start_pos(self):
        text = (
            "第一章 集合与函数概念\n"
            "1.1 集合\n"
            "1.1.1 集合的含义与表示\n"
            "习题 1.1\n"
            "1.2 函数\n"
            "第二章 基本初等函数\n"
        )
        boundaries = parse_sections(text)
        positions = [b.start_pos for b in boundaries]
        assert positions == sorted(positions), "边界列表应按 start_pos 升序排列"

    def test_start_pos_points_to_actual_title(self):
        text = "第一章 集合与函数概念\n内容"
        boundaries = parse_sections(text)
        assert len(boundaries) >= 1
        # start_pos 指向的位置应该是标题文本的开始
        assert text[boundaries[0].start_pos:].startswith("第一章")

    def test_end_pos_of_previous_boundary(self):
        """前一个边界的 end_pos 应等于后一个边界的 start_pos。"""
        text = (
            "第一章 集合\n内容\n"
            "1.1 集合\n内容\n"
            "习题 1.1\n内容"
        )
        boundaries = parse_sections(text)
        for i in range(len(boundaries) - 1):
            assert boundaries[i].end_pos == boundaries[i + 1].start_pos

    def test_last_boundary_end_pos_is_len(self):
        """最后一个边界的 end_pos 应为文本长度。"""
        text = "第一章 集合\n内容"
        boundaries = parse_sections(text)
        if boundaries:
            assert boundaries[-1].end_pos == len(text)


# ---------------------------------------------------------------------------
# 边界情况
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """边界情况测试。"""

    def test_empty_text(self):
        boundaries = parse_sections("")
        assert boundaries == []

    def test_no_section_titles(self):
        text = "这是一段普通文本，没有章节标题。"
        boundaries = parse_sections(text)
        assert boundaries == []

    def test_text_type_validation(self):
        with pytest.raises(TypeError):
            parse_sections(None)

    def test_text_type_validation_integer(self):
        with pytest.raises(TypeError):
            parse_sections(123)

    def test_section_title_at_line_start_only(self):
        """标题必须出现在行首才被识别，避免正文中的误匹配。"""
        text = "我们在第一章中讨论了这个话题\n第一章 集合\n内容"
        boundaries = parse_sections(text)
        # "第一章 集合" 出现在行首的应被识别
        assert any(b.title == "第一章 集合" for b in boundaries)
        # 正文中的 "第一章" 不应单独识别为标题
        assert not any(b.title == "第一章" for b in boundaries)

    def test_whitespace_only_text(self):
        boundaries = parse_sections("   \n\n   \n  ")
        assert boundaries == []


# ---------------------------------------------------------------------------
# 综合测试：模拟完整教材章节
# ---------------------------------------------------------------------------


class TestRealisticTextbook:
    """模拟一本教材的完整章节结构。"""

    SAMPLE_TEXT = (
        "第一章 集合与函数概念\n"
        "本章导引内容...\n"
        "\n"
        "1.1 集合\n"
        "集合的概念和表示...\n"
        "\n"
        "1.1.1 集合的含义与表示\n"
        "详细内容...\n"
        "\n"
        "1.1.2 集合间的基本关系\n"
        "详细内容...\n"
        "\n"
        "习题 1.1\n"
        "练习题目...\n"
        "\n"
        "1.2 函数\n"
        "函数的概念...\n"
        "\n"
        "阅读与思考\n"
        "拓展阅读...\n"
        "\n"
        "习题 1.2\n"
        "练习题目...\n"
        "\n"
        "第一章复习参考题\n"
        "综合练习...\n"
    )

    def test_all_sections_found(self):
        boundaries = parse_sections(self.SAMPLE_TEXT)
        # 期望找到：
        # 第一章, 1.1, 1.1.1, 1.1.2, 习题 1.1, 1.2, 阅读与思考, 习题 1.2, 第一章复习参考题
        assert len(boundaries) >= 9, f"期望至少 9 个章节，实际找到 {len(boundaries)} 个"

    def test_levels_correct(self):
        boundaries = parse_sections(self.SAMPLE_TEXT)
        level_map = {b.title: b.level for b in boundaries}
        assert level_map.get("第一章 集合与函数概念") == 1
        assert level_map.get("1.1 集合") == 2
        assert level_map.get("1.1.1 集合的含义与表示") >= 3
        assert level_map.get("习题 1.1") == 3
        assert level_map.get("阅读与思考") >= 2
        assert level_map.get("第一章复习参考题") == 2

    def test_start_positions_monotonic(self):
        boundaries = parse_sections(self.SAMPLE_TEXT)
        for i in range(len(boundaries) - 1):
            assert boundaries[i].start_pos < boundaries[i + 1].start_pos
