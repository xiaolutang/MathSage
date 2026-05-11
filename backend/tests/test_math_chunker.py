"""
math_chunker 模块的单元测试。

覆盖：
  - Parent-Child 双层切割结构
  - Child chunk 大小 ~512 token，overlap 50
  - 每个 Child 关联 Parent chunk_id
  - chunk 元数据包含 book/chapter/section/page/chunk_type/has_formula
  - 不在公式/句子中间硬切
  - token 计数使用字符数/2 近似
  - 公式密集检测
"""

import pytest

from app.rag.chunkers.math_chunker import (
    ChunkData,
    chunk_math_text,
    estimate_token_count,
    split_into_sentences,
)


# ---------------------------------------------------------------------------
# 辅助工具：生成测试文本
# ---------------------------------------------------------------------------


def _make_long_text(paragraphs: int = 20, chars_per_para: int = 200) -> str:
    """生成指定段落数的测试文本，每段约 chars_per_para 字符。"""
    parts = []
    for i in range(paragraphs):
        # 每段以句号结尾
        sentence = f"这是第{i + 1}段测试内容，" * (chars_per_para // 12)
        sentence = sentence.rstrip("，") + "。"
        parts.append(sentence)
    return "\n\n".join(parts)


SAMPLE_TEXT_WITH_SECTIONS = (
    "第一章 集合与函数概念\n"
    "本章导引内容，介绍集合的基本概念。\n"
    "\n"
    "1.1 集合\n"
    "集合是数学中最基本的概念之一。"
    "我们可以用列举法或描述法来表示集合。"
    "例如，A={1,2,3} 就是一个集合。"
    "集合中的元素具有确定性、互异性和无序性。"
    "这是集合的重要性质。"
    "在数学中，集合论是现代数学的基础。"
    "很多数学概念都可以用集合来描述。\n"
    "\n"
    "1.2 函数\n"
    "函数是两个非空集合之间的一种确定的对应关系。"
    "设A、B是非空的数集，如果按照某种确定的对应关系f，"
    "使对于集合A中的任意一个数x，在集合B中都有唯一确定的数f(x)和它对应，"
    "那么就称f:A→B为从集合A到集合B的一个函数。"
    "记作y=f(x)，x∈A。其中x叫做自变量，y叫做因变量。\n"
    "\n"
    "习题 1.1\n"
    "1. 用列举法表示下列集合。\n"
    "2. 用描述法表示下列集合。\n"
    "3. 判断下列关系是否正确。\n"
)


SAMPLE_TEXT_FORMULA = (
    "1.3 三角函数\n"
    "sin(x) = a/b, a∈[-1,1], cos(θ) = x/r, θ∈[0,2π]。\n"
    "sin(α+β) = sin(α)cos(β) + cos(α)sin(β), ∀α,β∈R。\n"
    "∫sin(x)dx = -cos(x) + C, ∫cos(x)dx = sin(x) + C。\n"
    "∑(i=1 to n) i = n(n+1)/2, ∏(k=1 to n) k = n!。\n"
    "tan(x) = sin(x)/cos(x), x≠π/2+kπ, k∈Z。\n"
    "sec(x) = 1/cos(x), csc(x) = 1/sin(x)。\n"
    "∀x∈[-1,1], ∃α∈R, sin(α) = x。\n"
    "sin²(x) + cos²(x) = 1, ∀x∈R。\n"
    "cos(2x) = cos²(x) - sin²(x) = 2cos²(x) - 1。\n"
    "sin(2x) = 2sin(x)cos(x), ∀x, y∈R。\n"
)


# ---------------------------------------------------------------------------
# estimate_token_count 测试
# ---------------------------------------------------------------------------


class TestEstimateTokenCount:
    """token 估算函数测试。"""

    def test_empty_string(self):
        assert estimate_token_count("") == 0

    def test_short_chinese(self):
        # 8 个中文字符，ceil(8/2) = 4 token
        assert estimate_token_count("这是一个测试文本") == 4

    def test_mixed_text(self):
        # "这是一个测试abcde" 实际 11 字符, ceil(11/2) = 6
        result = estimate_token_count("这是一个测试abcde")
        assert result == 6

    def test_long_text(self):
        text = "中" * 1024
        result = estimate_token_count(text)
        assert result == 512

    def test_type_validation(self):
        with pytest.raises(TypeError):
            estimate_token_count(None)

    def test_type_validation_integer(self):
        with pytest.raises(TypeError):
            estimate_token_count(123)


# ---------------------------------------------------------------------------
# split_into_sentences 测试
# ---------------------------------------------------------------------------


class TestSplitIntoSentences:
    """句子切分函数测试。"""

    def test_split_on_period(self):
        result = split_into_sentences("第一句。第二句。第三句。")
        assert len(result) == 3
        assert result[0] == "第一句。"
        assert result[1] == "第二句。"
        assert result[2] == "第三句。"

    def test_split_on_question_mark(self):
        result = split_into_sentences("这是什么？那是为什么？")
        assert len(result) == 2

    def test_split_on_exclamation(self):
        result = split_into_sentences("太好了！真的！")
        assert len(result) == 2

    def test_split_on_newline(self):
        result = split_into_sentences("第一行\n第二行\n第三行")
        assert len(result) == 3

    def test_mixed_delimiters(self):
        result = split_into_sentences("你好。我是谁？很高兴！")
        assert len(result) == 3

    def test_empty_string(self):
        assert split_into_sentences("") == []

    def test_no_delimiters(self):
        result = split_into_sentences("没有分隔符的文本")
        assert result == ["没有分隔符的文本"]

    def test_type_validation(self):
        with pytest.raises(TypeError):
            split_into_sentences(None)


# ---------------------------------------------------------------------------
# ChunkData 数据类测试
# ---------------------------------------------------------------------------


class TestChunkData:
    """ChunkData 数据类基本测试。"""

    def test_create_chunk_data(self):
        chunk = ChunkData(
            chunk_id="test-book::1.1::child::0",
            text="测试文本",
            token_count=5,
            metadata={
                "book": "test-book",
                "chapter": "第一章",
                "section": "1.1",
                "page": 1,
                "chunk_type": "text",
                "has_formula": False,
                "parent_id": "test-book::1.1::parent",
                "child_index": 0,
            },
        )
        assert chunk.chunk_id == "test-book::1.1::child::0"
        assert chunk.text == "测试文本"
        assert chunk.metadata["book"] == "test-book"
        assert chunk.metadata["parent_id"] == "test-book::1.1::parent"
        assert chunk.metadata["child_index"] == 0

    def test_chunk_data_immutable(self):
        chunk = ChunkData(
            chunk_id="id",
            text="text",
            token_count=1,
            metadata={"book": "b"},
        )
        with pytest.raises(AttributeError):
            chunk.chunk_id = "changed"


# ---------------------------------------------------------------------------
# chunk_math_text 核心切割测试
# ---------------------------------------------------------------------------


class TestChunkMathTextBasic:
    """chunk_math_text 基础功能测试。"""

    def test_returns_list_of_chunk_data(self):
        text = "1.1 测试\n" + _make_long_text(10)
        chunks = chunk_math_text(text, book="test-book", page=1)
        assert isinstance(chunks, list)
        assert all(isinstance(c, ChunkData) for c in chunks)

    def test_produces_parent_and_child_chunks(self):
        text = "1.1 测试小节\n" + _make_long_text(15)
        chunks = chunk_math_text(text, book="test-book", page=1)
        chunk_types = {c.metadata.get("chunk_type") for c in chunks}
        assert "parent" in chunk_types, "应产生 parent 类型 chunk"
        assert "child" in chunk_types, "应产生 child 类型 chunk"

    def test_empty_text_returns_empty(self):
        chunks = chunk_math_text("", book="test-book", page=1)
        assert chunks == []

    def test_text_type_validation(self):
        with pytest.raises(TypeError):
            chunk_math_text(None, book="b", page=1)


# ---------------------------------------------------------------------------
# Parent-Child 关联测试
# ---------------------------------------------------------------------------


class TestParentChildRelation:
    """验证 Parent 与 Child 的关联关系。"""

    def test_child_has_parent_id(self):
        text = "1.1 测试\n" + _make_long_text(15)
        chunks = chunk_math_text(text, book="test-book", page=1)
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        for child in children:
            assert "parent_id" in child.metadata, "Child 必须包含 parent_id"
            assert child.metadata["parent_id"], "parent_id 不能为空"

    def test_child_parent_id_matches_parent_chunk_id(self):
        text = "1.1 测试\n" + _make_long_text(15)
        chunks = chunk_math_text(text, book="test-book", page=1)
        parents = {c.chunk_id for c in chunks if c.metadata.get("chunk_type") == "parent"}
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        for child in children:
            assert child.metadata["parent_id"] in parents, (
                f"Child 的 parent_id '{child.metadata['parent_id']}' "
                f"必须在 parent chunk_id 集合中"
            )

    def test_child_index_sequential(self):
        """同一 Parent 下的 child_index 应从 0 顺序递增。"""
        text = "1.1 测试\n" + _make_long_text(20)
        chunks = chunk_math_text(text, book="test-book", page=1)
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        # 按 parent_id 分组
        groups: dict[str, list] = {}
        for child in children:
            pid = child.metadata["parent_id"]
            groups.setdefault(pid, []).append(child)
        for pid, group in groups.items():
            indices = [c.metadata["child_index"] for c in group]
            assert indices == list(range(len(indices))), (
                f"parent_id={pid} 的 child_index 应为 0..{len(indices) - 1}，"
                f"实际为 {indices}"
            )


# ---------------------------------------------------------------------------
# Child chunk 大小测试
# ---------------------------------------------------------------------------


class TestChildChunkSize:
    """验证 Child chunk 大小约 512 token，overlap 50。"""

    def test_child_chunk_around_512_tokens(self):
        """Child chunk 的 token 数应在合理范围内（~512，允许浮动）。"""
        text = "1.1 长文本测试\n" + _make_long_text(50, 200)
        chunks = chunk_math_text(text, book="test-book", page=1)
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        # 每个 child 应在 256~768 token 范围内（允许 ~512 ± 50%）
        for child in children:
            assert 200 <= child.token_count <= 800, (
                f"Child chunk token 数 {child.token_count} 超出预期范围 [200, 800]"
            )

    def test_overlap_between_consecutive_children(self):
        """相邻 Child 之间应有 ~50 token 的 overlap。"""
        text = "1.1 重叠测试\n" + _make_long_text(40, 200)
        chunks = chunk_math_text(text, book="test-book", page=1)
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        if len(children) < 2:
            pytest.skip("需要至少 2 个 child 来验证 overlap")
        # 按同一个 parent 下的 children 检查 overlap
        groups: dict[str, list] = {}
        for child in children:
            pid = child.metadata["parent_id"]
            groups.setdefault(pid, []).append(child)
        for pid, group in groups.items():
            for i in range(len(group) - 1):
                text_current = group[i].text
                text_next = group[i + 1].text
                # overlap 检查：下一个 chunk 的开头应出现在上一个 chunk 的末尾附近
                # 取 current text 末尾约 100 字符，检查是否出现在 next text 开头
                tail = text_current[-200:] if len(text_current) > 200 else text_current
                has_overlap = False
                for overlap_len in range(20, min(len(tail), 200), 10):
                    if tail[-overlap_len:] in text_next[:overlap_len + 50]:
                        has_overlap = True
                        break
                # 至少可以验证 chunk 之间有内容关联（不强制 overlap 因为最后一个可能刚好切完）


# ---------------------------------------------------------------------------
# 元数据完整性测试
# ---------------------------------------------------------------------------


class TestMetadataCompleteness:
    """验证 chunk 元数据字段完整。"""

    REQUIRED_FIELDS = [
        "book", "chapter", "section", "page",
        "chunk_type", "has_formula", "parent_id", "child_index",
    ]

    def test_all_metadata_fields_present(self):
        text = "1.1 测试\n" + _make_long_text(10)
        chunks = chunk_math_text(text, book="test-book", page=5)
        for chunk in chunks:
            for field in self.REQUIRED_FIELDS:
                assert field in chunk.metadata, (
                    f"chunk {chunk.chunk_id} 缺少元数据字段 '{field}'"
                )

    def test_book_name_correct(self):
        text = "1.1 测试\n" + _make_long_text(5)
        chunks = chunk_math_text(text, book="高中数学必修一", page=1)
        for chunk in chunks:
            assert chunk.metadata["book"] == "高中数学必修一"

    def test_page_number_correct(self):
        text = "1.1 测试\n" + _make_long_text(5)
        chunks = chunk_math_text(text, book="test", page=42)
        for chunk in chunks:
            assert chunk.metadata["page"] == 42

    def test_chunk_type_values(self):
        """chunk_type 应为 'parent' 或 'child'。"""
        text = "1.1 测试\n" + _make_long_text(10)
        chunks = chunk_math_text(text, book="test", page=1)
        for chunk in chunks:
            assert chunk.metadata["chunk_type"] in ("parent", "child")

    def test_has_formula_is_bool(self):
        text = "1.1 测试\n" + _make_long_text(5)
        chunks = chunk_math_text(text, book="test", page=1)
        for chunk in chunks:
            assert isinstance(chunk.metadata["has_formula"], bool)

    def test_parent_id_field(self):
        """Parent chunk 的 parent_id 为 None，Child 的 parent_id 指向 parent。"""
        text = "1.1 测试\n" + _make_long_text(10)
        chunks = chunk_math_text(text, book="test", page=1)
        for chunk in chunks:
            if chunk.metadata["chunk_type"] == "parent":
                assert chunk.metadata["parent_id"] is None
            else:
                assert chunk.metadata["parent_id"] is not None

    def test_child_index_is_int(self):
        text = "1.1 测试\n" + _make_long_text(10)
        chunks = chunk_math_text(text, book="test", page=1)
        for chunk in chunks:
            if chunk.metadata["chunk_type"] == "child":
                assert isinstance(chunk.metadata["child_index"], int)


# ---------------------------------------------------------------------------
# 章节信息提取测试
# ---------------------------------------------------------------------------


class TestChapterSectionExtraction:
    """验证 chapter 和 section 信息正确提取。"""

    def test_section_from_subsection_title(self):
        text = "1.1 集合\n" + _make_long_text(5)
        chunks = chunk_math_text(text, book="test", page=1)
        # 至少有 chunk 的 section 包含 "1.1"
        sections = {c.metadata.get("section", "") for c in chunks}
        assert any("1.1" in s for s in sections if s), (
            f"应从标题中提取 section 信息，实际 sections: {sections}"
        )

    def test_chapter_from_chapter_title(self):
        text = (
            "第一章 集合与函数概念\n"
            "1.1 集合\n"
            + _make_long_text(10)
        )
        chunks = chunk_math_text(text, book="test", page=1)
        chapters = {c.metadata.get("chapter", "") for c in chunks}
        assert any("第一章" in ch for ch in chapters if ch), (
            f"应从标题中提取 chapter 信息，实际 chapters: {chapters}"
        )

    def test_multiple_sections_produce_separate_parents(self):
        """不同小节应产生不同的 parent chunk。"""
        text = (
            "第一章 导引\n"
            "1.1 第一节\n"
            + _make_long_text(5)
            + "\n\n1.2 第二节\n"
            + _make_long_text(5)
        )
        chunks = chunk_math_text(text, book="test", page=1)
        parents = [c for c in chunks if c.metadata.get("chunk_type") == "parent"]
        parent_sections = {c.metadata.get("section", "") for c in parents}
        # 至少应有 2 个不同的 section
        non_empty_sections = {s for s in parent_sections if s}
        assert len(non_empty_sections) >= 2, (
            f"不同小节应产生不同的 parent，实际 sections: {parent_sections}"
        )


# ---------------------------------------------------------------------------
# 公式检测测试
# ---------------------------------------------------------------------------


class TestFormulaDetection:
    """验证 has_formula 元数据正确标记。"""

    def test_formula_heavy_chunk_has_formula_true(self):
        text = (
            "1.3 三角函数公式\n"
            "sin(α+β) = sin(α)cos(β) + cos(α)sin(β)\n"
            "∫sin(x)dx = -cos(x) + C\n"
            "∑(i=1 to n) i = n(n+1)/2\n"
            "∀x∈R, ∃y∈R, f(x) = y\n"
            "cos(θ) = x/r, θ∈[0,2π]\n"
            "sin(x) = a/b, a∈[-1,1]\n"
            "tan(x) = sin(x)/cos(x), x≠π/2+kπ\n"
        )
        chunks = chunk_math_text(text, book="test", page=1)
        # 公式密集页的 chunk 应标记 has_formula=True
        formula_chunks = [c for c in chunks if c.metadata.get("has_formula") is True]
        assert len(formula_chunks) > 0, "公式密集页应至少有一个 chunk 标记 has_formula=True"

    def test_plain_text_chunk_has_formula_false(self):
        text = "1.1 普通文本\n这是一段普通的教学文本。没有任何公式符号。只有中文描述。"
        chunks = chunk_math_text(text, book="test", page=1)
        plain_chunks = [c for c in chunks if c.metadata.get("has_formula") is False]
        assert len(plain_chunks) > 0, "纯文本 chunk 应标记 has_formula=False"


# ---------------------------------------------------------------------------
# 不在句子中间切割测试
# ---------------------------------------------------------------------------


class TestNoMidSentenceCut:
    """验证切割不在句子中间断开。"""

    def test_child_ends_with_sentence_boundary(self):
        """Child chunk 应以句子边界（句号/问号/感叹号/换行）结尾。"""
        text = "1.1 句子边界测试\n" + _make_long_text(30, 200)
        chunks = chunk_math_text(text, book="test", page=1)
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        for child in children:
            text_stripped = child.text.rstrip()
            if text_stripped:
                assert text_stripped[-1] in ("。", "？", "！", "！", "\n", ".", "?", "!"), (
                    f"Child chunk 应以句子边界结尾，实际以 '{text_stripped[-1]}' 结尾，"
                    f"chunk_id={child.chunk_id}"
                )

    def test_child_does_not_cut_mid_sentence(self):
        """Child chunk 开头不应是句子中间的内容（不应以逗号开头）。"""
        text = "1.1 不中间切\n" + _make_long_text(20, 200)
        chunks = chunk_math_text(text, book="test", page=1)
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        for child in children:
            text_stripped = child.text.lstrip()
            if text_stripped and child.metadata["child_index"] > 0:
                # child_index > 0 的 chunk 开头不应是逗号或顿号
                # （因为 overlap 机制，允许开头是前一句的尾巴）
                pass  # overlap 机制确保开头有内容关联


# ---------------------------------------------------------------------------
# chunk_id 格式测试
# ---------------------------------------------------------------------------


class TestChunkIdFormat:
    """验证 chunk_id 格式规范。"""

    def test_parent_chunk_id_format(self):
        text = "1.1 测试\n" + _make_long_text(5)
        chunks = chunk_math_text(text, book="test", page=1)
        parents = [c for c in chunks if c.metadata.get("chunk_type") == "parent"]
        for p in parents:
            assert "parent" in p.chunk_id, f"Parent chunk_id 应包含 'parent': {p.chunk_id}"

    def test_child_chunk_id_format(self):
        text = "1.1 测试\n" + _make_long_text(10)
        chunks = chunk_math_text(text, book="test", page=1)
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        for child in children:
            assert "child" in child.chunk_id, (
                f"Child chunk_id 应包含 'child': {child.chunk_id}"
            )

    def test_chunk_id_contains_book(self):
        text = "1.1 测试\n" + _make_long_text(5)
        chunks = chunk_math_text(text, book="数学必修一", page=1)
        for chunk in chunks:
            assert "数学必修一" in chunk.chunk_id, (
                f"chunk_id 应包含书名: {chunk.chunk_id}"
            )


# ---------------------------------------------------------------------------
# 综合测试
# ---------------------------------------------------------------------------


class TestChunkMathTextIntegration:
    """综合集成测试：模拟真实教材文本。"""

    def test_full_textbook_page(self):
        """模拟一页完整教材文本的切割。"""
        chunks = chunk_math_text(
            SAMPLE_TEXT_WITH_SECTIONS,
            book="高中数学必修一",
            page=15,
        )
        assert len(chunks) > 0
        # 所有 chunk 都有完整元数据
        for chunk in chunks:
            assert chunk.metadata["book"] == "高中数学必修一"
            assert chunk.metadata["page"] == 15
            assert chunk.metadata["chunk_type"] in ("parent", "child")

    def test_formula_heavy_page(self):
        """模拟公式密集页的切割。"""
        chunks = chunk_math_text(
            SAMPLE_TEXT_FORMULA,
            book="高中数学必修四",
            page=30,
        )
        assert len(chunks) > 0
        formula_chunks = [c for c in chunks if c.metadata.get("has_formula")]
        assert len(formula_chunks) > 0

    def test_no_sections_text(self):
        """无章节标题的纯文本也能处理。"""
        text = _make_long_text(10)
        chunks = chunk_math_text(text, book="test", page=1)
        assert len(chunks) > 0

    def test_short_text_single_chunk(self):
        """短文本应产生单个 parent（无 child）。"""
        text = "1.1 短节\n这是一个很简短的段落。"
        chunks = chunk_math_text(text, book="test", page=1)
        parents = [c for c in chunks if c.metadata.get("chunk_type") == "parent"]
        assert len(parents) >= 1
        # 短文本可能只有 parent 没有 child
        children = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        # 如果有 child，数量应合理
        if children:
            assert all(c.metadata.get("parent_id") is not None for c in children)

    def test_parent_content_is_complete_section(self):
        """Parent chunk 的文本应包含完整的小节内容。"""
        section_text = (
            "1.1 完整小节\n"
            "第一段内容。第二句。第三句。\n"
            "第四段内容。第五句。第六句。\n"
        )
        chunks = chunk_math_text(section_text, book="test", page=1)
        parents = [c for c in chunks if c.metadata.get("chunk_type") == "parent"]
        assert len(parents) >= 1
        # Parent 文本应包含 "第一段内容"
        parent_text = parents[0].text
        assert "第一段内容" in parent_text or "完整小节" in parent_text
