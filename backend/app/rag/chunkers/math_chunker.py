"""
文本切割器（Parent-Child 双层）。

基于章节结构做 Parent-Child 双层切割：
  - Parent = 整个小节（level=2 的 SectionBoundary 覆盖的内容）
  - Child = 在 Parent 内按 ~512 token 切割，overlap 50 token
  - 不在句子中间硬切，以句号/问号/感叹号/换行为切分点

元数据字段：book, chapter, section, page, chunk_type, has_formula, parent_id, child_index

依赖：
  - structure_parser.parse_sections()  获取章节边界
  - formula_detect.is_formula_heavy_page()  检测公式密集
"""

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from app.rag.chunkers.structure_parser import SectionBoundary, parse_sections
from app.rag.parsers.formula_detect import is_formula_heavy_page


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# Child chunk 目标大小（token 数）
CHILD_TARGET_TOKENS = 512

# Child chunk 之间的 overlap（token 数）
CHILD_OVERLAP_TOKENS = 50

# 句子分隔符正则：中文句号、问号、感叹号、换行、英文标点
_SENTENCE_DELIMITER_RE = re.compile(r"[。？！\n.?!]")


# ---------------------------------------------------------------------------
# 数据类型
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkData:
    """
    切割后的文本块。

    Attributes:
        chunk_id: 唯一标识符，格式 book::section::chunk_type::index。
        text: chunk 文本内容。
        token_count: 近似 token 数（字符数/2）。
        metadata: 元数据字典，包含 book/chapter/section/page 等。
    """

    chunk_id: str
    text: str
    token_count: int
    metadata: Dict[str, object]


# ---------------------------------------------------------------------------
# 公共工具函数
# ---------------------------------------------------------------------------


def estimate_token_count(text: str) -> int:
    """
    估算文本的 token 数。

    使用简单的中文分词近似：字符数 / 2，向上取整。
    中文字符大致 1 char ≈ 1 token，但我们的近似更保守。

    Args:
        text: 待估算的文本。

    Returns:
        近似 token 数（>= 0）。

    Raises:
        TypeError: 当 text 不是 str 类型时。
    """
    if not isinstance(text, str):
        raise TypeError(
            f"text 参数必须为 str 类型，收到 {type(text).__name__}"
        )
    if not text:
        return 0
    return math.ceil(len(text) / 2)


def split_into_sentences(text: str) -> List[str]:
    """
    将文本按句子边界切分为句子列表。

    切分点：中文句号、问号、感叹号、换行符、英文句号、问号、感叹号。
    保留分隔符作为句子尾部。

    Args:
        text: 待切分的文本。

    Returns:
        句子列表（非空字符串）。

    Raises:
        TypeError: 当 text 不是 str 类型时。
    """
    if not isinstance(text, str):
        raise TypeError(
            f"text 参数必须为 str 类型，收到 {type(text).__name__}"
        )
    if not text:
        return []

    # 在分隔符后插入一个特殊标记，然后按标记切分
    # 使用零宽断言：在分隔符后面切分
    parts = re.split(r"(?<=[。？！\n.?!])", text)

    # 过滤空白，保留非空片段
    sentences = [s for s in parts if s.strip()]
    return sentences


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _find_parent_sections(
    boundaries: List[SectionBoundary],
) -> List[SectionBoundary]:
    """
    从章节边界中筛选出作为 Parent 的章节（level=2 即小节）。

    如果没有 level=2 的章节，则降级到 level=1（章）。
    如果也没有，返回空列表（整个文本作为一个整体处理）。

    Args:
        boundaries: parse_sections 返回的章节边界列表。

    Returns:
        作为 Parent 的 SectionBoundary 列表。
    """
    level2 = [b for b in boundaries if b.level == 2]
    if level2:
        return level2

    level1 = [b for b in boundaries if b.level == 1]
    if level1:
        return level1

    return []


def _find_enclosing_chapter(
    pos: int, boundaries: List[SectionBoundary]
) -> str:
    """
    查找给定位置所属的章标题（level=1）。

    Args:
        pos: 文本位置。
        boundaries: 章节边界列表。

    Returns:
        章标题字符串，未找到则返回空字符串。
    """
    for b in boundaries:
        if b.level == 1 and b.start_pos <= pos and (b.end_pos is None or b.end_pos >= pos):
            return b.title
    return ""


def _generate_child_chunks(
    text: str,
    parent_chunk_id: str,
    chunk_id_prefix: str,
    chapter: str,
    section: str,
    book: str,
    page: int,
    has_formula: bool,
    child_target_tokens: int = CHILD_TARGET_TOKENS,
    child_overlap_tokens: int = CHILD_OVERLAP_TOKENS,
) -> List[ChunkData]:
    """
    将文本按 ~child_target_tokens 切分为 Child chunks，带 overlap。

    不在句子中间切割：以句号/问号/感叹号/换行为切分点。

    Args:
        text: 待切分的文本（Parent 内的文本）。
        parent_chunk_id: Parent chunk 的 ID。
        chunk_id_prefix: Child chunk_id 的前缀（如 "book::1.1::child"）。
        chapter: 章标题。
        section: 节标题。
        book: 书名。
        page: 页码。
        has_formula: 是否包含公式。
        child_target_tokens: Child 目标 token 数。
        child_overlap_tokens: Child 之间 overlap token 数。

    Returns:
        Child ChunkData 列表。文本较短时返回空列表。
    """
    parent_tokens = estimate_token_count(text)
    if parent_tokens <= child_target_tokens:
        return []

    sentences = split_into_sentences(text)
    if not sentences:
        return []

    sentence_tokens = [estimate_token_count(s) for s in sentences]
    children: List[ChunkData] = []
    child_index = 0
    sent_idx = 0

    while sent_idx < len(sentences):
        chunk_sentences: List[str] = []
        chunk_token_sum = 0
        start_idx = sent_idx

        while sent_idx < len(sentences):
            tok = sentence_tokens[sent_idx]
            if chunk_token_sum + tok > child_target_tokens and chunk_sentences:
                break
            chunk_sentences.append(sentences[sent_idx])
            chunk_token_sum += tok
            sent_idx += 1

        if not chunk_sentences:
            # 极端情况：单句超过 target，强制加入
            chunk_sentences.append(sentences[sent_idx])
            chunk_token_sum = sentence_tokens[sent_idx]
            sent_idx += 1

        child_text = "".join(chunk_sentences)
        child_chunk_id = f"{chunk_id_prefix}::{child_index}"

        children.append(
            ChunkData(
                chunk_id=child_chunk_id,
                text=child_text,
                token_count=estimate_token_count(child_text),
                metadata={
                    "book": book,
                    "chapter": chapter,
                    "section": section,
                    "page": page,
                    "chunk_type": "child",
                    "has_formula": has_formula,
                    "parent_id": parent_chunk_id,
                    "child_index": child_index,
                },
            )
        )
        child_index += 1

        if sent_idx >= len(sentences):
            break

        # overlap：回退若干句子使得 overlap 约 child_overlap_tokens
        overlap_tokens_accumulated = 0
        overlap_sent_count = 0
        for oi in range(len(chunk_sentences) - 1, -1, -1):
            overlap_tokens_accumulated += estimate_token_count(chunk_sentences[oi])
            overlap_sent_count += 1
            if overlap_tokens_accumulated >= child_overlap_tokens:
                break

        sent_idx = start_idx + len(chunk_sentences) - overlap_sent_count
        # 确保前进至少 1 句（避免死循环）
        if sent_idx <= start_idx:
            sent_idx = start_idx + max(1, len(chunk_sentences) - overlap_sent_count + 1)
        if sent_idx >= len(sentences):
            break

    return children


def _build_chunks_for_parent(
    parent_text: str,
    parent_section_title: str,
    parent_chapter_title: str,
    book: str,
    page: int,
    section_index: int = 0,
    child_target_tokens: int = CHILD_TARGET_TOKENS,
    child_overlap_tokens: int = CHILD_OVERLAP_TOKENS,
) -> List[ChunkData]:
    """
    为一个 Parent 章节生成 Parent chunk 和 Child chunks。

    Args:
        parent_text: 章节完整文本。
        parent_section_title: 小节标题。
        parent_chapter_title: 所属章标题。
        book: 书名。
        page: 页码。
        section_index: 同页内 section 的递增序号，用于 ID 唯一性。
        child_target_tokens: Child 目标 token 数。
        child_overlap_tokens: Child 之间 overlap token 数。

    Returns:
        包含 1 个 Parent chunk 和 N 个 Child chunk 的列表。
    """
    has_formula = is_formula_heavy_page(parent_text)
    section_id = parent_section_title.split()[0] if parent_section_title else ""
    parent_chunk_id = f"{book}::{section_id}::p{page}_s{section_index}::parent"

    parent_chunk = ChunkData(
        chunk_id=parent_chunk_id,
        text=parent_text,
        token_count=estimate_token_count(parent_text),
        metadata={
            "book": book,
            "chapter": parent_chapter_title,
            "section": parent_section_title,
            "page": page,
            "chunk_type": "parent",
            "has_formula": has_formula,
            "parent_id": None,
            "child_index": -1,
        },
    )

    children = _generate_child_chunks(
        text=parent_text,
        parent_chunk_id=parent_chunk_id,
        chunk_id_prefix=f"{book}::{section_id}::p{page}_s{section_index}::child",
        chapter=parent_chapter_title,
        section=parent_section_title,
        book=book,
        page=page,
        has_formula=has_formula,
        child_target_tokens=child_target_tokens,
        child_overlap_tokens=child_overlap_tokens,
    )

    return [parent_chunk] + children


def _build_chunks_for_whole_text(
    text: str,
    book: str,
    page: int,
    child_target_tokens: int = CHILD_TARGET_TOKENS,
    child_overlap_tokens: int = CHILD_OVERLAP_TOKENS,
) -> List[ChunkData]:
    """
    无章节结构时，将整个文本作为一个 Parent 处理。

    Args:
        text: 完整文本。
        book: 书名。
        page: 页码。
        child_target_tokens: Child 目标 token 数。
        child_overlap_tokens: Child overlap token 数。

    Returns:
        ChunkData 列表。
    """
    parent_chunk_id = f"{book}::_root::p{page}::parent"
    has_formula = is_formula_heavy_page(text)

    parent_chunk = ChunkData(
        chunk_id=parent_chunk_id,
        text=text,
        token_count=estimate_token_count(text),
        metadata={
            "book": book,
            "chapter": "",
            "section": "",
            "page": page,
            "chunk_type": "parent",
            "has_formula": has_formula,
            "parent_id": None,
            "child_index": -1,
        },
    )

    children = _generate_child_chunks(
        text=text,
        parent_chunk_id=parent_chunk_id,
        chunk_id_prefix=f"{book}::_root::p{page}::child",
        chapter="",
        section="",
        book=book,
        page=page,
        has_formula=has_formula,
        child_target_tokens=child_target_tokens,
        child_overlap_tokens=child_overlap_tokens,
    )

    return [parent_chunk] + children


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def chunk_math_text(
    text: str,
    book: str,
    page: int,
    child_target_tokens: int = CHILD_TARGET_TOKENS,
    child_overlap_tokens: int = CHILD_OVERLAP_TOKENS,
) -> List[ChunkData]:
    """
    对文本执行 Parent-Child 双层切割。

    流程：
      1. 调用 parse_sections() 识别章节结构
      2. 筛选 level=2（小节）作为 Parent 单元
      3. 在每个 Parent 内按 ~512 token 切割 Child，overlap 50 token
      4. 每个 Child 包含完整元数据和 parent_id 关联

    如果没有识别到章节结构，整个文本作为一个 Parent。

    Args:
        text: 待切割的文本。必须为 str 类型。
        book: 书名。用于 chunk_id 和元数据。
        page: 页码。用于元数据。
        child_target_tokens: Child chunk 目标 token 数，默认 512。
        child_overlap_tokens: Child 之间 overlap token 数，默认 50。

    Returns:
        ChunkData 列表，包含 Parent 和 Child chunks。

    Raises:
        TypeError: 当 text 不是 str 类型时。
    """
    if not isinstance(text, str):
        raise TypeError(
            f"text 参数必须为 str 类型，收到 {type(text).__name__}"
        )

    if not text or not text.strip():
        return []

    # 1. 解析章节结构
    boundaries = parse_sections(text)

    # 2. 筛选 Parent 章节（level=2 的小节）
    parent_sections = _find_parent_sections(boundaries)

    all_chunks: List[ChunkData] = []

    if not parent_sections:
        # 无章节结构，整个文本作为一个 Parent
        return _build_chunks_for_whole_text(
            text, book, page, child_target_tokens, child_overlap_tokens
        )

    # 3. 遍历每个 Parent 章节
    section_counter = 0
    for section in parent_sections:
        # 提取该章节的文本
        section_start = section.start_pos
        section_end = section.end_pos if section.end_pos is not None else len(text)
        section_text = text[section_start:section_end]

        if not section_text.strip():
            continue

        # 查找所属章标题
        chapter_title = _find_enclosing_chapter(section.start_pos, boundaries)

        # 生成该章节的 chunks
        chunks = _build_chunks_for_parent(
            parent_text=section_text,
            parent_section_title=section.title,
            parent_chapter_title=chapter_title,
            book=book,
            page=page,
            section_index=section_counter,
            child_target_tokens=child_target_tokens,
            child_overlap_tokens=child_overlap_tokens,
        )
        all_chunks.extend(chunks)
        section_counter += 1

    # 处理不在任何 Parent 章节中的文本（章级导引文本等）
    # 这些文本位于章节之间但不在任何 level=2 小节内
    # 使用区间计算未覆盖段，避免 O(n*m) 的逐位置遍历
    covered_intervals = sorted(
        (s.start_pos, s.end_pos if s.end_pos is not None else len(text))
        for s in parent_sections
    )

    uncovered_segments: List[tuple] = []
    prev_end = 0
    for ci_start, ci_end in covered_intervals:
        if prev_end < ci_start:
            uncovered_segments.append((prev_end, ci_start))
        prev_end = max(prev_end, ci_end)
    if prev_end < len(text):
        uncovered_segments.append((prev_end, len(text)))

    for start, end in uncovered_segments:
        segment_text = text[start:end]
        if not segment_text.strip():
            continue
        if estimate_token_count(segment_text) < 10:
            # 非常短的片段跳过
            continue

        # 查找所属章
        chapter_title = _find_enclosing_chapter(start, boundaries)
        chunk_id = f"{book}::_uncovered_p{page}_{start}::parent"
        has_formula = is_formula_heavy_page(segment_text)

        parent_chunk = ChunkData(
            chunk_id=chunk_id,
            text=segment_text,
            token_count=estimate_token_count(segment_text),
            metadata={
                "book": book,
                "chapter": chapter_title,
                "section": "",
                "page": page,
                "chunk_type": "parent",
                "has_formula": has_formula,
                "parent_id": None,
                "child_index": -1,
            },
        )
        all_chunks.append(parent_chunk)

    return all_chunks
