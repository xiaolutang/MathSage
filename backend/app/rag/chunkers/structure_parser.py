"""
章节结构识别器模块。

用正则匹配教材章节标题（第X章、X.X 小节、X.X.X 小小节、习题 X.X），
为文本切割提供结构边界。

返回有序的 SectionBoundary 列表，每个含 title、level、start_pos、end_pos。
"""

import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class SectionBoundary:
    """
    章节边界信息。

    Attributes:
        title: 章节标题文本（含序号）。
        level: 层级深度。1=章, 2=节, 3=习题/小小节, 4=更细分。
        start_pos: 标题在原文中的起始字符位置。
        end_pos: 该章节内容在原文中的结束位置。最后一个章节为文本长度。
    """

    title: str
    level: int
    start_pos: int
    end_pos: Optional[int]


# ---------------------------------------------------------------------------
# 正则模式
# ---------------------------------------------------------------------------

# 第X章 —— level=1
# 匹配 "第一章 集合与函数概念"、"第二章 基本初等函数（Ⅰ）" 等
_RE_CHAPTER = re.compile(
    r"^第[一二三四五六七八九十]+章\s*\S.*$",
    re.MULTILINE,
)

# 第X节 —— level=2（中文数字节）
_RE_SECTION_CN = re.compile(
    r"^第[一二三四五六七八九十]+节\s*\S.*$",
    re.MULTILINE,
)

# X.X 小节 —— level=2（阿拉伯数字，支持 1.1, 10.2 等）
# 行首，数字.数字，空格，标题文字
_RE_SUBSECTION = re.compile(
    r"^(\d{1,2}\.\d{1,2})\s+(\S.*)$",
    re.MULTILINE,
)

# X.X.X 小小节 —— level=4（比习题更深）
_RE_SUBSUBSECTION = re.compile(
    r"^(\d{1,2}\.\d{1,2}\.\d{1,2})\s+(\S.*)$",
    re.MULTILINE,
)

# 习题 X.X —— level=3
# "习题" 后可有无空格
_RE_EXERCISE = re.compile(
    r"^习题\s*(\d{1,2}\.\d{1,2}).*$",
    re.MULTILINE,
)

# 第X章复习参考题 —— level=2
_RE_CHAPTER_REVIEW = re.compile(
    r"^第[一二三四五六七八九十]+章复习参考题.*$",
    re.MULTILINE,
)

# 阅读与思考 —— level=2
_RE_READING = re.compile(
    r"^阅读与思考.*$",
    re.MULTILINE,
)


def parse_sections(text: str) -> List[SectionBoundary]:
    """
    解析文本中的章节结构，返回有序的章节边界列表。

    识别以下格式：
      - 第X章 ...          → level=1
      - 第X节 ...          → level=2
      - X.X ...            → level=2
      - X.X.X ...          → level=4
      - 习题 X.X           → level=3
      - 第X章复习参考题    → level=2
      - 阅读与思考         → level=2

    Args:
        text: 待解析的文本。必须为 str 类型。

    Returns:
        按 start_pos 升序排列的 SectionBoundary 列表。
        最后一个条目的 end_pos 为文本长度。

    Raises:
        TypeError: 当 text 不是 str 类型时。
    """
    if not isinstance(text, str):
        raise TypeError(
            f"text 参数必须为 str 类型，收到 {type(text).__name__}"
        )
    if not text or not text.strip():
        return []

    raw_boundaries: List[SectionBoundary] = []

    # 记录已被高优先级模式占用的 start_pos
    occupied_positions: set = set()

    # 0. 章复习参考题（优先于普通章标题，避免 "第二章复习参考题" 被误识别为 "第二章"）
    for m in _RE_CHAPTER_REVIEW.finditer(text):
        raw_boundaries.append(
            SectionBoundary(
                title=m.group().strip(),
                level=2,
                start_pos=m.start(),
                end_pos=None,
            )
        )
        occupied_positions.add(m.start())

    # 1. 章级标题（第X章）—— 跳过已被复习参考题占据的位置
    for m in _RE_CHAPTER.finditer(text):
        if m.start() in occupied_positions:
            continue
        raw_boundaries.append(
            SectionBoundary(
                title=m.group().strip(),
                level=1,
                start_pos=m.start(),
                end_pos=None,
            )
        )

    # 2. 中文数字节（第X节）
    for m in _RE_SECTION_CN.finditer(text):
        raw_boundaries.append(
            SectionBoundary(
                title=m.group().strip(),
                level=2,
                start_pos=m.start(),
                end_pos=None,
            )
        )

    # 3. 小小节（X.X.X）—— 先于 X.X 处理，标记位置
    subsub_positions: set = set()
    for m in _RE_SUBSUBSECTION.finditer(text):
        raw_boundaries.append(
            SectionBoundary(
                title=f"{m.group(1)} {m.group(2)}".strip(),
                level=4,
                start_pos=m.start(),
                end_pos=None,
            )
        )
        subsub_positions.add(m.start())

    # 4. 阿拉伯数字小节（X.X）—— 跳过已被 X.X.X 占据的位置
    for m in _RE_SUBSECTION.finditer(text):
        if m.start() in subsub_positions:
            continue
        raw_boundaries.append(
            SectionBoundary(
                title=f"{m.group(1)} {m.group(2)}".strip(),
                level=2,
                start_pos=m.start(),
                end_pos=None,
            )
        )

    # 5. 习题（习题 X.X）
    for m in _RE_EXERCISE.finditer(text):
        raw_boundaries.append(
            SectionBoundary(
                title=m.group().strip(),
                level=3,
                start_pos=m.start(),
                end_pos=None,
            )
        )

    # 6. 阅读与思考
    for m in _RE_READING.finditer(text):
        raw_boundaries.append(
            SectionBoundary(
                title=m.group().strip(),
                level=2,
                start_pos=m.start(),
                end_pos=None,
            )
        )

    if not raw_boundaries:
        return []

    # 按 start_pos 排序
    raw_boundaries.sort(key=lambda b: b.start_pos)

    # 去重：同一 start_pos 只保留 level 最小的（最高层级）
    seen_positions: dict[int, SectionBoundary] = {}
    for b in raw_boundaries:
        if b.start_pos not in seen_positions:
            seen_positions[b.start_pos] = b
        else:
            existing = seen_positions[b.start_pos]
            # 如果已有相同位置，保留 level 更小的
            if b.level < existing.level:
                seen_positions[b.start_pos] = b

    boundaries = sorted(seen_positions.values(), key=lambda b: b.start_pos)

    # 填充 end_pos：每个边界到下一个边界的 start_pos，最后一个为文本长度
    result: List[SectionBoundary] = []
    for i, b in enumerate(boundaries):
        end = boundaries[i + 1].start_pos if i + 1 < len(boundaries) else len(text)
        result.append(
            SectionBoundary(
                title=b.title,
                level=b.level,
                start_pos=b.start_pos,
                end_pos=end,
            )
        )

    return result
