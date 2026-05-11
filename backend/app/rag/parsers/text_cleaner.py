"""
文本清洗工具模块。

提供 PyMuPDF 提取文本的后处理清洗功能：
  - apply_char_map(): 替换乱码字符为正确的拉丁字母
  - normalize_whitespace(): 合并多余空白，规范化换行

两个函数均为纯函数，不依赖外部服务或配置。
"""

import re
from typing import Optional

from app.rag.parsers.char_map import CHAR_MAP


def apply_char_map(text: str) -> str:
    """
    将文本中的乱码字符替换为正确的拉丁字母。

    遍历 CHAR_MAP 中的所有映射条目，将乱码字符（犭字旁汉字）
    替换为对应的正确拉丁字母。

    Args:
        text: 待清洗的原始文本。必须为 str 类型。

    Returns:
        替换乱码字符后的文本。不在映射表中的字符保持不变。

    Raises:
        TypeError: 当 text 不是 str 类型时。
    """
    if not isinstance(text, str):
        raise TypeError(f"text 参数必须为 str 类型，收到 {type(text).__name__}")
    if not text:
        return text
    for source, target in CHAR_MAP.items():
        text = text.replace(source, target)
    return text


# 预编译正则表达式，提升性能
# 匹配非换行符的连续空白（空格、制表符等）
_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
# 匹配三个及以上连续换行
_EXCESSIVE_NEWLINES_RE = re.compile(r"\n{3,}")
# 匹配行首空白
_LEADING_WS_RE = re.compile(r"^[^\S\n]+", re.MULTILINE)
# 匹配行尾空白
_TRAILING_WS_RE = re.compile(r"[^\S\n]+$", re.MULTILINE)


def normalize_whitespace(text: str) -> str:
    """
    规范化文本中的空白字符。

    处理规则：
      1. CRLF (\\r\\n) 替换为 LF (\\n)
      2. 多余的连续空格/制表符合并为单个空格
      3. 三个及以上连续换行合并为两个换行（保留一个空行）
      4. 去除每行首尾的多余空白
      5. 去除文本整体首尾空白

    Args:
        text: 待规范化的文本。必须为 str 类型。

    Returns:
        规范化空白后的文本。

    Raises:
        TypeError: 当 text 不是 str 类型时。
    """
    if not isinstance(text, str):
        raise TypeError(f"text 参数必须为 str 类型，收到 {type(text).__name__}")
    if not text:
        return text

    # 1. CRLF -> LF
    text = text.replace("\r\n", "\n")
    # 处理单独的 \r（旧版 Mac 换行符）
    text = text.replace("\r", "\n")

    # 2. 合并非换行连续空白为单个空格
    text = _HORIZONTAL_WS_RE.sub(" ", text)

    # 3. 去除行首空白
    text = _LEADING_WS_RE.sub("", text)

    # 4. 去除行尾空白
    text = _TRAILING_WS_RE.sub("", text)

    # 5. 三个及以上连续换行合并为两个
    text = _EXCESSIVE_NEWLINES_RE.sub("\n\n", text)

    # 6. 去除首尾空白
    text = text.strip()

    return text
