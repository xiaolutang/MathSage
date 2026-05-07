"""
公式密集页检测模块。

基于公式符号占文本总字符数（排除空白后）的比例，
自动判定页面类型：文本页 vs 公式密集页。

默认阈值 0.15（15%），可通过参数覆盖。
"""

from typing import Set

# 公式符号集合（只读常量）
# 包含：算术运算符、关系符号、集合符号、逻辑符号、
#       希腊字母、积分/求和/连乘符号、其他数学符号
FORMULA_SYMBOLS: Set[str] = frozenset(
    "+-=×÷√∫∑∏"
    "πθαβγδελμσφψω"
    "∈⊆⊂∪∩"
    "∀∃"
    "→←↔⇒"
    "≤≥≠≈∞"
    "±∓"
)

# 空白字符集合，计算总字符数时排除
_WHITESPACE: Set[str] = frozenset(" \t\n\r\f\v")


def is_formula_heavy_page(text: str, threshold: float = 0.15) -> bool:
    """
    判定页面是否为公式密集页。

    计算公式符号数量占非空白字符总数的比例，
    若超过给定阈值则判定为公式密集页。

    Args:
        text: 待判定的页面文本。必须为 str 类型。
        threshold: 公式符号占比阈值，默认 0.15（15%）。
                   取值应为 0.0 到 1.0 之间的浮点数（int 也被接受）。

    Returns:
        True 表示公式密集页，False 表示普通文本页。
        空文本或仅含空白的文本返回 False。

    Raises:
        TypeError: 当 text 不是 str 类型，或 threshold 不是数值类型时。
        ValueError: 当 threshold 不在 [0.0, 1.0] 范围内时。
    """
    if not isinstance(text, str):
        raise TypeError(f"text 参数必须为 str 类型，收到 {type(text).__name__}")

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(
            f"threshold 参数必须为数值类型，收到 {type(threshold).__name__}"
        )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"threshold 参数必须在 [0.0, 1.0] 范围内，收到 {threshold}"
        )

    # 单次遍历：同时统计非空白字符总数和公式符号数量
    total = 0
    formula_count = 0
    for c in text:
        if c in _WHITESPACE:
            continue
        total += 1
        if c in FORMULA_SYMBOLS:
            formula_count += 1

    # 无字符时返回 False
    if total == 0:
        return False

    # 公式符号占比严格大于阈值时判定为公式密集页
    return formula_count / total > threshold
