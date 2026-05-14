"""
评估脚本共享数据结构和工具函数。

供 eval_l1.py、eval_l3.py 等评估脚本复用。
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Source:
    book: str
    page_start: int
    page_end: int
    required: bool


@dataclass
class RetrievalTruth:
    mode: str  # ANY | ALL
    sources: list[Source]


@dataclass
class ChunkResult:
    chunk_id: str
    text: str
    score: float
    book: str
    page: int


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        print(f"错误: 数据集文件不存在: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info("加载数据集 %s, 共 %d 条", path, len(data))
    return data


def parse_truth(item: dict) -> RetrievalTruth | None:
    rt = item.get("retrieval_truth")
    if rt is None:
        return None
    sources = []
    for s in rt.get("sources", []):
        sources.append(Source(
            book=s["book"],
            page_start=s["page_start"],
            page_end=s["page_end"],
            required=s.get("required", True),
        ))
    return RetrievalTruth(mode=rt.get("mode", "ANY"), sources=sources)


# ---------------------------------------------------------------------------
# source 匹配
# ---------------------------------------------------------------------------

def chunk_hits_source(chunk: ChunkResult, source: Source) -> bool:
    """判断一个 chunk 是否命中某个 source（book + page 范围匹配）。"""
    return chunk.book == source.book and source.page_start <= chunk.page <= source.page_end
