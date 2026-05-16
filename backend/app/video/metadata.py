"""
视频元数据契约与匹配模块。

定义 VideoMeta Pydantic model，加载 video_metadata.json 数据，
提供 match_video 纯规则匹配函数，供 SSE 流推送视频事件使用。

CONTRACT-007: SSE video 事件对齐（video_url / title / duration）
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VideoMeta 数据模型
# ---------------------------------------------------------------------------


class VideoMeta(BaseModel):
    """视频元数据数据模型。

    与 video_metadata.json 中的条目一一对应，同时也是 SSE video 事件
    的数据来源（CONTRACT-007: video_url, title, duration）。

    Attributes:
        id: 视频唯一标识符。
        title: 视频标题。
        file: 视频文件名（如 limit.mp4）。
        keywords: 关键词列表，用于 query 匹配。
        chapters: 所属章节标签列表，用于与检索结果章节交叉确认。
        duration: 视频时长（秒）。
        description: 视频简介。
    """

    id: str
    title: str
    file: str
    keywords: List[str]
    chapters: List[str]
    duration: int
    description: str


# ---------------------------------------------------------------------------
# 元数据加载（带缓存）
# ---------------------------------------------------------------------------

_metadata_cache: Optional[List[VideoMeta]] = None


def _metadata_path() -> Path:
    """返回 video_metadata.json 的路径（本模块同级目录）。"""
    return Path(__file__).parent / "video_metadata.json"


def _load_video_metadata() -> List[VideoMeta]:
    """加载并验证视频元数据 JSON，结果缓存在进程生命周期内。

    Returns:
        VideoMeta 列表。加载失败时返回空列表。
    """
    global _metadata_cache
    if _metadata_cache is not None:
        return _metadata_cache

    try:
        raw = _metadata_path().read_text(encoding="utf-8")
        items = json.loads(raw)
        _metadata_cache = [VideoMeta.model_validate(item) for item in items]
        return _metadata_cache
    except Exception:
        logger.warning("视频元数据加载失败，将跳过视频匹配", exc_info=True)
        return []


# ---------------------------------------------------------------------------
# URL 前缀常量（与 main.py 中 StaticFiles mount 路径对齐）
# ---------------------------------------------------------------------------

VIDEO_URL_PREFIX = "/api/videos/"


# ---------------------------------------------------------------------------
# match_video 匹配函数
# ---------------------------------------------------------------------------


def match_video(query: str, chapters: list[str]) -> Optional[VideoMeta]:
    """根据用户查询和检索章节匹配最佳视频。

    匹配策略：
        1. 遍历所有视频元数据条目。
        2. 检查 query 是否包含该视频的任一 keyword → 命中则成为候选。
        3. 若 chapters 非空，进一步检查检索章节与视频 chapters 是否有交集，
           有交集则优先返回（二次确认）。
        4. 返回最佳匹配；无匹配则返回 None。
        5. 任何异常均安全捕获，不影响主 SSE 流。

    Args:
        query: 用户查询文本（已改写或原始均可）。
        chapters: 检索结果中提取的章节标签列表。

    Returns:
        最佳匹配的 VideoMeta，或 None。
    """
    try:
        videos = _load_video_metadata()
        if not videos:
            return None

        best: Optional[VideoMeta] = None
        best_confirmed = False  # 是否经过章节二次确认

        for video in videos:
            # 步骤 1: 关键词命中
            keyword_hit = any(kw in query for kw in video.keywords)
            if not keyword_hit:
                continue

            # 步骤 2: 章节交集确认（若 chapters 非空）
            if chapters:
                confirmed = bool(set(chapters) & set(video.chapters))
            else:
                confirmed = False

            # 步骤 3: 优先选择经过章节确认的候选
            if confirmed and not best_confirmed:
                best = video
                best_confirmed = True
            elif not best:
                best = video

        return best

    except Exception:
        logger.warning("match_video 执行异常，返回 None", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# 高层接口：匹配 + 构建 SSE video 事件字典
# ---------------------------------------------------------------------------


def build_video_event(
    query: str,
    citations: list[dict],
) -> Optional[dict]:
    """根据查询和 citation 列表匹配视频并构建 SSE video 事件字典。

    封装 chapter 提取、关键词匹配、URL 生成三步逻辑，
    供 chat.py SSE 流直接调用。匹配失败或异常时返回 None。

    Args:
        query: 用户查询文本。
        citations: 序列化后的 citation 列表，每项含可选 "chapter" 字段。

    Returns:
        SSE video 事件字典，或 None。
    """
    try:
        chapters = list({
            c.get("chapter", "")
            for c in citations
            if c.get("chapter")
        })
        video_meta = match_video(query, chapters)
        if video_meta is None:
            return None
        return {
            "type": "video",
            "video_url": f"{VIDEO_URL_PREFIX}{video_meta.file}",
            "title": video_meta.title,
            "duration": video_meta.duration,
        }
    except Exception:
        logger.warning("build_video_event 执行异常", exc_info=True)
        return None
