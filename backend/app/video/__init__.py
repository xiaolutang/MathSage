"""视频元数据模块。

对外导出：
    - VideoMeta: 视频元数据 Pydantic 模型
    - match_video: 纯规则视频匹配函数

用法：
    from app.video import VideoMeta, match_video
"""

from app.video.metadata import VideoMeta, match_video

__all__ = ["VideoMeta", "match_video"]
