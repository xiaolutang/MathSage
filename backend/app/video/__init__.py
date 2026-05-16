"""视频元数据模块。

对外导出：
    - VideoMeta: 视频元数据 Pydantic 模型
    - match_video: 纯规则视频匹配函数
    - build_video_event: 匹配视频并构建 SSE 事件字典

用法：
    from app.video import build_video_event
"""

from app.video.metadata import VideoMeta, build_video_event, match_video

__all__ = ["VideoMeta", "match_video", "build_video_event"]
