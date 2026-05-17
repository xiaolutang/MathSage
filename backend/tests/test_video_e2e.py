"""
视频 SSE 端到端集成测试模块。

测试覆盖视频三策略的完整 SSE 流：
  路径 A（预制匹配）：含预制关键词的查询返回 video 事件
  路径 B（按需渲染）：force_video=True 触发按需渲染
  路径 C（静默跳过）：普通查询无 video 事件

前置条件：Docker 服务已启动并通过健康检查。
"""

from __future__ import annotations

import pytest

from tests.helpers_e2e import call_chat_api, service_available

# 模块级 skipif：服务不可用时跳过全部测试
pytestmark = pytest.mark.skipif(
    not service_available(),
    reason="Backend service not running on localhost:8000 — start with `bash deploy/deploy.sh`",
)

# video 事件必须包含的字段集
REQUIRED_VIDEO_FIELDS = {"type", "video_url", "title", "duration"}


# ---------------------------------------------------------------------------
# 路径 A：预制视频匹配
# ---------------------------------------------------------------------------


class TestVideoPrebuilt:
    """预制视频匹配测试：含预制关键词的查询应返回 video 事件。"""

    def test_limit_query_video_event(self):
        """包含'极限'关键词的查询应返回 video 事件。"""
        result = call_chat_api("什么是极限？极限的定义是什么？")

        assert result["answer"], "应有回答"
        assert len(result["video_events"]) >= 1, (
            f"预制关键词查询应返回 video 事件，实际 video_events: {result['video_events']}"
        )

        video = result["video_events"][0]
        assert "limit" in video.get("video_url", ""), (
            f"预制视频 URL 应含 limit，实际: {video}"
        )

    def test_derivative_query_video_event(self):
        """包含'导数'关键词的查询应返回 video 事件。"""
        result = call_chat_api("什么是导数？")

        assert result["answer"], "应有回答"
        assert len(result["video_events"]) >= 1, (
            f"预制关键词查询应返回 video 事件，实际 video_events: {result['video_events']}"
        )

        video = result["video_events"][0]
        assert "derivative" in video.get("video_url", ""), (
            f"预制视频 URL 应含 derivative，实际: {video}"
        )

    def test_prebuilt_no_video_render_step(self):
        """预制视频匹配不应触发 video_render step。"""
        result = call_chat_api("什么是极限？")

        assert "video_render" not in result["steps"], (
            f"预制匹配不应有 video_render step，实际 steps: {result['steps']}"
        )


# ---------------------------------------------------------------------------
# 路径 B：按需渲染
# ---------------------------------------------------------------------------


class TestVideoOnDemand:
    """按需渲染测试：force_video=True 触发视频渲染。"""

    # manim 不可用时跳过按需渲染测试
    @pytest.fixture(autouse=True)
    def _check_manim(self):
        """检查 manim 是否可用（按需渲染依赖 manim）。"""
        try:
            import subprocess
            result = subprocess.run(
                ["python", "-c", "import manim; print(manim.__version__)"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode != 0:
                pytest.skip("manim not available — skipping on-demand render tests")
        except Exception:
            pytest.skip("manim not available — skipping on-demand render tests")

    def test_on_demand_with_force_video(self):
        """force_video=True + 非预制关键词应触发按需渲染。"""
        result = call_chat_api(
            "帮我画一个二次函数的图像",
            force_video=True,
        )

        assert result["answer"], "应有回答"
        assert len(result["video_events"]) >= 1, (
            f"force_video 应触发视频事件，实际: {result['video_events']}"
        )
        assert "video_render" in result["steps"], (
            f"按需渲染应包含 video_render step，实际 steps: {result['steps']}"
        )

    def test_on_demand_video_url_contains_cache(self):
        """按需渲染的 video_url 应包含 /cache/ 路径。"""
        result = call_chat_api(
            "帮我画一个二次函数的图像",
            force_video=True,
        )

        assert len(result["video_events"]) >= 1, "应有 video 事件"
        video = result["video_events"][0]
        assert "/cache/" in video.get("video_url", ""), (
            f"按需渲染 video_url 应含 /cache/，实际: {video}"
        )


# ---------------------------------------------------------------------------
# 路径 C：静默跳过
# ---------------------------------------------------------------------------


class TestVideoSilentSkip:
    """静默跳过测试：普通查询和闲聊不应触发视频。"""

    def test_simple_query_no_video(self):
        """简单数学查询不应有 video 事件。"""
        result = call_chat_api("1+1等于几？")

        assert result["answer"], "应有回答"
        assert len(result["video_events"]) == 0, (
            f"简单查询不应有 video 事件，实际: {result['video_events']}"
        )

    def test_chitchat_no_video(self):
        """闲聊不应有 video 事件。"""
        result = call_chat_api("你好")

        assert result["answer"], "应有回答"
        assert len(result["video_events"]) == 0, (
            f"闲聊不应有 video 事件，实际: {result['video_events']}"
        )


# ---------------------------------------------------------------------------
# video 事件格式一致性
# ---------------------------------------------------------------------------


class TestVideoEventFormat:
    """video 事件格式一致性测试。"""

    def test_video_event_keys(self):
        """video 事件应包含 type/video_url/title/duration 四个字段。"""
        result = call_chat_api("什么是极限？极限的定义是什么？")

        assert len(result["video_events"]) >= 1, (
            "应有至少一个 video 事件"
        )

        for video in result["video_events"]:
            fields = set(video.keys())
            missing = REQUIRED_VIDEO_FIELDS - fields
            assert not missing, f"video 事件缺少字段: {missing}，实际: {video}"
            assert video["type"] == "video"
            assert isinstance(video["video_url"], str) and video["video_url"], (
                f"video_url 应为非空字符串，实际: {video['video_url']}"
            )
            assert isinstance(video["title"], str) and video["title"], (
                f"title 应为非空字符串，实际: {video['title']}"
            )
            assert isinstance(video["duration"], int), (
                f"duration 应为整数，实际: {video['duration']}"
            )
