"""
B13 - 视频渲染真实单元测试。

不 mock subprocess.run，真实调用 manim CLI 验证三种模板能渲染出合法 MP4，
以及 render_video_cached 缓存流程。

manim 不可用时全部 skip，不报错。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.video.renderer import (
    _cache_key,
    _load_cache_meta,
    _save_cache_meta,
    _CACHE_DIR,
    _CACHE_META_FILE,
    get_cached_video,
    render_video,
    render_video_cached,
    save_to_cache,
)


# ---------------------------------------------------------------------------
# manim 可用性检测
# ---------------------------------------------------------------------------

def _manim_available() -> bool:
    """检测 manim CLI 是否可用且能正常执行。"""
    if not shutil.which("manim"):
        return False
    try:
        result = subprocess.run(
            ["manim", "--version"],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0
    except Exception:
        return False


# 模块级 skipif：manim 不可用时跳过全部测试
pytestmark = pytest.mark.skipif(
    not _manim_available(),
    reason="manim CLI not available",
)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _assert_valid_mp4(path: Path) -> None:
    """断言文件存在、非空、且包含 MP4 ftyp 魔数。"""
    assert path.exists(), f"MP4 文件不存在: {path}"
    assert path.stat().st_size > 0, f"MP4 文件为空: {path}"
    header = path.read_bytes()[:12]
    # MP4 ftyp box: bytes 4-7 = "ftyp"
    assert b"ftyp" in header, f"文件不含 ftyp 魔数: {path}"


def _cleanup_test_artifacts(prefix: str = "b13_") -> None:
    """清理测试生成的 MP4 文件和 manim 中间产物。"""
    # 清理指定前缀的 mp4
    for f in _CACHE_DIR.glob(f"{prefix}*.mp4"):
        f.unlink(missing_ok=True)
    # 清理 manim 的 media/ 中间目录
    media_dir = _CACHE_DIR / "media"
    if media_dir.exists():
        shutil.rmtree(media_dir, ignore_errors=True)


def _remove_cache_entry(desc: str) -> None:
    """从缓存元数据中移除指定描述的条目。"""
    key = _cache_key(desc)
    meta = _load_cache_meta()
    if key in meta:
        entry = meta.pop(key)
        # 同时删除对应文件
        fn = entry.get("filename", "")
        if fn:
            fp = _CACHE_DIR / fn
            if fp.exists():
                fp.unlink(missing_ok=True)
        _save_cache_meta(meta)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_test_cache():
    """每个测试前后清理测试生成的缓存文件。"""
    yield
    _cleanup_test_artifacts()


# ---------------------------------------------------------------------------
# TC-1: generic 模板渲染出 MP4
# ---------------------------------------------------------------------------

class TestGenericTemplate:
    """generic 模板真实渲染测试。"""

    def test_generic_template_renders_mp4(self):
        """generic 模板渲染出合法 MP4 文件。"""
        result = render_video(
            "数列求和公式推导",
            output_filename="b13_generic.mp4",
        )
        assert result is not None, "render_video 返回 None（渲染失败）"
        assert result.endswith(".mp4")

        file_path = _CACHE_DIR / "b13_generic.mp4"
        _assert_valid_mp4(file_path)


# ---------------------------------------------------------------------------
# TC-2: function_graph 模板渲染出 MP4
# ---------------------------------------------------------------------------

class TestFunctionGraphTemplate:
    """function_graph 模板真实渲染测试。"""

    def test_function_graph_template_renders_mp4(self):
        """function_graph 模板渲染出合法 MP4 文件。"""
        result = render_video(
            "绘制 y=x^2 的图像",
            output_filename="b13_func_graph.mp4",
        )
        assert result is not None, "render_video 返回 None（渲染失败）"
        assert result.endswith(".mp4")

        file_path = _CACHE_DIR / "b13_func_graph.mp4"
        _assert_valid_mp4(file_path)


# ---------------------------------------------------------------------------
# TC-3: limit 模板渲染出 MP4
# ---------------------------------------------------------------------------

class TestLimitTemplate:
    """limit 模板真实渲染测试。"""

    def test_limit_template_renders_mp4(self):
        """limit 模板渲染出合法 MP4 文件。"""
        result = render_video(
            "极限趋近过程 lim(x->1) (x^2-1)/(x-1)",
            output_filename="b13_limit.mp4",
        )
        assert result is not None, "render_video 返回 None（渲染失败）"
        assert result.endswith(".mp4")

        file_path = _CACHE_DIR / "b13_limit.mp4"
        _assert_valid_mp4(file_path)


# ---------------------------------------------------------------------------
# TC-4: 相同描述第二次调用走文件缓存（mtime 不变）
# ---------------------------------------------------------------------------

class TestFileCacheHit:
    """文件缓存命中测试。"""

    def test_same_description_uses_file_cache(self):
        """相同描述第二次调用走文件缓存（mtime 不变）。"""
        # 第一次渲染
        result1 = render_video(
            "缓存测试_b13_same",
            output_filename="b13_same.mp4",
        )
        assert result1 is not None
        mtime1 = (_CACHE_DIR / "b13_same.mp4").stat().st_mtime

        # 第二次调用（文件已存在，直接返回）
        result2 = render_video(
            "缓存测试_b13_same",
            output_filename="b13_same.mp4",
        )
        assert result2 is not None
        mtime2 = (_CACHE_DIR / "b13_same.mp4").stat().st_mtime

        assert mtime1 == mtime2, "文件被重新渲染了（mtime 变化），缓存未命中"


# ---------------------------------------------------------------------------
# TC-5: 不同描述生成不同文件
# ---------------------------------------------------------------------------

class TestDifferentDescriptionDifferentFile:
    """不同描述生成不同文件测试。"""

    def test_different_description_different_file(self):
        """不同描述生成不同的 MD5 hash 文件名。"""
        key1 = _cache_key("描述A_b13_diff")
        key2 = _cache_key("描述B_b13_diff")
        assert key1 != key2, "不同描述生成了相同的缓存 key"


# ---------------------------------------------------------------------------
# TC-6: render_video_cached miss -> render -> write cache -> second call hit
# ---------------------------------------------------------------------------

class TestRenderVideoCachedFlow:
    """render_video_cached 完整缓存流程测试。"""

    def test_render_video_cached_miss_then_hit(self):
        """render_video_cached: miss -> render -> write cache -> second call hit。"""
        desc = "完整缓存流程测试_b13_cached"

        # 确保缓存干净：移除元数据条目和文件
        _remove_cache_entry(desc)

        # 第一次：miss -> render -> save_to_cache
        result1 = render_video_cached(desc)
        assert result1 is not None, "首次渲染返回 None"

        # 验证缓存元数据已写入
        key = _cache_key(desc)
        meta_after = _load_cache_meta()
        assert key in meta_after, "缓存元数据未写入"

        # 记录文件 mtime
        filename = result1.split("/")[-1]
        file_path = _CACHE_DIR / filename
        mtime_before = file_path.stat().st_mtime

        # 第二次：hit（走缓存路径）
        result2 = render_video_cached(desc)
        assert result2 is not None
        assert result2 == result1, "第二次返回的 URL 与第一次不同"

        mtime_after = file_path.stat().st_mtime
        assert mtime_before == mtime_after, "缓存命中但文件被重新渲染了"


# ---------------------------------------------------------------------------
# TC-7: 缓存元数据条目含必要字段
# ---------------------------------------------------------------------------

class TestCacheMetaEntryFields:
    """缓存元数据完整性测试。"""

    def test_cache_meta_entry_has_required_fields(self):
        """缓存元数据条目含必要字段：description、filename、created_at。"""
        desc = "元数据字段测试_b13_meta"
        url_path = "/api/videos/cache/b13_meta.mp4"

        # 确保清理
        _remove_cache_entry(desc)

        # 创建假文件（save_to_cache 不创建文件，但 get_cached_video 检查文件存在）
        fake_file = _CACHE_DIR / "b13_meta.mp4"
        fake_file.write_bytes(b"fake mp4 for meta test")

        try:
            save_to_cache(desc, url_path)

            key = _cache_key(desc)
            meta = _load_cache_meta()
            assert key in meta, "缓存元数据条目不存在"

            entry = meta[key]
            assert "description" in entry, "缺少 description 字段"
            assert "filename" in entry, "缺少 filename 字段"
            assert "created_at" in entry, "缺少 created_at 字段"

            # 验证 created_at 是合法 ISO 格式时间戳
            created_at = entry["created_at"]
            datetime.fromisoformat(created_at)  # 不抛异常即为合法

            # 验证字段值合理
            assert entry["filename"] == "b13_meta.mp4"
            assert desc[:100] in entry["description"]
        finally:
            _remove_cache_entry(desc)
            if fake_file.exists():
                fake_file.unlink(missing_ok=True)
