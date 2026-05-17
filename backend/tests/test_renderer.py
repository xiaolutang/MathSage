"""
B07 - 视频渲染模板引擎单元测试。

测试模板选择、参数提取、缓存管理、异常安全。
不依赖 manim CLI，纯逻辑测试。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.video.renderer import (
    _cache_key,
    _is_expired,
    _select_template,
    get_cached_video,
    render_video,
    render_video_cached,
    save_to_cache,
    cleanup_expired_cache,
    _load_cache_meta,
    _CACHE_DIR,
    _CACHE_META_FILE,
    _CACHE_EXPIRE_DAYS,
)


# ---------------------------------------------------------------------------
# _select_template: 模板选择
# ---------------------------------------------------------------------------

class TestSelectTemplate:
    """模板选择逻辑测试。"""

    def test_function_graph_quadratic(self):
        """二次函数描述选择 function_graph 模板。"""
        tpl, params = _select_template("绘制二次函数 y=x^2+2x-3 的图像")
        assert tpl == "function_graph"
        assert "title" in params
        assert "func_expr" in params

    def test_function_graph_draw(self):
        """'画...图像' 格式选择 function_graph 模板。"""
        tpl, _ = _select_template("画 y=2x+1 的图像")
        assert tpl == "function_graph"

    def test_function_graph_explicit(self):
        """显式函数表达式匹配。"""
        tpl, _ = _select_template("函数图像 y=sin(x)")
        assert tpl == "function_graph"

    def test_limit_keyword(self):
        """'极限' 关键词选择 limit 模板。"""
        tpl, params = _select_template("极限趋近过程 lim(x->0) sin(x)/x")
        assert tpl == "limit"
        assert "target_x" in params
        assert "target_y" in params

    def test_approach_keyword(self):
        """'趋近' 关键词选择 limit 模板。"""
        tpl, _ = _select_template("趋近于某点的极限")
        assert tpl == "limit"

    def test_tendency_keyword(self):
        """'趋于' 关键词选择 limit 模板。"""
        tpl, _ = _select_template("趋于无穷大的极限")
        assert tpl == "limit"

    def test_generic_fallback(self):
        """不匹配任何模式的描述走 generic 模板。"""
        tpl, params = _select_template("数列求和公式推导")
        assert tpl == "generic"
        assert "formula" in params

    def test_empty_string_generic(self):
        """空字符串走 generic 模板。"""
        tpl, _ = _select_template("")
        assert tpl == "generic"

    def test_whitespace_generic(self):
        """纯空白字符串走 generic 模板。"""
        tpl, _ = _select_template("   ")
        assert tpl == "generic"


# ---------------------------------------------------------------------------
# _cache_key: 缓存 key 生成
# ---------------------------------------------------------------------------

class TestCacheKey:
    """缓存 key 生成测试。"""

    def test_key_length(self):
        """缓存 key 为 12 个字符。"""
        key = _cache_key("测试描述")
        assert len(key) == 12

    def test_deterministic(self):
        """相同输入生成相同 key。"""
        key1 = _cache_key("绘制 y=x^2")
        key2 = _cache_key("绘制 y=x^2")
        assert key1 == key2

    def test_different_input_different_key(self):
        """不同输入生成不同 key。"""
        key1 = _cache_key("绘制 y=x^2")
        key2 = _cache_key("极限趋近")
        assert key1 != key2


# ---------------------------------------------------------------------------
# 缓存管理
# ---------------------------------------------------------------------------

class TestCacheManagement:
    """缓存元数据管理测试。"""

    def test_save_and_load(self):
        """保存后能加载到对应条目。"""
        save_to_cache("test_b07_save_load", "/api/videos/cache/test_b07_sl.mp4")
        meta = _load_cache_meta()
        key = _cache_key("test_b07_save_load")
        assert key in meta
        assert meta[key]["filename"] == "test_b07_sl.mp4"

    def test_meta_entry_structure(self):
        """缓存条目包含必要字段。"""
        save_to_cache("test_b07_structure", "/api/videos/cache/test_b07_st.mp4")
        meta = _load_cache_meta()
        key = _cache_key("test_b07_structure")
        entry = meta[key]
        assert "description" in entry
        assert "filename" in entry
        assert "created_at" in entry

    def test_get_cached_video_file_not_exist(self):
        """文件不存在时返回 None。"""
        save_to_cache("test_b07_noexist", "/api/videos/cache/nonexistent_xyz.mp4")
        result = get_cached_video("test_b07_noexist")
        assert result is None

    def test_get_cached_video_cleans_invalid(self):
        """文件不存在时清理无效缓存条目。"""
        save_to_cache("test_b07_clean", "/api/videos/cache/nonexistent_clean.mp4")
        # get_cached_video 发现文件不存在会清理条目
        get_cached_video("test_b07_clean")
        meta = _load_cache_meta()
        key = _cache_key("test_b07_clean")
        assert key not in meta

    def test_get_uncached_returns_none(self):
        """未缓存的描述返回 None。"""
        result = get_cached_video("从未缓存过的描述_abc123")
        assert result is None


# ---------------------------------------------------------------------------
# render_video: 异常安全
# ---------------------------------------------------------------------------

class TestRenderVideoExceptionSafety:
    """render_video 异常安全测试。"""

    @mock.patch("app.video.renderer.subprocess.run")
    def test_successful_render(self, mock_run):
        """manim 正常渲染时返回 URL 路径。"""
        # 模拟 manim 输出文件
        mock_run.return_value = mock.Mock(returncode=0, stderr="")

        # 确保输出文件存在
        output_filename = "test_success_b07.mp4"
        output_path = _CACHE_DIR / output_filename
        output_path.write_bytes(b"fake mp4 content")

        try:
            result = render_video("绘制 y=x^2 的图像", output_filename=output_filename)
            assert result is not None
            assert "/api/videos/cache/" in result
            assert output_filename in result
        finally:
            if output_path.exists():
                output_path.unlink()

    def test_empty_description_returns_none(self):
        """空描述返回 None（manim 渲染失败）。"""
        result = render_video("")
        assert result is None

    def test_none_description_returns_none(self):
        """None 描述返回 None。"""
        result = render_video(None)
        assert result is None

    @mock.patch("app.video.renderer.subprocess.run")
    def test_manim_failure_returns_none(self, mock_run):
        """manim 渲染失败返回 None。"""
        mock_run.return_value = mock.Mock(returncode=1, stderr="Error")
        result = render_video("绘制 y=x^2", output_filename="fail_b07.mp4")
        assert result is None

    @mock.patch("app.video.renderer.subprocess.run")
    def test_manim_timeout_returns_none(self, mock_run):
        """manim 超时返回 None。"""
        import subprocess
        mock_run.side_effect = subprocess.TimeoutExpired("manim", 60)
        result = render_video("绘制 y=x^2", output_filename="timeout_b07.mp4")
        assert result is None

    def test_existing_file_cache_hit(self):
        """已有文件直接返回（缓存命中）。"""
        output_filename = "cache_hit_b07.mp4"
        output_path = _CACHE_DIR / output_filename

        # 创建假文件
        output_path.write_bytes(b"cached content")

        try:
            result = render_video("缓存命中测试_b07", output_filename=output_filename)
            assert result is not None
            assert output_filename in result
        finally:
            if output_path.exists():
                output_path.unlink()

    @mock.patch("app.video.renderer.subprocess.run")
    def test_generic_template_render(self, mock_run):
        """通用模板可以渲染。"""
        mock_run.return_value = mock.Mock(returncode=0, stderr="")
        output_filename = "generic_b07.mp4"
        output_path = _CACHE_DIR / output_filename
        output_path.write_bytes(b"generic content")

        try:
            result = render_video("任意数学描述", output_filename=output_filename)
            assert result is not None
        finally:
            if output_path.exists():
                output_path.unlink()


# ---------------------------------------------------------------------------
# render_video_cached: 缓存优先渲染
# ---------------------------------------------------------------------------

class TestRenderVideoCached:
    """带缓存的渲染测试。"""

    @mock.patch("app.video.renderer.render_video")
    @mock.patch("app.video.renderer.get_cached_video")
    def test_cache_hit_returns_cached(self, mock_get, mock_render):
        """缓存命中直接返回。"""
        mock_get.return_value = "/api/videos/cache/cached.mp4"
        result = render_video_cached("绘制 y=x^2")
        assert result == "/api/videos/cache/cached.mp4"
        mock_render.assert_not_called()

    @mock.patch("app.video.renderer.save_to_cache")
    @mock.patch("app.video.renderer.render_video")
    @mock.patch("app.video.renderer.get_cached_video")
    def test_cache_miss_renders_and_saves(self, mock_get, mock_render, mock_save):
        """缓存未命中时渲染并保存。"""
        mock_get.return_value = None
        mock_render.return_value = "/api/videos/cache/new.mp4"

        result = render_video_cached("新描述_xyz")

        assert result == "/api/videos/cache/new.mp4"
        mock_render.assert_called_once_with("新描述_xyz")
        mock_save.assert_called_once()

    @mock.patch("app.video.renderer.render_video")
    @mock.patch("app.video.renderer.get_cached_video")
    def test_render_failure_returns_none(self, mock_get, mock_render):
        """渲染失败返回 None。"""
        mock_get.return_value = None
        mock_render.return_value = None

        result = render_video_cached("渲染失败测试")
        assert result is None


# ---------------------------------------------------------------------------
# 模板脚本生成
# ---------------------------------------------------------------------------

class TestTemplateScriptGeneration:
    """验证生成的 Manim 脚本包含必要元素。"""

    def test_function_graph_template_has_axes(self):
        """函数图像模板包含坐标轴定义。"""
        from app.video.renderer import _TEMPLATE_FUNCTION_GRAPH
        assert "Axes(" in _TEMPLATE_FUNCTION_GRAPH
        assert "plot(" in _TEMPLATE_FUNCTION_GRAPH

    def test_limit_template_has_tracer(self):
        """极限模板包含追踪动画。"""
        from app.video.renderer import _TEMPLATE_LIMIT
        assert "tracer" in _TEMPLATE_LIMIT
        assert "lim" in _TEMPLATE_LIMIT

    def test_generic_template_has_math(self):
        """通用模板包含 MathTex。"""
        from app.video.renderer import _TEMPLATE_GENERIC
        assert "MathTex(" in _TEMPLATE_GENERIC
        assert "Text(" in _TEMPLATE_GENERIC

    def test_function_graph_params_fill(self):
        """函数图像模板参数填充后是合法 Python。"""
        from app.video.renderer import _TEMPLATE_FUNCTION_GRAPH
        params = {
            "title": "测试标题",
            "func_expr": "x**2",
            "latex_expr": r"y = x^2",
            "x_min": -5, "x_max": 5,
            "y_min": -3, "y_max": 10,
        }
        script = _TEMPLATE_FUNCTION_GRAPH.format(**params)
        assert "测试标题" in script
        assert "x**2" in script
        # 编译检查
        compile(script, "<test>", "exec")


# ---------------------------------------------------------------------------
# B08: 缓存过期清理
# ---------------------------------------------------------------------------

class TestCacheExpiration:
    """B08 - 缓存过期清理测试。"""

    def test_is_expired_old_entry(self):
        """超过 7 天的条目标记为过期。"""
        from datetime import datetime, timedelta
        old_time = (datetime.now() - timedelta(days=_CACHE_EXPIRE_DAYS + 1)).isoformat()
        entry = {"created_at": old_time, "filename": "old.mp4", "description": "old"}
        assert _is_expired(entry) is True

    def test_is_expired_recent_entry(self):
        """7 天内的条目不过期。"""
        from datetime import datetime
        recent_time = datetime.now().isoformat()
        entry = {"created_at": recent_time, "filename": "new.mp4", "description": "new"}
        assert _is_expired(entry) is False

    def test_is_expired_no_timestamp(self):
        """无时间戳的条目视为过期。"""
        entry = {"filename": "no_time.mp4", "description": "no time"}
        assert _is_expired(entry) is True

    def test_is_expired_invalid_timestamp(self):
        """无效时间戳视为过期。"""
        entry = {"created_at": "not-a-date", "filename": "bad.mp4", "description": "bad"}
        assert _is_expired(entry) is True

    def test_cleanup_removes_expired_entries(self):
        """cleanup_expired_cache 删除过期条目和文件。"""
        from datetime import datetime, timedelta

        # 创建一个过期缓存文件
        expired_filename = "expired_b08_test.mp4"
        expired_path = _CACHE_DIR / expired_filename
        expired_path.write_bytes(b"expired content")

        # 创建一个有效缓存文件
        valid_filename = "valid_b08_test.mp4"
        valid_path = _CACHE_DIR / valid_filename
        valid_path.write_bytes(b"valid content")

        old_time = (datetime.now() - timedelta(days=_CACHE_EXPIRE_DAYS + 1)).isoformat()
        recent_time = datetime.now().isoformat()

        try:
            # 写入元数据：一个过期，一个有效
            meta = {
                "expired_key_b08": {
                    "description": "过期测试",
                    "filename": expired_filename,
                    "created_at": old_time,
                },
                "valid_key_b08": {
                    "description": "有效测试",
                    "filename": valid_filename,
                    "created_at": recent_time,
                },
            }
            _CACHE_META_FILE.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
            )

            removed = cleanup_expired_cache()

            assert removed == 1
            assert not expired_path.exists()  # 过期文件被删除
            assert valid_path.exists()  # 有效文件保留

            # 元数据中只保留有效条目
            remaining = _load_cache_meta()
            assert "valid_key_b08" in remaining
            assert "expired_key_b08" not in remaining
        finally:
            for p in [expired_path, valid_path]:
                if p.exists():
                    p.unlink()

    def test_cleanup_all_expired(self):
        """所有条目都过期时，全部清除。"""
        from datetime import datetime, timedelta

        filenames = ["all_exp_1_b08.mp4", "all_exp_2_b08.mp4"]
        old_time = (datetime.now() - timedelta(days=10)).isoformat()

        try:
            for fn in filenames:
                (_CACHE_DIR / fn).write_bytes(b"old")

            meta = {
                f"key_{i}_b08": {
                    "description": f"old_{i}",
                    "filename": fn,
                    "created_at": old_time,
                }
                for i, fn in enumerate(filenames)
            }
            _CACHE_META_FILE.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
            )

            removed = cleanup_expired_cache()
            assert removed == 2
            assert _load_cache_meta() == {}

            for fn in filenames:
                assert not (_CACHE_DIR / fn).exists()
        finally:
            for fn in filenames:
                p = _CACHE_DIR / fn
                if p.exists():
                    p.unlink()

    def test_cleanup_empty_meta_safe(self):
        """空元数据时 cleanup 安全执行。"""
        _CACHE_META_FILE.write_text("{}", encoding="utf-8")
        removed = cleanup_expired_cache()
        assert removed == 0

    def test_get_cached_video_skips_expired(self):
        """get_cached_video 跳过过期条目。"""
        from datetime import datetime, timedelta

        desc = "过期缓存查询测试_b08"
        old_time = (datetime.now() - timedelta(days=10)).isoformat()
        key = _cache_key(desc)

        fake_file = _CACHE_DIR / "expired_get_b08.mp4"
        fake_file.write_bytes(b"old")

        try:
            meta = {
                key: {
                    "description": desc,
                    "filename": "expired_get_b08.mp4",
                    "created_at": old_time,
                }
            }
            _CACHE_META_FILE.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
            )

            result = get_cached_video(desc)
            assert result is None
            # 过期条目被清理
            assert key not in _load_cache_meta()
            # 过期文件被删除
            assert not fake_file.exists()
        finally:
            if fake_file.exists():
                fake_file.unlink()
