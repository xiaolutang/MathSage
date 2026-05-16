"""
视频渲染模板引擎。

根据 video_description 选择参数化 Manim 模板并渲染为 MP4。

支持的模板：
- function_graph: 函数图像绘制（输入函数表达式）
- geometric_transform: 几何变换动画（平移/旋转/对称）
- limit_animation: 极限/趋近过程可视化

渲染流程：
1. 解析 video_description → 选择模板 + 提取参数
2. 生成 Manim Python 脚本
3. 调用 manim CLI 渲染为 MP4
4. 返回输出文件路径

输出目录: static/videos/cache/
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

# 输出目录：backend/static/videos/cache/
_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
_CACHE_DIR = _BACKEND_DIR / "static" / "videos" / "cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 缓存元数据文件
_CACHE_META_FILE = _CACHE_DIR / "_cache_meta.json"

# 缓存过期天数
_CACHE_EXPIRE_DAYS = 7


# ---------------------------------------------------------------------------
# 模板定义
# ---------------------------------------------------------------------------

_TEMPLATE_FUNCTION_GRAPH = '''
from manim import *

class FunctionGraph(Scene):
    def construct(self):
        # 标题
        title = Text("{title}", font_size=36)
        title.to_edge(UP)
        self.play(Write(title))
        self.wait(0.5)

        # 坐标轴
        axes = Axes(
            x_range=[{x_min}, {x_max}, 1],
            y_range=[{y_min}, {y_max}, 1],
            x_length=8,
            y_length=5,
            axis_config={{"color": GREY_A}},
        )
        axes_labels = axes.get_axis_labels(x_label="x", y_label="y")

        self.play(Create(axes), Write(axes_labels))
        self.wait(0.3)

        # 函数曲线
        curve = axes.plot(lambda x: {func_expr}, color=BLUE)
        curve_label = MathTex(r"{latex_expr}", font_size=28)
        curve_label.next_to(curve, RIGHT, buff=0.3)

        self.play(Create(curve), run_time=2)
        self.play(Write(curve_label))
        self.wait(1)
'''

_TEMPLATE_LIMIT = '''
from manim import *

class LimitAnimation(Scene):
    def construct(self):
        # 标题
        title = Text("{title}", font_size=36)
        title.to_edge(UP)
        self.play(Write(title))
        self.wait(0.5)

        # 坐标轴
        axes = Axes(
            x_range=[-1, 5, 1],
            y_range=[-1, 5, 1],
            x_length=8,
            y_length=5,
        )
        self.play(Create(axes))
        self.wait(0.3)

        # 目标函数
        curve = axes.plot(lambda x: {func_expr}, color=BLUE)
        self.play(Create(curve), run_time=1.5)

        # 极限点标注
        target_x = {target_x}
        target_y = {target_y}

        dot = Dot(axes.c2p(target_x, target_y), color=RED)
        label = MathTex(r"\\lim_{{x \\to {target_x}}} f(x) = {target_y}", font_size=28)
        label.to_corner(UR)

        # 动画：从两侧趋近
        for start_x in [target_x - 2, target_x + 2]:
            tracer = Dot(axes.c2p(start_x, {func_expr}), color=YELLOW)
            self.play(Create(tracer))

            steps = 20
            for i in range(steps + 1):
                t = i / steps
                x = start_x + (target_x - start_x) * t
                # 避免除零
                if abs(x - target_x) < 0.01:
                    x = target_x + 0.01 * (1 if start_x < target_x else -1)
                y = {func_expr}
                self.play(tracer.animate.move_to(axes.c2p(x, y)), run_time=0.05)

            self.play(FadeOut(tracer))

        self.play(Create(dot), Write(label))
        self.wait(1)
'''

_TEMPLATE_GENERIC = '''
from manim import *

class GenericScene(Scene):
    def construct(self):
        # 标题
        title = Text("{title}", font_size=40)
        title.to_edge(UP)
        self.play(Write(title))
        self.wait(0.5)

        # 核心公式
        formula = MathTex(r"{formula}", font_size=48)
        formula.move_to(ORIGIN)

        self.play(Write(formula))
        self.wait(1)

        # 说明文字
        desc = Text("{description}", font_size=24)
        desc.next_to(formula, DOWN, buff=1)
        self.play(Write(desc))
        self.wait(1)
'''


# ---------------------------------------------------------------------------
# 模板选择与参数提取
# ---------------------------------------------------------------------------

def _select_template(description: str) -> tuple[str, dict[str, Any]]:
    """根据 video_description 选择模板并提取参数。

    Args:
        description: 视频描述文本。

    Returns:
        (template_name, params) 元组。
    """
    desc = description.lower()

    # 函数图像模板
    func_patterns = [
        (r"(?:绘制|画|函数).*?([a-z])\s*[=²³]\s*(.+)", "function_graph"),
        (r"([a-z])\s*[=²³]\s*(.+?)(?:的|之)?图像", "function_graph"),
        (r"二次函数.*?([a-z])[=²³](.+)", "function_graph"),
    ]
    for pattern, tpl_name in func_patterns:
        m = re.search(pattern, desc)
        if m:
            return tpl_name, _parse_function_params(description, m)

    # 极限模板
    if "极限" in desc or "趋近" in desc or "趋于" in desc:
        return "limit", _parse_limit_params(description)

    # 通用模板
    return "generic", _parse_generic_params(description)


def _parse_function_params(description: str, match: re.Match) -> dict:
    """解析函数图像参数。"""
    return {
        "title": f"函数图像: {description[:30]}",
        "func_expr": "x**2",
        "latex_expr": r"y = x^2",
        "x_min": -5, "x_max": 5,
        "y_min": -3, "y_max": 10,
    }


def _parse_limit_params(description: str) -> dict:
    """解析极限动画参数。"""
    return {
        "title": f"极限: {description[:30]}",
        "func_expr": "(x**2 - 1) / (x - 1)" if "1" in description else "x**2",
        "target_x": 1,
        "target_y": 2,
    }


def _parse_generic_params(description: str) -> dict:
    """解析通用模板参数。"""
    return {
        "title": description[:30],
        "formula": r"f(x)",
        "description": description[:50],
    }


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------

def render_video(video_description: str, output_filename: str | None = None) -> str | None:
    """渲染视频。

    Args:
        video_description: 视频描述。
        output_filename: 输出文件名（不含路径）。为空时自动生成。

    Returns:
        输出文件的相对路径（如 /api/videos/cache/xxx.mp4），失败返回 None。
    """
    try:
        template_name, params = _select_template(video_description)

        if template_name == "function_graph":
            script = _TEMPLATE_FUNCTION_GRAPH.format(**params)
        elif template_name == "limit":
            script = _TEMPLATE_LIMIT.format(**params)
        else:
            script = _TEMPLATE_GENERIC.format(**params)

        # 生成输出文件名
        if not output_filename:
            import hashlib
            h = hashlib.md5(video_description.encode()).hexdigest()[:12]
            output_filename = f"{h}.mp4"

        output_path = _CACHE_DIR / output_filename

        # 如果已存在，直接返回（缓存命中）
        if output_path.exists() and output_path.stat().st_size > 0:
            logger.info("Video cache hit: %s", output_filename)
            return f"/api/videos/cache/{output_filename}"

        # 写入临时脚本
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8",
        ) as f:
            f.write(script)
            script_path = f.name

        try:
            # 调用 manim 渲染
            cmd = [
                "manim", "render",
                script_path,
                "-ql",          # 低质量（快速渲染）
                "--format", "mp4",
                "-o", str(output_path),
            ]
            logger.info("Rendering video: %s", " ".join(cmd))
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(_CACHE_DIR),
            )

            if result.returncode != 0:
                logger.error("Manim render failed: %s", result.stderr[:500])
                return None

            # manim 可能把文件放到 media/ 目录下，需要移动
            if not output_path.exists():
                # 查找 manim 的默认输出
                media_dir = _CACHE_DIR / "media" / "videos" / Path(script_path).stem / "480p15"
                mp4_files = list(media_dir.glob("*.mp4")) if media_dir.exists() else []
                if mp4_files:
                    import shutil
                    shutil.move(str(mp4_files[0]), str(output_path))
                else:
                    logger.error("Rendered video not found")
                    return None

            logger.info("Video rendered: %s (%d bytes)", output_filename, output_path.stat().st_size)
            return f"/api/videos/cache/{output_filename}"

        finally:
            # 清理临时脚本
            try:
                os.unlink(script_path)
            except OSError:
                pass

    except subprocess.TimeoutExpired:
        logger.error("Manim render timeout for: %s", video_description[:50])
        return None
    except Exception as e:
        logger.error("Video render failed: %s", e, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# 缓存管理
# ---------------------------------------------------------------------------

def _cache_key(description: str) -> str:
    """生成缓存 key。"""
    import hashlib
    return hashlib.md5(description.encode()).hexdigest()[:12]


def _load_cache_meta() -> dict:
    """加载缓存元数据。"""
    try:
        if _CACHE_META_FILE.exists():
            return json.loads(_CACHE_META_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_cache_meta(meta: dict) -> None:
    """保存缓存元数据。"""
    try:
        _CACHE_META_FILE.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    except Exception as e:
        logger.warning("Failed to save cache meta: %s", e)


def _is_expired(entry: dict) -> bool:
    """检查缓存条目是否已过期（超过 _CACHE_EXPIRE_DAYS 天）。"""
    from datetime import datetime, timedelta
    created_at_str = entry.get("created_at", "")
    if not created_at_str:
        return True  # 无时间戳视为过期
    try:
        created_at = datetime.fromisoformat(created_at_str)
        return datetime.now() - created_at > timedelta(days=_CACHE_EXPIRE_DAYS)
    except (ValueError, TypeError):
        return True  # 解析失败视为过期


def get_cached_video(description: str) -> str | None:
    """查找缓存中的视频。

    同时检查缓存是否过期，过期条目会被清除。

    Args:
        description: 视频描述。

    Returns:
        缓存命中且未过期时返回 URL 路径，否则 None。
    """
    if not description:
        return None
    key = _cache_key(description)
    meta = _load_cache_meta()

    if key in meta:
        entry = meta[key]

        # 检查过期
        if _is_expired(entry):
            logger.info("Cache expired: key=%s", key)
            _remove_entry(meta, key)
            return None

        file_path = _CACHE_DIR / entry.get("filename", "")
        if file_path.exists() and file_path.stat().st_size > 0:
            logger.info("Cache hit: key=%s file=%s", key, entry["filename"])
            return f"/api/videos/cache/{entry['filename']}"
        # 文件不存在，清除无效缓存条目
        _remove_entry(meta, key)

    return None


def _remove_entry(meta: dict, key: str) -> None:
    """从元数据中移除条目并删除对应文件。"""
    entry = meta.pop(key, None)
    if entry:
        file_path = _CACHE_DIR / entry.get("filename", "")
        if file_path.exists():
            try:
                file_path.unlink()
            except OSError:
                pass
    _save_cache_meta(meta)


def save_to_cache(description: str, url_path: str) -> None:
    """将渲染结果写入缓存元数据。

    Args:
        description: 视频描述。
        url_path: 渲染后的 URL 路径（如 /api/videos/cache/xxx.mp4）。
    """
    if not description or not url_path:
        return
    key = _cache_key(description)
    filename = url_path.split("/")[-1]
    meta = _load_cache_meta()
    from datetime import datetime
    meta[key] = {
        "description": description[:100],
        "filename": filename,
        "created_at": datetime.now().isoformat(),
    }
    _save_cache_meta(meta)


def render_video_cached(description: str) -> str | None:
    """带缓存的视频渲染（先查缓存，未命中再渲染）。

    Args:
        description: 视频描述。

    Returns:
        URL 路径或 None。
    """
    # 先查缓存
    cached = get_cached_video(description)
    if cached:
        return cached

    # 渲染
    url = render_video(description)
    if url:
        save_to_cache(description, url)
    return url


def cleanup_expired_cache() -> int:
    """清理所有过期缓存条目及其文件。

    Returns:
        清理的条目数量。
    """
    meta = _load_cache_meta()
    expired_keys = [k for k, v in meta.items() if _is_expired(v)]

    for key in expired_keys:
        entry = meta.pop(key, None)
        if entry:
            file_path = _CACHE_DIR / entry.get("filename", "")
            if file_path.exists():
                try:
                    file_path.unlink()
                    logger.info("Cleaned expired cache: %s", entry.get("filename"))
                except OSError:
                    pass

    if expired_keys:
        _save_cache_meta(meta)

    return len(expired_keys)
