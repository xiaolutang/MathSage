"""
导数几何意义教学动画 — 3Blue1Brown 风格（含语音旁白 + 字幕）

教学内容：f'(x₀) = 切线斜率（割线逼近切线）
叙事结构：引入 → 割线与平均变化率 → 割线逼近切线 → 结论

渲染命令：
    python3 manim_scenes/render_derivative.py          # 一键渲染
    manim -pql derivative.py DerivativeScene            # 仅渲染视频
"""

import asyncio
import subprocess
from pathlib import Path

# ─── 旁白脚本（每段旁白对应一幕）─────────────────────────────
NARRATION_SEGMENTS = [
    {
        "id": "intro",
        "text": "导数告诉我们函数在某一点的变化快慢。但「变化率」在几何上意味着什么？让我们从一条曲线开始探索。",
    },
    {
        "id": "secant",
        "text": (
            "来看 y 等于 x 平方的图像。"
            "在曲线上取两个点 P 和 Q，用直线连起来，这条线叫做割线。"
            "割线的斜率等于两点纵坐标之差除以横坐标之差。"
            "它反映了函数在这两点之间的平均变化率。"
        ),
    },
    {
        "id": "approach",
        "text": (
            "现在固定点 P 不动，让点 Q 不断向 P 靠近。"
            "注意观察割线的变化。"
            "斜率从 3.5 变到 3、到 2.5、到 2.2、到 2.05，越来越接近 2。"
            "当 Q 无限靠近 P 时，割线就变成了切线。"
            "切线的斜率恰好等于 2，这就是 x 等于 1 处的导数值。"
        ),
    },
    {
        "id": "conclusion",
        "text": (
            "因此，导数的几何意义就是：函数在某一点处切线的斜率。"
            "f prime x0 等于切线的斜率，反映了函数在该点的瞬时变化率。"
            "这就是导数的几何本质。"
        ),
    },
]

# TTS 配置
TTS_VOICE = "zh-CN-YunxiNeural"
TTS_RATE = "+0%"

# 路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # backend/manim_scenes/ → ragDemo/
BACKEND_DIR = PROJECT_ROOT / "backend"
MEDIA_DIR = BACKEND_DIR / "media" / "videos" / "derivative"
AUDIO_DIR = MEDIA_DIR / "audio"
OUTPUT_DIR = BACKEND_DIR / "static" / "videos"


async def generate_tts():
    """为每个旁白段落生成 TTS 音频文件。"""
    import edge_tts

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    for seg in NARRATION_SEGMENTS:
        output_path = AUDIO_DIR / f"{seg['id']}.mp3"
        if output_path.exists():
            print(f"  [skip] {output_path.name} already exists")
            continue
        print(f"  [tts] Generating {output_path.name}...")
        communicate = edge_tts.Communicate(seg["text"], TTS_VOICE, rate=TTS_RATE)
        await communicate.save(str(output_path))
        print(f"  [done] {output_path.name}")

    durations = {}
    for seg in NARRATION_SEGMENTS:
        audio_path = AUDIO_DIR / f"{seg['id']}.mp3"
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
            capture_output=True, text=True,
        )
        durations[seg["id"]] = float(result.stdout.strip())
        print(f"  [duration] {seg['id']}: {durations[seg['id']]:.2f}s")

    return durations


def merge_audio():
    """合并所有音频段为一个文件。"""
    concat_file = AUDIO_DIR / "concat.txt"
    with open(concat_file, "w") as f:
        for seg in NARRATION_SEGMENTS:
            audio_path = AUDIO_DIR / f"{seg['id']}.mp3"
            f.write(f"file '{audio_path.resolve()}'\n")

    merged_path = AUDIO_DIR / "narration.mp3"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_file), "-c:a", "libmp3lame", "-q:a", "2",
        str(merged_path),
    ], capture_output=True)
    print(f"  [merge] {merged_path}")
    return merged_path


def combine_video_audio(video_path: Path, audio_path: Path, output_path: Path):
    """合并视频和音频。"""
    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest",
        str(output_path),
    ], capture_output=True)
    print(f"  [output] {output_path}")


if __name__ == "__main__":
    import edge_tts  # noqa: F811

    print("=== Step 1: 生成语音旁白 ===")
    durations = asyncio.run(generate_tts())

    print("\n=== Step 2: 渲染 Manim 视频 ===")
    total_duration = sum(durations.values())
    print(f"  目标总时长: {total_duration:.1f}s")

    result = subprocess.run(
        ["manim", "-pql", "manim_scenes/derivative.py", "DerivativeScene"],
        capture_output=True, text=True, cwd=str(BACKEND_DIR),
    )
    print(f"  manim exit code: {result.returncode}")
    if result.returncode != 0:
        print(f"  [stderr] {result.stderr[-500:]}")

    video_candidates = list((MEDIA_DIR / "480p15").glob("DerivativeScene.mp4"))
    if not video_candidates:
        print("  [ERROR] No video found after manim render")
        exit(1)
    video_path = video_candidates[0]
    print(f"  [video] {video_path}")

    print("\n=== Step 3: 合并音频 ===")
    merged_audio = merge_audio()

    print("\n=== Step 4: 合并视频+音频 ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "derivative.mp4"
    combine_video_audio(video_path, merged_audio, output_path)

    print(f"\n✅ 完成！输出文件: {output_path}")
    print(f"   可用 open {output_path} 预览")
