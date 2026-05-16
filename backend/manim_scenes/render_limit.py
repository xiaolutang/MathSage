"""
函数极限教学动画 — 3Blue1Brown 风格（含语音旁白 + 字幕）

教学内容：lim(x→0) sin(x)/x = 1
叙事结构：引入 → 数值逼近 → 图像直觉 → 结论

渲染命令：
    python3 manim_scenes/render_limit.py          # 一键渲染（含语音+字幕）

手动步骤：
    manim -pql manim_scenes/limit.py LimitScene   # 仅渲染视频
"""

import asyncio
import subprocess
import shutil
from pathlib import Path

# ─── 旁白脚本（每段旁白对应一幕）─────────────────────────────
NARRATION_SEGMENTS = [
    {
        "id": "intro",
        "text": "你好，今天我们来学习函数的极限。什么是极限呢？简单来说，当 x 无限接近某个值时，函数值会趋近于什么？",
    },
    {
        "id": "numerical",
        "text": (
            "来看一个经典问题：当 x 趋近于 0 时，sin(x) 除以 x 等于几？"
            "让我们用数字来试探。"
            "当 x 等于 0.5 时，结果约为 0.9589。"
            "x 等于 0.1 时，结果约为 0.9983。"
            "x 等于 0.01 时，结果约为 0.99998。"
            "x 等于 0.001 时，结果约等于 0.9999999。"
            "x 等于 0.0001 时，结果几乎就是 1 了。"
            "可以看到，随着 x 越来越接近 0，sin(x) 除以 x 的值越来越接近 1。"
        ),
    },
    {
        "id": "graph",
        "text": (
            "再从图像上来直观感受一下。"
            "这是 y 等于 sin(x) 除以 x 的图像。"
            "注意，在 x 等于 0 的位置，函数是没有定义的，这里有个空点。"
            "但是，当我们让点从两侧不断逼近 x 等于 0 时，"
            "这些点的纵坐标都在趋近于 1。"
            "所以，这个空点虽然不存在，但极限值是确定的：等于 1。"
        ),
    },
    {
        "id": "conclusion",
        "text": (
            "因此我们得出结论：x 趋近于 0 时，sin(x) 除以 x 的极限等于 1。"
            "记住，极限关注的是趋近的趋势，而不是某一点的值。"
            "这就是函数极限的本质。"
        ),
    },
]

# TTS 配置
TTS_VOICE = "zh-CN-YunxiNeural"  # 男声，自然亲切
TTS_RATE = "+0%"  # 语速

# 路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # backend/manim_scenes/ → ragDemo/
BACKEND_DIR = PROJECT_ROOT / "backend"
MEDIA_DIR = BACKEND_DIR / "media" / "videos" / "limit"
AUDIO_DIR = MEDIA_DIR / "audio"
OUTPUT_DIR = BACKEND_DIR / "static" / "videos"


async def generate_tts():
    """为每个旁白段落生成 TTS 音频文件。"""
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

    # 获取每段音频时长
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


def get_total_audio_duration():
    """获取所有旁白音频的总时长。"""
    total = 0.0
    for seg in NARRATION_SEGMENTS:
        audio_path = AUDIO_DIR / f"{seg['id']}.mp3"
        if audio_path.exists():
            result = subprocess.run(
                ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
                capture_output=True, text=True,
            )
            total += float(result.stdout.strip())
    return total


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
    import edge_tts

    print("=== Step 1: 生成语音旁白 ===")
    durations = asyncio.run(generate_tts())

    print("\n=== Step 2: 渲染 Manim 视频 ===")
    # 计算需要的目标时长
    total_duration = sum(durations.values())
    print(f"  目标总时长: {total_duration:.1f}s")

    # 渲染低质量预览
    result = subprocess.run(
        ["manim", "-pql", "manim_scenes/limit.py", "LimitScene"],
        capture_output=True, text=True, cwd=str(BACKEND_DIR),
    )
    print(f"  manim exit code: {result.returncode}")

    # 找到渲染出的视频
    video_candidates = list((MEDIA_DIR / "480p15").glob("LimitScene.mp4"))
    if not video_candidates:
        print("  [ERROR] No video found after manim render")
        exit(1)
    video_path = video_candidates[0]
    print(f"  [video] {video_path}")

    print("\n=== Step 3: 合并音频 ===")
    merged_audio = merge_audio()

    print("\n=== Step 4: 合并视频+音频 ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "limit.mp4"
    combine_video_audio(video_path, merged_audio, output_path)

    print(f"\n✅ 完成！输出文件: {output_path}")
    print(f"   可用 open {output_path} 预览")
