"""
定积分教学动画 — 3Blue1Brown 风格（含语音旁白 + 字幕）

教学内容：定积分 = 分割→近似→求和→取极限
叙事结构：引入 → Riemann 矩形逼近 → 积分符号 → 结论

渲染命令：
    python3 manim_scenes/render_integral.py             # 一键渲染
    manim -pql integral.py IntegralScene                # 仅渲染视频
"""

import asyncio
import subprocess
from pathlib import Path

NARRATION_SEGMENTS = [
    {
        "id": "intro",
        "text": "定积分可以帮助我们计算曲线下方的面积。但「曲线下方的面积」到底怎么求？让我们从最简单的想法开始。",
    },
    {
        "id": "riemann",
        "text": (
            "来看这条曲线 y 等于 x 平方加 1。"
            "我们想求 x 从 0 到 2 之间，曲线下方这片区域的面积。"
            "最朴素的想法：用矩形来近似。"
            "先把区间分成 4 个等份，每个矩形的高度取左端点的函数值。"
            "这些矩形的面积之和，是对真实面积的一个粗略估计。"
            "再分成 8 份，矩形变多了，也更贴合曲线了。"
            "分成 16 份、32 份，矩形越来越密，面积之和越来越接近真实值。"
        ),
    },
    {
        "id": "integral",
        "text": (
            "当矩形数量无限增多，宽度趋近于 0 时，"
            "面积之和就精确等于曲线下方的面积。"
            "这就是定积分的本质。"
            "积分符号表示的就是这个极限过程。"
        ),
    },
    {
        "id": "conclusion",
        "text": (
            "因此，定积分就是分割、近似、求和、取极限。"
            "它把复杂的曲线面积问题，转化成了简单的矩形求和。"
            "这就是定积分的直觉。"
        ),
    },
]

TTS_VOICE = "zh-CN-YunxiNeural"
TTS_RATE = "+0%"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
MEDIA_DIR = BACKEND_DIR / "media" / "videos" / "integral"
AUDIO_DIR = MEDIA_DIR / "audio"
OUTPUT_DIR = BACKEND_DIR / "static" / "videos"


async def generate_tts():
    import edge_tts
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    for seg in NARRATION_SEGMENTS:
        output_path = AUDIO_DIR / f"{seg['id']}.mp3"
        if output_path.exists():
            print(f"  [skip] {output_path.name}")
            continue
        print(f"  [tts] Generating {output_path.name}...")
        communicate = edge_tts.Communicate(seg["text"], TTS_VOICE, rate=TTS_RATE)
        await communicate.save(str(output_path))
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


def combine_video_audio(video_path, audio_path, output_path):
    subprocess.run([
        "ffmpeg", "-y", "-i", str(video_path), "-i", str(audio_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(output_path),
    ], capture_output=True)
    print(f"  [output] {output_path}")


if __name__ == "__main__":
    import edge_tts
    print("=== Step 1: 生成语音旁白 ===")
    durations = asyncio.run(generate_tts())

    print("\n=== Step 2: 渲染 Manim 视频 ===")
    total = sum(durations.values())
    print(f"  目标总时长: {total:.1f}s")

    result = subprocess.run(
        ["manim", "-pql", "manim_scenes/integral.py", "IntegralScene"],
        capture_output=True, text=True, cwd=str(BACKEND_DIR),
    )
    print(f"  manim exit code: {result.returncode}")
    if result.returncode != 0:
        print(f"  [stderr] {result.stderr[-500:]}")

    video_candidates = list((MEDIA_DIR / "480p15").glob("IntegralScene.mp4"))
    if not video_candidates:
        print("  [ERROR] No video found")
        exit(1)
    video_path = video_candidates[0]
    print(f"  [video] {video_path}")

    print("\n=== Step 3: 合并音频 ===")
    merged_audio = merge_audio()

    print("\n=== Step 4: 合并视频+音频 ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "integral.mp4"
    combine_video_audio(video_path, merged_audio, output_path)

    print(f"\n✅ 完成！输出文件: {output_path}")
    print(f"   可用 open {output_path} 预览")
