"""
圆锥曲线教学动画 — 3Blue1Brown 风格（含语音旁白 + 字幕）

教学内容：圆锥曲线 = 椭圆/抛物线/双曲线统一
叙事结构：引入 → Riemann 矩形逼近 → 积分符号 → 结论

渲染命令：
    python3 manim_scenes/render_conic.py             # 一键渲染
    manim -pql conic.py ConicScene                # 仅渲染视频
"""

import asyncio
import subprocess
from pathlib import Path

NARRATION_SEGMENTS = [
    {
        "id": "intro",
        "text": "圆锥曲线是高中数学的重要内容。椭圆、抛物线、双曲线看起来各不相同，但它们其实有着统一的几何定义。让我们来看看它们的联系。",
    },
    {
        "id": "three_curves",
        "text": (
            "用一个平面去截圆锥，随着平面角度的不同，"
            "截口曲线分别是椭圆、抛物线和双曲线。"
            "这就是它们叫圆锥曲线的原因。"
        ),
    },
    {
        "id": "unified",
        "text": (
            "它们还有一个统一定义：到定点和定直线的距离之比为一个常数 e。"
            "当 e 小于 1 时是椭圆，e 等于 1 时是抛物线，e 大于 1 时是双曲线。"
            "这个 e 叫做离心率。"
        ),
    },
    {
        "id": "conclusion",
        "text": (
            "所以，圆锥曲线可以通过离心率统一起来。"
            "椭圆、抛物线、双曲线不是三个孤立的图形，而是同一个家族的三个成员。"
            "这就是圆锥曲线的统一之美。"
        ),
    },
]

TTS_VOICE = "zh-CN-YunxiNeural"
TTS_RATE = "+0%"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
MEDIA_DIR = BACKEND_DIR / "media" / "videos" / "conic"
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
        ["manim", "-pql", "manim_scenes/conic.py", "ConicScene"],
        capture_output=True, text=True, cwd=str(BACKEND_DIR),
    )
    print(f"  manim exit code: {result.returncode}")
    if result.returncode != 0:
        print(f"  [stderr] {result.stderr[-500:]}")

    video_candidates = list((MEDIA_DIR / "480p15").glob("ConicScene.mp4"))
    if not video_candidates:
        print("  [ERROR] No video found")
        exit(1)
    video_path = video_candidates[0]
    print(f"  [video] {video_path}")

    print("\n=== Step 3: 合并音频 ===")
    merged_audio = merge_audio()

    print("\n=== Step 4: 合并视频+音频 ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "conic.mp4"
    combine_video_audio(video_path, merged_audio, output_path)

    print(f"\n✅ 完成！输出文件: {output_path}")
    print(f"   可用 open {output_path} 预览")
