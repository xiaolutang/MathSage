"""
三角函数图像教学动画 — 3Blue1Brown 风格（含语音旁白 + 字幕）

教学内容：三角函数图像 = 单位圆→正弦曲线映射
叙事结构：引入 → Riemann 矩形逼近 → 积分符号 → 结论

渲染命令：
    python3 manim_scenes/render_trigonometry.py             # 一键渲染
    manim -pql trigonometry.py TrigScene                # 仅渲染视频
"""

import asyncio
import subprocess
from pathlib import Path

NARRATION_SEGMENTS = [
    {
        "id": "intro",
        "text": "三角函数是描述周期现象的重要工具。但正弦曲线是怎么来的？它和单位圆有什么关系？让我们来直观感受一下。",
    },
    {
        "id": "unit_circle",
        "text": (
            "这是单位圆，半径为 1。"
            "圆上有一个动点，从最右边开始，沿着圆逆时针旋转。"
            "动点的纵坐标，就是正弦值。"
            "我们把旋转的角度记为 theta，纵坐标就是 sin theta。"
        ),
    },
    {
        "id": "unfolding",
        "text": (
            "现在把单位圆放在左边，右边展开一个坐标系。"
            "横轴是角度 theta，纵轴是正弦值。"
            "动点每旋转一个角度，就在右边对应的 theta 位置画一个点，高度等于 sin theta。"
            "随着动点不断旋转，右边就画出了一条优美的波浪线，这就是正弦曲线。"
        ),
    },
    {
        "id": "conclusion",
        "text": (
            "所以，正弦曲线就是单位圆上动点纵坐标的展开。"
            "横轴代表旋转角度，纵轴代表纵坐标。"
            "这就是三角函数图像的几何来源。"
            "余弦曲线类似，只是它取的是横坐标。"
        ),
    },
]

TTS_VOICE = "zh-CN-YunxiNeural"
TTS_RATE = "+0%"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
MEDIA_DIR = BACKEND_DIR / "media" / "videos" / "trigonometry"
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
        ["manim", "-pql", "manim_scenes/trigonometry.py", "TrigScene"],
        capture_output=True, text=True, cwd=str(BACKEND_DIR),
    )
    print(f"  manim exit code: {result.returncode}")
    if result.returncode != 0:
        print(f"  [stderr] {result.stderr[-500:]}")

    video_candidates = list((MEDIA_DIR / "480p15").glob("TrigScene.mp4"))
    if not video_candidates:
        print("  [ERROR] No video found")
        exit(1)
    video_path = video_candidates[0]
    print(f"  [video] {video_path}")

    print("\n=== Step 3: 合并音频 ===")
    merged_audio = merge_audio()

    print("\n=== Step 4: 合并视频+音频 ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "trigonometry.mp4"
    combine_video_audio(video_path, merged_audio, output_path)

    print(f"\n✅ 完成！输出文件: {output_path}")
    print(f"   可用 open {output_path} 预览")
