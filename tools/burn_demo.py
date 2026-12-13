"""端到端验证：硬字幕烧录 + 无损封装（用真实 ffmpeg 跑一遍）。

用法：``python tools/burn_demo.py [--src data/sample.mp4]``
输出：``data/_burn_out/`` 下的 mp4 与抽帧 png。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gamesub.burn import (  # noqa: E402
    burn_subtitles,
    probe_subtitle_streams,
    remux_with_subs,
)
from gamesub.export import AssStyle, ass_text, write_srt  # noqa: E402
from gamesub.media import find_ffmpeg, probe_media  # noqa: E402
from gamesub.subtitles import Cue  # noqa: E402


def demo_cues() -> list[Cue]:
    return [
        Cue(index=0, start=1.0, end=3.5, text="示例词，只要你给我把技能点满"),
        Cue(index=1, start=5.0, end=7.0, text="别关门，你关门"),
        Cue(index=2, start=9.0, end=11.5, text="这个角色的技能冷却关了"),
    ]


def frame_at(src: Path, t: float, out: Path) -> bool:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    proc = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-v", "error", "-ss", f"{t}", "-i", str(src), "-frames:v", "1", "-y", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode == 0 and out.exists()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "sample.mp4"))
    ap.add_argument("--quality", type=int, default=3)
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        print(f"找不到样片：{src}")
        return 2
    outdir = ROOT / "data" / "_burn_out"
    outdir.mkdir(parents=True, exist_ok=True)

    ass_path = outdir / "demo.ass"
    ass_path.write_text(ass_text(demo_cues(), AssStyle()), encoding="utf-8")
    srt_path = outdir / "demo.srt"
    write_srt(srt_path, demo_cues())

    info = probe_media(src)
    print(f"源：{info.video.codec} {info.video.width}x{info.video.height} {info.duration:.1f}s")

    burned = outdir / "burned.mp4"
    t0 = time.perf_counter()
    plan = burn_subtitles(src, ass_path, burned, quality=args.quality)
    elapsed = time.perf_counter() - t0
    size = burned.stat().st_size / 1024 / 1024
    print(f"硬字幕：{plan.note}")
    print(f"  {elapsed:.1f}s → {size:.1f} MB（{info.duration / max(elapsed, 0.001):.1f}x 实时）")

    soft = outdir / "soft.mp4"
    t1 = time.perf_counter()
    rplan = remux_with_subs(src, srt_path, soft, container="mp4")
    rtime = time.perf_counter() - t1
    streams = probe_subtitle_streams(soft)
    print(f"无损封装：{rplan.note}")
    print(f"  {rtime:.2f}s → {soft.stat().st_size / 1024 / 1024:.1f} MB；字幕流 {streams}")

    png = outdir / "frame.png"
    ok_frame = frame_at(burned, 2.0, png)
    print(f"抽帧：{png if ok_frame else '失败'}")

    ok = burned.exists() and soft.exists() and streams and ok_frame
    print("RESULT", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
