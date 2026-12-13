"""双模型交叉校验（F4.10）：同一段音频跑 medium + large-v3，标出两边写法不同的行。

用法：
    python tools/duo_asr.py <media> [--limit N] [--json out.json]

只做统计与打印，不改任何文件；给「要不要把双模型接进界面」提供数据。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from gamesub.asr import AsrEngine
from gamesub.consensus import flag_disagreements, match_cues
from gamesub.media import decode_audio
from gamesub.paths import Paths
from gamesub.subtitles import build_cues
from gamesub.timeline import detect_speech_intervals_vad, flag_silent_cues, snap_cues


def run_model(name: str, audio, models_dir: Path):
    engine = AsrEngine(models_dir / name, device="auto", compute_type="int8_float16")
    t0 = time.perf_counter()
    engine.load()
    engine.warmup()
    warm = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = engine.transcribe(audio, language="zh", vad_filter=True, beam_size=1)
    elapsed = time.perf_counter() - t0
    cues = build_cues(result.segments)
    engine.unload()
    return cues, warm, elapsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("media")
    ap.add_argument("--limit", type=int, default=20, help="最多打印多少条分歧")
    ap.add_argument("--json", default="", help="把结果写到这个 json")
    ap.add_argument("--primary", default="faster-whisper-medium")
    ap.add_argument("--secondary", default="faster-whisper-large-v3")
    args = ap.parse_args()

    media = Path(args.media)
    paths = Paths()
    cache = paths.home / "_cmp_audio.npy"
    if cache.exists():
        audio = np.load(cache)
        print(f"[cache] 音频 {len(audio)/16000:.1f}s", flush=True)
    else:
        audio = decode_audio(media)
        np.save(cache, audio)
        print(f"[decode] 音频 {len(audio)/16000:.1f}s", flush=True)

    t0 = time.perf_counter()
    intervals = detect_speech_intervals_vad(audio)
    print(f"[vad] {len(intervals)} 段（{time.perf_counter()-t0:.1f}s）", flush=True)

    a, wa, ea = run_model(args.primary, audio, paths.models_dir)
    b, wb, eb = run_model(args.secondary, audio, paths.models_dir)
    flag_silent_cues(a, intervals)
    a, _ = snap_cues(a, intervals)
    print(f"{args.primary}: {len(a)} 条 · 预热 {wa:.1f}s · 识别 {ea:.1f}s", flush=True)
    print(f"{args.secondary}: {len(b)} 条 · 预热 {wb:.1f}s · 识别 {eb:.1f}s", flush=True)

    st = flag_disagreements(a, b)
    print("\n" + st.summary(), flush=True)
    print("\n时间        medium                          | large-v3")
    print("-" * 96)
    shown = 0
    for pair in match_cues(a, b):
        if not pair.disagree:
            continue
        if args.limit and shown >= args.limit:
            break
        shown += 1
        alt = pair.secondary.text if pair.secondary else "（另一边没有这条）"
        print(f"[{pair.primary.start:7.2f}] {pair.primary.text:<32}| {alt}")

    if args.json:
        payload = {
            "primary": args.primary,
            "secondary": args.secondary,
            "stats": st.to_dict(),
            "diffs": [
                {
                    "start": round(pair.primary.start, 3),
                    "text": pair.primary.text,
                    "alt": pair.secondary.text if pair.secondary else "",
                }
                for pair in match_cues(a, b)
                if pair.disagree
            ],
        }
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写 {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
