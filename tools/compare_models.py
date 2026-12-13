"""同一段音频，对比不同 whisper 模型的输出与速度。

用法：
    python tools/compare_models.py <media> [模型目录名 ...]
默认对比 medium / large-v3（都在 data/models/ 下）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from gamesub.asr import AsrEngine
from gamesub.media import decode_audio
from gamesub.paths import Paths
from gamesub.subtitles import build_cues
from gamesub.timeline import detect_speech_intervals_vad, flag_silent_cues, snap_cues

MODELS = ["faster-whisper-medium", "faster-whisper-large-v3"]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    media = Path(sys.argv[1])
    models = sys.argv[2:] or MODELS
    paths = Paths()
    cache = paths.home / "_cmp_audio.npy"

    t0 = time.perf_counter()
    if cache.exists():
        audio = np.load(cache)
    else:
        audio = decode_audio(media)
        np.save(cache, audio)
    print(f"音频 {len(audio)/16000:.1f}s（解码 {time.perf_counter()-t0:.1f}s）", flush=True)

    t0 = time.perf_counter()
    intervals = detect_speech_intervals_vad(audio)
    print(f"VAD {len(intervals)} 段（{time.perf_counter()-t0:.1f}s）", flush=True)

    results: dict[str, list] = {}
    for name in models:
        model_dir = paths.models_dir / name
        if not model_dir.exists():
            print(f"跳过（不存在）：{model_dir}", flush=True)
            continue
        engine = AsrEngine(model_dir, device="auto", compute_type="int8_float16")
        t0 = time.perf_counter()
        engine.load()
        engine.warmup()
        warm = time.perf_counter() - t0
        t0 = time.perf_counter()
        result = engine.transcribe(audio, language="zh", vad_filter=True, beam_size=1)
        elapsed = time.perf_counter() - t0
        cues = build_cues(result.segments)
        flag_silent_cues(cues, intervals)
        cues, _ = snap_cues(cues, intervals)
        rtf = result.duration / max(elapsed, 0.001)
        scores = [c.review_score for c in cues]
        print(
            f"{name}: {len(cues)} 条 · 预热 {warm:.1f}s · 识别 {elapsed:.1f}s（{rtf:.1f}x）· "
            f"均分 {sum(scores)/max(len(scores),1):.2f} · 幻听 {sum(1 for c in cues if 'no_speech' in c.flags)}",
            flush=True,
        )
        out = paths.home / f"_cmp_{name}.txt"
        out.write_text("\n".join(f"[{c.start:7.2f}] {c.text}" for c in cues), encoding="utf-8")
        results[name] = cues
        engine.unload()

    names = list(results)
    if len(names) >= 2:
        a, b = results[names[0]], results[names[1]]
        print(f"\n前 10 条对比（{names[0]} | {names[1]}）：")
        for i in range(min(10, len(a), len(b))):
            print(f"{a[i].text}")
            print(f"{b[i].text}")
            print("-")
    return 0


if __name__ == "__main__":
    sys.exit(main())
