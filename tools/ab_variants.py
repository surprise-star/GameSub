"""对比 initial_prompt / hotwords 的不同用法对识别的影响。

用法：python tools/ab_variants.py <视频> <词表json>
四个变体：none / prompt20 / hot20 / prompt8，打印条数、最长条、耗时、均分与前 3 条。
"""
from __future__ import annotations

import sys
from pathlib import Path

from gamesub.asr import AsrEngine
from gamesub.dictionary import hotwords_for, load_pack, terms_for_prompt
from gamesub.media import decode_audio
from gamesub.paths import Paths
from gamesub.subtitles import build_cues


def summarize(result, label: str) -> None:
    cues = build_cues(result.segments)
    longest = max((c.duration for c in cues), default=0.0)
    scores = [c.score for c in cues]
    mean = sum(scores) / len(scores) if scores else 0.0
    print(f"[{label}] {len(cues)} 条 · 最长 {longest:.1f}s · 识别 {result.elapsed:.1f}s（{result.realtime_factor:.1f}x）· 均分 {mean:.2f}")
    for cue in cues[:3]:
        print(f"    [{cue.start:6.2f}-{cue.end:6.2f}] {cue.score:.2f} {cue.text}")


def main() -> int:
    src = Path(sys.argv[1])
    pack_path = Path(sys.argv[2])
    pack, report = load_pack(pack_path)
    if pack is None:
        print(f"词表载入失败：{report.error}")
        return 2

    audio = decode_audio(src, sample_rate=16000)
    engine = AsrEngine(Paths().models_dir / "faster-whisper-medium")
    print(f"预热 {engine.warmup():.1f}s")

    variants = [
        ("none", None, None),
        ("prompt20", terms_for_prompt(pack), None),
        ("hot20", None, hotwords_for(pack)),
        ("prompt8", terms_for_prompt(pack, limit=8), None),
    ]
    for label, prompt, hot in variants:
        result = engine.transcribe(
            audio,
            vad_filter=True,
            beam_size=1,
            word_timestamps=True,
            initial_prompt=prompt or None,
            hotwords=hot or None,
        )
        summarize(result, label)
    print("\nAB VARIANTS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
