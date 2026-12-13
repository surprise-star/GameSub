"""A/B：同一段音频，带词表 vs 不带词表，看识别质量差多少。

用法：python tools/ab_dict.py <视频> <词表json>
输出两组字幕条数、分数分布、幻听数、命中数，以及前几条文本，便于人工比对。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from gamesub.asr import AsrEngine
from gamesub.dictionary import hotwords_for, load_pack, term_hits, terms_for_prompt
from gamesub.media import decode_audio
from gamesub.paths import Paths
from gamesub.subtitles import build_cues
from gamesub.timeline import detect_speech_intervals_vad, flag_silent_cues, snap_cues


def run(engine, audio, pack, label: str):
    prompt = terms_for_prompt(pack) if pack else ""
    hot = hotwords_for(pack) if pack else ""
    t0 = time.perf_counter()
    result = engine.transcribe(
        audio,
        vad_filter=True,
        beam_size=1,
        word_timestamps=True,
        initial_prompt=prompt or None,
        hotwords=hot or None,
    )
    hit = (lambda text: bool(term_hits(text, pack))) if pack else None
    cues = build_cues(result.segments, term_hit=hit)
    flag_silent_cues(cues, intervals)
    cues, _stats = snap_cues(cues, intervals)
    scores = [c.score for c in cues]
    print(f"\n[{label}] 识别 {result.elapsed:.1f}s（{result.realtime_factor:.1f}x） · {len(cues)} 条")
    if scores:
        print(f"  分数 min {min(scores):.2f} / 均值 {sum(scores)/len(scores):.2f} / max {max(scores):.2f}")
    print(f"  疑似幻听 {sum(1 for c in cues if 'no_speech' in c.flags)} 条 · 命中术语 {sum(1 for c in cues if c.term_hit)} 行")
    for cue in cues[:6]:
        print(f"  [{cue.start:6.2f}-{cue.end:6.2f}] {cue.score:.2f} {cue.text}")
    return cues


def main() -> int:
    src = Path(sys.argv[1])
    pack_path = Path(sys.argv[2])
    pack, report = load_pack(pack_path)
    if pack is None:
        print(f"词表载入失败：{report.error}")
        return 2

    print(f"素材 {src.name}")
    print(f"词表 {pack.title}：已验证 {len(pack.verified_terms())}/{len(pack.terms)} 条")
    print(f"prompt = {terms_for_prompt(pack)}")

    global intervals
    audio = decode_audio(src, sample_rate=16000)
    intervals = detect_speech_intervals_vad(audio)
    print(f"VAD {len(intervals)} 段，共 {sum(i.duration for i in intervals):.1f}s")

    engine = AsrEngine(Paths().models_dir / "faster-whisper-medium")
    warm = engine.warmup()
    print(f"预热 {warm:.1f}s")

    run(engine, audio, None, "不带词表")
    run(engine, audio, pack, "带词表")
    print("\nAB DICT DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
