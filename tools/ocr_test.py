r"""拿一部「本来没有字幕」的片子跑一遍：ASR → 断句 → 画面文字订正，看 OCR 到底有没有用。

用法：
    python tools/ocr_test.py 素材\sample.mp4 [--dict ...] [--fps 0.2] [--model medium]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gamesub.asr import AsrEngine  # noqa: E402
from gamesub.dictionary import load_pack, terms_for_prompt  # noqa: E402
from gamesub.media import decode_audio, format_duration, probe_media  # noqa: E402
from gamesub.ocr import apply_ocr_fixes, cache_path, extract_tokens, load_cache, save_cache  # noqa: E402
from gamesub.subtitles import build_cues  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("media")
    ap.add_argument("--dict", default="", help="词表 json（可选）")
    ap.add_argument("--fps", type=float, default=0.2)
    ap.add_argument("--model", default="medium")
    ap.add_argument("--no-prompt", action="store_true")
    args = ap.parse_args()

    media = Path(args.media)
    if not media.is_absolute():
        media = ROOT / media
    info = probe_media(media)
    print(f"文件 {media.name} · {format_duration(info.duration)} · {info.video.width}x{info.video.height}")
    pack = None
    if args.dict:
        pack, _report = load_pack(Path(args.dict))
        if pack is None:
            print(f"词表读取失败：{args.dict}")
            return 1
        print(f"词表 {pack.title}（{len(pack.terms)} 条）")

    t0 = time.perf_counter()
    audio = decode_audio(media, sample_rate=16000)
    print(f"解码 {time.perf_counter() - t0:.1f}s，音频 {len(audio) / 16000:.1f}s")

    engine = AsrEngine(ROOT / "data" / "models" / f"faster-whisper-{args.model}")
    warm = engine.warmup()
    prompt = "" if (args.no_prompt or pack is None) else terms_for_prompt(pack)
    t1 = time.perf_counter()
    result = engine.transcribe(
        audio,
        vad_filter=True,
        beam_size=1,
        word_timestamps=True,
        initial_prompt=prompt or None,
    )
    print(f"预热 {warm:.0f}s，识别 {time.perf_counter() - t1:.1f}s（{result.realtime_factor:.1f}x）")
    cues = build_cues(result.segments)
    print(f"字幕 {len(cues)} 条")

    t2 = time.perf_counter()
    cache = cache_path(ROOT / "data" / "cache", media)
    tokens = load_cache(cache)
    if tokens is None:
        tokens = extract_tokens(media, fps=args.fps)
        save_cache(cache, tokens)
        print(f"OCR 抽取 {len(tokens)} 处，用时 {time.perf_counter() - t2:.1f}s（{args.fps} fps）")
    else:
        print(f"OCR 缓存命中：{len(tokens)} 处")

    before = [c.text for c in cues]
    fixed = apply_ocr_fixes(cues, tokens, pack) if pack is not None else 0
    print(f"\n画面文字订正 {fixed} 条")
    shown = 0
    for old, cue in zip(before, cues):
        if old != cue.text:
            print(f"  {cue.start:7.2f}-{cue.end:7.2f}  {old}  →  {cue.text}")
            shown += 1
            if shown >= 20:
                break
    if not shown:
        print("  （没有可订正的）")

    print("\n前 12 条字幕：")
    for cue in cues[:12]:
        print(f"  {cue.start:7.2f}-{cue.end:7.2f}  [{cue.score:.2f}]  {cue.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
