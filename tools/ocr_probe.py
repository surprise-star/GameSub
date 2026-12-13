r"""实测画面文字辅助：读一部片的屏幕文字，套到已缓存的字幕上，看命中与耗时。

用法：
    python tools/ocr_probe.py 素材\sample.mp4 [--fps 0.5] [--dict data\dicts\你的词表.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from gamesub.dictionary import load_pack  # noqa: E402
from gamesub.ocr import (  # noqa: E402
    apply_ocr_fixes,
    cache_path,
    extract_tokens,
    load_cache,
    save_cache,
)
from gamesub.subtitles import Cue  # noqa: E402


def load_cues(path: Path) -> list[Cue]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cues = []
    for item in data:
        item = dict(item)
        item.pop("words", None)
        cues.append(Cue(**item))
    return cues


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("media")
    ap.add_argument("--fps", type=float, default=0.5)
    ap.add_argument("--dict", default="", help="词表 json（可选；不给则只统计画面文字）")
    ap.add_argument("--cues", default=str(ROOT / "data" / "cues.json"))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    media = Path(args.media)
    if not media.is_absolute():
        media = ROOT / media
    pack = None
    if args.dict:
        pack, _report = load_pack(Path(args.dict))
        if pack is None:
            print(f"词表读取失败：{args.dict}")
            return 1

    t0 = time.perf_counter()
    cache = cache_path(ROOT / "data" / "_ocr", media)
    tokens = None if args.no_cache else load_cache(cache)
    if tokens is None:
        print(f"OCR 抽取中（fps={args.fps}）…")
        tokens = extract_tokens(media, fps=args.fps)
        save_cache(cache, tokens)
    ocr_sec = time.perf_counter() - t0
    print(f"画面文字 {len(tokens)} 处，用时 {ocr_sec:.1f}s")

    cues = load_cues(Path(args.cues))
    before = [c.text for c in cues]
    fixed = apply_ocr_fixes(cues, tokens, pack) if pack is not None else 0
    print(f"字幕 {len(cues)} 条，订正 {fixed} 条")
    shown = 0
    for old, cue in zip(before, cues):
        if old != cue.text:
            print(f"  {cue.start:7.2f}-{cue.end:7.2f}  {old}  →  {cue.text}")
            shown += 1
            if shown >= 15:
                break
    if shown == 0:
        print("  （没有可订正的：画面上没出现词表里的写法，或识别本来就对）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
