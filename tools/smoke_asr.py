"""P2a/P2b 冒烟：真模型 + 真音频 → 断句 → 置信分，打印统计。

用法（需要 NO_PROXY 与 PYTHONIOENCODING，Windows 控制台按 UTF-8 输出）：
    .venv\\Scripts\\python.exe tools\\smoke_asr.py <音频或视频> [秒数]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gamesub.asr import AsrEngine
from gamesub.media import decode_audio
from gamesub.paths import Paths
from gamesub.subtitles import build_cues, display_len

MODEL = Paths().models_dir / "faster-whisper-medium"


def main() -> int:
    src = Path(sys.argv[1])
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0

    started = time.perf_counter()
    audio = decode_audio(src, sample_rate=16000)[: int(limit * 16000)]
    print(f"音频 {len(audio)/16000:.1f}s 解码耗时 {time.perf_counter()-started:.1f}s", flush=True)

    engine = AsrEngine(MODEL, device="cuda", compute_type="int8_float16")
    warm = engine.warmup()
    print(f"预热 {warm:.1f}s，设备 {engine.device}/{engine.compute_type}", flush=True)

    def progress(done: float, total: float) -> None:
        if int(done) % 10 == 0:
            print(f"  进度 {done:.0f}/{total:.0f}s（{done/total*100 if total else 0:.0f}%）", flush=True)

    result = engine.transcribe(audio, vad_filter=True, beam_size=1, word_timestamps=True, progress=progress)
    print(f"识别完成 {result.elapsed:.1f}s，{result.realtime_factor:.2f}x 实时，{len(result.segments)} 段", flush=True)

    cues = build_cues(result.segments)
    lengths = [display_len(c.text) for c in cues]
    scores = [c.score for c in cues]
    print(f"断句后 {len(cues)} 条；字数 min/mean/max = {min(lengths)}/{sum(lengths)/len(lengths):.1f}/{max(lengths)}")
    print(f"置信分 mean/min = {sum(scores)/len(scores):.3f}/{min(scores):.3f}；"
          f"低于 0.7 的 {sum(1 for s in scores if s < 0.7)} 条")
    flagged = [c for c in cues if c.flags]
    print(f"带标记 {len(flagged)} 条：{ {f: sum(1 for c in cues if f in c.flags) for f in ('too_long','cps_high','too_short')} }")
    print("--- 前 8 条 ---")
    for cue in cues[:8]:
        print(f"[{cue.start:6.2f}-{cue.end:6.2f}] {cue.score:.2f} {cue.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
