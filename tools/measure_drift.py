"""量一下「字幕跟声音差多少」，以及 L1 吸附能修掉多少（F5.14 / A11）。

指标定义（重要，别用错）：
  一条字幕合法地可以从一句话中间开始（我们是按 20 字切的），所以
  「离最近语音起点多远」是错的指标。真正该看的是：

      这条字幕的起点有没有掉进静音里、掉进去多深

  落在语音区间内 = 0；落在静音里 = 到最近语音边缘的距离。

做法：
  1. 真模型识别 → 断句，得到每条字幕的起止时间
  2. Silero VAD 拿真实语音区间（比 silencedetect 抗 BGM）
  3. 统计吸附前 / 吸附后，起点与终点落在静音里的条数和深度

用法（需要 NO_PROXY 与 PYTHONIOENCODING，Windows 控制台按 UTF-8 输出）：
    .venv\\Scripts\\python.exe tools\\measure_drift.py <视频> [秒数]
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gamesub.asr import AsrEngine
from gamesub.media import decode_audio
from gamesub.paths import Paths
from gamesub.subtitles import build_cues, display_len
from gamesub.timeline import detect_speech_intervals_vad, flag_silent_cues, silence_distance, snap_cues

MODEL = Paths().models_dir / "faster-whisper-medium"


def edges(cues, intervals) -> tuple[list[float], list[float]]:
    """起点、终点分别量。终点天然容易探进静音——那是「≥1 秒」规则外扩的结果，不是错位。"""
    starts = [silence_distance(c.start, intervals) for c in cues]
    ends = [silence_distance(c.end, intervals) for c in cues]
    return starts, ends


def report(tag: str, errs: list[float]) -> None:
    if not errs:
        print(f"{tag}: 没有数据")
        return
    ordered = sorted(errs)
    p90 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]
    over02 = sum(1 for e in errs if e > 0.2)
    over05 = sum(1 for e in errs if e > 0.5)
    print(
        f"{tag}: 中位 {statistics.median(errs):.3f}s  均值 {statistics.fmean(errs):.3f}s  "
        f"P90 {p90:.3f}s  最大 {ordered[-1]:.3f}s  | 端点掉进静音 >0.2s 的 {over02}/{len(errs)} 条，>0.5s 的 {over05} 条"
    )


def main() -> int:
    src = Path(sys.argv[1])
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

    t0 = time.perf_counter()
    audio = decode_audio(src, sample_rate=16000)
    if limit:
        audio = audio[: int(limit * 16000)]
    print(f"音频 {len(audio)/16000:.1f}s，解码 {time.perf_counter()-t0:.1f}s", flush=True)

    t0 = time.perf_counter()
    intervals = detect_speech_intervals_vad(audio)
    speech = sum(iv.duration for iv in intervals)
    print(f"VAD 语音区间 {len(intervals)} 段、共 {speech:.1f}s（占比 {speech/(len(audio)/16000)*100:.0f}%），耗时 {time.perf_counter()-t0:.1f}s", flush=True)

    engine = AsrEngine(MODEL, device="cuda", compute_type="int8_float16")
    warm = engine.warmup()
    print(f"预热 {warm:.1f}s", flush=True)
    result = engine.transcribe(audio, vad_filter=True, beam_size=1, word_timestamps=True)
    print(f"识别 {result.elapsed:.1f}s（{result.realtime_factor:.2f}x 实时），{len(result.segments)} 段", flush=True)

    cues = build_cues(result.segments)
    before_s, before_e = edges(cues, intervals)
    hallucinated = flag_silent_cues(cues, intervals)
    snapped, stats = snap_cues(cues, intervals)
    after_s, after_e = edges(snapped, intervals)

    total = len(cues)
    print(f"\n断句 {total} 条，字数均值 {sum(display_len(c.text) for c in cues)/total:.1f}")
    print(f"整条落在静音里（疑似幻听）的 {len(hallucinated)} 条：{hallucinated[:10]}")
    report("起点·吸附前", before_s)
    report("起点·吸附后", after_s)
    report("终点·吸附前", before_e)
    report("终点·吸附后", after_e)
    print(f"L1 移动 {stats.moved} 条、回退 {stats.rejected} 条、未动 {stats.kept} 条（max_shift=0.6s）")

    b, a = sum(1 for e in before_s if e > 0.2), sum(1 for e in after_s if e > 0.2)
    if b:
        print(f"起点掉进静音 >0.2s 的条数：{b} → {a}（{(b-a)/b*100:.0f}% 修掉）")

    pairs = sorted(
        zip(before_s, after_s, cues, snapped), key=lambda p: p[0] - p[1], reverse=True
    )
    print("\n--- 起点改动最大的 5 条 ---")
    shown = 0
    for b, a, old, new in pairs:
        if b - a <= 0.05 or shown >= 5:
            continue
        print(f"{old.start:7.2f}-{old.end:6.2f} → {new.start:7.2f}-{new.end:6.2f}（{b:.2f}s → {a:.2f}s） {old.text}")
        shown += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
