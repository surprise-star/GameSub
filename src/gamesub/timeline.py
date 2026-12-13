"""时间轴校准（v2.4 F5.14）。

三层设计，本次只实现 L1：

  L1 语音区间吸附   SpeechSnapper / snap_cues        —— 已实现
  L2 全局偏移       apply_global_offset(plan.offset)  —— 结构已留，搜索未做
  L3 手动锚点       apply_anchors(plan.anchors)       —— 接口已留，未实现

三种「字幕跟声音对不上」是不同的病，不能用一个办法治：
  整片统一偏   -> L2 搜索一个全局偏移 δ
  越到后面越偏 -> L3 锚点线性插值（VFR 素材）
  单句抖       -> L1 把边界吸附到真实语音起止点

AI 不参与：它看不到画面、听不到声音，给不出秒数（13.14 / 13.15）。
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field, replace
from typing import Sequence

from .media import find_ffmpeg, probe_media
from .subtitles import Cue

__all__ = [
    "SpeechInterval",
    "detect_speech_intervals",
    "detect_speech_intervals_vad",
    "intervals_from_silences",
    "silence_distance",
    "speech_overlap",
    "flag_silent_cues",
    "snap_cues",
    "SnapStats",
    "TimingPlan",
    "apply_timing_plan",
    "apply_global_offset",
    "apply_anchors",
]

_SILENCE_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


@dataclass(frozen=True)
class SpeechInterval:
    """一段「有声音」的区间，单位秒。"""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class SnapStats:
    total: int = 0
    moved: int = 0
    rejected: int = 0

    @property
    def kept(self) -> int:
        return self.total - self.moved - self.rejected


@dataclass
class TimingPlan:
    """一次校准要做什么。三个字段对应三层，后两个是给 L2/L3 预留的。"""

    snap: bool = True
    max_shift: float = 0.6
    global_offset: float = 0.0  # L2 预留
    anchors: list[tuple[float, float]] = field(default_factory=list)  # L3 预留 (原时间, 目标时间)


def intervals_from_silences(
    silences: Sequence[tuple[float, float]],
    duration: float,
    *,
    min_speech: float = 0.2,
) -> list[SpeechInterval]:
    """把「静音区间」取补集得到「语音区间」。"""
    out: list[SpeechInterval] = []
    pos = 0.0
    for s, e in silences:
        s = max(0.0, min(float(s), duration))
        e = max(s, min(float(e), duration))
        if s - pos >= min_speech:
            out.append(SpeechInterval(pos, s))
        pos = max(pos, e)
    if duration - pos >= min_speech:
        out.append(SpeechInterval(pos, duration))
    return out


def detect_speech_intervals(
    media_path,
    *,
    noise_db: float = -30.0,
    min_silence: float = 0.35,
    min_speech: float = 0.2,
) -> list[SpeechInterval]:
    """调 ffmpeg silencedetect 拿静音区间，取补集得到语音区间。"""
    info = probe_media(media_path)
    duration = info.duration or 0.0
    cmd = [
        find_ffmpeg(),
        "-hide_banner",
        "-nostats",
        "-i",
        str(media_path),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 and not proc.stderr:
        raise RuntimeError(f"ffmpeg silencedetect 失败：{proc.stderr[-500:]}")

    starts = [float(m.group(1)) for m in _SILENCE_START.finditer(proc.stderr)]
    ends = [float(m.group(1)) for m in _SILENCE_END.finditer(proc.stderr)]
    silences = list(zip(starts, ends))
    # 收尾的静音可能没有 silence_end（文件在静音中结束）
    if len(starts) > len(ends):
        silences.append((starts[-1], duration))

    return intervals_from_silences(silences, duration, min_speech=min_speech)


def detect_speech_intervals_vad(
    audio,
    *,
    sample_rate: int = 16000,
    threshold: float = 0.5,
    min_silence_ms: int = 300,
    min_speech_ms: int = 200,
    speech_pad_ms: int = 0,
) -> list[SpeechInterval]:
    """用 faster-whisper 自带的 Silero VAD 拿语音区间（推荐，比 silencedetect 抗 BGM）。

    audio 是 numpy 数组（16 kHz 单声道 float32），和 `decode_audio` 的输出一致。
    """
    import numpy as np

    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if not isinstance(audio, np.ndarray):
        raise TypeError("detect_speech_intervals_vad 需要 numpy 数组，文件路径请先 decode_audio")
    opts = VadOptions(
        threshold=threshold,
        min_silence_duration_ms=min_silence_ms,
        min_speech_duration_ms=min_speech_ms,
        speech_pad_ms=speech_pad_ms,
    )
    stamps = get_speech_timestamps(audio, vad_options=opts, sampling_rate=sample_rate)
    return [SpeechInterval(s["start"] / sample_rate, s["end"] / sample_rate) for s in stamps]


def silence_distance(t: float, intervals: Sequence[SpeechInterval]) -> float:
    """t 落在语音区间外面多远；落在里面返回 0。用来量「这条字幕是不是开在静音里」。"""
    best = float("inf")
    for iv in intervals:
        if iv.start <= t <= iv.end:
            return 0.0
        best = min(best, abs(t - iv.start), abs(t - iv.end))
    return 0.0 if best == float("inf") else best


def speech_overlap(start: float, end: float, intervals: Sequence[SpeechInterval]) -> float:
    """[start, end) 与所有语音区间重叠的总时长。"""
    total = 0.0
    for iv in intervals:
        total += max(0.0, min(end, iv.end) - max(start, iv.start))
    return total


def flag_silent_cues(
    cues: Sequence[Cue],
    intervals: Sequence[SpeechInterval],
    *,
    min_overlap: float = 0.05,
) -> list[str]:
    """整条几乎不落在语音里的字幕 = whisper 幻听（音乐、环境音、片尾静音常见）。

    只打标记，不删：交给人工判断，避免误杀。
    """
    flagged: list[str] = []
    for cue in cues:
        if speech_overlap(cue.start, cue.end, intervals) < min_overlap:
            if "no_speech" not in cue.flags:
                cue.flags.append("no_speech")
            flagged.append(str(cue.index))
    return flagged


def _nearest(value: float, candidates: Sequence[float], max_shift: float) -> float:
    if not candidates:
        return value
    best = min(candidates, key=lambda c: abs(c - value))
    if abs(best - value) <= max_shift:
        return float(best)
    return value


def _snap_edge(
    value: float,
    candidates: Sequence[float],
    max_shift: float,
    lo: float,
    hi: float,
) -> tuple[float, bool]:
    """在 [lo, hi] 内找最近的吸附点。返回 (新值, 是否因为越界被回退)。"""
    snapped = _nearest(value, candidates, max_shift)
    if snapped == value:
        return value, False
    if lo <= snapped <= hi:
        return snapped, False
    return value, True


def _with_flag(cue: Cue, flag: str) -> Cue:
    flags = list(cue.flags)
    if flag not in flags:
        flags.append(flag)
    return replace(cue, flags=flags)


def snap_cues(
    cues: Sequence[Cue],
    intervals: Sequence[SpeechInterval],
    *,
    max_shift: float = 0.6,
    min_duration: float = 1.0,
    min_gap: float = 0.0,
) -> tuple[list[Cue], SnapStats]:
    """把每条字幕的起止吸附到最近的语音起点 / 终点。

    两条边界**各自独立**判断，越界的那一端回退、另一端照常吸附：
      起点必须落在 [上一条结束, 本条结束 - min_duration] 内；
      终点必须落在 [本条起点 + min_duration, 下一条开始] 内；
      移动距离不得超过 max_shift。
    这样比「整条回退」能多修一截，也不会把相邻条叠在一起。
    """
    starts = [iv.start for iv in intervals]
    ends = [iv.end for iv in intervals]

    out: list[Cue] = []
    stats = SnapStats(total=len(cues))
    prev_end = 0.0

    for i, cue in enumerate(cues):
        next_start = cues[i + 1].start if i + 1 < len(cues) else float("inf")

        new_start, start_reverted = _snap_edge(
            cue.start, starts, max_shift, prev_end + min_gap, cue.end - min_duration
        )
        new_end, end_reverted = _snap_edge(
            cue.end, ends, max_shift, new_start + min_duration, next_start - min_gap
        )

        reverted = start_reverted or end_reverted
        changed = new_start != cue.start or new_end != cue.end
        if reverted:
            stats.rejected += 1
        if changed:
            cue = _with_flag(cue, "snapped")
            stats.moved += 1

        out.append(replace(cue, start=round(new_start, 3), end=round(new_end, 3)))
        prev_end = new_end

    return out, stats


def apply_global_offset(cues: Sequence[Cue], offset: float, *, min_start: float = 0.0) -> list[Cue]:
    """L2 的动作本身（搜索 δ 的逻辑还没做）：整片平移。"""
    out = []
    for cue in cues:
        start = max(min_start, cue.start + offset)
        end = max(start + 0.01, cue.end + offset)
        out.append(replace(cue, start=round(start, 3), end=round(end, 3)))
    return out


def apply_anchors(
    cues: Sequence[Cue],
    anchors: Sequence[tuple[float, float]],
    *,
    min_duration: float = 1.0,
) -> list[Cue]:
    """L3 锚点线性插值：预留接口，尚未实现。"""
    raise NotImplementedError("L3 锚点对齐未实现（v2.4 只做 L1，见 F5.14）")


def apply_timing_plan(
    cues: Sequence[Cue],
    plan: TimingPlan,
    intervals: Sequence[SpeechInterval] | None = None,
    *,
    stats_out: list[SnapStats] | None = None,
) -> list[Cue]:
    """按计划依次执行 L2 -> L3 -> L1。调用方只需要认这一个入口。"""
    out = list(cues)
    if plan.global_offset:
        out = apply_global_offset(out, plan.global_offset)
    if plan.anchors:
        out = apply_anchors(out, plan.anchors)
    if plan.snap and intervals:
        out, stats = snap_cues(out, intervals, max_shift=plan.max_shift)
        if stats_out is not None:
            stats_out.append(stats)
    return out
