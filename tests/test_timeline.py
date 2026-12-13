from __future__ import annotations

import pytest

from gamesub.subtitles import Cue
from gamesub.timeline import (
    SpeechInterval,
    TimingPlan,
    apply_anchors,
    apply_global_offset,
    apply_timing_plan,
    flag_silent_cues,
    intervals_from_silences,
    silence_distance,
    snap_cues,
    speech_overlap,
)


def cue(index: int, start: float, end: float, text: str = "测试字幕") -> Cue:
    return Cue(index=index, start=start, end=end, text=text)


class TestIntervalsFromSilences:
    def test_complement(self):
        got = intervals_from_silences([(2.0, 4.0)], 10.0)
        assert [(iv.start, iv.end) for iv in got] == [(0.0, 2.0), (4.0, 10.0)]

    def test_short_speech_fragment_dropped(self):
        # 只剩 0.1 秒的语音碎片，短于 min_speech -> 丢掉
        got = intervals_from_silences([(0.1, 10.0)], 10.0, min_speech=0.2)
        assert got == []

    def test_trailing_speech(self):
        got = intervals_from_silences([(0.0, 1.0), (2.0, 3.0)], 5.0)
        assert [(iv.start, iv.end) for iv in got] == [(1.0, 2.0), (3.0, 5.0)]

    def test_empty_silences(self):
        got = intervals_from_silences([], 6.0)
        assert [(iv.start, iv.end) for iv in got] == [(0.0, 6.0)]


class TestSnapCues:
    def test_snaps_start_to_speech_onset(self):
        cues = [cue(0, 1.30, 3.00)]
        intervals = [SpeechInterval(1.00, 3.20)]
        out, stats = snap_cues(cues, intervals)
        assert out[0].start == pytest.approx(1.00)
        assert out[0].end == pytest.approx(3.20)
        assert "snapped" in out[0].flags
        assert (stats.total, stats.moved, stats.rejected) == (1, 1, 0)

    def test_start_beyond_max_shift_kept(self):
        cues = [cue(0, 1.30, 3.00)]
        intervals = [SpeechInterval(0.00, 3.20)]
        out, _ = snap_cues(cues, intervals, max_shift=0.2)
        assert out[0].start == pytest.approx(1.30)

    def test_rejects_when_too_short(self):
        # 起点吸到 1.00、终点吸到 1.40，只剩 0.4 秒 -> 整条回退
        cues = [cue(0, 1.30, 1.90)]
        intervals = [SpeechInterval(1.00, 1.40)]
        out, stats = snap_cues(cues, intervals)
        assert (out[0].start, out[0].end) == (1.30, 1.90)
        assert stats.rejected == 1
        assert stats.moved == 0

    def test_rejects_overlap_with_previous(self):
        cues = [cue(0, 1.00, 2.00), cue(1, 2.10, 3.50)]
        intervals = [SpeechInterval(1.00, 2.00), SpeechInterval(2.50, 3.50)]
        out, stats = snap_cues(cues, intervals)
        # 第二条起点会被吸到 2.50 没问题；但若吸到 2.00 就重叠了
        assert out[1].start >= out[0].end
        assert out[1].start == pytest.approx(2.50)
        assert stats.rejected == 0

    def test_no_intervals_passthrough(self):
        cues = [cue(0, 1.0, 2.5)]
        out, stats = snap_cues(cues, [])
        assert (out[0].start, out[0].end) == (1.0, 2.5)
        assert stats.moved == stats.rejected == 0

    def test_rounds_to_milliseconds(self):
        cues = [cue(0, 1.23456, 3.0)]
        intervals = [SpeechInterval(1.234, 3.0)]
        out, _ = snap_cues(cues, intervals)
        assert out[0].start == 1.234


class TestSilenceChecks:
    def test_silence_distance_inside_is_zero(self):
        intervals = [SpeechInterval(1.0, 2.0)]
        assert silence_distance(1.5, intervals) == 0.0

    def test_silence_distance_outside(self):
        intervals = [SpeechInterval(1.0, 2.0)]
        assert silence_distance(2.5, intervals) == pytest.approx(0.5)

    def test_speech_overlap(self):
        intervals = [SpeechInterval(1.0, 2.0), SpeechInterval(3.0, 4.0)]
        assert speech_overlap(1.5, 3.5, intervals) == pytest.approx(1.0)

    def test_flags_hallucinated_cue(self):
        # 完全落在静音里的整条 = whisper 幻听
        cues = [cue(0, 5.00, 6.00), cue(1, 1.10, 1.90)]
        flagged = flag_silent_cues(cues, [SpeechInterval(1.0, 2.0)])
        assert flagged == ["0"]
        assert "no_speech" in cues[0].flags
        assert "no_speech" not in cues[1].flags


class TestOtherLayers:
    def test_global_offset_shifts_all(self):
        cues = [cue(0, 1.0, 2.0), cue(1, 3.0, 4.0)]
        out = apply_global_offset(cues, 0.4)
        assert [(c.start, c.end) for c in out] == [(1.4, 2.4), (3.4, 4.4)]

    def test_global_offset_clamps_at_zero(self):
        out = apply_global_offset([cue(0, 0.1, 1.0)], -0.5)
        assert out[0].start == 0.0
        assert out[0].end == pytest.approx(0.5)

    def test_anchors_not_implemented(self):
        with pytest.raises(NotImplementedError):
            apply_anchors([cue(0, 1.0, 2.0)], [(1.0, 1.2)])

    def test_plan_applies_offset_then_snap(self):
        cues = [cue(0, 1.30, 3.00)]
        intervals = [SpeechInterval(1.50, 3.40)]
        plan = TimingPlan(snap=True, global_offset=0.20)
        out = apply_timing_plan(cues, plan, intervals)
        assert out[0].start == pytest.approx(1.50)
        assert out[0].end == pytest.approx(3.40)

    def test_plan_snap_off_keeps_timing(self):
        cues = [cue(0, 1.30, 3.00)]
        intervals = [SpeechInterval(1.00, 3.20)]
        out = apply_timing_plan(cues, TimingPlan(snap=False), intervals)
        assert (out[0].start, out[0].end) == (1.30, 3.00)
