"""识别退化检测与零时长词修正的回归测试。"""
from __future__ import annotations

from gamesub.asr import Segment, Word, degenerate_reason
from gamesub.subtitles import build_cues


def seg(text: str, start=0.0, end=2.0, words=None, cr=1.0) -> Segment:
    return Segment(
        index=0, start=start, end=end, text=text,
        words=words or [], avg_logprob=-0.3, no_speech_prob=0.1, compression_ratio=cr,
    )


def test_normal_chinese_is_not_degenerate():
    segs = [seg("你封了个烟我看不到"), seg("别关门别关门")]
    assert degenerate_reason(segs, duration=6.0) is None


def test_repeated_chars_are_degenerate():
    segs = [seg("门门门门门门门门")]
    assert "重复" in (degenerate_reason(segs, duration=5.0) or "")


def test_foreign_script_garbage_is_degenerate():
    segs = [seg("ллл ббб ввв ггг ддд её её её")]
    assert degenerate_reason(segs, duration=10.0) is not None


def test_high_speed_is_degenerate():
    segs = [seg("这一句话被模型反复补全成了非常非常长的内容" * 3)]
    assert degenerate_reason(segs, duration=5.0) is not None


def test_zero_length_words_do_not_create_zero_length_cues():
    words = [Word(start=26.5, end=26.5, text="达", probability=0.5)]
    cues = build_cues([seg("达", start=26.5, end=26.5, words=words)])
    assert cues, "应至少产出一条"
    assert all(c.end > c.start for c in cues)
