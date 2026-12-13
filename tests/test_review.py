"""review.py 的单测：时间轴边界、平移、设边界、搜索替换。"""

from __future__ import annotations

import pytest

from gamesub.review import (
    MIN_CUE_DURATION,
    clamp_end,
    clamp_start,
    cue_summary,
    find_next,
    neighbors,
    search_replace,
    set_edge,
    shift_cue,
    time_problems,
)
from gamesub.subtitles import Cue


def make(start: float, end: float, text: str = "测试") -> Cue:
    return Cue(index=0, start=start, end=end, text=text)


def test_shift_cue_moves_both_edges():
    cue = make(10.0, 12.0)
    assert shift_cue(cue, 0.5) is True
    assert (cue.start, cue.end) == (10.5, 12.5)
    assert "time_edited" in cue.flags


def test_shift_cue_clamps_at_zero():
    cue = make(0.2, 1.2)
    assert shift_cue(cue, -1.0) is True
    assert cue.start == 0.0
    assert cue.end == pytest.approx(1.0)


def test_shift_cue_respects_neighbors():
    cues = [make(0.0, 2.0, "一"), make(2.0, 4.0, "二"), make(8.0, 10.0, "三")]
    prev_end, next_start = neighbors(cues, 1)
    # 往右挪 5 秒：会被下一条挡住，但还有空间（next_start=8）
    assert shift_cue(cues[1], 5.0, prev_end=prev_end, next_start=next_start) is True
    assert cues[1].end <= next_start + 1e-9
    assert cues[1].start >= prev_end - 1e-9
    assert cues[1].duration >= MIN_CUE_DURATION - 1e-9

    # 紧挨着下一条时，再往右挪就没有空间，应当拒绝
    tight = [make(0.0, 2.0, "一"), make(2.0, 4.0, "二"), make(4.0, 6.0, "三")]
    prev_end2, next_start2 = neighbors(tight, 1)
    assert shift_cue(tight[1], 5.0, prev_end=prev_end2, next_start=next_start2) is False
    assert (tight[1].start, tight[1].end) == (2.0, 4.0)


def test_shift_cue_rejects_when_no_room():
    cue = make(1.0, 1.2)  # 只有 0.2 秒，已短于最小时长
    assert shift_cue(cue, 0.1) is False


def test_shift_zero_is_noop():
    cue = make(1.0, 2.0)
    assert shift_cue(cue, 0.0) is False
    assert cue.start == 1.0


def test_set_edge_start_and_end():
    cue = make(10.0, 12.0)
    assert set_edge(cue, "end", 13.0) is True
    assert cue.end == 13.0
    assert set_edge(cue, "start", 11.0) is True
    assert cue.start == 11.0
    assert "time_edited" in cue.flags


def test_set_edge_respects_min_duration():
    cue = make(10.0, 12.0)
    assert set_edge(cue, "start", 11.9) is True
    assert cue.start == pytest.approx(12.0 - MIN_CUE_DURATION)


def test_set_edge_rejects_bad_name():
    with pytest.raises(ValueError):
        set_edge(make(1.0, 2.0), "middle", 1.5)


def test_clamp_start_and_end():
    cue = make(10.0, 12.0)
    assert clamp_start(cue, 5.0) == 5.0  # 往前拉长是允许的
    assert clamp_start(cue, 99.0) == pytest.approx(12.0 - MIN_CUE_DURATION)  # 不能越过 end-最短时长
    assert clamp_end(cue, 99.0, next_start=20.0) <= 20.0
    assert clamp_end(cue, 10.0) == pytest.approx(10.0 + MIN_CUE_DURATION)


def test_neighbors_first_and_last():
    cues = [make(1.0, 2.0), make(3.0, 4.0)]
    assert neighbors(cues, 0) == (0.0, 3.0)
    assert neighbors(cues, 1) == (2.0, None)


def test_time_problems_detects_bad_rows():
    cues = [
        make(0.0, 2.0),
        make(1.5, 2.5),  # 与上一条重叠
        make(3.0, 3.1),  # 太短
        make(5.0, 4.0),  # 倒置
    ]
    assert time_problems(cues) == [1, 2, 3]


def test_search_replace_all_and_one():
    cues = [make(0, 1, "示例技能很强"), make(1, 2, "示例技能又说"), make(2, 3, "别的")]
    assert search_replace(cues, "示例技能", "点示例技能") == 2
    assert cues[0].text == "点示例技能很强"
    assert "search_replaced" in cues[0].flags

    cues2 = [make(0, 1, "银狼"), make(1, 2, "银狼")]
    assert search_replace(cues2, "银狼", "银狼小姐", limit=1) == 1
    assert cues2[1].text == "银狼"


def test_search_replace_empty_query():
    cues = [make(0, 1, "原样")]
    assert search_replace(cues, "", "X") == 0
    assert cues[0].text == "原样"


def test_find_next_wraps_by_index():
    cues = [make(0, 1, "甲"), make(1, 2, "目标"), make(2, 3, "乙")]
    assert find_next(cues, "目标") == 1
    assert find_next(cues, "目标", 2) is None
    assert find_next(cues, "甲") == 0
    assert find_next(cues, "") is None


def test_cue_summary_mentions_time_and_text():
    s = cue_summary(make(1.0, 2.5, "你好"))
    assert "1.00" in s and "2.50" in s and "你好" in s
