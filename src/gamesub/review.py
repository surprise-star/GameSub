"""审核页的纯逻辑：时间轴微调、搜索替换（不依赖 Qt，便于单测）。

界面只管把按钮/快捷键接到这里；所有边界检查都在这个模块里做，避免
「拖出负数时间」「和相邻条重叠」「缩成 0 秒条」这类脏数据。
"""

from __future__ import annotations

from typing import Sequence

from .subtitles import Cue, display_len

MIN_CUE_DURATION = 0.3


def _bounds(cue: Cue, prev_end: float, next_start: float | None) -> tuple[float, float]:
    lo = max(0.0, prev_end)
    hi = next_start if next_start is not None else cue.end + 3600.0
    return lo, hi


def clamp_start(cue: Cue, value: float, *, prev_end: float = 0.0, next_start: float | None = None) -> float:
    """把起点夹到「不越过上一条结尾、不短于最小时长」的合法范围。"""
    lo, _ = _bounds(cue, prev_end, next_start)
    hi = cue.end - MIN_CUE_DURATION
    if hi < lo:
        return cue.start
    return min(max(value, lo), hi)


def clamp_end(cue: Cue, value: float, *, prev_end: float = 0.0, next_start: float | None = None) -> float:
    lo = cue.start + MIN_CUE_DURATION
    _, hi = _bounds(cue, prev_end, next_start)
    if hi < lo:
        return cue.end
    return min(max(value, lo), hi)


def shift_cue(
    cue: Cue,
    delta: float,
    *,
    prev_end: float = 0.0,
    next_start: float | None = None,
) -> bool:
    """整体平移一条字幕；越界就夹住，夹完仍合法才算成功。"""
    if delta == 0:
        return False
    new_start = clamp_start(cue, cue.start + delta, prev_end=prev_end, next_start=next_start)
    span = cue.end - cue.start
    new_end = new_start + span
    if next_start is not None:
        new_end = min(new_end, next_start)
        new_start = new_end - span
    if new_end - new_start < MIN_CUE_DURATION - 1e-9:
        return False
    if abs(new_start - cue.start) < 1e-6 and abs(new_end - cue.end) < 1e-6:
        return False
    cue.start = round(max(0.0, new_start), 3)
    cue.end = round(max(cue.start + MIN_CUE_DURATION, new_end), 3)
    if "time_edited" not in cue.flags:
        cue.flags.append("time_edited")
    return True


def set_edge(
    cue: Cue,
    edge: str,
    value: float,
    *,
    prev_end: float = 0.0,
    next_start: float | None = None,
) -> bool:
    """把起点或终点设到某个值（「以播放位置设为起点/终点」用）。"""
    if edge == "start":
        new = clamp_start(cue, value, prev_end=prev_end, next_start=next_start)
        if abs(new - cue.start) < 1e-6:
            return False
        cue.start = round(new, 3)
    elif edge == "end":
        new = clamp_end(cue, value, prev_end=prev_end, next_start=next_start)
        if abs(new - cue.end) < 1e-6:
            return False
        cue.end = round(new, 3)
    else:
        raise ValueError(f"未知的边界：{edge}")
    if "time_edited" not in cue.flags:
        cue.flags.append("time_edited")
    return True


def neighbors(cues: Sequence[Cue], index: int) -> tuple[float, float | None]:
    """返回 (上一条结尾时间, 下一条开始时间)。"""
    prev_end = cues[index - 1].end if index > 0 else 0.0
    next_start = cues[index + 1].start if index + 1 < len(cues) else None
    return prev_end, next_start


def time_problems(cues: Sequence[Cue], *, min_gap: float = 0.0) -> list[int]:
    """找出时间有问题的条目编号（负数 / 倒置 / 过短 / 与相邻条重叠）。"""
    bad: list[int] = []
    for i, cue in enumerate(cues):
        if cue.start < 0 or cue.end <= cue.start or cue.duration < MIN_CUE_DURATION - 1e-9:
            bad.append(i)
            continue
        if i > 0 and cue.start < cues[i - 1].end - min_gap - 1e-9:
            bad.append(i)
    return bad


def search_replace(
    cues: Sequence[Cue],
    query: str,
    replacement: str = "",
    *,
    limit: int | None = None,
) -> int:
    """在字幕文本里做字面替换，返回改了几条。

    ``limit=1`` 时只改第一条（「替换下一个」）。空 query 直接返回 0。
    """
    if not query:
        return 0
    changed = 0
    for cue in cues:
        if query not in cue.text:
            continue
        cue.text = cue.text.replace(query, replacement)
        if "search_replaced" not in cue.flags:
            cue.flags.append("search_replaced")
        changed += 1
        if limit is not None and changed >= limit:
            break
    return changed


def find_next(cues: Sequence[Cue], query: str, start_index: int = 0) -> int | None:
    """从 start_index 起找下一条包含 query 的编号，找不到回 None。"""
    if not query:
        return None
    for i in range(max(0, start_index), len(cues)):
        if query in cues[i].text:
            return i
    return None


def cue_summary(cue: Cue) -> str:
    """一行摘要，用在状态栏/日志。"""
    return f"[{cue.start:7.2f}-{cue.end:6.2f}] {display_len(cue.text)} 字 {cue.text}"
