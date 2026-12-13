"""样式模块单测：预设、颜色转换、缩放定位、从帧提取。"""

from __future__ import annotations

import numpy as np

from gamesub.styles import (
    PRESET_ORDER,
    PRESETS,
    REF_HEIGHT,
    SubtitleStyle,
    analyze_frame,
    color_to_ass,
    parse_color,
    preset_style,
)


def test_six_presets_with_unique_names() -> None:
    assert len(PRESET_ORDER) == 6
    names = {PRESETS[key].name for key in PRESET_ORDER}
    assert len(names) == 6
    assert preset_style("impact").size > preset_style("default").size
    assert preset_style("top").align == "top"


def test_from_dict_sanitizes_bad_values() -> None:
    style = SubtitleStyle.from_dict(
        {"size": "abc", "fill": "red", "outline": "#123456", "margin_v": 99999, "align": "middle"}
    )
    assert style.size == 56
    assert style.fill == "#FFFFFF"
    assert style.outline == "#123456"
    assert style.margin_v == 2000
    assert style.align == "bottom"


def test_parse_and_ass_colour() -> None:
    assert parse_color("#FF0000") == (255, 0, 0)
    assert parse_color("bad") == (255, 255, 255)
    assert color_to_ass("#FF0000") == "&H000000FF"
    assert color_to_ass("#00FF00", alpha=0x80) == "&H8000FF00"


def test_anchor_bottom_and_top() -> None:
    style = SubtitleStyle(size=60, margin_v=40, offset_x=10, offset_y=5)
    cx, baseline = style.anchor(1080, 1920, cue_dx=6, cue_dy=-4)
    assert cx == 1920 / 2 + 10 + 6
    assert baseline == 1080 - 40 + 5 - 4

    top = SubtitleStyle(size=60, margin_v=40, align="top")
    _cx, top_baseline = top.anchor(1080, 1920)
    assert top_baseline == 40 + 60


def test_scale_by_height() -> None:
    style = SubtitleStyle(size=60, margin_v=40, outline_width=3)
    assert style.font_px(2160) == 120
    assert style.margin_px(2160) == 80
    assert style.outline_px(2160) == 6
    assert style.font_px(REF_HEIGHT) == 60


def _frame_with_bar() -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[300:331, 200:440] = 255  # 底部一条白色「字幕」
    return frame


def test_analyze_frame_finds_bottom_text() -> None:
    info = analyze_frame(_frame_with_bar())
    assert info is not None
    assert info["fill"] == "#FFFFFF"
    # 31 px 字高 → 1080p 下约 31*3*1.05 ≈ 98 px
    assert 90 <= info["size"] <= 105
    # 底边距 360-331=29 px → 1080p 下约 87
    assert 80 <= info["margin_v"] <= 95


def test_analyze_frame_returns_none_on_blank() -> None:
    assert analyze_frame(np.zeros((360, 640, 3), dtype=np.uint8)) is None
    assert analyze_frame(np.zeros((20, 20, 3), dtype=np.uint8)) is None
