"""P5 导出：SRT/ASS 格式与「导出后能再导入」的自检。"""

from __future__ import annotations

import pytest

from gamesub.export import (
    SRT_BOM,
    prepare_cues,
    srt_text,
    ass_text,
    write_srt,
    write_ass,
    parse_srt,
    validate_srt,
    unique_path,
    AssStyle,
    ExportStats,
)
from gamesub.subtitles import Cue


def make_cue(text: str, start: float = 0.0, end: float = 1.0, flags=None) -> Cue:
    return Cue(index=0, start=start, end=end, text=text, flags=list(flags or []))


def test_srt_has_bom_crlf_and_contiguous_numbers():
    cues = [make_cue("第一句", 0.0, 1.5), make_cue("第二句", 1.6, 3.0)]
    text = srt_text(cues)
    assert text.startswith(SRT_BOM)
    assert "\r\n" in text
    assert "1\r\n00:00:00,000 --> 00:00:01,500\r\n第一句" in text
    assert "2\r\n00:00:01,600 --> 00:00:03,000\r\n第二句" in text
    assert text.endswith("\r\n\r\n")


def test_prepare_drops_empty_and_hallucination_and_renumbers():
    cues = [
        make_cue("留着", 0.0, 1.2),
        make_cue("   ", 1.2, 2.0),
        make_cue("幻听", 2.0, 2.6, flags=["no_speech"]),
        make_cue("也留着", 2.6, 4.0),
    ]
    st = ExportStats()
    out = prepare_cues(cues, stats=st)
    assert [c.text for c in out] == ["留着", "也留着"]
    assert [c.index for c in out] == [0, 1]
    assert st.dropped_empty == 1 and st.dropped_no_speech == 1
    assert st.written == 2


def test_prepare_extends_too_short_cue():
    st = ExportStats()
    out = prepare_cues([make_cue("短", 1.0, 1.05)], stats=st)
    assert out[0].end - out[0].start == pytest.approx(0.5)
    assert st.extended == 1


def test_prepare_prevents_overlap():
    cues = [make_cue("前", 0.0, 2.0), make_cue("后", 1.5, 1.8)]
    out = prepare_cues(cues)
    assert out[1].start >= out[0].end
    assert out[1].end > out[1].start


def test_roundtrip_parse_matches_source():
    cues = [
        make_cue("示例词，只要你给我把技能点满", 0.51, 2.69),
        make_cue("别关门，你关门", 22.4, 24.0),
    ]
    entries = parse_srt(srt_text(cues))
    assert len(entries) == 2
    assert entries[0].text == "示例词，只要你给我把技能点满"
    assert entries[0].start == pytest.approx(0.51, abs=1e-3)
    assert entries[1].end == pytest.approx(24.0, abs=1e-3)
    assert validate_srt(srt_text(cues)) == []


def test_validate_flags_missing_bom():
    text = srt_text([make_cue("无 BOM", 0, 1)], bom=False)
    problems = validate_srt(text)
    assert any("BOM" in p for p in problems)


def test_validate_flags_overlap():
    bad = (
        f"{SRT_BOM}1\r\n00:00:00,000 --> 00:00:05,000\r\nA\r\n\r\n"
        "2\r\n00:00:04,000 --> 00:00:06,000\r\nB\r\n\r\n"
    )
    assert any("重叠" in p for p in validate_srt(bad))


def test_ass_has_style_and_events():
    cues = [make_cue("第一行\n第二行", 0.0, 1.0), make_cue("带{花括号}", 1.0, 2.0)]
    text = ass_text(cues, AssStyle(name="GameSub", font="Microsoft YaHei"))
    assert "[V4+ Styles]" in text and "[Events]" in text
    assert "Style: GameSub,Microsoft YaHei" in text
    assert "Dialogue: 0,0:00:00.00,0:00:01.00,GameSub,,0,0,0,,第一行\\N第二行" in text
    assert "带\\{花括号\\}" in text


def test_write_files_and_read_back(tmp_path):
    cues = [make_cue("一句话", 0.5, 2.0)]
    srt_path = tmp_path / "a.srt"
    ass_path = tmp_path / "a.ass"
    st = write_srt(srt_path, cues)
    assert st.written == 1
    with open(srt_path, encoding="utf-8", newline="") as fh:
        data = fh.read()
    assert data.startswith(SRT_BOM)
    assert "\r\n" in data
    assert validate_srt(data) == []
    st_ass = write_ass(ass_path, cues)
    assert st_ass.written == 1
    assert "\nDialogue: 0," in ass_path.read_text(encoding="utf-8")


def test_unique_path_never_overwrites(tmp_path):
    first = tmp_path / "out.srt"
    first.write_text("x", encoding="utf-8")
    second = unique_path(first)
    assert second == tmp_path / "out_1.srt"
    second.write_text("y", encoding="utf-8")
    assert unique_path(first) == tmp_path / "out_2.srt"

def test_ass_carries_per_cue_position():
    cue = Cue(index=0, start=0.0, end=1.0, text="挪过位置", pos_x=40, pos_y=-20)
    text = ass_text([cue], AssStyle())
    assert "\\pos(1000,1012)" in text  # 1920/2+40, 1080-48-20
    plain = ass_text([Cue(index=0, start=0.0, end=1.0, text="没挪")], AssStyle())
    assert "\\pos(" not in plain


def test_ass_global_offset_applies_to_every_cue():
    style = AssStyle(offset_x=-60, offset_y=10)
    text = ass_text([Cue(index=0, start=0.0, end=1.0, text="一")], style)
    assert "\\pos(900,1042)" in text  # 960-60, 1080-48+10


def test_ass_style_for_box_and_top():
    from gamesub.export import ass_style_for
    from gamesub.styles import SubtitleStyle

    boxed = ass_style_for(SubtitleStyle(box="#000000", align="top"))
    assert boxed.border_style == 3
    assert boxed.alignment == 8
    plain = ass_style_for(SubtitleStyle())
    assert plain.border_style == 1
    assert plain.alignment == 2
