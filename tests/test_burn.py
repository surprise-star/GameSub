"""P5 硬字幕 / 无损封装的命令构造与编码器选择（不跑真实 ffmpeg 的部分）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from gamesub.burn import (
    BurnError,
    choose_encoder,
    plan_burn,
    plan_remux,
    QUALITY_PRESETS,
    available_encoders,
)
from gamesub.media import MediaInfo, VideoStream

ALL = {"libx265", "libx264", "hevc_nvenc", "h264_nvenc"}


def info(codec: str = "hevc") -> MediaInfo:
    return MediaInfo(
        path=Path("x.mp4"),
        duration=20.0,
        size=1,
        format_name="mp4",
        bit_rate=1,
        video=VideoStream(codec=codec, width=2560, height=1440, pix_fmt="yuv420p", fps=60.0, bit_rate=1),
    )


def touch(tmp_path: Path, name: str, text: str = "") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_choose_encoder_prefers_nvenc_for_hevc():
    enc = choose_encoder(info("hevc"), encoders=ALL)
    assert enc.name == "hevc_nvenc" and enc.is_nvenc


def test_choose_encoder_falls_back_to_x265_without_nvenc():
    enc = choose_encoder(info("hevc"), encoders={"libx265", "libx264"})
    assert enc.name == "libx265" and not enc.is_nvenc


def test_choose_encoder_h264_source_uses_h264():
    enc = choose_encoder(info("h264"), encoders=ALL)
    assert enc.name == "h264_nvenc" and enc.codec == "h264"


def test_choose_encoder_errors_when_nothing_available():
    with pytest.raises(BurnError):
        choose_encoder(info("hevc"), encoders={"av1_nvenc"})


def test_nvenc_and_software_args_differ_by_quality():
    enc_nv = choose_encoder(info("hevc"), encoders=ALL)
    args = enc_nv.video_args(3)
    assert args[:2] == ["-c:v", "hevc_nvenc"]
    assert "-cq" in args and str(QUALITY_PRESETS[3][0]) in args
    enc_sw = choose_encoder(info("hevc"), encoders={"libx265"})
    sw_args = enc_sw.video_args(3)
    assert sw_args[:3] == ["-c:v", "libx265", "-preset"]
    assert "-crf" in sw_args and str(QUALITY_PRESETS[3][1]) in sw_args


def test_plan_burn_copies_sub_and_builds_relative_filter(tmp_path):
    src = touch(tmp_path, "in.mp4")
    sub = touch(tmp_path, "cues.ass", "[Script Info]\n")
    out = tmp_path / "out.mp4"
    work = tmp_path / "work"
    plan = plan_burn(src, sub, out, info=info(), quality=2, encoders=ALL, workdir=work)
    assert (work / "sub.ass").exists(), "ASS 必须拷进工作目录，命令里只用相对路径"
    assert any(a.startswith("ass=sub.ass") for a in plan.cmd)
    assert ":" not in plan.filter_chain.split("=")[1].split(":")[0]
    assert str(out) in plan.cmd
    assert "-c:a" in plan.cmd and plan.cmd[plan.cmd.index("-c:a") + 1] == "copy"


def test_plan_burn_missing_files_raise(tmp_path):
    with pytest.raises(BurnError):
        plan_burn(tmp_path / "nope.mp4", touch(tmp_path, "a.srt"), tmp_path / "o.mp4")


def test_plan_remux_mp4_uses_mov_text(tmp_path):
    src = touch(tmp_path, "in.mp4")
    sub = touch(tmp_path, "a.srt")
    plan = plan_remux(src, sub, tmp_path / "out.mp4", container="mp4")
    assert plan.subtitle_codec == "mov_text"
    assert plan.cmd[plan.cmd.index("-c") + 1] == "copy"
    assert plan.cmd[plan.cmd.index("-c:s") + 1] == "mov_text"


def test_plan_remux_mkv_uses_srt(tmp_path):
    src = touch(tmp_path, "in.mkv")
    sub = touch(tmp_path, "a.ass")
    plan = plan_remux(src, sub, tmp_path / "out.mkv", container="mkv")
    assert plan.subtitle_codec == "srt"


def test_plan_remux_rejects_ass_in_mp4(tmp_path):
    src = touch(tmp_path, "in.mp4")
    sub = touch(tmp_path, "a.ass")
    with pytest.raises(BurnError):
        plan_remux(src, sub, tmp_path / "out.mp4", container="mp4")
