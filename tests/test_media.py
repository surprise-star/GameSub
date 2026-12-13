"""media 模块测试：现场用 ffmpeg 生成短片再探测，顺带验证工具链。"""
from __future__ import annotations

import subprocess

import pytest

from gamesub.media import MediaError, find_ffmpeg, find_ffprobe, format_duration, probe_media

needs_ffmpeg = pytest.mark.skipif(
    find_ffmpeg() is None or find_ffprobe() is None, reason="本机没有 ffmpeg/ffprobe"
)


@needs_ffmpeg
def test_probe_generated_clip(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            str(find_ffmpeg()), "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440",
            "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(clip),
        ],
        check=True,
        capture_output=True,
    )

    info = probe_media(clip)
    assert info.duration == pytest.approx(2.0, abs=0.2)
    assert info.video is not None
    assert (info.video.width, info.video.height) == (320, 240)
    assert info.video.codec == "h264"
    assert info.video.fps == pytest.approx(25.0)
    assert info.video.is_10bit is False
    assert info.has_audio


def test_missing_file_raises(tmp_path):
    with pytest.raises(MediaError):
        probe_media(tmp_path / "nope.mp4")


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(65, "1:05"), (0, "0:00"), (3665, "1:01:05")],
)
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text
