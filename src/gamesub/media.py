"""ffmpeg / ffprobe 定位与媒体探测（P1）。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .paths import Paths, repo_root


class MediaError(RuntimeError):
    """探测失败（文件损坏、不是媒体、ffprobe 缺失等）。"""


@dataclass
class VideoStream:
    codec: str
    width: int
    height: int
    pix_fmt: str
    fps: float
    bit_rate: int
    profile: str = ""

    @property
    def is_10bit(self) -> bool:
        return any(tag in self.pix_fmt for tag in ("10le", "10be", "p010"))


@dataclass
class AudioStream:
    codec: str
    channels: int
    sample_rate: int
    bit_rate: int


@dataclass
class MediaInfo:
    path: Path
    duration: float
    size: int
    format_name: str
    bit_rate: int
    video: VideoStream | None = None
    audio: AudioStream | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def has_audio(self) -> bool:
        return self.audio is not None


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("GAMESUB_FFMPEG_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.append(Paths().home / "tools" / "ffmpeg")
    dirs.append(repo_root() / "tools" / "ffmpeg")
    return dirs


def _find_in_dirs(exe_name: str) -> Path | None:
    for base in _candidate_dirs():
        if not base.exists():
            continue
        direct = base / exe_name
        if direct.is_file():
            return direct
        for match in sorted(base.rglob(exe_name)):
            return match
    found = shutil.which(exe_name)
    return Path(found) if found else None


def find_ffmpeg() -> Path | None:
    return _find_in_dirs("ffmpeg.exe")


def find_ffprobe() -> Path | None:
    return _find_in_dirs("ffprobe.exe")


def require_ffprobe() -> Path:
    exe = find_ffprobe()
    if exe is None:
        raise MediaError("找不到 ffprobe.exe：请把 ffmpeg 放到 tools/ffmpeg/ 下或加入 PATH")
    return exe


def _to_float(value: str | None) -> float:
    """把 "60/1" / "51965952/926425" 解析成 float。"""
    if not value:
        return 0.0
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _to_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def probe_media(path: Path | str, timeout: float = 60.0) -> MediaInfo:
    """读取媒体参数；失败抛 MediaError。"""
    media_path = Path(path)
    if not media_path.is_file():
        raise MediaError(f"文件不存在：{media_path}")

    exe = require_ffprobe()
    cmd = [
        str(exe),
        "-v", "error",
        "-show_entries",
        "format=duration,size,bit_rate,format_name:"
        "stream=index,codec_name,codec_type,width,height,pix_fmt,"
        "r_frame_rate,avg_frame_rate,bit_rate,channels,sample_rate,profile",
        "-of", "json",
        str(media_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise MediaError(f"无法启动 ffprobe：{exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffprobe 超时（{timeout}s）：{media_path.name}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        message = detail[-1] if detail else f"ffprobe 退出码 {proc.returncode}"
        raise MediaError(f"探测失败：{message}")

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe 输出不是合法 JSON：{exc}") from exc

    fmt = data.get("format", {})
    info = MediaInfo(
        path=media_path,
        duration=float(fmt.get("duration") or 0.0),
        size=_to_int(fmt.get("size")) or media_path.stat().st_size,
        format_name=str(fmt.get("format_name") or ""),
        bit_rate=_to_int(fmt.get("bit_rate")),
        raw=data,
    )

    for stream in data.get("streams", []):
        kind = stream.get("codec_type")
        if kind == "video" and info.video is None:
            fps = _to_float(stream.get("avg_frame_rate")) or _to_float(stream.get("r_frame_rate"))
            info.video = VideoStream(
                codec=str(stream.get("codec_name") or ""),
                width=_to_int(stream.get("width")),
                height=_to_int(stream.get("height")),
                pix_fmt=str(stream.get("pix_fmt") or ""),
                fps=round(fps, 3),
                bit_rate=_to_int(stream.get("bit_rate")),
                profile=str(stream.get("profile") or ""),
            )
        elif kind == "audio" and info.audio is None:
            info.audio = AudioStream(
                codec=str(stream.get("codec_name") or ""),
                channels=_to_int(stream.get("channels")),
                sample_rate=_to_int(stream.get("sample_rate")),
                bit_rate=_to_int(stream.get("bit_rate")),
            )

    if info.video is None:
        raise MediaError(f"没有视频轨：{media_path.name}")
    if info.duration <= 0:
        raise MediaError(f"读不到时长：{media_path.name}")
    return info


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def decode_audio(path: Path | str, sample_rate: int = 16000, timeout: float = 900.0):
    """用 ffmpeg 解码成 float32 单声道 numpy 数组。

    不走 faster-whisper 自带的 PyAV 解码：1.1.1 与 av 19 的 `metadata_errors`
    参数不兼容，而且我们自己解码才能统一控制采样率。
    """
    import numpy as np

    media_path = Path(path)
    if not media_path.is_file():
        raise MediaError(f"文件不存在：{media_path}")

    exe = find_ffmpeg()
    if exe is None:
        raise MediaError("找不到 ffmpeg.exe：请把 ffmpeg 放到 tools/ffmpeg/ 下或加入 PATH")

    cmd = [
        str(exe), "-v", "error", "-i", str(media_path),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffmpeg 解码超时（{timeout}s）：{media_path.name}") from exc

    if proc.returncode != 0 or not proc.stdout:
        detail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        message = detail[-1] if detail else f"ffmpeg 退出码 {proc.returncode}"
        raise MediaError(f"解码音频失败：{message}")

    return np.frombuffer(proc.stdout, dtype=np.float32)

