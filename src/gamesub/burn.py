"""字幕烧录（硬字幕）与无损封装（软字幕）。

两条链路：

* **硬字幕**：把 ASS 烧进画面，视频必须重编码。编码器优先 NVENC（快），
  不可用时回 x265/x264（慢但稳）。实测（20 秒 1440p60 片段）：
  ``libx265 preset=medium crf=18`` 22.0s / 6.7 MB / SSIM 0.9921；
  ``hevc_nvenc preset=p5 cq=20`` 6.1s / 15.8 MB / SSIM 0.9935。
* **无损封装**：视频流直接 copy，只把字幕塞进容器（MP4 用 ``mov_text``，
  MKV 用 ``srt``），画质零损失，秒级完成。

Windows 上的坑：filtergraph 里出现盘符冒号或反斜杠会被当参数分隔符，
所以烧录时把 ASS 与字体拷进纯 ASCII 临时目录、切 cwd 用相对路径。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .media import MediaInfo, find_ffmpeg, probe_media

ProgressFn = Callable[[float], None]


class BurnError(RuntimeError):
    """烧录/封装失败。"""


#: 质量档位 1~5 → (NVENC cq, x265 crf, x264 crf)。数字越小画质越高。
QUALITY_PRESETS = {
    1: (16, 14, 14),
    2: (18, 16, 16),
    3: (20, 18, 18),
    4: (23, 20, 20),
    5: (26, 23, 23),
}


@dataclass
class EncoderChoice:
    name: str
    is_nvenc: bool
    codec: str  # "hevc" / "h264"
    reason: str = ""

    def video_args(self, quality: int = 3) -> list[str]:
        cq, crf265, crf264 = QUALITY_PRESETS.get(quality, QUALITY_PRESETS[3])
        if self.is_nvenc:
            return [
                "-c:v",
                self.name,
                "-preset",
                "p5",
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                str(cq),
                "-b:v",
                "0",
            ]
        if self.codec == "hevc":
            return ["-c:v", "libx265", "-preset", "medium", "-crf", str(crf265)]
        return ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf264)]


@dataclass
class BurnPlan:
    cmd: list[str]
    encoder: EncoderChoice
    workdir: Path
    filter_chain: str
    note: str = ""


# ---------------------------------------------------------------- 编码器

_ENCODER_CACHE: dict[str, set[str]] = {}


def available_encoders(ffmpeg: str | None = None) -> set[str]:
    """列出 ffmpeg 自带的视频编码器（带缓存）。"""

    exe = ffmpeg or find_ffmpeg()
    if not exe:
        return set()
    if exe in _ENCODER_CACHE:
        return _ENCODER_CACHE[exe]
    try:
        proc = subprocess.run(
            [exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        _ENCODER_CACHE[exe] = set()
        return set()
    names = set()
    for line in (proc.stdout or "").splitlines():
        m = re.match(r"^\s*V[.A-Z]{5}\s+(\S+)", line)
        if m:
            names.add(m.group(1))
    _ENCODER_CACHE[exe] = names
    return names


def choose_encoder(
    info: MediaInfo | None = None,
    *,
    prefer: str = "auto",
    encoders: Sequence[str] | None = None,
) -> EncoderChoice:
    """按源编码选编码器：HEVC 源 → hevc，H.264 源 → h264；NVENC 优先。"""

    names = set(encoders) if encoders is not None else available_encoders()
    codec = "hevc"
    if info is not None and info.video and info.video.codec:
        if info.video.codec.lower() in {"h264", "avc1", "avc"}:
            codec = "h264"

    want_nvenc = prefer in {"auto", "nvenc"}
    want_sw = prefer in {"auto", "software"}
    if codec == "hevc":
        if want_nvenc and "hevc_nvenc" in names:
            return EncoderChoice("hevc_nvenc", True, "hevc", "NVENC 可用，优先用显卡编码")
        if want_sw and "libx265" in names:
            return EncoderChoice("libx265", False, "hevc", "没有 NVENC，回退 x265")
        if "libx264" in names:
            return EncoderChoice("libx264", False, "h264", "没有 HEVC 编码器，回退 H.264 8bit")
    else:
        if want_nvenc and "h264_nvenc" in names:
            return EncoderChoice("h264_nvenc", True, "h264", "NVENC 可用，优先用显卡编码")
        if want_sw and "libx264" in names:
            return EncoderChoice("libx264", False, "h264", "没有 NVENC，回退 x264")
    raise BurnError("找不到可用的视频编码器（libx265 / libx264 / NVENC 全不可用）")


# ---------------------------------------------------------------- 硬字幕

def _safe_filter_path(name: str) -> str:
    """filtergraph 里只放相对文件名，避免盘符冒号与反斜杠。"""

    return name.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def plan_burn(
    src: str | Path,
    subtitle: str | Path,
    out: str | Path,
    *,
    info: MediaInfo | None = None,
    quality: int = 3,
    prefer: str = "auto",
    fonts_dir: str | Path | None = None,
    encoders: Sequence[str] | None = None,
    workdir: str | Path | None = None,
) -> BurnPlan:
    """生成烧录命令。ASS 与字体先拷进 ASCII 临时目录，命令里只用相对路径。"""

    src_path = Path(src).resolve()
    sub_path = Path(subtitle).resolve()
    out_path = Path(out).resolve()
    if not src_path.exists():
        raise BurnError(f"源视频不存在：{src_path}")
    if not sub_path.exists():
        raise BurnError(f"字幕文件不存在：{sub_path}")

    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="gamesub-burn-"))
    work.mkdir(parents=True, exist_ok=True)
    sub_name = "sub.ass" if sub_path.suffix.lower() == ".ass" else "sub.srt"
    shutil.copyfile(sub_path, work / sub_name)

    filters = []
    if fonts_dir and Path(fonts_dir).is_dir():
        fonts_target = work / "fonts"
        if fonts_target.exists():
            shutil.rmtree(fonts_target, ignore_errors=True)
        shutil.copytree(fonts_dir, fonts_target)
        filters.append(f"ass={_safe_filter_path(sub_name)}:fontsdir=fonts")
    else:
        filters.append(f"ass={_safe_filter_path(sub_name)}")

    media = info or probe_media(src_path)
    enc = choose_encoder(media, prefer=prefer, encoders=encoders)

    cmd = [
        str(find_ffmpeg() or "ffmpeg"),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(src_path),
        "-vf",
        ",".join(filters),
        *enc.video_args(quality),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        "-nostats",
        str(out_path),
    ]
    note = f"{enc.name}（{enc.reason}），质量档 {quality}"
    return BurnPlan(cmd=cmd, encoder=enc, workdir=work, filter_chain=",".join(filters), note=note)


def run_burn(
    plan: BurnPlan,
    *,
    duration: float = 0.0,
    progress: ProgressFn | None = None,
    cancel: Callable[[], bool] | None = None,
) -> None:
    """执行烧录，按 ffmpeg ``-progress`` 的 out_time_us 回报 0~1；可中途取消。"""

    proc = subprocess.Popen(
        plan.cmd,
        cwd=str(plan.workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    last_error: list[str] = []
    cancelled = False
    try:
        for line in proc.stdout:
            if cancel and cancel():
                cancelled = True
                proc.kill()
                break
            key, _, value = line.strip().partition("=")
            if key in {"out_time_us", "out_time_ms"} and duration > 0:
                try:
                    seconds = int(value) / 1_000_000
                except ValueError:
                    continue
                if progress:
                    progress(min(1.0, max(0.0, seconds / duration)))
        err = proc.stderr.read() if proc.stderr else ""
        if err:
            last_error = err.strip().splitlines()[-8:]
        code = proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise BurnError("ffmpeg 卡住超过 60 秒，已终止") from None
    finally:
        shutil.rmtree(plan.workdir, ignore_errors=True)
    if cancelled:
        raise BurnError("已取消")
    if code != 0:
        raise BurnError("烧录失败：" + ("\n".join(last_error) or f"exit {code}"))
    if progress:
        progress(1.0)


def burn_subtitles(
    src: str | Path,
    subtitle: str | Path,
    out: str | Path,
    *,
    quality: int = 3,
    prefer: str = "auto",
    fonts_dir: str | Path | None = None,
    progress: ProgressFn | None = None,
    cancel: Callable[[], bool] | None = None,
    info: MediaInfo | None = None,
) -> BurnPlan:
    media = info or probe_media(src)
    plan = plan_burn(
        src, subtitle, out, info=media, quality=quality, prefer=prefer, fonts_dir=fonts_dir
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    run_burn(plan, duration=media.duration, progress=progress, cancel=cancel)
    return plan


# ---------------------------------------------------------------- 无损封装

@dataclass
class RemuxPlan:
    cmd: list[str]
    container: str
    subtitle_codec: str
    note: str = ""


def plan_remux(
    src: str | Path,
    subtitle: str | Path,
    out: str | Path,
    *,
    container: str = "mp4",
    language: str = "chi",
    title: str = "中文",
) -> RemuxPlan:
    """视频/音频流 copy，只把字幕塞进容器。MP4 用 mov_text，MKV 用 srt。"""

    src_path = Path(src).resolve()
    sub_path = Path(subtitle).resolve()
    out_path = Path(out).resolve()
    if not src_path.exists():
        raise BurnError(f"源视频不存在：{src_path}")
    if not sub_path.exists():
        raise BurnError(f"字幕文件不存在：{sub_path}")
    if container not in {"mp4", "mkv"}:
        raise BurnError(f"不支持的容器：{container}")

    codec = "mov_text" if container == "mp4" else "srt"
    if container == "mp4" and sub_path.suffix.lower() == ".ass":
        # MP4 装不了 ASS，先转 SRT 由调用方负责；这里明确报错，避免静默丢样式。
        raise BurnError("MP4 软字幕只支持 SRT，请先把 ASS 转成 SRT")
    cmd = [
        str(find_ffmpeg() or "ffmpeg"),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(src_path),
        "-i",
        str(sub_path),
        "-map",
        "0",
        "-map",
        "1",
        "-c",
        "copy",
        "-c:s",
        codec,
        f"-metadata:s:s:0",
        f"language={language}",
        f"-metadata:s:s:0",
        f"title={title}",
        "-disposition:s:0",
        "default",
        *(["-movflags", "+faststart"] if container == "mp4" else []),
        str(out_path),
    ]
    return RemuxPlan(
        cmd=cmd,
        container=container,
        subtitle_codec=codec,
        note=f"视频/音频直接 copy，字幕编码为 {codec}（无损）",
    )


def remux_with_subs(
    src: str | Path,
    subtitle: str | Path,
    out: str | Path,
    *,
    container: str = "mp4",
) -> RemuxPlan:
    plan = plan_remux(src, subtitle, out, container=container)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        plan.cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-8:]
        raise BurnError("封装失败：" + ("\n".join(tail) or f"exit {proc.returncode}"))
    return plan


def probe_subtitle_streams(path: str | Path) -> list[dict]:
    """用 ffprobe 看输出里有没有字幕流、是什么编码。"""

    ffprobe = Path(find_ffmpeg() or "").with_name("ffprobe.exe")
    if not ffprobe.exists():
        return []
    proc = subprocess.run(
        [
            str(ffprobe),
            "-v",
            "error",
            "-select_streams",
            "s",
            "-show_entries",
            "stream=index,codec_name:stream_tags=language,title",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return []
    try:
        return json.loads(proc.stdout or "{}").get("streams", [])
    except json.JSONDecodeError:
        return []
