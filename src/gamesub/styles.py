"""字幕样式：内置预设、从素材画面提取、缩放与 ASS 互通（F6.0）。

样式里的尺寸一律按 1080p 记（``REF_HEIGHT``），实际绘制/导出时按视频高度等比缩放，
这样同一套样式放到 1440p 或 720p 的视频上看起来一样大。
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

#: 样式坐标的参考高度（像素）。所有 size / margin / 描边宽度都按这个高度记。
REF_HEIGHT = 1080

#: 从素材提取样式时，分析用的采样宽度（像素）。越小越快，够看清底部字就行。
SAMPLE_WIDTH = 640


@dataclass
class SubtitleStyle:
    """一套字幕样式。

    ``offset_x`` / ``offset_y`` 是**全局**偏移（正方向：右 / 下），
    每一条字幕自己的偏移在 :class:`~gamesub.subtitles.Cue` 的 ``pos_x/pos_y`` 上。
    """

    name: str = "默认白字黑边"
    font: str = "Microsoft YaHei"
    size: int = 56
    bold: bool = True
    fill: str = "#FFFFFF"
    outline: str = "#000000"
    outline_width: int = 3
    shadow: int = 1
    margin_v: int = 48
    box: str = ""
    offset_x: int = 0
    offset_y: int = 0
    align: str = "bottom"

    # ---------- 缩放 ----------
    def scale(self, height: int) -> float:
        """视频高度 → 缩放系数。"""
        return max(0.1, float(height) / float(REF_HEIGHT))

    def font_px(self, height: int) -> int:
        return max(8, round(self.size * self.scale(height)))

    def outline_px(self, height: int) -> int:
        return max(0, round(self.outline_width * self.scale(height)))

    def margin_px(self, height: int) -> int:
        return round(self.margin_v * self.scale(height))

    def offset_px(self, height: int) -> tuple[int, int]:
        s = self.scale(height)
        return round(self.offset_x * s), round(self.offset_y * s)

    # ---------- 定位 ----------
    def anchor(self, height: int, frame_w: int, cue_dx: int = 0, cue_dy: int = 0) -> tuple[float, float]:
        """返回 (中心 x, 基线 y)，单位是画面像素。"""
        s = self.scale(height)
        cx = frame_w / 2.0 + (self.offset_x + cue_dx) * s
        dy = (self.offset_y + cue_dy) * s
        if self.align == "top":
            baseline = self.margin_px(height) + self.font_px(height) + dy
        else:
            baseline = height - self.margin_px(height) + dy
        return cx, baseline

    # ---------- 存取 ----------
    def copy(self, **changes: object) -> "SubtitleStyle":
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SubtitleStyle":
        known = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        style = cls(**known)
        # 兜底：颜色必须是 #RRGGBB，尺寸/偏移必须是整数，否则回落默认。
        style.fill = _norm_color(style.fill, "#FFFFFF")
        style.outline = _norm_color(style.outline, "#000000")
        style.box = _norm_color(style.box, "") if style.box else ""
        style.size = _norm_int(style.size, 56, 8, 400)
        style.outline_width = _norm_int(style.outline_width, 3, 0, 40)
        style.margin_v = _norm_int(style.margin_v, 48, -2000, 2000)
        style.offset_x = _norm_int(style.offset_x, 0, -4000, 4000)
        style.offset_y = _norm_int(style.offset_y, 0, -4000, 4000)
        if style.align not in {"bottom", "top"}:
            style.align = "bottom"
        return style


# ---------- 预设（F6.0 的六套） ----------

PRESETS: dict[str, SubtitleStyle] = {
    "default": SubtitleStyle(name="默认白字黑边"),
    "impact": SubtitleStyle(
        name="大字冲击", size=86, outline_width=5, shadow=2, margin_v=72
    ),
    "game": SubtitleStyle(
        name="黄黑游戏风", fill="#FFE24A", outline="#1A1200", size=62, outline_width=4
    ),
    "band": SubtitleStyle(
        name="半透明底条", box="#000000", margin_v=40, outline_width=2, shadow=0
    ),
    "top": SubtitleStyle(name="顶部居中", align="top", margin_v=36),
    "thin": SubtitleStyle(
        name="极简细线", bold=False, size=48, outline_width=1, shadow=0, margin_v=40
    ),
}

#: 下拉框显示顺序（key -> 中文名）
PRESET_ORDER = ["default", "impact", "game", "band", "top", "thin"]


def preset_style(key: str) -> SubtitleStyle:
    return PRESETS.get(key, PRESETS["default"]).copy()


# ---------- 颜色与 ASS ----------


def parse_color(value: str) -> tuple[int, int, int]:
    """``#RRGGBB`` → (r, g, b)；非法值返回白色。"""
    text = (value or "").strip().lstrip("#")
    if len(text) != 6:
        return 255, 255, 255
    try:
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    except ValueError:
        return 255, 255, 255


def color_to_ass(value: str, alpha: int = 0) -> str:
    """``#RRGGBB`` → ASS 的 ``&HAABBGGRR``。"""
    r, g, b = parse_color(value)
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _norm_color(value: object, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    text = value.strip()
    if text.startswith("#") and len(text) == 7:
        try:
            int(text[1:], 16)
        except ValueError:
            return fallback
        return text.upper()
    return fallback


def _norm_int(value: object, fallback: int, low: int, high: int) -> int:
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    return max(low, min(high, number))


# ---------- 从素材画面提取 ----------


def analyze_frame(rgb: np.ndarray) -> dict | None:
    """在一帧 RGB 图像里找底部字幕，估计字号、位置、文字色与描边色。

    返回 ``{"size", "margin_v", "fill", "outline", "outline_width"}``（1080p 尺度），
    找不到像字幕的亮色文字时返回 ``None``。
    """

    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h < 60 or w < 60:
        return None

    lum = rgb[:, :, :3].mean(axis=2)
    bright = lum >= 175.0
    dark = lum <= 70.0
    # 「带暗边的亮字」：字幕是白字黑边，亮像素紧挨着暗像素；雪地/星空那种大块亮区不算。
    textish = bright & _dilate(dark, 3)

    y_top = int(h * 0.68)
    y_bot = int(h * 0.96)
    x_lo = int(w * 0.15)
    x_hi = int(w * 0.85)
    if y_bot - y_top < 10 or x_hi - x_lo < 50:
        return None
    sub = textish[y_top:y_bot, x_lo:x_hi]
    rows = sub.sum(axis=1)
    threshold = max(6, int((x_hi - x_lo) * 0.012))
    hit = np.where(rows >= threshold)[0]
    if hit.size < 3:
        return None

    groups: list[tuple[int, int]] = []
    start = prev = int(hit[0])
    for y in hit[1:]:
        y = int(y)
        if y - prev <= 1:
            prev = y
            continue
        groups.append((start, prev))
        start = prev = y
    groups.append((start, prev))

    min_band = max(5, int(h * 0.015))
    max_band = max(10, int(h * 0.09))
    best: tuple[int, int, int, int] | None = None
    for g0, g1 in groups:
        band_h = g1 - g0 + 1
        if not (min_band <= band_h <= max_band):
            continue
        band = sub[g0 : g1 + 1, :]
        xs = np.where(band.sum(axis=0) > 0)[0]
        if xs.size < 5:
            continue
        bx0, bx1 = int(xs[0]), int(xs[-1])
        width = bx1 - bx0 + 1
        if not (w * 0.05 <= width <= w * 0.80):
            continue
        # 字幕基本居中；偏离画面中心太远的（左侧 UI 面板）不要。
        cx = x_lo + (bx0 + bx1) / 2.0
        if abs(cx - w / 2.0) > w * 0.12:
            continue
        fill_ratio = float(band[:, bx0 : bx1 + 1].sum()) / max(1, width * band_h)
        if not (0.04 <= fill_ratio <= 0.65):
            continue
        if best is None or width > best[1] - best[2]:
            best = (y_top + g0, y_top + g1, x_lo + bx0, x_lo + bx1)
    if best is None:
        return None
    y0, y1, x0, x1 = best

    scale = REF_HEIGHT / float(h)
    text_h = y1 - y0 + 1
    size = int(round(text_h * 1.05 * scale))
    margin_v = int(round(max(0, h - y1 - 1) * scale))

    glyph = textish[y0 : y1 + 1, x0 : x1 + 1]
    if glyph.sum() < 10:
        return None
    pixels = rgb[y0 : y1 + 1, x0 : x1 + 1][glyph]
    fill = "#%02X%02X%02X" % tuple(int(v) for v in np.median(pixels, axis=0)[:3])

    # 描边：紧贴亮字、且明显更暗的像素。
    outline = "#000000"
    dark_box = lum[y0 : y1 + 1, x0 : x1 + 1] < 90
    ring = _dilate(glyph, 2) & ~glyph & dark_box
    if ring.sum() >= 20:
        ring_pixels = rgb[y0 : y1 + 1, x0 : x1 + 1][ring]
        outline = "#%02X%02X%02X" % tuple(int(v) for v in np.median(ring_pixels, axis=0)[:3])

    return {
        "size": max(12, min(400, size)),
        "margin_v": max(0, min(2000, margin_v)),
        "fill": fill,
        "outline": outline,
        "outline_width": max(1, int(round(3 * text_h / max(1, h) * 20))),
    }


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    rows, cols = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.zeros_like(mask)
            ys = slice(max(0, dy), rows + min(0, dy))
            yd = slice(max(0, -dy), rows + min(0, -dy))
            xs = slice(max(0, dx), cols + min(0, dx))
            xd = slice(max(0, -dx), cols + min(0, -dx))
            shifted[yd, xd] = mask[ys, xs]
            out |= shifted
    return out


def grab_frame(
    media_path: str | Path,
    at_seconds: float,
    *,
    sample_width: int = SAMPLE_WIDTH,
    ffmpeg: str = "ffmpeg",
    timeout: float = 30.0,
) -> np.ndarray | None:
    """用 ffmpeg 抓一帧（缩到 ``sample_width``）并解码成 RGB ndarray。"""

    cmd = [
        ffmpeg,
        "-v", "error",
        "-ss", f"{max(0.0, float(at_seconds)):.3f}",
        "-i", str(media_path),
        "-frames:v", "1",
        "-vf", f"scale={int(sample_width)}:-2",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    data = np.frombuffer(proc.stdout, dtype=np.uint8)
    if data.size < sample_width * 3 * 10:
        return None
    # 高度由总像素数反推（scale 保持宽高比）。
    height = int(data.size / (sample_width * 3))
    data = data[: height * sample_width * 3]
    return data.reshape(height, sample_width, 3)


def extract_style(
    media_path: str | Path,
    at_seconds: float,
    *,
    ffmpeg: str = "ffmpeg",
    name: str = "从素材提取",
) -> SubtitleStyle | None:
    """抓几帧、找字幕、生成一套风格接近原片的样式；找不到返回 None。

    单帧容易被 UI 文字骗到，所以在播放头附近多抓几帧，只保留「像字幕」的结果
    （字号合理、离底边不高于 15% 画面高），再取中位数。
    """

    picks = []
    for offset in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
        seconds = max(0.0, float(at_seconds) + offset)
        frame = grab_frame(media_path, seconds, ffmpeg=ffmpeg)
        if frame is None:
            continue
        info = analyze_frame(frame)
        if info is None:
            continue
        # 字幕离底边不会太远，字号也不会夸张的大。
        if info["margin_v"] > REF_HEIGHT * 0.15:
            continue
        if not (24 <= info["size"] <= 160):
            continue
        picks.append(info)

    if not picks:
        return None

    # 找「最一致」的一簇：同一套字幕在多帧里字号应当接近；单独的离群值多半是 UI 文字。
    clusters: list[list[dict]] = []
    for info in picks:
        for cluster in clusters:
            base = cluster[0]["size"]
            if abs(info["size"] - base) <= max(4, base * 0.15):
                cluster.append(info)
                break
        else:
            clusters.append([info])
    cluster = max(clusters, key=len)
    if len(cluster) < 2:
        return None

    sizes = sorted(p["size"] for p in cluster)
    margins = sorted(p["margin_v"] for p in cluster)
    mid = len(cluster) // 2
    # 字幕不会紧贴底边（那是按钮/UI），也不会高到画面中间。
    if not (30 <= margins[mid] <= 160):
        return None
    best = cluster[mid]
    return SubtitleStyle(
        name=name,
        size=int(sizes[mid]),
        margin_v=int(margins[mid]),
        fill=best["fill"],
        outline=best["outline"],
        outline_width=max(1, min(12, int(best.get("outline_width", 3)))),
    )


# ---------- 落盘 ----------


def save_style(style: SubtitleStyle, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(style.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_style(path: str | Path) -> SubtitleStyle | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return SubtitleStyle.from_dict(data)
