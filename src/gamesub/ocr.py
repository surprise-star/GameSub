"""画面文字辅助（F2.11）：把屏幕上的字当作「同一时刻画面上确实出现过这个词」的证据。

只做一件事：**订正同音专名**。画面上写着「符玄」、识别成「服悬」，时间窗对得上，
就替换成「符玄」并打 `ocr_fix`。

三条硬约束（都是踩坑换来的）：
1. 绝不塞 `initial_prompt`——实测 5 条术语就能让高噪段整段崩成「门门门」。
2. 只做「同长度、同拼音、一边是词表写法」的替换；常用词（已经/时间/行了）一律不动。
3. 只信时间窗对得上的：画面文字要落在这一条字幕的时间范围（±1 秒）内。
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dictionary import DictPack
from .logging_setup import get_logger

log = get_logger(__name__)

SAMPLE_WIDTH = 960       # 先缩小再 OCR；1080p 全尺寸太慢
MIN_CONF = 0.70
TIME_PAD = 1.0           # 画面出现时间与字幕时间的容差（秒）
MIN_TOKEN_LEN = 2
MAX_TOKEN_LEN = 8

# 这些词每天都在 UI 上出现，替换它们只有坏处
STOPWORDS = {
    "等级", "角色", "背包", "任务", "好友", "委托", "商店", "合成", "成就", "短信",
    "指南", "导航", "编队", "跃迁", "教程", "活动", "设置", "返回", "确定", "取消",
    "已启用", "已装备", "未持有", "查看详情", "点击", "页签", "试用", "星魂", "已满",
    "开拓等级", "均衡等级", "队伍", "技能", "光锥", "遗器",
}

_CJK = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


@dataclass
class OcrToken:
    text: str
    start: float
    end: float
    conf: float = 1.0

    def to_dict(self) -> dict:
        return {"text": self.text, "start": self.start, "end": self.end, "conf": self.conf}


@dataclass
class OcrStats:
    frames: int = 0
    tokens: int = 0
    fixed: int = 0
    seconds: float = 0.0

    def summary(self) -> str:
        if not self.tokens:
            return ""
        return f"画面文字 {self.tokens} 处，订正 {self.fixed} 条"

    def to_dict(self) -> dict:
        return {
            "frames": self.frames,
            "tokens": self.tokens,
            "fixed": self.fixed,
            "seconds": round(self.seconds, 2),
        }


def _clean(text: str) -> str:
    return "".join(_CJK.findall(text or ""))


def text_key(text: str) -> str:
    return _clean(text).lower()


def pinyin_key(text: str) -> str:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:  # pragma: no cover - 没装 pypinyin 时退化成字面比较
        return text_key(text)
    return "".join(lazy_pinyin(_clean(text), style=Style.NORMAL)).lower()


def py_dist(a: str, b: str) -> int:
    """两个拼音串的最小编辑距离。"""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_ENGINE = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _ENGINE = RapidOCR()
    return _ENGINE


def _frame_stream(media: Path, *, fps: float, width: int, ffmpeg: str | None = None):
    """返回 (proc, frame_bytes, width, height)。"""
    from .media import find_ffmpeg, probe_media

    ff = ffmpeg or str(find_ffmpeg())
    info = probe_media(media)
    v = info.video
    if v is None or not v.width or not v.height:
        raise ValueError("读不到视频尺寸")
    height = max(2, int(round(width * v.height / v.width / 2) * 2))
    vf = f"fps={fps},scale={width}:{height}"
    cmd = [
        ff, "-v", "error", "-i", str(media),
        "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return proc, width * height * 3, width, height


def extract_tokens(
    media: Path,
    *,
    fps: float = 0.5,
    width: int = SAMPLE_WIDTH,
    min_conf: float = MIN_CONF,
    ffmpeg: str | None = None,
    cancel=None,
    progress=None,
) -> list[OcrToken]:
    """逐帧 OCR，同一段文字按时间合并。"""
    t0 = time.perf_counter()
    proc, frame_bytes, w, h = _frame_stream(media, fps=fps, width=width, ffmpeg=ffmpeg)
    engine = get_engine()
    tokens: list[OcrToken] = []
    idx = 0
    assert proc.stdout is not None
    try:
        while True:
            if cancel and cancel():
                break
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            idx += 1
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            try:
                result, _elapse = engine(frame)
            except Exception as exc:  # noqa: BLE001 - 单帧失败不该中断整片
                log.warning("OCR 第 %d 帧失败：%s", idx, exc)
                result = None
            ts = idx / fps
            for item in result or []:
                text, score = str(item[1]), float(item[2])
                if score < min_conf:
                    continue
                clean = _clean(text)
                if not (MIN_TOKEN_LEN <= len(clean) <= MAX_TOKEN_LEN):
                    continue
                if clean in STOPWORDS:
                    continue
                tokens.append(OcrToken(text=clean, start=ts, end=ts + 1.0 / fps, conf=score))
            if progress:
                progress(idx, len(tokens))
    finally:
        try:
            proc.kill()
        except OSError:
            pass
        proc.wait()

    merged = merge_tokens(tokens)
    log.info("OCR：%d 帧 → %d 条文字（%.1fs）", idx, len(merged), time.perf_counter() - t0)
    return merged


def merge_tokens(tokens: list[OcrToken], max_gap: float = 1.2) -> list[OcrToken]:
    """同一段文字连续出现时合成一条，时间取首尾。"""
    groups: dict[str, OcrToken] = {}
    out: list[OcrToken] = []
    for tok in sorted(tokens, key=lambda t: t.start):
        last = groups.get(tok.text)
        if last is not None and tok.start - last.end <= max_gap:
            last.end = tok.end
            last.conf = max(last.conf, tok.conf)
            continue
        if last is not None:
            out.append(last)
        groups[tok.text] = OcrToken(tok.text, tok.start, tok.end, tok.conf)
    out.extend(groups.values())
    out.sort(key=lambda t: t.start)
    return out


def known_forms(pack: DictPack | None) -> dict[str, str]:
    """词表里的「写法 → 正名」映射（名称 + 别名 + 错形）。"""
    mapping: dict[str, str] = {}
    if pack is None:
        return mapping
    for term in pack.terms:
        mapping[term.name] = term.name
        for alias in term.aliases:
            mapping.setdefault(alias, term.name)
        for bad in term.misspellings:
            mapping.setdefault(bad, term.name)
    return mapping


def apply_ocr_fixes(
    cues,
    tokens: list[OcrToken],
    pack: DictPack | None,
    *,
    time_pad: float = TIME_PAD,
    max_fixes: int = 200,
) -> int:
    """把「画面同音词」订正进字幕，返回改了几条。"""
    if not tokens or pack is None:
        return 0
    known = known_forms(pack)
    if not known:
        return 0
    fixed = 0
    for cue in cues:
        if fixed >= max_fixes:
            break
        window = [t for t in tokens if t.start <= cue.end + time_pad and t.end >= cue.start - time_pad]
        if not window:
            continue
        text = cue.text
        new_text = text
        for tok in window:
            word = tok.text
            if word in STOPWORDS or word in new_text:
                continue
            if word not in known:
                continue  # 画面词不在词表里就不收，避免 UI 噪声
            canonical = known[word]
            n = len(word)
            for i in range(0, len(new_text) - n + 1):
                chunk = new_text[i : i + n]
                if chunk == word:
                    break
                if len(chunk) != n or not all(_CJK.match(ch) for ch in chunk):
                    continue
                if pinyin_key(chunk) != pinyin_key(word):
                    continue
                if chunk in known:  # 原来是词表里的写法（正名或别名），别动
                    break
                new_text = new_text[:i] + canonical + new_text[i + n :]
                break
        if new_text != text:
            cue.text = new_text
            if "ocr_fix" not in cue.flags:
                cue.flags.append("ocr_fix")
            fixed += 1
    return fixed


def cache_path(cache_dir: Path, media: Path) -> Path:
    stem = Path(media).stem
    return Path(cache_dir) / "ocr" / f"{stem}.ocr.json"


def load_cache(path: Path) -> list[OcrToken] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, list):
        return None
    out = []
    for item in data:
        try:
            out.append(OcrToken(text=item["text"], start=float(item["start"]),
                                end=float(item["end"]), conf=float(item.get("conf", 1.0))))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def save_cache(path: Path, tokens: list[OcrToken]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps([t.to_dict() for t in tokens], ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
