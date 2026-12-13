"""语音识别封装（P2a）：设备/精度选择、模型加载、预热与逐段进度。

要点：
- 音频一律由 `media.decode_audio()` 解成 numpy 数组再喂进来，不传文件路径
  （faster-whisper 1.1.1 与 av 19 的 `metadata_errors` 参数不兼容）。
- CUDA 的 DLL 目录必须在建 `WhisperModel` 之前挂好，见 `cuda_env`。
- RTX 50 系（sm_120）第一次推理会做 PTX 编译，单进程一次约 40 秒，所以要预热。
"""
from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

ProgressCb = Callable[[float, float], None]
CancelCb = Callable[[], bool]

logger = logging.getLogger(__name__)

CUDA_PREFERRED = "int8_float16"
CPU_PREFERRED = "int8"

# 设备与精度的组合限制（ctranslate2 支持的子集）
_CUDA_TYPES = {"float16", "int8_float16", "float32", "int8", "bfloat16"}
_CPU_TYPES = {"int8", "int8_float32", "float32"}


class AsrError(RuntimeError):
    """识别失败（模型缺失、设备不可用等）。"""


class AsrCancelled(RuntimeError):
    """用户取消。"""


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float = 0.0


@dataclass
class Segment:
    index: int
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "words": [
                {"start": round(w.start, 3), "end": round(w.end, 3),
                 "text": w.text, "prob": round(w.probability, 4)}
                for w in self.words
            ],
            "avg_logprob": round(self.avg_logprob, 4),
            "no_speech_prob": round(self.no_speech_prob, 4),
        }


@dataclass
class AsrResult:
    segments: list[Segment]
    language: str
    duration: float
    device: str
    compute_type: str
    elapsed: float
    prompt_dropped: bool = False

    @property
    def realtime_factor(self) -> float:
        return self.duration / self.elapsed if self.elapsed > 0 else 0.0


def list_cuda_devices() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def supported_compute_types(device: str) -> set[str]:
    try:
        import ctranslate2

        return set(ctranslate2.get_supported_compute_types(device))
    except Exception:
        return set()


def resolve_device(prefer: str = "auto") -> str:
    """auto 时能用 CUDA 就用 CUDA，否则 CPU。"""
    if prefer == "cpu":
        return "cpu"
    if prefer == "cuda":
        return "cuda"
    return "cuda" if list_cuda_devices() > 0 else "cpu"


def resolve_compute_type(device: str, requested: str | None = None) -> str:
    """按设备挑精度；请求的精度不支持时回落到该设备的默认值。"""
    allowed = _CUDA_TYPES if device == "cuda" else _CPU_TYPES
    available = supported_compute_types(device)
    pool = allowed & available if available else allowed
    if requested and requested in pool:
        return requested
    default = CUDA_PREFERRED if device == "cuda" else CPU_PREFERRED
    if default in pool:
        return default
    return sorted(pool)[0] if pool else default


def supports_hotwords() -> bool:
    """F3.5：运行时探测 transcribe 是否支持 hotwords 参数。"""
    try:
        from faster_whisper import WhisperModel

        return "hotwords" in inspect.signature(WhisperModel.transcribe).parameters
    except Exception:
        return False


class AsrEngine:
    """一次加载、可反复调用的识别器。"""

    def __init__(
        self,
        model_dir: Path | str,
        device: str = "auto",
        compute_type: str | None = None,
        cpu_threads: int = 0,
        num_workers: int = 1,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.requested_device = device
        self.requested_compute = compute_type
        self.cpu_threads = cpu_threads
        self.num_workers = num_workers
        self.device = ""
        self.compute_type = ""
        self._model = None

    # -- 加载 ---------------------------------------------------------
    def load(self) -> None:
        if self._model is not None:
            return
        if not self.model_dir.is_dir():
            raise AsrError(f"模型目录不存在：{self.model_dir}")

        from .cuda_env import prepare_cuda_dlls

        self.device = resolve_device(self.requested_device)
        if self.device == "cuda":
            prepare_cuda_dlls()
        self.compute_type = resolve_compute_type(self.device, self.requested_compute)

        from faster_whisper import WhisperModel

        try:
            self._model = WhisperModel(
                str(self.model_dir),
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                num_workers=self.num_workers,
            )
        except Exception as exc:
            # 显卡驱动/显存不够时静默降级到 CPU，界面负责提示
            if self.device == "cuda":
                self.device = "cpu"
                self.compute_type = resolve_compute_type("cpu", None)
                self._model = WhisperModel(
                    str(self.model_dir),
                    device="cpu",
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                    num_workers=self.num_workers,
                )
            else:
                raise AsrError(f"加载模型失败：{exc}") from exc

    def unload(self) -> None:
        self._model = None

    def warmup(self) -> float:
        """跑一次 1 秒静音，把 sm_120 的 PTX 编译成本前置；返回耗时。"""
        import numpy as np

        self.load()
        started = time.perf_counter()
        segments, _info = self._model.transcribe(
            np.zeros(16000, dtype=np.float32),
            language="zh",
            vad_filter=False,
            beam_size=1,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        for _ in segments:  # 生成器必须消费完才会真正推理
            pass
        return time.perf_counter() - started

    # -- 识别 ---------------------------------------------------------
    def transcribe(
        self,
        audio,
        language: str = "zh",
        vad_filter: bool = True,
        beam_size: int = 1,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
        word_timestamps: bool = True,
        progress: ProgressCb | None = None,
        cancel: CancelCb | None = None,
        temperature: float | None = None,
        _retried: bool = False,
    ) -> AsrResult:
        self.load()
        assert self._model is not None

        kwargs = {
            "language": language,
            "vad_filter": vad_filter,
            "beam_size": beam_size,
            "word_timestamps": word_timestamps,
            "condition_on_previous_text": False,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        if hotwords and supports_hotwords():
            kwargs["hotwords"] = hotwords
        if temperature is not None:
            # 传 float 时 faster-whisper 不走温度回退，输出可复现。
            kwargs["temperature"] = temperature

        started = time.perf_counter()
        raw_segments, info = self._model.transcribe(audio, **kwargs)
        total = float(getattr(info, "duration", 0.0) or 0.0)

        out: list[Segment] = []
        for index, seg in enumerate(raw_segments):
            if cancel is not None and cancel():
                raise AsrCancelled("用户取消识别")
            words = [
                Word(start=float(w.start), end=float(w.end),
                     text=str(w.word), probability=float(getattr(w, "probability", 0.0)))
                for w in (getattr(seg, "words", None) or [])
            ]
            out.append(
                Segment(
                    index=index,
                    start=float(seg.start),
                    end=float(seg.end),
                    text=str(seg.text).strip(),
                    words=words,
                    avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                    no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                    compression_ratio=float(getattr(seg, "compression_ratio", 0.0) or 0.0),
                )
            )
            if progress is not None:
                progress(min(float(seg.end), total or float(seg.end)), total)

        reason = degenerate_reason(out, total)
        if reason and not _retried:
            # 两类退化都会遇到：中文 initial_prompt 把解码带进重复循环（高噪声样本），
            # 以及纯音频上的长串「呵呵呵」幻觉。重试一次换个解码姿态，
            # 然后按「坏字符数」挑更干净的那个，避免整段垃圾。
            logger.warning("识别结果疑似退化（%s），换姿态重跑一次", reason)
            retry = self.transcribe(
                audio,
                language=language,
                vad_filter=vad_filter,
                beam_size=max(beam_size, 5),
                initial_prompt=None,
                hotwords=None,
                word_timestamps=word_timestamps,
                progress=progress,
                cancel=cancel,
                _retried=True,
            )
            if degenerate_score(retry.segments) <= degenerate_score(out):
                retry.prompt_dropped = bool(initial_prompt)
                return retry

        return AsrResult(
            segments=out,
            language=str(getattr(info, "language", language)),
            duration=total,
            device=self.device,
            compute_type=self.compute_type,
            elapsed=time.perf_counter() - started,
        )


def degenerate_reason(segments: Sequence[Segment], duration: float = 0.0) -> str | None:
    """识别结果是否像「退化」（重复、乱码、时间戳崩坏）。返回原因或 None。

    只在有 initial_prompt 时用，用来决定要不要丢 prompt 重跑。
    """
    texts = [s.text.strip() for s in segments if s.text.strip()]
    if not texts:
        return None
    joined = "".join(texts)

    good = sum(1 for ch in joined if _is_ok_char(ch))
    if len(joined) >= 20 and good / len(joined) < 0.75:
        return f"乱码字符占比 {1 - good / len(joined):.0%}"

    run = best = 1
    for prev, cur in zip(joined, joined[1:]):
        run = run + 1 if cur == prev else 1
        best = max(best, run)
    if best >= 4:
        return f"连续重复字符 {best} 个"

    if duration >= 2 and len(joined) / duration > 12:
        return f"语速 {len(joined) / duration:.0f} 字/秒"

    words = [w for s in segments for w in s.words]
    if len(words) >= 10:
        zeros = sum(1 for w in words if w.end - w.start <= 0.001)
        if zeros / len(words) > 0.2:
            return f"零时长词 {zeros}/{len(words)}"

    high_cr = sum(1 for s in segments if s.compression_ratio > 2.4)
    if len(segments) >= 3 and high_cr / len(segments) > 0.5:
        return f"压缩比偏高 {high_cr}/{len(segments)} 段"
    return None


def degenerate_score(segments: Sequence[Segment]) -> int:
    """越小越干净：乱码字符 + 连续重复的累计罚分，用来在两次解码里挑一个。"""
    joined = "".join(s.text.strip() for s in segments if s.text.strip())
    score = sum(1 for ch in joined if not _is_ok_char(ch))
    run = best = 1
    for prev, cur in zip(joined, joined[1:]):
        run = run + 1 if cur == prev else 1
        best = max(best, run)
    if best >= 4:
        score += (best - 3) * 3
    return score


def _is_ok_char(ch: str) -> bool:
    """只有中日韩汉字、ASCII 字母数字和常用标点算「正常字符」。

    西里尔/希腊字母等混进来的片段（如 `巴л嶺`）视为乱码。
    """
    if "\u4e00" <= ch <= "\u9fff":
        return True
    if ch.isascii() and ch.isalnum():
        return True
    return ch in " ，。！？、；：“”‘’（）《》…—·,.!?;:'\"()[]-~ \t"


def iter_texts(segments: Iterable[Segment]) -> Iterable[str]:
    for seg in segments:
        yield seg.text

