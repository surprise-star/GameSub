"""字幕行生成（P2b）：简繁归一、按词断句、置信分。

要点：
- 单行 ≤20 个中文字符、CPS ≤9、单条显示时长 ≥1 秒，按词时间戳切，
  优先在标点或静音处断开。
- 断句后、打分前用 zhconv 的 `zh-hans` 归一（只转字形）。
- F5.1 `score = w1 × exp(avg_logprob) + w2 × (命中术语 ? 1.0 : 0.5)`。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from .asr import Segment, Word

MAX_CHARS = 20
MAX_CPS = 9.0
MIN_DURATION = 1.0
# 词与词之间超过这个间隔，就当作静音断开（见 _split_on_gaps）
MAX_WORD_GAP = 1.5
# 单条字幕超过这个时长，说明时间戳异常，要裁短（见 _clamp_long_cues）
MAX_CUE_DURATION = 7.5
# 相邻两条之间至少留出的空隙（老流程的 0.06 秒），避免两条字幕首尾相接像一整句
MIN_CUE_GAP = 0.06

# 句读：优先在这里断
BREAK_PUNCT = "，。！？；：、,.!?;:…—"
# 统计长度时不计的字符（空白与标点不算"字"）
_IGNORED = set(" \t\r\n" + BREAK_PUNCT + "\"'“”‘’（）()《》〈〉【】[]…")

TermHit = Callable[[str], bool]


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str
    source_index: int = -1
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    score: float = 0.0
    term_hit: bool = False
    # F5.1 双分：AI 语义分（未启用 AI 时为 1.0，不影响送审判定）
    ai_score: float = 1.0
    # 组成这一行的词（AI 重切要靠词序号回填时间，F5.13）
    words: list[Word] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    # 这一条自己的位置偏移（1080p 像素，正方向：右 / 下），样式的全局偏移另算
    pos_x: int = 0
    pos_y: int = 0
    # 双模型交叉校验时，另一个模型对这句的写法（F4.10；只在有分歧时填）
    alt_text: str = ""
    # AI 判的「可疑度」0~1（0 = 这句没问题，1 = 基本确定有错）；没送检时为 None。
    # 和 score 是两回事：score 只说「音听清了」，ai_suspect 才说「字讲得通吗」。
    ai_suspect: float | None = None

    @property
    def review_score(self) -> float:
        """送审看双分里较低的那个（F5.1）。"""
        return min(self.score, self.ai_score)

    @property
    def display_score(self) -> float:
        """界面上展示的分数：AI 判过就用「1 − 可疑度」，没判过退回声学分。"""
        if self.ai_suspect is not None:
            return max(0.0, min(1.0, 1.0 - self.ai_suspect))
        return self.score

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def cps(self) -> float:
        return display_len(self.text) / self.duration if self.duration > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "source_index": self.source_index,
            "avg_logprob": round(self.avg_logprob, 4),
            "no_speech_prob": round(self.no_speech_prob, 4),
            "score": round(self.score, 4),
            "term_hit": self.term_hit,
            "flags": list(self.flags),
            "pos_x": self.pos_x,
            "pos_y": self.pos_y,
            "alt_text": self.alt_text,
            "ai_suspect": self.ai_suspect,
        }


def display_len(text: str) -> int:
    """显示宽度意义上的字数：中文按 1，去掉标点与空白。"""
    return sum(1 for ch in text if ch not in _IGNORED)


def collapse_repeats(text: str, min_run: int = 4, keep: int = 2) -> str:
    """把连续重复 ≥min_run 的字符折成 keep 个（「呵呵呵呵呵呵」→「呵呵」）。"""
    if not text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        j = i
        while j < n and text[j] == ch:
            j += 1
        length = j - i
        out.append(ch * (keep if length >= min_run else length))
        i = j
    return "".join(out)


def normalize_text(text: str, zh_convert: bool = True) -> str:
    """繁体转简体（只转字形，不改用词）。"""
    if not zh_convert or not text:
        return text
    try:
        import zhconv

        return zhconv.convert(text, "zh-hans")
    except Exception:  # 归一失败不能拖垮整条流水线
        return text


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _ends_with_break(text: str) -> bool:
    stripped = text.rstrip()
    return bool(stripped) and stripped[-1] in BREAK_PUNCT


def _pseudo_words(seg: Segment, max_chars: int) -> list[Word]:
    """没有词时间戳时，按字数把整段均分，保证还能按长度切。"""
    text = seg.text
    if not text:
        return []
    pieces: list[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if len(buf) >= max_chars:
            pieces.append(buf)
            buf = ""
    if buf:
        pieces.append(buf)
    span = max(seg.end - seg.start, 0.001)
    per = span / len(pieces)
    return [
        Word(start=seg.start + i * per, end=seg.start + (i + 1) * per, text=piece, probability=0.0)
        for i, piece in enumerate(pieces)
    ]


def _join(words: Sequence[Word]) -> str:
    return _clean("".join(w.text for w in words))


def _split_words(
    words: Sequence[Word],
    max_chars: int,
    max_cps: float,
    out: list[Word],
    depth: int = 0,
) -> None:
    """把一组词切成满足长度/CPS 的小组，结果追加到 out 的分组里。"""
    if not words:
        return
    text = _join(words)
    start, end = words[0].start, words[-1].end
    duration = max(end - start, 0.001)
    too_long = display_len(text) > max_chars
    too_fast = display_len(text) / duration > max_cps
    if (too_long or too_fast) and len(words) > 1 and depth < 8:
        middle = len(words) // 2
        _split_words(words[:middle], max_chars, max_cps, out, depth + 1)
        _split_words(words[middle:], max_chars, max_cps, out, depth + 1)
        return
    out.append(words)


def _split_on_gaps(words: Sequence[Word], max_gap: float) -> list[list[Word]]:
    """词与词之间空太久，说明中间是静音，各成一条，不要串成 40 秒的长条。

    实测 faster-whisper 偶尔会把两个词的时间戳放到相隔 40 秒
    （实测样本里出现过一句话中间隔了 40 秒静音、被串成一条 41 秒字幕），
    整段长度就成了 41 秒，直接落成一条 41 秒的字幕。
    """
    chunks: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        if current and word.start - current[-1].end > max_gap:
            chunks.append(current)
            current = []
        current.append(word)
    if current:
        chunks.append(current)
    return chunks


def split_segment(
    seg: Segment,
    max_chars: int = MAX_CHARS,
    max_cps: float = MAX_CPS,
    max_gap: float = MAX_WORD_GAP,
) -> list[list[Word]]:
    """把一个 ASR 段按词切成若干组（每组 = 一条字幕）。"""
    words = list(seg.words) or _pseudo_words(seg, max_chars)
    if not words:
        return []

    refined: list[list[Word]] = []
    for chunk in _split_on_gaps(words, max_gap):
        groups: list[list[Word]] = []
        buffer: list[Word] = []
        for word in chunk:
            candidate = buffer + [word]
            candidate_text = _join(candidate)
            if buffer and display_len(candidate_text) > max_chars:
                groups.append(buffer)
                buffer = [word]
                continue
            buffer.append(word)
            # 标点处断开：但太短的先攒着，避免出现"嗯。"这种一行
            if _ends_with_break(word.text) and display_len(_join(buffer)) >= max(6, max_chars // 3):
                groups.append(buffer)
                buffer = []
        if buffer:
            groups.append(buffer)

        for group in groups:
            _split_words(group, max_chars, max_cps, refined)
    return refined


def _enforce_min_duration(cues: list[Cue], min_duration: float) -> None:
    """F2.3：每条至少显示 1 秒；不够就顺延到下一行之前，仍不够则标记。"""
    for i, cue in enumerate(cues):
        if cue.duration >= min_duration:
            continue
        limit = cues[i + 1].start if i + 1 < len(cues) else math.inf
        target = min(cue.start + min_duration, limit)
        if target > cue.end:
            cue.end = target
        if cue.end - cue.start < min_duration - 1e-6:
            cue.flags.append("too_short")


def _group_logprob(words: Sequence[Word], fallback: float) -> float:
    """按词概率算这一行的声学对数似然（几何平均）。

    为什么不用 Segment.avg_logprob：faster-whisper 在 `word_timestamps=True`
    时按 30 秒窗口重切段，**同一个窗口里所有段共用同一个 avg_logprob**
    （`transcribe.py:1320`），直接拿它打分会让整片字幕分数完全一样、失去排序意义。
    词的 probability 是逐 token 的真实概率，按行取几何平均更接近"这一行有多可信"。
    """
    probs = [w.probability for w in words if w.probability > 0.0]
    if not probs:
        return fallback
    return sum(math.log(min(p, 1.0)) for p in probs) / len(probs)


def score_cue(cue: Cue, w1: float = 0.8, w2: float = 0.2, term_hit: bool = False) -> float:
    """F5.1 置信分：w1×exp(avg_logprob) + w2×(命中术语 ? 1 : 0.5)。"""
    acoustic = math.exp(min(0.0, cue.avg_logprob))
    lexical = 1.0 if term_hit else 0.5
    score = w1 * acoustic + w2 * lexical
    return max(0.0, min(1.0, score))


def _clamp_long_cues(cues: list[Cue], max_duration: float, min_duration: float) -> None:
    """时间戳异常造成的超长条：按字数裁到一个合理时长并打标记。

    一秒最多念 9 个字（MAX_CPS），4 个字正常不到半秒。
    出现「4 个字占 41 秒」这种，是 ASR 时间戳坏了，不裁就会一直压在画面上。
    """
    for i, cue in enumerate(cues):
        if cue.duration <= max_duration:
            continue
        limit = cues[i + 1].start if i + 1 < len(cues) else math.inf
        allowed = max(min_duration, min(max_duration, display_len(cue.text) / 2.0))
        cue.end = max(cue.start + min_duration, min(cue.start + allowed, limit))
        cue.flags.append("timing_trimmed")


def _enforce_min_gap(cues: list[Cue], gap: float = MIN_CUE_GAP, min_duration: float = 0.3) -> None:
    """相邻两条之间留出 gap；宁可把上一条截短，也不让两条粘成一句。

    只在截短后仍不短于 min_duration 时才动手，太短的条保持原样，
    免得为了 0.06 秒把一句正常台词压没。
    """
    for i in range(len(cues) - 1):
        cur, nxt = cues[i], cues[i + 1]
        overlap = gap - (nxt.start - cur.end)
        if overlap <= 1e-6:
            continue
        new_end = cur.end - overlap
        if new_end - cur.start < min_duration:
            continue
        cur.end = new_end


def build_cues(
    segments: Iterable[Segment],
    zh_convert: bool = True,
    max_chars: int = MAX_CHARS,
    max_cps: float = MAX_CPS,
    min_duration: float = MIN_DURATION,
    w1: float = 0.8,
    w2: float = 0.2,
    term_hit: TermHit | None = None,
) -> list[Cue]:
    """ASR 段 → 字幕行：归一 → 断句 → 时长修正 → 打分。"""
    cues: list[Cue] = []
    for seg in segments:
        text = normalize_text(seg.text, zh_convert)
        words = [
            Word(start=w.start,
                 end=w.end if w.end > w.start else w.start + 0.04,
                 text=normalize_text(w.text, zh_convert), probability=w.probability)
            for w in seg.words
        ]
        normalized = Segment(
            index=seg.index,
            start=seg.start,
            end=seg.end,
            text=text,
            words=words,
            avg_logprob=seg.avg_logprob,
            no_speech_prob=seg.no_speech_prob,
            compression_ratio=seg.compression_ratio,
        )
        for group in split_segment(normalized, max_chars=max_chars, max_cps=max_cps):
            cue_text = _join(group)
            if not cue_text:
                continue
            cues.append(
                Cue(
                    index=len(cues),
                    start=group[0].start,
                    end=group[-1].end,
                    text=cue_text,
                    source_index=seg.index,
                    avg_logprob=_group_logprob(group, seg.avg_logprob),
                    no_speech_prob=seg.no_speech_prob,
                    words=list(group),
                )
            )

    _enforce_min_duration(cues, min_duration)
    _clamp_long_cues(cues, MAX_CUE_DURATION, min_duration)
    _enforce_min_gap(cues, MIN_CUE_GAP, min(0.3, min_duration))

    # 长串重复（「呵呵呵呵…」几百字）是解码掉进循环的典型症状，
    # 折叠成两个字符；折完没内容就把这条丢掉。它会同时污染字数与 CER。
    kept: list[Cue] = []
    for cue in cues:
        collapsed = collapse_repeats(cue.text)
        if collapsed != cue.text:
            cue.text = collapsed
            if "repeat_collapsed" not in cue.flags:
                cue.flags.append("repeat_collapsed")
            if display_len(collapsed) < 2:
                continue
        kept.append(cue)
    cues = kept
    for i, cue in enumerate(cues):
        cue.index = i

    for cue in cues:
        hit = bool(term_hit(cue.text)) if term_hit else False
        cue.term_hit = hit
        cue.score = score_cue(cue, w1=w1, w2=w2, term_hit=hit)
        if cue.text and display_len(cue.text) > max_chars:
            cue.flags.append("too_long")
        if cue.duration > 0 and cue.cps > max_cps + 1e-6:
            cue.flags.append("cps_high")
    return cues


def trim_boundary_duplicates(cues: Sequence[Cue], *, max_gap: float = 0.6) -> int:
    """相邻两条首尾重复一个字时，去掉上一条末尾那个字。

    识别常把下一句开头的「我」粘到上一句结尾（实拍：「我告老师去了我」+「我说实话…」），
    这里只在两条紧挨着（间隔 ≤ max_gap）且上一条 ≥3 个字时才动手，避免误删。
    """

    trimmed = 0
    for prev, nxt in zip(cues, cues[1:]):
        if not prev.text or not nxt.text:
            continue
        if nxt.start - prev.end > max_gap:
            continue
        if prev.text[-1] != nxt.text[0]:
            continue
        if display_len(prev.text) < 3:
            continue
        prev.text = prev.text[:-1].rstrip()
        if "boundary_trim" not in prev.flags:
            prev.flags.append("boundary_trim")
        trimmed += 1
    return trimmed


NOISE_MIN_NO_SPEECH = 0.80
NOISE_LOW_SCORE = 0.30
NOISE_SINGLE_CHAR_SCORE = 0.35
NOISE_SHORT_DURATION = 1.0
NOISE_LOUD_RATIO = 2.2
NOISE_LOUD_MAX_DURATION = 2.0


def _has_words(text: str) -> bool:
    """有没有至少一个汉字/字母/数字（纯标点或纯空白算没有内容）。"""
    return any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in text)


def _repeat_char(text: str) -> bool:
    """「门门门门」「啊啊啊啊」这类同字连跑（连续 ≥3 个相同的字）。

    只认连续重复：「不是不是不是」是正常台词，不能当噪声。
    """
    core = "".join(ch for ch in text if not ch.isspace())
    if not core or display_len(core) > 8:
        return False
    run = 1
    for prev, cur in zip(core, core[1:]):
        run = run + 1 if cur == prev else 1
        if run >= 3:
            return True
    return False


def cue_rms(audio, start: float, end: float, sample_rate: int = 16000) -> float:
    """算一条字幕时间窗内的音频均方根（用来找「突然大吼」）。"""
    if audio is None:
        return 0.0
    a = max(0, int(start * sample_rate))
    b = max(a, int(end * sample_rate))
    chunk = audio[a:b]
    if len(chunk) == 0:
        return 0.0
    total = 0.0
    for v in chunk:
        total += float(v) * float(v)
    return math.sqrt(total / len(chunk))


def noise_reason(
    cue: Cue,
    *,
    rms: float | None = None,
    median_rms: float | None = None,
) -> str | None:
    """判断一条字幕是不是「含糊/乱叫」，返回原因；正常返回 None。

    注意：whisper 的 ``no_speech_prob`` 在带 BGM/枪声的游戏素材上很不靠谱
    （实测 106 条里 34 条正常台词也被判成高无语音概率），所以它只做**辅助**，
    必须和低分/极短同时成立才算噪声。
    """
    text = (cue.text or "").strip()
    if not _has_words(text):
        return "没有有效文字"
    if _repeat_char(text):
        return "单字重复"

    # 节目效果的大吼：明显比全片中位数响，而且句子很短或本身没把握
    if (
        rms is not None
        and median_rms
        and rms >= median_rms * NOISE_LOUD_RATIO
        and cue.duration <= NOISE_LOUD_MAX_DURATION
        and (display_len(text) <= 5 or cue.review_score < 0.5)
    ):
        return "音量突增的短句"

    # 只剩一个字的低分条（实测样本里：「回」score 0.14），基本都是口气声/噪音
    if display_len(text) <= 1 and cue.review_score < NOISE_SINGLE_CHAR_SCORE:
        return "单字低分"

    # 没把握 + 极短 + 无语音概率高，三条同时成立才丢（保守）
    if (
        cue.review_score < NOISE_LOW_SCORE
        and cue.duration < NOISE_SHORT_DURATION
        and (cue.no_speech_prob or 0.0) >= NOISE_MIN_NO_SPEECH
    ):
        return "低分过短且无语音概率高"
    return None


def filter_noise_cues(
    cues: Sequence[Cue],
    *,
    audio=None,
    sample_rate: int = 16000,
    stats: dict[str, int] | None = None,
) -> tuple[list[Cue], list[Cue]]:
    """把「含糊/乱叫」的条目挑出来（F2.9）。

    返回 (保留, 被过滤)。只删有把握的：纯标点、单字连跑、无语音概率高、低分且过短、
    以及音量明显高于中位数且很短的句子。默认由界面开关控制，关掉就原样返回。
    """
    if not cues:
        return [], []

    rms_list: list[float] = []
    if audio is not None:
        for cue in cues:
            rms_list.append(cue_rms(audio, cue.start, cue.end, sample_rate))
        ordered = sorted(x for x in rms_list if x > 0)
        median = ordered[len(ordered) // 2] if ordered else 0.0
    else:
        median = 0.0

    kept: list[Cue] = []
    dropped: list[Cue] = []
    for i, cue in enumerate(cues):
        rms = rms_list[i] if rms_list else None
        reason = noise_reason(cue, rms=rms, median_rms=median or None)
        if reason is None:
            kept.append(cue)
            continue
        cue.flags.append("noise")
        dropped.append(cue)
        if stats is not None:
            stats[reason] = stats.get(reason, 0) + 1
    return kept, dropped


def cues_to_srt(cues: Sequence[Cue]) -> str:
    """最小可用 SRT 输出（P5 起导出走 export.py，这里只用于自检）。"""

    def stamp(t: float) -> str:
        ms = int(round(max(0.0, t) * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    blocks = []
    for i, cue in enumerate(cues, start=1):
        blocks.append(f"{i}\n{stamp(cue.start)} --> {stamp(cue.end)}\n{cue.text}\n")
    return "\n".join(blocks)
