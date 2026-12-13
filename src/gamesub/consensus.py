"""双模型交叉校验（v2.18 / F4.10）。

同一段音频用两个模型各识别一次，按时间重叠把结果配对：
文本差得多的行标 `model_diff`、只在一侧出现的行标 `model_missing`。
标记只用于提示人工优先看，不自动改文本 —— 两个模型谁对谁错，机器判断不了。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Sequence

from .subtitles import Cue, display_len

# 重叠占较短那条的比例，低于这个就不算「同一句」
MIN_OVERLAP = 0.30
# 两句文本相似度低于这个就算「断句/整句都不一样」，高于它且不同才算「字面分歧」
MIN_TEXT_SIM = 0.60
DEFAULT_SIMILARITY = 0.75


@dataclass
class Pair:
    """一条主结果与它配到的副结果（副结果可能为空）。"""

    primary: Cue
    secondary: Cue | None
    overlap: float = 0.0
    similarity: float = 0.0

    @property
    def text(self) -> str:
        return self.secondary.text if self.secondary is not None else ""

    @property
    def disagree(self) -> bool:
        if self.secondary is None:
            return True
        return normalize_compare(self.primary.text) != normalize_compare(self.secondary.text)


@dataclass
class ConsensusStats:
    total: int = 0
    matched: int = 0
    missing: int = 0
    differing: int = 0
    segmented: int = 0
    examples: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        if not self.total:
            return "双模型校验：没有可比较的字幕"
        return (
            f"双模型校验 {self.total} 条：一致 {self.matched - self.differing - self.segmented} 条，"
            f"字面分歧 {self.differing} 条，断句不同 {self.segmented} 条，"
            f"另一模型没有 {self.missing} 条"
        )

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "matched": self.matched,
            "missing": self.missing,
            "differing": self.differing,
            "segmented": self.segmented,
            "examples": list(self.examples),
        }


def normalize_compare(text: str) -> str:
    """只留汉字与字母数字：标点、空格不同不算分歧。"""
    return "".join(ch for ch in (text or "") if ch.isalnum())


def text_similarity(a: str, b: str) -> float:
    """两行字幕的相似度；空行与空行算一致，一空一有算 0。"""
    a, b = normalize_compare(a), normalize_compare(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _overlap_ratio(a: Cue, b: Cue) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    shorter = min(a.duration, b.duration)
    if shorter <= 0:
        return 0.0
    return inter / shorter


def match_cues(
    primary: Sequence[Cue],
    secondary: Sequence[Cue],
    *,
    min_overlap: float = MIN_OVERLAP,
) -> list[Pair]:
    """按时间重叠给每条主结果配一条副结果（一对一，副结果用过就不再用）。"""
    pairs: list[Pair] = []
    used: set[int] = set()
    for cue in primary:
        best: tuple[float, int] | None = None
        for j, other in enumerate(secondary):
            if j in used:
                continue
            ratio = _overlap_ratio(cue, other)
            if ratio < min_overlap:
                continue
            if best is None or ratio > best[0]:
                best = (ratio, j)
        if best is None:
            pairs.append(Pair(primary=cue, secondary=None))
            continue
        ratio, j = best
        used.add(j)
        other = secondary[j]
        pairs.append(
            Pair(
                primary=cue,
                secondary=other,
                overlap=ratio,
                similarity=text_similarity(cue.text, other.text),
            )
        )
    return pairs


def flag_disagreements(
    primary: Sequence[Cue],
    secondary: Sequence[Cue],
    *,
    stats: ConsensusStats | None = None,
    max_examples: int = 8,
) -> ConsensusStats:
    """给主结果打标记：`model_diff`（字面分歧）/ `model_seg`（断句不同）/ `model_missing`。

    判据分两档：
    - 去标点后不一样，但相似度 ≥ MIN_TEXT_SIM → 同一句、个别字不同，标 `model_diff`（最值得看）；
    - 相似度更低 → 两边断句或整句都不一致，标 `model_seg`（多半是切分差异，参考价值低）。
    不用「相似度阈值」直接判分歧：中文一行十几个字里错一个同音字，相似度仍有 0.95。
    """
    st = stats or ConsensusStats()
    st.total = len(primary)
    for pair in match_cues(primary, secondary):
        cue = pair.primary
        if pair.secondary is None:
            st.missing += 1
            if "model_missing" not in cue.flags:
                cue.flags.append("model_missing")
            if len(st.examples) < max_examples:
                st.examples.append((cue.text, ""))
            continue
        st.matched += 1
        if not pair.disagree:
            continue
        sim = text_similarity(cue.text, pair.secondary.text)
        if sim >= MIN_TEXT_SIM:
            st.differing += 1
            if "model_diff" not in cue.flags:
                cue.flags.append("model_diff")
        else:
            st.segmented += 1
            if "model_seg" not in cue.flags:
                cue.flags.append("model_seg")
        cue.alt_text = pair.secondary.text
        if len(st.examples) < max_examples:
            st.examples.append((cue.text, pair.secondary.text))
    return st


def compare_texts(primary: Sequence[Cue], secondary: Sequence[Cue]) -> ConsensusStats:
    """只统计不标记，给命令行工具用。"""
    st = ConsensusStats(total=len(primary))
    for pair in match_cues(primary, secondary):
        if pair.secondary is None:
            st.missing += 1
        else:
            st.matched += 1
            if pair.disagree:
                sim = text_similarity(pair.primary.text, pair.secondary.text)
                if sim >= MIN_TEXT_SIM:
                    st.differing += 1
                else:
                    st.segmented += 1
                if len(st.examples) < 8:
                    st.examples.append((pair.primary.text, pair.secondary.text))
    return st


def chars(text: str) -> int:
    return display_len(text)
