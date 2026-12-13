"""P4：AI 重切、语义分与错别字校对（F5.13 / F4.2–F4.6）。

分工（13.14）：本地粗切保证时间可靠；AI 只看文本和词序号，决定
「哪几条该合成一句」「在第几个词之后断开」「这句像不像正常台词」。
AI 不给秒数，时间一律由本地词时间戳回填。
"""
from __future__ import annotations

import difflib
import json
import logging
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .ai_client import AiClient, AiError, ChatResult, parse_json_reply
from .asr import Word
from .dictionary import DictPack, normalize_misspellings, term_hits
from .persona import Persona
from .subtitles import MAX_CHARS, MAX_CPS, Cue, display_len

log = logging.getLogger(__name__)

WINDOW_CHARS = 500
# 合并两条字幕前允许的最大停顿；超过就是两句，不并（v2.18 / F5.13）
MERGE_MAX_GAP = 0.30
SYSTEM_PROMPT = """你是字幕校对器。输入是一组带编号的语音识别结果，每条含：编号 i、文本 text、
起止时间、以及逐词时间戳 words:[{w,t0,t1}]（w 是词在整窗内的序号，不是时间）。
做四件事：
1) 合并：把明显被切碎的相邻几条合成一句（给要合并的编号列表）；合并后一条不要超过 20 个字。
2) 拆分：句子太长或断错位置时，用「第几个词之后断开」表示（word_index），不要给秒数。
3) 纠错：逐句判断「这句话读起来通不通」。同音/近音错字、少字多字、词序颠倒、口语被切碎，
   都要结合上下文和游戏黑话改成正常人会说的写法。例如：「技能冷确」→「技能冷却」、
   「他说的很有到底」→「他说的很有道理」、「上我求你了」→「算我求你了」、
   「我告老师去啦」→「我告老师去了」。拿不准就保留原样，不要臆造。
4) 打分：每句给 0~1 的 score，表示「这句话读起来像不像正常台词」；读不通但有把握改对的给高分，
   读不通又拿不准的给低分并放进 "uncertain"。
禁止：改语气、加没有的内容、翻译、调整术语（术语表内的词一个字都不能改）、给出时间。
编号一律用**输入里的原始编号**；如果几条要合并，整句文本只写在编号小的那条（i 取 i1），其余条不要给 text。
输出 JSON：
{"merge": [[i1,i2], ...],
 "split": [{"i": 编号, "word_index": n}, ...],
 "cues": [{"i": 编号, "text": "改后文本", "score": 0.0~1.0}, ...],
 "uncertain": [编号, ...]}"""

ProgressFn = Callable[[int, int], None]


@dataclass
class ProofStats:
    windows: int = 0
    requests: int = 0
    failed: int = 0
    merged: int = 0
    split: int = 0
    retexted: int = 0
    term_reverted: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    note: str = ""

    def summary(self) -> str:
        if self.failed and not self.requests:
            return f"AI 未生效（{self.note or '调用失败'}）"
        parts = [f"合并 {self.merged}", f"拆开 {self.split}", f"改字 {self.retexted}"]
        if self.term_reverted:
            parts.append(f"术语回退 {self.term_reverted}")
        if self.failed:
            parts.append(f"失败 {self.failed}")
        return "AI 校对：" + " / ".join(parts)


def cue_payload(cue: Cue, index: int) -> dict:
    return {
        "i": index,
        "text": cue.text,
        "start": round(cue.start, 2),
        "end": round(cue.end, 2),
        "words": [
            {"w": j, "t": w.text, "t0": round(w.start, 2), "t1": round(w.end, 2)}
            for j, w in enumerate(cue.words)
        ],
    }


def build_windows(cues: Sequence[Cue], max_chars: int = WINDOW_CHARS) -> list[list[int]]:
    """按字数把连续条目分成窗口，返回每窗的 cue 下标列表（F4.2：每请求 ≤500 字）。"""
    windows: list[list[int]] = []
    current: list[int] = []
    used = 0
    for i, cue in enumerate(cues):
        size = len(cue.text)
        if current and used + size > max_chars:
            windows.append(current)
            current, used = [], 0
        current.append(i)
        used += size
    if current:
        windows.append(current)
    return windows


def build_messages(
    window_cues: Sequence[Cue],
    pack: DictPack | None,
    persona: Persona | None = None,
) -> list[dict[str, str]]:
    system = SYSTEM_PROMPT
    terms = [t.display() for t in pack.verified_terms()] if pack else []
    if terms:
        system += "\n术语表（一个字都不能改）：" + "、".join(terms)
    if persona is not None:
        block = persona.prompt_block()
        if block:
            system += "\n\n" + block
    payload = [cue_payload(cue, i) for i, cue in enumerate(window_cues)]
    user = "需要校对的条目：\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _term_set(pack: DictPack | None) -> list[str]:
    if not pack:
        return []
    names: list[str] = []
    for term in pack.terms:
        names.append(term.name)
        names.extend(term.aliases)
    return [n for n in dict.fromkeys(names) if n]


def _protected_revert(old_text: str, new_text: str, pack: DictPack | None) -> bool:
    """F4.5：原文里出现过的术语，改后必须还在，否则算「AI 改坏」。"""
    for term in _term_set(pack):
        if term in old_text and term not in new_text:
            return True
    return False


def apply_misspellings(cues: Sequence[Cue], pack: DictPack | None) -> int:
    """F3.9：把词表里登记的同音/近音错形替换成正名（老张 → 示例词），返回改了几条。

    只认 ``Term.misspellings``（显式登记的错形），不动 ``aliases``（那是合法别名）。
    """
    if pack is None:
        return 0
    changed = 0
    for cue in cues:
        new_text = normalize_misspellings(cue.text, pack)
        if new_text != cue.text:
            cue.text = new_text
            changed += 1
    return changed


def _split_cue(cue: Cue, word_index: int) -> tuple[Cue, Cue] | None:
    """在第 word_index 个词之后断开，时间从词时间戳回填（AI 只给序号）。"""
    words = list(cue.words)
    if not words or word_index < 0 or word_index >= len(words) - 1:
        return None
    head_words, tail_words = words[: word_index + 1], words[word_index + 1 :]
    head_text = "".join(w.text for w in head_words)
    tail_text = "".join(w.text for w in tail_words)
    if not head_text or not tail_text:
        return None
    head = Cue(
        index=cue.index,
        start=cue.start,
        end=head_words[-1].end,
        text=head_text,
        source_index=cue.source_index,
        avg_logprob=cue.avg_logprob,
        no_speech_prob=cue.no_speech_prob,
        score=cue.score,
        term_hit=cue.term_hit,
        ai_score=cue.ai_score,
        words=head_words,
        flags=list(cue.flags) + ["ai_split"],
    )
    tail = Cue(
        index=cue.index,
        start=tail_words[0].start,
        end=cue.end,
        text=tail_text,
        source_index=cue.source_index,
        avg_logprob=cue.avg_logprob,
        no_speech_prob=cue.no_speech_prob,
        score=cue.score,
        term_hit=cue.term_hit,
        ai_score=cue.ai_score,
        words=tail_words,
        flags=list(cue.flags) + ["ai_split"],
    )
    return head, tail


def _merge_cues(group: Sequence[Cue]) -> Cue | None:
    text = "".join(c.text for c in group)
    if display_len(text) > MAX_CHARS:
        return None
    # 原片是一句一行的：两条之间只要停顿超过 0.3 秒，就说明是两句，不许并
    for prev, nxt in zip(group, group[1:]):
        if nxt.start - prev.end > MERGE_MAX_GAP:
            return None
    duration = group[-1].end - group[0].start
    if duration > 0 and display_len(text) / duration > MAX_CPS:
        return None
    words: list[Word] = [w for c in group for w in c.words]
    return Cue(
        index=group[0].index,
        start=group[0].start,
        end=group[-1].end,
        text=text,
        source_index=group[0].source_index,
        avg_logprob=min(c.avg_logprob for c in group),
        no_speech_prob=max(c.no_speech_prob for c in group),
        score=min(c.score for c in group),
        term_hit=any(c.term_hit for c in group),
        ai_score=min(c.ai_score for c in group),
        words=words,
        flags=sorted({f for c in group for f in c.flags} | {"ai_merge"}),
    )


@dataclass
class _Line:
    """一行最终字幕：来自哪几条、AI 给这一行写的整句文本与语义分。"""

    orig: int
    cues: list[Cue]
    split: bool = False
    text: str = ""
    score: float | None = None


def _split_many(cue: Cue, positions: Sequence[int]) -> list[Cue]:
    """按多个词序号连续切分（序号相对这条字幕自己的词表）。"""
    words = list(cue.words)
    cuts = sorted({int(p) for p in positions if 0 <= int(p) < len(words) - 1})
    if not words or not cuts:
        return [cue]
    bounds = [0] + [c + 1 for c in cuts] + [len(words)]
    pieces: list[Cue] = []
    for a, b in zip(bounds, bounds[1:]):
        chunk = words[a:b]
        text = "".join(w.text for w in chunk)
        if not chunk or not text:
            continue
        pieces.append(
            Cue(
                index=cue.index,
                start=chunk[0].start,
                end=chunk[-1].end,
                text=text,
                source_index=cue.source_index,
                avg_logprob=cue.avg_logprob,
                no_speech_prob=cue.no_speech_prob,
                score=cue.score,
                term_hit=cue.term_hit,
                ai_score=cue.ai_score,
                words=chunk,
                flags=list(cue.flags) + ["ai_split"],
            )
        )
    if len(pieces) < 2:
        return [cue]
    # 拆出来的碎片太短（<0.3 秒或只有 1 个字）就不拆，否则会留孤零零的单字条
    if any(p.end - p.start < 0.3 or display_len(p.text) < 2 for p in pieces):
        return [cue]
    pieces[0].start = cue.start
    pieces[-1].end = cue.end
    return pieces


def _as_unit(value) -> float | None:
    """把 AI 给的 0~1 分数收成 float；越界或非数字返回 None。"""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num < 0 or num > 1:
        return None
    return num


def _plausible_retext(old: str, new: str) -> bool:
    """防错位：AI 给的整行文本不该比原文长/短出一大截（多半是编号串了）。"""
    o, n = display_len(old), display_len(new)
    if o == 0 or n == 0:
        return False
    return abs(n - o) <= max(4, int(o * 0.6))


def _similar(a: str, b: str) -> float:
    """两句的相似度（0~1）：用来判断 AI 给的文本是不是这条自己的。"""
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _join_parts(parts: Sequence[str]) -> str:
    """把几段的文本接成一句，避免重复标点。"""
    out = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not out:
            out = part
        elif out[-1] in "，。？！、；：,?!;:":
            out += part
        else:
            out += "，" + part
    return out


def apply_window(
    window_cues: Sequence[Cue],
    data: dict,
    pack: DictPack | None,
    stats: ProofStats,
) -> list[Cue]:
    """把一窗 AI 结果落到字幕上。

    先把 AI 的 merge/split 解析成「行计划」（每行由哪些原始条组成），再按行落文本，
    避免「先改字再合并」导致的文本错位（AI 的编号是按输入原始编号给的）。
    所有改动都先做本地校验，不合格就保持粗切。
    """
    cues = list(window_cues)

    texts: dict[int, tuple[str, float | None]] = {}
    for item in data.get("cues", []) or []:
        try:
            i = int(item["i"])
        except (KeyError, TypeError, ValueError):
            continue
        text = str(item.get("text", "") or "").strip()
        score: float | None = None
        if "score" in item:
            try:
                score = max(0.0, min(1.0, float(item["score"])))
            except (TypeError, ValueError):
                score = None
        texts[i] = (text, score)

    splits: dict[int, list[int]] = {}
    for item in data.get("split", []) or []:
        try:
            splits.setdefault(int(item["i"]), []).append(int(item["word_index"]))
        except (KeyError, TypeError, ValueError):
            continue

    uncertain: set[int] = set()
    for item in data.get("uncertain", []) or []:
        try:
            uncertain.add(int(item))
        except (TypeError, ValueError):
            continue

    def mark_uncertain(cue: Cue, orig: int) -> None:
        """AI 自己说这条拿不准 → 打标记，交给人工优先看。"""
        if orig in uncertain and "ai_uncertain" not in cue.flags:
            cue.flags.append("ai_uncertain")

    # 1) 建行：先按原始编号拆
    lines: list[_Line] = []
    for i, cue in enumerate(cues):
        pieces = _split_many(cue, splits.get(i, []))
        is_split = len(pieces) > 1
        if is_split:
            stats.split += len(pieces) - 1
        text, score = texts.get(i, ("", None))
        for j, piece in enumerate(pieces):
            lines.append(
                _Line(
                    orig=i,
                    cues=[piece],
                    split=is_split,
                    text=text if (j == 0 and not is_split) else "",
                    score=score,
                )
            )

    # 2) 合并：按原始编号区间取行；区间里只要有一条被拆过就整段拒绝
    for pair in data.get("merge", []) or []:
        try:
            i1, i2 = int(pair[0]), int(pair[1])
        except (IndexError, TypeError, ValueError):
            continue
        if i2 <= i1:
            continue
        sel = [ln for ln in lines if i1 <= ln.orig <= i2]
        if len(sel) < 2:
            continue
        if any(ln.split for ln in sel):
            log.info("AI 合并被忽略：区间 %d-%d 内有拆过的条", i1, i2)
            continue
        pos = [lines.index(ln) for ln in sel]
        if pos != list(range(pos[0], pos[0] + len(pos))):
            continue
        member_texts = [texts.get(ln.orig, ("", None))[0] for ln in sel]
        merged_score = texts.get(i1, ("", None))[1]
        if all(
            t.strip() and _similar(t, "".join(c.text for c in ln.cues)) >= 0.5
            for t, ln in zip(member_texts, sel)
        ):
            # 每条都给了和自己原文对得上的改后文本 → 拼起来，内容不会丢
            merged_text = _join_parts(member_texts)
        else:
            # 只给了首条（通常是一整句）→ 以它为准；都没有就回退拼接原文
            merged_text = texts.get(i1, ("", None))[0]
        lines[pos[0] : pos[-1] + 1] = [
            _Line(
                orig=i1,
                cues=[c for ln in sel for c in ln.cues],
                text=merged_text,
                score=merged_score,
            )
        ]
        stats.merged += 1

    # 3) 落文本：单条行用 AI 文本，合并行优先用 i1 给的整句文本、否则拼接原文
    out: list[Cue] = []
    for ln in lines:
        if ln.split:
            for piece in ln.cues:
                if ln.score is not None:
                    piece.ai_score = ln.score
                mark_uncertain(piece, ln.orig)
            out.extend(ln.cues)
            continue

        group = ln.cues
        orig_text = "".join(c.text for c in group)
        new_text = ln.text.strip()

        # 合并行的 AI 文本超长 → 拒绝合并，原文保持不变（不把整句塞进第一条，否则会重复）
        if len(group) > 1 and new_text and display_len(new_text) > MAX_CHARS:
            stats.merged -= 1
            log.info("AI 合并被拒绝：%s 合并后文本超长（%d 字）", orig_text, display_len(new_text))
            for cue in group:
                if ln.score is not None:
                    cue.ai_score = ln.score
                mark_uncertain(cue, ln.orig)
            out.extend(group)
            continue

        merged = _merge_cues(group) if len(group) > 1 else group[0]
        if merged is None:
            stats.merged -= 1
            log.info("AI 合并被拒绝：%s 合并后超长或语速过高", orig_text)
            for cue in group:
                if ln.score is not None:
                    cue.ai_score = ln.score
                mark_uncertain(cue, ln.orig)
            out.extend(group)
            continue

        if new_text and new_text != orig_text:
            if _protected_revert(orig_text, new_text, pack):
                merged.flags.append("ai_term_revert")
                stats.term_reverted += 1
            elif not _plausible_retext(orig_text, new_text):
                log.info("AI 改字被忽略（长度异常）：%s -> %s", orig_text, new_text)
            elif display_len(new_text) > MAX_CHARS:
                log.info("AI 改字被忽略（超长）：%s -> %s", orig_text, new_text)
            else:
                merged.text = new_text
                stats.retexted += 1
        if ln.score is not None:
            merged.ai_score = ln.score
        mark_uncertain(merged, ln.orig)
        out.append(merged)

    for cue in out:
        if cue.text and display_len(cue.text) > MAX_CHARS and "too_long" not in cue.flags:
            cue.flags.append("too_long")
    return out


def proofread_cues(
    cues: Sequence[Cue],
    client: AiClient,
    pack: DictPack | None = None,
    *,
    max_chars: int = WINDOW_CHARS,
    max_retries: int = 2,
    progress: ProgressFn | None = None,
    cancel: Callable[[], bool] | None = None,
    persona: Persona | None = None,
) -> tuple[list[Cue], ProofStats]:
    """整片送改入口。AI 不可用时原样返回，语义分保持 1.0（F4.6 / F5.13 降级）。"""
    stats = ProofStats()
    if not client.configured:
        stats.note = "未配置 API Key"
        return list(cues), stats

    output: list[Cue] = []
    windows = build_windows(cues, max_chars)
    stats.windows = len(windows)
    offset = 0
    for wi, window in enumerate(windows):
        if cancel and cancel():
            stats.note = "已取消"
            output.extend(cues[offset:])
            break
        window_cues = [cues[i] for i in window]
        messages = build_messages(window_cues, pack, persona)
        result: ChatResult | None = None
        for attempt in range(max_retries + 1):
            try:
                result = client.chat(messages, temperature=0.1, max_tokens=4000, json_mode=True)
                stats.requests += 1
                break
            except AiError as exc:
                stats.requests += 1
                log.warning("AI 校对第 %d 窗失败（第 %d 次）：%s", wi + 1, attempt + 1, exc)
        if result is None:
            stats.failed += 1
            output.extend(window_cues)
        else:
            stats.prompt_tokens += result.prompt_tokens
            stats.completion_tokens += result.completion_tokens
            try:
                data = parse_json_reply(result.text)
                output.extend(apply_window(window_cues, data, pack, stats))
            except (ValueError, TypeError) as exc:
                stats.failed += 1
                log.warning("AI 返回解析失败（第 %d 窗）：%s", wi + 1, exc)
                output.extend(window_cues)
        offset += len(window)
        if progress:
            progress(wi + 1, len(windows))

    for n, cue in enumerate(output):
        cue.index = n
    if stats.failed and not stats.requests:
        stats.note = "调用失败"
    return output, stats


# ---------- 逐行复核（F4.8） ----------
#
# 整窗送改时模型要同时管合并/拆分/打分，遇到「管了 / 关了」这种只差一个同音字
# 的句子会走「拿不准就保留」的保守路径。实测：同一句**单独**问它「逐字核对有
# 没有同音字错」，4 条样例全改对（含「管了→关了」）；6 条批量送改则 0 条改动。
# 所以对低分行再补一遍「一行一请求」的复核。

REFINE_PROMPT = """你是中文影视字幕校对。判断这一行字幕是否可疑，并尽量改对。

只输出 JSON：
{"fixed": "改好的句子", "changed": true 或 false,
 "suspect": 0 到 1 的小数, "why": "一句话原因"}

suspect 表示「这一行有识别错误的可能性」：
- 0.0~0.2：读起来通顺、语义完整，基本没毛病
- 0.3~0.5：有个别词拿不准（可能是同音字、漏字）
- 0.6~1.0：明显讲不通、缺主语、词序乱、像幻觉或重复

没有问题时 changed=false，fixed 必须与原文完全一致；suspect 照实给，不要为了显得认真而一律给高分。
禁止改术语、改语气、扩写、翻译。"""


@dataclass
class RefineStats:
    checked: int = 0
    changed: int = 0
    suspect: int = 0
    failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def summary(self) -> str:
        if not self.checked:
            return ""
        text = f"逐行复核 {self.checked} 条，改对 {self.changed} 条"
        if self.suspect:
            text += f"，标可疑 {self.suspect} 条"
        return text

    def to_dict(self) -> dict:
        return {
            "checked": self.checked,
            "changed": self.changed,
            "suspect": self.suspect,
            "failed": self.failed,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


def refine_cue(
    cue: Cue,
    client: AiClient,
    pack: DictPack | None = None,
    *,
    max_retries: int = 1,
    persona: Persona | None = None,
    context: tuple[str, str] | None = None,
) -> tuple[str | None, str, int, int, float | None]:
    """把一行单独送检。

    返回 (新文本或 None, 说明, 输入 token, 输出 token, 可疑度 0~1 或 None)。
    可疑度是「这一行有识别错误」的判断，和声学分无关——声学分只说明「音听清了」。
    `context` 是 (上一行, 下一行)，只用来理解语境（例如「技能冷却管了」在上下句里
    明显该是「关了」），不参与改写。
    """
    old = cue.text
    system = REFINE_PROMPT
    if persona is not None:
        block = persona.prompt_block()
        if block:
            system = REFINE_PROMPT + "\n\n" + block
    if context is not None:
        prev_line, next_line = context
        system = (
            REFINE_PROMPT
            + "\n\n上下文只用来判断语义（比如「技能冷却」后面接「关了」才通），"
            "不要改写上一行/下一行，只处理和「这一行」有关的内容。"
        )
        user = f"上一行：{prev_line or '（无）'}\n这一行：{old}\n下一行：{next_line or '（无）'}"
    else:
        user = old
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    result: ChatResult | None = None
    last_error = ""
    for _attempt in range(max_retries + 1):
        try:
            result = client.chat(messages, temperature=0.0, max_tokens=200, json_mode=True)
            break
        except AiError as exc:
            last_error = str(exc)
    if result is None:
        return None, last_error or "调用失败", 0, 0, None
    try:
        data = parse_json_reply(result.text)
    except (ValueError, TypeError):
        return None, "解析失败", result.prompt_tokens, result.completion_tokens, None
    if not isinstance(data, dict):
        return None, "解析失败", result.prompt_tokens, result.completion_tokens, None

    suspect = _as_unit(data.get("suspect"))
    if not data.get("changed"):
        return None, "", result.prompt_tokens, result.completion_tokens, suspect
    fixed = str(data.get("fixed") or "").strip()
    if not fixed or fixed == old:
        return None, "", result.prompt_tokens, result.completion_tokens
    if display_len(fixed) > MAX_CHARS:
        return None, "改完太长", result.prompt_tokens, result.completion_tokens, suspect
    if not _plausible_retext(old, fixed):
        return None, "改动幅度不合理", result.prompt_tokens, result.completion_tokens, suspect
    if _protected_revert(old, fixed, pack):
        return None, "改动了术语", result.prompt_tokens, result.completion_tokens, suspect
    return fixed, str(data.get("why") or ""), result.prompt_tokens, result.completion_tokens, suspect


def refine_cues(
    cues: Sequence[Cue],
    client: AiClient,
    pack: DictPack | None = None,
    *,
    max_score: float | None = 0.85,
    limit: int = 60,
    progress: ProgressFn | None = None,
    cancel: Callable[[], bool] | None = None,
    persona: Persona | None = None,
) -> tuple[list[Cue], RefineStats]:
    """逐行复核，专治同音字（如「管了」→「关了」）。

    `max_score=None` 表示**不看分数、全部行都送**：声学分只说明「听清了这些音」，
    说明不了「这些字讲得通」，高分行照样可能是同音错。
    """
    stats = RefineStats()
    out = list(cues)
    if not client.configured:
        return out, stats

    targets = [c for c in out
               if display_len(c.text) >= 3
               and (max_score is None or c.review_score < max_score)]
    targets.sort(key=lambda c: c.review_score)
    targets = targets[: max(0, limit)]
    # 用「全部行」的相邻关系做上下文（targets 只是被挑中的子集，不能拿它当邻居）
    position = {id(c): i for i, c in enumerate(out)}
    for n, cue in enumerate(targets):
        if cancel and cancel():
            break
        stats.checked += 1
        i = position.get(id(cue), -1)
        context = None
        if i >= 0:
            prev_line = out[i - 1].text if i > 0 else ""
            next_line = out[i + 1].text if i + 1 < len(out) else ""
            context = (prev_line, next_line)
        fixed, _why, tin, tout, suspect = refine_cue(
            cue, client, pack, persona=persona, context=context
        )
        stats.prompt_tokens += tin
        stats.completion_tokens += tout
        if suspect is not None:
            # AI 判的可疑度：0 = 这句没问题，1 = 基本可以确定有错。
            cue.ai_suspect = suspect
            if suspect >= 0.5:
                stats.suspect += 1
                if "ai_suspect" not in cue.flags:
                    cue.flags.append("ai_suspect")
        if fixed is None:
            if tin == 0:
                stats.failed += 1
        else:
            cue.text = fixed
            if "ai_refined" not in cue.flags:
                cue.flags.append("ai_refined")
            stats.changed += 1
        if progress:
            progress(n + 1, len(targets))
    return out, stats
