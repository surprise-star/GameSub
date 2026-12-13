"""AI 重切 / 语义分 / 术语保护的单元测试（用假客户端，不联网）。"""
from __future__ import annotations

import json

import pytest

from gamesub.ai_client import AiError, ChatResult
from gamesub.asr import Word
from gamesub.dictionary import DictPack, Term
from gamesub.proofread import (
    ProofStats,
    _as_unit,
    apply_misspellings,
    apply_window,
    build_windows,
    proofread_cues,
    refine_cues,
)
from gamesub.subtitles import Cue


def make_cue(text: str, start: float, end: float, words=None, score: float = 0.7) -> Cue:
    if words is None:
        step = (end - start) / max(1, len(text))
        words = [(start + i * step, start + (i + 1) * step, ch) for i, ch in enumerate(text)]
    word_objs = [Word(start=s, end=e, text=t, probability=0.9) for s, e, t in words]
    return Cue(index=0, start=word_objs[0].start, end=word_objs[-1].end, text=text, score=score, words=word_objs)


class FakeClient:
    def __init__(self, reply: dict | str | None = None, raise_error: bool = False):
        self.reply = reply
        self.raise_error = raise_error
        self.calls = 0
        self.configured = True

    def chat(self, messages, **kwargs) -> ChatResult:
        self.calls += 1
        if self.raise_error:
            raise AiError("连不上接口")
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply, ensure_ascii=False)
        return ChatResult(text=text, model="fake", prompt_tokens=100, completion_tokens=50, raw={})


def test_apply_misspellings_counts_and_replaces():
    pack = DictPack(game="g", terms=[Term("示例词", "term", [], True, ["老张"])])
    cues = [make_cue("老张，你别玩了", 0.0, 2.0), make_cue("银狼来了", 2.0, 4.0)]
    changed = apply_misspellings(cues, pack)
    assert changed == 1
    assert cues[0].text == "示例词，你别玩了"
    assert cues[1].text == "银狼来了"
    assert apply_misspellings(cues, None) == 0


def test_build_windows_respects_budget():
    cues = [make_cue("一二三四五", 0.0, 0.5) for _ in range(5)]
    windows = build_windows(cues, max_chars=12)
    assert all(sum(len(cues[i].text) for i in w) <= 12 for w in windows)
    assert sum(len(w) for w in windows) == 5


def test_merge_two_short_cues():
    a = make_cue("我真没空", 0.0, 0.6)
    b = make_cue("跟你玩", 0.6, 1.2)
    stats = ProofStats()
    out = apply_window([a, b], {"merge": [[0, 1]], "cues": []}, None, stats)
    assert len(out) == 1
    assert out[0].text == "我真没空跟你玩"
    assert out[0].start == 0.0 and out[0].end == 1.2
    assert stats.merged == 1


def test_merge_rejected_when_too_long():
    long_text = "这是一句已经很长很长的字幕内容超过二十个字了吧"
    a = make_cue("前半句", 0.0, 1.0)
    b = make_cue("后半句", 1.0, 2.0)
    stats = ProofStats()
    out = apply_window([a, b], {"merge": [[0, 1]], "cues": [{"i": 0, "text": long_text, "score": 0.5}]}, None, stats)
    # 合并被拒：两条都保留原样，不把整句塞进第一条（否则会和下一条重复）
    assert len(out) == 2
    assert out[0].text == "前半句"
    assert stats.merged == 0


def test_split_uses_word_timestamps():
    cue = make_cue("你好世界再见", 0.0, 1.0, words=[
        (0.0, 0.2, "你"), (0.2, 0.4, "好"), (0.4, 0.6, "世"),
        (0.6, 0.8, "界"), (0.8, 1.0, "再"), (1.0, 1.2, "见"),
    ])
    stats = ProofStats()
    out = apply_window([cue], {"split": [{"i": 0, "word_index": 3}], "cues": []}, None, stats)
    assert len(out) == 2
    assert out[0].text == "你好世界"
    assert out[0].end == pytest.approx(0.8)
    assert out[1].text == "再见"
    assert out[1].start == pytest.approx(0.8)
    assert stats.split == 1


def test_tiny_split_piece_is_rejected():
    """拆出来只剩一个 0.2 秒的单字 → 不拆，避免孤条。"""
    cue = make_cue("我告老师去啦我", 0.0, 2.0, words=[
        (0.0, 0.4, "我"), (0.4, 0.6, "告"), (0.6, 0.9, "老"), (0.9, 1.2, "师"),
        (1.2, 1.4, "去"), (1.4, 1.6, "啦"), (1.8, 2.0, "我"),
    ])
    stats = ProofStats()
    out = apply_window([cue], {"split": [{"i": 0, "word_index": 5}], "cues": []}, None, stats)
    assert len(out) == 1
    assert stats.split == 0


def test_split_with_bad_word_index_is_ignored():
    cue = make_cue("你好", 0.0, 0.2)
    stats = ProofStats()
    out = apply_window([cue], {"split": [{"i": 0, "word_index": 99}], "cues": []}, None, stats)
    assert len(out) == 1
    assert stats.split == 0


def test_term_revert_when_ai_changes_glossary():
    pack = DictPack(game="x", terms=[Term(name="银狼", category="role", aliases=[], verified=True)])
    cue = make_cue("银狼来了", 0.0, 1.0)
    stats = ProofStats()
    out = apply_window([cue], {"cues": [{"i": 0, "text": "银狼来了", "score": 0.9}]}, pack, stats)
    assert "ai_term_revert" not in out[0].flags

    cue2 = make_cue("银狼来了", 0.0, 1.0)
    out2 = apply_window([cue2], {"cues": [{"i": 0, "text": "因狼来了", "score": 0.9}]}, pack, stats)
    assert out2[0].text == "银狼来了"
    assert "ai_term_revert" in out2[0].flags
    assert stats.term_reverted == 1


def test_ai_score_and_review_score():
    cue = make_cue("凑合能读", 0.0, 1.0, score=0.8)
    stats = ProofStats()
    out = apply_window([cue], {"cues": [{"i": 0, "text": "凑合能读", "score": 0.55}]}, None, stats)
    assert out[0].ai_score == pytest.approx(0.55)
    assert out[0].review_score == pytest.approx(0.55)


def test_uncertain_cues_are_flagged():
    """AI 自己说拿不准的编号 → 打 ai_uncertain，方便人工优先看。"""
    a = make_cue("哈的还小", 0.0, 1.0)
    b = make_cue("调皮条就调皮点了呗", 1.0, 2.0)
    stats = ProofStats()
    out = apply_window(
        [a, b],
        {
            "cues": [{"i": 0, "text": "哈的还小", "score": 0.3}],
            "uncertain": [0, 1, 99],
        },
        None,
        stats,
    )
    assert "ai_uncertain" in out[0].flags
    assert "ai_uncertain" in out[1].flags
    assert len(out) == 2  # 越界的 99 号被忽略，不影响输出


def test_failure_keeps_original_cues():
    cues = [make_cue("第一句", 0.0, 0.5), make_cue("第二句", 0.5, 1.0)]
    out, stats = proofread_cues(cues, FakeClient(raise_error=True))
    assert [c.text for c in out] == ["第一句", "第二句"]
    assert stats.failed == 1
    assert "AI" in stats.summary()


def test_successful_roundtrip_renumbers():
    cues = [make_cue("你好", 0.0, 0.3), make_cue("世界", 0.3, 0.6)]
    out, stats = proofread_cues(cues, FakeClient({"merge": [[0, 1]], "split": [], "cues": []}))
    assert len(out) == 1
    assert out[0].index == 0
    assert stats.requests == 1
    assert stats.prompt_tokens == 100


def test_merge_does_not_shift_text_between_cues():
    """真实 bug 回归：AI 合并 1-2 时，第 2 条的 text 不该被写到别的条上。"""
    a = make_cue("你们要是再用这套大人的规则", 0.0, 2.8)
    b = make_cue("欺负小孩的话", 2.8, 4.3)
    c = make_cue("我告老师去啦", 4.3, 6.0)
    stats = ProofStats()
    out = apply_window(
        [a, b, c],
        {
            "merge": [[0, 1]],
            "cues": [
                {"i": 0, "text": "你们要是再用这套大人的规则欺负小孩的话", "score": 0.9},
                {"i": 1, "text": "我告老师去啦", "score": 0.9},
            ],
        },
        None,
        stats,
    )
    assert [c.text for c in out] == ["你们要是再用这套大人的规则欺负小孩的话", "我告老师去啦"]
    assert out[1].start == pytest.approx(4.3)
    assert stats.merged == 1


def test_merge_uses_joined_text_when_ai_gives_none():
    a = make_cue("前半句", 0.0, 1.0)
    b = make_cue("后半句", 1.0, 2.0)
    stats = ProofStats()
    out = apply_window([a, b], {"merge": [[0, 1]], "cues": []}, None, stats)
    assert out[0].text == "前半句后半句"


def test_implausible_retext_is_ignored():
    """整行文本长度离谱 → 大概率编号串了，宁可保留原文。"""
    cue = make_cue("我真的没空", 0.0, 1.0)
    stats = ProofStats()
    out = apply_window([cue], {"cues": [{"i": 0, "text": "我真的没空跟你玩了你知道吗"}]}, None, stats)
    assert out[0].text == "我真的没空"
    assert stats.retexted == 0


# ---------- 逐行复核（F4.8） ----------

def test_refine_fixes_homophone_on_low_score_lines():
    cue = make_cue("我把这个角色的技能冷却管了", 0.0, 3.0, score=0.62)
    client = FakeClient({"fixed": "我把这个角色的技能冷却关了", "changed": True, "why": "管/关同音"})
    out, stats = refine_cues([cue], client, None)
    assert out[0].text == "我把这个角色的技能冷却关了"
    assert "ai_refined" in out[0].flags
    assert stats.checked == 1 and stats.changed == 1


def test_refine_skips_high_score_lines():
    cue = make_cue("别关门", 0.0, 1.0, score=0.95)
    client = FakeClient({"fixed": "别关门", "changed": False})
    out, stats = refine_cues([cue], client, None)
    assert stats.checked == 0
    assert out[0].text == "别关门"
    assert client.calls == 0


def test_refine_respects_term_protection():
    pack = DictPack(game="g", terms=[Term("技能冷却", "term", [], True)])
    cue = make_cue("把技能冷却关了", 0.0, 2.0, score=0.5)
    client = FakeClient({"fixed": "把那个关了", "changed": True})
    out, stats = refine_cues([cue], client, pack)
    assert out[0].text == "把技能冷却关了"
    assert stats.changed == 0


def test_refine_limit_keeps_lowest_scores():
    cues = [make_cue("第一句", 0.0, 1.0, score=0.9), make_cue("第二句", 1.0, 2.0, score=0.4)]
    client = FakeClient({"fixed": "第二句", "changed": False})
    out, stats = refine_cues(cues, client, None, max_score=0.85, limit=1)
    assert stats.checked == 1
    assert client.calls == 1
    assert out[1].text == "第二句"


def test_refine_records_suspect_and_flags():
    cue = make_cue("我还一个完卡个我嘲讽一下我", 0.0, 3.0, score=0.9)
    client = FakeClient({"fixed": "", "changed": False, "suspect": 0.9, "why": "语序乱"})
    out, stats = refine_cues([cue], client, None, max_score=None)
    assert out[0].ai_suspect == 0.9
    assert "ai_suspect" in out[0].flags
    assert stats.suspect == 1
    assert out[0].display_score < 0.2
    assert "标可疑" in stats.summary()


def test_refine_low_suspect_does_not_flag():
    cue = make_cue("别关门", 0.0, 1.0, score=0.9)
    client = FakeClient({"fixed": "", "changed": False, "suspect": 0.05})
    out, stats = refine_cues([cue], client, None, max_score=None)
    assert out[0].ai_suspect == 0.05
    assert "ai_suspect" not in out[0].flags
    assert stats.suspect == 0
    assert out[0].display_score == 0.95


def test_refine_sends_neighbour_lines_as_context():
    seen: list[str] = []

    class CaptureClient(FakeClient):
        def chat(self, messages, **kwargs):
            seen.append(messages[1]["content"])
            return super().chat(messages, **kwargs)

    cues = [
        make_cue("示例词，只要你给我把技能点满", 0.0, 1.0, score=0.95),
        make_cue("我把这个角色的技能冷却管了", 1.0, 3.0, score=0.50),
        make_cue("你们要是再用这套大人的规则", 3.0, 4.0, score=0.95),
    ]
    client = CaptureClient({"fixed": "", "changed": False, "suspect": 0.7})
    refine_cues(cues, client, None, max_score=None, limit=1)
    assert len(seen) == 1
    assert "示例词，只要你给我把技能点满" in seen[0]
    assert "你们要是再用这套大人的规则" in seen[0]
    assert "我把这个角色的技能冷却管了" in seen[0]


def test_as_unit_clamps_and_rejects():
    assert _as_unit(0.4) == 0.4
    assert _as_unit(1) == 1.0
    assert _as_unit(-3) is None
    assert _as_unit("0.75") == 0.75
    assert _as_unit(88) is None
    assert _as_unit("abc") is None
    assert _as_unit(None) is None
