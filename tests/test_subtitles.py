"""断句 / 归一 / 置信分的单元测试（不加载模型，纯离线）。"""
from __future__ import annotations

import math

from gamesub.asr import Segment, Word
from gamesub.subtitles import (
    build_cues,
    cues_to_srt,
    display_len,
    filter_noise_cues,
    noise_reason,
    normalize_text,
    score_cue,
    split_segment,
    Cue,
    trim_boundary_duplicates,
)

def make_segment(words, text=None, avg_logprob=-0.2):
    words = [Word(start=s, end=e, text=t, probability=0.9) for s, e, t in words]
    return Segment(
        index=0,
        start=words[0].start,
        end=words[-1].end,
        text=text if text is not None else "".join(w.text for w in words),
        words=words,
        avg_logprob=avg_logprob,
        no_speech_prob=0.01,
    )


def test_display_len_ignores_punctuation():
    assert display_len("你好，世界！") == 4
    assert display_len(" 啊 ") == 1


def test_normalize_text_converts_traditional():
    assert normalize_text("這個遊戲很好玩") == "这个游戏很好玩"
    assert normalize_text("這個遊戲", zh_convert=False) == "這個遊戲"


def test_split_segment_respects_max_chars():
    # 24 个字，必须切成两条
    words = [(0.0, 0.5, "今天"), (0.5, 1.0, "我们"), (1.0, 1.5, "一起来"),
             (1.5, 2.0, "打这个"), (2.0, 2.5, "游戏吧"), (2.5, 3.0, "好不好"),
             (3.0, 3.5, "真的很"), (3.5, 4.0, "好玩啊")]
    seg = make_segment(words)
    groups = split_segment(seg, max_chars=20, max_cps=999)
    assert len(groups) >= 2
    for group in groups:
        assert display_len("".join(w.text for w in group)) <= 20


def test_split_prefers_punctuation():
    words = [(0.0, 0.4, "你先别急"), (0.4, 0.8, "等一下啊，"), (0.8, 1.2, "我马上"),
             (1.2, 1.6, "就回来"), (1.6, 2.0, "好不好")]
    seg = make_segment(words)
    groups = split_segment(seg, max_chars=20, max_cps=999)
    assert "".join(w.text for w in groups[0]).endswith("，")


def test_split_on_long_word_gap():
    # 回归：两个词之间隔了几十秒，不能串成一条超长字幕
    seg = make_segment([(100.0, 100.4, "一"), (140.0, 140.2, "二"), (140.2, 140.6, "三")])
    groups = split_segment(seg)
    assert len(groups) == 2
    assert groups[0][0].text == "一"
    cues = build_cues([seg])
    assert all(c.duration < 8.0 for c in cues)


def test_long_cue_is_trimmed_and_flagged():
    # 时间戳坏掉时，宁可裁短也不能让 4 个字压在画面上 41 秒
    seg = make_segment([(0.0, 41.0, "一二三四")])
    cues = build_cues([seg])
    assert len(cues) == 1
    assert cues[0].duration <= 8.0
    assert "timing_trimmed" in cues[0].flags


def test_min_duration_extended():
    seg = make_segment([(0.0, 0.3, "嗯")])
    cues = build_cues([seg])
    assert len(cues) == 1
    assert cues[0].duration >= 1.0


def test_min_duration_not_crossing_next_cue():
    seg = make_segment([(0.0, 0.3, "嗯"), (0.4, 1.6, "我知道了你别催")])
    cues = build_cues([seg], max_chars=4, max_cps=999)
    assert cues[0].end <= cues[1].start + 1e-6


def test_scores_follow_formula():
    cue = Cue(index=0, start=0.0, end=1.0, text="测试", avg_logprob=0.0)
    assert math.isclose(score_cue(cue, 0.8, 0.2, term_hit=False), 0.9)
    assert math.isclose(score_cue(cue, 0.8, 0.2, term_hit=True), 1.0)


def test_low_logprob_lowers_score():
    cue = Cue(index=0, start=0.0, end=1.0, text="测试", avg_logprob=-2.0)
    assert score_cue(cue, 0.8, 0.2) < 0.5


def test_build_cues_converts_and_scores():
    seg = make_segment([(0.0, 1.5, "這個"), (1.5, 3.0, "遊戲很好玩")], avg_logprob=-0.1)
    cues = build_cues([seg], zh_convert=True, term_hit=lambda t: "游戏" in t)
    assert cues[0].text == "这个游戏很好玩"
    assert cues[0].term_hit is True
    assert 0.0 <= cues[0].score <= 1.0


def test_cues_to_srt_format():
    cues = [Cue(index=0, start=1.5, end=2.25, text="你好")]
    srt = cues_to_srt(cues)
    assert "00:00:01,500 --> 00:00:02,250" in srt
    assert srt.strip().endswith("你好")


def test_scores_use_word_probabilities_not_shared_segment_logprob():
    """faster-whisper 同窗口共用 avg_logprob，必须按词概率区分每一行。"""
    seg = make_segment([(0.0, 1.0, "你好"), (1.0, 2.0, "世界")], avg_logprob=-0.55)
    seg.words[0].probability = 0.2
    seg.words[1].probability = 0.95
    cues = build_cues([seg], max_chars=2, max_cps=999)
    assert len(cues) == 2
    assert cues[0].score < cues[1].score


def test_scores_fall_back_to_segment_logprob_without_word_probs():
    seg = make_segment([(0.0, 2.0, "没有概率")], avg_logprob=-1.0)
    for word in seg.words:
        word.probability = 0.0
    cues = build_cues([seg])
    assert cues[0].avg_logprob == -1.0


def test_trim_boundary_duplicates_removes_bleed():
    cues = [
        Cue(index=0, start=11.49, end=13.39, text="我告老师去啦我"),
        Cue(index=1, start=13.39, end=15.17, text="我说实话这真的很没意思"),
    ]
    assert trim_boundary_duplicates(cues) == 1
    assert cues[0].text == "我告老师去啦"
    assert "boundary_trim" in cues[0].flags


def test_trim_boundary_duplicates_keeps_real_gap():
    cues = [
        Cue(index=0, start=0.0, end=2.0, text="我告老师去了我"),
        Cue(index=1, start=5.0, end=7.0, text="我说实话"),
    ]
    assert trim_boundary_duplicates(cues) == 0
    assert cues[0].text == "我告老师去了我"


def test_noise_reason_flags_punctuation_and_repeats():
    assert noise_reason(Cue(index=0, start=0.0, end=2.0, text="……")) == "没有有效文字"
    assert noise_reason(Cue(index=0, start=0.0, end=2.0, text="门门门门")) == "单字重复"
    assert noise_reason(Cue(index=0, start=0.0, end=2.0, text="咱就说这个事儿吧")) is None
    # 重复的「短语」是正常台词，不能当噪声删掉（实测误伤过「不是不是不是」）
    assert noise_reason(Cue(index=0, start=0.0, end=2.0, text="不是不是不是")) is None


def test_single_char_low_score_is_noise():
    assert noise_reason(Cue(index=0, start=6.7, end=7.7, text="回", score=0.14)) == "单字低分"
    assert noise_reason(Cue(index=0, start=0.0, end=1.0, text="嗯", score=0.9)) is None


def test_noise_reason_flags_low_score_short_and_unsure():
    cue = Cue(index=0, start=0.0, end=0.5, text="嗯嗯啊啊", score=0.2, no_speech_prob=0.9)
    assert noise_reason(cue) == "低分过短且无语音概率高"


def test_high_no_speech_prob_alone_does_not_drop():
    """回归：no_speech_prob 在游戏素材上不可靠，正常台词常被判高，不能单凭它删。"""
    cue = Cue(index=0, start=2.69, end=4.45, text="我就让他把银狼的技能冷确关了", score=0.84,
              no_speech_prob=0.9)
    assert noise_reason(cue) is None


def test_filter_noise_keeps_normal_and_drops_loud_short():
    normal = Cue(index=0, start=0.0, end=2.0, text="这个情况比较特殊啊", score=0.8)
    quiet = Cue(index=1, start=2.0, end=4.0, text="你封了个烟", score=0.8)
    scream = Cue(index=2, start=4.0, end=4.4, text="啊啊啊啊啊啊", score=0.4)
    # 音频：前 4 秒 0.1 振幅，4~4.4 秒 0.9 振幅（模拟突然大吼）
    sr = 16000
    audio = [0.1] * (sr * 4) + [0.9] * int(sr * 0.4)
    kept, dropped = filter_noise_cues([normal, quiet, scream], audio=audio, sample_rate=sr)
    assert [c.text for c in kept] == ["这个情况比较特殊啊", "你封了个烟"]
    assert [c.text for c in dropped] == ["啊啊啊啊啊啊"]
    assert "noise" in dropped[0].flags


def test_filter_noise_can_be_disabled_by_caller():
    """开关关掉时调用方根本不会调用；函数本身对正常条目应当零改动。"""
    cues = [Cue(index=0, start=0.0, end=2.0, text="正常的句子", score=0.9)]
    kept, dropped = filter_noise_cues(cues)
    assert kept == cues and dropped == []
